//! A pool whose slots are memory on demand, over a backend that has little of it (`testing::DemandBackend`):
//! what has memory when, what a later request can read of an earlier one, and who pays when there is none.
use super::oracle::{mix, Rng};
use super::*;
use crate::reference::ReferenceBackend;
use crate::telemetry::RestoreSource;
use crate::testing::{DemandBackend, DemandMemory, UNCOMMITTED};

const CHUNK: u64 = 4096;
const CAPACITY: u64 = 1024;
const ROW: u64 = 72;
const KEY: u64 = 20;
const RB: u64 = 256;
/// The chunks of a whole slot: 18 of KV rows, 5 of indexer keys.
const SLOT: u64 = 23 * CHUNK;
/// A frame of the RAM tier: a strip with its token ids, or a GDP state.
const FRAME: u64 = 64 * (ROW + KEY) + 256;

fn geom() -> StateGeometry {
    StateGeometry { kv_layers: 1, kv_row_bytes: ROW as u32, index_key_bytes: KEY as u32, recurrent_bytes: RB, checkpoint_grid: 64, ring_entries: 4 }
}

struct Rig {
    b: DemandBackend<ReferenceBackend>,
    mem: DemandMemory,
    p: HostStatePool,
}

/// `n` tokens of stream `id`: streams share no token.
fn seq(id: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| id * 100_000 + i).collect()
}

impl Rig {
    fn new(slots: u32, budget: u64) -> Rig {
        Rig::of(geom(), slots, budget)
    }

    fn of(geom: StateGeometry, slots: u32, budget: u64) -> Rig {
        let mut b = DemandBackend::new(ReferenceBackend::new(), CHUNK, budget);
        let cfg = PoolConfig { slots, capacity_tokens: CAPACITY, checkpoint_budget: 16 * RB, turn_keep: 8 };
        let p = HostStatePool::new(geom, cfg, &mut b).unwrap();
        Rig { mem: b.memory(), b, p }
    }

    /// The KV rows and the indexer keys of a slot: where they are, and the bytes of a position.
    fn parts(&self, slot: SlotId) -> [(Buf, u64); 2] {
        let [rows, keys] = self.p.slots[slot as usize].arena.layers[0];
        [(rows, ROW), (keys, KEY)]
    }

    fn read(&self, at: Dev, len: u64) -> Vec<u8> {
        self.b.inner.mem().read(at, len as usize).unwrap()
    }

    /// Positions of a slot that have memory, by the pool's books.
    fn committed(&self, slot: SlotId) -> Position {
        self.p.slots[slot as usize].arena.committed()
    }

    /// What a pass or a step does: memory for positions `[from, upto)`, `mark` in every byte of them, and those
    /// up to `commit` committed as `tokens`, with the checkpoints on the grid among them.
    fn write(&mut self, lease: &mut SlotLease, tokens: &[u32], upto: Position, mark: u8) -> Result<(), StateError> {
        let from = self.p.history(lease.slot).len() as Position;
        self.p.ensure_kv(lease, upto, &mut self.b)?;
        for (buf, w) in self.parts(lease.slot) {
            self.b.write(buf.dev + from * w, &vec![mark; ((upto - from) * w) as usize]).unwrap();
        }
        let commit = (tokens.len() as Position).min(upto);
        self.p.commit(lease, &tokens[from as usize..commit as usize], commit);
        for at in (from / 64 + 1..=commit / 64).map(|g| g * 64) {
            self.p.store_checkpoint(lease, at, CheckpointKind::Tail, 0, &mut self.b).unwrap();
        }
        self.b.audit();
        Ok(())
    }

    /// A whole request that writes `spare` positions past its tokens, as the drafts of a window do.
    fn turn(&mut self, tokens: &[u32], policy: CachePolicy, outcome: Outcome, spare: Position, mark: u8) -> SlotLease {
        let mut lease = self.p.acquire(tokens, policy, &mut self.b).unwrap();
        self.write(&mut lease, tokens, tokens.len() as Position + spare, mark).unwrap();
        self.p.release_with_backend(lease.clone(), outcome, &mut self.b);
        self.b.audit();
        lease
    }

    /// Every byte of a slot from position `from` on is a zero, or has no memory: nothing an earlier request wrote.
    fn nothing_left_from(&self, slot: SlotId, from: Position) {
        for (buf, w) in self.parts(slot) {
            let bytes = self.read(buf.dev + from * w, buf.bytes - from * w);
            let stale = bytes.iter().position(|&b| b != 0 && b != UNCOMMITTED);
            assert!(stale.is_none(), "slot {slot}: byte {:#x} at position {} of {w}-byte rows", bytes[stale.unwrap()], from + stale.unwrap() as u64 / w);
        }
        // And what has memory there is the zeros, by the backend's own books.
        for (buf, w) in self.parts(slot) {
            for run in self.mem.committed(buf.dev) {
                let start = run.start.max(from * w);
                if start < run.end {
                    assert!(
                        self.read(buf.dev + start, run.end - start).iter().all(|&b| b == 0),
                        "slot {slot}: committed bytes {start}..{} are not zeros",
                        run.end
                    );
                }
            }
        }
    }

    /// The first `upto` positions of a slot hold `mark`.
    fn holds(&self, slot: SlotId, upto: Position, mark: u8) -> bool {
        self.parts(slot).iter().all(|(buf, w)| self.read(buf.dev, upto * w).iter().all(|&b| b == mark))
    }
}

/// Bytes that have memory when the first `positions` positions of a slot do, in whole chunks.
fn chunks_of(positions: u64) -> u64 {
    [ROW, KEY].iter().map(|w| (positions.min(CAPACITY) * w).div_ceil(CHUNK) * CHUNK).sum()
}

#[test]
fn a_pool_reserves_its_slots_and_commits_none_of_them() {
    let r = Rig::new(2, u64::MAX);
    let (st, mem) = (r.p.stats(), r.mem.stats());
    assert_eq!((st.kv_bytes_reserved, st.kv_bytes_committed), (2 * CAPACITY * (ROW + KEY), 0));
    assert_eq!((mem.reserved_bytes, mem.committed_bytes, mem.chunks_committed), (2 * CAPACITY * (ROW + KEY), 0, 0));
    assert_eq!(r.mem.buffers().len(), 4, "KV rows and indexer keys of two slots, and nothing else: rings and checkpoints are taken whole");
    // Without such a backend everything is there from the start, and the calls do nothing.
    let mut b = ReferenceBackend::new();
    let mut p = HostStatePool::new(geom(), PoolConfig { slots: 2, capacity_tokens: CAPACITY, checkpoint_budget: 16 * RB, turn_keep: 8 }, &mut b).unwrap();
    let st = p.stats();
    assert_eq!(st.kv_bytes_committed, st.kv_bytes_reserved);
    let lease = p.acquire(&seq(1, 10), CachePolicy::UseAndStore, &mut b).unwrap();
    assert_eq!(p.ensure_kv(&lease, CAPACITY * 9, &mut b), Ok(()));
    p.release_with_backend(lease, Outcome::Ok, &mut b);
    assert_eq!(p.stats().kv_bytes_committed, st.kv_bytes_reserved);
}

#[test]
fn memory_comes_zeroed_before_a_request_writes_there() {
    let mut r = Rig::new(1, u64::MAX);
    let tokens = seq(1, 300);
    let mut lease = r.p.acquire(&tokens, CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert_eq!((r.committed(lease.slot), r.mem.stats().committed_bytes), (0, 0));
    // Some more than was asked for, so that a step mostly asks for nothing.
    r.p.ensure_kv(&lease, 100, &mut r.b).unwrap();
    assert_eq!((r.committed(lease.slot), r.mem.stats().committed_bytes), (256, chunks_of(256)));
    assert_eq!(r.p.stats().kv_bytes_committed, 256 * (ROW + KEY));
    for (buf, w) in r.parts(lease.slot) {
        let end = (256 * w).div_ceil(CHUNK) * CHUNK;
        let whole = 0..end;
        assert_eq!(r.mem.committed(buf.dev), vec![whole]);
        assert!(r.read(buf.dev, end).iter().all(|&b| b == 0), "new memory is zeros");
        assert!(r.read(buf.dev + end, buf.bytes - end).iter().all(|&b| b == UNCOMMITTED));
    }
    // What is there is not asked for again.
    let before = r.mem.stats();
    r.p.ensure_kv(&lease, 256, &mut r.b).unwrap();
    assert_eq!(r.mem.stats(), before);
    r.write(&mut lease, &tokens, 300, 0xAA).unwrap();
    assert_eq!(r.committed(lease.slot), 512);
    // Never past the end of the slot.
    r.p.ensure_kv(&lease, CAPACITY * 4, &mut r.b).unwrap();
    assert_eq!((r.committed(lease.slot), r.mem.stats().committed_bytes), (CAPACITY, SLOT));
}

/// The slot's next request resumes from a checkpoint in the middle of what the last one wrote, and finds zeros
/// behind it: in the chunk that the checkpoint lies in as well as in every later one.
#[test]
fn a_request_reads_nothing_of_the_one_that_had_its_slot() {
    let mut r = Rig::new(1, u64::MAX);
    let first = seq(1, 300);
    // With drafts that never counted, ten positions past its end.
    let lease = r.turn(&first, CachePolicy::UseAndStore, Outcome::Ok, 10, 0xAA);
    assert_eq!((r.committed(lease.slot), r.p.history(lease.slot).len()), (300, 300));
    let next = [&first[..200], &seq(2, 150)[..]].concat();
    let mut lease = r.p.acquire(&next, CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert_eq!((lease.restored_to, lease.shared_prefix, r.committed(lease.slot)), (192, 200, 192));
    assert!(r.holds(lease.slot, 192, 0xAA), "what it resumes from is still there");
    r.nothing_left_from(lease.slot, 192);
    r.write(&mut lease, &next, 350, 0xBB).unwrap();
    r.nothing_left_from(lease.slot, 350);
    r.p.release_with_backend(lease, Outcome::Ok, &mut r.b);

    // A request that starts cold in it finds nothing at all.
    let cold = seq(3, 50);
    let lease = r.p.acquire(&cold, CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert_eq!((lease.restored_to, r.committed(lease.slot), r.mem.stats().committed_bytes), (0, 0, 0));
    r.nothing_left_from(lease.slot, 0);
}

/// A prefix copied into a slot that another conversation had: the copy is there, and nothing else.
#[test]
fn a_fork_reads_nothing_of_the_slot_it_lands_in() {
    let mut r = Rig::new(2, u64::MAX);
    let (a, c) = (seq(1, 300), seq(3, 500));
    let other = r.turn(&c, CachePolicy::UseAndStore, Outcome::Ok, 7, 0xCC).slot;
    let from = r.turn(&a, CachePolicy::UseAndStore, Outcome::Ok, 0, 0xAA).slot;
    assert_ne!(from, other);
    // Another conversation that begins like the second: that one stays, and the older one makes room.
    let next = [&a[..200], &seq(2, 300)[..]].concat();
    let lease = r.p.acquire(&next, CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert_eq!((lease.slot, lease.restored_to, r.p.stats().forks), (other, 192, 1));
    assert!(r.holds(other, 192, 0xAA) && r.holds(from, 300, 0xAA));
    r.nothing_left_from(other, 192);
    assert!(r.committed(other) >= 192 && r.committed(from) == 300);
}

#[test]
fn a_slot_keeps_what_others_can_resume_from_and_gives_back_the_rest() {
    let mut r = Rig::new(2, u64::MAX);
    let tokens = seq(1, 300);
    // A request that stored: all it committed stays, and its drafts go.
    let slot = r.turn(&tokens, CachePolicy::UseAndStore, Outcome::Ok, 200, 0xAA).slot;
    assert_eq!((r.committed(slot), r.mem.stats().committed_bytes, r.p.history(slot).len()), (300, chunks_of(300), 300));
    assert!(r.mem.stats().chunks_released > 0 && r.holds(slot, 300, 0xAA));
    // Cancelled is the same: what it committed is sound.
    let longer = [&tokens[..], &seq(2, 100)[..]].concat();
    assert_eq!(r.turn(&longer, CachePolicy::UseAndStore, Outcome::Cancelled, 0, 0xAA).slot, slot);
    assert_eq!((r.committed(slot), r.mem.stats().committed_bytes), (400, chunks_of(400)));

    // One that stored nothing leaves what the slot could be resumed from before it came, and its history says so.
    let more = [&longer[..], &seq(4, 200)[..]].concat();
    let lease = r.turn(&more, CachePolicy::UseOnly, Outcome::Ok, 0, 0xAB);
    assert_eq!((lease.slot, lease.restored_to), (slot, 384));
    assert_eq!((r.committed(slot), r.p.history(slot), r.mem.stats().committed_bytes), (384, more[..384].to_vec(), chunks_of(384)));
    assert_eq!(r.p.checkpoints(slot).last().map(|c| c.0), Some(384));
    // And one that came cold, nothing.
    let lease = r.turn(&seq(5, 200), CachePolicy::UseOnly, Outcome::Ok, 0, 0xAC);
    assert_eq!((lease.restored_to, r.committed(lease.slot), r.p.history(lease.slot).len()), (0, 0, 0));
    assert_eq!(r.mem.stats().committed_bytes, chunks_of(384));

    // Bypass, and a fault, leave nothing: the memory is the machine's again. The slot that is empty is the
    // one the next cold start takes, though the other was used before it.
    let lease = r.turn(&seq(6, 400), CachePolicy::Bypass, Outcome::Ok, 0, 0xAD);
    assert_ne!(lease.slot, slot);
    assert_eq!((r.committed(lease.slot), r.p.history(lease.slot).len(), r.mem.stats().committed_bytes), (0, 0, chunks_of(384)));
    let again = [&more[..384], &seq(7, 100)[..]].concat();
    let lease = r.turn(&again, CachePolicy::UseAndStore, Outcome::Faulted, 0, 0xAE);
    assert_eq!((lease.slot, lease.restored_to), (slot, 384));
    assert_eq!((r.committed(slot), r.p.history(slot).len(), r.mem.stats().committed_bytes), (0, 0, 0));
    assert_eq!(r.p.stats().kv_bytes_committed, 0);
    for slot in 0..2 {
        r.nothing_left_from(slot, 0);
    }
}

/// Without GDP state a slot is resumed anywhere in what storing requests computed.
#[test]
fn without_checkpoints_a_request_that_stores_nothing_leaves_what_was_stored() {
    let mut r = Rig::of(StateGeometry { recurrent_bytes: 0, ..geom() }, 1, u64::MAX);
    let tokens = seq(1, 300);
    let slot = r.turn(&tokens, CachePolicy::UseAndStore, Outcome::Ok, 0, 0xAA).slot;
    let more = [&tokens[..250], &seq(2, 200)[..]].concat();
    let lease = r.turn(&more, CachePolicy::UseOnly, Outcome::Ok, 5, 0xAB);
    assert_eq!((lease.restored_to, r.committed(slot), r.p.history(slot)), (250, 250, tokens[..250].to_vec()));
    r.nothing_left_from(slot, 250);
}

/// The memory of a slot that only caches goes to one that grows, the least recently used first, and the request
/// that asked never knows. What nobody can give is refused to that request alone.
#[test]
fn idle_slots_give_their_memory_before_a_request_is_refused() {
    // Room for two conversations of 300 tokens and a little more: less than one whole slot.
    let mut r = Rig::new(3, 2 * chunks_of(300) + 2 * CHUNK);
    assert!(r.mem.stats().reserved_bytes > 3 * (2 * chunks_of(300) + 2 * CHUNK), "the pool promises more than three times what there is");
    let (old, newer) = (seq(1, 300), seq(2, 300));
    let first = r.turn(&old, CachePolicy::UseAndStore, Outcome::Ok, 0, 0xAA).slot;
    let second = r.turn(&newer, CachePolicy::UseAndStore, Outcome::Ok, 0, 0xBB).slot;
    assert_eq!((r.mem.stats().committed_bytes, r.p.stats().kv_slots_reclaimed), (2 * chunks_of(300), 0));
    let grows = seq(3, 900);
    let mut lease = r.p.acquire(&grows, CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert_eq!(lease.slot, 2);
    r.write(&mut lease, &grows, 400, 0xCC).unwrap();
    // The older conversation is gone, the newer one is as it was.
    let st = r.p.stats();
    assert_eq!((st.kv_slots_reclaimed, st.kv_growth_refused, st.slots_evicted), (1, 0, 1));
    assert_eq!((r.p.history(first).len(), r.committed(first), r.p.checkpoints(first).len()), (0, 0, 0));
    assert_eq!((r.p.history(second), r.committed(second)), (newer.clone(), 300));
    assert!(r.holds(second, 300, 0xBB));
    // Then the newer one.
    r.write(&mut lease, &grows, 700, 0xCC).unwrap();
    assert_eq!((r.p.stats().kv_slots_reclaimed, r.p.history(second).len(), r.committed(second)), (2, 0, 0));
    // Now nobody has any to give. The slot is as it was, and the request can end as it likes.
    let held = (r.committed(lease.slot), r.mem.stats().committed_bytes, r.mem.stats().chunks_committed);
    let refused = r.write(&mut lease, &grows, 900, 0xCC);
    assert!(matches!(refused, Err(StateError::Backend(BackendError::OutOfMemory(_)))), "{refused:?}");
    assert_eq!((r.committed(lease.slot), r.mem.stats().committed_bytes, r.mem.stats().chunks_committed), held, "what the refused call took went back");
    assert_eq!((r.p.stats().kv_growth_refused, r.p.history(lease.slot).len()), (1, 700));
    assert!(r.holds(lease.slot, 700, 0xCC));
    r.b.audit();
    r.p.release_with_backend(lease, Outcome::Cancelled, &mut r.b);
    assert_eq!((r.committed(2), r.p.history(2)), (700, grows[..700].to_vec()));
    // And what it leaves is a cache like any other: the next request that needs the room takes it.
    let next = seq(4, 600);
    let mut lease = r.p.acquire(&next, CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert_ne!(lease.slot, 2, "an empty slot goes before one that caches");
    r.write(&mut lease, &next, 600, 0xDD).unwrap();
    assert_eq!((r.p.stats().kv_slots_reclaimed, r.p.history(2).len()), (3, 0));
}

/// A slot that a request holds is never taken from, however the other one asks.
#[test]
fn a_request_at_work_keeps_its_memory_when_another_finds_none() {
    let mut r = Rig::new(2, chunks_of(768) + chunks_of(256));
    let (a, b) = (seq(1, 700), seq(2, 700));
    let mut works = r.p.acquire(&a, CachePolicy::UseAndStore, &mut r.b).unwrap();
    r.write(&mut works, &a, 700, 0xAA).unwrap();
    let mut starves = r.p.acquire(&b, CachePolicy::UseAndStore, &mut r.b).unwrap();
    r.write(&mut starves, &b, 200, 0xBB).unwrap();
    let before = r.mem.stats().committed_bytes;
    let refused = r.write(&mut starves, &b, 600, 0xBB);
    assert!(matches!(refused, Err(StateError::Backend(BackendError::OutOfMemory(_)))), "{refused:?}");
    assert_eq!((r.mem.stats().committed_bytes, r.committed(works.slot), r.p.stats().kv_slots_reclaimed), (before, 768, 0));
    assert!(r.holds(works.slot, 700, 0xAA) && r.holds(starves.slot, 200, 0xBB));
    // Its end gives the other what it needs.
    r.p.release_with_backend(starves, Outcome::Faulted, &mut r.b);
    r.p.ensure_kv(&works, 1000, &mut r.b).unwrap();
    assert!(r.holds(works.slot, 700, 0xAA));
    r.nothing_left_from(works.slot, 700);
}

/// The KV rows found their memory and the indexer keys did not: the rows give theirs back.
#[test]
fn a_slot_that_grows_in_part_is_as_it_was() {
    let rows_of = |positions: u64| (positions * ROW).div_ceil(CHUNK) * CHUNK;
    // For the rows of 512 positions, and not for one chunk of their keys.
    let mut r = Rig::new(1, rows_of(512) + CHUNK - 1);
    let tokens = seq(1, 600);
    let lease = r.p.acquire(&tokens, CachePolicy::UseAndStore, &mut r.b).unwrap();
    let refused = r.p.ensure_kv(&lease, 512, &mut r.b);
    assert!(matches!(refused, Err(StateError::Backend(BackendError::OutOfMemory(_)))), "{refused:?}");
    let mem = r.mem.stats();
    assert_eq!((r.committed(lease.slot), mem.committed_bytes, mem.chunks_committed, mem.chunks_released), (0, 0, 9, 9));
    assert_eq!(r.p.stats().kv_bytes_committed, 0);
    r.nothing_left_from(lease.slot, 0);
    // With a little more it fits, in memory that is zeros again.
    r.mem.set_budget(chunks_of(512));
    r.p.ensure_kv(&lease, 512, &mut r.b).unwrap();
    assert_eq!((r.committed(lease.slot), r.mem.stats().committed_bytes), (512, chunks_of(512)));
    r.nothing_left_from(lease.slot, 0);
}

/// Growth of a slot of three layers that is refused at each of its buffers in turn, from and to ends of chunks and
/// the middle of them: every buffer has the chunks it had, with what was in them. Asked again it is refused the
/// same way, with room it gets what it asked for, and all of it goes back.
#[test]
fn growth_refused_at_any_buffer_leaves_the_chunks_there_were() {
    // The last chunk of the rows is a short one.
    const POSITIONS: u64 = 1000;
    let geom = StateGeometry { kv_layers: 3, ..geom() };
    let (mut refused, mut left) = (0, vec![]);
    for (had, upto) in [(0, 250), (0, 512), (0, POSITIONS), (100, 200), (100, 250), (100, 512), (512, 700), (512, POSITIONS), (700, 900)] {
        for fails in 0..6 {
            let mut b = DemandBackend::new(ReferenceBackend::new(), CHUNK, u64::MAX);
            let mem = b.memory();
            let mut arena = Arena::new(&geom, POSITIONS, &mut b).unwrap();
            let parts: Vec<(Buf, u64)> = arena.layers.iter().flat_map(|&[rows, keys]| [(rows, ROW), (keys, KEY)]).collect();
            // The bytes a buffer has when its first positions do, in chunks, and those that growth adds.
            let there = |(buf, w): (Buf, u64), positions: u64| ((positions * w).div_ceil(CHUNK) * CHUNK).min(buf.bytes);
            let adds: Vec<u64> = parts.iter().map(|&p| there(p, upto) - there(p, had)).collect();
            if adds[fails] == 0 {
                // It cannot be refused what it does not ask for.
                continue;
            }
            // Up to `end` a buffer has memory, with `mark` in the first `marked` positions and zeros behind them.
            let holds = |b: &DemandBackend<ReferenceBackend>, end: u64, marked: u64| {
                parts.iter().all(|&p| {
                    let bytes = b.inner.mem().read(p.0.dev, there(p, end) as usize).unwrap();
                    let (marks, zeros) = bytes.split_at((marked * p.1) as usize);
                    marks.iter().all(|&x| x == 0xAB) && zeros.iter().all(|&x| x == 0)
                })
            };
            let runs = || parts.iter().map(|p| mem.committed(p.0.dev)).collect::<Vec<_>>();
            arena.ensure_positions(had, &mut b).unwrap();
            for &(buf, w) in &parts {
                b.write(buf.dev, &vec![0xAB; (had * w) as usize]).unwrap();
            }
            let (before, held) = (runs(), mem.stats().committed_bytes);
            assert_eq!(held, parts.iter().map(|&p| there(p, had)).sum::<u64>());
            // All that the buffers before this one need, and a byte less than it needs itself.
            mem.set_budget(held + adds[..=fails].iter().sum::<u64>() - 1);
            for attempt in 1..=2 {
                assert_eq!(arena.ensure_positions(upto, &mut b), Err(BackendError::OutOfMemory(adds[fails])));
                assert_eq!((arena.committed(), mem.stats().commits_refused), (had, attempt));
                assert!(holds(&b, had, had), "{had} to {upto}, refused at buffer {fails}: what was there");
                b.audit();
                if (runs(), mem.stats().committed_bytes) != (before.clone(), held) {
                    left.push((had, upto, fails, attempt, mem.stats().committed_bytes - held));
                }
            }
            refused += 1;
            // With the last byte of room for all of them.
            mem.set_budget(held + adds.iter().sum::<u64>());
            arena.ensure_positions(upto, &mut b).unwrap();
            assert_eq!((arena.committed(), mem.stats().committed_bytes), (upto, held + adds.iter().sum::<u64>()));
            assert!(holds(&b, upto, had), "{had} to {upto}: what was there, and zeros behind it");
            for &(buf, w) in &parts {
                b.write(buf.dev + had * w, &vec![0xCD; ((upto - had) * w) as usize]).unwrap();
            }
            arena.release_from(had, &mut b).unwrap();
            assert_eq!((arena.committed(), runs(), mem.stats().committed_bytes), (had, before, held));
            assert!(holds(&b, had, had));
            arena.release_from(0, &mut b).unwrap();
            let st = mem.stats();
            assert_eq!((arena.committed(), st.committed_bytes, st.chunks_released), (0, 0, st.chunks_committed));
            b.audit();
        }
    }
    assert_eq!(left, [], "had, asked for, refused at buffer, attempt, bytes left behind");
    // Nine growths and six buffers, but for the keys of three layers that need no new chunk from 100 to 200.
    assert_eq!(refused, 9 * 6 - 3);
}

/// What a refused growth took is there for the next one: for the same request, which is asked for less when there is
/// no room for the positions ahead of it, and for another slot.
#[test]
fn what_a_refused_growth_took_is_there_for_the_next_one() {
    // 200 positions fit exactly, in four chunks of rows and one of keys. The 256 that are tried first do not: five
    // chunks of rows find memory, and then the keys none.
    let fits = chunks_of(200);
    assert_eq!((fits, chunks_of(256)), (5 * CHUNK, 7 * CHUNK));
    let mut r = Rig::new(2, fits);
    let (a, b) = (seq(1, 600), seq(2, 200));
    let refused = r.p.acquire(&a, CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert!(matches!(r.p.ensure_kv(&refused, 250, &mut r.b), Err(StateError::Backend(BackendError::OutOfMemory(_)))));
    assert_eq!((r.committed(refused.slot), r.mem.stats().committed_bytes), (0, 0));
    let mut lease = r.p.acquire(&b, CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert_ne!(lease.slot, refused.slot);
    r.write(&mut lease, &b, 200, 0xBB).unwrap();
    assert_eq!((r.committed(lease.slot), r.mem.stats().committed_bytes, r.p.stats().kv_growth_refused), (200, fits, 1));
    assert!(r.holds(lease.slot, 200, 0xBB));
    r.p.release_with_backend(lease, Outcome::Faulted, &mut r.b);
    r.p.release_with_backend(refused, Outcome::Faulted, &mut r.b);
    assert_eq!(r.mem.stats().committed_bytes, 0);
}

/// A device that will not take back what a refused growth took is at fault, and that is what is said. What was there is as
/// it was, and what stays behind it is zeros that the next growth takes over.
#[test]
fn a_way_back_that_the_device_refuses_is_a_fault() {
    let mut b = DemandBackend::new(ReferenceBackend::new(), CHUNK, u64::MAX);
    let mem = b.memory();
    let mut arena = Arena::new(&geom(), CAPACITY, &mut b).unwrap();
    let [rows, keys] = arena.layers[0];
    let read = |b: &DemandBackend<ReferenceBackend>, from: u64, to: u64| b.inner.mem().read(rows.dev + from * ROW, ((to - from) * ROW) as usize).unwrap();
    arena.ensure_positions(100, &mut b).unwrap();
    b.write(rows.dev, &[0xAB; 100 * ROW as usize]).unwrap();
    let runs = |buf: Buf| mem.committed(buf.dev).iter().map(|r| (r.start, r.end)).collect::<Vec<_>>();
    let held = mem.stats().committed_bytes;
    assert_eq!(runs(rows), [(0, 2 * CHUNK)]);
    // Rows for 512 positions find memory and their keys do not; of the seven new chunks of rows the first two stay.
    mem.set_budget(chunks_of(512) - 1);
    mem.refuse_releases(2);
    let refused = arena.ensure_positions(512, &mut b);
    assert_eq!((arena.committed(), mem.stats().committed_bytes), (100, held + 2 * CHUNK));
    assert_eq!(runs(rows), [(0, 4 * CHUNK)]);
    assert!(read(&b, 0, 100).iter().all(|&x| x == 0xAB) && read(&b, 100, 4 * CHUNK / ROW).iter().all(|&x| x == 0));
    assert!(matches!(refused, Err(BackendError::Device(_))), "{refused:?}");
    // The device is well again: no chunk is counted twice, and all of them go.
    mem.set_budget(chunks_of(512));
    arena.ensure_positions(512, &mut b).unwrap();
    assert_eq!(mem.stats().committed_bytes, chunks_of(512));
    assert!(read(&b, 100, 512).iter().all(|&x| x == 0));
    arena.release_from(0, &mut b).unwrap();
    let st = mem.stats();
    assert_eq!((st.committed_bytes, st.chunks_released, runs(keys)), (0, st.chunks_committed, vec![]));
}

/// Such a fault costs nobody's conversation: idle slots give their memory for a lack of it, and for nothing else.
#[test]
fn a_fault_on_the_way_back_takes_no_idle_conversation() {
    let mut r = Rig::new(2, u64::MAX);
    let idle = r.turn(&seq(1, 300), CachePolicy::UseAndStore, Outcome::Ok, 0, 0xAA).slot;
    let next = r.p.acquire(&seq(2, 400), CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert_ne!(next.slot, idle);
    // The rows of 512 positions and of 400 find memory beside it, and their keys do not.
    r.mem.set_budget(chunks_of(300) + chunks_of(400) - 1);
    r.mem.refuse_releases(1);
    let refused = r.p.ensure_kv(&next, 400, &mut r.b);
    assert_eq!((r.p.stats().kv_slots_reclaimed, r.p.stats().kv_growth_refused, r.p.history(idle).len()), (0, 0, 300), "{refused:?}");
    assert!(matches!(refused, Err(StateError::Backend(BackendError::Device(_)))), "{refused:?}");
    assert!(r.holds(idle, 300, 0xAA));
}

/// A fork that finds no memory for its copy ends before the lease begins: no slot is taken, and the slot it
/// would have copied from is whole.
#[test]
fn a_fork_without_memory_takes_no_slot() {
    let mut r = Rig::new(2, chunks_of(512) + CHUNK);
    let a = seq(1, 500);
    let from = r.turn(&a, CachePolicy::UseAndStore, Outcome::Ok, 0, 0xAA).slot;
    // The conversation goes on in its slot, and a second one begins like it.
    let goes_on = [&a[..], &seq(2, 10)[..]].concat();
    let held = r.p.acquire(&goes_on, CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert_eq!((held.slot, held.restored_to), (from, 448));
    let branch = [&a[..450], &seq(3, 10)[..]].concat();
    let refused = r.p.acquire(&branch, CachePolicy::UseAndStore, &mut r.b);
    assert!(matches!(refused, Err(StateError::Backend(BackendError::OutOfMemory(_)))), "{refused:?}");
    let st = r.p.stats();
    assert_eq!((st.slots_leased, st.forks, st.kv_growth_refused), (1, 0, 1));
    assert_eq!((r.p.history(from).len(), r.committed(from), r.committed(1 - from)), (448, 448, 0));
    assert!(r.holds(from, 448, 0xAA));
    // With memory it is a fork like any other.
    r.mem.set_budget(u64::MAX);
    let lease = r.p.acquire(&branch, CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert_eq!((lease.slot, lease.restored_to, r.p.stats().forks), (1 - from, 448, 1));
    assert!(r.holds(lease.slot, 448, 0xAA));
    r.nothing_left_from(lease.slot, 448);
}

/// A copy that finds no memory is not made. The request resumes in the slot that has the prefix, as it would
/// if there were no other slot, and the slot it would have been copied into caches what it did.
#[test]
fn a_fork_without_memory_resumes_where_the_prefix_is() {
    let mut r = Rig::new(2, chunks_of(300) + chunks_of(60));
    let (c, a) = (seq(3, 60), seq(1, 300));
    let other = r.turn(&c, CachePolicy::UseAndStore, Outcome::Ok, 0, 0xCC).slot;
    let from = r.turn(&a, CachePolicy::UseAndStore, Outcome::Ok, 0, 0xAA).slot;
    assert_eq!(r.mem.stats().committed_bytes, chunks_of(300) + chunks_of(60));
    // Another conversation that begins like the second one: with memory, a copy into the older slot.
    let next = [&a[..200], &seq(2, 100)[..]].concat();
    let mut lease = r.p.acquire(&next, CachePolicy::UseAndStore, &mut r.b).unwrap();
    let st = r.p.stats();
    assert_eq!((lease.slot, lease.restored_to, st.forks, st.in_place, st.kv_slots_reclaimed), (from, 192, 0, 1, 0));
    assert_eq!((r.p.history(other), r.committed(other), r.committed(from)), (c.clone(), 60, 192));
    assert!(r.holds(other, 60, 0xCC) && r.holds(from, 192, 0xAA));
    r.nothing_left_from(from, 192);
    r.write(&mut lease, &next, 300, 0xBB).unwrap();
    r.b.audit();
}

/// The RAM tier is a budget taken whole, and what comes out of it finds memory in the slot first.
#[test]
fn the_ram_tier_is_not_on_demand_and_fills_a_slot_that_is() {
    let mut r = Rig::new(1, u64::MAX);
    r.p = r.p.with_ram_tier(1 << 20, &mut r.b).unwrap();
    assert_eq!(r.mem.buffers().len(), 2, "the tier's arena is no buffer on demand");
    let a = seq(1, 300);
    r.turn(&a, CachePolicy::UseAndStore, Outcome::Ok, 0, 0xAA);
    // Another conversation takes the slot; the first goes to the tier, and comes back from it.
    r.turn(&seq(2, 200), CachePolicy::UseAndStore, Outcome::Ok, 0, 0xBB);
    assert_eq!(r.mem.stats().committed_bytes, chunks_of(200));
    let again = [&a[..], &seq(3, 20)[..]].concat();
    let lease = r.p.acquire(&again, CachePolicy::UseAndStore, &mut r.b).unwrap();
    assert_eq!((lease.restored_to, lease.from, r.p.stats().tier.restores), (256, RestoreSource::Ram, 1));
    assert!(r.holds(lease.slot, 256, 0xAA) && r.committed(lease.slot) >= 256);
    r.nothing_left_from(lease.slot, 256);
    r.b.audit();
}

/// A prompt comes back to a conversation in the RAM tier, and its slot has to take the memory of an idle one. That one goes
/// into the tier too, which has no room for both: what is about to be read stays, though it was used longer ago.
#[test]
fn the_ram_tier_keeps_what_a_slot_is_about_to_read_while_that_finds_its_memory() {
    // Memory for one conversation of 300 tokens. In the tier it is four strips and a GDP state.
    let mut r = Rig::new(2, chunks_of(300));
    r.p = r.p.with_ram_tier(9 * FRAME, &mut r.b).unwrap();
    let (a, b) = (seq(1, 300), seq(2, 300));
    r.turn(&a, CachePolicy::UseAndStore, Outcome::Ok, 0, 0xAA);
    r.turn(&b, CachePolicy::UseAndStore, Outcome::Ok, 0, 0xBB);
    assert_eq!((r.p.ram_tier_prefixes(true), r.p.stats().kv_slots_reclaimed), (vec![a[..256].to_vec()], 1));
    let again = [&a[..], &seq(3, 20)[..]].concat();
    let lease = r.p.acquire(&again, CachePolicy::UseAndStore, &mut r.b).unwrap();
    let st = r.p.stats();
    assert_eq!((lease.restored_to, lease.from, st.kv_slots_reclaimed), (256, RestoreSource::Ram, 2));
    assert!(r.holds(lease.slot, 256, 0xAA));
    r.nothing_left_from(lease.slot, 256);
    // The other one found no room, and is gone.
    assert_eq!((r.p.ram_tier_prefixes(true), st.tier.refused, st.tier.evicted), (vec![a[..256].to_vec()], 1, 0));
    r.b.audit();
}

/// Memory for two slots of three. The third request takes that of an idle slot, and not of the one that is kept: the next
/// request of the other conversation hears that a slot gave it up.
#[test]
fn what_an_idle_slot_gives_its_memory_for_is_lost_from_a_slot() {
    use crate::telemetry::LossReason::{EvictedSlot, NeverSeen};
    let mut r = Rig::new(3, 2 * SLOT);
    let lost = |lease: &SlotLease| lease.known.and_then(|k| k.loss(lease.restored_to, CAPACITY)).unwrap().tokens;
    let mut main = r.p.acquire(&seq(1, CAPACITY as usize), CachePolicy::UseAndStore, &mut r.b).unwrap();
    r.p.retain(&main, &CacheRetention { priority: CachePriority::High, ..CacheRetention::default() });
    r.write(&mut main, &seq(1, CAPACITY as usize), CAPACITY, 0x11).unwrap();
    r.p.release_with_backend(main.clone(), Outcome::Ok, &mut r.b);
    let other = r.turn(&seq(2, CAPACITY as usize), CachePolicy::UseAndStore, Outcome::Ok, 0, 0x22);
    assert_eq!([lost(&main), lost(&other)].map(|l| l[NeverSeen as usize]), [1023; 2]);
    r.turn(&seq(3, CAPACITY as usize), CachePolicy::UseAndStore, Outcome::Ok, 0, 0x33);
    assert_eq!((r.committed(main.slot), r.committed(other.slot)), (CAPACITY, 0));
    let again = r.turn(&seq(2, CAPACITY as usize), CachePolicy::UseAndStore, Outcome::Ok, 0, 0x22);
    assert_eq!((again.restored_to, lost(&again)[EvictedSlot as usize]), (0, 1023));
}

/// The byte of token `t` at position `at`, in every element of its rows. None is a zero, [`UNCOMMITTED`] or [`DRAFT`].
fn byte_of(t: u32, at: usize) -> u8 {
    1 + (mix((at as u64) << 32 | t as u64) % 200) as u8
}
/// What a pass leaves behind the tokens that are committed.
const DRAFT: u8 = 0xEE;

impl Rig {
    /// One pass of a request: up to `rows` more of `tokens` committed, and `spare` positions of drafts behind them.
    fn pass(&mut self, lease: &mut SlotLease, tokens: &[u32], rows: usize, spare: u64) -> Result<(), StateError> {
        let from = self.p.history(lease.slot).len();
        let upto = (from + rows).min(tokens.len());
        self.p.ensure_kv(lease, upto as Position + spare, &mut self.b)?;
        for (buf, w) in self.parts(lease.slot) {
            let mut bytes: Vec<u8> = (from..upto).flat_map(|at| std::iter::repeat_n(byte_of(tokens[at], at), w as usize)).collect();
            bytes.extend(std::iter::repeat_n(DRAFT, (spare * w) as usize));
            self.b.write(buf.dev + from as u64 * w, &bytes).unwrap();
        }
        self.p.commit(lease, &tokens[from..upto], upto as Position);
        for at in (from / 64 + 1..=upto / 64).map(|g| g as Position * 64) {
            self.p.store_checkpoint(lease, at, CheckpointKind::Tail, 0, &mut self.b).unwrap();
        }
        self.b.audit();
        Ok(())
    }

    /// The rows that a request has so far are those of its own tokens.
    fn reads_its_own(&self, lease: &SlotLease, tokens: &[u32], what: &str) {
        let has = self.p.history(lease.slot);
        assert!(tokens.starts_with(&has), "{what}: the slot has {} tokens of somebody else", has.len());
        for (buf, w) in self.parts(lease.slot) {
            let bytes = self.read(buf.dev, has.len() as u64 * w);
            let wrong = bytes.chunks(w as usize).enumerate().position(|(at, row)| row.iter().any(|&b| b != byte_of(tokens[at], at)));
            assert_eq!(wrong, None, "{what}: a position of the {} it has in slot {}, in rows of {w} bytes", has.len(), lease.slot);
        }
    }
}

/// Requests that run side by side, begin like each other, leave in the middle and find no memory, in any order: each starts
/// from rows of its own prompt, and has all of its rows until it ends, whoever else wants memory. Of what they
/// leave nothing stands in the way of one that needs a whole slot. Every history runs without a RAM tier and with one that
/// is too small for all of them.
#[test]
fn whatever_runs_side_by_side_over_little_memory_every_request_has_its_own_rows() {
    let (mut refused, mut resumed, mut left, mut from_tier) = (0, 0, 0, 0);
    for (seed, tier) in (0..60).flat_map(|seed| [(seed, false), (seed, true)]) {
        let mut rng = Rng(mix(seed));
        let slots = 2 + rng.below(3);
        let mut r = Rig::new(slots as u32, SLOT + rng.below((slots - 1) * SLOT / 2));
        if tier {
            r.p = r.p.with_ram_tier((2 + Rng(mix(1_000 + seed)).below(40)) * FRAME, &mut r.b).unwrap();
        }
        let mut said: Vec<Vec<u32>> = vec![];
        let mut running: Vec<(SlotLease, Vec<u32>)> = vec![];
        for step in 0..80 {
            let what = format!("history {seed}, RAM tier: {tier}, step {step}");
            if (running.len() as u64) < slots && rng.one_in(2) {
                let mut tokens = if said.is_empty() || rng.one_in(3) { vec![] } else { said[rng.below(said.len() as u64) as usize].clone() };
                tokens.truncate(rng.below(tokens.len() as u64 + 1) as usize);
                tokens.extend(seq(step + 1, 1 + rng.below(CAPACITY) as usize));
                tokens.truncate(CAPACITY as usize - 8);
                match r.p.acquire_with(&tokens, CachePolicy::UseAndStore, true, seed % 3 == 0, &mut r.b) {
                    Ok(lease) => {
                        resumed += usize::from(!r.p.history(lease.slot).is_empty());
                        from_tier += usize::from(lease.from == RestoreSource::Ram);
                        running.push((lease, tokens));
                    }
                    Err(StateError::Backend(BackendError::OutOfMemory(_))) => refused += 1,
                    Err(e) => panic!("{what}: {e}"),
                }
            } else if !running.is_empty() {
                let i = rng.below(running.len() as u64) as usize;
                let (lease, tokens) = &mut running[i];
                let leaves = rng.one_in(24);
                let starves = !leaves && r.pass(lease, tokens, 1 + rng.below(200) as usize, rng.below(8)).is_err();
                r.reads_its_own(lease, tokens, &what);
                if leaves || starves || r.p.history(lease.slot).len() == tokens.len() {
                    (left, refused) = (left + usize::from(leaves), refused + usize::from(starves));
                    let (lease, tokens) = running.swap_remove(i);
                    if seed % 3 == 0 {
                        // Who goes on from this one leaves it in its slot, if there is memory for both.
                        r.p.retain(&lease, &CacheRetention { ttl: Some(Duration::from_secs(300)), ..Default::default() });
                    }
                    r.p.release_with_backend(lease, if leaves || starves { Outcome::Cancelled } else { Outcome::Ok }, &mut r.b);
                    said.push(tokens);
                }
            }
            r.b.audit();
            for (lease, tokens) in &running {
                r.reads_its_own(lease, tokens, &what);
            }
            if let Some(tier) = &r.p.tier {
                tier.check(&r.p.tree);
            }
        }
        for (lease, _) in running {
            r.p.release_with_backend(lease, Outcome::Cancelled, &mut r.b);
        }
        r.turn(&seq(1_000, CAPACITY as usize), CachePolicy::UseAndStore, Outcome::Ok, 0, 0xAA);
    }
    assert!(from_tier > 20, "{from_tier} resumed from the RAM tier");
    assert!(refused > 100 && resumed > 100 && left > 100, "{refused} refused, {resumed} resumed, {left} left");
}

#[test]
fn a_child_leaves_the_parent_in_its_slot_if_there_is_memory_for_both() {
    for (memory, forked) in [(chunks_of(512), false), (2 * chunks_of(512), true)] {
        let mut r = Rig::new(2, memory);
        let parent = seq(1, 321);
        let mut lease = r.p.acquire(&parent, CachePolicy::UseAndStore, &mut r.b).unwrap();
        r.p.retain(&lease, &CacheRetention { priority: CachePriority::High, ..Default::default() });
        r.write(&mut lease, &parent, 321, 42).unwrap();
        let slot = lease.slot;
        r.p.release_with_backend(lease, Outcome::Ok, &mut r.b);
        let child = r.p.acquire_with(&seq(1, 400), CachePolicy::UseAndStore, true, true, &mut r.b).unwrap();
        assert_eq!((child.slot != slot, child.restored_to), (forked, 320));
        assert!(r.holds(child.slot, 320, 42));
        r.p.release_with_backend(child, Outcome::Ok, &mut r.b);
        r.b.audit();
    }
}

#[test]
fn a_fault_while_a_child_asks_for_memory_is_not_taken_for_a_lack_of_it() {
    let mut r = Rig::new(2, 2 * chunks_of(512));
    let parent = seq(1, 321);
    let mut lease = r.p.acquire(&parent, CachePolicy::UseAndStore, &mut r.b).unwrap();
    r.p.retain(&lease, &CacheRetention { priority: CachePriority::High, ..Default::default() });
    r.write(&mut lease, &parent, 321, 42).unwrap();
    let slot = lease.slot;
    r.p.release_with_backend(lease, Outcome::Ok, &mut r.b);
    // The memory of the other slot cannot be written any more.
    let [(rows, _), _] = r.parts(1 - slot);
    r.b.inner.free(rows);
    let child = r.p.acquire_with(&seq(1, 400), CachePolicy::UseAndStore, true, true, &mut r.b);
    assert!(matches!(&child, Err(StateError::Backend(e)) if !matches!(e, BackendError::OutOfMemory(_))), "{child:?}");
    assert!(r.holds(slot, 321, 42));
}

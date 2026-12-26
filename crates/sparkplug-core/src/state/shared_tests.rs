//! The shared pool of KV pages (ADR-017, stage 2) in the state pool.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

use super::oracle::{mix, Rng};
use super::*;
use crate::reference::ReferenceBackend;

/// Set by [`the_tests_of_the_state_pool_pass_with_pages_in_place_of_arenas`] for the process it starts.
const INSTEAD: &str = "SPARKPLUG_TEST_PAGES_IN_PLACE_OF_ARENAS";

/// What a test pool with an arena per slot is given instead, when that variable is set: as many pages, and nothing
/// is published. Then every choice it makes is that of a pool with arenas.
pub(super) fn in_place_of_arenas(cfg: &PoolConfig) -> Option<KvPoolConfig> {
    let pages = cfg.slots.max(1) as u64 * cfg.capacity_tokens.div_ceil(PAGE);
    std::env::var_os(INSTEAD).map(|_| KvPoolConfig { positions: pages * PAGE, published: 0, quantum: 16 })
}

/// ADR-017 §11: every test of `state.rs` passes with the pool on. This runs them once more, in a process of their
/// own, where each pool they make has pages: those of the policy, of its hints, of what it says it lost, and of the random histories.
#[test]
fn the_tests_of_the_state_pool_pass_with_pages_in_place_of_arenas() {
    if std::env::var_os(INSTEAD).is_some() {
        return;
    }
    let mut run = std::process::Command::new(std::env::current_exe().unwrap());
    run.args(["state::tests::", "state::retain_tests::", "state::loss::", "state::oracle::"]).env(INSTEAD, "1");
    let out = run.output().unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{said}\n{}", String::from_utf8_lossy(&out.stderr));
    let passed = said.split("test result: ok. ").nth(1).and_then(|s| s.split(' ').next()).and_then(|n| n.parse::<u32>().ok());
    assert!(passed.is_some_and(|n| n > 40), "{said}");
}

/// Without GDP states: a conversation can be resumed wherever it ends.
fn geom() -> StateGeometry {
    StateGeometry { kv_layers: 2, kv_row_bytes: 8, index_key_bytes: 4, recurrent_bytes: 0, checkpoint_grid: 64, ring_entries: 4 }
}

fn cfg(slots: u32, capacity_tokens: u64) -> PoolConfig {
    PoolConfig { slots, capacity_tokens, checkpoint_budget: 0, turn_keep: 8 }
}

/// A cold admission or growth may spend only the unreserved pages; the fast fit test
/// must agree with the general page accounting even at its exact boundary.
#[test]
fn no_source_fit_leaves_other_reservations_intact() {
    for total in [8u32, 4_096, 8_192] {
        let mut b = ReferenceBackend::new();
        let mut p = HostStatePool::shared(geom(), cfg(4, total as u64 * PAGE), KvPoolConfig::of(total as u64 * PAGE), &mut b).unwrap();
        p.pages.as_mut().unwrap().pages.reserve(0, total - 1).unwrap();
        let counts = |p: &HostStatePool| {
            let kv = &p.pages.as_ref().unwrap().pages;
            (kv.available_pages(), kv.reserved_pages())
        };
        let before = counts(&p);
        assert_eq!(before, (1, total - 1));
        for needed in 0..=2 {
            let kv = p.pages.as_ref().unwrap();
            let legacy = kv.lacking(needed, None, &kv.going(None, &[])) == 0;
            assert_eq!(legacy, needed <= 1);
            assert_eq!(p.make_room(needed, None, None, &mut b).unwrap(), legacy);
            assert_eq!(counts(&p), before);
        }
    }
}

/// The figures of the ADR, §2: eight slots of half a million positions each, in the room of four.
#[test]
fn a_pool_takes_the_memory_of_its_pages_and_none_for_the_limit_of_a_slot() {
    let nano = StateGeometry { kv_layers: 9, kv_row_bytes: 528, index_key_bytes: 132, recurrent_bytes: 28_409_856, checkpoint_grid: 64, ring_entries: 4 };
    assert_eq!((KvPoolConfig::of(2_097_152).pages(), KvPoolConfig::of(2_097_152).bytes(&nano)), (8_192, 12_457_082_880));
    assert_eq!(KvPoolConfig::of(4_194_304).bytes(&nano), 24_914_165_760);
    assert_eq!(KvPoolConfig::of(1).bytes(&nano), 1_520_640, "whole pages");
    // What the plan says is what a pool takes: the rows, a table a slot, and the rings.
    let mut b = ReferenceBackend::new();
    let pool = KvPoolConfig::of(10_000);
    let p = HostStatePool::shared(geom(), cfg(8, 524_288), pool, &mut b).unwrap();
    let s = p.stats();
    assert_eq!((s.kv_bytes_reserved, s.pages.total, s.pages.free), (pool.bytes(&geom()), 40, 40));
    assert_eq!(KvPoolConfig::table_bytes(8, 524_288), 65_536);
    assert_eq!(b.mem().allocated_bytes(), pool.bytes(&geom()) + 65_536 + s.ring_bytes);
}

/// The host holds tables for published conversations too. Keep the checkpoint count of the
/// default budget with tiny records and exercise the last entry of the last device table.
#[test]
fn the_native_window_publishes_the_last_table_entry() {
    let g = StateGeometry { recurrent_bytes: 1, ..geom() };
    let mut previous = 0;
    for (capacity_tokens, stride) in [(524_288, 2048u32), (1_048_576, 4096)] {
        let c = PoolConfig { checkpoint_budget: (4 << 30) / 28_409_856, ..cfg(8, capacity_tokens) };
        let mut b = ReferenceBackend::new();
        let mut p = HostStatePool::shared(g, c, KvPoolConfig::of(2_097_152), &mut b).unwrap();
        let kv = p.pages.as_mut().unwrap();
        assert_eq!(kv.pages.table_stride(), stride);
        assert_eq!(kv.pages.slot_tables().len(), (8 + 151 + 1) * stride as usize);
        let device = KvPoolConfig::table_bytes(8, capacity_tokens);
        assert_eq!(device, 8 * u64::from(stride) * 4);
        let allocated = b.mem().allocated_bytes();
        if previous != 0 {
            assert_eq!(allocated - previous, 65_536);
        }
        previous = allocated;
        kv.pages.ensure_capacity_for_pos(7, capacity_tokens - 1).unwrap();
        kv.publish_table(7, &mut b).unwrap();
        assert_eq!(b.mem().read(kv.table(0) + device - 4, 4).unwrap(), (stride - 1).to_le_bytes());
        assert!(b.mem().read(kv.table(0) + device, 4).is_err());
    }
}

/// A conversation of the model, by the stream its tokens come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Talk {
    id: u32,
    len: Position,
    used: u64,
    /// Rank and end of its hint, by the clock; `None` without one.
    hint: Option<(CachePriority, u64)>,
    /// It came back once and all of it was gone.
    displaced: bool,
    /// When its last request ended.
    ended: u64,
}

/// A request of the model that runs, with the pages it has and those it was promised.
#[derive(Debug, Clone, Copy)]
struct Run {
    talk: Talk,
    has: u32,
    promised: u32,
    /// Its hint keeps something from others.
    holds: bool,
}

#[derive(Debug, Clone, Copy)]
enum Place {
    Empty,
    Idle(Talk),
    Runs(Run),
}

/// ADR-017 §6 in as few words as it can be said, for conversations that share nothing: pages are numbers, and an idle
/// conversation has as many as its tokens fill.
struct Model {
    total: u32,
    capacity: Position,
    quantum: u32,
    published: usize,
    slots: Vec<Place>,
    behind: Vec<Talk>,
    now: u64,
    /// A request has given a hint: from then on the pool looks at the clock.
    hinted: bool,
}

fn pages(len: Position) -> u32 {
    len.div_ceil(PAGE) as u32
}

impl Model {
    /// The smaller goes first.
    fn order(&self, t: &Talk) -> (u8, u64, u64) {
        let lives = |t: &Talk| t.hint.filter(|h| self.now < h.1);
        let holds = |t: &Talk| lives(t).is_some_and(|h| h.0 != CachePriority::Low);
        let hints = || self.idle().iter().any(holds) || self.slots.iter().any(|p| matches!(p, Place::Runs(r) if r.holds));
        let at_work = || t.displaced && self.now < t.ended + 60 && hints();
        match lives(t) {
            Some((CachePriority::Low, until)) => (0, until, t.used),
            Some((CachePriority::High, until)) => (4, until, t.used),
            _ if at_work() => (3, 0, t.used),
            Some((CachePriority::Normal, until)) => (2, until, t.used),
            None => (1, 0, t.used),
        }
    }

    fn idle(&self) -> Vec<Talk> {
        let of = |p: &Place| if let Place::Idle(t) = p { Some(*t) } else { None };
        self.slots.iter().filter_map(of).chain(self.behind.iter().copied()).collect()
    }

    fn left(&self) -> u32 {
        let of = |p: &Place| if let Place::Runs(r) = p { r.has + r.promised } else { 0 };
        self.total - self.slots.iter().map(of).sum::<u32>() - self.idle().iter().map(|t| pages(t.len)).sum::<u32>()
    }

    fn drop(&mut self, t: Talk) {
        self.behind.retain(|b| b.id != t.id);
        for p in self.slots.iter_mut().filter(|p| matches!(p, Place::Idle(i) if i.id == t.id)) {
            *p = Place::Empty;
        }
    }

    /// Gives up idle conversations until `wanted` pages are left, but for `spare`; none if that is not enough.
    fn make_room(&mut self, wanted: u32, spare: Option<u32>) -> bool {
        let idle = |m: &Model| m.idle().into_iter().filter(|t| Some(t.id) != spare).collect::<Vec<_>>();
        if self.left() + idle(self).iter().map(|t| pages(t.len)).sum::<u32>() < wanted {
            return false;
        }
        while self.left() < wanted {
            // One at a time: with the last hint goes the reason to look at who is at work.
            let Some(first) = idle(self).into_iter().min_by_key(|t| self.order(t)) else { return false };
            self.drop(first);
        }
        true
    }

    /// A prompt of `len` tokens that goes on from all of conversation `id`, which had got to `had`, if that is still
    /// there. Says in which slot.
    fn open(&mut self, id: u32, had: Position, len: Position, used: u64) -> Option<usize> {
        let known = self.idle().into_iter().find(|t| t.id == id);
        let least = pages(len + 1);
        let wanted = least.max((least + self.quantum).min(self.total).min(pages(self.capacity)));
        let has = known.map_or(0, |t| pages(t.len));
        if !self.make_room(wanted.saturating_sub(has), Some(id)) {
            return None;
        }
        let order = |p: &Place| match p {
            Place::Empty => Some((0, 0, 0)),
            Place::Idle(t) => Some(self.order(t)),
            Place::Runs(_) => None,
        };
        let there = self.slots.iter().position(|p| matches!(p, Place::Idle(t) if t.id == id));
        let slot = there.or_else(|| (0..self.slots.len()).filter(|&i| order(&self.slots[i]).is_some()).min_by_key(|&i| order(&self.slots[i])))?;
        if let (None, Place::Idle(t)) = (there, self.slots[slot]) {
            // It stays without a slot.
            self.behind.push(t);
        }
        self.behind.retain(|t| t.id != id);
        let displaced = known.map_or(2 * had > len, |t| t.displaced);
        let talk = Talk { id, len: known.map_or(0, |t| t.len), used, hint: None, displaced, ended: 0 };
        self.slots[slot] = Place::Runs(Run { talk, has, promised: wanted.saturating_sub(has), holds: false });
        if self.behind.len() > self.published {
            let first = self.behind.iter().min_by_key(|t| self.order(t)).copied()?;
            self.behind.retain(|t| t.id != first.id);
        }
        Some(slot)
    }

    /// The request in `slot` is about to write up to `upto`.
    fn grow(&mut self, slot: usize, upto: Position) -> bool {
        let Place::Runs(run) = self.slots[slot] else { return false };
        let (needed, left) = (pages(upto).saturating_sub(run.has), pages(self.capacity) - run.has);
        let mut promised = run.promised;
        if needed > promised {
            let more = [needed.max(self.quantum.min(left)) - promised, needed - promised];
            let Some(got) = more.into_iter().find(|&more| self.make_room(more, None)) else { return false };
            promised += got;
        }
        self.slots[slot] = Place::Runs(Run { has: run.has + needed, promised: promised - needed, ..run });
        true
    }
}

/// Who starts, who waits, who is given up and who grows is what the model says, in random schedules with hints that run
/// out: and as the model counts pages, none is lost.
#[test]
fn who_starts_and_who_goes_is_what_the_model_says() {
    const CAPACITY: Position = 2_048;
    let (mut refused, mut starved, mut gone, mut resumed, mut taken_up) = (0, 0, 0, 0, 0);
    let (mut came_back, mut forgotten) = (0, 0);
    for seed in 0..400u64 {
        let mut rng = Rng(mix(seed));
        let (slots, total) = (1 + rng.below(4) as u32, 2 + rng.below(30) as u32);
        let pool = KvPoolConfig { positions: total as u64 * PAGE, published: rng.pick(&[0, 1, 2, 9]), quantum: rng.pick(&[0, 1, 3, 16]) };
        let (mut b, time) = (ReferenceBackend::new(), Arc::new(AtomicU64::new(1)));
        let clock = time.clone();
        let p = HostStatePool::shared(geom(), cfg(slots, CAPACITY), pool, &mut b).unwrap();
        let mut p = p.with_retention_clock(RetentionClock::from_fn(move || Duration::from_secs(clock.load(Relaxed))));
        let published = pool.published.min(total) as usize;
        let mut m = Model {
            total,
            capacity: CAPACITY,
            quantum: pool.quantum,
            published,
            slots: vec![Place::Empty; slots as usize],
            behind: vec![],
            now: 1,
            hinted: false,
        };
        type Hint = Option<(CachePriority, u64)>;
        let mut running: Vec<(SlotLease, u32, Hint)> = vec![];
        // As far as each conversation got, whether anything of it is there or not.
        let mut said: Vec<Position> = vec![];
        let tokens = |id: u32, from: Position, to: Position| (from..to).map(|i| id * 10_000 + i as u32).collect::<Vec<TokenId>>();
        for step in 0..150u64 {
            m.now += rng.below(3);
            time.store(m.now, Relaxed);
            let what = format!("seed {seed}, step {step}");
            if (running.len() as u32) < slots && (running.is_empty() || rng.one_in(3)) {
                let idle: Vec<u32> = (0..said.len() as u32).filter(|&id| !running.iter().any(|r| r.1 == id)).collect();
                let id = if idle.is_empty() || rng.one_in(3) { said.len() as u32 } else { rng.pick(&idle) };
                if id == said.len() as u32 {
                    said.push(0);
                }
                let len = (said[id as usize] + 1 + rng.below(rng.0 % 900 + 1)).min(CAPACITY - 1);
                if len <= said[id as usize] {
                    continue;
                }
                let before = m.idle();
                let want = m.open(id, said[id as usize], len, 1_000_000 + step);
                let got = p.acquire(&tokens(id, 0, len), CachePolicy::UseAndStore, &mut b);
                let (Some(slot), Ok(mut lease)) = (want, got.clone()) else {
                    assert!(want.is_none() && matches!(got, Err(StateError::NoPages { .. })), "{what}: {want:?}, {got:?}");
                    assert!(!running.is_empty() || pages(len + 1) > total, "{what}: nobody runs, and a prompt of {len} waits");
                    refused += 1;
                    continue;
                };
                let known = before.iter().find(|t| t.id == id).map_or(0, |t| t.len);
                assert_eq!((lease.slot as usize, lease.restored_to), (slot, known), "{what}");
                resumed += (known > 0) as u32;
                gone += before.len().saturating_sub(m.idle().len() + (known > 0) as usize);
                // The table of what was lost may have forgotten this one, and never says of one that it was here if it was not.
                let Place::Runs(run) = &mut m.slots[slot] else { panic!("{what}") };
                let remembered = p.slots[slot].displaced;
                assert!(run.talk.displaced || !remembered, "{what}: nothing of it was lost");
                came_back += run.talk.displaced as u32;
                forgotten += (run.talk.displaced != remembered) as u32;
                run.talk.displaced = remembered;
                let hint = rng.one_in(3).then(|| (rng.pick(&[CachePriority::Low, CachePriority::Normal, CachePriority::High]), 1 + rng.below(40)));
                if let Some((priority, ttl)) = hint {
                    p.retain(&lease, &CacheRetention { key: Some(CacheKey(id as u64)), priority, ttl: Some(Duration::from_secs(ttl)) });
                    m.hinted = true;
                    let Place::Runs(run) = &mut m.slots[slot] else { panic!("{what}") };
                    run.holds = priority != CachePriority::Low && run.has <= total / 2;
                }
                assert!(m.grow(slot, len), "{what}: a request that started lacks a page of its prompt");
                p.ensure_kv(&lease, len, &mut b).unwrap();
                p.commit(&mut lease, &tokens(id, known, len), len);
                said[id as usize] = len;
                running.push((lease, id, hint));
            } else if !running.is_empty() {
                let i = rng.below(running.len() as u64) as usize;
                let (id, slot) = (running[i].1, running[i].0.slot as usize);
                // A window of drafts, of which some are kept.
                let (from, window) = (said[id as usize], 1 + rng.below(400));
                let fits = from + window <= CAPACITY;
                let grown = fits && m.grow(slot, from + window);
                if fits {
                    assert_eq!(p.ensure_kv(&running[i].0, from + window, &mut b).is_ok(), grown, "{what}");
                    starved += !grown as u32;
                }
                if grown {
                    let kept = from + 1 + rng.below(window);
                    p.commit(&mut running[i].0, &tokens(id, from, kept), kept);
                    said[id as usize] = kept;
                }
                if !grown || rng.one_in(3) {
                    let (lease, id, hint) = running.swap_remove(i);
                    p.release(lease, Outcome::Ok);
                    let (len, Place::Runs(run)) = (said[id as usize], m.slots[slot]) else { panic!("{what}") };
                    // One that has more than half of the pool to itself keeps no hint.
                    let hint = hint.filter(|h| h.0 == CachePriority::Low || pages(len) <= total / 2).map(|(rank, ttl)| (rank, m.now + ttl));
                    m.slots[slot] = Place::Idle(Talk { len, hint, ended: if m.hinted { m.now } else { 0 }, ..run.talk });
                }
            }
            // The same conversations, in the same places, and the same pages left.
            let of = |t: &Talk| (t.id, t.len);
            let there = |i: u32| p.history(i).first().map(|t| (t / 10_000, p.history(i).len() as Position));
            for (i, place) in m.slots.iter().enumerate() {
                if let Place::Idle(t) = place {
                    assert_eq!(there(i as SlotId), Some(of(t)), "{what}: slot {i}");
                }
            }
            let mut behind: Vec<_> = (slots..slots + published as u32 + 1).filter_map(there).collect();
            let mut want: Vec<_> = m.behind.iter().map(of).collect();
            behind.sort_unstable();
            want.sort_unstable();
            assert_eq!(behind, want, "{what}: published");
            taken_up += want.len();
            let s = p.stats().pages;
            assert_eq!((s.free - s.reserved, s.published as usize), (m.left(), want.len()), "{what}: {s:?}");
        }
    }
    println!("model: {refused} waited, {starved} ended for want of a page, {gone} given up, {resumed} resumed, {came_back} came back to nothing, {forgotten} of them not known");
    assert!([refused, starved, resumed].iter().all(|&n| n > 200) && gone > 200 && taken_up > 200, "{refused} {starved} {gone} {resumed} {taken_up}");
    assert!(came_back > 200 && forgotten * 20 < came_back, "{came_back} {forgotten}");
}

/// One group keeps no more than half of the pages by its hints: the one used longest ago gives way.
#[test]
fn a_group_holds_half_of_the_pages_and_no_more() {
    let mut b = ReferenceBackend::new();
    let mut p = HostStatePool::shared(geom(), cfg(1, 4_096), KvPoolConfig { quantum: 0, ..KvPoolConfig::of(16 * PAGE) }, &mut b).unwrap();
    let hint = CacheRetention { key: Some(CacheKey(1)), priority: CachePriority::High, ttl: None };
    let mut turn = |p: &mut HostStatePool, id: u32, pages: u64, hint: Option<&CacheRetention>| {
        let prompt: Vec<TokenId> = (0..(pages * PAGE) as u32 - 1).map(|i| id * 10_000 + i).collect();
        let mut lease = p.acquire(&prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        hint.into_iter().for_each(|hint| p.retain(&lease, hint));
        let from = lease.restored_to;
        p.ensure_kv(&lease, prompt.len() as Position, &mut b).unwrap();
        p.commit(&mut lease, &prompt[from as usize..], prompt.len() as Position);
        p.release(lease, Outcome::Ok);
        from
    };
    let holds = |p: &HostStatePool, id: u32| (0..p.slots.len() as SlotId).any(|i| p.history(i).first() == Some(&(id * 10_000)));
    // Five and four pages are more than half of sixteen.
    turn(&mut p, 1, 5, Some(&hint));
    turn(&mut p, 2, 4, Some(&hint));
    turn(&mut p, 3, 4, None);
    turn(&mut p, 4, 4, None);
    assert_eq!([1, 2, 3, 4].map(|id| holds(&p, id)), [false, true, true, true], "the first has lost its hint, and is the oldest");
    turn(&mut p, 5, 5, None);
    assert_eq!([2, 3, 4, 5].map(|id| holds(&p, id)), [true, false, true, true], "the second has not");
    assert_eq!(p.stats().pages.evicted, 2);
}

/// Pages that several conversations of a group have in common are one time in its half: agents with the same instructions
/// all keep what they asked for.
#[test]
fn what_a_group_has_in_common_counts_once() {
    let mut b = ReferenceBackend::new();
    let mut p = HostStatePool::shared(geom(), cfg(1, 4_096), KvPoolConfig { quantum: 0, ..KvPoolConfig::of(16 * PAGE) }, &mut b).unwrap();
    let hint = CacheRetention { key: Some(CacheKey(1)), priority: CachePriority::High, ttl: None };
    let mut turn = |p: &mut HostStatePool, prompt: &[TokenId], hint: Option<&CacheRetention>| {
        let mut lease = p.acquire(prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        hint.into_iter().for_each(|hint| p.retain(&lease, hint));
        let from = lease.restored_to;
        p.ensure_kv(&lease, prompt.len() as Position, &mut b).unwrap();
        p.commit(&mut lease, &prompt[from as usize..], prompt.len() as Position);
        p.release(lease, Outcome::Ok);
        from
    };
    let text = |id: u32, pages: u64| (0..(pages * PAGE) as u32).map(|i| id * 10_000 + i).collect::<Vec<TokenId>>();
    // Three agents, each with a page of its own behind the same four: seven pages, and not fifteen.
    let agents = [2, 3, 4].map(|id| [text(1, 4), text(id, 1)].concat());
    for agent in &agents {
        turn(&mut p, agent, Some(&hint));
    }
    assert_eq!(p.stats().pages.total - p.stats().pages.free, 7);
    // Others without a hint need more than there is, one after the other.
    for id in 5..9 {
        turn(&mut p, &text(id, 5), None);
    }
    for agent in agents {
        assert_eq!(turn(&mut p, &agent, Some(&hint)), 5 * PAGE - 1, "it goes on where it was");
    }
}

/// What an engine is told before a request gets its slot is where it then resumes, also from a conversation that has
/// none, and that costs no copy.
#[test]
fn a_published_conversation_is_offered_and_taken_up() {
    let mut b = ReferenceBackend::new();
    let mut p = HostStatePool::shared(geom(), cfg(1, 4_096), KvPoolConfig::of(64 * PAGE), &mut b).unwrap();
    let text = |id: u32, n: u32| (0..n).map(|i| id * 10_000 + i).collect::<Vec<TokenId>>();
    let mut turn = |p: &mut HostStatePool, prompt: &[TokenId]| {
        let offered = p.beyond_slots(prompt, 0, true);
        let mut lease = p.acquire(prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        p.ensure_kv(&lease, prompt.len() as Position, &mut b).unwrap();
        let from = lease.restored_to;
        p.commit(&mut lease, &prompt[from as usize..], prompt.len() as Position);
        p.release(lease, Outcome::Ok);
        (offered, from)
    };
    assert_eq!(turn(&mut p, &text(1, 700)), (None, 0));
    assert_eq!(turn(&mut p, &text(2, 300)), (None, 0));
    assert_eq!(turn(&mut p, &text(1, 900)), (Some(700), 700), "it goes on where it was");
    let s = p.stats();
    assert_eq!((s.pages.copies, s.forks, s.in_place, s.pages.published), (0, 0, 1, 1));
    // Another one that begins alike takes the pages, and copies the one where they part.
    let other = [&text(1, 600)[..], &text(3, 100)].concat();
    assert_eq!(turn(&mut p, &other).1, 600);
    assert_eq!((p.stats().pages.copies, p.stats().forks, p.stats().pages.shared), (1, 1, 2));
    let other = [&text(1, 270)[..], &text(4, 1_000)].concat();
    assert_eq!(turn(&mut p, &other).1, 270);
    let s = p.stats();
    assert_eq!((s.pages.copies, s.forks, s.pages.shared, s.pages.published), (2, 2, 2, 3));
}

/// Giving up a conversation of which a running request has every page helps nobody: it stays, and a newer one goes.
#[test]
fn a_conversation_whose_pages_a_running_request_has_is_not_given_up_for_them() {
    let mut b = ReferenceBackend::new();
    let pool = KvPoolConfig { quantum: 0, ..KvPoolConfig::of(5 * PAGE) };
    // Nothing is continued in place: whatever begins like another conversation shares its pages.
    let mut p = HostStatePool::shared(geom(), cfg(2, 4_096), pool, &mut b).unwrap().with_policy(0, 2.0);
    let text = |id: u32, n: u32| (0..n).map(|i| id * 10_000 + i).collect::<Vec<TokenId>>();
    let open = |p: &mut HostStatePool, prompt: &[TokenId], b: &mut ReferenceBackend| {
        let mut lease = p.acquire(prompt, CachePolicy::UseAndStore, b).unwrap();
        p.ensure_kv(&lease, prompt.len() as Position, b).unwrap();
        let from = lease.restored_to as usize;
        p.commit(&mut lease, &prompt[from..], prompt.len() as Position);
        lease
    };
    let first = open(&mut p, &text(1, 512), &mut b);
    p.release(first, Outcome::Ok);
    let runs = open(&mut p, &[text(1, 512), text(3, 100)].concat(), &mut b);
    assert_eq!((runs.restored_to, p.stats().pages.shared, p.stats().pages.free), (512, 2, 2));
    let second = open(&mut p, &text(2, 300), &mut b);
    p.release(second, Outcome::Ok);
    p.ensure_kv(&runs, 800, &mut b).unwrap();
    let there = |id: u32| (0..p.slots.len() as SlotId).any(|i| i != runs.slot && p.history(i).first() == Some(&(id * 10_000)));
    assert_eq!((there(1), there(2)), (true, false));
}

/// Every request looks at each place for a conversation without a slot. A budget of very many checkpoints, as small GDP
/// states have, does not make as many places.
#[test]
fn there_are_no_more_places_for_conversations_than_pages() {
    let mut b = ReferenceBackend::new();
    let geom = StateGeometry { recurrent_bytes: 16, ..geom() };
    for (records, pool, places) in [(100_000, 8, 8), (5, 8, 5)] {
        let cfg = PoolConfig { checkpoint_budget: records * 16, ..cfg(2, 4_096) };
        let p = HostStatePool::shared(geom, cfg, KvPoolConfig::of(pool * PAGE), &mut b).unwrap();
        // Two slots, the places, and one that is always empty.
        assert_eq!((p.published, p.slots.len() as u64), (places as usize, 2 + places + 1), "{records} checkpoints");
    }
}

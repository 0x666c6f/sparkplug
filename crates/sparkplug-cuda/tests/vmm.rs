//! The books of memory on demand (`sparkplug_cuda::vmm`) under the load they are for: the KV rows and indexer keys
//! of slots that grow with their requests and give back what they no longer use, over a device with less memory
//! than they have reserved. No device is needed: `MockVmm` is host memory, strict about its chunks, and panics on
//! any access to memory that is not there.
use sparkplug_core::backend::{Buf, DemandMemoryStats, MemClass};
use sparkplug_core::error::BackendError;
use sparkplug_cuda::vmm::{MockCall, MockVmm, Slabs, VmmOps, UNMAPPED};

const CHUNK: u64 = 1024;
/// Bytes of a position in the two buffers of a layer. Neither divides a chunk.
const WIDTHS: [u64; 2] = [72, 20];
const CAPACITY: u64 = 400;

/// What `Arena` keeps of a slot: per layer its KV rows and its indexer keys, and the positions that have memory.
struct Slot {
    parts: Vec<(Buf, u64)>,
    committed: u64,
}

impl Slot {
    fn new(s: &mut Slabs, m: &mut MockVmm, layers: usize) -> Slot {
        let part = |w: u64, s: &mut Slabs, m: &mut MockVmm| (s.reserve(m, CAPACITY * w, MemClass::State).unwrap(), w);
        Slot { parts: (0..layers).flat_map(|_| WIDTHS).map(|w| part(w, s, m)).collect(), committed: 0 }
    }

    /// `Arena::ensure_positions`: memory for positions `[0, upto)` of every buffer, or of none.
    fn ensure(&mut self, s: &mut Slabs, m: &mut MockVmm, upto: u64) -> Result<(), BackendError> {
        if upto <= self.committed {
            return Ok(());
        }
        for (i, &(buf, w)) in self.parts.iter().enumerate() {
            if let Err(e) = s.commit(m, buf, 0, upto * w) {
                for &(done, w) in &self.parts[..i] {
                    s.release(m, done, self.committed * w, (upto - self.committed) * w).unwrap();
                }
                return Err(e);
            }
        }
        self.committed = upto;
        Ok(())
    }

    /// `Arena::release_from`: the chunks behind position `from` go, and what stays behind it is zeros.
    fn release_from(&mut self, s: &mut Slabs, m: &mut MockVmm, from: u64) {
        let held = self.committed;
        self.committed = from.min(held);
        for &(buf, w) in &self.parts {
            s.release(m, buf, from * w, buf.bytes - from * w).unwrap();
            if from < held {
                s.zero(m, buf, from * w, (held - from) * w).unwrap();
            }
        }
    }

    /// A request writes `mark` into positions `[from, upto)`.
    fn write(&self, m: &mut MockVmm, from: u64, upto: u64, mark: u8) {
        for &(buf, w) in &self.parts {
            m.write(buf.dev + from * w, &vec![mark; ((upto - from) * w) as usize]);
        }
    }

    fn holds(&self, m: &MockVmm, upto: u64, mark: u8) -> bool {
        self.parts.iter().all(|&(buf, w)| m.read(buf.dev, upto * w).iter().all(|&b| b == mark))
    }

    /// Behind position `from` there is nothing a request wrote: zeros, or no memory.
    fn nothing_from(&self, m: &MockVmm, from: u64) -> bool {
        self.parts.iter().all(|&(buf, w)| m.peek(buf.dev + from * w, buf.bytes - from * w).iter().all(|&b| b == 0 || b == UNMAPPED))
    }
}

/// Chunks of memory under the first `positions` positions of a slot of `layers` layers.
fn chunks(positions: u64, layers: u64) -> u64 {
    layers * WIDTHS.iter().map(|w| (positions * w).div_ceil(CHUNK)).sum::<u64>()
}

#[test]
fn a_slot_has_memory_for_what_its_request_reached() {
    let (mut s, mut m) = (Slabs::new(), MockVmm::new(CHUNK, u64::MAX));
    let mut slot = Slot::new(&mut s, &mut m, 3);
    let st = s.stats();
    assert_eq!((st.reserved_bytes, st.committed_bytes, m.in_use()), (chunks(CAPACITY, 3) * CHUNK, 0, 0));
    for (upto, mark) in [(10, 1), (11, 2), (100, 3), (101, 4), (400, 5)] {
        let from = slot.committed;
        slot.ensure(&mut s, &mut m, upto).unwrap();
        assert_eq!((s.stats().committed_bytes, m.in_use()), (chunks(upto, 3) * CHUNK, chunks(upto, 3) * CHUNK), "{upto} positions");
        assert!(slot.nothing_from(&m, from), "new memory at {from} is zeros");
        slot.write(&mut m, from, upto, mark);
    }
    assert_eq!(s.stats().committed_bytes, s.stats().reserved_bytes);
}

/// The next request resumes at a position in the middle of a chunk. The chunk stays, with the rows in front of
/// the position; the rows behind it are zeros; and every later chunk is the device's again.
#[test]
fn what_a_request_leaves_behind_its_prefix_is_gone_for_the_next() {
    let (mut s, mut m) = (Slabs::new(), MockVmm::new(CHUNK, u64::MAX));
    let mut slot = Slot::new(&mut s, &mut m, 2);
    for from in [0, 1, 14, 15, 100, 199, 200, 399, 400] {
        slot.ensure(&mut s, &mut m, CAPACITY).unwrap();
        slot.write(&mut m, 0, CAPACITY, 0xEE);
        slot.release_from(&mut s, &mut m, from);
        assert!(slot.holds(&m, from, 0xEE), "the first {from} positions are the request's");
        assert!(slot.nothing_from(&m, from), "behind position {from} nothing is");
        assert_eq!(m.in_use(), chunks(from, 2) * CHUNK, "from {from}");
        assert_eq!(s.stats().committed_bytes, m.in_use());
        // And it comes back as zeros.
        slot.ensure(&mut s, &mut m, CAPACITY).unwrap();
        assert!(slot.holds(&m, from, 0xEE) && slot.nothing_from(&m, from), "from {from}");
    }
}

/// One slot grows until the device has no more. Its last step is refused whole, in every buffer, and the other
/// slot has every byte it had; when that one gives its memory back, the first goes on.
#[test]
fn a_slot_that_finds_no_memory_takes_nothing_and_no_other_slot_loses_any() {
    let (mut s, mut m) = (Slabs::new(), MockVmm::new(CHUNK, 0));
    let [mut a, mut b] = [0, 1].map(|_| Slot::new(&mut s, &mut m, 2));
    // Room for 150 positions of one and 100 of the other, and for the rows of a few more, not their keys.
    m.budget = (chunks(150, 2) + chunks(100, 2) + 2) * CHUNK;
    a.ensure(&mut s, &mut m, 150).unwrap();
    a.write(&mut m, 0, 150, 0xAA);
    b.ensure(&mut s, &mut m, 100).unwrap();
    b.write(&mut m, 0, 100, 0xBB);
    let before = (s.stats(), m.in_use());
    let refused = b.ensure(&mut s, &mut m, 180);
    assert!(matches!(refused, Err(BackendError::OutOfMemory(bytes)) if bytes > 0 && bytes % CHUNK == 0), "{refused:?}");
    let after = s.stats();
    assert_eq!((after.committed_bytes, m.in_use(), b.committed), (before.0.committed_bytes, before.1, 100));
    assert!(after.commits_refused == 1 && after.chunks_released == after.chunks_committed - before.0.chunks_committed, "{after:?}");
    assert!(a.holds(&m, 150, 0xAA) && b.holds(&m, 100, 0xBB) && a.nothing_from(&m, 150) && b.nothing_from(&m, 100));
    // The one that was refused can end, and the other one grows into what it leaves.
    b.release_from(&mut s, &mut m, 0);
    a.ensure(&mut s, &mut m, 250).unwrap();
    a.write(&mut m, 150, 250, 0xAA);
    assert!(a.holds(&m, 250, 0xAA) && b.nothing_from(&m, 0));
    assert_eq!(m.in_use(), chunks(250, 2) * CHUNK);
}

/// Every call the device hears is on its chunks, whatever bytes the slots ask for. (`MockVmm` panics otherwise;
/// this counts what it heard.)
#[test]
fn the_device_never_hears_of_half_a_chunk() {
    let (mut s, mut m) = (Slabs::new(), MockVmm::new(CHUNK, u64::MAX));
    let mut slot = Slot::new(&mut s, &mut m, 1);
    for upto in (1..=CAPACITY).step_by(7) {
        slot.ensure(&mut s, &mut m, upto).unwrap();
    }
    for from in (0..CAPACITY).rev().step_by(11).chain([0]) {
        slot.release_from(&mut s, &mut m, from);
    }
    let on_chunks = |base: u64, offset: u64, bytes: u64| {
        let slab = slot.parts.iter().find(|p| p.0.dev == base).unwrap().0;
        base % CHUNK == 0 && offset % CHUNK == 0 && ((offset + bytes) % CHUNK == 0 || offset + bytes == slab.bytes)
    };
    let (mut commits, mut releases) = (0, 0);
    for call in &m.calls {
        match *call {
            MockCall::Commit { base, offset, bytes } => (commits += 1, assert!(on_chunks(base, offset, bytes), "{call:?}")).0,
            MockCall::Release { base, offset, bytes } => (releases += 1, assert!(on_chunks(base, offset, bytes), "{call:?}")).0,
            _ => {}
        }
    }
    // One call for each chunk that came, and none for the steps that stayed inside a chunk.
    assert_eq!(commits as u64, chunks(CAPACITY, 1));
    assert!(releases > 0 && (releases as u64) <= chunks(CAPACITY, 1));
    assert_eq!((m.in_use(), s.stats().committed_bytes), (0, 0));
}

/// A long walk of everything a pool does to its slots, against books kept byte by byte.
#[test]
fn any_order_of_calls_leaves_the_books_the_device_and_the_bytes_in_step() {
    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }
    for seed in 1..=40u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let (mut s, mut m) = (Slabs::new(), MockVmm::new(CHUNK, (4 + rng.below(40)) * CHUNK));
        // What every byte of every range holds: `None` where there is no memory.
        let mut ranges: Vec<(Buf, Vec<Option<u8>>)> = vec![];
        let mut refused = 0;
        for step in 0..600 {
            let at = format!("seed {seed}, step {step}");
            if ranges.len() < 2 || (ranges.len() < 6 && rng.below(30) == 0) {
                let bytes = CHUNK * (1 + rng.below(12)) + rng.below(CHUNK);
                let buf = s.reserve(&mut m, bytes, MemClass::State).unwrap();
                ranges.push((buf, vec![None; bytes as usize]));
                continue;
            }
            let i = rng.below(ranges.len() as u64) as usize;
            let (buf, held) = (ranges[i].0, &mut ranges[i].1);
            let offset = rng.below(buf.bytes);
            let bytes = if rng.below(4) == 0 { buf.bytes - offset } else { rng.below(buf.bytes - offset + 1) };
            let (first, last) = (offset / CHUNK, (offset + bytes).div_ceil(CHUNK));
            let chunk_of = |c: u64| (c * CHUNK) as usize..((c + 1) * CHUNK).min(buf.bytes) as usize;
            match rng.below(10) {
                0..=3 => {
                    let missing: Vec<u64> = (first..last).filter(|&c| bytes > 0 && held[chunk_of(c)][0].is_none()).collect();
                    let fits = m.in_use() + missing.len() as u64 * CHUNK <= m.budget;
                    let before = (s.stats(), m.in_use());
                    match s.commit(&mut m, buf, offset, bytes) {
                        Ok(()) => {
                            assert!(fits, "{at}: a commit over the budget");
                            missing.iter().for_each(|&c| held[chunk_of(c)].fill(Some(0)));
                        }
                        Err(BackendError::OutOfMemory(wanted)) => {
                            assert!(!fits && wanted == missing.len() as u64 * CHUNK, "{at}: refused {wanted} bytes");
                            assert_eq!(
                                (s.stats(), m.in_use()),
                                (DemandMemoryStats { commits_refused: before.0.commits_refused + 1, ..before.0 }, before.1),
                                "{at}"
                            );
                            refused += 1;
                        }
                        Err(e) => panic!("{at}: {e:?}"),
                    }
                }
                4..=5 => {
                    s.release(&mut m, buf, offset, bytes).unwrap();
                    let whole = offset.div_ceil(CHUNK)..if offset + bytes == buf.bytes { buf.bytes.div_ceil(CHUNK) } else { (offset + bytes) / CHUNK };
                    whole.filter(|_| bytes > 0).for_each(|c| held[chunk_of(c)].fill(None));
                }
                6 => {
                    s.zero(&mut m, buf, offset, bytes).unwrap();
                    held[offset as usize..(offset + bytes) as usize].iter_mut().filter(|b| b.is_some()).for_each(|b| *b = Some(0));
                }
                7..=8 => {
                    // A kernel writes where there is memory.
                    let mark = 1 + rng.below(200) as u8;
                    let mapped: Vec<usize> = (offset as usize..(offset + bytes) as usize).take_while(|&b| held[b].is_some()).collect();
                    if let (Some(&from), n) = (mapped.first(), mapped.len()) {
                        m.write(buf.dev + from as u64, &vec![mark; n]);
                        held[from..from + n].fill(Some(mark));
                    }
                }
                _ => {
                    if rng.below(8) == 0 {
                        assert!(s.forget(buf.dev), "{at}");
                        m.unreserve(buf.dev);
                        ranges.swap_remove(i);
                    }
                }
            }
            // The books, the device and the bytes say the same.
            let in_use: u64 =
                ranges.iter().map(|(buf, held)| (0..buf.bytes.div_ceil(CHUNK)).filter(|&c| held[(c * CHUNK) as usize].is_some()).count() as u64 * CHUNK).sum();
            let reserved: u64 = ranges.iter().map(|(buf, _)| buf.bytes.div_ceil(CHUNK) * CHUNK).sum();
            let st = s.stats();
            assert_eq!((st.committed_bytes, m.in_use(), st.reserved_bytes), (in_use, in_use, reserved), "{at}");
            assert!(st.committed_bytes <= m.budget && st.peak_committed_bytes >= st.committed_bytes, "{at}");
            for (buf, held) in &ranges {
                let memory = m.peek(buf.dev, buf.bytes);
                let wrong = (0..buf.bytes as usize).find(|&b| memory[b] != held[b].unwrap_or(UNMAPPED));
                assert!(wrong.is_none(), "{at}: byte {} of the range at {:#x} is {:#x}", wrong.unwrap(), buf.dev, memory[wrong.unwrap()]);
                let runs = s.committed(buf.dev);
                let in_books = |b: usize| runs.iter().any(|r| r.contains(&(b as u64)));
                assert!((0..buf.bytes as usize).step_by(CHUNK as usize / 4).all(|b| in_books(b) == held[b].is_some()), "{at}: {runs:?}");
            }
        }
        assert!(refused > 0 || m.budget > 30 * CHUNK, "seed {seed}: a budget of {} chunks was never short", m.budget / CHUNK);
    }
}

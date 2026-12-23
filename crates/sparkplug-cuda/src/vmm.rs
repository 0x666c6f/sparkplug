//! Memory on demand for the state of a slot (`Backend::alloc_demand`): the books of what is reserved and what of
//! it has memory, over whatever gives the memory.
//!
//! A slab is a range of device addresses that keeps its place for as long as it lives. Its memory comes and goes
//! in chunks of one size, which the device names when it reserves the range (2 MiB on the GB10). [`Slabs`] turns
//! the byte ranges of the backend's calls into chunks: a range gets memory for every chunk it touches, and gives
//! back that of every chunk it covers whole, so that the bytes in front of it and behind it stay what they were.
//!
//! The device is behind [`VmmOps`]: `spk_rt_alloc_demand` and its calls in the shim (`shim/vmm.h`), or
//! [`MockVmm`], which is host memory and a budget, for tests without a device. Everything a caller relies on is
//! held here and tested there: what is asked of the device is on the chunks, a range that finds no memory leaves
//! all books as they were, and memory that comes is zeros.
use std::collections::BTreeMap;
use std::ops::Range;

use sparkplug_core::backend::{Buf, DemandMemoryStats, Dev, MemClass};
use sparkplug_core::error::BackendError;

/// What a device does for memory on demand.
pub trait VmmOps {
    /// Reserves the addresses of `bytes` bytes and no memory. Returns where they begin, and the bytes of a chunk;
    /// or 0 for a chunk, if the device allocated all of it instead, zeroed, and has nothing more to do for it.
    fn reserve(&mut self, bytes: u64) -> Result<(Dev, u64), BackendError>;
    /// Memory for the chunks under `[offset, offset + bytes)` of the range at `base`, zeros where it is new. All
    /// of them or none: after an error the range is as it was.
    fn commit(&mut self, base: Dev, offset: u64, bytes: u64) -> Result<(), BackendError>;
    /// Takes the memory of the chunks that lie whole in `[offset, offset + bytes)`, once nothing uses it.
    fn decommit(&mut self, base: Dev, offset: u64, bytes: u64) -> Result<(), BackendError>;
    /// Zeroes `[offset, offset + bytes)`, all of which has memory.
    fn zero(&mut self, base: Dev, offset: u64, bytes: u64) -> Result<(), BackendError>;
    /// Gives the range and what memory it has back.
    fn unreserve(&mut self, base: Dev);
}

struct Slab {
    bytes: u64,
    /// 0: allocated whole.
    chunk: u64,
    mapped: Vec<bool>,
}

impl Slab {
    /// The end of `[offset, offset + bytes)`, which has to lie in the slab.
    fn end(&self, offset: u64, bytes: u64) -> Result<u64, BackendError> {
        let end = offset.checked_add(bytes).filter(|&end| end <= self.bytes);
        end.ok_or_else(|| BackendError::Invalid(format!("{offset} + {bytes} bytes of a range of {} on demand", self.bytes)))
    }
    /// Where chunks `[from, to)` lie: the last chunk of a slab ends where the slab does.
    fn span(&self, chunks: Range<usize>) -> Range<u64> {
        chunks.start as u64 * self.chunk..(chunks.end as u64 * self.chunk).min(self.bytes)
    }
}

/// The ranges a backend has reserved, by their first address.
#[derive(Default)]
pub struct Slabs {
    slabs: BTreeMap<Dev, Slab>,
    stats: DemandMemoryStats,
}

impl Slabs {
    pub fn new() -> Slabs {
        Slabs { slabs: BTreeMap::new(), stats: DemandMemoryStats { enabled: true, ..Default::default() } }
    }

    /// [`Slabs::new`] on a device whose chunks are known before the first range: its figures name them from the start.
    pub fn with_chunk(chunk: u64) -> Slabs {
        Slabs { slabs: BTreeMap::new(), stats: DemandMemoryStats { enabled: true, chunk_bytes: chunk, ..Default::default() } }
    }

    /// Reserved address space, memory behind it and what became of the calls so far. Memory counts in whole
    /// chunks, as the device gives it; a range that was allocated whole counts as it is, on both sides.
    pub fn stats(&self) -> DemandMemoryStats {
        self.stats
    }

    /// The byte ranges of the slab at `dev` that have memory, neighbours joined.
    pub fn committed(&self, dev: Dev) -> Vec<Range<u64>> {
        let Some(slab) = self.slabs.get(&dev) else { return vec![] };
        if slab.chunk == 0 {
            let whole = 0..slab.bytes;
            return vec![whole];
        }
        let mut runs: Vec<Range<u64>> = vec![];
        for (i, _) in slab.mapped.iter().enumerate().filter(|m| *m.1) {
            let at = slab.span(i..i + 1);
            match runs.last_mut() {
                Some(run) if run.end == at.start => run.end = at.end,
                _ => runs.push(at),
            }
        }
        runs
    }

    /// A range of `bytes` bytes of state. A device that hands out a range which does not begin on one of its
    /// own chunks is refused, and the range given back: every later call would be off the chunks.
    pub fn reserve(&mut self, ops: &mut dyn VmmOps, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        if class != MemClass::State {
            return Err(BackendError::Invalid(format!("{class:?} memory does not come on demand")));
        }
        let (dev, chunk) = ops.reserve(bytes)?;
        if chunk == 0 {
            self.stats.reserved_bytes += bytes;
            self.stats.committed_bytes += bytes;
            self.stats.peak_committed_bytes = self.stats.peak_committed_bytes.max(self.stats.committed_bytes);
            self.slabs.insert(dev, Slab { bytes, chunk, mapped: vec![] });
            return Ok(Buf { dev, bytes, class });
        }
        if dev % chunk != 0 {
            ops.unreserve(dev);
            return Err(BackendError::Device(format!("a range on demand at {dev:#x} does not begin on a chunk of {chunk} bytes")));
        }
        let chunks = bytes.div_ceil(chunk);
        self.stats.chunk_bytes = chunk;
        self.stats.reserved_bytes += chunks * chunk;
        self.slabs.insert(dev, Slab { bytes, chunk, mapped: vec![false; chunks as usize] });
        Ok(Buf { dev, bytes, class })
    }

    /// Memory for `[offset, offset + bytes)` of a slab. The device is asked once, for the chunks from the first
    /// to the last that have none, and not at all if there is no such chunk. `OutOfMemory`, with the bytes that
    /// were wanted, leaves the books as they were.
    pub fn commit(&mut self, ops: &mut dyn VmmOps, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        let Some(slab) = self.slabs.get_mut(&buf.dev) else { return Ok(()) };
        let end = slab.end(offset, bytes)?;
        if bytes == 0 || slab.chunk == 0 {
            return Ok(());
        }
        let touched = (offset / slab.chunk) as usize..end.div_ceil(slab.chunk) as usize;
        let missing: Vec<usize> = touched.filter(|&i| !slab.mapped[i]).collect();
        let (Some(&first), Some(&last)) = (missing.first(), missing.last()) else { return Ok(()) };
        let (at, wanted) = (slab.span(first..last + 1), missing.len() as u64 * slab.chunk);
        match ops.commit(buf.dev, at.start, at.end - at.start) {
            Ok(()) => {}
            Err(BackendError::OutOfMemory(_)) => {
                self.stats.commits_refused += 1;
                return Err(BackendError::OutOfMemory(wanted));
            }
            Err(e) => return Err(e),
        }
        for i in &missing {
            slab.mapped[*i] = true;
        }
        self.stats.committed_bytes += wanted;
        self.stats.peak_committed_bytes = self.stats.peak_committed_bytes.max(self.stats.committed_bytes);
        self.stats.chunks_committed += missing.len() as u64;
        Ok(())
    }

    /// Gives back the memory of every chunk that lies whole in `[offset, offset + bytes)`. The chunk the range
    /// begins in, if it does not begin on one, keeps its memory and every byte of it, and so does the chunk it
    /// ends in; a range that goes to the end of the slab takes the last chunk with it, short as it may be.
    ///
    /// If the device fails, the chunks are out of the books all the same: what is asked for again is asked of the
    /// device, which knows what it holds.
    pub fn release(&mut self, ops: &mut dyn VmmOps, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        let Some(slab) = self.slabs.get_mut(&buf.dev) else { return Ok(()) };
        let end = slab.end(offset, bytes)?;
        if bytes == 0 || slab.chunk == 0 {
            return Ok(());
        }
        let whole = offset.div_ceil(slab.chunk) as usize..if end == slab.bytes { slab.mapped.len() } else { (end / slab.chunk) as usize };
        let going: Vec<usize> = whole.filter(|&i| slab.mapped[i]).collect();
        let (Some(&first), Some(&last)) = (going.first(), going.last()) else { return Ok(()) };
        let at = slab.span(first..last + 1);
        for i in &going {
            slab.mapped[*i] = false;
        }
        self.stats.committed_bytes -= going.len() as u64 * slab.chunk;
        self.stats.chunks_released += going.len() as u64;
        ops.decommit(buf.dev, at.start, at.end - at.start)
    }

    /// Zeroes what of `[offset, offset + bytes)` has memory. The rest is zeros when its memory comes.
    pub fn zero(&mut self, ops: &mut dyn VmmOps, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        let Some(slab) = self.slabs.get(&buf.dev) else {
            // Not on demand: memory like any other, and all there.
            let inside = offset.checked_add(bytes).is_some_and(|end| end <= buf.bytes);
            return if inside {
                ops.zero(buf.dev, offset, bytes)
            } else {
                Err(BackendError::Invalid(format!("{offset} + {bytes} bytes of a buffer of {}", buf.bytes)))
            };
        };
        let end = slab.end(offset, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        if slab.chunk == 0 {
            return ops.zero(buf.dev, offset, bytes);
        }
        let mut runs: Vec<Range<u64>> = vec![];
        for i in (offset / slab.chunk) as usize..end.div_ceil(slab.chunk) as usize {
            if !slab.mapped[i] {
                continue;
            }
            let chunk = slab.span(i..i + 1);
            let at = chunk.start.max(offset)..chunk.end.min(end);
            match runs.last_mut() {
                Some(run) if run.end == at.start => run.end = at.end,
                _ => runs.push(at),
            }
        }
        runs.into_iter().try_for_each(|run| ops.zero(buf.dev, run.start, run.end - run.start))
    }

    /// Takes a freed range out of the books. The memory is its owner's to give back. Returns whether there was
    /// such a range.
    pub fn forget(&mut self, dev: Dev) -> bool {
        let Some(slab) = self.slabs.remove(&dev) else { return false };
        let (reserved, committed) = match slab.chunk {
            0 => (slab.bytes, slab.bytes),
            chunk => (slab.mapped.len() as u64 * chunk, slab.mapped.iter().filter(|m| **m).count() as u64 * chunk),
        };
        self.stats.reserved_bytes -= reserved;
        self.stats.committed_bytes -= committed;
        true
    }
}

/// Every byte of a [`MockVmm`] address that has no memory.
pub const UNMAPPED: u8 = 0xDB;
/// And of memory that has just come, before the mock zeroes it: a test that turns the zeroing off sees these.
pub const FRESH: u8 = 0xA5;

/// One call that a [`MockVmm`] was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockCall {
    Reserve { base: Dev, bytes: u64 },
    Commit { base: Dev, offset: u64, bytes: u64 },
    Release { base: Dev, offset: u64, bytes: u64 },
    Zero { base: Dev, offset: u64, bytes: u64 },
    Free { base: Dev },
}

struct MockSlab {
    bytes: u64,
    /// 0: allocated whole.
    chunk: u64,
    memory: Vec<u8>,
    mapped: Vec<bool>,
}

/// A device for tests: ranges of host memory, in chunks of which no more than a budget can have memory at once.
/// It does what [`VmmOps`] says, and is strict about what it is asked: a call that is not on its chunks, or that
/// touches memory which is not there, panics as the device would fault.
pub struct MockVmm {
    pub chunk: u64,
    /// Bytes of memory that can be mapped at once.
    pub budget: u64,
    /// Every call, in order.
    pub calls: Vec<MockCall>,
    /// The next `commit` runs out of memory after so many of its chunks, and takes those back.
    pub fail_commit_after: Option<u64>,
    /// The next `release` fails, with its chunks gone all the same.
    pub fail_next_release: bool,
    /// The next range does not begin on a chunk.
    pub misalign_next: bool,
    slabs: BTreeMap<Dev, MockSlab>,
    next: Dev,
    in_use: u64,
}

impl MockVmm {
    pub fn new(chunk: u64, budget: u64) -> MockVmm {
        assert!(chunk > 0);
        MockVmm {
            chunk,
            budget,
            calls: vec![],
            fail_commit_after: None,
            fail_next_release: false,
            misalign_next: false,
            slabs: BTreeMap::new(),
            next: 16 * chunk,
            in_use: 0,
        }
    }

    /// Bytes that have memory now, in whole chunks, and in ranges that were allocated whole.
    pub fn in_use(&self) -> u64 {
        self.in_use
    }

    pub fn live(&self) -> usize {
        self.slabs.len()
    }

    fn slab(&mut self, base: Dev) -> &mut MockSlab {
        self.slabs.get_mut(&base).unwrap_or_else(|| panic!("no range at {base:#x}"))
    }

    /// The chunks of a slab under a byte range, which has to be on them: it begins on a chunk, and ends on one or
    /// with the slab.
    fn chunks(slab: &MockSlab, offset: u64, bytes: u64, what: &str) -> Range<usize> {
        let end = offset + bytes;
        assert!(bytes > 0 && end <= slab.bytes, "{what}: {offset} + {bytes} bytes of a range of {}", slab.bytes);
        assert!(offset % slab.chunk == 0 && (end % slab.chunk == 0 || end == slab.bytes), "{what}: {offset}..{end} is not on chunks of {}", slab.chunk);
        (offset / slab.chunk) as usize..end.div_ceil(slab.chunk) as usize
    }

    fn place(slab: &MockSlab, i: usize) -> Range<usize> {
        (i as u64 * slab.chunk) as usize..(((i as u64 + 1) * slab.chunk).min(slab.bytes)) as usize
    }

    /// Whether every byte of `[at, at + len)` has memory.
    pub fn is_mapped(&self, at: Dev, len: u64) -> bool {
        let Some((base, slab)) = self.slabs.range(..=at).next_back() else { return false };
        let (from, to) = (at - base, at - base + len);
        to <= slab.bytes && (slab.chunk == 0 || len == 0 || (from / slab.chunk..to.div_ceil(slab.chunk)).all(|i| slab.mapped[i as usize]))
    }

    /// What a kernel does: panics if any of it has no memory.
    pub fn write(&mut self, at: Dev, data: &[u8]) {
        assert!(self.is_mapped(at, data.len() as u64), "a write of {} bytes at {at:#x} into memory that is not there", data.len());
        let (base, slab) = self.slabs.range_mut(..=at).next_back().unwrap();
        slab.memory[(at - base) as usize..][..data.len()].copy_from_slice(data);
    }

    pub fn read(&self, at: Dev, len: u64) -> Vec<u8> {
        assert!(self.is_mapped(at, len), "a read of {len} bytes at {at:#x} from memory that is not there");
        self.peek(at, len)
    }

    /// The bytes behind addresses, mapped or not: [`UNMAPPED`] where there is no memory.
    pub fn peek(&self, at: Dev, len: u64) -> Vec<u8> {
        let (base, slab) = self.slabs.range(..=at).next_back().expect("no range there");
        slab.memory[(at - base) as usize..][..len as usize].to_vec()
    }
}

impl VmmOps for MockVmm {
    fn reserve(&mut self, bytes: u64) -> Result<(Dev, u64), BackendError> {
        let whole = bytes < self.chunk;
        if whole && bytes > self.budget - self.in_use {
            return Err(BackendError::OutOfMemory(bytes));
        }
        let base = self.next + if std::mem::take(&mut self.misalign_next) { 8 } else { 0 };
        self.next += (bytes.div_ceil(self.chunk) + 1) * self.chunk;
        self.calls.push(MockCall::Reserve { base, bytes });
        let (chunk, fill) = if whole { (0, 0) } else { (self.chunk, UNMAPPED) };
        let mapped = vec![false; if whole { 0 } else { bytes.div_ceil(self.chunk) as usize }];
        self.in_use += if whole { bytes } else { 0 };
        self.slabs.insert(base, MockSlab { bytes, chunk, memory: vec![fill; bytes as usize], mapped });
        Ok((base, chunk))
    }

    fn commit(&mut self, base: Dev, offset: u64, bytes: u64) -> Result<(), BackendError> {
        self.calls.push(MockCall::Commit { base, offset, bytes });
        let (budget, fail_after) = (self.budget - self.in_use, self.fail_commit_after.take());
        let slab = self.slab(base);
        let fresh: Vec<usize> = Self::chunks(slab, offset, bytes, "commit").filter(|&i| !slab.mapped[i]).collect();
        let chunk = slab.chunk;
        // As the device does it: one chunk after the other, until one of them finds no memory.
        let fits = fresh.len().min((budget / chunk) as usize).min(fail_after.map_or(usize::MAX, |n| n as usize));
        for &i in &fresh[..fits] {
            slab.mapped[i] = true;
            let at = Self::place(slab, i);
            slab.memory[at].fill(FRESH);
        }
        if fits < fresh.len() {
            // The way back: nothing of this call stays.
            for &i in &fresh[..fits] {
                slab.mapped[i] = false;
                let at = Self::place(slab, i);
                slab.memory[at].fill(UNMAPPED);
            }
            return Err(BackendError::OutOfMemory(0));
        }
        for &i in &fresh {
            let at = Self::place(slab, i);
            slab.memory[at].fill(0);
        }
        self.in_use += fresh.len() as u64 * chunk;
        Ok(())
    }

    fn decommit(&mut self, base: Dev, offset: u64, bytes: u64) -> Result<(), BackendError> {
        self.calls.push(MockCall::Release { base, offset, bytes });
        let fail = std::mem::take(&mut self.fail_next_release);
        let slab = self.slab(base);
        let going: Vec<usize> = Self::chunks(slab, offset, bytes, "decommit").filter(|&i| slab.mapped[i]).collect();
        for &i in &going {
            slab.mapped[i] = false;
            let at = Self::place(slab, i);
            slab.memory[at].fill(UNMAPPED);
        }
        self.in_use -= going.len() as u64 * self.slabs[&base].chunk;
        if fail {
            return Err(BackendError::Device("cuMemUnmap failed".into()));
        }
        Ok(())
    }

    fn zero(&mut self, base: Dev, offset: u64, bytes: u64) -> Result<(), BackendError> {
        self.calls.push(MockCall::Zero { base, offset, bytes });
        assert!(self.is_mapped(base + offset, bytes), "zeroing {bytes} bytes at {offset} of the range at {base:#x}, where there is no memory");
        self.slab(base).memory[offset as usize..][..bytes as usize].fill(0);
        Ok(())
    }

    fn unreserve(&mut self, base: Dev) {
        self.calls.push(MockCall::Free { base });
        let slab = self.slabs.remove(&base).unwrap_or_else(|| panic!("no range at {base:#x} to free"));
        self.in_use -= match slab.chunk {
            0 => slab.bytes,
            chunk => slab.mapped.iter().filter(|m| **m).count() as u64 * chunk,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHUNK: u64 = 4096;

    /// The one run of bytes that has memory.
    fn one(run: Range<u64>) -> Vec<Range<u64>> {
        vec![run]
    }

    fn rig(budget: u64) -> (Slabs, MockVmm) {
        (Slabs::new(), MockVmm::new(CHUNK, budget))
    }

    fn slab(s: &mut Slabs, m: &mut MockVmm, bytes: u64) -> Buf {
        s.reserve(m, bytes, MemClass::State).unwrap()
    }

    /// The books and the device agree on every byte that has memory.
    fn agree(s: &Slabs, m: &MockVmm, bufs: &[Buf]) {
        assert_eq!(s.stats().committed_bytes, m.in_use());
        for buf in bufs {
            let mut at = 0;
            for run in s.committed(buf.dev) {
                assert!(
                    m.peek(buf.dev + at, run.start - at).iter().all(|&b| b == UNMAPPED),
                    "{buf:?}: memory at {at}..{} that the books do not have",
                    run.start
                );
                assert!(m.is_mapped(buf.dev + run.start, run.end - run.start), "{buf:?}: {run:?} is in the books and has no memory");
                at = run.end;
            }
            assert!(m.peek(buf.dev + at, buf.bytes - at).iter().all(|&b| b == UNMAPPED), "{buf:?}: memory behind {at} that the books do not have");
        }
    }

    #[test]
    fn a_range_is_reserved_whole_and_has_no_memory() {
        let (mut s, mut m) = rig(u64::MAX);
        let buf = slab(&mut s, &mut m, 10 * CHUNK + 100);
        assert_eq!((buf.bytes, buf.class, buf.dev % CHUNK), (10 * CHUNK + 100, MemClass::State, 0));
        let st = s.stats();
        assert!(st.enabled);
        assert_eq!((st.chunk_bytes, st.reserved_bytes, st.committed_bytes, st.peak_committed_bytes), (CHUNK, 11 * CHUNK, 0, 0));
        assert_eq!((s.committed(buf.dev), m.in_use()), (vec![], 0));
        assert!(m.peek(buf.dev, buf.bytes).iter().all(|&b| b == UNMAPPED));
        // Only state comes on demand.
        for class in [MemClass::Scratch, MemClass::Control, MemClass::Staging] {
            assert!(matches!(s.reserve(&mut m, CHUNK, class), Err(BackendError::Invalid(_))), "{class:?}");
        }
        assert_eq!((m.live(), s.stats().reserved_bytes), (1, 11 * CHUNK));
    }

    #[test]
    fn a_range_that_is_off_the_chunks_is_refused_and_given_back() {
        let (mut s, mut m) = rig(u64::MAX);
        m.misalign_next = true;
        let refused = s.reserve(&mut m, 4 * CHUNK, MemClass::State);
        assert!(matches!(&refused, Err(BackendError::Device(why)) if why.contains("does not begin on a chunk")), "{refused:?}");
        assert!(matches!(m.calls[..], [MockCall::Reserve { .. }, MockCall::Free { .. }]), "{:?}", m.calls);
        assert_eq!((m.live(), s.stats().reserved_bytes), (0, 0));
    }

    /// Whatever bytes are asked for, the device hears of chunks: from the first that has no memory to the last.
    #[test]
    fn the_device_is_asked_for_whole_chunks_and_only_for_those_it_has_not_given() {
        let (mut s, mut m) = rig(u64::MAX);
        let buf = slab(&mut s, &mut m, 10 * CHUNK + 100);
        let base = buf.dev;
        m.calls.clear();
        s.commit(&mut m, buf, CHUNK + 7, 2 * CHUNK).unwrap();
        assert_eq!(m.calls, [MockCall::Commit { base, offset: CHUNK, bytes: 3 * CHUNK }]);
        assert_eq!(s.committed(base), one(CHUNK..4 * CHUNK));
        // All there: no call at all.
        for (offset, bytes) in [(CHUNK, 3 * CHUNK), (CHUNK + 7, 2 * CHUNK), (4 * CHUNK - 1, 1), (2 * CHUNK, 0), (9 * CHUNK, 0)] {
            s.commit(&mut m, buf, offset, bytes).unwrap();
        }
        assert_eq!(m.calls.len(), 1);
        // From the start: only the chunk that is missing.
        s.commit(&mut m, buf, 0, 4 * CHUNK).unwrap();
        assert_eq!(m.calls[1], MockCall::Commit { base, offset: 0, bytes: CHUNK });
        // Over a gap and what is there: one call from the first missing chunk to the last, and the device
        // leaves alone what it has given.
        s.commit(&mut m, buf, 6 * CHUNK, CHUNK).unwrap();
        m.write(base + 6 * CHUNK, &[7; 16]);
        s.commit(&mut m, buf, 3 * CHUNK, 5 * CHUNK + 1).unwrap();
        assert_eq!(m.calls[3], MockCall::Commit { base, offset: 4 * CHUNK, bytes: 5 * CHUNK });
        assert_eq!(m.read(base + 6 * CHUNK, 16), [7; 16]);
        // The last chunk is short, and so is what is asked for.
        s.commit(&mut m, buf, 10 * CHUNK - 1, 2).unwrap();
        assert_eq!(m.calls[4], MockCall::Commit { base, offset: 9 * CHUNK, bytes: CHUNK + 100 });
        let st = s.stats();
        assert_eq!((st.committed_bytes, st.chunks_committed, st.commits_refused), (11 * CHUNK, 11, 0));
        assert_eq!(s.committed(base), one(0..buf.bytes));
        agree(&s, &m, &[buf]);
    }

    #[test]
    fn memory_that_comes_is_zeros_every_time() {
        let (mut s, mut m) = rig(u64::MAX);
        let buf = slab(&mut s, &mut m, 8 * CHUNK);
        s.commit(&mut m, buf, 0, 3 * CHUNK).unwrap();
        assert!(m.read(buf.dev, 3 * CHUNK).iter().all(|&b| b == 0));
        m.write(buf.dev, &vec![0xEE; 3 * CHUNK as usize]);
        // Given back and taken again: nothing of what was written.
        s.release(&mut m, buf, 0, 8 * CHUNK).unwrap();
        assert_eq!((s.committed(buf.dev), m.in_use()), (vec![], 0));
        assert!(m.peek(buf.dev, 3 * CHUNK).iter().all(|&b| b == UNMAPPED));
        s.commit(&mut m, buf, CHUNK, 4 * CHUNK).unwrap();
        assert!(m.read(buf.dev + CHUNK, 4 * CHUNK).iter().all(|&b| b == 0));
        assert_eq!(s.stats().chunks_released, 3);
    }

    /// A range gives back the chunks it covers and no byte of those it only reaches into.
    #[test]
    fn a_chunk_that_is_only_partly_in_a_range_keeps_its_memory() {
        let (mut s, mut m) = rig(u64::MAX);
        let buf = slab(&mut s, &mut m, 8 * CHUNK + 10);
        let base = buf.dev;
        let fill = |s: &mut Slabs, m: &mut MockVmm| {
            s.commit(m, buf, 0, buf.bytes).unwrap();
            m.write(base, &vec![0x11; buf.bytes as usize]);
            m.calls.clear();
        };
        // From the middle of chunk 2 to the end: chunk 2 stays, all of it.
        fill(&mut s, &mut m);
        s.release(&mut m, buf, 2 * CHUNK + 1, buf.bytes - 2 * CHUNK - 1).unwrap();
        assert_eq!(m.calls, [MockCall::Release { base, offset: 3 * CHUNK, bytes: 5 * CHUNK + 10 }]);
        assert_eq!(s.committed(base), one(0..3 * CHUNK));
        assert!(m.read(base, 3 * CHUNK).iter().all(|&b| b == 0x11), "the bytes behind the start of the range, in its chunk, are what they were");
        // From the start of a chunk: that chunk goes too.
        fill(&mut s, &mut m);
        s.release(&mut m, buf, 2 * CHUNK, buf.bytes - 2 * CHUNK).unwrap();
        assert_eq!(s.committed(base), one(0..2 * CHUNK));
        // From the last byte of a chunk.
        fill(&mut s, &mut m);
        s.release(&mut m, buf, 2 * CHUNK - 1, buf.bytes - 2 * CHUNK + 1).unwrap();
        assert_eq!(s.committed(base), one(0..2 * CHUNK));
        // A range in the middle: the chunks it begins and ends in stay.
        fill(&mut s, &mut m);
        s.release(&mut m, buf, CHUNK + 1, 4 * CHUNK).unwrap();
        assert_eq!(m.calls, [MockCall::Release { base, offset: 2 * CHUNK, bytes: 3 * CHUNK }]);
        assert_eq!(s.committed(base), vec![0..2 * CHUNK, 5 * CHUNK..buf.bytes]);
        assert!(m.read(base, 2 * CHUNK).iter().chain(&m.read(base + 5 * CHUNK, 3 * CHUNK + 10)).all(|&b| b == 0x11));
        // The short chunk at the end goes with a range that reaches the end, and with no other.
        fill(&mut s, &mut m);
        s.release(&mut m, buf, 7 * CHUNK, CHUNK + 9).unwrap();
        assert_eq!(s.committed(base), vec![0..7 * CHUNK, 8 * CHUNK..buf.bytes]);
        s.release(&mut m, buf, 8 * CHUNK, 10).unwrap();
        assert_eq!(s.committed(base), one(0..7 * CHUNK));
        // Less than a chunk, wherever: nothing goes, and nobody is asked.
        fill(&mut s, &mut m);
        for (offset, bytes) in
            [(1, CHUNK - 1), (1, CHUNK), (CHUNK - 1, CHUNK), (CHUNK + 1, 2 * CHUNK - 2), (3 * CHUNK, CHUNK - 1), (5 * CHUNK, 0), (8 * CHUNK + 1, 9)]
        {
            s.release(&mut m, buf, offset, bytes).unwrap();
        }
        assert!(m.calls.is_empty(), "{:?}", m.calls);
        assert_eq!(s.committed(base), one(0..buf.bytes));
        // From 0: all of it.
        s.release(&mut m, buf, 0, buf.bytes).unwrap();
        assert_eq!((s.committed(base), m.in_use(), s.stats().committed_bytes), (vec![], 0, 0));
        agree(&s, &m, &[buf]);
    }

    /// The device runs out in the middle of a call. Nothing of the call stays, in the books or on the device,
    /// and the other ranges have what they had, byte for byte.
    #[test]
    fn a_range_that_finds_no_memory_is_as_it_was_and_so_are_the_others() {
        let (mut s, mut m) = rig(6 * CHUNK);
        let [a, b] = [0, 1].map(|_| slab(&mut s, &mut m, 8 * CHUNK));
        s.commit(&mut m, a, 0, 3 * CHUNK).unwrap();
        s.commit(&mut m, b, 0, CHUNK).unwrap();
        m.write(a.dev, &vec![0xAA; 3 * CHUNK as usize]);
        m.write(b.dev, &vec![0xBB; CHUNK as usize]);
        let before = s.stats();
        // Five more chunks, and there is room for two.
        let refused = s.commit(&mut m, b, CHUNK - 1, 5 * CHUNK + 1);
        assert_eq!(refused, Err(BackendError::OutOfMemory(5 * CHUNK)));
        assert_eq!(s.stats(), DemandMemoryStats { commits_refused: 1, ..before });
        assert_eq!((s.committed(a.dev), s.committed(b.dev), m.in_use()), (one(0..3 * CHUNK), one(0..CHUNK), 4 * CHUNK));
        assert!(m.read(a.dev, 3 * CHUNK).iter().all(|&x| x == 0xAA) && m.read(b.dev, CHUNK).iter().all(|&x| x == 0xBB));
        agree(&s, &m, &[a, b]);
        // What fits is given, and the range that failed can be asked for again once there is room.
        s.commit(&mut m, b, CHUNK, 2 * CHUNK).unwrap();
        assert_eq!(s.commit(&mut m, a, 3 * CHUNK, 1), Err(BackendError::OutOfMemory(CHUNK)));
        s.release(&mut m, b, 0, 8 * CHUNK).unwrap();
        s.commit(&mut m, a, 3 * CHUNK, 3 * CHUNK).unwrap();
        assert!(m.read(a.dev, 3 * CHUNK).iter().all(|&x| x == 0xAA) && m.read(a.dev + 3 * CHUNK, 3 * CHUNK).iter().all(|&x| x == 0));
        let st = s.stats();
        assert_eq!((st.committed_bytes, st.peak_committed_bytes, st.commits_refused, st.chunks_committed, st.chunks_released), (6 * CHUNK, 6 * CHUNK, 2, 9, 3));
        agree(&s, &m, &[a, b]);
        // A failure that is no lack of memory is the caller's as it is, and changes as little.
        m.fail_commit_after = Some(0);
        m.budget = u64::MAX;
        assert_eq!(s.commit(&mut m, a, 6 * CHUNK, CHUNK), Err(BackendError::OutOfMemory(CHUNK)));
        agree(&s, &m, &[a, b]);
    }

    #[test]
    fn only_what_has_memory_is_zeroed() {
        let (mut s, mut m) = rig(u64::MAX);
        let buf = slab(&mut s, &mut m, 8 * CHUNK);
        let base = buf.dev;
        s.commit(&mut m, buf, 0, 2 * CHUNK).unwrap();
        s.commit(&mut m, buf, 4 * CHUNK, 2 * CHUNK).unwrap();
        m.write(base, &vec![0x55; 2 * CHUNK as usize]);
        m.write(base + 4 * CHUNK, &vec![0x55; 2 * CHUNK as usize]);
        m.calls.clear();
        // The tail of the first run, a gap, and the head of the second.
        s.zero(&mut m, buf, CHUNK + 10, 4 * CHUNK).unwrap();
        assert_eq!(m.calls, [MockCall::Zero { base, offset: CHUNK + 10, bytes: CHUNK - 10 }, MockCall::Zero { base, offset: 4 * CHUNK, bytes: CHUNK + 10 }]);
        assert!(m.read(base, CHUNK + 10).iter().all(|&b| b == 0x55) && m.read(base + CHUNK + 10, CHUNK - 10).iter().all(|&b| b == 0));
        assert!(m.read(base + 4 * CHUNK, CHUNK + 10).iter().all(|&b| b == 0) && m.read(base + 5 * CHUNK + 10, CHUNK - 10).iter().all(|&b| b == 0x55));
        // Where there is none, nothing is asked.
        m.calls.clear();
        s.zero(&mut m, buf, 2 * CHUNK, 2 * CHUNK).unwrap();
        s.zero(&mut m, buf, 6 * CHUNK, 2 * CHUNK).unwrap();
        s.zero(&mut m, buf, 0, 0).unwrap();
        assert!(m.calls.is_empty());
        agree(&s, &m, &[buf]);
    }

    /// Less than a chunk is not worth a reservation: the device allocates it, zeroed, and it is there for good.
    #[test]
    fn a_range_that_was_allocated_whole_needs_no_calls() {
        let (mut s, mut m) = rig(u64::MAX);
        let small = slab(&mut s, &mut m, CHUNK - 1);
        let big = slab(&mut s, &mut m, 2 * CHUNK);
        let st = s.stats();
        assert_eq!((st.reserved_bytes, st.committed_bytes, st.peak_committed_bytes, st.chunk_bytes), (3 * CHUNK - 1, CHUNK - 1, CHUNK - 1, CHUNK));
        assert_eq!(s.committed(small.dev), one(0..CHUNK - 1));
        assert!(m.read(small.dev, CHUNK - 1).iter().all(|&b| b == 0));
        m.write(small.dev, &[9; 64]);
        m.calls.clear();
        s.commit(&mut m, small, 0, CHUNK - 1).unwrap();
        s.release(&mut m, small, 0, CHUNK - 1).unwrap();
        assert!(m.calls.is_empty());
        assert_eq!(m.read(small.dev, 64), [9; 64]);
        // Zeroing is real work on it.
        s.zero(&mut m, small, 8, 56).unwrap();
        assert_eq!(m.read(small.dev, 64), [&[9u8; 8][..], &[0; 56]].concat());
        assert!(matches!(s.commit(&mut m, small, 1, CHUNK - 1), Err(BackendError::Invalid(_))));
        assert!(s.forget(small.dev) && s.forget(big.dev) && !s.forget(big.dev));
        assert_eq!((s.stats().reserved_bytes, s.stats().committed_bytes), (0, 0));
    }

    #[test]
    fn a_range_outside_its_slab_is_refused_before_the_device_hears_of_it() {
        let (mut s, mut m) = rig(u64::MAX);
        let buf = slab(&mut s, &mut m, 4 * CHUNK);
        m.calls.clear();
        for (offset, bytes) in [(0, 4 * CHUNK + 1), (4 * CHUNK, 1), (4 * CHUNK + 1, 0), (u64::MAX, 2), (1, u64::MAX)] {
            assert!(matches!(s.commit(&mut m, buf, offset, bytes), Err(BackendError::Invalid(_))), "commit {offset} + {bytes}");
            assert!(matches!(s.release(&mut m, buf, offset, bytes), Err(BackendError::Invalid(_))), "release {offset} + {bytes}");
            assert!(matches!(s.zero(&mut m, buf, offset, bytes), Err(BackendError::Invalid(_))), "zero {offset} + {bytes}");
        }
        assert!(m.calls.is_empty());
        // A buffer that is not on demand is all there: nothing to commit, nothing to give back.
        let other = Buf { dev: buf.dev + 64 * CHUNK, bytes: 100, class: MemClass::State };
        assert_eq!((s.commit(&mut m, other, 0, 1 << 40), s.release(&mut m, other, 0, 1 << 40)), (Ok(()), Ok(())));
        assert!(matches!(s.zero(&mut m, other, 50, 51), Err(BackendError::Invalid(_))));
        assert!(m.calls.is_empty());
    }

    #[test]
    fn a_freed_range_leaves_the_books_and_the_others_stay() {
        let (mut s, mut m) = rig(u64::MAX);
        let [a, b] = [0, 1].map(|_| slab(&mut s, &mut m, 4 * CHUNK));
        s.commit(&mut m, a, 0, 2 * CHUNK).unwrap();
        s.commit(&mut m, b, 0, 3 * CHUNK).unwrap();
        m.write(b.dev, &[3; 100]);
        assert!(s.forget(a.dev));
        m.unreserve(a.dev);
        let st = s.stats();
        assert_eq!((st.reserved_bytes, st.committed_bytes, st.peak_committed_bytes, m.in_use(), m.live()), (4 * CHUNK, 3 * CHUNK, 5 * CHUNK, 3 * CHUNK, 1));
        assert_eq!((s.committed(a.dev), m.read(b.dev, 100)), (vec![], vec![3; 100]));
        // Its address means nothing any more.
        assert_eq!(s.commit(&mut m, a, 0, CHUNK), Ok(()));
        agree(&s, &m, &[b]);
    }

    /// The device said that it failed, and may or may not hold the chunks still. The books do not: the next
    /// commit asks the device.
    #[test]
    fn after_a_release_that_failed_the_chunks_are_asked_for_again() {
        let (mut s, mut m) = rig(u64::MAX);
        let buf = slab(&mut s, &mut m, 4 * CHUNK);
        s.commit(&mut m, buf, 0, 4 * CHUNK).unwrap();
        m.fail_next_release = true;
        assert!(matches!(s.release(&mut m, buf, CHUNK, 3 * CHUNK), Err(BackendError::Device(_))));
        assert_eq!((s.committed(buf.dev), s.stats().committed_bytes), (one(0..CHUNK), CHUNK));
        m.calls.clear();
        s.commit(&mut m, buf, 0, 4 * CHUNK).unwrap();
        assert_eq!(m.calls, [MockCall::Commit { base: buf.dev, offset: CHUNK, bytes: 3 * CHUNK }]);
        agree(&s, &m, &[buf]);
    }
}

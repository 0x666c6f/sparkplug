//! Where KV rows lie: the arena of a slot, that of the RAM tier, and the RAM tier's free frames.
use std::collections::BTreeMap;
use std::ops::Range;

use crate::arch::StateGeometry;
use crate::backend::{Backend, Buf, MemClass};
use crate::error::BackendError;
use crate::ids::Position;

use super::shared::PAGE;

/// The KV rows and indexer keys of consecutive positions, for every KV layer. A slot has one, and
/// kernels address it by position. The RAM tier's has the same layout, so a run of positions is two
/// copies per KV layer from one to the other, however long it is.
///
/// A slot's arena is memory on demand where the backend has such ([`Backend::alloc_demand`]): its addresses
/// are there from the start, and the memory of a position comes with [`Arena::ensure_positions`], before
/// anything writes it. Elsewhere all of it is there from the start and those calls do nothing.
pub(super) struct Arena {
    /// Per KV layer: the KV rows, the indexer keys.
    pub layers: Vec<[Buf; 2]>,
    /// Bytes of one position in each.
    pub width: [u64; 2],
    /// Positions it has addresses for.
    positions: u64,
    /// Whether its memory comes on demand.
    demand: bool,
    /// Positions `< committed` have memory, in every layer. Without demand, all of them.
    committed: Position,
}

impl Arena {
    /// The arena of a slot: on demand where the backend has that.
    pub fn new(geom: &StateGeometry, positions: u64, backend: &mut dyn Backend) -> Result<Arena, BackendError> {
        let demand = backend.demand_memory_stats().enabled;
        Arena::make(geom, positions, demand, backend)
    }

    /// One whose memory is all there from the start, whatever the backend has: the RAM tier's, which is a
    /// budget taken whole.
    pub fn fixed(geom: &StateGeometry, positions: u64, backend: &mut dyn Backend) -> Result<Arena, BackendError> {
        Arena::make(geom, positions, false, backend)
    }

    fn make(geom: &StateGeometry, positions: u64, demand: bool, backend: &mut dyn Backend) -> Result<Arena, BackendError> {
        let width = [geom.kv_row_bytes as u64, geom.index_key_bytes as u64];
        let mut alloc = |bytes: u64| if demand { backend.alloc_demand(bytes, MemClass::State) } else { backend.alloc(bytes, MemClass::State) };
        let mut layers = vec![];
        for _ in 0..geom.kv_layers {
            layers.push([alloc(positions * width[0])?, alloc(positions * width[1])?]);
        }
        Ok(Arena { layers, width, positions, demand, committed: if demand { 0 } else { positions } })
    }

    /// Bytes of one position in all layers.
    pub fn position_bytes(&self) -> u64 {
        self.layers.len() as u64 * (self.width[0] + self.width[1])
    }

    /// Whether its memory comes on demand.
    pub fn on_demand(&self) -> bool {
        self.demand
    }

    /// Positions that have memory, from the first on.
    pub fn committed(&self) -> Position {
        self.committed
    }

    /// Every buffer with the bytes of one position in it, those without any left out.
    fn parts(&self) -> impl Iterator<Item = (Buf, u64)> + '_ {
        self.layers.iter().flat_map(|layer| layer.iter().copied().zip(self.width)).filter(|part| part.1 > 0)
    }

    /// Gives positions `[0, upto)` their memory in every layer, zeroed where it is new. If the machine has none
    /// left, what this call took goes back and the arena is as it was: [`BackendError::OutOfMemory`]. A device that
    /// does not take it back is at fault, and its error is the one to hear: what stays there is zeros, and is no
    /// position's.
    pub fn ensure_positions(&mut self, upto: Position, backend: &mut dyn Backend) -> Result<(), BackendError> {
        let upto = upto.min(self.positions);
        if !self.demand || upto <= self.committed {
            return Ok(());
        }
        let had = self.committed;
        for (done, (buf, w)) in self.parts().enumerate() {
            let Err(e) = backend.commit_range(buf, 0, upto * w) else { continue };
            // The buffer that failed is as it was. The ones before it give back what is past the old end, to the
            // end of the buffer: a range that ended at `upto` would leave the chunk that `upto` lies in. A chunk
            // they share with the old end stays, and was zeroed when it came.
            let mut back = Ok(());
            for (buf, w) in self.parts().take(done) {
                back = back.and(backend.release_range(buf, had * w, buf.bytes - had * w));
            }
            return Err(back.err().unwrap_or(e));
        }
        self.committed = upto;
        Ok(())
    }

    /// Gives back the memory of the positions from `from` on, and zeroes what a chunk that has earlier ones
    /// in it keeps of them: nothing that was written there is read again. From 0 on, all of it goes.
    pub fn release_from(&mut self, from: Position, backend: &mut dyn Backend) -> Result<(), BackendError> {
        if !self.demand || from >= self.committed {
            return Ok(());
        }
        let held = self.committed;
        // Whatever fails, nobody counts on these positions any more.
        self.committed = from;
        let mut first = Ok(());
        for (buf, w) in self.parts() {
            let released = backend.release_range(buf, from * w, buf.bytes - from * w);
            // Also where that failed: what is still there is not to be read as it is.
            let zeroed = backend.zero_range(buf, from * w, (held - from) * w);
            first = first.and(released).and(zeroed);
        }
        first
    }

    /// The arena of a slot whose rows lie in the pages of a pool ([`super::shared`]): it has none of its own.
    pub fn none() -> Arena {
        Arena { layers: vec![], width: [0; 2], positions: 0, demand: false, committed: 0 }
    }

    /// Copies `positions` positions of `src` from `from` on to the positions from `at` on.
    pub fn copy(&self, at: Position, src: &Arena, from: Position, positions: u64, sink: &mut dyn Backend) -> Result<(), BackendError> {
        debug_assert!(positions == 0 || (at + positions <= self.committed && from + positions <= src.committed), "a copy of positions without memory");
        for (to, there) in self.layers.iter().zip(&src.layers) {
            for (part, w) in self.width.into_iter().enumerate() {
                if w > 0 && positions > 0 {
                    sink.copy(to[part].slice(at * w, positions * w), there[part].slice(from * w, positions * w))?;
                }
            }
        }
        Ok(())
    }
}

/// The KV rows of a slot, by position: its arena as it lies there, or the pages of a pool that its table names.
#[derive(Clone, Copy)]
pub(super) struct Rows<'a> {
    pub arena: &'a Arena,
    /// Entry `i` is the page of positions `[i · PAGE, (i + 1) · PAGE)`.
    pages: Option<&'a [u32]>,
}

impl<'a> Rows<'a> {
    pub fn flat(arena: &'a Arena) -> Rows<'a> {
        Rows { arena, pages: None }
    }

    pub fn paged(arena: &'a Arena, pages: &'a [u32]) -> Rows<'a> {
        Rows { arena, pages: Some(pages) }
    }

    /// Positions `[from, from + positions)` as runs of neighbours in the arena: `(first position, place, positions)`.
    pub fn runs(&self, from: Position, positions: u64) -> Vec<(Position, Position, u64)> {
        let Some(pages) = self.pages else { return vec![(from, from, positions)] };
        let mut out: Vec<(Position, Position, u64)> = vec![];
        let (mut at, end) = (from, from + positions);
        while at < end {
            let there = pages[(at / PAGE) as usize] as Position * PAGE + at % PAGE;
            let n = (PAGE - at % PAGE).min(end - at);
            match out.last_mut() {
                Some(last) if last.1 + last.2 == there => last.2 += n,
                _ => out.push((at, there, n)),
            }
            at += n;
        }
        out
    }
}

/// The free frames of the RAM tier, as runs of neighbours: `start → length`.
pub(super) struct Frames {
    free: BTreeMap<u32, u32>,
    left: u32,
    total: u32,
}

impl Frames {
    pub fn new(total: u32) -> Frames {
        let mut frames = Frames { free: BTreeMap::new(), left: 0, total };
        frames.give(0..total);
        frames
    }

    pub fn left(&self) -> u32 {
        self.left
    }

    pub fn total(&self) -> u32 {
        self.total
    }

    /// Takes `n` free frames, which there must be: neighbours if a run is long enough, the shortest
    /// such run first; otherwise the longest runs, so that they are few.
    pub fn take(&mut self, n: u32) -> Vec<Range<u32>> {
        assert!(n <= self.left, "{n} frames of {} free ones", self.left);
        let mut out = vec![];
        let mut missing = n;
        while missing > 0 {
            let fit = self.free.iter().filter(|r| *r.1 >= missing).min_by_key(|r| (*r.1, *r.0));
            let (&start, &len) = fit.or_else(|| self.free.iter().max_by_key(|r| (*r.1, std::cmp::Reverse(*r.0)))).expect("frames are left");
            let got = len.min(missing);
            self.free.remove(&start);
            if got < len {
                self.free.insert(start + got, len - got);
            }
            out.push(start..start + got);
            missing -= got;
        }
        self.left -= n;
        out
    }

    pub fn give(&mut self, run: Range<u32>) {
        let (mut start, mut end) = (run.start, run.end);
        if start == end {
            return;
        }
        self.left += end - start;
        if let Some((&before, &len)) = self.free.range(..start).next_back() {
            debug_assert!(before + len <= start, "a frame given back twice");
            if before + len == start {
                start = before;
            }
        }
        if let Some((&after, &len)) = self.free.range(run.start..).next() {
            debug_assert!(end <= after, "a frame given back twice");
            if after == end {
                self.free.remove(&after);
                end += len;
            }
        }
        self.free.insert(start, end - start);
    }

    #[cfg(test)]
    pub fn runs(&self) -> Vec<Range<u32>> {
        self.free.iter().map(|(&start, &len)| start..start + len).collect()
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;

    #[test]
    fn neighbours_are_taken_while_there_are_any() {
        let mut f = Frames::new(100);
        assert_eq!((f.take(10), f.take(20), f.take(30)), (vec![0..10], vec![10..30], vec![30..60]));
        f.give(10..30);
        assert_eq!((f.left(), f.runs()), (60, vec![10..30, 60..100]));
        // The shortest run that holds them, not the first or the longest.
        assert_eq!(f.take(18), vec![10..28]);
        // None does: the longest first.
        assert_eq!(f.take(41), vec![60..100, 28..29]);
        assert_eq!((f.left(), f.runs()), (1, vec![29..30]));
        assert_eq!(f.take(0), vec![]);
    }

    #[test]
    fn what_is_given_back_joins_its_neighbours() {
        let mut f = Frames::new(10);
        f.take(10);
        for run in [2..3, 6..8, 4..5, 3..4] {
            f.give(run);
        }
        assert_eq!(f.runs(), vec![2..5, 6..8]);
        f.give(5..6);
        assert_eq!(f.runs(), vec![2..8]);
        f.give(0..2);
        f.give(8..10);
        assert_eq!((f.runs(), f.left()), (vec![0..10], 10));
        f.give(4..4);
        assert_eq!(f.left(), 10);
    }

    /// Against a set of frames, in an order nobody chose.
    #[test]
    fn any_order_of_taking_and_giving_loses_no_frame() {
        let mut rng = 7u64;
        let mut next = |n: u64| {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (rng >> 33) % n
        };
        let mut f = Frames::new(64);
        let mut out: Vec<Range<u32>> = vec![];
        for _ in 0..20_000 {
            if next(2) == 0 {
                let n = next(f.left() as u64 + 1) as u32;
                let got = f.take(n);
                assert_eq!(got.iter().map(|r| r.len() as u32).sum::<u32>(), n);
                out.extend(got);
            } else if !out.is_empty() {
                let run = out.swap_remove(next(out.len() as u64) as usize);
                // In two parts: a state is given back by runs, a strip frame by frame.
                let cut = run.start + next(run.len() as u64 + 1) as u32;
                f.give(cut..run.end);
                f.give(run.start..cut);
            }
            let mut all: Vec<u32> = out.iter().cloned().chain(f.runs()).flatten().collect();
            all.sort_unstable();
            assert_eq!(all, (0..64).collect::<Vec<_>>(), "every frame is free or taken, once");
            assert!(f.runs().windows(2).all(|w| w[0].end < w[1].start), "neighbouring runs are one");
        }
    }
}

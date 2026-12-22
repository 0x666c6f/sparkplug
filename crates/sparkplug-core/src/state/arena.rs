//! Where KV rows lie: the arena of a slot, that of the RAM tier, and the RAM tier's free frames.
use std::collections::BTreeMap;
use std::ops::Range;

use crate::arch::StateGeometry;
use crate::backend::{Backend, Buf, MemClass};
use crate::error::BackendError;
use crate::ids::Position;

/// The KV rows and indexer keys of consecutive positions, for every KV layer. A slot has one, and
/// kernels address it by position. The RAM tier's has the same layout, so a run of positions is two
/// copies per KV layer from one to the other, however long it is.
pub(super) struct Arena {
    /// Per KV layer: the KV rows, the indexer keys.
    pub layers: Vec<[Buf; 2]>,
    /// Bytes of one position in each.
    pub width: [u64; 2],
}

impl Arena {
    pub fn new(geom: &StateGeometry, positions: u64, backend: &mut dyn Backend) -> Result<Arena, BackendError> {
        let width = [geom.kv_row_bytes as u64, geom.index_key_bytes as u64];
        let mut layers = vec![];
        for _ in 0..geom.kv_layers {
            layers.push([backend.alloc(positions * width[0], MemClass::State)?, backend.alloc(positions * width[1], MemClass::State)?]);
        }
        Ok(Arena { layers, width })
    }

    /// Bytes of one position in all layers.
    pub fn position_bytes(&self) -> u64 {
        self.layers.len() as u64 * (self.width[0] + self.width[1])
    }

    /// Copies `positions` positions of `src` from `from` on to the positions from `at` on.
    pub fn copy(&self, at: Position, src: &Arena, from: Position, positions: u64, sink: &mut dyn Backend) -> Result<(), BackendError> {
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

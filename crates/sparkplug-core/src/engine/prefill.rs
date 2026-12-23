//! Prefill planning: the length of each eager pass over `[restore point, L − 1)`, and whose prompts
//! the next ones read.
use smallvec::SmallVec;

use crate::ids::Position;

/// Default (and largest) prefill pass: 8,192 rows. Spark A Track 2 measured +4.25 % on an 8K
/// prefill with 8,192-row chunking against the baseline's smaller chunks, at the same peak scratch.
pub const DEFAULT_PREFILL_CHUNK_ROWS: u32 = 8_192;

/// Default for the rows read between two tokens of the streams: 1,024. Every stream waits for them, so
/// it is much shorter than a full pass. Each pass streams the experts from memory anew, whatever its
/// length (up to 113 ms, CUDA_KERNELS.md K07), so it is not shorter still. Against the 2.28 s of
/// 8,139 rows (M2_NOTES.md §1) that is about 0.4 s a pass, at 70 % of the rows per second
/// `[ESTIMATE]`.
pub const DEFAULT_INTERLEAVED_PREFILL_ROWS: u32 = 1_024;

/// What a pass costs whatever its length, in rows of a long one. About 75 ms: between the 40 ms from a
/// tail of one row to its first token (M2_NOTES.md §10) and the 113 ms of streaming every expert once
/// `[ESTIMATE]`.
pub(crate) const PASS_ROWS: Position = 192;

/// The rows of the pass at `start` of a prompt that is read up to `end`: at most `max_rows`.
/// `rows_of(start, max)` may shorten it (`StatePool::prefill_pass_rows`: no more checkpoints per
/// pass than staging records).
pub(crate) fn pass_rows(start: Position, end: Position, max_rows: u32, rows_of: impl FnOnce(Position, u32) -> u32) -> u32 {
    let max = (end - start).min(max_rows.max(1) as Position) as u32;
    rows_of(start, max).clamp(1, max)
}

/// A prompt that is being read, as [`Turns`] sees it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reading<T> {
    pub id: T,
    /// Rows it still has.
    pub left: Position,
    /// Rows until the first of the prompts that need them is read: this one, or a shorter one that
    /// waits for what it shares with it (`prefix`). So a reader has the turns of those who wait for it.
    pub first: Position,
}

/// Whose prompts are read next when several requests have one to read. The first pass goes by turns to
/// the request that came first and to the one with the fewest rows left. So prompts of one length are
/// read one after the other, a short prompt behind a long one waits for about one pass, and nobody
/// starves, because the first in line gets every other pass at least.
#[derive(Debug, Default)]
pub(crate) struct Turns {
    shortest: bool,
}

impl Turns {
    /// The first segment alternates between oldest and shortest. Fill the rest of the
    /// pass shortest first, keeping arrival order for ties. The pool and the row budget
    /// decide where each segment ends.
    pub fn next<T>(&mut self, prompts: impl Iterator<Item = Reading<T>>) -> SmallVec<[T; 16]> {
        let mut prompts: SmallVec<[Reading<T>; 16]> = prompts.collect();
        if prompts.is_empty() {
            return SmallVec::new();
        }
        let turn = if self.shortest { prompts.iter().enumerate().min_by_key(|(_, p)| p.first).unwrap().0 } else { 0 };
        self.shortest ^= true;
        let one = prompts.remove(turn);
        prompts.sort_by_key(|p| p.left);
        std::iter::once(one.id).chain(prompts.into_iter().map(|p| p.id)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `(start, len)` of each pass covering `[start, end)`.
    fn passes_with(start: Position, end: Position, max_rows: u32, rows_of: impl Fn(Position, u32) -> u32) -> Vec<(Position, u32)> {
        let (mut out, mut s) = (vec![], start);
        while s < end {
            let len = pass_rows(s, end, max_rows, &rows_of);
            out.push((s, len));
            s += len as Position;
        }
        out
    }

    fn passes(start: Position, end: Position, max_rows: u32) -> Vec<(Position, u32)> {
        passes_with(start, end, max_rows, |_, rows| rows)
    }

    fn alone<T>(id: T, left: Position) -> Reading<T> {
        Reading { id, left, first: left }
    }

    /// Who gets a pass in each round until the prompts of `left` are read, one letter a request, while
    /// others wait for passes worth `share` rows.
    fn rounds(left: &[Position], share: u32) -> String {
        let (mut turns, mut left, mut out) = (Turns::default(), left.to_vec(), vec![]);
        loop {
            let prompts = left.iter().copied().enumerate().filter(|w| w.1 > 0).map(|(i, rows)| alone(i, rows));
            let mut rest = share as Position;
            let mut round = String::new();
            for i in turns.next(prompts) {
                let rows = left[i].min(rest);
                left[i] -= rows;
                rest -= rows;
                round.push((b'a' + i as u8) as char);
                if rest == 0 {
                    break;
                }
            }
            if round.is_empty() {
                return out.join(" ");
            }
            out.push(round);
        }
    }

    #[test]
    fn turns_go_to_the_first_and_to_the_shortest() {
        assert_eq!(rounds(&[30], 10), "a a a");
        assert_eq!(rounds(&[30, 30, 30], 10), "a a a b b b c c c");
        assert_eq!(rounds(&[60, 10, 10], 10), "a b a c a a a a");
        assert_eq!(rounds(&[20, 60, 10], 10), "a a b c b b b b b");
        assert_eq!(rounds(&[10, 50, 30], 10), "a c b c b c b b b");
    }

    #[test]
    fn pack_until_the_budget_including_a_partial_last_segment() {
        assert_eq!(rounds(&[1; 8], 1_024), "abcdefgh");
        assert_eq!(rounds(&[320, 320, 320], 1_024), "abc");
        assert_eq!(rounds(&[700, 700], 1_024), "ab b");
        assert_eq!(rounds(&[100, 2_000, 400, 1, 2], 1_024), "adecb b b");
        assert_eq!(rounds(&[4_000, 1, 1, 1, 1, 1, 1, 1], 1_024), "a bcdefgha a a");
    }

    #[test]
    fn a_reader_has_the_turns_of_those_who_wait_for_it() {
        let prompts = || [alone('a', 900), alone('b', 500), Reading { id: 'c', left: 5_000, first: 300 }].into_iter();
        let mut t = Turns::default();
        assert!(t.next(std::iter::empty::<Reading<char>>()).is_empty());
        assert_eq!(t.next(prompts()).as_slice(), ['a', 'b', 'c']);
        assert_eq!(t.next(prompts()).as_slice(), ['c', 'b', 'a']);
    }

    #[test]
    fn passes_cover_the_range_in_bounded_chunks() {
        assert_eq!(passes(0, 10, 4), vec![(0, 4), (4, 4), (8, 2)]);
        assert_eq!(passes(64, 65, 8192), vec![(64, 1)]);
        assert!(passes(5, 5, 8).is_empty());
    }

    #[test]
    fn a_pool_may_end_a_pass_early() {
        // Passes end at 256-token boundaries when the pool asks for it; a zero is not a pass.
        let rows = |s: Position, max: u32| ((s / 256 + 1) * 256 - s).min(max as Position) as u32;
        assert_eq!(passes_with(100, 700, 512, rows), vec![(100, 156), (256, 256), (512, 188)]);
        assert_eq!(passes_with(0, 3, 8, |_, _| 0), vec![(0, 1), (1, 1), (2, 1)]);
    }

    #[test]
    fn the_default_chunk_is_8192_rows() {
        assert_eq!(DEFAULT_PREFILL_CHUNK_ROWS, 8_192);
        assert_eq!(crate::engine::EngineConfig::default().max_prefill_rows, DEFAULT_PREFILL_CHUNK_ROWS);
        assert_eq!(passes(0, 20_000, DEFAULT_PREFILL_CHUNK_ROWS), vec![(0, 8_192), (8_192, 8_192), (16_384, 3_616)]);
        // A warm request prefills only the tail after its restore point, still in ≤ 8,192-row passes.
        assert_eq!(passes(5_632, 5_633, DEFAULT_PREFILL_CHUNK_ROWS), vec![(5_632, 1)]);
    }
}

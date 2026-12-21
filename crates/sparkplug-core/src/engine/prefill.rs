//! Prefill planning: the length of each eager pass over `[restore point, prompt end)`, and whose
//! prompt the next one reads.
use crate::ids::Position;

/// Default (and largest) prefill pass: 8,192 rows. Spark A Track 2 measured +4.25 % on an 8K
/// prefill with 8,192-row chunking against the baseline's smaller chunks, at the same peak scratch.
pub const DEFAULT_PREFILL_CHUNK_ROWS: u32 = 8_192;

/// Default prefill pass while other requests decode: 1,024 rows. Every stream waits for the pass, so
/// it is much shorter than a full one. Each pass streams the experts from memory anew, whatever its
/// length (up to 113 ms, CUDA_KERNELS.md K07), so it is not shorter still. Against the 2.28 s of
/// 8,139 rows (M2_NOTES.md §1) that is about 0.4 s a pass, at 70 % of the rows per second
/// `[ESTIMATE]`.
pub const DEFAULT_INTERLEAVED_PREFILL_ROWS: u32 = 1_024;

/// The rows of the pass at `start` of a prompt that ends at `end`: at most `max_rows`.
/// `rows_of(start, max)` may shorten it (`StatePool::prefill_pass_rows`: no more checkpoints per
/// pass than staging records).
pub(crate) fn pass_rows(start: Position, end: Position, max_rows: u32, rows_of: impl FnOnce(Position, u32) -> u32) -> u32 {
    let max = (end - start).min(max_rows as Position) as u32;
    rows_of(start, max).clamp(1, max)
}

/// Whose prompt the next pass reads when several requests have one to read: by turns that of the
/// request that came first and that of the one with the fewest rows left. So prompts of one length are
/// read one after the other, a short prompt behind a long one waits for about one pass, and nobody
/// starves, because the first in line gets every other pass at least.
#[derive(Debug, Default)]
pub(crate) struct Turns {
    shortest: bool,
}

impl Turns {
    /// Of `waiting` — each request and the rows it has left, in the order they came.
    pub fn next<T>(&mut self, mut waiting: impl Iterator<Item = (T, Position)>) -> Option<T> {
        // Of several with as few rows, `min_by_key` takes the first.
        let next = if self.shortest { waiting.min_by_key(|w| w.1) } else { waiting.next() };
        self.shortest ^= next.is_some();
        next.map(|w| w.0)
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

    /// Who gets each pass of `rows` rows until the prompts of `left` are read, one letter a request.
    fn turns(left: &[Position], rows: Position) -> String {
        let (mut turns, mut left, mut out) = (Turns::default(), left.to_vec(), String::new());
        while let Some(i) = turns.next(left.iter().copied().enumerate().filter(|w| w.1 > 0)) {
            left[i] -= left[i].min(rows);
            out.push((b'a' + i as u8) as char);
        }
        out
    }

    #[test]
    fn turns_go_to_the_first_and_to_the_shortest() {
        assert_eq!(turns(&[30], 10), "aaa");
        assert_eq!(turns(&[30, 30, 30], 10), "aaabbbccc", "prompts of one length: in the order they came");
        assert_eq!(turns(&[60, 10, 10], 10), "abacaaaa", "a short one waits for one pass, not for the whole prompt ahead of it");
        assert_eq!(turns(&[20, 60, 10], 10), "aabcbbbbb", "of two as short, the one that came first");
        assert_eq!(turns(&[10, 50, 30], 10), "acbcbcbbb");
        // Nobody to serve is nobody's turn.
        let mut t = Turns::default();
        assert_eq!((t.next(std::iter::empty::<(u8, Position)>()), t.next([('a', 9), ('b', 1)].into_iter())), (None, Some('a')));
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

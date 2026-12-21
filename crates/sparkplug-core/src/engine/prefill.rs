//! Prefill planning: eager passes of at most `max_prefill_rows` over `[restore point, prompt end)`.
use crate::ids::Position;

/// Default (and largest) prefill pass: 8,192 rows. Spark A Track 2 measured +4.25 % on an 8K
/// prefill with 8,192-row chunking against the baseline's smaller chunks, at the same peak scratch.
pub const DEFAULT_PREFILL_CHUNK_ROWS: u32 = 8_192;

/// The `(start, len)` of each pass covering `[start, end)`.
#[cfg(test)]
pub(crate) fn passes(start: Position, end: Position, max_rows: u32) -> Vec<(Position, u32)> {
    passes_with(start, end, max_rows, |_, rows| rows)
}

/// The `(start, len)` of each pass covering `[start, end)`. `rows_of(start, max)` may shorten a
/// pass (`StatePool::prefill_pass_rows`: no more checkpoints per pass than staging records).
pub(crate) fn passes_with(start: Position, end: Position, max_rows: u32, rows_of: impl Fn(Position, u32) -> u32) -> Vec<(Position, u32)> {
    let mut out = vec![];
    let mut s = start;
    while s < end {
        let max = (end - s).min(max_rows.max(1) as Position) as u32;
        let len = rows_of(s, max).clamp(1, max);
        out.push((s, len));
        s += len as Position;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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

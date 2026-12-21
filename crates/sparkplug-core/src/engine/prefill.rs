//! Prefill planning: eager passes of at most `max_prefill_rows` over `[restore point, prompt end)`.
use crate::ids::Position;

/// Default (and largest) prefill pass: 8,192 rows. Spark A Track 2 measured +4.25 % on an 8K
/// prefill with 8,192-row chunking against the baseline's smaller chunks, at the same peak scratch.
pub const DEFAULT_PREFILL_CHUNK_ROWS: u32 = 8_192;

/// The `(start, len)` of each pass covering `[start, end)`.
pub(crate) fn passes(start: Position, end: Position, max_rows: u32) -> Vec<(Position, u32)> {
    let mut out = vec![];
    let mut s = start;
    while s < end {
        let len = (end - s).min(max_rows as Position) as u32;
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
    fn the_default_chunk_is_8192_rows() {
        assert_eq!(DEFAULT_PREFILL_CHUNK_ROWS, 8_192);
        assert_eq!(crate::engine::EngineConfig::default().max_prefill_rows, DEFAULT_PREFILL_CHUNK_ROWS);
        assert_eq!(passes(0, 20_000, DEFAULT_PREFILL_CHUNK_ROWS), vec![(0, 8_192), (8_192, 8_192), (16_384, 3_616)]);
        // A warm request prefills only the tail after its restore point, still in ≤ 8,192-row passes.
        assert_eq!(passes(5_632, 5_633, DEFAULT_PREFILL_CHUNK_ROWS), vec![(5_632, 1)]);
    }
}

//! Prefill planning: eager passes of at most `max_prefill_rows` over `[restore point, prompt end)`.
use crate::ids::Position;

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
}

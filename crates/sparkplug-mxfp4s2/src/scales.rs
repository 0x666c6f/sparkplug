// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Derived in part from spark.cu (https://github.com/andginja/spark.cu): the packed scales of MXFP4 experts.
// Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE.

//! The two row packings of MXFP4-S2, bit for bit what spark.cu v7 builds at load time
//! (`pack_mxfp4_s2_w1_kernel`, `pack_mxfp4_s2_w2_kernel`, `decode_mxfp4_s2_*` in
//! `src/kernels_mxfp4.cuh`, MIT, © 2026 André Ginja).
//!
//! An MXFP4 row carries one E8M0 exponent per 32 columns. Most rows span few binades, so a row's
//! exponents are stored as the row minimum (8 bits) plus a 2-bit delta per block. A row whose span
//! exceeds 3 is marked and keeps reading its original exponents: the scale every weight is
//! multiplied by is the same byte either way, so the decoded weights are bit-identical.
//!
//! - **W1** (`[n_mid, k_lat]`, `k_lat / 32 ≤ 24` blocks per row): one `u64` per row; bits 0–7 the
//!   minimum, bits `8 + 2b … 9 + 2b` the delta of block `b`, bit 56 the fallback flag. A fallback
//!   word is exactly `1 << 56`.
//! - **W2** (`[k_lat, n_mid]`, exactly 128 blocks per row): one base byte per row (`0xFF` = fallback)
//!   and 32 delta bytes; byte `l` holds the deltas of blocks `l, l + 32, l + 64, l + 96` in bits
//!   `0–1, 2–3, 4–5, 6–7` — lane `l` of a warp reads one byte and decodes its four blocks with
//!   `iter = block / 32`. Fallback rows' delta bytes are zero here (the reference leaves them
//!   unwritten; a file must be deterministic).

/// Largest per-row exponent span a packed row may have: deltas are 2 bits.
pub const MAX_SPAN: u8 = 3;
/// Blocks a W1 word holds: 8 + 24 × 2 = 56 bits below the flag.
pub const W1_MAX_BLOCKS: usize = 24;
/// The W1 fallback word: flag set, every other bit clear.
pub const W1_FALLBACK: u64 = 1 << 56;
/// Blocks per W2 row the lane layout is built for (`n_mid = 4096`).
pub const W2_BLOCKS: usize = 128;
/// Delta bytes per W2 row: one per lane.
pub const W2_LANES: usize = 32;
/// The W2 fallback base byte.
pub const W2_FALLBACK: u8 = 0xFF;

/// `(min, max)` of a row's exponents; `None` for an empty row. One pass, over the bytes and not over references to them:
/// that is a loop the compiler vectorizes, and it is most of what packing costs.
pub fn min_max(s: &[u8]) -> Option<(u8, u8)> {
    let first = *s.first()?;
    Some(s.iter().fold((first, first), |(mn, mx), &e| (mn.min(e), mx.max(e))))
}

/// Eight deltas, a byte each, in two bits each: byte `i` goes to bits `2i` and `2i + 1`.
fn squeeze(x: u64) -> u64 {
    let x = (x | x >> 6) & 0x000F_000F_000F_000F;
    let x = (x | x >> 12) & 0x0000_00FF_0000_00FF;
    (x | x >> 24) & 0xFFFF
}

/// The W1 word of one row of `S1` (`k_lat / 32` exponents).
pub fn pack_w1_row(s: &[u8]) -> u64 {
    // A row of the real geometry fills a word. Where its length is known, the compiler needs no loop and no copy for it,
    // which is half the time.
    if let Ok(row) = <&[u8; W1_MAX_BLOCKS]>::try_from(s) {
        return w1_word(row, min_max(row).unwrap());
    }
    if s.is_empty() || s.len() > W1_MAX_BLOCKS {
        return W1_FALLBACK;
    }
    // A block that the row does not have gets the delta 0.
    let (mn, mx) = min_max(s).unwrap();
    let mut row = [mn; W1_MAX_BLOCKS];
    row[..s.len()].copy_from_slice(s);
    w1_word(&row, (mn, mx))
}

/// The word of a row that has every block, from its exponents and the least and the greatest of them.
#[inline]
fn w1_word(row: &[u8; W1_MAX_BLOCKS], (mn, mx): (u8, u8)) -> u64 {
    if mx - mn > MAX_SPAN {
        return W1_FALLBACK;
    }
    // Eight blocks at a time. None is less than `mn`, so no byte of their difference borrows from the next one.
    let least = u64::from_le_bytes([mn; 8]);
    let deltas = row.chunks_exact(8).rev().fold(0, |w, e| w << 16 | squeeze(u64::from_le_bytes(e.try_into().unwrap()) - least));
    deltas << 8 | mn as u64
}

/// Whether a W1 word sends its row to the original exponents.
#[inline]
pub fn w1_is_fallback(word: u64) -> bool {
    word & W1_FALLBACK != 0
}

/// Exponent of block `blk` of a row: from the word, or from `original_row` (the row of `S1`) when
/// the word is a fallback — the only case that reads `original_row`.
///
/// # Panics
/// If there is no such block: a word has [`W1_MAX_BLOCKS`].
#[inline]
pub fn w1_exponent(word: u64, original_row: &[u8], blk: usize) -> u8 {
    if !w1_is_fallback(word) {
        assert!(blk < W1_MAX_BLOCKS, "block {blk} of a word of {W1_MAX_BLOCKS}");
        ((word & 0xFF) + ((word >> (8 + 2 * blk)) & 3)) as u8
    } else {
        original_row[blk]
    }
}

/// The W2 base byte and 32 delta bytes of one row of `S2` (`n_mid / 32` exponents).
pub fn pack_w2_row(s: &[u8]) -> (u8, [u8; W2_LANES]) {
    let mut d = [0u8; W2_LANES];
    if s.len() != W2_BLOCKS {
        return (W2_FALLBACK, d);
    }
    let (mn, mx) = min_max(s).unwrap();
    if mx - mn > MAX_SPAN || mn == W2_FALLBACK {
        return (W2_FALLBACK, d);
    }
    for (l, byte) in d.iter_mut().enumerate() {
        *byte = (s[l] - mn) | (s[l + 32] - mn) << 2 | (s[l + 64] - mn) << 4 | (s[l + 96] - mn) << 6;
    }
    (mn, d)
}

/// Exponent of block `blk` of a W2 row (`base`, `deltas`), or of `original_row` on fallback. No row packs to a sum above
/// 255; in a damaged one it wraps, as in [`w1_exponent`].
///
/// # Panics
/// If there is no such block: a packed row has [`W2_BLOCKS`].
#[inline]
pub fn w2_exponent(base: u8, deltas: &[u8], original_row: &[u8], blk: usize) -> u8 {
    if base != W2_FALLBACK {
        assert!(blk < W2_BLOCKS, "block {blk} of a row of {W2_BLOCKS}");
        let (lane, iter) = (blk % W2_LANES, blk / W2_LANES);
        base.wrapping_add((deltas[lane] >> (2 * iter)) & 3)
    } else {
        original_row[blk]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w1_word_layout_matches_the_reference_kernel() {
        // min 120; deltas 0,1,2,3 repeating.
        let row: Vec<u8> = (0..24).map(|b| 120 + (b % 4) as u8).collect();
        let w = pack_w1_row(&row);
        assert_eq!(w & 0xFF, 120);
        assert_eq!(w >> 56, 0, "no flag, nothing above bit 55");
        for (b, &e) in row.iter().enumerate() {
            assert_eq!((w >> (8 + 2 * b)) & 3, (b % 4) as u64);
            assert_eq!(w1_exponent(w, &[], b), e);
        }
        // Span 4 → fallback, exactly 1 << 56; the original row is read.
        let mut wide = row.clone();
        wide[7] = 124;
        assert_eq!(pack_w1_row(&wide), 1u64 << 56);
        assert!((0..24).all(|b| w1_exponent(W1_FALLBACK, &wide, b) == wide[b]));
        // Block-count bounds of the reference: 0 and 25 blocks fall back.
        assert_eq!(pack_w1_row(&[]), W1_FALLBACK);
        assert_eq!(pack_w1_row(&[127; 25]), W1_FALLBACK);
        // A single block, and the extremes of the byte range.
        assert_eq!(pack_w1_row(&[255]), 255);
        assert_eq!(pack_w1_row(&[0, 3]), 3 << 10);
        assert_eq!(pack_w1_row(&[252, 255]), 252 | 3 << 10);
    }

    #[test]
    fn w2_lane_bytes_interleave_blocks_by_32() {
        let row: Vec<u8> = (0..128).map(|b| 100 + ((b / 32) as u8 + (b % 3) as u8) % 4).collect();
        let (base, d) = pack_w2_row(&row);
        assert_eq!(base, 100);
        for l in 0..32 {
            for it in 0..4 {
                assert_eq!((d[l] >> (2 * it)) & 3, row[l + 32 * it] - 100, "lane {l} iter {it}");
            }
        }
        assert!((0..128).all(|b| w2_exponent(base, &d, &[], b) == row[b]));
        // Fallbacks: span 4, a row of 0xFF (the sentinel cannot be a base), a wrong block count.
        let mut wide = row.clone();
        wide[127] = 104;
        assert_eq!(pack_w2_row(&wide), (0xFF, [0; 32]));
        assert_eq!(pack_w2_row(&[0xFF; 128]).0, 0xFF);
        assert_eq!(pack_w2_row(&[127; 64]).0, 0xFF);
        // 0xFE + delta 1 = 0xFF: a NaN exponent inside a packed row is still exact.
        let mut top = vec![0xFEu8; 128];
        top[5] = 0xFF;
        let (b, d) = pack_w2_row(&top);
        assert_eq!(b, 0xFE);
        assert_eq!(w2_exponent(b, &d, &[], 5), 0xFF);
    }

    #[test]
    fn eight_deltas_are_squeezed_into_two_bits_each_whatever_they_are() {
        for bits in 0..1u64 << 16 {
            let deltas: [u8; 8] = std::array::from_fn(|i| (bits >> (2 * i)) as u8 & 3);
            assert_eq!(squeeze(u64::from_le_bytes(deltas)), bits);
        }
    }

    #[test]
    fn every_span_up_to_three_round_trips_exhaustively_on_small_rows() {
        // All 4^3 delta patterns of 3-block rows, at three bases, through W1.
        for base in [0u8, 127, 252] {
            for pat in 0..64u32 {
                let row: Vec<u8> = (0..3).map(|b| base + ((pat >> (2 * b)) & 3) as u8).collect();
                let w = pack_w1_row(&row);
                assert!(!w1_is_fallback(w));
                assert!((0..3).all(|b| w1_exponent(w, &row, b) == row[b]));
            }
        }
    }
}

//! `PACKED_INT4G256` (docs/MUSE_W7.md §2): the 4-bit codes Meta released Muse-Glimmer in
//! (`fractional_q4`), in an order that kernels read well. The converter moves codes. It changes none.
//!
//! Every row has a scale and an offset, both FP16, for each run of 256 columns, and a weight is
//!
//! ```text
//! w = bf16((code + offset) · scale)
//! ```
//!
//! with the sum and the product in FP32, each rounded by itself: there is no fused multiply-add. This
//! is the release's formula, and its result is, bit for bit, the BF16 weight the model was trained with.
//! A run of a row therefore holds at most 16 different weights ([`values`]).
//!
//! `tile_rows` in the descriptor tells two layouts apart. With `runs = k / 256`, both end in zeros up to
//! a multiple of 128 bytes:
//!
//! - **16 rows**, for a matrix that is multiplied: `[codes | scales | offsets]`. The codes are ordered
//!   as in `INT4G32_T16`: 128 bytes for each 16 columns, in which lane `l` finds the operands of its
//!   `m16n8k16` fragment in word `l`. Then an FP16 scale for each run and row, `[runs, 16]`, and the
//!   offsets likewise.
//! - **1 row**, for a table whose rows are looked up: `[codes | scales | offsets | factor]`. The codes are
//!   in the release's order, the even column in the low half of a byte. The factor is FP32, `1 / √(mean(w²)
//!   + ε)` of the row, for the models that normalise an embedding when they look it up.
use super::{frag_col, frag_row, up, ALIGN_TILE};
use crate::numerics::{f16_to_f32, round_bf16};

/// Columns that share a scale and an offset.
pub const RUN: usize = 256;

/// Bytes per 16-row tile of a matrix with `k` columns.
pub const fn tile_stride(k: u64) -> u64 {
    up(k / RUN as u64 * (2048 + 64), ALIGN_TILE)
}

/// Where the codes, the scales and the offsets of a tile begin.
pub const fn tile_sub_offsets(k: u64) -> [u64; 4] {
    let runs = k / RUN as u64;
    [0, runs * 2048, runs * 2080, 0]
}

/// Bytes per row of a table with `k` columns.
pub const fn row_stride(k: u64) -> u64 {
    up(k / 2 + k / RUN as u64 * 4 + 4, ALIGN_TILE)
}

/// Where the codes, the scales, the offsets and the factor of a row begin.
pub const fn row_sub_offsets(k: u64) -> [u64; 4] {
    let runs = k / RUN as u64;
    [0, k / 2, k / 2 + 2 * runs, k / 2 + 4 * runs]
}

/// The weights that the 16 codes of a run stand for, given the bits of its offset and its scale.
pub fn values(offset: u16, scale: u16) -> [f32; 16] {
    let (offset, scale) = (f16_to_f32(offset), f16_to_f32(scale));
    std::array::from_fn(|code| round_bf16((code as f32 + offset) * scale))
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

/// The matrix `[n, k]` in `bytes`, row by row.
pub fn decode(bytes: &[u8], n: usize, k: usize) -> Vec<f32> {
    let (stride, [_, scales, offsets, _]) = (tile_stride(k as u64) as usize, tile_sub_offsets(k as u64).map(|o| o as usize));
    assert!(n % 16 == 0 && k % RUN == 0 && bytes.len() >= n / 16 * stride, "{} bytes are no packed INT4 matrix [{n}, {k}]", bytes.len());
    let mut out = vec![0f32; n * k];
    for (tile, rows) in bytes.chunks_exact(stride).zip(out.chunks_exact_mut(16 * k)) {
        for run in 0..k / RUN {
            let of_row = |r: usize| values(u16_at(tile, offsets + (16 * run + r) * 2), u16_at(tile, scales + (16 * run + r) * 2));
            let weights: [[f32; 16]; 16] = std::array::from_fn(of_row);
            for (i, word) in tile[run * 2048..(run + 1) * 2048].chunks_exact(4).enumerate() {
                let (word, first, lane) = (u32::from_le_bytes(word.try_into().unwrap()), run * RUN + i / 32 * 16, i % 32);
                for e in 0..8 {
                    let r = frag_row(lane, e);
                    rows[r * k + first + frag_col(lane, e)] = weights[r][(word >> (4 * e) & 0xF) as usize];
                }
            }
        }
    }
    out
}

/// The `k` weights of one row of a table. The codes, the scales and the offsets are laid out as in the
/// release, so this is the release's formula as it is written.
pub fn decode_row(row: &[u8], k: usize) -> Vec<f32> {
    let [_, scales, offsets, _] = row_sub_offsets(k as u64).map(|o| o as usize);
    let run = |i: usize| values(u16_at(row, offsets + 2 * i), u16_at(row, scales + 2 * i));
    let weights: Vec<[f32; 16]> = (0..k / RUN).map(run).collect();
    (0..k).map(|c| weights[c / RUN][(row[c / 2] >> (c % 2 * 4) & 0xF) as usize]).collect()
}

/// The factor `1 / √(mean(w²) + ε)` of one row of a table.
pub fn row_factor(row: &[u8], k: usize) -> f32 {
    let at = row_sub_offsets(k as u64)[3] as usize;
    f32::from_le_bytes(row[at..at + 4].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::{bf16_to_f32, f32_to_f16};

    /// Muse-Glimmer-1.5-30B's sizes: d_model, the output of its attention, the MLP, and the drafter's
    /// five tapped layers.
    #[test]
    fn tiles_and_rows_are_whole_lines() {
        assert_eq!([4096, 6656, 19_968, 33_280].map(tile_stride), [33_792, 54_912, 164_736, 274_560]);
        assert_eq!((tile_sub_offsets(6656), row_sub_offsets(6656)), ([0, 53_248, 54_080, 0], [0, 3328, 3380, 3432]));
        assert_eq!(row_stride(6656), 3456);
        // One run fills no line by itself.
        assert_eq!((tile_stride(256), row_stride(256)), (2176, 256));
    }

    /// Against the release's own expression, run by PyTorch on these bits (docs/MUSE_W7.md §2.4).
    #[test]
    fn a_weight_is_what_the_releases_formula_says() {
        // (offset, scale, the BF16 weights of codes 0 to 15)
        let golden: [(u16, u16, [u16; 16]); 4] = [
            (0xc78d, 0x1a3f, [0xbcbd, 0xbca4, 0xbc8b, 0xbc63, 0xbc31, 0xbbff, 0xbb9b, 0xbadc, 0x3ab4, 0x3b91, 0x3bf5, 0x3c2c, 0x3c5e, 0x3c88, 0x3ca1, 0x3cba]),
            (0xc5c1, 0x1097, [0xbb53, 0xbb2f, 0xbb0a, 0xbaca, 0xba81, 0xb9dd, 0x3911, 0x3a37, 0x3aa5, 0x3aee, 0x3b1c, 0x3b41, 0x3b65, 0x3b85, 0x3b97, 0x3baa]),
            (0x3555, 0x0123, [0x36c2, 0x37c2, 0x382a, 0x3872, 0x389e, 0x38c2, 0x38e6, 0x3905, 0x3918, 0x392a, 0x393c, 0x394e, 0x3960, 0x3972, 0x3982, 0x398b]),
            (0xca6b, 0x2e11, [0xbf9c, 0xbf90, 0xbf83, 0xbf6f, 0xbf56, 0xbf3e, 0xbf26, 0xbf0e, 0xbeeb, 0xbeba, 0xbe8a, 0xbe32, 0xbda2, 0x3c7f, 0x3de2, 0x3e52]),
        ];
        for (offset, scale, want) in golden {
            assert_eq!(values(offset, scale), want.map(bf16_to_f32), "offset {offset:#06x}, scale {scale:#06x}");
        }
    }

    /// The first rounding shows: without it, or with one rounding for both operations, some weight of
    /// these runs is another number.
    #[test]
    fn the_sum_is_rounded_before_the_product() {
        let fused = |code: usize, offset: f32, scale: f32| round_bf16(((code as f64 + offset as f64) * scale as f64) as f32);
        let mut differ = 0;
        for o in 0..4096u32 {
            let (offset, scale) = ((o * 13 + 0x8400) as u16, (0x1000 + o * 7 % 0x1000) as u16);
            let w = values(offset, scale);
            differ += (0..16).filter(|&c| fused(c, f16_to_f32(offset), f16_to_f32(scale)) != w[c]).count();
        }
        assert!(differ > 0, "65,536 weights do not tell the two apart");
    }

    /// PTX `prmt.b32 d, a, b, c`: for each of the low four nibbles of `c` a byte of `b:a`, or, with the
    /// nibble's top bit, eight copies of that byte's top bit.
    fn prmt(a: u32, b: u32, c: u32) -> u32 {
        let from = (b as u64) << 32 | a as u64;
        let byte = |i: u32| {
            let pick = c >> (4 * i);
            let byte = (from >> (8 * (pick & 7))) as u8;
            if pick & 8 == 0 {
                byte
            } else {
                (byte as i8 >> 7) as u8
            }
        };
        u32::from_le_bytes([0, 1, 2, 3].map(byte))
    }

    /// The decode of docs/MUSE_W7.md §3.2, instruction by instruction, gives a lane the four registers of
    /// its `m16n8k16` fragment with the weights of the formula in them, whatever code is in whatever place.
    #[test]
    fn the_decode_of_the_kernel_specification_is_the_formula() {
        // `lop3.b32` with this table is `m ? b : a`, bit by bit.
        assert_eq!((0xF0u8 & !0xAA) | (0xCC & 0xAA), 0xD8);
        let pick = |a: u32, b: u32, m: u32| a & !m | b & m;
        // The 16 weights of a run of a row, their low bytes apart from their high bytes.
        let planes = |w: [u16; 16]| -> [[u32; 4]; 2] {
            let pair = |i: usize| (w[2 * i + 1] as u32) << 16 | w[2 * i] as u32;
            [0x6420, 0x7531].map(|bytes| std::array::from_fn(|j| prmt(pair(2 * j), pair(2 * j + 1), bytes)))
        };
        let fragment = |w: u32, rows: [&[[u32; 4]; 2]; 2]| -> [u32; 4] {
            let (sel, up) = (w & 0x7777_7777, w << 4);
            let mut a = [0; 4];
            for (r, (bytes, signs)) in [(0x4420, 0xEAC8), (0x4431, 0xFBD9)].into_iter().enumerate() {
                let (s, m) = (prmt(sel, 0, bytes), prmt(up, w, signs));
                let [l, h] = rows[r].map(|p| pick(prmt(p[0], p[1], s), prmt(p[2], p[3], s), m));
                (a[r], a[r + 2]) = (prmt(l, h, 0x5140), prmt(l, h, 0x7362));
            }
            a
        };
        // Rows g and g + 8 of a lane, by the bits of their offset and scale.
        let runs = [(0xc78d, 0x1a3f), (0xc5c1, 0x1097)].map(|(offset, scale)| values(offset, scale).map(|w| (w.to_bits() >> 16) as u16));
        let tables = runs.map(planes);
        // The vector of the specification, for lane 5: rows 1 and 9, columns 2, 3, 10 and 11.
        assert_eq!(fragment(0x8765_4321, [&tables[0], &tables[1]]), [0xbc8b_bca4, 0xba81_baca, 0xbb9b_bbff, 0x3aa5_3a37]);
        // Every code in every place, among others and among its like.
        let mut words: Vec<u32> = (0..16).map(|c| c * 0x1111_1111).collect();
        words.extend((0..4096u32).map(|i| i.wrapping_mul(0x9E37_79B9).rotate_left(i % 32)));
        let mut seen = [[false; 16]; 8];
        for w in words {
            let code = |e: usize| (w >> (4 * e) & 0xF) as usize;
            (0..8).for_each(|e| seen[e][code(e)] = true);
            // Register `i` holds elements 2i and 2i + 1, which are of row g if `i` is even.
            let want: [u32; 4] = std::array::from_fn(|i| (runs[i % 2][code(2 * i + 1)] as u32) << 16 | runs[i % 2][code(2 * i)] as u32);
            assert_eq!(fragment(w, [&tables[0], &tables[1]]), want, "{w:#010x}");
        }
        assert_eq!(seen, [[true; 16]; 8]);
        // Which row and which columns those are: the fragment of `mma.m16n8k16`.
        for (lane, e) in (0..32).flat_map(|l| (0..8).map(move |e| (l, e))) {
            let (i, half) = (e / 2, e % 2);
            assert_eq!((frag_row(lane, e), frag_col(lane, e)), (lane / 4 + i % 2 * 8, lane % 4 * 2 + i / 2 * 8 + half));
        }
    }

    #[test]
    fn a_code_is_where_the_layout_says() {
        let k = 512;
        let (stride, [_, scales, offsets, _]) = (tile_stride(k as u64) as usize, tile_sub_offsets(k as u64).map(|o| o as usize));
        let one = f32_to_f16(1.0).to_le_bytes();
        // Two tiles, every scale 1 and every offset 0, so that a weight is its code.
        let mut bytes = vec![0u8; 2 * stride];
        for t in 0..2 {
            for i in 0..32 {
                bytes[t * stride + scales + 2 * i..][..2].copy_from_slice(&one);
            }
        }
        // Tile 1, run 1, the third 16 columns: lane 5 has rows 1 and 9, columns 2, 3, 10 and 11.
        let word = stride + ((16 + 2) * 32 + 5) * 4;
        bytes[word..word + 4].copy_from_slice(&0x8765_4321u32.to_le_bytes());
        // And the scale and the offset of row 9 of that run.
        bytes[stride + scales + (16 + 9) * 2..][..2].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        bytes[stride + offsets + (16 + 9) * 2..][..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        let w = decode(&bytes, 32, k);
        let first = 256 + 32;
        let at = |r: usize, c: usize| w[(16 + r) * k + first + c];
        assert_eq!([at(1, 2), at(1, 3), at(1, 10), at(1, 11)], [1.0, 2.0, 5.0, 6.0]);
        assert_eq!([at(9, 2), at(9, 3), at(9, 10), at(9, 11)], [7.0, 9.0, 15.0, 17.0]);
        let others = w.iter().enumerate().filter(|(i, w)| i / k != 16 + 9 && **w != 0.0).count();
        assert_eq!(others, 4, "nothing else in the other 31 rows");

        // A row of a table: the even column is the low half of a byte.
        let mut row = vec![0u8; row_stride(k as u64) as usize];
        let [_, scales, offsets, factor] = row_sub_offsets(k as u64).map(|o| o as usize);
        (row[0], row[200]) = (0x21, 0x43);
        for i in 0..2 {
            row[scales + 2 * i..][..2].copy_from_slice(&f32_to_f16([1.0, 0.5][i]).to_le_bytes());
            row[offsets + 2 * i..][..2].copy_from_slice(&f32_to_f16([0.0, 1.0][i]).to_le_bytes());
        }
        row[factor..factor + 4].copy_from_slice(&0.25f32.to_le_bytes());
        let w = decode_row(&row, k);
        assert_eq!((w[0], w[1], w[2], w[400], w[401], w[402]), (1.0, 2.0, 0.0, 2.0, 2.5, 0.5));
        assert_eq!(row_factor(&row, k), 0.25);
    }
}

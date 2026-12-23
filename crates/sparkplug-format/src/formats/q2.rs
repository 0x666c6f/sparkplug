//! `Q2G64_CODES` / `Q2G64_PARAMS` (§6.7): the 2-bit screen of the LM head, derived from the
//! quantized INT4 head by transcribing the baseline's `quantize_rows_to_q2`.
use rayon::prelude::*;
use sparkplug_core::layouts::q2_pos;
use sparkplug_core::numerics::round_bf16;

use super::int4::Int4Matrix;
use super::round::{f16_to_f32, f32_to_f16};

/// The candidate range factors, tried as (lower, upper) pairs in this order.
pub const FACTORS: [f32; 3] = [0.70, 0.85, 1.00];

/// Best (codes, step bits, offset bits) for one row of 64 values.
pub fn quantize_row(v: &[f32]) -> ([u8; 64], u16, u16) {
    assert_eq!(v.len(), 64);
    let low = v.iter().copied().fold(f32::INFINITY, f32::min);
    let high = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let center = v.iter().sum::<f32>() / 64.0;
    let mut best: Option<([u8; 64], u16, u16, f32)> = None;
    for lower in FACTORS {
        for upper in FACTORS {
            let off_bits = f32_to_f16(center + (low - center) * lower);
            let offset = f16_to_f32(off_bits);
            let step_bits = f32_to_f16((center + (high - center) * upper - offset) / 3.0);
            let step = f16_to_f32(step_bits);
            let denom = step.max(1e-12);
            // Four codes are four values, whatever the row.
            let values = [0f32, 1.0, 2.0, 3.0].map(|q| f16_to_f32(f32_to_f16(q * step + offset)));
            let mut nearest = [0f32; 64];
            for (q, &x) in nearest.iter_mut().zip(v) {
                *q = ((x - offset) / denom).round_ties_even().clamp(0.0, 3.0);
            }
            let mut codes = [0u8; 64];
            let mut err = 0f32;
            for ((c, &q), &x) in codes.iter_mut().zip(&nearest).zip(v) {
                *c = q as u8;
                let r = values[*c as usize];
                err += (r - x) * (r - x);
            }
            if best.as_ref().is_none_or(|b| err < b.3) {
                best = Some((codes, step_bits, off_bits, err));
            }
        }
    }
    let b = best.unwrap();
    (b.0, b.1, b.2)
}

/// Builds one tile (16 vocabulary rows) of codes and params from its values `value(row, col)`.
pub fn build_tile(value: &dyn Fn(usize, usize) -> f32, groups: usize) -> (Vec<u8>, Vec<u8>) {
    let mut codes = vec![0u8; groups * 64 * 4];
    let mut params = vec![0u8; groups * 16 * 4];
    for g in 0..groups {
        let mut grid = [[0u8; 64]; 16];
        for (r, row_codes) in grid.iter_mut().enumerate() {
            let row: Vec<f32> = (0..64).map(|c| value(r, 64 * g + c)).collect();
            let (c, step, off) = quantize_row(&row);
            *row_codes = c;
            let po = (g * 16 + r) * 4;
            params[po..po + 2].copy_from_slice(&step.to_le_bytes());
            params[po + 2..po + 4].copy_from_slice(&off.to_le_bytes());
        }
        for w in 0..64 {
            let mut word = 0u32;
            for s in 0..8 {
                let (r, c) = q2_pos(w, s);
                word |= (grid[r][c] as u32) << (2 * s) | (grid[r][c + 16] as u32) << (2 * s + 16);
            }
            let o = (g * 64 + w) * 4;
            codes[o..o + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    (codes, params)
}

/// Builds `(codes, params)` for a head `[V, D]` from its quantized INT4 form. Values are the
/// baseline's BF16 dequantization `bf16((code − zp) · scale)`.
pub fn build(head: &Int4Matrix) -> (Vec<u8>, Vec<u8>) {
    let (v, d) = (head.n, head.k);
    assert!(v % 16 == 0 && d % 64 == 0, "Q2G64 needs V % 16 == 0 and D % 64 == 0");
    let tiles: Vec<(Vec<u8>, Vec<u8>)> = (0..v / 16).into_par_iter().map(|t| build_tile(&|r, c| round_bf16(head.value(16 * t + r, c)), d / 64)).collect();
    let mut codes = Vec::with_capacity(v / 16 * d * 4);
    let mut params = Vec::with_capacity(v / 16 * d);
    for (c, p) in tiles {
        codes.extend_from_slice(&c);
        params.extend_from_slice(&p);
    }
    (codes, params)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::layouts::q2_decode;
    use sparkplug_core::numerics;

    #[test]
    fn row_search_worked_example() {
        // Expected values from an independent Python transcription of §6.7 (struct 'e' for FP16).
        let v: Vec<f32> = (0..64).map(|i| ((i * 13) % 64) as f32 / 32.0 - 1.0).collect();
        let (codes, step, off) = quantize_row(&v);
        assert_eq!((step, off), (EXPECT_STEP, EXPECT_OFF));
        assert_eq!(&codes[..8], &EXPECT_CODES);
    }
    const EXPECT_STEP: u16 = 0x3759;
    const EXPECT_OFF: u16 = 0xB9A3;
    const EXPECT_CODES: [u8; 8] = [0, 0, 1, 2, 3, 0, 0, 1];

    /// What [`quantize_row`] gives.
    type Row = ([u8; 64], u16, u16);

    /// One weight after the other (§6.7), and which of the candidates it is.
    fn by_definition(v: &[f32]) -> (Row, usize) {
        let low = v.iter().copied().fold(f32::INFINITY, f32::min);
        let high = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let center = v.iter().sum::<f32>() / 64.0;
        let mut best: Option<(Row, usize, f32)> = None;
        for (i, (lower, upper)) in FACTORS.into_iter().flat_map(|l| FACTORS.map(|u| (l, u))).enumerate() {
            let off_bits = numerics::f32_to_f16(center + (low - center) * lower);
            let offset = numerics::f16_to_f32(off_bits);
            let step_bits = numerics::f32_to_f16((center + (high - center) * upper - offset) / 3.0);
            let step = numerics::f16_to_f32(step_bits);
            let (mut codes, mut err) = ([0u8; 64], 0f32);
            for (c, &x) in codes.iter_mut().zip(v) {
                let q = ((x - offset) / step.max(1e-12)).round_ties_even().clamp(0.0, 3.0);
                *c = q as u8;
                let r = numerics::f16_to_f32(numerics::f32_to_f16(q * step + offset));
                err += (r - x) * (r - x);
            }
            if best.as_ref().is_none_or(|b| err < b.2) {
                best = Some(((codes, step_bits, off_bits), i, err));
            }
        }
        best.map(|(row, i, _)| (row, i)).unwrap()
    }

    #[test]
    fn a_row_is_what_the_definition_says() {
        let mut won = [0; 9];
        for (i, v) in super::super::weights_of_every_kind(3, 11 * 64).chunks(64).enumerate() {
            let (want, candidate) = by_definition(v);
            assert_eq!(quantize_row(v), want, "{v:?}");
            won[candidate] += 1;
            // The head has no such value, but whoever asks for a row of them gets the same.
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut v = v.to_vec();
                v[i % 64] = bad;
                assert_eq!(quantize_row(&v), by_definition(&v).0, "{v:?}");
            }
        }
        assert!(won.iter().all(|&n| n > 0), "each candidate is the best of some row: {won:?}");
    }

    #[test]
    fn packing_places_codes_per_spec() {
        // A head whose dequantized values make row 9 of tile 0, group 0 distinctive.
        let (n, k) = (16, 64);
        let mut m = Int4Matrix { n, k, codes: vec![0; n * k], zp: vec![0; n * 2], scale: vec![0x3F80; n * 2], clipped: vec![false; n * 2] };
        // Row 9: value 15 at col 3 and col 19, everything else 0 → those two get code 3.
        m.codes[9 * k + 3] = 15;
        m.codes[9 * k + 19] = 15;
        let (codes, params) = build(&m);
        assert_eq!(codes.len(), 64 * 4, "one tile × one group × 64 words");
        assert_eq!(params.len(), 16 * 4);
        let word5 = u32::from_le_bytes(codes[20..24].try_into().unwrap());
        // Lane 5, slot 3 → (row 9, col 3) at bits 6..7 and (row 9, col 19) at bits 22..23.
        assert_eq!(word5 & (3 << 6), 3 << 6);
        assert_eq!(word5 & (3 << 22), 3 << 22);
        let dec = q2_decode(&codes, &params, n, k);
        assert!((dec[9 * k + 3] - 15.0).abs() < 0.5 && dec[9 * k + 4].abs() < 0.5);
    }
}

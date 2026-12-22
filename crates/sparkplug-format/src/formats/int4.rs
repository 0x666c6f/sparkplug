//! `INT4G32_T16` (§6.3): asymmetric INT4, groups of 32, BF16 scales, MSE clip; 16-row tiles in
//! the m16n8k16 A-operand order.
use sparkplug_core::layouts::int4_stride;
use sparkplug_core::numerics::{bf16_to_f32, f32_to_bf16};

use super::{first_non_finite, frag, not_finite};
use crate::FormatError;

/// The MSE-clip shrink factors tried after `1.0`, in order (§6.3).
pub const SHRINKS: [f32; 6] = [0.96, 0.92, 0.88, 0.84, 0.80, 0.76];

/// One quantized group of 32 weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Int4Group {
    pub codes: [u8; 32],
    pub zp: u8,
    pub scale: u16,
    /// A shrink below 1.0 won.
    pub clipped: bool,
}

fn quantize_with(w: &[f32], w_min: f32, w_max: f32, shrink: f32) -> (Int4Group, f32) {
    let scale_bits = f32_to_bf16(((w_max - w_min) * shrink / 15.0).max(f32::MIN_POSITIVE));
    let scale = bf16_to_f32(scale_bits);
    let zp = (-w_min * shrink / scale).round_ties_even().clamp(0.0, 15.0);
    let mut codes = [0u8; 32];
    let mut err = 0.0f32;
    for (c, &x) in codes.iter_mut().zip(w) {
        let q = ((x / scale).round_ties_even() + zp).clamp(0.0, 15.0);
        *c = q as u8;
        let d = (q - zp) * scale - x;
        err += d * d;
    }
    (Int4Group { codes, zp: zp as u8, scale: scale_bits, clipped: shrink != 1.0 }, err)
}

/// Quantizes one group as the baseline does, operation for operation in FP32. The weights are
/// finite: [`try_quantize`] checks that, once per matrix.
pub fn quantize_group(w: &[f32]) -> Int4Group {
    assert_eq!(w.len(), 32);
    let w_min = w.iter().copied().fold(f32::INFINITY, f32::min).min(0.0);
    let w_max = w.iter().copied().fold(f32::NEG_INFINITY, f32::max).max(0.0);
    let (mut best, mut best_err) = quantize_with(w, w_min, w_max, 1.0);
    for s in SHRINKS {
        let (g, e) = quantize_with(w, w_min, w_max, s);
        if e < best_err {
            best = g;
            best_err = e;
        }
    }
    best
}

/// A quantized matrix `[n, k]` before packing.
#[derive(Debug, Clone, PartialEq)]
pub struct Int4Matrix {
    pub n: usize,
    pub k: usize,
    /// `[n, k]` codes.
    pub codes: Vec<u8>,
    /// `[n, k/32]` zero points.
    pub zp: Vec<u8>,
    /// `[n, k/32]` BF16 scale bits.
    pub scale: Vec<u16>,
    /// Per group: whether the MSE clip changed the range.
    pub clipped: Vec<bool>,
}

impl Int4Matrix {
    /// The dequantized value of element `(r, c)`.
    pub fn value(&self, r: usize, c: usize) -> f32 {
        let g = r * (self.k / 32) + c / 32;
        (self.codes[r * self.k + c] as f32 - self.zp[g] as f32) * bf16_to_f32(self.scale[g])
    }
}

/// [`try_quantize`] of weights that are known to be finite. Panics on any other.
pub fn quantize(w: &[f32], n: usize, k: usize) -> Int4Matrix {
    try_quantize(w, n, k).unwrap_or_else(|e| panic!("{e}"))
}

/// Quantizes a row-major FP32 matrix (rows in parallel). A weight that is NaN or infinite is
/// refused: a code would turn it into some finite number.
pub fn try_quantize(w: &[f32], n: usize, k: usize) -> Result<Int4Matrix, FormatError> {
    use rayon::prelude::*;
    assert_eq!(w.len(), n * k);
    assert!(k % 32 == 0, "INT4G32 needs K % 32 == 0, got {k}");
    if let Some(i) = first_non_finite(w) {
        return Err(FormatError::Inventory(not_finite("weight", &[n as u64, k as u64], i, w[i])));
    }
    let g = k / 32;
    let rows: Vec<Vec<Int4Group>> = w.par_chunks(k).map(|row| row.chunks(32).map(quantize_group).collect()).collect();
    let mut m = Int4Matrix { n, k, codes: vec![0; n * k], zp: vec![0; n * g], scale: vec![0; n * g], clipped: vec![false; n * g] };
    for (r, groups) in rows.into_iter().enumerate() {
        for (gi, q) in groups.into_iter().enumerate() {
            m.codes[r * k + gi * 32..r * k + gi * 32 + 32].copy_from_slice(&q.codes);
            m.zp[r * g + gi] = q.zp;
            m.scale[r * g + gi] = q.scale;
            m.clipped[r * g + gi] = q.clipped;
        }
    }
    Ok(m)
}

/// Packs a quantized matrix into `N/16` tiles of `int4_stride(K)` bytes (§6.3 table).
pub fn pack(m: &Int4Matrix) -> Vec<u8> {
    assert!(m.n % 16 == 0, "INT4G32_T16 needs N % 16 == 0, got {}", m.n);
    let (k, g) = (m.k, m.k / 32);
    let stride = int4_stride(k as u64) as usize;
    let mut out = vec![0u8; (m.n / 16) * stride];
    for (t, tile) in out.chunks_mut(stride).enumerate() {
        for gi in 0..g {
            for s in 0..2 {
                for l in 0..32 {
                    let mut word = 0u32;
                    for e in 0..8 {
                        let (r, c) = frag(l, e);
                        word |= (m.codes[(16 * t + r) * k + 32 * gi + 16 * s + c] as u32) << (4 * e);
                    }
                    let o = ((2 * gi + s) * 32 + l) * 4;
                    tile[o..o + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
            let mut zpw = 0u64;
            for r in 0..16 {
                let so = g * 256 + (gi * 16 + r) * 2;
                tile[so..so + 2].copy_from_slice(&m.scale[(16 * t + r) * g + gi].to_le_bytes());
                zpw |= (m.zp[(16 * t + r) * g + gi] as u64) << (4 * r);
            }
            tile[g * 288 + gi * 8..g * 288 + gi * 8 + 8].copy_from_slice(&zpw.to_le_bytes());
        }
    }
    out
}

/// `sub_offsets` of the three planes.
pub fn sub_offsets(k: u64) -> [u64; 4] {
    let g = k / 32;
    [0, g * 256, g * 288, 0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::layouts::int4_decode;

    #[test]
    fn group_quantization_worked_examples() {
        // 0..31 / 31: range [0, 1], scale bf16(1/15) = 0.06689453125, zp 0, no clip wins.
        let w: Vec<f32> = (0..32).map(|i| i as f32 / 31.0).collect();
        let q = quantize_group(&w);
        assert_eq!(q.scale, 0x3D89, "bf16(1/15)");
        assert_eq!(q.zp, 0);
        assert_eq!(q.codes[31], 15);
        assert_eq!(q.codes[0], 0);
        // An all-zero group: scale is the smallest normal, every code equals zp = 0.
        let z = quantize_group(&[0.0; 32]);
        assert_eq!(bf16_to_f32(z.scale), f32::MIN_POSITIVE);
        assert!(z.codes.iter().all(|&c| c == z.zp));
        // A group where the MSE clip wins (shrink 0.88). Expected values from an independent
        // FP32 transcription of §6.3 in Python (struct-based bf16 RNE, round-half-even).
        let g = [
            0.265625, -1.234375, 0.609375, -0.046875, -0.515625, 0.625, 1.0, -1.375, -0.15625, -1.15625, -0.125, 1.0, 1.1875, 1.03125, -0.984375, -0.765625,
            0.375, -0.390625, -0.328125, -0.34375, -0.046875, 1.453125, -2.03125, -0.15625, 0.15625, 0.9375, -0.609375, 0.578125, -0.40625, -0.8125, -1.421875,
            1.03125,
        ];
        let q = quantize_group(&g);
        assert!(q.clipped);
        assert_eq!((q.scale, q.zp), (0x3E51, 9));
        assert_eq!(q.codes, [10, 3, 12, 9, 6, 12, 14, 2, 8, 3, 8, 14, 15, 14, 4, 5, 11, 7, 7, 7, 9, 15, 0, 8, 10, 14, 6, 12, 7, 5, 2, 14]);
    }

    /// P2-14: a NaN used to be stored as `(0 − zp) · scale`, a number like any other.
    #[test]
    fn a_weight_that_is_not_finite_has_no_code() {
        let mut w = vec![0.25f32; 32 * 64];
        w[7] = -0.5;
        assert!(try_quantize(&w, 32, 64).is_ok());
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad = w.clone();
            bad[3 * 64 + 17] = v;
            assert_eq!(try_quantize(&bad, 32, 64), Err(FormatError::Inventory(format!("weight[3, 17] is {v}: a weight must be finite"))));
            assert!(std::panic::catch_unwind(|| quantize(&bad, 32, 64)).is_err());
        }
    }

    #[test]
    fn unclipped_groups_are_within_half_a_scale() {
        // Pseudo-random weights; for groups the clip did not change, |ŵ − w| ≤ scale/2 (§8.2 bound).
        let mut s = 0x1234_5678u32;
        let w: Vec<f32> = (0..32 * 64)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32 - 0.5) * 0.2
            })
            .collect();
        let m = quantize(&w, 16, 128);
        for r in 0..16 {
            for c in 0..128 {
                let g = r * 4 + c / 32;
                if !m.clipped[g] {
                    assert!((m.value(r, c) - w[r * 128 + c]).abs() <= bf16_to_f32(m.scale[g]) / 2.0 + 1e-7);
                }
            }
        }
    }

    #[test]
    fn packed_tile_places_codes_per_spec() {
        // A single non-zero code at (row 9, col 3): §6.2 gives lane 5, element 3 → word 5, nibble 3.
        let (n, k) = (16, 32);
        let mut m = Int4Matrix { n, k, codes: vec![0; n * k], zp: vec![0; n], scale: vec![0x3F80; n], clipped: vec![false; n] };
        m.codes[9 * k + 3] = 0xA;
        m.zp[2] = 7;
        m.scale[5] = 0x4000;
        let b = pack(&m);
        assert_eq!(b.len(), 384, "ceil128(296)");
        assert_eq!(b[5 * 4 + 1], 0xA0, "nibble 3 is the high half of byte 1");
        assert_eq!(b.iter().take(256).filter(|&&x| x != 0).count(), 1);
        assert_eq!(&b[256 + 10..256 + 12], &[0x00, 0x40], "scale of row 5");
        assert_eq!(b[288 + 1], 0x07, "zp of row 2 is nibble 2");
        // Row 0..15 of k-step 1 starts at word 32.
        m.codes[9 * k + 3] = 0;
        m.codes[16 + 1] = 3; // row 0, col 17 → s = 1, col 1 → lane 0, element 1
        let b = pack(&m);
        assert_eq!(b[32 * 4], 0x30);
    }

    #[test]
    fn pack_round_trips_through_the_core_decoder() {
        let w: Vec<f32> = (0..32 * 96).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.4).collect();
        let m = quantize(&w, 32, 96);
        let dec = int4_decode(&pack(&m), 32, 96).dense();
        for r in 0..32 {
            for c in 0..96 {
                assert_eq!(dec[r * 96 + c], m.value(r, c));
            }
        }
    }
}

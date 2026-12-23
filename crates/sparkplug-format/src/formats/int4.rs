//! `INT4G32_T16` (§6.3): asymmetric INT4, groups of 32, BF16 scales, MSE clip; 16-row tiles in
//! the m16n8k16 A-operand order.
use rayon::prelude::*;
use sparkplug_core::layouts::int4_stride;
use sparkplug_core::numerics::{bf16_to_f32, f32_to_bf16};

use super::{first_non_finite, not_finite, to_words};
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

/// The whole range first, then what is clipped of it. The last factor fills the lanes and wins nothing.
const TRIED: [f32; 8] = {
    let [a, b, c, d, e, f] = SHRINKS;
    [1.0, a, b, c, d, e, f, f]
};

fn code(x: f32, scale: f32, zp: f32) -> f32 {
    ((x / scale).round_ties_even() + zp).clamp(0.0, 15.0)
}

/// Quantizes one group as the baseline does, operation for operation in FP32. The weights are
/// finite: [`try_quantize`] checks that, once per matrix.
///
/// The ranges are tried side by side, each in a lane of its own: the squares of one are added up in the order of the
/// weights, as the baseline adds them. In another order the sum is another FP32, and may choose another range.
pub fn quantize_group(w: &[f32]) -> Int4Group {
    let w: &[f32; 32] = w.try_into().expect("a group of 32 weights");
    // The range has the zero in it.
    let (mut low, mut high) = ([0f32; 8], [0f32; 8]);
    for eight in w.chunks_exact(8) {
        for i in 0..8 {
            (low[i], high[i]) = (low[i].min(eight[i]), high[i].max(eight[i]));
        }
    }
    let (w_min, w_max) = (low.into_iter().fold(0.0, f32::min), high.into_iter().fold(0.0, f32::max));
    let scale_bits = TRIED.map(|shrink| f32_to_bf16(((w_max - w_min) * shrink / 15.0).max(f32::MIN_POSITIVE)));
    let scale = scale_bits.map(bf16_to_f32);
    let zp: [f32; 8] = std::array::from_fn(|i| (-w_min * TRIED[i] / scale[i]).round_ties_even().clamp(0.0, 15.0));
    let mut err = [0f32; 8];
    for &x in w {
        for i in 0..8 {
            let d = (code(x, scale[i], zp[i]) - zp[i]) * scale[i] - x;
            err[i] += d * d;
        }
    }
    // The first of the smallest.
    let best = (1..8).fold(0, |best, i| if err[i] < err[best] { i } else { best });
    Int4Group { codes: w.map(|x| code(x, scale[best], zp[best]) as u8), zp: zp[best] as u8, scale: scale_bits[best], clipped: best > 0 }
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
    assert_eq!(w.len(), n * k);
    assert!(k % 32 == 0, "INT4G32 needs K % 32 == 0, got {k}");
    if let Some(i) = first_non_finite(w) {
        return Err(FormatError::Inventory(not_finite("weight", &[n as u64, k as u64], i, w[i])));
    }
    let g = k / 32;
    let mut m = Int4Matrix { n, k, codes: vec![0; n * k], zp: vec![0; n * g], scale: vec![0; n * g], clipped: vec![false; n * g] };
    let groups = (w.par_chunks_exact(32), m.codes.par_chunks_exact_mut(32), &mut m.zp, &mut m.scale, &mut m.clipped).into_par_iter();
    groups.with_min_len(16).for_each(|(w, codes, zp, scale, clipped)| {
        let q = quantize_group(w);
        codes.copy_from_slice(&q.codes);
        (*zp, *scale, *clipped) = (q.zp, q.scale, q.clipped);
    });
    Ok(m)
}

/// The largest |stored − source| of a matrix (groups in parallel). A stored value that is not a number counts as
/// infinitely far: `f32::max` alone would pass over it.
pub(crate) fn max_abs_err(m: &Int4Matrix, w: &[f32]) -> f32 {
    let groups = (m.codes.par_chunks_exact(32), w.par_chunks_exact(32), &m.zp, &m.scale).into_par_iter();
    let error = |(codes, w, &zp, &scale): (&[u8], &[f32], &u8, &u16)| {
        let (zp, scale) = (zp as f32, bf16_to_f32(scale));
        let mut lanes = [0f32; 8];
        for (codes, w) in codes.chunks_exact(8).zip(w.chunks_exact(8)) {
            for ((l, &c), x) in lanes.iter_mut().zip(codes).zip(w) {
                let e = ((c as f32 - zp) * scale - x).abs();
                *l = l.max(if e.is_nan() { f32::INFINITY } else { e });
            }
        }
        lanes.into_iter().fold(0f32, f32::max)
    };
    groups.with_min_len(64).map(error).reduce(|| 0f32, f32::max)
}

/// Packs a quantized matrix into `N/16` tiles of `int4_stride(K)` bytes (§6.3 table), tiles in parallel.
pub fn pack(m: &Int4Matrix) -> Vec<u8> {
    assert!(m.n % 16 == 0, "INT4G32_T16 needs N % 16 == 0, got {}", m.n);
    let (k, g) = (m.k, m.k / 32);
    let stride = int4_stride(k as u64) as usize;
    let mut out = vec![0u8; (m.n / 16) * stride];
    out.par_chunks_mut(stride).enumerate().for_each(|(t, tile)| {
        let (codes, zps, scales) = (&m.codes[16 * t * k..][..16 * k], &m.zp[16 * t * g..][..16 * g], &m.scale[16 * t * g..][..16 * g]);
        let mut pairs = vec![0u8; 8 * k];
        for (pair, c) in pairs.iter_mut().zip(codes.chunks_exact(2)) {
            *pair = c[0] | c[1] << 4;
        }
        to_words::<1>(&pairs, &mut tile[..g * 256]);
        for gi in 0..g {
            let mut zpw = 0u64;
            for r in 0..16 {
                let so = g * 256 + (gi * 16 + r) * 2;
                tile[so..so + 2].copy_from_slice(&scales[r * g + gi].to_le_bytes());
                zpw |= (zps[r * g + gi] as u64) << (4 * r);
            }
            tile[g * 288 + gi * 8..g * 288 + gi * 8 + 8].copy_from_slice(&zpw.to_le_bytes());
        }
    });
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

    /// One range after the other, as the baseline has it (§6.3): the group, and which of the ranges it is.
    fn by_definition(w: &[f32]) -> (Int4Group, usize) {
        let w_min = w.iter().copied().fold(0.0, f32::min);
        let w_max = w.iter().copied().fold(0.0, f32::max);
        let mut best: Option<(Int4Group, usize, f32)> = None;
        for (i, shrink) in [1.0].into_iter().chain(SHRINKS).enumerate() {
            let scale_bits = f32_to_bf16(((w_max - w_min) * shrink / 15.0).max(f32::MIN_POSITIVE));
            let scale = bf16_to_f32(scale_bits);
            let zp = (-w_min * shrink / scale).round_ties_even().clamp(0.0, 15.0);
            let (mut codes, mut err) = ([0u8; 32], 0f32);
            for (c, &x) in codes.iter_mut().zip(w) {
                let q = ((x / scale).round_ties_even() + zp).clamp(0.0, 15.0);
                *c = q as u8;
                let d = (q - zp) * scale - x;
                err += d * d;
            }
            if best.as_ref().is_none_or(|b| err < b.2) {
                best = Some((Int4Group { codes, zp: zp as u8, scale: scale_bits, clipped: i > 0 }, i, err));
            }
        }
        best.map(|(g, i, _)| (g, i)).unwrap()
    }

    #[test]
    fn a_matrix_is_what_the_definition_says() {
        let mut w = super::super::weights_of_every_kind(1, 11 * 96);
        // Narrow ranges are for weights that lie on their grid, but for two that lie beyond both of its ends.
        let on_the_grid = |shrink: f32, zp: i32, codes: [i32; 30]| {
            let inside = codes.map(|c| (c - zp) as f32 * shrink / 15.0);
            [&[-zp as f32 / 15.0, (15 - zp) as f32 / 15.0], &inside[..]].concat()
        };
        w.extend(on_the_grid(0.88, 5, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15]));
        w.extend(on_the_grid(0.84, 6, [0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 8, 9, 9, 10, 10, 11, 12, 13, 14, 14, 15, 15, 15, 15, 15, 15, 15]));
        let (n, k) = (w.len() / 64, 64);
        let m = quantize(&w, n, k);
        let (mut won, mut worst) = ([0; 7], 0f32);
        for (g, w) in w.chunks(32).enumerate() {
            let (want, range) = by_definition(w);
            assert_eq!(quantize_group(w), want, "{w:?}");
            let stored = Int4Group { codes: m.codes[32 * g..][..32].try_into().unwrap(), zp: m.zp[g], scale: m.scale[g], clipped: m.clipped[g] };
            assert_eq!(stored, want, "group {g}");
            won[range] += 1;
            let one = Int4Matrix { n: 1, k: 32, codes: want.codes.to_vec(), zp: vec![want.zp], scale: vec![want.scale], clipped: vec![want.clipped] };
            let err = (0..32).map(|c| (one.value(0, c) - w[c]).abs()).fold(0f32, |a, e| if e.is_nan() { f32::INFINITY } else { a.max(e) });
            assert_eq!(max_abs_err(&one, w).to_bits(), err.to_bits(), "{w:?}");
            worst = worst.max(err);
        }
        assert_eq!(max_abs_err(&m, &w), worst);
        // The last two cut off more than they can win: no group is known that either is the best of.
        assert!(won[..5].iter().all(|&n| n > 0), "each range is the best of some group: {won:?}");
    }

    /// `f32::max` passes over a NaN: an infinite scale times a code of zero is one.
    #[test]
    fn a_stored_value_that_is_no_number_is_infinitely_far() {
        let mut m = Int4Matrix { n: 1, k: 64, codes: vec![3; 64], zp: vec![3; 2], scale: vec![0x3F80; 2], clipped: vec![false; 2] };
        assert_eq!(max_abs_err(&m, &[0.0; 64]), 0.0);
        m.scale[1] = 0x7F80;
        assert_eq!(max_abs_err(&m, &[0.0; 64]), f32::INFINITY);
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

//! `MXFP8_T16` (§6.4): E4M3 codes with one E8M0 exponent per (row, 32 columns), 16-row tiles.
use sparkplug_core::layouts::mxfp8_stride;
use sparkplug_core::numerics::{e4m3_to_f32, f32_to_e4m3};

use super::{first_non_finite, frag, not_finite};
use crate::FormatError;

/// A quantized matrix before packing.
#[derive(Debug, Clone, PartialEq)]
pub struct Mxfp8Matrix {
    pub n: usize,
    pub k: usize,
    pub codes: Vec<u8>,
    /// `[n, k/32]` E8M0 exponents.
    pub e8m0: Vec<u8>,
    /// Every stored value reproduces the source exactly.
    pub lossless: bool,
    pub max_abs_err: f32,
}

impl Mxfp8Matrix {
    pub fn value(&self, r: usize, c: usize) -> f32 {
        e4m3_to_f32(self.codes[r * self.k + c]) * pow2(self.e8m0[r * (self.k / 32) + c / 32] as i32 - 127)
    }
}

fn pow2(e: i32) -> f32 {
    2f32.powi(e)
}

/// The E8M0 byte of an exact power of two, or `None`.
pub fn pow2_e8m0(s: f32) -> Option<u8> {
    if !(s.is_finite() && s > 0.0) {
        return None;
    }
    let bits = s.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x7F_FFFF;
    let e = if exp == 0 {
        // Subnormal: a power of two only if exactly one mantissa bit is set.
        if man.count_ones() != 1 {
            return None;
        }
        man.trailing_zeros() as i32 - 149
    } else {
        if man != 0 {
            return None;
        }
        exp - 127
    };
    let b = e + 127;
    (0..=254).contains(&b).then_some(b as u8)
}

fn check_finite(w: &[f32], n: usize, k: usize) -> Result<(), FormatError> {
    match first_non_finite(w) {
        Some(i) => Err(FormatError::Inventory(not_finite("weight", &[n as u64, k as u64], i, w[i]))),
        None => Ok(()),
    }
}

fn finish(w: &[f32], n: usize, k: usize, scales: &[f32], e8m0: Vec<u8>) -> Mxfp8Matrix {
    let g = k / 32;
    let mut codes = vec![0u8; n * k];
    let mut lossless = true;
    let mut max_abs_err = 0f32;
    for r in 0..n {
        for c in 0..k {
            let s = scales[r * g + c / 32];
            let x = w[r * k + c];
            let q = f32_to_e4m3((x / s).clamp(-448.0, 448.0));
            codes[r * k + c] = q;
            let back = e4m3_to_f32(q) * s;
            if back != x {
                lossless = false;
            }
            max_abs_err = max_abs_err.max((back - x).abs());
        }
    }
    Mxfp8Matrix { n, k, codes, e8m0, lossless, max_abs_err }
}

/// How far a stored weight may lie from its source, as a part of the largest weight of its group. With
/// the scale that group should have, its largest weight is stored in (224, 448], where E4M3 steps by
/// 16 or 32: no weight is off by more than 1/17.
const MAX_GROUP_ERROR: f32 = 1.0 / 16.0;

/// Converts a BF16 weight with the checkpoint's F32 per-(row, 32-column) scales
/// (`quantize_weight_to_mxfp8`): every weight must be finite, every scale an exact power of two that
/// fits its group. A checkpoint whose weights changed after its scales were computed clamps the large
/// weights (scale too small) or rounds them to nothing (scale too large).
pub fn from_checkpoint(w: &[f32], qscale: &[f32], n: usize, k: usize) -> Result<Mxfp8Matrix, FormatError> {
    assert_eq!(w.len(), n * k);
    if k % 32 != 0 || qscale.len() != n * (k / 32) {
        return Err(FormatError::Inventory(format!("qscale has {} entries for [{n}, {k}]", qscale.len())));
    }
    check_finite(w, n, k)?;
    let mut e8m0 = Vec::with_capacity(qscale.len());
    for (i, &s) in qscale.iter().enumerate() {
        e8m0.push(pow2_e8m0(s).ok_or_else(|| FormatError::Inventory(format!("qscale[{i}] = {s} is not a power of two")))?);
    }
    let m = finish(w, n, k, qscale, e8m0);
    for (i, (&s, (x, q))) in qscale.iter().zip(w.chunks(32).zip(m.codes.chunks(32))).enumerate() {
        let amax = x.iter().fold(0f32, |a, x| a.max(x.abs()));
        let err = x.iter().zip(q).fold(0f32, |a, (x, &q)| a.max((e4m3_to_f32(q) * s - x).abs()));
        if err > amax * MAX_GROUP_ERROR {
            return Err(FormatError::Inventory(format!("qscale[{i}] = {s} does not fit its weights: the largest is {amax}, and one is off by {err}")));
        }
    }
    Ok(m)
}

/// The online scale of the baseline's MXFP8 linear method for tensors without checkpoint scales:
/// `exponent = clamp(ceil(log2(amax / 448)), −126, 127)`, `scale = 2^exponent`.
/// `ceil(log2(x))` is computed exactly from the bits: the smallest `e` with `2^e ≥ x`.
pub fn online_exponent(amax: f32) -> i32 {
    let x = amax / 448.0;
    if x.is_nan() || x <= 0.0 {
        return -126;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x7F_FFFF;
    let e = if exp == 0 {
        // Subnormal x < 2^-126: the clamp below takes over.
        -127
    } else if man == 0 {
        exp - 127
    } else {
        exp - 126
    };
    e.clamp(-126, 127)
}

/// [`try_online`] of weights that are known to be finite. Panics on any other.
pub fn online(w: &[f32], n: usize, k: usize) -> Mxfp8Matrix {
    try_online(w, n, k).unwrap_or_else(|e| panic!("{e}"))
}

/// Quantizes a matrix with online scales (latent projections). A weight that is NaN or infinite is
/// refused.
pub fn try_online(w: &[f32], n: usize, k: usize) -> Result<Mxfp8Matrix, FormatError> {
    assert_eq!(w.len(), n * k);
    check_finite(w, n, k)?;
    let g = k / 32;
    let mut scales = vec![0f32; n * g];
    let mut e8m0 = vec![0u8; n * g];
    for r in 0..n {
        for gi in 0..g {
            let amax = w[r * k + gi * 32..r * k + gi * 32 + 32].iter().fold(0f32, |a, x| a.max(x.abs()));
            let e = online_exponent(amax);
            scales[r * g + gi] = pow2(e);
            e8m0[r * g + gi] = (e + 127) as u8;
        }
    }
    Ok(finish(w, n, k, &scales, e8m0))
}

/// Packs into `N/16` tiles of `mxfp8_stride(K)` bytes.
pub fn pack(m: &Mxfp8Matrix) -> Vec<u8> {
    assert!(m.n % 16 == 0, "MXFP8_T16 needs N % 16 == 0, got {}", m.n);
    let (k, g) = (m.k, m.k / 32);
    let stride = mxfp8_stride(k as u64) as usize;
    let mut out = vec![0u8; (m.n / 16) * stride];
    for (t, tile) in out.chunks_mut(stride).enumerate() {
        for gi in 0..g {
            for s in 0..2 {
                for l in 0..32 {
                    for e in 0..8 {
                        let (r, c) = frag(l, e);
                        tile[((2 * gi + s) * 32 + l) * 8 + e] = m.codes[(16 * t + r) * k + 32 * gi + 16 * s + c];
                    }
                }
            }
            for r in 0..16 {
                tile[g * 512 + gi * 16 + r] = m.e8m0[(16 * t + r) * g + gi];
            }
        }
    }
    out
}

pub fn sub_offsets(k: u64) -> [u64; 4] {
    [0, (k / 32) * 512, 0, 0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::layouts::mxfp8_decode;
    use sparkplug_core::numerics::on_e4m3_grid;

    #[test]
    fn power_of_two_scales() {
        assert_eq!(pow2_e8m0(1.0), Some(127));
        assert_eq!(pow2_e8m0(0.0078125), Some(120));
        assert_eq!(pow2_e8m0(2f32.powi(-140)), None, "below the E8M0 range");
        assert_eq!(pow2_e8m0(3.0), None);
        assert_eq!(pow2_e8m0(-1.0), None);
        assert_eq!(pow2_e8m0(2f32.powi(-127)), Some(0));
    }

    #[test]
    fn online_exponent_is_the_ceiling_of_log2() {
        assert_eq!(online_exponent(448.0), 0);
        assert_eq!(online_exponent(448.1), 1);
        assert_eq!(online_exponent(224.0), -1);
        assert_eq!(online_exponent(1.0), -8, "1/448 lies in (2^-9, 2^-8]");
        assert_eq!(online_exponent(0.0), -126);
        assert_eq!(online_exponent(1e30), 91, "1e30/448 ≈ 2^90.8");
    }

    #[test]
    fn checkpoint_scales_and_the_e4m3_grid() {
        // Values on the E4M3 grid times a power-of-two scale convert losslessly.
        let (n, k) = (16, 32);
        let w: Vec<f32> = (0..n * k).map(|i| e4m3_to_f32((i % 120) as u8) * 0.25).collect();
        assert!(w.iter().all(|x| on_e4m3_grid(x / 0.25)));
        let m = from_checkpoint(&w, &vec![0.25; n], n, k).unwrap();
        assert!(m.lossless && m.max_abs_err == 0.0);
        assert!(m.e8m0.iter().all(|&e| e == 125));
        // An off-grid value is rounded and the tensor is not flagged lossless.
        let mut w2 = w.clone();
        w2[1] = 0.3;
        let m2 = from_checkpoint(&w2, &vec![0.25; n], n, k).unwrap();
        assert!(!m2.lossless);
        assert!(from_checkpoint(&w, &vec![0.3; n], n, k).is_err());
    }

    /// P2-16: scales that belong to other weights than these.
    #[test]
    fn a_checkpoint_scale_must_fit_its_weights() {
        let (n, k) = (16, 64);
        // Every group has another largest weight, over the whole range that one scale covers.
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 101) as f32 / 50.0 - 1.0) * (1.0 + (i / 32) as f32 / 32.0)).collect();
        let fit: Vec<f32> = w.chunks(32).map(|g| pow2(online_exponent(g.iter().fold(0f32, |a, x| a.max(x.abs()))))).collect();
        let with = |f: f32| from_checkpoint(&w, &fit.iter().map(|s| s * f).collect::<Vec<_>>(), n, k);
        assert_eq!(with(1.0).unwrap(), online(&w, n, k));
        // Too large costs the range below the smallest weights first, which E4M3 has to spare.
        for f in [2.0, 64.0, 4096.0] {
            with(f).unwrap_or_else(|e| panic!("× {f}: {e}"));
        }
        for f in [0.5, 1.0 / 64.0, 65536.0] {
            assert!(matches!(with(f), Err(FormatError::Inventory(m)) if m.contains("does not fit its weights")), "× {f}");
        }
        // One group in the middle is enough, and is named.
        let mut one = fit.clone();
        one[13] /= 64.0;
        let e = from_checkpoint(&w, &one, n, k).unwrap_err();
        assert!(matches!(&e, FormatError::Inventory(m) if m.starts_with(&format!("qscale[13] = {} does not fit", one[13]))), "{e}");

        // The worst a fitting scale does: 272 lies half-way between 256 and 288. A group of zeros fits any.
        let mut w = vec![0f32; 2 * 32];
        w[32] = 272.0;
        let m = from_checkpoint(&w, &[4.0, 1.0], 2, 32).unwrap();
        assert_eq!(m.max_abs_err / 272.0, 1.0 / 17.0);
    }

    #[test]
    fn a_weight_that_is_not_finite_has_no_code() {
        let (n, k) = (16, 32);
        for v in [f32::NAN, f32::INFINITY] {
            let mut w = vec![0.5f32; n * k];
            w[2 * k + 5] = v;
            let want = Err(FormatError::Inventory(format!("weight[2, 5] is {v}: a weight must be finite")));
            assert_eq!(try_online(&w, n, k), want);
            assert_eq!(from_checkpoint(&w, &vec![0.25; n], n, k), want);
        }
    }

    #[test]
    fn packed_tile_places_codes_per_spec() {
        let (n, k) = (16, 32);
        let mut m = Mxfp8Matrix { n, k, codes: vec![0; n * k], e8m0: vec![127; n], lossless: true, max_abs_err: 0.0 };
        m.codes[9 * k + 3] = 0x5A; // lane 5, element 3 of k-step 0
        m.codes[16 + 1] = 0x11; // row 0, col 17: k-step 1, lane 0, element 1
        m.e8m0[4] = 120;
        let b = pack(&m);
        assert_eq!(b.len(), 640, "ceil128(528)");
        assert_eq!(b[5 * 8 + 3], 0x5A);
        assert_eq!(b[32 * 8 + 1], 0x11);
        assert_eq!(b[512 + 4], 120);
    }

    #[test]
    fn online_round_trips_through_the_core_decoder() {
        let (n, k) = (32, 64);
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
        let m = online(&w, n, k);
        let dec = mxfp8_decode(&pack(&m), n, k).dense();
        for r in 0..n {
            for c in 0..k {
                assert_eq!(dec[r * k + c], m.value(r, c));
                // E4M3 has 3 mantissa bits: relative error ≤ 2^-4 of the group amax scale.
                assert!((m.value(r, c) - w[r * k + c]).abs() <= 1.0 / 16.0 + 1e-6);
            }
        }
    }
}

//! The two formats the trellis is compared with, as plain round-to-nearest codes on the same
//! tensors: the W25 code structure and MXFP4 (WEIGHT_FORMAT.md §6.5, §6.6). Neither has LDLQ here,
//! so the figures compare code structures, not the converter of ADR-004.
use sparkplug_core::layouts::W25_CODEBOOK;
use sparkplug_core::numerics::{f16_to_f32, round_f16};

/// Stored bits per weight of the W25 structure: 2-bit codes and one FP16 scale per 64 weights.
pub const W25_BPW: f64 = 2.25;
/// Stored bits per weight of MXFP4: E2M1 codes and one E8M0 scale per 32 weights.
pub const MXFP4_BPW: f64 = 4.25;

/// The level closest to `x`, of levels that ascend.
fn nearest(levels: &[f32], x: f32) -> f32 {
    // Far enough out, all levels are equally far in FP32, and the first one would win on the other side too.
    let x = x.clamp(levels[0], levels[levels.len() - 1]);
    levels.iter().copied().fold(levels[0], |best, l| if (l - x).abs() < (best - x).abs() { l } else { best })
}

/// 2-bit codes on the W25 codebook with one FP16 scale per group of 64 consecutive weights; the
/// scale is refined by least squares. Weights beyond the largest FP16 scale are clipped. `w` must be
/// finite and `w.len()` a multiple of 64.
pub fn w25_like(w: &[f32]) -> Vec<f32> {
    assert_eq!(w.len() % 64, 0);
    let levels = W25_CODEBOOK.map(f16_to_f32);
    let mut out = vec![0f32; w.len()];
    for (src, dst) in w.chunks_exact(64).zip(out.chunks_exact_mut(64)) {
        let mut scale = (src.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / 64.0).sqrt() as f32;
        if scale == 0.0 {
            continue;
        }
        for _ in 0..4 {
            let (num, den) = src.iter().fold((0f64, 0f64), |(n, d), &v| {
                let c = nearest(&levels, v / scale) as f64;
                (n + c * v as f64, d + c * c)
            });
            if num > 0.0 && den > 0.0 {
                scale = (num / den) as f32;
            }
        }
        scale = round_f16(scale.min(65_504.0));
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = nearest(&levels, v / scale) * scale;
        }
    }
    out
}

/// E2M1 codes with one power-of-two scale per group of 32 consecutive weights; the exponent is
/// the best of four candidates. `w` must be finite and `w.len()` a multiple of 32.
pub fn mxfp4_like(w: &[f32]) -> Vec<f32> {
    assert_eq!(w.len() % 32, 0);
    const MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut levels = [0f32; 15];
    for (i, &m) in MAGNITUDES.iter().enumerate() {
        levels[7 + i] = m;
        levels[7 - i] = -m;
    }
    let mut out = vec![0f32; w.len()];
    for (src, dst) in w.chunks_exact(32).zip(out.chunks_exact_mut(32)) {
        let max = src.iter().fold(0f32, |m, &v| m.max(v.abs()));
        if max == 0.0 {
            continue;
        }
        // The least E8M0 scale is 2⁻¹²⁷. The greatest is 2¹²⁷, and no finite weight needs more.
        let top = ((max / 6.0).log2().ceil() as i32).max(-127);
        let mut best = (f64::INFINITY, 1f32);
        for e in (top - 2).max(-127)..=top + 1 {
            let scale = 2f32.powi(e);
            let err: f64 = src.iter().map(|&v| ((nearest(&levels, v / scale) * scale - v) as f64).powi(2)).sum();
            if err < best.0 {
                best = (err, scale);
            }
        }
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = nearest(&levels, v / best.1) * best.1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::sqnr_db;
    use crate::synth::gaussian;

    #[test]
    fn baselines_on_a_gaussian_source() {
        let w = gaussian(31, 64 * 512);
        let w25 = sqnr_db(&w, &w25_like(&w));
        let fp4 = sqnr_db(&w, &mxfp4_like(&w));
        // A 2-bit Lloyd–Max quantizer leaves 0.1175 (9.30 dB); the fitted scale gains a little.
        assert!(w25 > 9.2 && w25 < 10.2, "W25 structure: {w25} dB");
        assert!(fp4 > 15.0 && fp4 < 21.0, "MXFP4: {fp4} dB");
        assert!(w25_like(&[0.0; 64]).iter().all(|&v| v == 0.0) && mxfp4_like(&[0.0; 32]).iter().all(|&v| v == 0.0));
    }

    /// Weights at both ends of FP32. The exponent of an MXFP4 scale overflowed at the three smallest numbers there are, and
    /// W25 made minus infinity of weights from 99,000 on, whatever their sign.
    #[test]
    fn every_finite_weight_has_a_finite_answer_on_its_own_side_of_zero() {
        let w = gaussian(32, 128);
        for exponent in -45..=38 {
            let scaled: Vec<f32> = w.iter().map(|v| ((*v as f64 * 10f64.powi(exponent)) as f32).clamp(f32::MIN, f32::MAX)).collect();
            for (name, decoded) in [("W25", w25_like(&scaled)), ("MXFP4", mxfp4_like(&scaled))] {
                assert!(scaled.iter().zip(&decoded).all(|(w, d)| d.is_finite() && w * d.signum() * d.abs().min(1.0) >= 0.0), "{name} at 10^{exponent}");
            }
            let plain = sqnr_db(&w, &mxfp4_like(&w));
            if (-36..=37).contains(&exponent) {
                let db = sqnr_db(&scaled, &mxfp4_like(&scaled));
                assert!((db - plain).abs() < 1.5, "MXFP4 at 10^{exponent}: {db} dB, {plain} dB at 1");
            }
        }
        for v in [f32::from_bits(1), 1e-40, f32::MIN_POSITIVE, 1e6, f32::MAX] {
            for sign in [1.0, -1.0] {
                assert!(mxfp4_like(&[sign * v; 32]).iter().all(|d| d.is_finite() && d * sign >= 0.0), "MXFP4 of {v:e}");
                assert!(w25_like(&[sign * v; 64]).iter().all(|d| d.is_finite() && d * sign >= 0.0), "W25 of {v:e}");
            }
        }
        // The largest FP16 scale times the outer level, 1.51: a weight beyond it is clipped.
        assert_eq!(w25_like(&[1e30; 64]), vec![65_504.0 * f16_to_f32(W25_CODEBOOK[3]); 64]);
    }
}

//! The two formats the trellis is compared with, as plain round-to-nearest codes on the same
//! tensors: the W25 code structure and MXFP4 (WEIGHT_FORMAT.md §6.5, §6.6). Neither has LDLQ here,
//! so the figures compare code structures, not the converter of ADR-004.
use sparkplug_core::layouts::W25_CODEBOOK;
use sparkplug_core::numerics::{f16_to_f32, round_f16};

/// Stored bits per weight of the W25 structure: 2-bit codes and one FP16 scale per 64 weights.
pub const W25_BPW: f64 = 2.25;
/// Stored bits per weight of MXFP4: E2M1 codes and one E8M0 scale per 32 weights.
pub const MXFP4_BPW: f64 = 4.25;

fn nearest(levels: &[f32], x: f32) -> f32 {
    levels.iter().copied().fold(levels[0], |best, l| if (l - x).abs() < (best - x).abs() { l } else { best })
}

/// 2-bit codes on the W25 codebook with one FP16 scale per group of 64 consecutive weights; the
/// scale is refined by least squares. `w.len()` must be a multiple of 64.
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
        scale = round_f16(scale);
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = nearest(&levels, v / scale) * scale;
        }
    }
    out
}

/// E2M1 codes with one power-of-two scale per group of 32 consecutive weights; the exponent is
/// the best of four candidates. `w.len()` must be a multiple of 32.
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
        let top = (max / 6.0).log2().ceil() as i32;
        let mut best = (f64::INFINITY, 1f32);
        for e in top - 2..=top + 1 {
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
}

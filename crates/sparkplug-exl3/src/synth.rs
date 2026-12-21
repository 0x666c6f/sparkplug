//! Synthetic tensors, reproducible from a seed (Philox4x32-10, Box–Muller).
use sparkplug_core::numerics::philox4x32_10;

/// One standard normal variate for `(seed, stream, index)`.
pub fn normal_at(seed: u64, stream: u32, index: u64) -> f32 {
    let r = philox4x32_10([index as u32, (index >> 32) as u32, stream, 0], [seed as u32, (seed >> 32) as u32]);
    let u1 = ((r[0] >> 8) as f64 + 0.5) / 16_777_216.0;
    let u2 = (r[1] >> 8) as f64 / 16_777_216.0;
    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

/// One uniform variate in `[0, 1)` for `(seed, stream, index)`.
pub fn uniform_at(seed: u64, stream: u32, index: u64) -> f32 {
    let r = philox4x32_10([index as u32, (index >> 32) as u32, stream, 1], [seed as u32, (seed >> 32) as u32]);
    (r[0] >> 8) as f32 / 16_777_216.0
}

/// `n` independent standard normal values.
pub fn gaussian(seed: u64, n: usize) -> Vec<f32> {
    (0..n as u64).map(|i| normal_at(seed, 0, i)).collect()
}

/// Shape of a synthetic routed-expert matrix before the input rotation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertLike {
    /// Standard deviation of a typical weight.
    pub base: f32,
    /// Log-normal spread of the row norms (σ of the logarithm).
    pub row_spread: f32,
    /// Log-normal spread of the column norms.
    pub col_spread: f32,
    /// Fraction of weights that are outliers.
    pub outlier_fraction: f32,
    /// Factor an outlier is multiplied by.
    pub outlier_gain: f32,
}

impl Default for ExpertLike {
    /// An assumption, not a measurement: rows and columns spread by a factor of about 1.4, and
    /// one weight in 200 is eight times larger than its neighbours.
    fn default() -> Self {
        ExpertLike { base: 0.02, row_spread: 0.35, col_spread: 0.35, outlier_fraction: 0.005, outlier_gain: 8.0 }
    }
}

/// A `[rows, cols]` matrix with log-normal row and column norms and sparse outliers.
pub fn expert_like(seed: u64, rows: usize, cols: usize, shape: &ExpertLike) -> Vec<f32> {
    let row: Vec<f32> = (0..rows as u64).map(|r| (shape.row_spread * normal_at(seed, 1, r)).exp()).collect();
    let col: Vec<f32> = (0..cols as u64).map(|c| (shape.col_spread * normal_at(seed, 2, c)).exp()).collect();
    let mut w = Vec::with_capacity(rows * cols);
    for (r, &rs) in row.iter().enumerate() {
        for (c, &cs) in col.iter().enumerate() {
            let i = (r * cols + c) as u64;
            let gain = if uniform_at(seed, 3, i) < shape.outlier_fraction { shape.outlier_gain } else { 1.0 };
            w.push(shape.base * rs * cs * gain * normal_at(seed, 0, i));
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_has_unit_moments_and_is_reproducible() {
        let x = gaussian(11, 200_000);
        let mean: f64 = x.iter().map(|&v| v as f64).sum::<f64>() / x.len() as f64;
        let var: f64 = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / x.len() as f64;
        let kurt: f64 = x.iter().map(|&v| (v as f64 - mean).powi(4)).sum::<f64>() / x.len() as f64 / (var * var);
        assert!(mean.abs() < 0.01 && (var - 1.0).abs() < 0.02 && (kurt - 3.0).abs() < 0.1, "mean {mean}, variance {var}, kurtosis {kurt}");
        assert_eq!(x[..64], gaussian(11, 64)[..]);
        assert_ne!(x[..64], gaussian(12, 64)[..]);
    }

    #[test]
    fn expert_like_is_heavy_tailed() {
        let w = expert_like(5, 64, 128, &ExpertLike::default());
        let var: f64 = w.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / w.len() as f64;
        let kurt: f64 = w.iter().map(|&v| (v as f64).powi(4)).sum::<f64>() / w.len() as f64 / (var * var);
        assert!(kurt > 6.0, "kurtosis {kurt}: the source is meant to be far from Gaussian");
    }
}

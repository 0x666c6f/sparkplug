//! Error measures of a quantized tensor.

/// Squared error relative to the energy of the reference: `Σ(w − ŵ)² / Σw²`.
pub fn relative_mse(reference: &[f32], decoded: &[f32]) -> f64 {
    assert_eq!(reference.len(), decoded.len());
    let energy: f64 = reference.iter().map(|&w| w as f64 * w as f64).sum();
    let error: f64 = reference.iter().zip(decoded.iter()).map(|(&w, &d)| (w as f64 - d as f64).powi(2)).sum();
    error / energy
}

/// Signal-to-quantization-noise ratio in dB: `−10 · log10(relative_mse)`.
pub fn sqnr_db(reference: &[f32], decoded: &[f32]) -> f64 {
    -10.0 * relative_mse(reference, decoded).log10()
}

/// The SQNR no code of `bpw` bits per weight can exceed on a Gaussian source: `6.02 · bpw` dB.
pub fn gaussian_bound_db(bpw: f64) -> f64 {
    20.0 * bpw * 2f64.log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqnr_of_a_known_error() {
        let w = [1.0f32, -1.0, 1.0, -1.0];
        let d = [0.9f32, -0.9, 0.9, -0.9];
        assert!((relative_mse(&w, &d) - 0.01).abs() < 1e-7);
        assert!((sqnr_db(&w, &d) - 20.0).abs() < 1e-4);
        assert!((gaussian_bound_db(2.0) - 12.041).abs() < 1e-3);
    }
}

//! Error measures of a quantized tensor.

/// Squared error relative to the energy of the reference: `Σ(w − ŵ)² / Σw²`. A tensor of zeros that comes back as zeros has
/// no error, and any other answer to it an infinite one.
pub fn relative_mse(reference: &[f32], decoded: &[f32]) -> f64 {
    assert_eq!(reference.len(), decoded.len());
    let sums = |(error, energy): (f64, f64), (&w, &d): (&f32, &f32)| {
        let (w, d) = (w as f64, d as f64);
        (error + (w - d) * (w - d), energy + w * w)
    };
    let (error, energy) = reference.iter().zip(decoded).fold((0.0, 0.0), sums);
    if error == 0.0 {
        return 0.0;
    }
    error / energy
}

/// Signal-to-quantization-noise ratio in dB: `−10 · log10(relative_mse)`. Infinite if there is no error.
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

    /// 0/0 was a NaN, and a matrix of zeros gave a ladder of NaNs.
    #[test]
    fn a_tensor_of_zeros_has_no_error_or_an_infinite_one() {
        assert_eq!((relative_mse(&[0.0; 4], &[0.0, -0.0, 0.0, 0.0]), relative_mse(&[], &[])), (0.0, 0.0));
        assert_eq!((sqnr_db(&[0.0; 4], &[0.0; 4]), sqnr_db(&[1.0, 2.0], &[1.0, 2.0])), (f64::INFINITY, f64::INFINITY));
        assert_eq!((relative_mse(&[0.0; 2], &[0.0, 1e-30]), sqnr_db(&[0.0; 2], &[0.0, 1e-30])), (f64::INFINITY, f64::NEG_INFINITY));
        // Not a number stays what it is: it is no small error.
        assert!(relative_mse(&[1.0, 2.0], &[1.0, f32::NAN]).is_nan() && relative_mse(&[f32::NAN], &[0.0]).is_nan());
    }

    /// The two sums in one pass are the two sums one after the other, to the last bit.
    #[test]
    fn the_error_is_the_quotient_of_two_sums() {
        use crate::synth::gaussian;
        for n in [1, 2, 3, 7, 64, 1001] {
            let (w, d) = (gaussian(1, n), gaussian(2, n));
            let energy: f64 = w.iter().map(|&w| w as f64 * w as f64).sum();
            let error: f64 = w.iter().zip(&d).map(|(&w, &d)| (w as f64 - d as f64).powi(2)).sum();
            assert_eq!(relative_mse(&w, &d).to_bits(), (error / energy).to_bits(), "{n} weights");
        }
    }
}

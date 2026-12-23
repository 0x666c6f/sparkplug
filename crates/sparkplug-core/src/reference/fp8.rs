//! The activations of K04's FP8 path (CUDA_KERNELS.md K04, "The FP8 path"): a row of BF16 values as E4M3
//! codes with one power-of-two scale, by the rule of the device's `k_fp8_quant` (`kernels/fp8.cuh`).
//!
//! The path is lossy against K04, and this is its arithmetic, not an approximation of it: a call that
//! [`SpkLinearArgs::takes_fp8`](crate::backend::SpkLinearArgs::takes_fp8) holds for is the exact product of the
//! stored weights with these rounded activations. What a device adds to that is the order of its FP32 sums.

/// The row's scale `s`, 1 ..= 255, from the largest magnitude among its BF16 values, the bits without the
/// sign: the least `2^(s − 127)` that brings the magnitude to 448 or less, E4M3's largest. 255: the row has
/// a NaN or an infinity.
pub fn act_scale(top: u32) -> u32 {
    let e = (top + 0x1F) >> 7; // the exponent, one more when the mantissa is above 1.75
    if top >> 7 == 255 {
        255
    } else {
        e.max(9) - 8
    }
}

/// `v` to the nearest E4M3 value, ties to the even mantissa: three bits of mantissa, exponents −6 ..= 8,
/// below them steps of 2^-9, and magnitudes above 448 to 448 (`cvt.rn.satfinite.e4m3x2.f32`).
pub fn e4m3_round(v: f32) -> f32 {
    let a = v.abs();
    let r = if a.is_nan() || a >= 448.0 {
        448.0
    } else if a < 0.015625 {
        (a * 512.0).round_ties_even() / 512.0
    } else {
        // 8 ..= 16 steps of an eighth of the value's power of two; 16 is the next power.
        let step = f32::from_bits((a.to_bits() >> 23 << 23) - (3 << 23));
        (a / step).round_ties_even() * step
    };
    r.copysign(v)
}

/// A row as the tensor core's operand, and what the row's sums are multiplied by afterwards: the values
/// times `2^(127 − s)`, rounded to E4M3, and `2^(s − 127)`. A row with a NaN or an infinity has NaN for the
/// factor: every output of it is NaN.
pub fn operands(x: &[f32]) -> (Vec<f32>, f32) {
    let bf16_magnitude = |v: &f32| (v.to_bits() >> 16) & 0x7FFF;
    let s = act_scale(x.iter().map(bf16_magnitude).max().unwrap_or(0));
    if s == 255 {
        return (vec![0.0; x.len()], f32::NAN);
    }
    let (down, up) = (f32::from_bits((254 - s) << 23), f32::from_bits(s << 23));
    (x.iter().map(|&v| e4m3_round(v * down)).collect(), up)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::{bf16_to_f32, f32_to_bf16};

    /// E4M3 by its definition: sign, four bits of exponent (bias 7), three of mantissa; exponent 0 is subnormal.
    fn e4m3_values() -> Vec<f32> {
        let value = |c: u32| {
            let (e, m) = ((c >> 3) & 15, (c & 7) as f32);
            if e == 0 {
                m / 512.0
            } else {
                (1.0 + m / 8.0) * 2f32.powi(e as i32 - 7)
            }
        };
        (0..0x7F).map(value).collect()
    }

    #[test]
    fn a_value_goes_to_the_nearest_code_and_a_tie_to_the_even_one() {
        let codes = e4m3_values();
        assert_eq!((codes[0], codes[1], codes[0x7E]), (0.0, 1.0 / 512.0, 448.0));
        for (i, &c) in codes.iter().enumerate() {
            assert_eq!(e4m3_round(c), c, "code {i}");
            assert_eq!(e4m3_round(-c).to_bits(), (-c).to_bits(), "code {i}");
            let Some(&next) = codes.get(i + 1) else { continue };
            let (mid, even) = ((c + next) / 2.0, if i % 2 == 0 { c } else { next });
            assert_eq!(e4m3_round(mid), even, "the tie above code {i}");
            assert_eq!(e4m3_round(f32::from_bits(mid.to_bits() - 1)), c, "just below the tie above code {i}");
            assert_eq!(e4m3_round(f32::from_bits(mid.to_bits() + 1)), next, "just above the tie above code {i}");
        }
        assert_eq!((e4m3_round(449.0), e4m3_round(-1e9), e4m3_round(f32::INFINITY)), (448.0, -448.0, 448.0));
    }

    /// Every BF16 magnitude as a row's largest: scaled, it is in E4M3's top binade or just below its largest
    /// value, never above; and no smaller scale would hold it.
    #[test]
    fn the_scale_brings_every_largest_value_just_under_448() {
        for top in 0..0x7F80u32 {
            let (s, v) = (act_scale(top), bf16_to_f32(top as u16));
            assert!((1..=254).contains(&s), "{top:#x}");
            let scaled = v * f32::from_bits((254 - s) << 23);
            assert!(scaled <= 448.0, "{top:#x}: {scaled}");
            assert!(s == 1 || scaled > 224.0, "{top:#x}: {scaled} wastes a binade");
        }
        assert_eq!((act_scale(0x7F80), act_scale(0x7FC0), act_scale(0x7FFF)), (255, 255, 255));
    }

    #[test]
    fn a_row_keeps_its_values_within_a_sixteenth_and_its_powers_of_two_exactly() {
        let x: Vec<f32> = [3.0f32, -0.7431, 1e-3, 0.0, -2.5e-5, 448.0, 0.11, -6.02e2].iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
        let (codes, up) = operands(&x);
        assert_eq!(up, 2.0);
        for (&v, &c) in x.iter().zip(&codes) {
            assert!((c * up - v).abs() <= v.abs() / 16.0 + 448.0 * up / 131072.0, "{v} became {}", c * up);
        }
        assert_eq!((codes[0] * up, codes[3], codes[5] * up), (3.0, 0.0, 448.0));
        // The largest value alone decides the scale.
        assert_eq!(operands(&[0.25, -0.125]).1, 2f32.powi(-10));
        assert_eq!(operands(&[0.25, -0.125]).0, [256.0, -128.0]);
    }

    #[test]
    fn a_row_with_a_value_that_is_no_number_has_no_number_for_a_factor() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (codes, up) = operands(&[1.0, bad, -2.0]);
            assert!(up.is_nan() && codes == [0.0; 3]);
        }
        assert_eq!(operands(&[0.0; 4]), (vec![0.0; 4], f32::from_bits(1 << 23)));
    }
}

//! The number formats of the model's weights and state as roundings of FP32 values
//! (WEIGHT_FORMAT.md §2), and the activations of its kernels.
//!
//! These are the functions of `sparkplug-core`'s `numerics`, on values instead of bit patterns:
//! this crate depends on `libc` alone, so [`crate::fixture`] and [`crate::step`] bring their own.
//! They round to nearest, ties to even, and give the same values, bit for bit; the recorded
//! weights and logits of `tests/fixture_step.rs` hold them to that.
pub use crate::rankops::to_bf16 as bf16;

/// Rounds to FP16; 65,520 and above become infinite.
pub fn fp16(v: f32) -> f32 {
    let (sign, a) = (v.to_bits() & 0x8000_0000, v.to_bits() & 0x7fff_ffff);
    let rounded = if a >= 0x7f80_0000 {
        a
    } else if a < 0x3880_0000 {
        // Below 2⁻¹⁴ the format is a multiple of 2⁻²⁴.
        ((f32::from_bits(a) * 16_777_216.0).round_ties_even() / 16_777_216.0).to_bits()
    } else {
        let r = (a + 0x0fff + ((a >> 13) & 1)) & 0xffff_e000;
        if r >= 0x4780_0000 {
            0x7f80_0000
        } else {
            r
        }
    };
    f32::from_bits(sign | rounded)
}

/// The largest finite `float8_e4m3fn` value.
pub const E4M3_MAX: f32 = 448.0;

/// Rounds to `float8_e4m3fn`, saturating at ±448.
pub fn e4m3(v: f32) -> f32 {
    if v.is_nan() {
        return v;
    }
    let a = v.abs().min(E4M3_MAX);
    let rounded = if a < 0.015_625 {
        // Below 2⁻⁶ the format is a multiple of 2⁻⁹.
        (a * 512.0).round_ties_even() / 512.0
    } else {
        let bits = a.to_bits();
        f32::from_bits((bits + 0x7_ffff + ((bits >> 20) & 1)) & 0xfff0_0000)
    };
    rounded.copysign(v)
}

/// The value of a 4-bit E2M1 code: 0, ½, 1, 1½, 2, 3, 4, 6, and their negatives from 8 on.
pub fn e2m1(code: u8) -> f32 {
    let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(code & 7) as usize];
    if code & 8 != 0 {
        -v
    } else {
        v
    }
}

/// The value of an E8M0 scale byte: `2^(code − 127)`.
pub fn e8m0(code: u8) -> f32 {
    match code {
        255 => f32::NAN,
        // 2⁻¹²⁷ is subnormal in FP32.
        0 => f32::from_bits(0x0040_0000),
        e => f32::from_bits((e as u32) << 23),
    }
}

/// The scale of a row of E4M3 codes: the smallest power of two that brings the largest magnitude
/// under 448, or 1 if there is none.
pub fn fp8_scale(x: &[f32]) -> f32 {
    let largest = x.iter().fold(0f32, |a, v| a.max(v.abs()));
    let scale = f32::from_bits(((largest / E4M3_MAX).to_bits() + 0x7f_ffff) & 0x7f80_0000);
    if scale == 0.0 || !scale.is_finite() {
        1.0
    } else {
        scale
    }
}

/// `x` as the FP8 state holds it (KV rows, indexer keys): E4M3 codes times one [`fp8_scale`].
pub fn fp8_row(x: &[f32]) -> Vec<f32> {
    let scale = fp8_scale(x);
    x.iter().map(|&v| e4m3(v / scale) * scale).collect()
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Softplus, linear above 20.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// The clamped ReLU² of the routed experts, FP32 throughout: `c = s·tanh(x/s)`, `max(c, 0)²`.
pub fn relu2_f32(x: f32, scale: f32) -> f32 {
    let r = (scale * (x / scale).tanh()).max(0.0);
    r * r
}

/// The clamped ReLU² of the dense MLP and the shared expert: BF16 after the clamp and after the square.
pub fn relu2_bf16(x: f32, scale: f32) -> f32 {
    let r = bf16(scale * (x / scale).tanh()).max(0.0);
    bf16(r * r)
}

/// The rotation of the W25 experts: per block of 64, `H(sign ⊙ x) / 8` with the 64-point
/// Walsh–Hadamard transform `H`. It mixes a block and nothing else, so a rank that holds whole
/// blocks of an expert's hidden units rotates them alone.
pub fn wht64(x: &mut [f32], sign_mask: u64) {
    assert_eq!(x.len() % 64, 0, "the rotation works on blocks of 64");
    for block in x.chunks_exact_mut(64) {
        for (i, v) in block.iter_mut().enumerate() {
            if (sign_mask >> i) & 1 == 1 {
                *v = -*v;
            }
        }
        let mut span = 1;
        while span < 64 {
            for start in (0..64).step_by(2 * span) {
                for j in start..start + span {
                    let (a, b) = (block[j], block[j + span]);
                    (block[j], block[j + span]) = (a + b, a - b);
                }
            }
            span *= 2;
        }
        block.iter_mut().for_each(|v| *v /= 8.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every finite value of a small format, from its definition.
    fn values(exponent_bits: i32, mantissa_bits: i32, bias: i32, max: f64) -> Vec<f64> {
        let mut all = Vec::new();
        for e in 0..1 << exponent_bits {
            for m in 0..1 << mantissa_bits {
                let fraction = m as f64 / (1 << mantissa_bits) as f64;
                let v = if e == 0 { fraction * 2f64.powi(1 - bias) } else { (1.0 + fraction) * 2f64.powi(e - bias) };
                if v <= max {
                    all.push(v);
                }
            }
        }
        all
    }

    /// Between two neighbours of a format: the midpoint goes to the even one, and the FP32 values
    /// on either side of the midpoint to the nearer one.
    fn check(round: fn(f32) -> f32, values: &[f64]) {
        for (i, pair) in values.windows(2).enumerate() {
            let (low, high) = (pair[0] as f32, pair[1] as f32);
            let middle = ((pair[0] + pair[1]) / 2.0) as f32;
            assert_eq!(round(low), low);
            assert_eq!(round(middle), if i % 2 == 0 { low } else { high }, "half way between {low} and {high}");
            let (below, above) = (f32::from_bits(middle.to_bits() - 1), f32::from_bits(middle.to_bits() + 1));
            assert_eq!((round(below), round(above)), (low, high), "around {middle}");
            assert_eq!((round(-below), round(-above)), (-low, -high));
        }
    }

    #[test]
    fn small_formats_round_to_the_nearest_value_and_ties_to_the_even_one() {
        let fp16_values = values(5, 10, 15, 65_504.0);
        assert_eq!((fp16_values.len(), *fp16_values.last().unwrap()), (31 * 1_024, 65_504.0));
        check(fp16, &fp16_values);
        let e4m3_values = values(4, 3, 7, 448.0);
        assert_eq!((e4m3_values.len(), *e4m3_values.last().unwrap()), (127, 448.0));
        check(e4m3, &e4m3_values);
    }

    #[test]
    fn the_ends_of_the_formats() {
        assert_eq!((fp16(65_519.996), fp16(65_520.0), fp16(-1e9)), (65_504.0, f32::INFINITY, f32::NEG_INFINITY));
        assert_eq!((fp16(1e-9).to_bits(), fp16(-1e-9).to_bits()), (0, 0x8000_0000), "an underflow keeps its sign");
        assert!(fp16(f32::NAN).is_nan() && e4m3(f32::NAN).is_nan());
        assert_eq!((e4m3(449.0), e4m3(-1e30), e4m3(f32::INFINITY)), (448.0, -448.0, 448.0), "E4M3 saturates");
        assert_eq!((e8m0(127), e8m0(118), e8m0(1)), (1.0, 2f32.powi(-9), f32::MIN_POSITIVE));
        assert_eq!(e8m0(0), 2f32.powi(-126) / 2.0);
        assert_eq!((e2m1(7), e2m1(15), e2m1(9)), (6.0, -6.0, -0.5));
    }

    #[test]
    fn an_fp8_row_has_one_power_of_two_for_a_scale() {
        // 3 / 448 lies between 2⁻⁸ and 2⁻⁷: the scale is 2⁻⁷, and 3 = 384 · 2⁻⁷ is a code.
        assert_eq!(fp8_row(&[3.0, -1.0, 0.0]), [3.0, -1.0, 0.0]);
        assert_eq!(fp8_row(&[448.0, 1.06]), [448.0, 1.0], "scale 1: steps of 1/8 above 1");
        assert_eq!(fp8_row(&[449.0, 1.0])[0], 448.0, "scale 2: 224.5 is stored as 224");
        assert_eq!(fp8_row(&[0.0; 4]), [0.0; 4]);
    }

    #[test]
    fn the_rotation_undoes_itself_up_to_its_signs_and_keeps_to_its_block() {
        let mask = 0x8777_7888_7888_7888;
        let x: Vec<f32> = (0..128).map(|i| ((i * 37) % 64) as f32 - 31.5).collect();
        let mut whole = x.clone();
        wht64(&mut whole, mask);
        // H · H = 64 · I: rotating without signs gives the signed input back.
        let mut back = whole.clone();
        wht64(&mut back, 0);
        for (i, (b, v)) in back.iter().zip(&x).enumerate() {
            assert_eq!(*b, if (mask >> (i % 64)) & 1 == 1 { -v } else { *v }, "value {i}");
        }
        // Either block alone.
        let (mut low, mut high) = (x[..64].to_vec(), x[64..].to_vec());
        wht64(&mut low, mask);
        wht64(&mut high, mask);
        assert_eq!([low, high].concat(), whole);
    }

    #[test]
    fn activations() {
        assert_eq!((sigmoid(0.0), silu(0.0), softplus(25.0)), (0.5, 0.0, 25.0));
        assert!((softplus(0.0) - 2f32.ln()).abs() < 1e-7);
        assert_eq!((relu2_f32(-2.0, 16.0), relu2_bf16(-2.0, 16.0)), (0.0, 0.0));
        assert!((relu2_f32(1000.0, 16.0) - 256.0).abs() < 1e-3 && relu2_bf16(1000.0, 16.0) == 256.0);
        let v = relu2_bf16(3.3, 16.0);
        assert_eq!(v, bf16(v), "stored as BF16");
    }
}

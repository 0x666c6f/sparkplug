//! Scalar number formats and the two expert activations, re-implemented here so that the crate
//! stands alone (WEIGHT_FORMAT.md §2, §6.5). `tests/conformance.rs` pins every function against
//! `sparkplug_core::numerics`.
//!
//! All conversions are exact or round to nearest, ties to even.

/// IEEE binary16 bit pattern → f32 (exact; a NaN keeps its payload).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    const TWO_POW_112: f32 = f32::from_bits((127 + 112) << 23);
    let (sign, magnitude) = (((h as u32) & 0x8000) << 16, ((h as u32) & 0x7FFF) << 13);
    // Exponent and mantissa are where an f32 has them, but its exponents begin 112 lower. The product with
    // 2^112 is exact, and it makes normal numbers of the subnormal ones. No branch: a loop over a matrix
    // then converts several at a time.
    let finite = (f32::from_bits(magnitude) * TWO_POW_112).to_bits();
    f32::from_bits(sign | if magnitude < 0x1F << 23 { finite } else { magnitude | 0x7F80_0000 })
}

/// f32 → IEEE binary16 bit pattern, round to nearest even, overflow to infinity.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if man != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127;
    if e > 15 {
        return sign | 0x7C00;
    }
    if e >= -14 {
        let mut h = (((e + 15) as u32) << 10) | (man >> 13);
        let rem = man & 0x1FFF;
        // A carry out of the mantissa moves into the exponent, up to infinity: both are right.
        if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    if e < -25 {
        return sign;
    }
    // Subnormal result, unit 2^-24: the 24-bit significand shifted right by -(e + 1).
    let m = man | 0x0080_0000;
    let shift = (-1 - e) as u32;
    let h = m >> shift;
    let rem = m & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let h = if rem > half || (rem == half && h & 1 == 1) { h + 1 } else { h };
    sign | h as u16
}

/// Rounds an f32 through FP16 and back.
#[inline]
pub fn round_f16(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}

/// BF16 bit pattern → f32 (exact).
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// f32 → BF16 bit pattern, round to nearest even; NaN stays NaN.
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x0040) as u16;
    }
    let lsb = (b >> 16) & 1;
    (b.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// E2M1 (FP4) code → value. Codes 0–7: 0, 0.5, 1, 1.5, 2, 3, 4, 6; 8–15 their negatives.
#[inline]
pub const fn e2m1_to_f32(c: u8) -> f32 {
    const T: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
    T[(c & 0xF) as usize]
}

/// E8M0 exponent byte → `2^(e−127)`; 255 is NaN.
#[inline]
pub fn e8m0_to_f32(e: u8) -> f32 {
    match e {
        255 => f32::NAN,
        // 2^-127 is subnormal in f32.
        0 => f32::from_bits(0x0040_0000),
        _ => f32::from_bits((e as u32) << 23),
    }
}

/// The FP16 codebook of `W25Q2` (WEIGHT_FORMAT.md §6.5). No entry is zero: a stored W25 weight
/// is zero only when its group scale is.
pub const W25_CODEBOOK: [u16; 4] = [0xBE0B, 0xB73F, 0x373F, 0x3E0B];

/// The WHT64 sign mask the W25 kernels are built for.
pub const W25_SIGN_MASK: u64 = 0x8777_7888_7888_7888;

/// Byte and shift of weight `i` inside a 64-weight, 16-byte W25 group.
#[inline]
pub const fn w25_pos(i: usize) -> (usize, u32) {
    (2 * (i / 8) + (i % 2), (2 * ((i / 2) % 4)) as u32)
}

/// Row of element `e` of lane `l` in a 16×16 A-operand sub-tile (WEIGHT_FORMAT.md §6.2).
#[inline]
pub const fn frag_row(l: usize, e: usize) -> usize {
    l / 4 + 8 * ((e / 2) % 2)
}

/// Column of element `e` of lane `l` in a 16×16 A-operand sub-tile.
#[inline]
pub const fn frag_col(l: usize, e: usize) -> usize {
    2 * (l % 4) + (e % 2) + 8 * (e / 4)
}

/// The 64-point WHT rotation of the W25 path, `rotate(x) = H(sign ⊙ x) / 8` per block of 64.
/// `x.len()` must be a multiple of 64.
pub fn wht64_rotate(x: &mut [f32], sign_mask: u64) {
    assert_eq!(x.len() % 64, 0, "wht64 needs blocks of 64");
    for block in x.chunks_exact_mut(64) {
        for (i, v) in block.iter_mut().enumerate() {
            if (sign_mask >> i) & 1 == 1 {
                *v = -*v;
            }
        }
        let mut h = 1;
        while h < 64 {
            for i in (0..64).step_by(2 * h) {
                for j in i..i + h {
                    let (a, b) = (block[j], block[j + h]);
                    block[j] = a + b;
                    block[j + h] = a - b;
                }
            }
            h *= 2;
        }
        for v in block.iter_mut() {
            *v /= 8.0;
        }
    }
}

/// The routed experts' clamped ReLU², FP32 throughout: `c = s·tanh(x/s); r = max(c, 0); r·r`.
///
/// The result is finite and non-negative for **every** input bit pattern: `tanh` bounds the
/// clamp, and `f32::max` returns the other operand when one is NaN. Pruning relies on this.
#[inline]
pub fn clamped_relu2(x: f32, scale: f32) -> f32 {
    let c = scale * (x / scale).tanh();
    let r = c.max(0.0);
    r * r
}

/// SiLU in f32.
#[inline]
pub fn silu(x: f32) -> f32 {
    x * (1.0 / (1.0 + (-x).exp()))
}

/// Distance between two f32 values in units in the last place. `+0` and `−0` are 0 apart, two
/// NaNs are 0 apart, a NaN and a number are `u64::MAX` apart.
pub fn ulp_distance(a: f32, b: f32) -> u64 {
    if a.is_nan() || b.is_nan() {
        return if a.is_nan() && b.is_nan() { 0 } else { u64::MAX };
    }
    let key = |x: f32| -> i64 {
        let b = x.to_bits();
        let m = (b & 0x7FFF_FFFF) as i64;
        if b >> 31 == 1 {
            -m
        } else {
            m
        }
    };
    (key(a) - key(b)).unsigned_abs()
}

/// Bit equality with every NaN equal to every other NaN. `+0` and `−0` are **different**.
#[inline]
pub fn same_bits(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_values() {
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00, "the tie at the top rounds to infinity");
        assert_eq!(f32_to_f16(65519.99), 0x7BFF);
        assert_eq!(f32_to_f16(5.960_464_5e-8), 0x0001, "smallest subnormal 2^-24");
        assert_eq!(f32_to_f16(6.103_515_6e-5), 0x0400, "smallest normal 2^-14");
        assert_eq!(f32_to_f16(2.980_232_2e-8), 0x0000, "2^-25 is a tie, to even");
        assert_eq!(f32_to_f16(2.980_232_5e-8), 0x0001, "just above 2^-25");
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3C00, "tie to even");
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3C02, "tie to even, upwards");
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NAN) & 0x7C00, 0x7C00);
        assert_ne!(f32_to_f16(f32::NAN) & 0x03FF, 0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert!(f16_to_f32(0x7E00).is_nan() && f16_to_f32(0xFC00) == f32::NEG_INFINITY);
    }

    #[test]
    fn f16_round_trips_every_bit_pattern() {
        for h in 0..=u16::MAX {
            let x = f16_to_f32(h);
            if x.is_nan() {
                assert_eq!(x.to_bits(), ((h as u32 & 0x8000) << 16) | 0x7F80_0000 | ((h as u32 & 0x3FF) << 13), "{h:#06x} keeps its payload");
                assert!(f16_to_f32(f32_to_f16(x)).is_nan());
            } else {
                assert_eq!(f32_to_f16(x), h, "{h:#06x}");
            }
        }
    }

    #[test]
    fn f16_rounding_is_monotone_and_nearest() {
        // Between two adjacent FP16 values, everything below the midpoint goes down, above it up.
        for h in [0x0000u16, 0x0001, 0x03FF, 0x0400, 0x3BFF, 0x3C00, 0x7BFE] {
            let (lo, hi) = (f16_to_f32(h) as f64, f16_to_f32(h + 1) as f64);
            let mid = (lo + hi) / 2.0;
            let below = (mid - (hi - lo) / 8.0) as f32;
            let above = (mid + (hi - lo) / 8.0) as f32;
            assert_eq!(f32_to_f16(below), h, "{h:#06x} below");
            assert_eq!(f32_to_f16(above), h + 1, "{h:#06x} above");
            assert_eq!(f32_to_f16(mid as f32), if h & 1 == 0 { h } else { h + 1 }, "{h:#06x} tie");
        }
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(f32_to_bf16(1.0 + 1.0 / 256.0), 0x3F80);
        assert_eq!(f32_to_bf16(1.0 + 3.0 / 256.0), 0x3F82);
        assert_eq!(bf16_to_f32(0xC040), -3.0);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }

    #[test]
    fn small_formats() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(130), 8.0);
        assert_eq!(e8m0_to_f32(0), 2f32.powi(-127));
        assert!(e8m0_to_f32(255).is_nan());
        assert_eq!(e2m1_to_f32(7), 6.0);
        assert_eq!(e2m1_to_f32(0xB), -1.5);
        assert_eq!(e2m1_to_f32(8).to_bits(), (-0.0f32).to_bits(), "code 8 is negative zero");
        assert!(W25_CODEBOOK.iter().all(|&c| f16_to_f32(c) != 0.0 && f16_to_f32(c).is_finite()));
        assert_eq!(f16_to_f32(W25_CODEBOOK[3]), 1.510_742_2);
    }

    #[test]
    fn clamped_relu2_is_finite_for_every_input() {
        for x in [0.0, -0.0, 1.0, -3.0, 1e30, -1e30, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MIN_POSITIVE] {
            let y = clamped_relu2(x, 16.0);
            assert!(y.is_finite() && y >= 0.0, "{x} → {y}");
            assert!(y <= 256.0);
        }
        assert_eq!(clamped_relu2(0.0, 16.0).to_bits(), 0, "act(0) is +0");
        assert_eq!(clamped_relu2(-0.0, 16.0).to_bits(), 0, "act(−0) is +0");
        assert_eq!(clamped_relu2(f32::NAN, 16.0).to_bits(), 0, "act(NaN) is +0");
        assert!((clamped_relu2(1e6, 16.0) - 256.0).abs() < 1e-3);
    }

    #[test]
    fn wht64_of_zeros_is_zeros_and_orthonormal() {
        let mut z = vec![0.0f32; 64];
        wht64_rotate(&mut z, W25_SIGN_MASK);
        assert!(z.iter().all(|&v| v == 0.0));
        let x: Vec<f32> = (0..128).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.25).collect();
        let mut y = x.clone();
        wht64_rotate(&mut y, W25_SIGN_MASK);
        let (nx, ny): (f32, f32) = (x.iter().map(|v| v * v).sum(), y.iter().map(|v| v * v).sum());
        assert!((nx - ny).abs() < 1e-4 * nx);
    }

    #[test]
    fn ulp_distance_and_bit_equality() {
        assert_eq!(ulp_distance(1.0, 1.0), 0);
        assert_eq!(ulp_distance(1.0, f32::from_bits(1.0f32.to_bits() + 3)), 3);
        assert_eq!(ulp_distance(0.0, -0.0), 0);
        assert_eq!(ulp_distance(f32::from_bits(1), f32::from_bits(0x8000_0001)), 2);
        assert_eq!(ulp_distance(f32::NAN, f32::NAN), 0);
        assert_eq!(ulp_distance(f32::NAN, 1.0), u64::MAX);
        assert!(same_bits(f32::NAN, -f32::NAN) && same_bits(2.5, 2.5));
        assert!(!same_bits(0.0, -0.0), "bit equality tells the zeros apart");
    }
}

//! Scalar number formats used by the artifact and the kernels (WEIGHT_FORMAT.md §2).
//!
//! Every conversion rounds to nearest, ties to even, like PyTorch and the CUDA intrinsics.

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
    ((b.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

/// Rounds an f32 through BF16 and back.
#[inline]
pub fn round_bf16(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

/// Encodes a finite magnitude-rounded value into a minifloat with `ebits`/`mbits`/`bias`.
/// Returns (exponent field, mantissa field) or `None` on overflow of the largest finite value.
fn minifloat_round(a: f64, mbits: i32, bias: i32, max_finite: f64) -> Option<(u32, u32)> {
    if a == 0.0 {
        return Some((0, 0));
    }
    let emin = 1 - bias;
    let e = a.log2().floor() as i32;
    let e = e.max(emin);
    let q = (2f64).powi(e - mbits);
    let r = (a / q).round_ties_even() * q;
    if r > max_finite {
        return None;
    }
    if r < (2f64).powi(emin) {
        let m = (r / (2f64).powi(emin - mbits)) as u32;
        return Some((0, m));
    }
    let er = r.log2().floor() as i32;
    let m = (r / (2f64).powi(er - mbits)) as u32 - (1u32 << mbits);
    Some(((er + bias) as u32, m))
}

/// f32 → IEEE binary16 bit pattern, round to nearest even, overflow to infinity.
pub fn f32_to_f16(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7E00;
    }
    let sign = if x.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = (x as f64).abs();
    if a.is_infinite() {
        return sign | 0x7C00;
    }
    // Values at or above 65520 round to infinity under round-to-nearest-even.
    if a >= 65520.0 {
        return sign | 0x7C00;
    }
    let (e, m) = minifloat_round(a, 10, 15, 65504.0).expect("checked above");
    sign | ((e as u16) << 10) | m as u16
}

/// IEEE binary16 bit pattern → f32 (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as f32;
    match e {
        0 => sign * m * (2f32).powi(-24),
        31 => {
            if m == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + m / 1024.0) * (2f32).powi(e - 15),
    }
}

/// Rounds an f32 through FP16 and back.
#[inline]
pub fn round_f16(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}

/// Largest finite `float8_e4m3fn` value.
pub const E4M3_MAX: f32 = 448.0;

/// f32 → `float8_e4m3fn` code, round to nearest even, saturating at ±448 (NaN → 0x7F).
pub fn f32_to_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = (x as f64).abs().min(448.0);
    let (e, m) = minifloat_round(a, 3, 7, 448.0).unwrap_or((15, 6));
    sign | ((e as u8) << 3) | m as u8
}

/// `float8_e4m3fn` code → f32 (exact). 0x7F / 0xFF are NaN.
pub fn e4m3_to_f32(c: u8) -> f32 {
    let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let e = ((c >> 3) & 0xF) as i32;
    let m = (c & 7) as f32;
    if e == 15 && (c & 7) == 7 {
        return f32::NAN;
    }
    if e == 0 {
        sign * m / 8.0 * (2f32).powi(-6)
    } else {
        sign * (1.0 + m / 8.0) * (2f32).powi(e - 7)
    }
}

/// True if `x` is exactly representable as `float8_e4m3fn`.
pub fn on_e4m3_grid(x: f32) -> bool {
    x.is_finite() && e4m3_to_f32(f32_to_e4m3(x)) == x
}

/// E8M0 exponent byte → its power of two `2^(e−127)` (e = 255 is NaN).
pub fn e8m0_to_f32(e: u8) -> f32 {
    if e == 255 {
        return f32::NAN;
    }
    if e == 0 {
        // 2^-127 is subnormal in f32; build it from bits.
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits((e as u32) << 23)
}

/// E2M1 (FP4) code → value. Codes 0–7: 0, 0.5, 1, 1.5, 2, 3, 4, 6; 8–15 their negatives.
pub fn e2m1_to_f32(c: u8) -> f32 {
    const T: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = T[(c & 7) as usize];
    if c & 8 != 0 {
        -v
    } else {
        v
    }
}

/// Logistic sigmoid in f32.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiLU in f32.
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Softplus, linear above 20 (as the baseline's gates).
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// The routed experts' clamped ReLU², FP32 throughout: `c = s·tanh(x/s); r = max(c,0); r·r`.
#[inline]
pub fn clamped_relu2_f32(x: f32, scale: f32) -> f32 {
    let c = scale * (x / scale).tanh();
    let r = c.max(0.0);
    r * r
}

/// The dense MLP's clamped ReLU²: the clamped value is rounded to BF16 before squaring,
/// and the square is rounded to BF16 again (vLLM `clamped_relu2`).
#[inline]
pub fn clamped_relu2_bf16(x: f32, scale: f32) -> f32 {
    let c = round_bf16(scale * (x / scale).tanh());
    let r = c.max(0.0);
    round_bf16(r * r)
}

/// Philox4x32-10 (Salmon et al. 2011), the counter-based generator of ARCHITECTURE.md §3.5.
pub fn philox4x32_10(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    const M0: u64 = 0xD251_1F53;
    const M1: u64 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;
    let mut c = ctr;
    let mut k = key;
    for round in 0..10 {
        if round > 0 {
            k[0] = k[0].wrapping_add(W0);
            k[1] = k[1].wrapping_add(W1);
        }
        let p0 = M0 * c[0] as u64;
        let p1 = M1 * c[2] as u64;
        let (hi0, lo0) = ((p0 >> 32) as u32, p0 as u32);
        let (hi1, lo1) = ((p1 >> 32) as u32, p1 as u32);
        c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
    }
    c
}

/// The uniform variate in `[0, 1)` for a request seed and an absolute position.
pub fn uniform_at(seed: u64, position: u64) -> f32 {
    let out = philox4x32_10([position as u32, (position >> 32) as u32, 0, 0], [seed as u32, (seed >> 32) as u32]);
    (out[0] >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// `e^x` for the sampler's weights: the same bits wherever it runs.
///
/// A library `exp` is accurate, but the host's and the device's differ in the last place now and
/// then, and a sampler that draws by comparing sums of weights must compare the same numbers on
/// both sides (CUDA_KERNELS.md K14). This one is a fixed sequence of IEEE-754 double operations
/// — a multiply, an add or a `floor` each, never fused — that `k14_sample.cu` repeats one for
/// one: `k = ⌊x/ln 2 + ½⌋`, `r = (x − k·ln2_hi) − k·ln2_lo`, the Taylor polynomial of degree 13
/// in `r` by Horner's rule, and two exact scalings by powers of two. Its error is below
/// 2 units in the last place for results in the normal range; `exp64(0) = 1` exactly.
pub fn exp64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > EXP64_MAX {
        return f64::INFINITY;
    }
    if x < EXP64_MIN {
        return 0.0;
    }
    let kf = (x * EXP64_INV_LN2 + 0.5).floor();
    let r = (x - kf * EXP64_LN2_HI) - kf * EXP64_LN2_LO;
    let mut p = 1.0 / EXP64_FACTORIALS[13];
    for f in EXP64_FACTORIALS[..13].iter().rev() {
        p = p * r + 1.0 / f;
    }
    // 2^k in two factors, each a normal number, so that a subnormal result is rounded once.
    let k = kf as i64;
    let half = k >> 1;
    let pow2 = |e: i64| f64::from_bits(((e + 1023) as u64) << 52);
    p * pow2(half) * pow2(k - half)
}

/// Above this `e^x` overflows; below [`EXP64_MIN`] it is less than half the smallest subnormal.
pub const EXP64_MAX: f64 = 709.782712893384;
pub const EXP64_MIN: f64 = -745.1332191019412;
/// `1/ln 2`, and `ln 2` in two parts whose first has 21 trailing zero bits (fdlibm's split), so
/// `k·ln2_hi` is exact for every `k` in range.
pub const EXP64_INV_LN2: f64 = f64::from_bits(0x3FF7_1547_652B_82FE);
pub const EXP64_LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
pub const EXP64_LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
/// `n!` for `n = 0..=13`, all exact in a double; the polynomial's coefficients are `1/n!`.
pub const EXP64_FACTORIALS: [f64; 14] = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0, 362880.0, 3628800.0, 39916800.0, 479001600.0, 6227020800.0];

/// Reads little-endian BF16 values into f32.
pub fn bf16_slice_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}

/// Reads little-endian FP16 values into f32.
pub fn f16_slice_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}

/// Reads little-endian f32 values.
pub fn f32_slice(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Encodes f32 values as little-endian BF16.
pub fn f32_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect()
}

/// Encodes f32 values as little-endian FP16.
pub fn f32_to_f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
}

/// Encodes f32 values as little-endian f32.
pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

/// The 64-point WHT rotation of the W25 path: `rotate(x) = H(sign ⊙ x) / 8` per block of 64
/// (WEIGHT_FORMAT.md §6.5). `x.len()` must be a multiple of 64.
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
                    let a = block[j];
                    let b = block[j + h];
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        // 1 + 2^-8 is exactly halfway between 1.0 and the next BF16; ties to even (1.0).
        assert_eq!(f32_to_bf16(1.0 + 1.0 / 256.0), 0x3F80);
        // 1 + 3·2^-8 is halfway between 0x3F81 and 0x3F82; ties to even (0x3F82).
        assert_eq!(f32_to_bf16(1.0 + 3.0 / 256.0), 0x3F82);
        assert_eq!(bf16_to_f32(0xC040), -3.0);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }

    #[test]
    fn f16_known_values() {
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(5.960_464_5e-8), 0x0001); // smallest subnormal 2^-24
        assert_eq!(f32_to_f16(6.103_515_6e-5), 0x0400); // smallest normal 2^-14
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3C00); // tie → even
    }

    #[test]
    fn w25_codebook_bit_patterns_decode_to_documented_values() {
        // WEIGHT_FORMAT.md §6.5 codebook.
        assert_eq!(f16_to_f32(0xBE0B), -1.510_742_2);
        assert_eq!(f16_to_f32(0xB73F), -0.452_880_86);
        assert_eq!(f16_to_f32(0x373F), 0.452_880_86);
        assert_eq!(f16_to_f32(0x3E0B), 1.510_742_2);
    }

    #[test]
    fn e4m3_grid() {
        assert_eq!(f32_to_e4m3(448.0), 0x7E);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(f32_to_e4m3(1000.0), 0x7E); // saturates
        assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9)); // smallest subnormal
        assert_eq!(f32_to_e4m3(1.0), 0x38);
        assert_eq!(f32_to_e4m3(-1.5), 0xBC);
        assert!(e4m3_to_f32(0x7F).is_nan());
        // 1.0625 is halfway between 1.0 and 1.125: ties to even (1.0).
        assert_eq!(e4m3_to_f32(f32_to_e4m3(1.0625)), 1.0);
        assert!(on_e4m3_grid(0.875) && !on_e4m3_grid(0.9));
        for c in 0u8..=255 {
            let v = e4m3_to_f32(c);
            if v.is_finite() && !(v == 0.0 && c == 0x80) {
                assert_eq!(f32_to_e4m3(v), c, "code {c:#x}");
            }
        }
    }

    #[test]
    fn e8m0_and_e2m1() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(130), 8.0);
        assert_eq!(e8m0_to_f32(120), 2f32.powi(-7));
        assert_eq!(e2m1_to_f32(7), 6.0);
        assert_eq!(e2m1_to_f32(0xB), -1.5);
    }

    #[test]
    fn philox_known_answers() {
        // Random123 known-answer tests for philox4x32-10.
        assert_eq!(philox4x32_10([0; 4], [0; 2]), [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]);
        assert_eq!(philox4x32_10([u32::MAX; 4], [u32::MAX; 2]), [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]);
        assert_eq!(
            philox4x32_10([0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344], [0xa409_3822, 0x299f_31d0]),
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
        );
    }

    /// `exp64` of a few arguments, as first computed (and as `k14_sample.cu` computes them:
    /// `sparkplug-cuda/tests/sample.rs` holds the device to these bits and to a million more).
    const EXP64_PINNED: [(f64, u64); 6] = [
        (-1.0, 0x3fd7_8b56_362c_ef38),
        (-5.298317366548036, 0x3f74_7ae1_47ae_147d),
        (-0.3465735902799727, 0x3fe6_a09e_667f_3bcc),
        (-37.25, 0x3c93_278b_cd70_e981),
        (-744.5, 0x0000_0000_0000_0001),
        (88.7228394, 0x47f0_0000_4d65_aeee),
    ];

    #[test]
    fn exp64_is_exp_to_two_units_in_the_last_place() {
        let ulps = |a: f64, b: f64| (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs();
        let mut worst = 0;
        // The sampler's range (weights of logits within 46 of the best at T ≥ 1/16), and beyond.
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..400_000u32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            let x = match i % 4 {
                0 => -8.0 * u,
                1 => -745.0 * u,
                2 => 709.0 * u,
                _ => (-(u * 64.0) as f32 / 0.6f32) as f64,
            };
            worst = worst.max(ulps(exp64(x), x.exp()));
        }
        assert!(worst <= 2, "{worst} units in the last place");
    }

    #[test]
    fn exp64_edges() {
        assert_eq!(exp64(0.0), 1.0);
        assert_eq!(exp64(-0.0), 1.0);
        assert_eq!(exp64(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp64(f64::INFINITY), f64::INFINITY);
        assert!(exp64(f64::NAN).is_nan());
        assert_eq!(exp64(-746.0), 0.0);
        assert_eq!(exp64(710.0), f64::INFINITY);
        // Subnormal results, and the largest finite ones, are close to the library's.
        for x in [-745.0, -740.5, -709.0, -708.4, 709.7] {
            let (a, b) = (exp64(x), x.exp());
            assert!((a - b).abs() <= b * 1e-15 + 5e-324, "{x}: {a:e} against {b:e}");
        }
        // The first-order range: a tiny negative argument never gives more than 1.
        assert_eq!(exp64(-1e-40), 1.0);
        assert!(exp64(-1e-10) < 1.0);
        // Fixed bits, so that a change of the sequence of operations is seen here first.
        for (x, bits) in EXP64_PINNED {
            assert_eq!(exp64(x).to_bits(), bits, "exp64({x})");
        }
    }

    #[test]
    fn exp64_does_not_decrease_along_the_floats_the_sampler_feeds_it() {
        // Consecutive f32 arguments around the thresholds `min_p` cuts at (ln 0.005 = −5.3 up to
        // 0): the weights of a list in order of logit are in order themselves.
        for start in [-5.2983174f32, -4.6051702, -2.9957323, -std::f32::consts::LN_2, -1.0e-3, -6.5] {
            let mut x = start;
            let mut last = exp64(x as f64);
            for _ in 0..200_000 {
                x = f32::from_bits(x.to_bits() - 1); // towards zero
                let w = exp64(x as f64);
                assert!(w >= last, "exp64 decreases at {x}");
                last = w;
            }
        }
    }

    #[test]
    fn uniform_depends_only_on_seed_and_position() {
        let u = uniform_at(42, 7);
        assert_eq!(u, uniform_at(42, 7));
        assert_ne!(u, uniform_at(42, 8));
        assert_ne!(u, uniform_at(43, 7));
        assert!((0.0..1.0).contains(&u));
    }

    #[test]
    fn wht64_is_orthonormal() {
        let mask = 0x8777_7888_7888_7888u64;
        let x: Vec<f32> = (0..128).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.25).collect();
        let mut y = x.clone();
        wht64_rotate(&mut y, mask);
        let nx: f32 = x.iter().map(|v| v * v).sum();
        let ny: f32 = y.iter().map(|v| v * v).sum();
        assert!((nx - ny).abs() < 1e-4 * nx);
        // A unit vector e_0 with sign bit 0 clear maps to all +1/8.
        let mut e = vec![0.0f32; 64];
        e[0] = 1.0;
        wht64_rotate(&mut e, 0);
        assert!(e.iter().all(|&v| v == 0.125));
    }

    #[test]
    fn clamped_relu2_sites_differ_only_by_bf16_rounding() {
        assert_eq!(clamped_relu2_f32(-3.0, 16.0), 0.0);
        let x = 3.3f32;
        let a = clamped_relu2_f32(x, 16.0);
        let b = clamped_relu2_bf16(x, 16.0);
        assert!((a - b).abs() < 0.1);
        assert_eq!(b, round_bf16(b));
        // The clamp saturates at the scale: (16·tanh(big))² → 256.
        assert!((clamped_relu2_f32(1e6, 16.0) - 256.0).abs() < 1e-3);
    }
}

//! Counter-based randomness (ARCHITECTURE.md §3.5): Philox4x32-10 keyed by the request seed, with
//! the position as counter. A variate is a function of `(seed, position, stream, index)` and of
//! nothing else, so it does not depend on K, on the tree or on which drafts were accepted.
//!
//! Stream 0, index 0 is the variate the sampler of K14 draws: [`uniform_at`] is bit-identical to
//! `sparkplug_core::numerics::uniform_at` (`tests/seam.rs`). The other streams are new and are
//! used only by the rules version 1 does not have.
use crate::Position;

/// The sampler's own draw: one per position (K14).
pub const STREAM_SAMPLE: u32 = 0;
/// Acceptance tests of the rejection rule: index = rank of the child.
pub const STREAM_ACCEPT: u32 = 1;
/// The draw from the residual distribution after every child was rejected.
pub const STREAM_RESIDUAL: u32 = 2;
/// A drafter sampling children without replacement: index = rank of the child.
pub const STREAM_DRAFT: u32 = 3;
/// Gumbel noise shared by the sampler and a coupled drafter: index = token id.
pub const STREAM_GUMBEL: u32 = 4;

/// Philox4x32-10 (Salmon et al. 2011).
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

#[inline]
fn block(seed: u64, position: Position, stream: u32, index: u32) -> [u32; 4] {
    philox4x32_10([position as u32, (position >> 32) as u32, stream, index], [seed as u32, (seed >> 32) as u32])
}

/// The sampler's variate in `[0, 1)` for the token at `position`: 24 bits, as K14 draws it.
#[inline]
pub fn uniform_at(seed: u64, position: Position) -> f32 {
    (block(seed, position, STREAM_SAMPLE, 0)[0] >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// `e^x` for the sampler's weights, bit-identical to `sparkplug_core::numerics::exp64`
/// (`tests/seam.rs`): a fixed sequence of IEEE-754 double operations, never fused, that K14
/// repeats on a device. `k = ⌊x/ln 2 + ½⌋`, `r = (x − k·ln2_hi) − k·ln2_lo`, the Taylor
/// polynomial of degree 13 in `r` by Horner's rule, and two exact scalings by powers of two.
/// `exp64(0) = 1` exactly.
pub fn exp64(x: f64) -> f64 {
    // Above MAX `e^x` overflows; below MIN it is less than half the smallest subnormal.
    const MAX: f64 = 709.782712893384;
    const MIN: f64 = -745.1332191019412;
    // `1/ln 2`, and `ln 2` in two parts whose first has 21 trailing zero bits, so `k·ln2_hi` is
    // exact for every `k` in range.
    const INV_LN2: f64 = f64::from_bits(0x3FF7_1547_652B_82FE);
    const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
    // `n!` for `n = 0..=13`, all exact in a double; the polynomial's coefficients are `1/n!`.
    const FACTORIALS: [f64; 14] = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0, 362880.0, 3628800.0, 39916800.0, 479001600.0, 6227020800.0];
    if x.is_nan() {
        return x;
    }
    if x > MAX {
        return f64::INFINITY;
    }
    if x < MIN {
        return 0.0;
    }
    let kf = (x * INV_LN2 + 0.5).floor();
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    let mut p = 1.0 / FACTORIALS[13];
    for f in FACTORIALS[..13].iter().rev() {
        p = p * r + 1.0 / f;
    }
    // 2^k in two factors, each a normal number, so that a subnormal result is rounded once.
    let k = kf as i64;
    let half = k >> 1;
    let pow2 = |e: i64| f64::from_bits(((e + 1023) as u64) << 52);
    p * pow2(half) * pow2(k - half)
}

/// The weight K14 gives a logit at temperature `t`, relative to the best logit (`best_over_t` is
/// the best logit ÷ `t`): `exp64(logit ÷ t − best_over_t)`, quotient and difference in single
/// precision as `sparkplug_core::sampler::weight` takes them.
#[inline]
pub fn weight(logit: f32, t: f32, best_over_t: f32) -> f64 {
    exp64((logit / t - best_over_t) as f64)
}

/// A 53-bit variate in `[0, 1)` of `stream` at `position`.
#[inline]
pub fn uniform53(seed: u64, position: Position, stream: u32, index: u32) -> f64 {
    let b = block(seed, position, stream, index);
    ((((b[0] as u64) << 32) | b[1] as u64) >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
}

/// Standard Gumbel noise of `token` at `position`: `−ln(−ln u)` with `u` in `(0, 1)`.
///
/// The sampler adds it to `logit ÷ temperature` and takes the maximum; a drafter that adds the
/// same noise to its own logits proposes the same token whenever the two distributions agree.
#[inline]
pub fn gumbel(seed: u64, position: Position, token: u32) -> f64 {
    let b = block(seed, position, STREAM_GUMBEL, token);
    noise(((b[0] as u64) << 32) | b[1] as u64)
}

/// The noise of `u = (n + ½) ÷ 2⁵³`, `n` being the first 53 of `bits`.
#[inline]
fn noise(bits: u64) -> f64 {
    let u = ((bits >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0);
    // The largest `n` and a half round to 2⁵³. In its place stands the largest number under 1.
    -(-u.min(1.0 - f64::EPSILON / 2.0).ln()).ln()
}

/// SplitMix64: test data, synthetic token sequences and the benchmark. Never a sampler.
#[derive(Debug, Clone)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
    /// Uniform in `0..n`; `n` must not be 0.
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next_u64() as u128 * n as u128) >> 64) as u64
    }
    /// A standard normal variate (Box–Muller).
    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.unit().max(1e-300), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// The bits `sparkplug_core::numerics` pins for `exp64` (and `k14_sample.cu` reproduces).
    #[test]
    fn exp64_has_the_pinned_bits() {
        const PINNED: [(f64, u64); 6] = [
            (-1.0, 0x3fd7_8b56_362c_ef38),
            (-5.298317366548036, 0x3f74_7ae1_47ae_147d),
            (-0.3465735902799727, 0x3fe6_a09e_667f_3bcc),
            (-37.25, 0x3c93_278b_cd70_e981),
            (-744.5, 0x0000_0000_0000_0001),
            (88.7228394, 0x47f0_0000_4d65_aeee),
        ];
        for (x, bits) in PINNED {
            assert_eq!(exp64(x).to_bits(), bits, "exp64({x})");
        }
        assert_eq!(exp64(0.0), 1.0);
        assert_eq!((exp64(-800.0), exp64(800.0)), (0.0, f64::INFINITY));
    }

    #[test]
    fn variates_depend_only_on_their_key() {
        let u = uniform_at(42, 7);
        assert_eq!(u, uniform_at(42, 7));
        assert_ne!(u, uniform_at(42, 8));
        assert_ne!(u, uniform_at(43, 7));
        assert!((0.0..1.0).contains(&u));
        // Streams are independent blocks of the same counter space.
        let a = uniform53(42, 7, STREAM_ACCEPT, 0);
        assert_ne!(a, uniform53(42, 7, STREAM_ACCEPT, 1));
        assert_ne!(a, uniform53(42, 7, STREAM_RESIDUAL, 0));
        assert_eq!(a, uniform53(42, 7, STREAM_ACCEPT, 0));
        assert!((0.0..1.0).contains(&a));
        assert!(gumbel(1, 2, 3).is_finite() && gumbel(1, 2, 3) == gumbel(1, 2, 3) && gumbel(1, 2, 3) != gumbel(1, 2, 4));
    }

    #[test]
    fn the_streams_are_uniform_and_the_noise_is_gumbel() {
        let n = 200_000u64;
        for stream in [STREAM_ACCEPT, STREAM_RESIDUAL, STREAM_DRAFT] {
            let mut bins = [0u64; 16];
            let mut sum = 0.0;
            for p in 0..n {
                let u = uniform53(9, p, stream, 0);
                bins[(u * 16.0) as usize] += 1;
                sum += u;
            }
            let expected = [n as f64 / 16.0; 16];
            let chi = crate::stats::chi_square(&bins, &expected);
            assert!(crate::stats::chi_square_p(chi, 15.0) > 1e-4, "stream {stream}: χ² {chi}");
            assert!((sum / n as f64 - 0.5).abs() < 0.003);
        }
        // Mean of a standard Gumbel is Euler's constant, its variance π²/6.
        let (mut sum, mut sq) = (0.0, 0.0);
        for t in 0..n {
            let g = gumbel(5, 11, t as u32);
            sum += g;
            sq += g * g;
        }
        let mean = sum / n as f64;
        let var = sq / n as f64 - mean * mean;
        assert!((mean - 0.577_215_664_9).abs() < 0.01, "mean {mean}");
        assert!((var - std::f64::consts::PI.powi(2) / 6.0).abs() < 0.03, "variance {var}");
    }

    /// The largest draw is half a part short of 2⁵³ parts, which rounds to all of them: the noise of 1 would be
    /// infinite, and that of a masked token no number.
    #[test]
    fn the_noise_is_finite_at_both_ends() {
        let [least, second, last_but_one, most] = [0, 1 << 11, u64::MAX - (1 << 11), u64::MAX].map(noise);
        assert!(-3.7 < least && least < second && second < last_but_one && last_but_one < most && most < 37.0, "{least} to {most}");
    }

    /// Seed 0 is a seed like any other, and what the verifier draws says nothing of what a drafter drew: the
    /// rejection rule is exact only if it does not.
    #[test]
    fn the_streams_of_a_position_are_independent_at_every_seed() {
        const BINS: usize = 12;
        let n = 60_000u64;
        let bin = |u: f64| (u * BINS as f64) as usize;
        for seed in [0, 1, 1 << 32, u64::MAX] {
            let streams: [(&str, &dyn Fn(u64) -> f64); 5] = [
                ("sample", &|p| uniform_at(seed, p) as f64),
                ("accept", &|p| uniform53(seed, p, STREAM_ACCEPT, 0)),
                ("the next child", &|p| uniform53(seed, p, STREAM_ACCEPT, 1)),
                ("residual", &|p| uniform53(seed, p, STREAM_RESIDUAL, 0)),
                ("draft", &|p| uniform53(seed, p, STREAM_DRAFT, 0)),
            ];
            for (i, (a, first)) in streams.iter().enumerate() {
                for (b, second) in &streams[i + 1..] {
                    let mut cells = [0u64; BINS * BINS];
                    (0..n).for_each(|p| cells[bin(first(p)) * BINS + bin(second(p))] += 1);
                    let fit = crate::stats::fit(&cells, &[1.0 / (BINS * BINS) as f64; BINS * BINS], 5.0);
                    assert!(fit.p > 1e-4, "seed {seed}, {a} and {b}: {fit:?}");
                }
            }
        }
    }
}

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
    let u = (((((b[0] as u64) << 32) | b[1] as u64) >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0);
    -(-u.ln()).ln()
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
}

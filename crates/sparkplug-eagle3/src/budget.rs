//! Byte budget of a decode step with the 3-tap drafter (ADR-013 §2.5), for any K.
//!
//! Every quantity is either exact (the drafter's tensors, from [`crate::splug::plan`]), a figure
//! of CUDA_KERNELS.md §4.2 / SPEC.md §4 (`[DOC]`), or the occupancy model of SPEC.md §4.2. Times
//! use SPEC.md's step model `T = bytes ÷ BW + launches × 2.5 µs`:
//!
//! - `[ROOFLINE]` (ADR-013): bytes ÷ bandwidth only — an upper bound on tokens per second;
//! - `[ESTIMATE]`: the same plus the launch term, at the practical 225 GB/s.
//!
//! The model reproduces the design point (K = 2: 4,049.7 MB, 526 launches, 19.31 ms, 111.0 tok/s)
//! and the L1–L4 point (18.47 ms, 116.0 tok/s) before it is used for anything else.
use crate::arch::Eagle3Arch;
use crate::splug::{plan, Precision};

pub const MB: f64 = 1e6;
/// Trunk bytes that do not depend on K: K03 2,086.6 + K05 88.1 + K09 weights 23.2 + K11 weights
/// 6.5 + Q2 screen 251.7 MB `[DOC: CUDA_KERNELS.md §4.2]`.
pub const TRUNK_FIXED: f64 = 2_456.1 * MB;
pub const MOE_LAYERS: f64 = 28.0;
/// Expert records streamed per distinct expert: W25 (recipe 1), MXFP4, MXFP4-S2 as a kernel reads it.
pub const W25_RECORD: f64 = 1_769_472.0;
pub const MXFP4_RECORD: f64 = 3_342_336.0;
pub const MXFP4_S2_STREAMED: f64 = 3_203_840.0;
/// One GDP state copy of the 32 mixers (FP32, 24 heads × 128 × 64), read once and written per row.
pub const GDP_STATE: f64 = 25_165_824.0;
/// A DSA attention row gathers 2,048 KV rows of 528 B.
pub const KV_ROW_GATHER: f64 = 2_048.0 * 528.0;
/// An indexer scan at the 5,633-token bench context, 132 B per key.
pub const INDEX_SCAN: f64 = 5_633.0 * 132.0;
/// The head rescore: 40 tiles of 28,416 B per row.
pub const RESCORE_ROW: f64 = 40.0 * 28_416.0;
pub const LAUNCH_MS: f64 = 0.0025;
pub const PRACTICAL_GB_S: f64 = 225.0;
pub const MEASURED_GB_S: f64 = 233.0;
pub const PEAK_GB_S: f64 = 273.0;

/// Lever savings `[DOC: SPEC.md §4.5]`, per unit they scale with.
pub const L1_PER_DRAFT: f64 = 36.5 * MB;
pub const L2_PER_DRAFT: f64 = 14.9 * MB;
/// L3 per row beyond the first: a full state write (25.17 MB) against its factors written and read.
pub const L3_PER_EXTRA_ROW: f64 = GDP_STATE - 2.0 * 32.0 * 55_392.0;

/// The drafter's bytes per draft step (one row), exact: its block, the draft head, 10 MXFP4 routes.
pub fn draft_step_bytes(a: &Eagle3Arch, s2_experts: bool) -> f64 {
    let p = plan(a, Precision::Production);
    let size = |n: &str| p.iter().find(|t| t.name == n).map_or(0, |t| t.bytes()) as f64;
    let block = size("mtp.eagle")
        + size("mtp.dsa.qkv_proj")
        + size("mtp.dsa.o_proj")
        + size("mtp.moe.gate")
        + size("mtp.moe.latent_down")
        + size("mtp.moe.latent_up")
        + size("mtp.moe.shared.w1")
        + size("mtp.moe.shared.w2");
    // The frozen indexer of the block: wq_b MXFP8 [512, 3072], wk_wp RAW_BF16 [132, 3072].
    let idx = (a.idx_heads * a.idx_dim / 16) as f64 * sparkplug_core::layouts::mxfp8_stride(a.d_model as u64) as f64
        + ((a.idx_dim + a.idx_heads) * a.d_model * 2) as f64;
    let head = (a.shortlist / 16) as f64 * sparkplug_core::layouts::int4_stride(a.d_model as u64) as f64;
    let record = if s2_experts { MXFP4_S2_STREAMED } else { MXFP4_RECORD };
    block + idx + head + a.top_k as f64 * record
}

/// The 3-tap fusion's bytes per step: `fc_3tap` once (one pass over the window's rows) and, per
/// row, the two captures (read `xa`, write `u(xa)`), the concatenation (read three taps, write
/// `h_cat`) and the fusion's activations (read `h_cat` and `fin`, write `h_fused`).
pub fn three_tap_bytes(a: &Eagle3Arch, rows: u32) -> f64 {
    let p = plan(a, Precision::Production);
    let fc = p.iter().find(|t| t.name == "mtp.eagle3.fc_3tap").unwrap().bytes() as f64;
    let row = (a.d_model * 2) as f64;
    fc + rows as f64 * row * (4.0 + 6.0 + 5.0)
}

/// Distinct experts per latent MoE for a window of `rows` rows (SPEC.md §4.2).
pub fn distinct_experts(rows: u32) -> f64 {
    92.0 * (1.0 - (-8.46 * rows as f64 / 92.0).exp())
}

/// What a step is built with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// Drafts per step.
    pub k: u32,
    pub three_tap: bool,
    /// Bytes per distinct trunk expert.
    pub trunk_record: f64,
    /// The drafter's experts in MXFP4-S2.
    pub s2_drafter: bool,
    /// Levers L1–L4 of SPEC.md §4.5.
    pub levers: bool,
    /// Launches the 3-tap fusion adds: 4 as separate kernels, 1 when the captures ride K02's
    /// epilogue and the concatenation K03's prologue.
    pub tap_launches: u32,
}

impl Config {
    pub fn design(k: u32) -> Config {
        Config { k, three_tap: false, trunk_record: W25_RECORD, s2_drafter: false, levers: false, tap_launches: 4 }
    }
}

/// A step's bytes by item, and its launches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    pub trunk: f64,
    pub experts: f64,
    pub drafter: f64,
    pub three_tap: f64,
    pub gdp_state: f64,
    pub kv: f64,
    pub index: f64,
    pub rescore: f64,
    pub launches: u32,
}

impl Step {
    pub fn bytes(&self) -> f64 {
        self.trunk + self.experts + self.drafter + self.three_tap + self.gdp_state + self.kv + self.index + self.rescore
    }
    /// `[ROOFLINE]` milliseconds at `gb_s`: bytes only.
    pub fn roofline_ms(&self, gb_s: f64) -> f64 {
        self.bytes() / (gb_s * 1e9) * 1e3
    }
    /// `[ESTIMATE]` milliseconds: bytes at `gb_s` plus 2.5 µs per launch.
    pub fn estimate_ms(&self, gb_s: f64) -> f64 {
        self.roofline_ms(gb_s) + self.launches as f64 * LAUNCH_MS
    }
}

/// The step for `c` (window rows = K + 1). Of a K beyond what a `u32` counts the launches of, there are as many as it
/// does count.
pub fn step(a: &Eagle3Arch, c: &Config) -> Step {
    let (k, rows) = (c.k as f64, c.k.saturating_add(1));
    let lever = |v: f64| if c.levers { v } else { 0.0 };
    let per_draft = draft_step_bytes(a, c.s2_drafter) - lever(L1_PER_DRAFT + L2_PER_DRAFT);
    let (fixed, per_k) = if c.levers { (410, 18) } else { (482, 22) };
    let launches = c.k.saturating_mul(per_k).saturating_add(fixed).saturating_add(if c.three_tap { c.tap_launches } else { 0 });
    Step {
        trunk: TRUNK_FIXED,
        experts: distinct_experts(rows) * MOE_LAYERS * c.trunk_record,
        drafter: k * per_draft,
        three_tap: if c.three_tap { three_tap_bytes(a, rows) } else { 0.0 },
        gdp_state: (k + 2.0) * GDP_STATE - lever(k * L3_PER_EXTRA_ROW),
        // Attention rows: 8 trunk DSA mixers × (K + 1), the drafter's window pass (K + 1) and its
        // K − 1 chained passes. Indexer scans: 8 + K.
        kv: (8.0 * rows as f64 + rows as f64 + (k - 1.0).max(0.0)) * KV_ROW_GATHER,
        index: (8.0 + k) * INDEX_SCAN,
        rescore: rows as f64 * RESCORE_ROW,
        launches,
    }
}

/// Expected tokens per step for unconditional acceptance probabilities `pi` (draft `j` accepted
/// with all before it): `1 + Σ_{j<K} π_j`. A draft that `pi` says nothing of adds nothing.
pub fn tokens_per_step(pi: &[f64], k: u32) -> f64 {
    1.0 + pi.iter().take(k as usize).sum::<f64>()
}

/// The unconditional acceptance probabilities implied by the HF file's metadata: `π₁ = α₁`, `π₄`
/// and `π₅` the increments of `E[L]` from K = 3 to 5, and `π₂ + π₃ = E[L]_3 − 1 − π₁` split so that
/// the conditional rates `π₂/π₁, π₃/π₂, π₄/π₃` rise geometrically — `[ESTIMATE]`: the file gives
/// `E[L]` at K = 3, 4, 5 only.
///
/// A draft is accepted with all before it, so its probability is no higher than theirs. Of numbers that no such
/// probabilities give, all five are NaN.
pub fn pi_from_metadata(alpha1: f64, e_l3: f64, e_l4: f64, e_l5: f64) -> [f64; 5] {
    let (p4, p5) = (e_l4 - e_l3, e_l5 - e_l4);
    let s = e_l3 - 1.0 - alpha1;
    // Solve p2 + p3 = s with (p3 / p2)² = (p4 / p3) · (p2 / alpha1) by bisection on p2.
    let f = |p2: f64| {
        let p3 = s - p2;
        (p3 / p2).powi(2) - (p4 / p3) * (p2 / alpha1)
    };
    let (mut lo, mut hi) = (s / 2.0, s.min(alpha1));
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(lo).signum() == f(mid).signum() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let p2 = 0.5 * (lo + hi);
    let pi = [alpha1, p2, s - p2, p4, p5];
    // A file gives four decimals. What these leave out adds up to 2.5e-4 at the most between two neighbours, and by that
    // much the second may come out higher.
    if alpha1 <= 1.0 && p5 >= 0.0 && pi.is_sorted_by(|a, b| a + 3e-4 >= *b) {
        pi
    } else {
        [f64::NAN; 5]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a() -> Eagle3Arch {
        Eagle3Arch::nemochonk_nano()
    }

    #[test]
    fn the_model_reproduces_the_design_point() {
        let s = step(&a(), &Config::design(2));
        assert!((draft_step_bytes(&a(), false) - 176_467_968.0).abs() < 1.0);
        assert!((s.experts / MB - 1_098.9).abs() < 0.1);
        assert!((s.gdp_state / MB - 100.7).abs() < 0.1);
        assert!((s.kv / MB - 30.3).abs() < 0.1 && (s.index / MB - 7.4).abs() < 0.1 && (s.rescore / MB - 3.4).abs() < 0.1);
        assert!((s.bytes() / MB - 4_049.7).abs() < 0.1, "{}", s.bytes() / MB);
        assert_eq!(s.launches, 526);
        assert!((s.estimate_ms(PRACTICAL_GB_S) - 19.31).abs() < 0.01);
        assert!((2.143 / s.estimate_ms(PRACTICAL_GB_S) * 1e3 - 111.0).abs() < 0.1);
        // L1–L4: 18.47 ms, 116.0 tok/s at the design acceptance (SPEC.md §4.5).
        let l = step(&a(), &Config { levers: true, ..Config::design(2) });
        assert_eq!(l.launches, 446);
        assert!((l.estimate_ms(PRACTICAL_GB_S) - 18.47).abs() < 0.01, "{}", l.estimate_ms(PRACTICAL_GB_S));
        assert!((2.143 / l.estimate_ms(PRACTICAL_GB_S) * 1e3 - 116.0).abs() < 0.15);
    }

    /// In a release build the window would have had no rows, and next to no launches.
    #[test]
    fn a_k_that_is_beyond_all_others_costs_more_than_any() {
        for levers in [false, true] {
            let at = |k| step(&a(), &Config { three_tap: true, levers, ..Config::design(k) });
            let steps = [2, 7, 1 << 20, u32::MAX - 1, u32::MAX].map(at);
            assert!(steps.windows(2).all(|s| s[0].bytes() < s[1].bytes() && s[0].launches <= s[1].launches), "{steps:?}");
            assert_eq!(steps[4].launches, u32::MAX);
            assert!(steps[4].estimate_ms(PRACTICAL_GB_S).is_finite());
        }
    }

    #[test]
    fn probabilities_are_found_again_from_the_lengths_they_give() {
        let mut rng = sparkplug_format::fixture::Rng::new(1);
        let mut any = || f64::from(rng.uniform());
        for _ in 0..1_000 {
            // Rates that rise or fall by the same factor, none of them above 1.
            let (alpha, last, first) = (0.05 + 0.95 * any(), 0.05 + 0.95 * any(), 0.05 + 0.95 * any());
            let rates = [first, (first * last).sqrt(), last];
            let mut pi = [alpha; 5];
            (0..3).for_each(|j| pi[j + 1] = pi[j] * rates[j]);
            pi[4] = pi[3] * any();
            let e_l = [3, 4, 5].map(|k| tokens_per_step(&pi, k));
            let got = pi_from_metadata(alpha, e_l[0], e_l[1], e_l[2]);
            assert!(got.iter().zip(&pi).all(|(got, want)| (got - want).abs() < 1e-9), "{got:?} of {pi:?}");
        }
        // As a file has them, with drafts that are all accepted about as often as the first.
        for _ in 0..1_000 {
            let mut pi = [0.05 + 0.95 * any(); 5];
            (1..5).for_each(|j| pi[j] = pi[j - 1] * (1.0 - 1e-4 * any()));
            let decimals = |x: f64| (x * 1e4).round() / 1e4;
            let e_l = [3, 4, 5].map(|k| decimals(tokens_per_step(&pi, k)));
            let got = pi_from_metadata(decimals(pi[0]), e_l[0], e_l[1], e_l[2]);
            assert!(got.iter().zip(&pi).all(|(got, want)| (got - want).abs() < 5e-4), "{got:?} of {pi:?}");
        }
    }

    /// They would go into tokens per second as they are.
    #[test]
    fn metadata_that_no_acceptance_gives_has_no_probabilities() {
        let stock = [0.6439, 2.3272, 2.5140, 2.6473];
        assert!(pi_from_metadata(stock[0], stock[1], stock[2], stock[3]).iter().all(|p| p.is_finite()));
        let mut odd = vec![
            ("a first draft that is accepted more than always", [1.2, 2.3272, 2.5140, 2.6473]),
            ("or less than never", [-0.1, 2.3272, 2.5140, 2.6473]),
            ("two drafts that add more than the first can", [0.3, 2.3272, 2.5140, 2.6473]),
            ("two drafts that take tokens away", [0.6439, 1.5, 1.6, 1.7]),
            ("a fourth that does", [0.6439, 2.3272, 2.2, 2.3]),
            ("a fifth that does", [0.6439, 2.3272, 2.5140, 2.5]),
            ("a fourth that is accepted without the third", [0.6439, 2.3272, 3.2, 3.3]),
            ("a fifth without the fourth", [0.6439, 2.3272, 2.5140, 2.9]),
        ];
        for i in 0..4 {
            for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut with = stock;
                with[i] = v;
                odd.push(("no number", with));
            }
        }
        for (what, [alpha, e_l3, e_l4, e_l5]) in odd {
            let pi = pi_from_metadata(alpha, e_l3, e_l4, e_l5);
            assert!(pi.iter().all(|p| p.is_nan()), "{what}, {:?}: {pi:?}", [alpha, e_l3, e_l4, e_l5]);
        }
        // What is never accepted is no contradiction.
        assert_eq!(pi_from_metadata(0.5, 1.5, 1.5, 1.5)[3..], [0.0; 2]);
        assert_eq!(pi_from_metadata(1.0, 4.0, 5.0, 6.0), [1.0; 5]);
    }

    #[test]
    fn the_fusion_costs_16_7_mb_per_k2_step() {
        let t = three_tap_bytes(&a(), 3);
        assert!((t - 16_367_616.0 - 3.0 * 92_160.0).abs() < 1.0);
        let base = step(&a(), &Config::design(2));
        let tap = step(&a(), &Config { three_tap: true, ..Config::design(2) });
        let dt = tap.estimate_ms(PRACTICAL_GB_S) - base.estimate_ms(PRACTICAL_GB_S);
        assert!((dt - 0.084).abs() < 0.001, "{dt}");
        // Break-even: tokens per step must grow by the same fraction as the step time.
        assert!((dt / base.estimate_ms(PRACTICAL_GB_S) - 0.0043).abs() < 0.0001);
    }

    #[test]
    fn the_published_acceptance_and_the_k_sweep() {
        // HF metadata of the stock file: α₁ 0.6439, E[L] 2.3272 / 2.5140 / 2.6473 at K = 3 / 4 / 5.
        let pi = pi_from_metadata(0.6439, 2.3272, 2.5140, 2.6473);
        assert!((pi[1] - 0.4111).abs() < 0.0005 && (pi[2] - 0.2722).abs() < 0.0005, "{pi:?}");
        assert!((tokens_per_step(&pi, 3) - 2.3272).abs() < 1e-9 && (tokens_per_step(&pi, 5) - 2.6473).abs() < 1e-9);
        assert!((tokens_per_step(&pi, 2) - 2.0550).abs() < 0.0005);
        // Best case on one Spark: W25 trunk, MXFP4-S2 drafter experts, L1–L4, fused taps, 233 GB/s.
        let best = |k| step(&a(), &Config { k, three_tap: true, trunk_record: W25_RECORD, s2_drafter: true, levers: true, tap_launches: 1 });
        let tps = |k: u32| tokens_per_step(&pi, k) / best(k).roofline_ms(MEASURED_GB_S) * 1e3;
        let sweep: Vec<f64> = (2..=5).map(tps).collect();
        for (got, want) in sweep.iter().zip([122.2, 124.3, 122.6, 119.3]) {
            assert!((got - want).abs() < 0.1, "{sweep:?}");
        }
        assert!((best(3).bytes() / MB - 4_361.5).abs() < 0.1 && (best(3).roofline_ms(MEASURED_GB_S) - 18.72).abs() < 0.01);
        // K = 3 peaks; 130 tok/s needs E[L] ≥ 2.43 there, 180 needs 3.37.
        let t3 = best(3).roofline_ms(MEASURED_GB_S) / 1e3;
        assert!((130.0 * t3 - 2.43).abs() < 0.01 && (180.0 * t3 - 3.37).abs() < 0.01);
        // At K = 2 even full acceptance stays under 180 at 233 GB/s.
        assert!(3.0 / best(2).roofline_ms(MEASURED_GB_S) * 1e3 < 180.0);
        // A high-acceptance category (π_j = 0.9^j) at K = 4 clears 180 [ROOFLINE].
        let hi: Vec<f64> = (1..=5).map(|j| 0.9f64.powi(j)).collect();
        assert!(tokens_per_step(&hi, 4) / best(4).roofline_ms(MEASURED_GB_S) * 1e3 > 195.0);
    }
}

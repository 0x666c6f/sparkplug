//! Bytes and time of an LM head on the GB10, and what they do to a step
//! (docs/V2_SHORTLIST_QUANT.md §2.9).
//!
//! The model is SPEC.md §4.1: a kernel takes its streamed bytes over the bandwidth plus 2.5 µs per
//! launch. A head is priced alone (MB and ms per step) and inside the c1, K = 2 step of
//! SPEC.md §4.2, whose 4,049.7 MB hold the Q2 screen and the rescore of today: a head that costs
//! less shortens the step, one that costs more lengthens it. One Spark is a `[ROOFLINE]`, two
//! Sparks under TP = 2, where each rank streams half the head, an `[ESTIMATE]`.
use sparkplug_exl3::budget::{step_ms_saving, tp2_rank_mb, tp2_step_ms_saving, LAUNCH_MS, STEP_MB, TOKENS_PER_STEP};
use sparkplug_exl3::recipe::{Label, Projection};

/// Shape of an LM head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub vocab: u64,
    pub dim: u64,
}

/// NemoChonk-Nano: 262,144 vocabulary rows of 3,072 (SPEC.md §3.2).
pub const NEMOCHONK: Geometry = Geometry { vocab: 262_144, dim: 3_072 };
/// Half of it: the 131,072 rows the task statement of this work names.
pub const HALF_VOCAB: Geometry = Geometry { vocab: 131_072, dim: 3_072 };

/// MB of INT4 tiles `head_int4_rescore` streams per step today (SPEC.md §4.2).
pub const RESCORE_MB_TODAY: f64 = 3.4;
/// Launches of the head per step today: the screen and the rescore.
pub const LAUNCHES_TODAY: f64 = 2.0;
/// Final hidden vectors per step at K = 2: the verified drafts and the next token.
pub const VECTORS_PER_STEP: f64 = 3.0;

impl Geometry {
    /// `vocab · dim`; `u64::MAX` for sides whose product is beyond a count.
    pub fn weights(&self) -> u64 {
        self.vocab.saturating_mul(self.dim)
    }
}

/// A stored format of head rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HeadFormat {
    /// 16 bits per weight.
    Fp16,
    /// 8 bits per weight and one FP16 scale per row.
    Int8,
    /// 4-bit codes with a scale and a zero point per 32 weights: 4.625 bits (WEIGHT_FORMAT.md §6.3).
    Int4G32,
    /// The Q2 screen of today: 2.5 bits (WEIGHT_FORMAT.md §6.7).
    Q2,
    /// Any other stored rate.
    Bits(f64),
}

impl HeadFormat {
    pub fn bits_per_weight(&self, geometry: Geometry) -> f64 {
        match *self {
            HeadFormat::Fp16 => 16.0,
            HeadFormat::Int8 => 8.0 + 16.0 / geometry.dim as f64,
            HeadFormat::Int4G32 => 4.625,
            HeadFormat::Q2 => 2.5,
            HeadFormat::Bits(bits) => bits,
        }
    }

    /// MB of `rows` rows.
    pub fn mb(&self, geometry: Geometry, rows: f64) -> f64 {
        rows * geometry.dim as f64 * self.bits_per_weight(geometry) / 8e6
    }
}

/// What a head streams and launches per step.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadCost {
    pub name: String,
    /// Mean MB per step.
    pub mb: f64,
    /// Mean launches per step.
    pub launches: f64,
    /// MB of the costliest step: for a two-stage head the one whose certificate fails.
    pub worst_mb: f64,
    /// Launches of that step.
    pub worst_launches: f64,
}

impl HeadCost {
    /// Mean time of the head in a step.
    pub fn ms(&self, gb_per_s: f64) -> f64 {
        self.mb / gb_per_s + self.launches * LAUNCH_MS
    }

    /// Time of the head in its costliest step.
    pub fn worst_ms(&self, gb_per_s: f64) -> f64 {
        self.worst_mb / gb_per_s + self.worst_launches * LAUNCH_MS
    }
}

/// One pass over every vocabulary row in `format`.
pub fn full_head(geometry: Geometry, format: HeadFormat, name: &str) -> HeadCost {
    let mb = format.mb(geometry, geometry.vocab as f64);
    HeadCost { name: name.into(), mb, launches: 1.0, worst_mb: mb, worst_launches: 1.0 }
}

/// The head of today (K13): the Q2 screen, an empirical margin, a rescore of INT4 tiles. Its
/// overflow to the full INT4 head is not in SPEC.md §4.2 and not counted here.
pub fn today(geometry: Geometry) -> HeadCost {
    let mb = HeadFormat::Q2.mb(geometry, geometry.vocab as f64) + RESCORE_MB_TODAY;
    HeadCost {
        name: "Q2 screen + INT4 rescore, margin 10 (today)".into(),
        mb,
        launches: LAUNCHES_TODAY,
        worst_mb: mb + HeadFormat::Int4G32.mb(geometry, geometry.vocab as f64),
        worst_launches: LAUNCHES_TODAY + 1.0,
    }
}

/// A certified two-stage head as measured or assumed.
#[derive(Debug, Clone, PartialEq)]
pub struct TwoStage {
    pub name: String,
    /// Stored bits per weight of the screen, scales and radii included.
    pub screen_bits: f64,
    /// Bytes per step that do not grow with the vocabulary: a basis.
    pub fixed_bytes: f64,
    /// Rows of the exact head read per final hidden vector, mean: the rescored rows, or 16 times
    /// the tiles when a candidate costs its tile.
    pub rows_read: f64,
    /// Rows read when the last rung is rescored.
    pub rows_read_worst: f64,
    /// The exact head the candidates are rescored in and the fallback runs on.
    pub exact: HeadFormat,
    /// Share of final hidden vectors no rung certifies.
    pub fallback_rate: f64,
}

/// The cost of a two-stage head per step of [`VECTORS_PER_STEP`] final hidden vectors. The screen
/// streams once for all of them; each has its own candidates; one full-vocabulary pass serves every
/// vector of a step, and runs when any of them needs it.
pub fn two_stage(geometry: Geometry, head: &TwoStage) -> HeadCost {
    let screen = HeadFormat::Bits(head.screen_bits).mb(geometry, geometry.vocab as f64) + head.fixed_bytes / 1e6;
    let full = head.exact.mb(geometry, geometry.vocab as f64);
    let step_fallback = 1.0 - (1.0 - head.fallback_rate).powf(VECTORS_PER_STEP);
    HeadCost {
        name: head.name.clone(),
        mb: screen + VECTORS_PER_STEP * head.exact.mb(geometry, head.rows_read) + step_fallback * full,
        launches: 2.0 + step_fallback,
        worst_mb: screen + VECTORS_PER_STEP * head.exact.mb(geometry, head.rows_read_worst) + full,
        // The screen, the rescore and the full pass.
        worst_launches: 3.0,
    }
}

/// A step of SPEC.md §4.2 with another head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepProjection {
    /// MB the step streams on one Spark.
    pub step_mb: f64,
    pub one_spark: Projection,
    pub two_sparks: Projection,
}

/// The c1, K = 2 step with `head` in place of today's head of NemoChonk-Nano, at `gb_per_s`.
///
/// The other 3,794.6 MB of the step do not depend on the vocabulary, so the same call prices a
/// head of any geometry: for [`HALF_VOCAB`] it answers what the step would be if the model had
/// 131,072 vocabulary rows.
pub fn project(head: &HeadCost, gb_per_s: f64) -> StepProjection {
    let saved = today(NEMOCHONK).mb - head.mb;
    let launches = (head.launches - LAUNCHES_TODAY) * LAUNCH_MS;
    let (one, two) = (step_ms_saving(saved, gb_per_s) + launches, tp2_step_ms_saving(saved, gb_per_s) + launches);
    StepProjection {
        step_mb: STEP_MB - saved,
        one_spark: Projection { label: Label::Roofline, rank_mb: STEP_MB - saved, step_ms: one, tokens_per_second: TOKENS_PER_STEP * 1e3 / one },
        two_sparks: Projection { label: Label::Estimate, rank_mb: tp2_rank_mb(saved), step_ms: two, tokens_per_second: TOKENS_PER_STEP * 1e3 / two },
    }
}

/// The largest relative row error `‖w − q‖ / ‖w‖` a screen can have and still prove the argmax
/// with `candidates` candidates, for a head of rows of one norm whose other logits are Gaussian:
/// `(t − b) / (√dim · gauge)`, where `t` is the top logit and `b` the level `candidates` of the
/// other rows exceed, both in standard deviations `σ` of the other logits.
///
/// The rescore knows the top logit exactly, and the upper bound of a row left out is its logit
/// plus one radius (the error a screen really makes is about a `√dim`-th of its radius), so the
/// top logit has to clear the level `b` by one radius. Being sure of it before the rescore, from
/// the screen alone, takes two ([`crate::verify::Screened::needed`]). With every row a candidate no
/// error is too large.
///
/// `gauge` is the gauge of the screen over `σ·√dim / ‖w‖`, the norm of a hidden vector with no
/// preferred direction that spreads the logits by `σ`. A quantized screen has the gauge `‖h‖`:
/// 1 on such a vector, `1 / √(1 − a)` when a share `a` of the energy of the hidden vector lies
/// where the rows read nothing and so adds nothing to the spread. A screen with a basis that
/// holds that share is back at 1. If the rows do read the directions of the basis, so that the
/// share `a` of the spread itself comes from them, the screen with the basis has `√(1 − a)`.
pub fn largest_relative_error(top_sigmas: f64, geometry: Geometry, candidates: f64, gauge: f64) -> f64 {
    let share = candidates / geometry.vocab as f64;
    if share >= 1.0 {
        return f64::INFINITY;
    }
    // More than half of them exceed a level below the mean, as far from it as the one the others exceed.
    let level = if share > 0.5 { -level_exceeded_by(1.0 - share) } else { level_exceeded_by(share) };
    ((top_sigmas - level) / ((geometry.dim as f64).sqrt() * gauge)).max(0.0)
}

/// The level a `share` of standard Gaussians exceeds, at most half of them, by bisection.
fn level_exceeded_by(share: f64) -> f64 {
    let share = share.max(1e-300);
    let (mut low, mut high) = (0.0, 40.0);
    for _ in 0..80 {
        let mid = (low + high) / 2.0;
        if gaussian_tail(mid) > share {
            low = mid;
        } else {
            high = mid;
        }
    }
    low
}

/// The same from a measured step: `gap` is the top logit minus the best logit left out, `row_norm`
/// the norm of a row, `gauge` the gauge of the screen (`‖h‖` for a quantized screen, the norm of
/// the hidden vector outside the basis for a screen with one). 0 without a gap, whatever the norms, and
/// where one of the three is not a number.
pub fn tolerated_relative_error(gap: f64, row_norm: f64, gauge: f64) -> f64 {
    // A gap over 0 is infinite. No gap over 0 is not a number, and `max` makes 0 of that.
    (gap / (row_norm * gauge)).max(0.0)
}

/// `P(X > x)` for a standard Gaussian and `x ≥ 0` (Abramowitz and Stegun 26.2.17, absolute error below 7.5e-8).
fn gaussian_tail(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.231_641_9 * x);
    let poly = t * (0.319_381_530 + t * (-0.356_563_782 + t * (1.781_477_937 + t * (-1.821_255_978 + t * 1.330_274_429))));
    (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt() * poly
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_exl3::budget::{PEAK_GB_S, PRACTICAL_GB_S};

    fn close(got: f64, want: f64, tolerance: f64, what: &str) {
        assert!((got - want).abs() <= tolerance, "{what}: {got}, expected {want}");
    }

    #[test]
    fn full_heads_cost_their_bytes_over_the_bandwidth() {
        // (geometry, format, MB, ms at 225 GB/s, ms at 273 GB/s)
        for (geometry, format, mb, practical, peak) in [
            (HALF_VOCAB, HeadFormat::Fp16, 805.31, 3.582, 2.952),
            (HALF_VOCAB, HeadFormat::Int8, 402.92, 1.793, 1.478),
            (HALF_VOCAB, HeadFormat::Int4G32, 232.78, 1.037, 0.855),
            (NEMOCHONK, HeadFormat::Fp16, 1_610.61, 7.161, 5.902),
            (NEMOCHONK, HeadFormat::Int8, 805.83, 3.584, 2.954),
            (NEMOCHONK, HeadFormat::Int4G32, 465.57, 2.072, 1.708),
            (NEMOCHONK, HeadFormat::Q2, 251.66, 1.121, 0.924),
        ] {
            let head = full_head(geometry, format, "full");
            close(head.mb, mb, 0.005, "MB");
            close(head.ms(PRACTICAL_GB_S), practical, 0.0006, "ms at 225 GB/s");
            close(head.ms(PEAK_GB_S), peak, 0.0006, "ms at 273 GB/s");
            assert_eq!((head.worst_mb, head.launches), (head.mb, 1.0));
            // Every step is the same pass: none is costlier than the mean.
            assert_eq!(head.worst_ms(PRACTICAL_GB_S), head.ms(PRACTICAL_GB_S));
        }
        assert_eq!(NEMOCHONK.weights(), 805_306_368);
        // More weights than a count holds are as many as it holds, and no fewer for having wrapped around.
        assert_eq!(Geometry { vocab: u64::MAX, dim: 2 }.weights(), u64::MAX);
        assert_eq!(Geometry { vocab: 1 << 40, dim: 1 << 40 }.weights(), u64::MAX);
        // head_int4_full of WEIGHT_FORMAT.md: 465,567,744 bytes; a tile of 16 rows: 28,416.
        close(HeadFormat::Int4G32.mb(NEMOCHONK, 262_144.0) * 1e6, 465_567_744.0, 1e-3, "head_int4_full");
        close(HeadFormat::Int4G32.mb(NEMOCHONK, 16.0) * 1e6, 28_416.0, 1e-9, "one tile");
        close(HeadFormat::Bits(3.0).bits_per_weight(NEMOCHONK), 3.0, 0.0, "any rate");
    }

    #[test]
    fn todays_head_reproduces_the_step_of_the_spec() {
        let now = today(NEMOCHONK);
        close(now.mb, 255.06, 0.005, "the 251.7 MB screen and the 3.4 MB rescore");
        let step = project(&now, PRACTICAL_GB_S);
        close(step.step_mb, 4_049.7, 1e-9, "SPEC.md §4.2");
        close(step.one_spark.tokens_per_second, 111.0, 0.06, "SPEC.md §4.3");
        close(step.two_sparks.tokens_per_second, 175.9, 0.06, "ADR-009");
        assert_eq!((step.one_spark.label, step.two_sparks.label), (Label::Roofline, Label::Estimate));
        close(project(&now, PEAK_GB_S).one_spark.tokens_per_second, 132.7, 0.06, "SPEC.md §4.3 at the peak bandwidth");
        close(now.worst_mb, 255.06 + 465.57, 0.01, "an overflow adds the full INT4 head");
        close(now.worst_ms(PRACTICAL_GB_S), now.worst_mb / PRACTICAL_GB_S + 3.0 * LAUNCH_MS, 1e-12, "and its launch");
    }

    #[test]
    fn a_costlier_head_lengthens_the_step_and_a_cheaper_one_shortens_it() {
        // An exact FP16 pass over 262,144 rows: 1,355.6 MB more than today.
        let fp16 = project(&full_head(NEMOCHONK, HeadFormat::Fp16, "FP16"), PRACTICAL_GB_S);
        close(fp16.step_mb, 5_405.3, 0.05, "MB of the step");
        close(fp16.one_spark.tokens_per_second, 84.6, 0.06, "tok/s on one Spark");
        close(fp16.two_sparks.tokens_per_second, 141.1, 0.06, "tok/s on two: each rank streams half the head");
        // The same pass over 131,072 rows.
        let half = project(&full_head(HALF_VOCAB, HeadFormat::Fp16, "FP16"), PRACTICAL_GB_S);
        close(half.one_spark.tokens_per_second, 98.5, 0.06, "tok/s on one Spark");
        // No head at all: the bound of anything this crate can gain.
        let none = project(&HeadCost { name: "none".into(), mb: 0.0, launches: 0.0, worst_mb: 0.0, worst_launches: 0.0 }, PRACTICAL_GB_S);
        close(none.one_spark.tokens_per_second, 117.9, 0.06, "tok/s without a head");
        close(none.two_sparks.tokens_per_second, 184.6, 0.06, "tok/s without a head on two Sparks");
    }

    #[test]
    fn a_two_stage_head_pays_its_screen_its_candidates_and_its_fallbacks() {
        let head = TwoStage {
            name: "4-bit screen".into(),
            screen_bits: 4.0 + 48.0 / 3_072.0,
            fixed_bytes: 0.0,
            rows_read: 300.0,
            rows_read_worst: 4_096.0,
            exact: HeadFormat::Fp16,
            fallback_rate: 0.02,
        };
        let cost = two_stage(HALF_VOCAB, &head);
        let screen = 131_072.0 * (1_536.0 + 6.0) / 1e6;
        let fallback = 1.0 - 0.98f64.powi(3);
        close(cost.mb, screen + 3.0 * 300.0 * 6_144.0 / 1e6 + fallback * 805.306368, 1e-9, "MB per step");
        close(cost.mb, 255.0, 0.05, "MB per step");
        close(cost.launches, 2.0 + fallback, 1e-12, "launches");
        close(cost.worst_mb, screen + 3.0 * 4_096.0 * 6_144.0 / 1e6 + 805.306368, 1e-9, "MB of a step that falls back");
        close(cost.ms(PRACTICAL_GB_S), 1.139, 0.001, "ms per step");
        // The screen, the rescore and the full pass are three launches, whatever share of the steps takes the third.
        let worst = cost.worst_mb / PRACTICAL_GB_S + 3.0 * LAUNCH_MS;
        close(worst, 4.820, 0.001, "ms of a step that falls back");
        for fallback_rate in [0.0, 1e-9, 0.02, 0.5, 1.0] {
            close(two_stage(HALF_VOCAB, &TwoStage { fallback_rate, ..head.clone() }).worst_ms(PRACTICAL_GB_S), worst, 1e-12, "at any rate of fallbacks");
        }
        // 3.2 times fewer bytes than the FP16 pass it replaces.
        close(full_head(HALF_VOCAB, HeadFormat::Fp16, "FP16").mb / cost.mb, 3.16, 0.01, "reduction");
        // A basis is paid once per step.
        let with_basis = TwoStage { fixed_bytes: 32.0 * 3_072.0 * 4.0, ..head };
        close(two_stage(HALF_VOCAB, &with_basis).mb - cost.mb, 0.393216, 1e-9, "MB of a basis of rank 32");
    }

    #[test]
    fn the_relative_error_a_certificate_tolerates_follows_the_top_logit() {
        // 131,072 rows, top logit 9 sigma above the others, 1,024 candidates: the level is 2.42 sigma, a radius may be 6.58.
        close(largest_relative_error(9.0, HALF_VOCAB, 1_024.0, 1.0), 0.1188, 0.0005, "a hidden vector with no preferred direction");
        // A 4-bit uniform screen has 0.107 and fits; a 3-bit one has 0.193 and does not.
        let fits = |error: f64, gauge: f64| error < largest_relative_error(9.0, HALF_VOCAB, 1_024.0, gauge);
        assert!(fits(0.107, 1.0) && !fits(0.193, 1.0));
        // 95 % of the energy where the rows read nothing: the gauge of a quantized screen is 4.47 times larger.
        let blind = 1.0 / 0.05f64.sqrt();
        close(largest_relative_error(9.0, HALF_VOCAB, 1_024.0, blind), 0.0266, 0.0005, "a quantized screen on an anisotropic hidden vector");
        assert!(fits(0.016, blind) && !fits(0.031, blind), "7 bits fit, 6 do not");
        // The other reading of the same 95 %: the rows read those directions and a basis scores them exactly.
        close(largest_relative_error(9.0, HALF_VOCAB, 1_024.0, 0.05f64.sqrt()), 0.5312, 0.002, "a basis that holds 95 % of the spread");
        // More candidates help little, more rows cost little: the other logits fall off as a Gaussian.
        close(largest_relative_error(9.0, HALF_VOCAB, 4_096.0, 1.0), 0.1288, 0.0005, "four times the candidates");
        close(largest_relative_error(9.0, NEMOCHONK, 1_024.0, 1.0), 0.1144, 0.0005, "twice the rows");
        close(largest_relative_error(2.0, HALF_VOCAB, 256.0, 1.0), 0.0, 0.0, "a top logit among the others proves nothing");
        // Candidates for a good part of the vocabulary: the level goes on falling past the mean of the others, and with
        // none of them left out there is nothing to clear.
        let of_all = |share: f64| largest_relative_error(9.0, HALF_VOCAB, share * 131_072.0, 1.0) * 3_072f64.sqrt();
        close(of_all(0.5), 9.0, 1e-5, "half of the rows: their mean");
        close(of_all(0.841_344_7), 10.0, 1e-5, "five in six: a sigma below it");
        close(of_all(0.158_655_3), 8.0, 1e-5, "one in six: a sigma above it");
        assert_eq!((of_all(1.0), of_all(3.0)), (f64::INFINITY, f64::INFINITY));
        assert_eq!(largest_relative_error(9.0, HALF_VOCAB, 0.0, 1.0), 0.0, "no candidates");
        // Measured: a gap of 13.2 logits, rows of norm 1, a hidden vector of norm 110.9.
        close(tolerated_relative_error(13.2, 1.0, 110.9), 0.1190, 0.0005, "from a gap");
        assert_eq!((tolerated_relative_error(-1.0, 1.0, 110.9), tolerated_relative_error(1.0, 1.0, 0.0)), (0.0, f64::INFINITY));
        // Without a gap there is no proof, with a hidden vector or a row of zeros neither: every logit is the same then.
        for (gap, row_norm, gauge) in [(0.0, 1.0, 0.0), (-1.0, 1.0, 0.0), (0.0, 0.0, 110.9), (-1.0, 0.0, 0.0), (0.0, 1.0, 110.9)] {
            assert_eq!(tolerated_relative_error(gap, row_norm, gauge), 0.0, "a gap of {gap}, norms of {row_norm} and {gauge}");
        }
        // What is not a number tolerates nothing.
        for (gap, row_norm, gauge) in [(f64::NAN, 1.0, 110.9), (13.2, f64::NAN, 110.9), (13.2, 1.0, f64::NAN), (13.2, f64::NAN, 0.0)] {
            assert_eq!(tolerated_relative_error(gap, row_norm, gauge), 0.0, "a gap of {gap}, norms of {row_norm} and {gauge}");
        }
    }
}

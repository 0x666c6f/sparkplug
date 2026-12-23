//! Hybrid recipes: a rate for every MoE block or every routed expert, chosen under a byte budget
//! (docs/V2_SHORTLIST_QUANT.md §3).
//!
//! ADR-010 gives all routed experts of an artifact one half-bit rate. A hybrid recipe spends the
//! same bytes unevenly: the blocks whose error is assumed to cost most keep the high rates, the
//! deep blocks take 1.75 to 2.0 bits. Three parts:
//!
//! - [`allocate`] solves the multiple-choice knapsack behind it: every unit picks one of its
//!   (cost, damage) choices, the costs sum to at most the budget, the damage is as small as the
//!   lower convex hulls of the choices allow. The result carries the damage of the fractional
//!   relaxation, which no assignment within the budget can beat.
//! - [`RecipeProblem`] states the problem for NemoChonk-Nano: units are MoE blocks or single
//!   routed experts, a cost is the MB a step streams, a damage is a sensitivity times the relative
//!   squared weight error [`crate::metrics`] measures.
//! - [`simulate`] and [`sample_steps`] turn a recipe into streamed MB per step, and into step time
//!   and tok/s at c1 on one Spark and on two with TP = 2, through [`crate::budget`].
//!
//! Only `moe.experts` gets a rate. Attention, latent projections, router gates, shared experts,
//! dense MLPs and both heads keep the formats of ADR-004 and enter the simulation as one fixed
//! term. Sensitivities and route statistics are assumptions until an engine measures them; the
//! allocator does not depend on where they come from.
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;

use crate::budget::{
    artifact_bytes, expert_mb, record_bpw, step_ms_saving, tp2_rank_mb, tp2_step_ms_saving, EXPERT, EXPERT_COUNT, EXPERT_WEIGHTS, MXFP4_RECORD_BYTES,
    RECORDS_PER_STEP, STEP_MB, TOKENS_PER_STEP, W25_RECORD_BYTES,
};
use crate::codebook::Codebook;
use crate::matrix::{TrellisExpert, TrellisMatrix, SEQ};
use crate::metrics::relative_mse;
use crate::synth::uniform_at;
use crate::trellis::{TailBiting, TrellisSpec};
use crate::Exl3Error;

/// The 28 blocks with a latent MoE, in runtime numbering (WEIGHT_FORMAT.md §4.2).
pub const MOE_BLOCKS: [usize; 28] = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37];
/// Blocks of the trunk.
pub const BLOCKS: usize = 40;
/// Routed experts of one MoE block.
pub const EXPERTS: usize = 512;
/// Routed experts in play in one context, the pool of the occupancy model of SPEC.md §4.2:
/// `distinct = 92 · (1 − exp(−8.46 · rows / 92))`.
pub const CONTEXT_POOL: f64 = 92.0;

/// SQNR of the trellis on a unit Gaussian source at 16 state bits, by half-bit rate
/// `[MEASURED: cargo bench -p sparkplug-exl3, Spark A, 2026-12-21]`; the figures of ADR-010 and of
/// docs/V2_IDEAS.md §3.3.
pub const TRELLIS_SQNR_DB: [(u32, f64); 6] = [(3, 8.70), (4, 11.65), (5, 14.58), (6, 17.50), (7, 20.39), (8, 23.25)];
/// SQNR of the W25 code structure and of MXFP4 on the same source, round to nearest, no LDLQ (ADR-010).
pub const W25_SQNR_DB: f64 = 9.53;
pub const MXFP4_SQNR_DB: f64 = 19.06;

/// How far a projected figure can be trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Label {
    /// A bound of the step model of SPEC.md §4.1 with no residual: streamed bytes ÷ bandwidth plus launches.
    Roofline,
    /// A roofline plus terms nobody has measured: here the cost of the exchanges of TP = 2.
    Estimate,
}

impl fmt::Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Label::Roofline => "[ROOFLINE]",
            Label::Estimate => "[ESTIMATE]",
        })
    }
}

/// One way to store a unit: what it adds to the budgeted quantity and the damage it does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    pub cost: f64,
    pub damage: f64,
}

/// The outcome of [`allocate`].
#[derive(Debug, Clone, PartialEq)]
pub struct Allocation {
    /// The chosen choice of every unit, as an index into that unit's list.
    pub picks: Vec<usize>,
    pub cost: f64,
    pub damage: f64,
    /// Damage of the fractional relaxation: no assignment within the budget has less.
    pub bound: f64,
}

/// The choices on the lower convex hull, by increasing cost: along it the damage falls and each
/// further unit of cost removes no more damage than the one before.
fn hull(choices: &[Choice]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..choices.len()).collect();
    order.sort_by(|&a, &b| choices[a].cost.total_cmp(&choices[b].cost).then(choices[a].damage.total_cmp(&choices[b].damage)).then(a.cmp(&b)));
    let mut kept: Vec<usize> = Vec::with_capacity(order.len());
    for i in order {
        let c = choices[i];
        if kept.last().is_some_and(|&last| c.damage >= choices[last].damage) {
            continue; // costs no less and damages no less
        }
        while kept.len() >= 2 {
            let (a, b) = (choices[kept[kept.len() - 2]], choices[kept[kept.len() - 1]]);
            // `b` lies above the chord from `a` to `c` when the step into it removes less per cost than the step
            // out of it. A point on the chord stays, also when rounding puts it a hair above: it is a finer step.
            let (into, out_of) = ((a.damage - b.damage) / (b.cost - a.cost), (b.damage - c.damage) / (c.cost - b.cost));
            if into < out_of - 1e-12 * (into.abs() + out_of.abs()) {
                kept.pop();
            } else {
                break;
            }
        }
        kept.push(i);
    }
    kept
}

/// One step of a unit along its hull.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Step {
    /// Damage removed per cost.
    gain: f64,
    unit: usize,
    cost: f64,
    damage: f64,
}

impl Eq for Step {}

impl Ord for Step {
    /// The larger gain first; among equal gains the lower unit.
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain.total_cmp(&other.gain).then(other.unit.cmp(&self.unit))
    }
}

impl PartialOrd for Step {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Picks one choice per unit so that the costs sum to at most `budget` and the damage is small.
/// "At most" up to a rounding error, one part in 10⁹: sums of the same costs in another order differ,
/// and a budget stated as such a sum must be reachable.
///
/// Every unit starts at its cheapest choice. The steps along the lower convex hulls are then taken
/// in the order of damage removed per cost; a step that does not fit ends its unit. A last pass
/// moves single units to any better choice that still fits. The damage exceeds the optimum by at
/// most what the first step that did not fit would have removed, and `bound` tells how far from the
/// optimum it can be at all. Ties go to the lower unit index.
pub fn allocate(units: &[Vec<Choice>], budget: f64) -> Result<Allocation, Exl3Error> {
    allocate_within(units, budget, 1e-9 * budget.abs())
}

/// [`allocate`] for costs that may sum to `slack` more than the budget.
fn allocate_within(units: &[Vec<Choice>], budget: f64, slack: f64) -> Result<Allocation, Exl3Error> {
    if !budget.is_finite() {
        return Err(Exl3Error::Budget(format!("the budget is {budget}")));
    }
    for (u, choices) in units.iter().enumerate() {
        if choices.is_empty() {
            return Err(Exl3Error::Budget(format!("unit {u} has no choice")));
        }
        if choices.iter().any(|c| !(c.cost.is_finite() && c.damage.is_finite() && c.cost >= 0.0 && c.damage >= 0.0)) {
            return Err(Exl3Error::Budget(format!("unit {u} has a cost or a damage that is not a finite non-negative number")));
        }
    }
    let hulls: Vec<Vec<usize>> = units.iter().map(|choices| hull(choices)).collect();
    let mut level = vec![0usize; units.len()];
    let mut picks: Vec<usize> = hulls.iter().map(|h| h[0]).collect();
    let mut cost: f64 = units.iter().zip(&picks).map(|(choices, &p)| choices[p].cost).sum();
    let mut damage: f64 = units.iter().zip(&picks).map(|(choices, &p)| choices[p].damage).sum();
    let limit = budget + slack;
    if cost > limit {
        return Err(Exl3Error::Budget(format!("the cheapest assignment costs {cost}, the budget is {budget}")));
    }

    // The next step of every unit, the one that removes most damage per cost first. A unit offers its
    // steps in hull order, so two steps of equal worth are never taken out of turn.
    let step_of = |u: usize, k: usize| {
        let (from, to) = (units[u][hulls[u][k - 1]], units[u][hulls[u][k]]);
        Step { gain: (from.damage - to.damage) / (to.cost - from.cost), unit: u, cost: to.cost - from.cost, damage: from.damage - to.damage }
    };
    let mut next: BinaryHeap<Step> = (0..units.len()).filter(|&u| hulls[u].len() > 1).map(|u| step_of(u, 1)).collect();
    let mut bound = None;
    while let Some(step) = next.pop() {
        let u = step.unit;
        if cost + step.cost <= limit {
            cost += step.cost;
            damage -= step.damage;
            level[u] += 1;
            picks[u] = hulls[u][level[u]];
            if level[u] + 1 < hulls[u].len() {
                next.push(step_of(u, level[u] + 1));
            }
        } else if bound.is_none() {
            // The relaxation takes the fraction of this step that fits and then stops. The unit offers no further step.
            bound = Some(damage - step.gain * (budget - cost).max(0.0));
        }
    }
    // Choices without any damage leave a sum of zero, or what rounding makes of it.
    let bound = bound.unwrap_or(damage).max(0.0);

    // Choices off the hull can use what the hull steps left of the budget.
    loop {
        let mut improved = false;
        for (u, choices) in units.iter().enumerate() {
            let current = choices[picks[u]];
            let room = limit - (cost - current.cost);
            let best = (0..choices.len())
                .filter(|&j| choices[j].cost <= room)
                .min_by(|&a, &b| choices[a].damage.total_cmp(&choices[b].damage).then(choices[a].cost.total_cmp(&choices[b].cost)).then(a.cmp(&b)));
            if let Some(j) = best {
                if choices[j].damage < current.damage {
                    cost += choices[j].cost - current.cost;
                    picks[u] = j;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    // Recomputed once, so that the reported sums do not carry the rounding of the updates.
    let cost = units.iter().zip(&picks).map(|(choices, &p)| choices[p].cost).sum();
    let damage: f64 = units.iter().zip(&picks).map(|(choices, &p)| choices[p].damage).sum();
    Ok(Allocation { picks, cost, damage, bound: bound.min(damage) })
}

/// One way to store a routed expert.
#[derive(Debug, Clone, PartialEq)]
pub struct RateOption {
    pub name: String,
    /// Half-bit rates of `W1` and `W2` for a trellis record; `None` for W25 and MXFP4.
    pub half_bits: Option<(u32, u32)>,
    /// Bytes of one record, scales included.
    pub record_bytes: u64,
    /// Relative squared weight error `Σ(w − ŵ)² / Σw²` of the record.
    pub rel_mse: f64,
}

fn trellis_rel_mse(half_bits: u32) -> Result<f64, Exl3Error> {
    TRELLIS_SQNR_DB
        .iter()
        .find(|&&(h, _)| h == half_bits)
        .map(|&(_, db)| 10f64.powf(-db / 10.0))
        .ok_or_else(|| Exl3Error::Spec(format!("no measured SQNR for {half_bits} half-bits")))
}

/// Bytes of the record of a routed expert with `W1` at `w1` and `W2` at `w2` half-bits.
fn trellis_record_bytes(w1: u32, w2: u32) -> Result<u64, Exl3Error> {
    Ok(TrellisExpert::split_record_size(EXPERT, &TrellisSpec::recipe(w1)?, &TrellisSpec::recipe(w2)?))
}

impl RateOption {
    /// A trellis record with `W1` at `w1` and `W2` at `w2` half-bits, at the SQNR of [`TRELLIS_SQNR_DB`].
    /// The two matrices have the same number of weights, so the error of the record is the mean of theirs.
    pub fn trellis(w1: u32, w2: u32) -> Result<Self, Exl3Error> {
        let record_bytes = trellis_record_bytes(w1, w2)?;
        let rel_mse = (trellis_rel_mse(w1)? + trellis_rel_mse(w2)?) / 2.0;
        let name = if w1 == w2 {
            format!("trellis {:.1}", w1 as f64 / 2.0)
        } else {
            format!("trellis {:.2} ({:.1} + {:.1})", (w1 + w2) as f64 / 4.0, w1 as f64 / 2.0, w2 as f64 / 2.0)
        };
        Ok(RateOption { name, half_bits: Some((w1, w2)), record_bytes, rel_mse })
    }

    /// The W25 code structure without LDLQ, as ADR-010 measures it.
    pub fn w25() -> Self {
        RateOption { name: "W25, no LDLQ".into(), half_bits: None, record_bytes: W25_RECORD_BYTES, rel_mse: 10f64.powf(-W25_SQNR_DB / 10.0) }
    }

    /// MXFP4, round to nearest.
    pub fn mxfp4() -> Self {
        RateOption { name: "MXFP4".into(), half_bits: None, record_bytes: MXFP4_RECORD_BYTES, rel_mse: 10f64.powf(-MXFP4_SQNR_DB / 10.0) }
    }

    /// Stored bits per weight, scales included.
    pub fn stored_bpw(&self) -> f64 {
        record_bpw(self.record_bytes)
    }

    /// Bits per weight of the bit streams alone, for a trellis record.
    pub fn stream_bits(&self) -> Option<f64> {
        self.half_bits.map(|(w1, w2)| (w1 as f64 + w2 as f64) / 4.0)
    }

    pub fn sqnr_db(&self) -> f64 {
        -10.0 * self.rel_mse.log10()
    }
}

/// The ladder of hybrid recipes in quarter-bit steps of the mean rate, from `min_quarter_bits` to
/// `max_quarter_bits` (6 is 1.5 bits, 7 is 1.75, 8 is 2.0, … 16 is 4.0).
///
/// An odd step codes `W1` half a bit below `W2`: two of ADR-010's half-bit codes in one record,
/// not a new code. `W2` gets the higher rate because it is the matrix the W25 artifact reproduces
/// worse (`w2_mean_cos` 0.97841 against `w1_mean_cos` 0.99125, ADR-010 G-E1); with the weight-error
/// model of this module the two orders cost and damage the same.
pub fn hybrid_ladder(min_quarter_bits: u32, max_quarter_bits: u32) -> Result<Vec<RateOption>, Exl3Error> {
    if min_quarter_bits > max_quarter_bits {
        return Err(Exl3Error::Spec(format!("a ladder from {min_quarter_bits} to {max_quarter_bits} quarter-bits is empty")));
    }
    (min_quarter_bits..=max_quarter_bits).map(|q| RateOption::trellis(q / 2, q - q / 2)).collect()
}

/// The ladder of [`hybrid_ladder`] with the error measured on a tensor instead of read from
/// [`TRELLIS_SQNR_DB`]: `w` (`[rows, cols]`, row-major, in the basis the kernel multiplies in) is
/// quantized at every half-bit rate the ladder needs, at `l_bits` state bits.
pub fn measured_ladder(w: &[f32], rows: usize, cols: usize, l_bits: u32, min_quarter_bits: u32, max_quarter_bits: u32) -> Result<Vec<RateOption>, Exl3Error> {
    let mut ladder = hybrid_ladder(min_quarter_bits, max_quarter_bits)?;
    let mut measured: Vec<(u32, f64)> = Vec::new();
    for h in min_quarter_bits / 2..=max_quarter_bits - max_quarter_bits / 2 {
        let spec = TrellisSpec::new(l_bits, h, SEQ, Codebook::Inst3)?;
        let decoded = TrellisMatrix::quantize(w, rows, cols, spec, TailBiting::TwoPass)?.dequantize();
        measured.push((h, relative_mse(w, &decoded)));
    }
    let at = |h: u32| measured.iter().find(|m| m.0 == h).map(|m| m.1).expect("every rate of the ladder was measured");
    for option in &mut ladder {
        let (w1, w2) = option.half_bits.expect("a hybrid ladder holds trellis records");
        option.rel_mse = (at(w1) + at(w2)) / 2.0;
    }
    Ok(ladder)
}

/// How much the error of a block's routed experts is assumed to matter.
///
/// A problem holds one of these, so the table of 40 weights stays inline and the type stays `Copy`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sensitivity {
    /// Every block weighs the same.
    Flat,
    /// `1 + gain · (1 − block / 39)^power`: block 0 weighs `1 + gain`, block 39 weighs 1. An
    /// assumption that stands in for a calibration pass: an early error is carried through every
    /// later block.
    EarlyBlocks { gain: f64, power: f64 },
    /// `ratio^(1 − block / 39)`: block 0 weighs `ratio`, block 39 weighs 1, and every block weighs
    /// the same factor more than the next one.
    Geometric { ratio: f64 },
    /// One weight per block, as a calibration pass measures it: the rise of the loss per unit of
    /// relative squared error in the routed experts of that block.
    PerBlock([f64; BLOCKS]),
}

impl Sensitivity {
    /// The weighting of the figures in docs/V2_SHORTLIST_QUANT.md: linear, block 0 at 4, block 39 at 1.
    pub const EARLY: Sensitivity = Sensitivity::EarlyBlocks { gain: 3.0, power: 1.0 };

    pub fn weight(&self, block: usize) -> f64 {
        let depth = 1.0 - block as f64 / (BLOCKS - 1) as f64;
        match *self {
            Sensitivity::Flat => 1.0,
            Sensitivity::EarlyBlocks { gain, power } => 1.0 + gain * depth.max(0.0).powf(power),
            Sensitivity::Geometric { ratio } => ratio.powf(depth),
            Sensitivity::PerBlock(weights) => weights[block],
        }
    }

    /// What uneven rates can gain at most over one rate at the same bytes, in dB of weighted SQNR:
    /// the arithmetic mean of the weights of the MoE blocks over their geometric mean.
    ///
    /// It is the gain of reverse water-filling when every bit removes the same share of the error
    /// (the trellis removes 5.7 to 5.9 dB per bit, [`TRELLIS_SQNR_DB`]), blocks stream the same
    /// bytes, and rates have no floor, no ceiling and any fineness. A ladder with a floor gains less.
    pub fn ideal_gain_db(&self) -> f64 {
        let n = MOE_BLOCKS.len() as f64;
        let mean = MOE_BLOCKS.iter().map(|&b| self.weight(b)).sum::<f64>() / n;
        let mean_log = MOE_BLOCKS.iter().map(|&b| self.weight(b).ln()).sum::<f64>() / n;
        10.0 * (mean.ln() - mean_log) / std::f64::consts::LN_10
    }
}

/// How often each routed expert of a MoE block is streamed.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteModel {
    /// Probability that routed expert `e` is one of the distinct routed experts of a K = 2 step at
    /// c1. The same for every MoE block; the sum is the 22.18 of SPEC.md §4.2.
    pub step_probability: Vec<f64>,
}

impl RouteModel {
    /// Every routed expert is as likely as any other.
    pub fn uniform() -> Self {
        RouteModel { step_probability: vec![RECORDS_PER_STEP / MOE_BLOCKS.len() as f64 / EXPERTS as f64; EXPERTS] }
    }

    /// Routed expert `e` is in the pool of a context with a probability proportional to
    /// `(e + 1)^(−exponent)`, capped at 1, the pool holding [`CONTEXT_POOL`] experts on average; a
    /// member of the pool is streamed by a step as the occupancy model of SPEC.md §4.2 says. An
    /// assumption until an engine records routes.
    ///
    /// With an exponent of about 119 or more, or one that is not a number, some experts have no
    /// positive probability: a [`RecipeProblem`] refuses such a model.
    pub fn zipf(exponent: f64) -> Self {
        let mut weight: Vec<f64> = (0..EXPERTS).map(|e| ((e + 1) as f64).powf(-exponent)).collect();
        // From the most popular expert to the least: with a negative exponent that is from the last to the first.
        if exponent < 0.0 {
            weight.reverse();
        }
        // Water-filling: the `capped` most popular experts are always in the pool, the rest share what is left.
        let share = |capped: usize| {
            let rest = weight[capped..].iter().sum::<f64>();
            if rest > 0.0 {
                (CONTEXT_POOL - capped as f64) / rest
            } else {
                0.0
            }
        };
        let (mut capped, mut scale) = (0, share(0));
        while scale * weight[capped] > 1.0 {
            capped += 1;
            scale = share(capped);
        }
        let hit = RECORDS_PER_STEP / MOE_BLOCKS.len() as f64 / CONTEXT_POOL;
        let mut step_probability: Vec<f64> = weight.iter().enumerate().map(|(e, &w)| if e < capped { hit } else { scale * w * hit }).collect();
        if exponent < 0.0 {
            step_probability.reverse();
        }
        RouteModel { step_probability }
    }

    /// Distinct routed experts of one MoE block a step streams.
    pub fn records_per_block(&self) -> f64 {
        self.step_probability.iter().sum()
    }
}

/// What gets one rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Granularity {
    /// All 512 routed experts of a MoE block share a rate: 28 units.
    Block,
    /// Every routed expert has its own: 14,336 units.
    Expert,
}

/// The rate assignment problem for the routed experts of NemoChonk-Nano.
#[derive(Debug, Clone, PartialEq)]
pub struct RecipeProblem {
    /// The records a unit can choose from.
    pub ladder: Vec<RateOption>,
    pub sensitivity: Sensitivity,
    pub routes: RouteModel,
    pub granularity: Granularity,
    /// Exponent of a routed expert's step probability in its damage weight. At 1 an error counts
    /// as often as it is streamed (the expected error of a step) and the best rate of an expert
    /// depends on its block alone; below 1 a rarely routed expert counts for more than its use.
    pub usage_exponent: f64,
}

/// A rate for every routed expert.
#[derive(Debug, Clone, PartialEq)]
pub struct Recipe {
    pub ladder: Vec<RateOption>,
    /// `option[b][e]`: the entry of `ladder` routed expert `e` of block `MOE_BLOCKS[b]` is stored as.
    pub option: Vec<Vec<u8>>,
}

/// A recipe with what the allocator knows about it.
#[derive(Debug, Clone, PartialEq)]
pub struct Solved {
    pub recipe: Recipe,
    /// MB of routed experts one step streams.
    pub expert_mb: f64,
    /// Bytes of the artifact: `w25-int4-mxfp8` with its routed experts replaced.
    pub artifact_bytes: u64,
    /// The sensitivity-weighted mean relative squared error, in dB. A recipe with one rate has the SQNR of that rate.
    pub weighted_sqnr_db: f64,
    /// The same figure for the fractional relaxation: no recipe within the budget has more.
    pub bound_sqnr_db: f64,
}

impl RecipeProblem {
    /// Early blocks weigh more, routes are uniform, a block is a unit, errors count as often as they are streamed.
    pub fn new(ladder: Vec<RateOption>) -> Self {
        RecipeProblem { ladder, sensitivity: Sensitivity::EARLY, routes: RouteModel::uniform(), granularity: Granularity::Block, usage_exponent: 1.0 }
    }

    fn check(&self) -> Result<(), Exl3Error> {
        if self.ladder.is_empty() || self.ladder.len() > u8::MAX as usize {
            return Err(Exl3Error::Budget(format!("a ladder of {} options", self.ladder.len())));
        }
        // Up to 2^53 bytes in all: FP64 adds up the records of an artifact without an error then.
        if self.ladder.iter().any(|o| o.record_bytes == 0 || o.record_bytes > (1 << 53) / EXPERT_COUNT) {
            return Err(Exl3Error::Budget("an option has no bytes or more than an artifact can hold".into()));
        }
        // The rates of an option are what a tensor is written from ([`Recipe::block_specs`]) and its bytes what the budget
        // pays: an option with the bytes of other rates is a recipe solved for one artifact and stored as another.
        if let Some(o) = self.ladder.iter().find(|o| o.half_bits.is_some_and(|(w1, w2)| trellis_record_bytes(w1, w2) != Ok(o.record_bytes))) {
            return Err(Exl3Error::Budget(format!("{}: a record of {} bytes is not the record of its rates, {:?}", o.name, o.record_bytes, o.half_bits)));
        }
        if self.ladder.iter().any(|o| !(o.rel_mse.is_finite() && o.rel_mse >= 0.0)) {
            return Err(Exl3Error::Budget("an option has an error that is not a finite non-negative number".into()));
        }
        let p = &self.routes.step_probability;
        if p.len() != EXPERTS || p.iter().any(|&v| !(v > 0.0 && v <= 1.0)) {
            return Err(Exl3Error::Budget(format!("the route model must give each of the {EXPERTS} routed experts a probability in (0, 1]")));
        }
        if !(self.usage_exponent.is_finite() && self.usage_exponent >= 0.0) {
            return Err(Exl3Error::Budget(format!("a usage exponent of {}", self.usage_exponent)));
        }
        if let Some(&block) = MOE_BLOCKS.iter().find(|&&b| !(self.sensitivity.weight(b).is_finite() && self.sensitivity.weight(b) > 0.0)) {
            return Err(Exl3Error::Budget(format!("the sensitivity of block {block} is {}, not a positive number", self.sensitivity.weight(block))));
        }
        Ok(())
    }

    /// What the relative squared error of routed expert `e` of MoE block `b` is multiplied by.
    fn damage_weight(&self, b: usize, e: usize) -> f64 {
        self.sensitivity.weight(MOE_BLOCKS[b]) * self.routes.step_probability[e].powf(self.usage_exponent)
    }

    /// The units as `(MoE block, first routed expert, routed experts)`.
    fn units(&self) -> Vec<(usize, usize, usize)> {
        match self.granularity {
            Granularity::Block => (0..MOE_BLOCKS.len()).map(|b| (b, 0, EXPERTS)).collect(),
            Granularity::Expert => (0..MOE_BLOCKS.len()).flat_map(|b| (0..EXPERTS).map(move |e| (b, e, 1))).collect(),
        }
    }

    /// The recipe with the least damage that streams at most `expert_mb_budget` MB of routed
    /// experts per step: the budget of the step model, the one tok/s follows.
    pub fn solve(&self, expert_mb_budget: f64) -> Result<Solved, Exl3Error> {
        self.solve_with(expert_mb_budget, 1e-9 * expert_mb_budget.abs(), |step_probability, record_bytes| step_probability * record_bytes as f64 / 1e6)
    }

    /// The recipe with the least damage whose artifact holds at most `artifact_bytes_budget` bytes:
    /// the budget of the memory the weights are pinned in. A routed expert costs its record whether
    /// a step streams it or not, so the bits go to the experts routed most, and the step streams
    /// more than a recipe of one rate with the same artifact.
    pub fn solve_artifact(&self, artifact_bytes_budget: u64) -> Result<Solved, Exl3Error> {
        let rest = artifact_bytes(0);
        if artifact_bytes_budget < rest {
            return Err(Exl3Error::Budget(format!("the artifact holds {rest} bytes before its routed experts, the budget is {artifact_bytes_budget}")));
        }
        // Memory is a hard limit, and sums of whole bytes are exact: no slack.
        self.solve_with((artifact_bytes_budget - rest) as f64, 0.0, |_, record_bytes| record_bytes as f64)
    }

    /// `cost(step probability, record bytes)` is what one routed expert stored in a record of that size adds to the budgeted
    /// quantity, whose sum may exceed the budget by `slack`.
    fn solve_with(&self, budget: f64, slack: f64, cost: impl Fn(f64, u64) -> f64) -> Result<Solved, Exl3Error> {
        self.check()?;
        let total = self.total_damage_weight();
        if !(total.is_finite() && total > 0.0) {
            return Err(Exl3Error::Budget(format!("the errors of all routed experts together weigh {total}, not a finite positive number")));
        }
        let units = self.units();
        let choices: Vec<Vec<Choice>> = units
            .iter()
            .map(|&(b, first, count)| {
                let damage: f64 = (first..first + count).map(|e| self.damage_weight(b, e)).sum();
                let option = |o: &RateOption| Choice {
                    cost: (first..first + count).map(|e| cost(self.routes.step_probability[e], o.record_bytes)).sum(),
                    damage: damage * o.rel_mse,
                };
                self.ladder.iter().map(option).collect()
            })
            .collect();
        let allocation = allocate_within(&choices, budget, slack)?;
        let mut option = vec![vec![0u8; EXPERTS]; MOE_BLOCKS.len()];
        for (&(b, first, count), &pick) in units.iter().zip(&allocation.picks) {
            option[b][first..first + count].fill(pick as u8);
        }
        let recipe = Recipe { ladder: self.ladder.clone(), option };
        Ok(Solved {
            expert_mb: recipe.expert_mb(&self.routes),
            artifact_bytes: recipe.artifact_bytes(),
            weighted_sqnr_db: self.weighted_sqnr_db(&recipe),
            bound_sqnr_db: -10.0 * (allocation.bound / total).log10(),
            recipe,
        })
    }

    fn total_damage_weight(&self) -> f64 {
        (0..MOE_BLOCKS.len()).map(|b| (0..EXPERTS).map(|e| self.damage_weight(b, e)).sum::<f64>()).sum()
    }

    /// The sensitivity-weighted mean relative squared error of `recipe`, in dB.
    pub fn weighted_sqnr_db(&self, recipe: &Recipe) -> f64 {
        let damage: f64 = (0..MOE_BLOCKS.len())
            .map(|b| (0..EXPERTS).map(|e| self.damage_weight(b, e) * recipe.ladder[recipe.option[b][e] as usize].rel_mse).sum::<f64>())
            .sum();
        -10.0 * (damage / self.total_damage_weight()).log10()
    }
}

impl Recipe {
    /// Every routed expert stored as `option`.
    pub fn uniform(option: RateOption) -> Self {
        Recipe { ladder: vec![option], option: vec![vec![0u8; EXPERTS]; MOE_BLOCKS.len()] }
    }

    /// Whether every routed expert of every MoE block has a rate: [`MOE_BLOCKS`] rows of [`EXPERTS`] entries of the ladder.
    /// The fields are public. With a recipe that fails here the other methods panic, or count the experts it has.
    pub fn check(&self) -> Result<(), Exl3Error> {
        if self.option.len() != MOE_BLOCKS.len() {
            return Err(Exl3Error::Budget(format!("a recipe for {} MoE blocks of {}", self.option.len(), MOE_BLOCKS.len())));
        }
        for (b, block) in self.option.iter().enumerate() {
            if block.len() != EXPERTS {
                return Err(Exl3Error::Budget(format!("MoE block {b} has rates for {} routed experts of {EXPERTS}", block.len())));
            }
            if let Some(e) = block.iter().position(|&o| o as usize >= self.ladder.len()) {
                return Err(Exl3Error::Budget(format!("MoE block {b}, routed expert {e}: option {} of a ladder of {}", block[e], self.ladder.len())));
            }
        }
        Ok(())
    }

    fn record_bytes(&self, b: usize, e: usize) -> u64 {
        self.ladder[self.option[b][e] as usize].record_bytes
    }

    /// MB of routed experts one K = 2 step streams at c1.
    pub fn expert_mb(&self, routes: &RouteModel) -> f64 {
        (0..MOE_BLOCKS.len()).map(|b| self.block_mb(b, routes)).sum()
    }

    /// MB of the routed experts of MoE block `b` (an index into [`MOE_BLOCKS`]) one step streams.
    pub fn block_mb(&self, b: usize, routes: &RouteModel) -> f64 {
        (0..EXPERTS).map(|e| routes.step_probability[e] * self.record_bytes(b, e) as f64).sum::<f64>() / 1e6
    }

    /// Stored bits per weight of what a step streams of MoE block `b`.
    pub fn block_bpw(&self, b: usize, routes: &RouteModel) -> f64 {
        self.block_mb(b, routes) * 8e6 / (routes.records_per_block() * EXPERT_WEIGHTS as f64)
    }

    /// Stored bits per weight of the routed experts a step streams.
    pub fn streamed_bpw(&self, routes: &RouteModel) -> f64 {
        self.expert_mb(routes) * 8e6 / (routes.records_per_block() * MOE_BLOCKS.len() as f64 * EXPERT_WEIGHTS as f64)
    }

    /// Bytes of the artifact: `w25-int4-mxfp8` with its routed experts replaced. Saturates at `u64::MAX`, as
    /// [`artifact_bytes`] does.
    pub fn artifact_bytes(&self) -> u64 {
        let records = (0..MOE_BLOCKS.len()).flat_map(|b| (0..EXPERTS).map(move |e| self.record_bytes(b, e)));
        records.fold(artifact_bytes(0), u64::saturating_add)
    }

    /// Routed experts of MoE block `b` stored as each entry of the ladder.
    pub fn block_counts(&self, b: usize) -> Vec<usize> {
        let mut counts = vec![0usize; self.ladder.len()];
        self.option[b].iter().for_each(|&o| counts[o as usize] += 1);
        counts
    }

    /// The codes of `W1` and `W2` of every routed expert of MoE block `b` at `l_bits` state bits: what the directory
    /// of its tensor holds ([`crate::tensor::Directory`]). A block with an expert in W25 or MXFP4 has none, because a
    /// tensor has one format. Neither has a recipe that fails [`Self::check`], or a block the model does not have: the
    /// tensor would be one of the experts the recipe happens to hold.
    pub fn block_specs(&self, b: usize, l_bits: u32, codebook: Codebook) -> Result<Vec<(TrellisSpec, TrellisSpec)>, Exl3Error> {
        self.check()?;
        let block = self.option.get(b).ok_or_else(|| Exl3Error::Budget(format!("MoE block {b} of {}", MOE_BLOCKS.len())))?;
        let spec = |half_bits: u32| TrellisSpec::new(l_bits, half_bits, SEQ, codebook);
        let of_expert = |&o: &u8| {
            let option = &self.ladder[o as usize];
            let (w1, w2) = option.half_bits.ok_or_else(|| Exl3Error::Spec(format!("{} is not a trellis record", option.name)))?;
            Ok((spec(w1)?, spec(w2)?))
        };
        block.iter().map(of_expert).collect()
    }

    /// The projection of this recipe at `gb_per_s`.
    pub fn simulate(&self, routes: &RouteModel, gb_per_s: f64) -> Simulation {
        simulate(self.expert_mb(routes), gb_per_s)
    }
}

/// Step time and throughput of one configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Projection {
    pub label: Label,
    /// MB one rank streams per step.
    pub rank_mb: f64,
    pub step_ms: f64,
    pub tokens_per_second: f64,
}

/// What a step streams and how fast it can be, at c1, K = 2 and 57.14 % acceptance (SPEC.md §4.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Simulation {
    /// MB of routed experts one step streams.
    pub expert_mb: f64,
    /// MB of everything a recipe of this module leaves alone: the dense trunk with its attention
    /// and latent projections, the Q2 screen, the drafter and the state.
    pub protected_mb: f64,
    /// One Spark: bytes ÷ bandwidth plus launches.
    pub one_spark: Projection,
    /// Two Sparks, TP = 2 as ADR-009 specifies it, with its assumed link.
    pub two_sparks: Projection,
}

impl Simulation {
    /// MB one step streams on one Spark.
    pub fn step_mb(&self) -> f64 {
        self.protected_mb + self.expert_mb
    }
}

/// MB of a step that are not routed experts (SPEC.md §4.2: 4,049.7 − 1,098.9).
pub fn protected_mb() -> f64 {
    STEP_MB - expert_mb(W25_RECORD_BYTES)
}

/// The step model of SPEC.md §4 and of ADR-009 for a step that streams `expert_mb` MB of routed experts.
pub fn simulate(expert_mb_per_step: f64, gb_per_s: f64) -> Simulation {
    let saved = expert_mb(W25_RECORD_BYTES) - expert_mb_per_step;
    let (one, two) = (step_ms_saving(saved, gb_per_s), tp2_step_ms_saving(saved, gb_per_s));
    Simulation {
        expert_mb: expert_mb_per_step,
        protected_mb: protected_mb(),
        one_spark: Projection { label: Label::Roofline, rank_mb: STEP_MB - saved, step_ms: one, tokens_per_second: TOKENS_PER_STEP * 1e3 / one },
        two_sparks: Projection { label: Label::Estimate, rank_mb: tp2_rank_mb(saved), step_ms: two, tokens_per_second: TOKENS_PER_STEP * 1e3 / two },
    }
}

/// MB of routed experts over simulated steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepSample {
    pub steps: usize,
    pub mean_mb: f64,
    pub p50_mb: f64,
    pub p95_mb: f64,
    pub max_mb: f64,
}

/// Draws `steps` steps: every routed expert of every MoE block is streamed with its step
/// probability, independently of the others, and the records of the drawn experts are added up.
/// The mean converges to [`Recipe::expert_mb`]; the spread is what the mean hides. Reproducible
/// from `seed`.
///
/// Panics without a step to draw, with a recipe that fails [`Recipe::check`], and with routes that are not a probability
/// for each of the [`EXPERTS`] routed experts: a step of three experts, or of experts drawn with a probability that is not
/// a number, which is never, has a mean too.
pub fn sample_steps(recipe: &Recipe, routes: &RouteModel, steps: usize, seed: u64) -> StepSample {
    assert!(steps > 0, "no step to draw");
    recipe.check().expect("a recipe has a rate for every routed expert");
    let p = &routes.step_probability;
    assert!(p.len() == EXPERTS && p.iter().all(|v| (0.0..=1.0).contains(v)), "the routes are not a probability for each of the {EXPERTS} routed experts");
    let mut mb: Vec<f64> = (0..steps as u64)
        .into_par_iter()
        .map(|step| {
            let mut bytes = 0u64;
            for b in 0..MOE_BLOCKS.len() {
                for (e, &probability) in routes.step_probability.iter().enumerate() {
                    if (uniform_at(seed, b as u32, step * EXPERTS as u64 + e as u64) as f64) < probability {
                        bytes = bytes.saturating_add(recipe.record_bytes(b, e));
                    }
                }
            }
            bytes as f64 / 1e6
        })
        .collect();
    mb.sort_by(f64::total_cmp);
    let at = |q: f64| mb[((steps - 1) as f64 * q).round() as usize];
    StepSample { steps, mean_mb: mb.iter().sum::<f64>() / steps as f64, p50_mb: at(0.5), p95_mb: at(0.95), max_mb: mb[steps - 1] }
}

/// MB of routed experts per step when every one is a record of `quarter_bits / 4` bits of bit streams.
pub fn expert_mb_at(quarter_bits: f64) -> f64 {
    RECORDS_PER_STEP * (196_608.0 * quarter_bits + 58_880.0) / 1e6
}

/// Routed experts of the model, for callers that size a recipe.
pub const ROUTED_EXPERTS: u64 = EXPERT_COUNT;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::{PEAK_GB_S, PRACTICAL_GB_S};
    use crate::synth::gaussian;

    fn close(got: f64, want: f64, tolerance: f64, what: &str) {
        assert!((got - want).abs() <= tolerance, "{what}: {got}, expected {want}");
    }

    #[test]
    fn the_hull_drops_what_no_budget_would_choose() {
        let c = |cost: f64, damage: f64| Choice { cost, damage };
        // Index 2 costs more than index 1 and damages more; index 3 lies above the chord from 1 to 4.
        let choices = [c(1.0, 10.0), c(2.0, 6.0), c(3.0, 7.0), c(4.0, 5.5), c(6.0, 1.0), c(6.0, 2.0)];
        assert_eq!(hull(&choices), [0, 1, 4]);
        // Points on one line all stay: a finer step can fill a budget a coarser one cannot.
        assert_eq!(hull(&[c(1.0, 3.0), c(2.0, 2.0), c(3.0, 1.0)]), [0, 1, 2]);
        assert_eq!(hull(&[c(5.0, 1.0)]), [0]);
    }

    /// The least damage over every assignment within the budget, by enumeration.
    fn brute_force(units: &[Vec<Choice>], budget: f64) -> f64 {
        let mut best = f64::INFINITY;
        let mut picks = vec![0usize; units.len()];
        loop {
            let (cost, damage) = units.iter().zip(&picks).fold((0.0, 0.0), |acc, (c, &p)| (acc.0 + c[p].cost, acc.1 + c[p].damage));
            if cost <= budget + 1e-9 * budget.abs() {
                best = best.min(damage);
            }
            let mut u = 0;
            loop {
                if u == units.len() {
                    return best;
                }
                picks[u] += 1;
                if picks[u] < units[u].len() {
                    break;
                }
                picks[u] = 0;
                u += 1;
            }
        }
    }

    /// Five units of four choices: random costs, damages that fall with the cost but are not convex.
    fn random_units(seed: u64) -> Vec<Vec<Choice>> {
        let draw = |i: u64| uniform_at(seed, 9, i) as f64;
        (0..5u64)
            .map(|u| {
                let weight = 0.5 + 2.0 * draw(u * 100);
                let mut cost = 0.0;
                let mut damage = 3.0 + 4.0 * draw(u * 100 + 1);
                (0..4u64)
                    .map(|j| {
                        cost += 0.2 + draw(u * 100 + 10 + j);
                        damage *= 0.3 + 0.6 * draw(u * 100 + 20 + j);
                        Choice { cost: weight * cost, damage: weight * damage }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn the_allocation_is_within_one_step_of_the_optimum() {
        let mut worst_gap = 0f64;
        for seed in 0..60u64 {
            let units = random_units(seed);
            let cheapest: f64 = units.iter().map(|c| c[0].cost).sum();
            let dearest: f64 = units.iter().map(|c| c[3].cost).sum();
            for fraction in [0.0, 0.2, 0.5, 0.8, 1.0, 1.5] {
                let budget = cheapest + fraction * (dearest - cheapest);
                let got = allocate(&units, budget).unwrap();
                let optimum = brute_force(&units, budget);
                assert!(got.cost <= budget + 1e-9, "seed {seed}: cost {} over the budget {budget}", got.cost);
                assert_eq!(got.picks.len(), 5);
                let recomputed: f64 = units.iter().zip(&got.picks).map(|(c, &p)| c[p].damage).sum();
                close(got.damage, recomputed, 1e-12, "the reported damage is the damage of the picks");
                assert!(got.bound <= optimum + 1e-9, "seed {seed}: the relaxation {} is above the optimum {optimum}", got.bound);
                assert!(got.damage >= optimum - 1e-9, "seed {seed}: {} is below the optimum {optimum}", got.damage);
                // The guarantee: at most the largest single step from the optimum.
                let largest_step = units
                    .iter()
                    .map(|c| c.windows(2).map(|w| (w[0].damage - w[1].damage).abs()).fold(0.0, f64::max).max(c[0].damage - c[3].damage))
                    .fold(0.0, f64::max);
                assert!(got.damage - optimum <= largest_step + 1e-9, "seed {seed}: {} against {optimum}", got.damage);
                worst_gap = worst_gap.max(got.damage / optimum - 1.0);
            }
            assert!(allocate(&units, cheapest * 0.99).is_err(), "a budget below the cheapest assignment has no answer");
        }
        assert!(worst_gap < 0.35, "the worst case over the instances is {worst_gap} above the optimum");
    }

    #[test]
    fn convex_units_with_equal_steps_are_solved_exactly() {
        // The shape of the recipe problem: every unit has the same ladder, scaled by its weights.
        let ladder = [(1.0, 0.1349), (1.25, 0.1016), (1.5, 0.0684), (1.75, 0.0516), (2.0, 0.0348)];
        let units: Vec<Vec<Choice>> =
            [1.0, 1.4, 2.2, 3.0, 3.9].iter().map(|&s: &f64| ladder.iter().map(|&(c, d)| Choice { cost: c, damage: s * d }).collect()).collect();
        for quarter_steps in 0..=20 {
            let budget = 5.0 + 0.25 * quarter_steps as f64;
            let got = allocate(&units, budget).unwrap();
            close(got.damage, brute_force(&units, budget), 1e-12, "equal steps");
            close(got.cost, budget, 1e-9, "the budget is used in full");
            close(got.bound, got.damage, 1e-12, "the relaxation is attained");
        }
        // The more sensitive a unit, the higher its rate.
        let got = allocate(&units, 7.5).unwrap();
        assert!(got.picks.windows(2).all(|w| w[0] <= w[1]), "picks {:?}", got.picks);
        assert!(got.picks[0] < got.picks[4]);
    }

    /// A power of two changes no digit of a number, so it changes no decision. A budget below 1 used to have the slack of
    /// one of 1, and the hull multiplied costs with damages, which overflows long before the numbers do.
    #[test]
    fn an_allocation_does_not_depend_on_the_units_of_cost_and_damage() {
        for seed in 0..30 {
            let units = random_units(seed);
            let budget: f64 = units.iter().map(|c| c[0].cost + 0.4 * (c[3].cost - c[0].cost)).sum();
            let want = allocate(&units, budget).unwrap();
            for (cost, damage) in [(-900, 0), (-600, -600), (-40, 40), (40, -40), (600, 600), (0, 900)].map(|(c, d)| (2f64.powi(c), 2f64.powi(d))) {
                let scaled: Vec<Vec<Choice>> =
                    units.iter().map(|u| u.iter().map(|c| Choice { cost: c.cost * cost, damage: c.damage * damage }).collect()).collect();
                let got = allocate(&scaled, budget * cost).unwrap();
                let back = Allocation { cost: got.cost / cost, damage: got.damage / damage, bound: got.bound / damage, ..got };
                assert_eq!(back, want, "seed {seed}, costs in units of {cost:e}, damages in units of {damage:e}");
            }
        }
    }

    #[test]
    fn small_budgets_are_budgets_and_rounding_is_forgiven() {
        let c = |cost: f64, damage: f64| Choice { cost, damage };
        let got = allocate(&[vec![c(1e-10, 1.0), c(5e-10, 0.0)]], 2e-10).unwrap();
        assert_eq!((got.picks, got.cost), (vec![0], 1e-10), "the better choice costs two and a half times the budget");
        let free = [vec![c(0.0, 1.0), c(1e-300, 0.0)]];
        assert_eq!(allocate(&free, 0.0).unwrap().picks, [0]);
        assert!(matches!(allocate(&free, -1e-10), Err(Exl3Error::Budget(_))), "nothing costs less than nothing");
        // The sum of the same costs in the other order is 0.6000000000000001.
        let tenths = [0.1, 0.2, 0.3].map(|cost| vec![c(cost, 1.0)]);
        assert!(0.1 + 0.2 + 0.3 > 0.3 + 0.2 + 0.1 && allocate(&tenths, 0.3 + 0.2 + 0.1).is_ok());
    }

    #[test]
    fn invalid_problems_are_refused() {
        let c = |cost: f64, damage: f64| Choice { cost, damage };
        assert!(matches!(allocate(&[vec![]], 1.0), Err(Exl3Error::Budget(_))));
        assert!(matches!(allocate(&[vec![c(1.0, f64::NAN)]], 1.0), Err(Exl3Error::Budget(_))));
        assert!(matches!(allocate(&[vec![c(-1.0, 1.0)]], 1.0), Err(Exl3Error::Budget(_))));
        assert!(matches!(allocate(&[vec![c(1.0, 1.0)]], f64::INFINITY), Err(Exl3Error::Budget(_))));
        assert_eq!(allocate(&[], 0.0).unwrap().picks.len(), 0);
        assert!(hybrid_ladder(9, 8).is_err() && hybrid_ladder(5, 8).is_err() && hybrid_ladder(8, 17).is_err());
        let mut problem = RecipeProblem::new(hybrid_ladder(7, 10).unwrap());
        problem.routes.step_probability[3] = 0.0;
        assert!(matches!(problem.solve(1_000.0), Err(Exl3Error::Budget(_))));
        let mut problem = RecipeProblem::new(vec![]);
        assert!(problem.solve(1_000.0).is_err());
        problem.ladder = hybrid_ladder(7, 10).unwrap();
        problem.usage_exponent = -1.0;
        assert!(problem.solve(1_000.0).is_err());
        problem.usage_exponent = 1.0;
        assert!(problem.solve(1_000.0).is_ok());
        problem.sensitivity = Sensitivity::PerBlock([0.0; BLOCKS]);
        assert!(matches!(problem.solve(1_000.0), Err(Exl3Error::Budget(_))));
    }

    /// Either sum is a part of every figure of the answer: they were NaN, and the answer `Ok`.
    #[test]
    fn errors_that_weigh_nothing_or_infinitely_much_are_refused() {
        let problem = RecipeProblem::new(hybrid_ladder(7, 16).unwrap());
        for usage_exponent in [1e4, f64::MAX] {
            let vanishing = RecipeProblem { usage_exponent, ..problem.clone() };
            assert!(matches!(vanishing.solve(1_013.4), Err(Exl3Error::Budget(_))), "a usage exponent of {usage_exponent}");
        }
        let weigh = |weight: f64| RecipeProblem { sensitivity: Sensitivity::PerBlock([weight; BLOCKS]), ..problem.clone() }.solve(1_013.4);
        assert!(matches!(weigh(1e307), Err(Exl3Error::Budget(_))) && matches!(weigh(f64::MAX), Err(Exl3Error::Budget(_))));
        // A weight far from both ends is only a unit.
        let (small, one, large) = (weigh(2f64.powi(-900)).unwrap(), weigh(1.0).unwrap(), weigh(2f64.powi(900)).unwrap());
        assert!(small == one && large == one);
    }

    #[test]
    fn a_record_larger_than_an_artifact_can_hold_is_refused() {
        let largest = (1u64 << 53) / EXPERT_COUNT;
        for (record_bytes, valid) in [(0, false), (1, true), (largest, true), (largest + 1, false), (u64::MAX, false)] {
            let problem = RecipeProblem::new(vec![RateOption { record_bytes, ..RateOption::w25() }]);
            assert_eq!(problem.solve(1e18).map(|s| s.artifact_bytes).ok(), valid.then(|| artifact_bytes(record_bytes)), "{record_bytes} bytes");
            assert_eq!(problem.solve_artifact(u64::MAX).is_ok(), valid, "{record_bytes} bytes");
        }
    }

    /// The solver counted the bytes of an option and the tensor was written from its rates: with a record of 2.5 bits
    /// entered as one of 100 bytes, an artifact "of 6.43 GB" had tensors of 35.46 GB, and `solve_artifact` returned `Ok`.
    #[test]
    fn an_option_with_the_bytes_of_other_rates_is_refused() {
        let ladder = hybrid_ladder(7, 10).unwrap();
        let budget = artifact_bytes(ladder[3].record_bytes);
        let solved = RecipeProblem::new(ladder.clone()).solve_artifact(budget).unwrap();
        // What the directories of the solved recipe hold is what it was solved for.
        let stored: u64 = (0..MOE_BLOCKS.len())
            .map(|b| {
                solved.recipe.block_specs(b, 16, Codebook::Inst3).unwrap().iter().map(|(w1, w2)| TrellisExpert::split_record_size(EXPERT, w1, w2)).sum::<u64>()
            })
            .sum();
        assert_eq!((solved.artifact_bytes, artifact_bytes(0) + stored), (budget, budget));
        type Mutation = fn(&mut RateOption);
        let mutations: [Mutation; 5] = [
            |o| o.record_bytes = 100,
            |o| o.record_bytes += 128,
            |o| o.half_bits = Some((4, 4)),
            |o| o.half_bits = Some((5, 17)),
            |o| o.half_bits = Some((0, u32::MAX)),
        ];
        for (i, mutate) in mutations.into_iter().enumerate() {
            let mut bad = ladder.clone();
            mutate(&mut bad[3]);
            let problem = RecipeProblem::new(bad);
            for solved in [problem.solve_artifact(budget), problem.solve(expert_mb_at(8.0))] {
                let solved = solved.map(|s| s.artifact_bytes);
                assert!(matches!(&solved, Err(Exl3Error::Budget(m)) if m.starts_with("trellis 2.5: a record of")), "mutation {i}: {solved:?}");
            }
        }
        // The two rates of a record cost the same in either order, and rates without a measured SQNR are rates.
        let mut other = ladder.clone();
        other[0].half_bits = Some((4, 3));
        other[3] = RateOption { half_bits: Some((9, 2)), record_bytes: trellis_record_bytes(9, 2).unwrap(), ..other[3].clone() };
        assert!(RecipeProblem::new(other).solve_artifact(budget).is_ok());
    }

    /// With an option that has no error the bound is zero, and rounding left it a hair below: its logarithm is a NaN.
    #[test]
    fn a_ladder_with_a_lossless_option_has_a_bound() {
        let mut ladder = hybrid_ladder(7, 10).unwrap();
        ladder.last_mut().unwrap().rel_mse = 0.0;
        for i in 1..200 {
            let problem = RecipeProblem { sensitivity: Sensitivity::EarlyBlocks { gain: 0.37 * i as f64, power: 1.0 }, ..RecipeProblem::new(ladder.clone()) };
            let solved = problem.solve(2_000.0).unwrap();
            assert_eq!((solved.weighted_sqnr_db, solved.bound_sqnr_db), (f64::INFINITY, f64::INFINITY), "enough bytes for no error at all");
            let solved = problem.solve(1_100.0).unwrap();
            assert!(solved.weighted_sqnr_db.is_finite() && solved.bound_sqnr_db >= solved.weighted_sqnr_db, "and a number with fewer");
        }
    }

    #[test]
    fn the_ladder_holds_quarter_bit_records() {
        let ladder = hybrid_ladder(6, 16).unwrap();
        assert_eq!(ladder.len(), 11);
        let bytes: Vec<u64> = ladder.iter().take(5).map(|o| o.record_bytes).collect();
        assert_eq!(bytes, [1_238_528, 1_435_136, 1_631_744, 1_828_352, 2_024_960], "1.5, 1.75, 2.0, 2.25 and 2.5 bits");
        assert!(ladder.windows(2).all(|w| w[1].record_bytes - w[0].record_bytes == 196_608), "a quarter bit is 196,608 bytes of a record");
        assert_eq!(ladder[1].half_bits, Some((3, 4)));
        assert_eq!(ladder[1].name, "trellis 1.75 (1.5 + 2.0)");
        assert_eq!(ladder[2].name, "trellis 2.0");
        close(ladder[1].stored_bpw(), 1.8249, 5e-5, "stored bpw of 1.75 bits");
        close(ladder[1].stream_bits().unwrap(), 1.75, 1e-12, "bits of the bit streams");
        // A record of two rates has the mean error of the two: 9.93 dB between 8.70 and 11.65.
        close(ladder[1].sqnr_db(), 9.93, 0.005, "SQNR of 1.75 bits");
        close(ladder[2].sqnr_db(), 11.65, 1e-9, "SQNR of 2.0 bits");
        close(ladder[3].sqnr_db(), 12.87, 0.005, "SQNR of 2.25 bits");
        assert!(ladder.windows(2).all(|w| w[1].rel_mse < w[0].rel_mse));
        for (i, q) in (6..=16).enumerate() {
            close(expert_mb_at(q as f64), expert_mb(ladder[i].record_bytes), 1e-9, "MB per step by rate");
        }
        close(RateOption::w25().stored_bpw(), 2.25, 1e-12, "W25");
        close(RateOption::mxfp4().sqnr_db(), 19.06, 1e-9, "MXFP4");
    }

    #[test]
    fn a_measured_ladder_follows_the_tensor() {
        let (rows, cols) = (32, 128);
        let w = gaussian(404, rows * cols);
        let ladder = measured_ladder(&w, rows, cols, 10, 7, 10).unwrap();
        assert_eq!(ladder.iter().map(|o| o.half_bits.unwrap()).collect::<Vec<_>>(), [(3, 4), (4, 4), (4, 5), (5, 5)]);
        let built_in = hybrid_ladder(7, 10).unwrap();
        for (measured, table) in ladder.iter().zip(&built_in) {
            assert_eq!(measured.record_bytes, table.record_bytes);
            // Ten state bits on 4,096 weights against sixteen on 196,608: the same curve, a little lower.
            assert!(measured.sqnr_db() < table.sqnr_db() + 0.3 && measured.sqnr_db() > table.sqnr_db() - 1.6, "{}: {} dB", measured.name, measured.sqnr_db());
        }
        assert!(ladder.windows(2).all(|w| w[1].rel_mse < w[0].rel_mse));
        // A matrix of zeros comes back as it was at every rate, so the cheapest will do.
        let ladder = measured_ladder(&[0.0; 32 * 128], rows, cols, 10, 7, 10).unwrap();
        assert!(ladder.iter().all(|o| o.rel_mse == 0.0));
        let solved = RecipeProblem::new(ladder).solve(2_000.0).unwrap();
        assert_eq!((solved.recipe.option, solved.weighted_sqnr_db), (vec![vec![0; EXPERTS]; MOE_BLOCKS.len()], f64::INFINITY));
    }

    /// From an exponent of 165 on, the search for the experts that are always in the pool ran past the last expert. With a
    /// negative exponent it capped the least popular ones: at −20 a step streamed the most popular one 3.7 times as often as
    /// it streams a member of the pool.
    #[test]
    fn a_zipf_model_is_valid_or_refused_at_every_exponent() {
        let solve = |routes: RouteModel| RecipeProblem { routes, ..RecipeProblem::new(hybrid_ladder(7, 10).unwrap()) }.solve(1_000.0);
        for exponent in [0.0, 0.3, 1.0, 2.5, 20.0, 110.0] {
            for sign in [1.0, -1.0] {
                let mut p = RouteModel::zipf(sign * exponent).step_probability;
                if sign < 0.0 {
                    p.reverse();
                }
                close(p.iter().sum(), 22.18, 1e-9, "records of a block");
                assert!(p.windows(2).all(|w| w[0] >= w[1]) && p[EXPERTS - 1] > 0.0, "exponent {}", sign * exponent);
                assert!(p[0] <= 22.18 / CONTEXT_POOL + 1e-12, "exponent {}: {} is more than the hits of a member of the pool", sign * exponent, p[0]);
                assert!(solve(RouteModel { step_probability: p }).is_ok());
            }
        }
        for exponent in [170.0, 1e3, f64::MAX, f64::INFINITY, f64::NAN, -170.0, -1e3, f64::MIN, f64::NEG_INFINITY] {
            let routes = RouteModel::zipf(exponent);
            assert_eq!(routes.step_probability.len(), EXPERTS);
            assert!(matches!(solve(routes), Err(Exl3Error::Budget(_))), "exponent {exponent}");
        }
    }

    #[test]
    fn route_models_stream_the_22_18_records_of_the_spec() {
        let uniform = RouteModel::uniform();
        close(uniform.records_per_block(), 22.18, 1e-9, "uniform routes");
        for exponent in [0.5, 1.0, 1.5] {
            let zipf = RouteModel::zipf(exponent);
            close(zipf.records_per_block(), 22.18, 1e-9, "Zipf routes");
            assert!(zipf.step_probability.windows(2).all(|w| w[0] >= w[1]) && zipf.step_probability[EXPERTS - 1] > 0.0);
            // No expert is streamed more often than a member of the pool is: 22.18 / 92.
            assert!(zipf.step_probability[0] <= 22.18 / CONTEXT_POOL + 1e-12);
        }
        // At exponent 1 the 22 most popular experts are in the pool of every context.
        let zipf = RouteModel::zipf(1.0);
        assert_eq!(zipf.step_probability.iter().filter(|&&p| (p - 22.18 / CONTEXT_POOL).abs() < 1e-12).count(), 22);
        // A recipe with one rate streams what budget.rs says, whatever the routes.
        for option in [RateOption::w25(), RateOption::trellis(4, 4).unwrap()] {
            let recipe = Recipe::uniform(option.clone());
            close(recipe.expert_mb(&uniform), expert_mb(option.record_bytes), 1e-9, "uniform routes");
            close(recipe.expert_mb(&zipf), expert_mb(option.record_bytes), 1e-9, "Zipf routes");
            close(recipe.streamed_bpw(&zipf), option.stored_bpw(), 1e-9, "stored bpw");
            assert_eq!(recipe.artifact_bytes(), artifact_bytes(option.record_bytes));
        }
    }

    #[test]
    fn sensitivities_fall_with_the_depth() {
        assert_eq!(Sensitivity::Flat.weight(0), 1.0);
        close(Sensitivity::EARLY.weight(0), 4.0, 1e-12, "block 0");
        close(Sensitivity::EARLY.weight(39), 1.0, 1e-12, "block 39");
        close(Sensitivity::EARLY.weight(MOE_BLOCKS[0]), 3.769, 5e-4, "the first MoE block");
        close(Sensitivity::EARLY.weight(MOE_BLOCKS[27]), 1.154, 5e-4, "the last MoE block");
        assert!(MOE_BLOCKS.windows(2).all(|w| w[0] < w[1]) && MOE_BLOCKS.iter().all(|&b| b < BLOCKS));
        assert_eq!(MOE_BLOCKS.len() as u64 * EXPERTS as u64, ROUTED_EXPERTS);
        let geometric = Sensitivity::Geometric { ratio: 100.0 };
        close(geometric.weight(0), 100.0, 1e-9, "block 0");
        close(geometric.weight(39), 1.0, 1e-12, "block 39");
        close(geometric.weight(4) / geometric.weight(5), geometric.weight(36) / geometric.weight(37), 1e-12, "the same factor from block to block");
        let mut table = [1.0; BLOCKS];
        table[7] = 2.5;
        assert_eq!((Sensitivity::PerBlock(table).weight(7), Sensitivity::PerBlock(table).weight(8)), (2.5, 1.0));
        // What uneven rates can gain at all: nothing when the blocks weigh the same, 0.24 dB for the
        // linear weighting, 2.76 dB when the first block weighs a hundred times the last.
        close(Sensitivity::Flat.ideal_gain_db(), 0.0, 1e-12, "flat");
        close(Sensitivity::EARLY.ideal_gain_db(), 0.240, 5e-4, "linear, 4 to 1");
        close(Sensitivity::EarlyBlocks { gain: 30.0, power: 1.0 }.ideal_gain_db(), 0.742, 5e-4, "linear, 31 to 1");
        close(Sensitivity::Geometric { ratio: 10.0 }.ideal_gain_db(), 0.754, 5e-4, "geometric, 10 to 1");
        close(geometric.ideal_gain_db(), 2.760, 5e-4, "geometric, 100 to 1");
    }

    /// The projections of docs/V2_SHORTLIST_QUANT.md §3, uniform rows: SPEC.md §4.3, ADR-009 and ADR-010 reproduced.
    #[test]
    fn the_simulation_reproduces_the_uniform_recipes() {
        close(protected_mb(), 2_950.8, 0.05, "MB of a step that are not routed experts");
        let w25 = Recipe::uniform(RateOption::w25()).simulate(&RouteModel::uniform(), PRACTICAL_GB_S);
        close(w25.expert_mb, 1_098.9, 0.05, "W25 MB per step");
        close(w25.step_mb(), 4_049.7, 1e-9, "SPEC.md §4.2");
        assert_eq!((w25.one_spark.label, w25.two_sparks.label), (Label::Roofline, Label::Estimate));
        assert_eq!((Label::Roofline.to_string(), Label::Estimate.to_string()), ("[ROOFLINE]".to_string(), "[ESTIMATE]".to_string()));
        close(w25.one_spark.step_ms, 19.31, 0.006, "SPEC.md §4.3");
        close(w25.one_spark.tokens_per_second, 111.0, 0.06, "SPEC.md §4.3");
        close(w25.two_sparks.rank_mb, 2_147.7, 0.05, "ADR-009");
        close(w25.two_sparks.tokens_per_second, 175.9, 0.06, "ADR-009");
        // (quarter-bits, MB per step, tok/s on one Spark, tok/s on two)
        for (q, mb, one, two) in
            [(6, 769.2, 120.1, 187.2), (7, 891.3, 116.5, 182.8), (8, 1_013.4, 113.2, 178.7), (9, 1_135.5, 110.0, 174.8), (10, 1_257.6, 107.0, 171.0)]
        {
            let option = RateOption::trellis(q / 2, q - q / 2).unwrap();
            let sim = Recipe::uniform(option).simulate(&RouteModel::uniform(), PRACTICAL_GB_S);
            close(sim.expert_mb, mb, 0.05, "MB per step");
            close(sim.one_spark.tokens_per_second, one, 0.06, "tok/s on one Spark");
            close(sim.two_sparks.tokens_per_second, two, 0.06, "tok/s on two Sparks");
        }
        let peak = simulate(expert_mb_at(8.0), PEAK_GB_S);
        close(peak.one_spark.tokens_per_second, 135.3, 0.06, "ADR-010: exl3-2.0 at the peak bandwidth");
    }

    /// The hybrid rows of docs/V2_SHORTLIST_QUANT.md §3.
    #[test]
    fn hybrid_recipes_keep_the_early_blocks_and_thin_the_deep_ones() {
        let problem = RecipeProblem::new(hybrid_ladder(7, 16).unwrap());
        let routes = RouteModel::uniform();
        // (budget as a uniform rate in quarter-bits, weighted SQNR of one rate at those bytes, of the hybrid, MoE blocks at each rate from 1.75 upwards)
        let rows: [(f64, f64, f64, &[usize]); 3] = [(7.0, 9.929, 9.929, &[28]), (7.5, 10.705, 10.943, &[14, 14]), (8.0, 11.650, 11.733, &[6, 19, 0, 3])];
        for (quarter_bits, uniform_db, hybrid_db, blocks_by_rate) in rows {
            let budget = expert_mb_at(quarter_bits);
            let solved = problem.solve(budget).unwrap();
            close(solved.expert_mb, budget, 1e-6, "the budget is spent");
            close(solved.weighted_sqnr_db, hybrid_db, 0.001, "weighted SQNR of the hybrid");
            close(solved.bound_sqnr_db, solved.weighted_sqnr_db, 1e-9, "block units with equal steps are solved exactly");
            // One rate at bytes between two options: half the blocks at each, whatever their depth.
            let below = RateOption::trellis(3, 4).unwrap().rel_mse;
            let above = RateOption::trellis(4, 4).unwrap().rel_mse;
            let uniform = -10.0 * (below + (above - below) * (quarter_bits - 7.0)).log10();
            close(uniform, uniform_db, 0.001, "weighted SQNR of one rate at the same bytes");
            assert!(solved.weighted_sqnr_db >= uniform - 1e-9);
            let mut counts = vec![0usize; problem.ladder.len()];
            (0..MOE_BLOCKS.len()).for_each(|b| counts[solved.recipe.option[b][0] as usize] += 1);
            assert_eq!(&counts[..blocks_by_rate.len()], blocks_by_rate, "blocks by rate at {quarter_bits} quarter-bits");
            // Rates never rise with the depth, and no block is below 1.75 bits.
            let rates: Vec<f64> = (0..MOE_BLOCKS.len()).map(|b| solved.recipe.block_bpw(b, &routes)).collect();
            assert!(rates.windows(2).all(|w| w[0] >= w[1] - 1e-12), "stored bpw by block: {rates:?}");
            assert!(rates.iter().all(|&r| r >= problem.ladder[0].stored_bpw() - 1e-9));
            close(solved.recipe.streamed_bpw(&routes), (196_608.0 * quarter_bits + 58_880.0) * 8.0 / EXPERT_WEIGHTS as f64, 1e-9, "stored bpw of the step");
        }
        // The bytes of exl3-2.0: the six deepest MoE blocks at 1.75 bits pay for the three earliest at 2.5.
        let solved = problem.solve(expert_mb_at(8.0)).unwrap();
        let at = |option: u8| -> Vec<usize> { (0..MOE_BLOCKS.len()).filter(|&b| solved.recipe.option[b][0] == option).map(|b| MOE_BLOCKS[b]).collect() };
        assert_eq!(at(0), [30, 32, 33, 34, 36, 37]);
        assert_eq!(at(3), [3, 4, 5]);
        let sim = solved.recipe.simulate(&routes, PRACTICAL_GB_S);
        close(sim.one_spark.tokens_per_second, 113.2, 0.06, "the bytes of exl3-2.0 give its tok/s");
        close(sim.two_sparks.tokens_per_second, 178.7, 0.06, "and its tok/s under TP = 2");
        assert_eq!(solved.artifact_bytes, artifact_bytes(RateOption::trellis(4, 4).unwrap().record_bytes), "and, with block units, its artifact");
        // Halfway to 1.75 bits: the deeper half of the MoE blocks.
        let solved = problem.solve(expert_mb_at(7.5)).unwrap();
        let sim = solved.recipe.simulate(&routes, PRACTICAL_GB_S);
        close(sim.step_mb(), 3_903.1, 0.05, "MB of the step");
        close(sim.one_spark.tokens_per_second, 114.8, 0.06, "tok/s on one Spark");
        close(sim.two_sparks.tokens_per_second, 180.8, 0.06, "tok/s on two");
        close(solved.artifact_bytes as f64 / 1e9, 28.41, 0.005, "GB of the artifact");
    }

    #[test]
    fn a_hybrid_gains_what_the_spread_of_the_sensitivities_allows() {
        let mut problem = RecipeProblem::new(hybrid_ladder(6, 16).unwrap());
        problem.sensitivity = Sensitivity::Flat;
        let solved = problem.solve(expert_mb_at(8.0)).unwrap();
        // Distortion is convex in the rate: with equal weights the best recipe is the uniform one.
        assert!((0..MOE_BLOCKS.len()).all(|b| solved.recipe.block_counts(b)[2] == EXPERTS), "every block at 2.0 bits");
        close(solved.weighted_sqnr_db, 11.65, 1e-9, "the SQNR of 2.0 bits");
        // (sensitivity, weighted SQNR at the bytes of 2.0 bits with a floor of 1.5 bits, with a floor of 1.75)
        let rows = [
            (Sensitivity::EARLY, 11.791, 11.733),
            (Sensitivity::EarlyBlocks { gain: 30.0, power: 1.0 }, 12.202, 11.971),
            (Sensitivity::Geometric { ratio: 10.0 }, 12.309, 12.114),
            (Sensitivity::Geometric { ratio: 100.0 }, 13.791, 13.098),
        ];
        for (sensitivity, floor_1_5, floor_1_75) in rows {
            let mut gains = [0.0; 2];
            for (i, (floor, want)) in [(6, floor_1_5), (7, floor_1_75)].into_iter().enumerate() {
                let problem = RecipeProblem { sensitivity, ..RecipeProblem::new(hybrid_ladder(floor, 16).unwrap()) };
                let solved = problem.solve(expert_mb_at(8.0)).unwrap();
                close(solved.weighted_sqnr_db, want, 0.001, "weighted SQNR at the bytes of 2.0 bits");
                gains[i] = solved.weighted_sqnr_db - 11.65;
            }
            // A lower floor frees more bytes for the early blocks; neither reaches what rates without a floor would.
            assert!(gains[0] > gains[1] && gains[1] > 0.0, "{sensitivity:?}: {gains:?}");
            assert!(gains[0] < sensitivity.ideal_gain_db(), "{sensitivity:?}: {} dB against a bound of {}", gains[0], sensitivity.ideal_gain_db());
        }
    }

    #[test]
    fn an_artifact_budget_sends_the_bits_to_the_experts_routed_most() {
        let two_bits = RateOption::trellis(4, 4).unwrap();
        let budget = artifact_bytes(two_bits.record_bytes);
        let mut problem = RecipeProblem::new(hybrid_ladder(7, 16).unwrap());
        problem.granularity = Granularity::Expert;
        // Uniform routes: an artifact byte and a streamed byte are the same thing.
        let by_artifact = problem.solve_artifact(budget).unwrap();
        let by_step = problem.solve(expert_mb_at(8.0)).unwrap();
        assert_eq!(by_artifact.artifact_bytes, budget);
        assert_eq!(by_artifact.recipe, by_step.recipe);
        // Zipf routes: the 64 most routed experts of a block get 3 bits, the 64 rarest the floor.
        problem.routes = RouteModel::zipf(1.0);
        let by_artifact = problem.solve_artifact(budget).unwrap();
        assert_eq!(by_artifact.artifact_bytes, budget);
        let mean_bits = |experts: std::ops::Range<usize>| {
            let n = (MOE_BLOCKS.len() * experts.len()) as f64;
            by_artifact
                .recipe
                .option
                .iter()
                .flat_map(|block| &block[experts.clone()])
                .map(|&o| by_artifact.recipe.ladder[o as usize].stream_bits().unwrap())
                .sum::<f64>()
                / n
        };
        close(mean_bits(0..64), 2.986, 0.001, "bits of the 64 most routed experts");
        close(mean_bits(EXPERTS - 64..EXPERTS), 1.75, 1e-12, "bits of the 64 rarest");
        // The error a step sees falls by 1.6 dB against the step-budgeted recipe of the same artifact,
        // and the step streams 255 MB more: 106.8 tok/s where the other has 113.2.
        let by_step = problem.solve(expert_mb_at(8.0)).unwrap();
        assert_eq!(by_step.artifact_bytes, budget);
        close(by_artifact.weighted_sqnr_db, 13.348, 0.001, "weighted SQNR under the artifact budget");
        close(by_step.weighted_sqnr_db, 11.733, 0.001, "weighted SQNR under the step budget");
        close(by_artifact.expert_mb, 1_268.2, 0.05, "MB per step under the artifact budget");
        close(by_step.expert_mb, 1_013.4, 0.05, "MB per step under the step budget");
        let sim = by_artifact.recipe.simulate(&problem.routes, PRACTICAL_GB_S);
        close(sim.one_spark.tokens_per_second, 106.8, 0.06, "tok/s on one Spark");
        close(sim.two_sparks.tokens_per_second, 170.7, 0.06, "tok/s on two");
        assert!(problem.solve_artifact(artifact_bytes(0) - 1).is_err(), "less than the artifact holds without routed experts");
        assert!(problem.solve_artifact(artifact_bytes(RateOption::trellis(3, 3).unwrap().record_bytes)).is_err(), "less than the floor of the ladder");
    }

    /// The slack for rounding, one part in 10⁹, is 23 bytes of an artifact: a recipe could be that much larger than the
    /// memory it was solved for.
    #[test]
    fn an_artifact_is_never_larger_than_its_budget() {
        let two_bits = artifact_bytes(RateOption::trellis(4, 4).unwrap().record_bytes);
        let one_rate = RecipeProblem::new(hybrid_ladder(8, 8).unwrap());
        assert_eq!(one_rate.solve_artifact(two_bits).unwrap().artifact_bytes, two_bits);
        for missing in [1, 20, 1_000_000] {
            assert!(matches!(one_rate.solve_artifact(two_bits - missing), Err(Exl3Error::Budget(_))), "{missing} bytes too few");
        }
        let routes = RouteModel::zipf(0.9);
        for (granularity, step) in [(Granularity::Block, EXPERTS as u64 * 196_608), (Granularity::Expert, 196_608)] {
            let problem = RecipeProblem { granularity, routes: routes.clone(), ..RecipeProblem::new(hybrid_ladder(7, 16).unwrap()) };
            for budget in [two_bits - 1, two_bits, two_bits + 1, two_bits + step - 1, two_bits + 1_234_567_891] {
                let bytes = problem.solve_artifact(budget).unwrap().artifact_bytes;
                assert!(bytes <= budget && budget - bytes < step, "{granularity:?}: {bytes} bytes of {budget}");
            }
            let everything = problem.solve_artifact(u64::MAX).unwrap();
            assert_eq!(everything.artifact_bytes, artifact_bytes(RateOption::trellis(8, 8).unwrap().record_bytes));
        }
    }

    #[test]
    fn expert_units_fill_the_budget_and_follow_the_usage_exponent() {
        let mut problem = RecipeProblem::new(hybrid_ladder(7, 16).unwrap());
        problem.granularity = Granularity::Expert;
        problem.routes = RouteModel::zipf(1.0);
        // A budget no whole block can meet: 1.80 bits.
        let budget = expert_mb_at(7.2);
        let solved = problem.solve(budget).unwrap();
        assert!(solved.expert_mb <= budget + 1e-6 && solved.expert_mb > budget - 0.01, "{} of {budget} MB", solved.expert_mb);
        assert!(solved.bound_sqnr_db >= solved.weighted_sqnr_db - 1e-9 && solved.bound_sqnr_db - solved.weighted_sqnr_db < 1e-3);
        let block_problem = RecipeProblem { granularity: Granularity::Block, ..problem.clone() };
        let by_block = block_problem.solve(budget).unwrap();
        assert!(by_block.expert_mb < budget - 1.0, "whole blocks leave {} MB unspent", budget - by_block.expert_mb);
        assert!(solved.weighted_sqnr_db > by_block.weighted_sqnr_db);

        // At exponent 1 the route frequency cancels: no block mixes rates except the one the budget cuts.
        let mixed = (0..MOE_BLOCKS.len()).filter(|&b| solved.recipe.block_counts(b).iter().filter(|&&n| n > 0).count() > 1).count();
        assert!(mixed <= 1, "{mixed} blocks hold more than one rate");

        // Below 1 the rarely routed experts of a block get the bits first: they cost a step the least.
        problem.usage_exponent = 0.5;
        let insured = problem.solve(budget).unwrap();
        let (mut hot, mut cold) = (0.0, 0.0);
        for b in 0..MOE_BLOCKS.len() {
            hot += insured.recipe.option[b][..64].iter().map(|&o| insured.recipe.ladder[o as usize].stored_bpw()).sum::<f64>();
            cold += insured.recipe.option[b][EXPERTS - 64..].iter().map(|&o| insured.recipe.ladder[o as usize].stored_bpw()).sum::<f64>();
        }
        assert!(cold > hot + 100.0, "the 64 rarest experts of a block hold {cold} bpw in sum, the 64 most routed {hot}");
        assert!(insured.artifact_bytes > solved.artifact_bytes + 800_000_000, "bits a step rarely streams are cheap in tok/s and dear in the artifact");
        assert!(insured.expert_mb <= budget + 1e-6);
    }

    /// A block of 100 rates became the directory of a tensor of 100 records, and an option the ladder does not have a
    /// panic. A solved recipe has neither, but the fields of a recipe are public.
    #[test]
    fn a_recipe_that_leaves_an_expert_without_a_rate_is_refused() {
        let good = Recipe::uniform(RateOption::trellis(4, 4).unwrap());
        assert_eq!(good.check(), Ok(()));
        assert_eq!(good.block_specs(27, 16, Codebook::Inst3).unwrap().len(), EXPERTS);
        let solved = RecipeProblem { granularity: Granularity::Expert, ..RecipeProblem::new(hybrid_ladder(7, 16).unwrap()) }.solve(expert_mb_at(7.3)).unwrap();
        assert_eq!(solved.recipe.check(), Ok(()));
        type Mutation = (&'static str, fn(&mut Recipe));
        let mutations: [Mutation; 8] = [
            ("a recipe for 27 MoE blocks of 28", |r| drop(r.option.pop())),
            ("a recipe for 29 MoE blocks of 28", |r| r.option.push(vec![0; EXPERTS])),
            ("a recipe for 0 MoE blocks of 28", |r| r.option.clear()),
            ("MoE block 3 has rates for 100 routed experts of 512", |r| r.option[3].truncate(100)),
            ("MoE block 27 has rates for 513 routed experts of 512", |r| r.option[27].push(0)),
            ("MoE block 0 has rates for 0 routed experts of 512", |r| r.option[0].clear()),
            ("MoE block 5, routed expert 7: option 1 of a ladder of 1", |r| r.option[5][7] = 1),
            ("MoE block 0, routed expert 0: option 0 of a ladder of 0", |r| r.ladder.clear()),
        ];
        for (what, mutate) in mutations {
            let mut bad = good.clone();
            mutate(&mut bad);
            assert_eq!(bad.check(), Err(Exl3Error::Budget(what.into())));
            // Whichever block is asked for: the recipe is not one.
            for b in [0, 3, 27] {
                assert_eq!(bad.block_specs(b, 16, Codebook::Inst3), Err(Exl3Error::Budget(what.into())), "block {b}");
            }
        }
        for b in [28, 29, usize::MAX] {
            assert_eq!(good.block_specs(b, 16, Codebook::Inst3), Err(Exl3Error::Budget(format!("MoE block {b} of 28"))));
        }
    }

    #[test]
    #[should_panic(expected = "MoE block 9 has rates for 511 routed experts of 512")]
    fn steps_are_not_drawn_from_a_recipe_with_an_expert_too_few() {
        let mut recipe = Recipe::uniform(RateOption::w25());
        recipe.option[9].pop();
        sample_steps(&recipe, &RouteModel::uniform(), 10, 1);
    }

    /// Three experts were a step of 148.6 MB where the model streams 1,098.9, and routes that are not numbers one of 0 MB.
    #[test]
    fn steps_are_not_drawn_from_routes_that_are_no_probabilities() {
        let recipe = Recipe::uniform(RateOption::w25());
        let uniform = RouteModel::uniform().step_probability;
        let with = |at: usize, value: f64| {
            let mut p = uniform.clone();
            p[at] = value;
            p
        };
        let bad = [vec![1.0; 3], vec![], [&uniform[..], &[0.5]].concat(), with(0, f64::NAN), with(511, 1.5), with(200, -0.1), with(7, f64::INFINITY)];
        for step_probability in bad {
            let routes = RouteModel { step_probability };
            let drawn = std::panic::catch_unwind(|| sample_steps(&recipe, &routes, 10, 1));
            let message = drawn.expect_err("no sample").downcast::<String>().expect("a message");
            assert_eq!(
                *message,
                "the routes are not a probability for each of the 512 routed experts",
                "{} routes, {:?}",
                routes.step_probability.len(),
                routes.step_probability.first()
            );
        }
        // An expert that no step routes, and one that every step does, are routes.
        let sample = sample_steps(&recipe, &RouteModel { step_probability: with(3, 0.0) }, 50, 1);
        assert!(sample.mean_mb > 1_000.0 && sample.mean_mb < 1_200.0, "{sample:?}");
        let sure = sample_steps(&recipe, &RouteModel { step_probability: vec![1.0; EXPERTS] }, 3, 1);
        assert_eq!(sure.max_mb, ROUTED_EXPERTS as f64 * W25_RECORD_BYTES as f64 / 1e6);
        assert_eq!((sure.mean_mb, sure.p50_mb, sure.p95_mb), (sure.max_mb, sure.max_mb, sure.max_mb));
    }

    /// `budget::artifact_bytes` saturates and the same sum over a recipe wrapped around: a panic in a debug build, in any
    /// other an artifact of 14,336 records of 2^60 bytes that "has" 6.4 GB. The bytes of a step did the same.
    #[test]
    fn the_bytes_of_a_recipe_are_never_fewer_than_it_has() {
        let of = |record_bytes: u64| Recipe::uniform(RateOption { record_bytes, ..RateOption::w25() });
        let largest = (u64::MAX - artifact_bytes(0)) / ROUTED_EXPERTS;
        for record_bytes in [0, 1, W25_RECORD_BYTES, 1 << 50, largest, largest + 1, 1 << 60, u64::MAX / 4, u64::MAX] {
            assert_eq!(of(record_bytes).artifact_bytes(), artifact_bytes(record_bytes), "records of {record_bytes} bytes");
        }
        assert!(of(largest).artifact_bytes() < u64::MAX && of(largest + 1).artifact_bytes() == u64::MAX);
        // Every expert in every step: the last one that a u64 counts, and one more.
        let all = RouteModel { step_probability: vec![1.0; EXPERTS] };
        let largest = u64::MAX / ROUTED_EXPERTS;
        assert_eq!(sample_steps(&of(largest), &all, 2, 1).max_mb, (largest * ROUTED_EXPERTS) as f64 / 1e6);
        assert_eq!(sample_steps(&of(largest + 1), &all, 2, 1).max_mb, u64::MAX as f64 / 1e6);
        assert_eq!(sample_steps(&of(u64::MAX / 4), &RouteModel::uniform(), 4, 1).p50_mb, u64::MAX as f64 / 1e6);
        // The rates of an option are two u32, and their sum need not be one.
        let rates = |half_bits| RateOption { half_bits, ..RateOption::w25() }.stream_bits();
        assert_eq!((rates(Some((3, 4))), rates(Some((u32::MAX, u32::MAX))), rates(None)), (Some(1.75), Some(2_147_483_647.5), None));
    }

    #[test]
    #[should_panic(expected = "no step to draw")]
    fn a_sample_of_no_steps_is_refused() {
        sample_steps(&Recipe::uniform(RateOption::w25()), &RouteModel::uniform(), 0, 1);
    }

    #[test]
    fn sampled_steps_converge_to_the_expected_bytes() {
        let problem = RecipeProblem::new(hybrid_ladder(7, 16).unwrap());
        let solved = problem.solve(expert_mb_at(7.5)).unwrap();
        for routes in [RouteModel::uniform(), RouteModel::zipf(1.0)] {
            let expected = solved.recipe.expert_mb(&routes);
            let sample = sample_steps(&solved.recipe, &routes, 300, 7);
            // 621 records per step with a spread of about 24: the mean of 300 steps is within 1 %.
            close(sample.mean_mb, expected, 0.01 * expected, "mean of the sampled steps");
            assert!(sample.p50_mb < sample.p95_mb && sample.p95_mb <= sample.max_mb);
            assert!(sample.p95_mb > 1.03 * expected && sample.p95_mb < 1.12 * expected, "p95 {} against a mean of {expected}", sample.p95_mb);
            assert_eq!(sample, sample_steps(&solved.recipe, &routes, 300, 7), "reproducible from the seed");
            let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
            assert_eq!(sample, one.install(|| sample_steps(&solved.recipe, &routes, 300, 7)), "on any number of threads");
        }
    }
}

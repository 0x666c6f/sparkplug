//! Lever L6, fewer routes: what the router's pruning keeps of recorded routes, and which
//! thresholds come down to a mean active k at the least divergence
//! (docs/V2_DEAD_NEURON_PRUNING.md §11).
//!
//! Dead units make a record smaller and change nothing. L6 reads fewer records and changes the
//! output: a row goes without the experts it weighs least. The engine can do that today, with
//! `--router-min-k` and `--router-cum-mass`. Many pairs of the two keep 7.0 routes on average, and
//! they do not all lose the same. A [`RouteTrace`] has the routes of a run as the router chose
//! them, before any was pruned, so [`Replay`] can say for every pair what would have been kept:
//!
//! - [`kept_routes`] is the rule of K05 (docs/CUDA_KERNELS.md) in its own FP32 arithmetic;
//!   `tests/conformance.rs` holds it against the engine's CPU reference, bit for bit.
//! - [`Replay::calibrate`] finds the best of all pairs, with four decimals of `cum_mass`.
//! - The divergence is that of a row's route weights. It says which setting to try first. Whether
//!   that setting may be used is for the quality gates of ADR-012, which judge tokens.
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, Write};
use std::path::Path;

use crate::error::{PruneError, Result};
use crate::eval::Route;
use crate::mask::PackView;
use crate::policy::hot_index_bytes;
use crate::savings::{bandwidth_rows, rows_markdown, StepModel};

/// The mean active k that L6 asks for (SPEC.md §4.5).
pub const L6_MEAN_ACTIVE: f64 = 7.0;

/// `cum_mass` is looked for in steps of 1 ÷ this. More decimals would tell the rows of one trace
/// apart, and not settings.
const MASS_STEPS: u16 = 10_000;

/// The two thresholds of the router's pruning. Of a row's routes by falling weight, number `i`
/// (from 0) stays if `i < min_k`, or if the routes before it hold less than `cum_mass` of the
/// row's weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thresholds {
    min_k: usize,
    cum_mass: f32,
}

impl Thresholds {
    /// What the engine starts with: the setting of the baseline.
    pub const DEFAULT: Thresholds = Thresholds { min_k: 6, cum_mass: 0.90 };

    /// At least one route and some weight: under anything less a row could lose all its routes.
    pub fn new(min_k: usize, cum_mass: f32) -> Result<Thresholds> {
        if min_k == 0 || !(cum_mass > 0.0 && cum_mass <= 1.0) {
            return Err(PruneError::invalid(format!(
                "thresholds {min_k} and {cum_mass}: a row keeps 1 route or more, and a share of its weight above 0 and up to 1"
            )));
        }
        Ok(Thresholds { min_k, cum_mass })
    }

    /// Reads `MIN_K:CUM_MASS`, for example `6:0.9`.
    pub fn parse(s: &str) -> Result<Thresholds> {
        let pair = s.split_once(':').and_then(|(k, mass)| Some((k.parse().ok()?, mass.parse().ok()?)));
        let (min_k, cum_mass) = pair.ok_or_else(|| PruneError::invalid(format!("`{s}` is not MIN_K:CUM_MASS")))?;
        Thresholds::new(min_k, cum_mass)
    }

    pub fn min_k(&self) -> usize {
        self.min_k
    }

    pub fn cum_mass(&self) -> f32 {
        self.cum_mass
    }

    /// True if the engine tags what runs under these `lossy`: one of the two is below its default.
    pub fn is_lossy(&self) -> bool {
        self.min_k < Self::DEFAULT.min_k || self.cum_mass < Self::DEFAULT.cum_mass
    }
}

/// The slots of a row by falling weight, and of equal weights the lower expert first.
fn by_weight(row: &[Route]) -> Vec<usize> {
    let mut slots: Vec<usize> = (0..row.len()).collect();
    slots.sort_by(|&a, &b| row[b].1.partial_cmp(&row[a].1).unwrap_or(Ordering::Equal).then(row[a].0.cmp(&row[b].0)));
    slots
}

/// Of every rank, the share of the row's weight that the ranks before it hold. The sums are K05's:
/// in FP32, the total in slot order and the running one by rank.
fn shares_before(row: &[Route], by_weight: &[usize]) -> Vec<f32> {
    let total: f32 = row.iter().map(|r| r.1).sum();
    let mut before = 0.0f32;
    let share = |&slot: &usize| {
        let share = before / total;
        before += row[slot].1;
        share
    };
    by_weight.iter().map(share).collect()
}

/// How many routes of a row stay. The shares do not fall from one rank to the next, so those that
/// stay are the first ones.
fn active(shares: &[f32], t: Thresholds) -> usize {
    shares.partition_point(|&s| s < t.cum_mass).max(t.min_k.min(shares.len()))
}

/// What K05 hands to the experts for one row, given all the routes that it chose: those that stay,
/// in their order, with their weights rescaled to sum up to `routed_scale`.
pub fn kept_routes(row: &[Route], t: Thresholds, routed_scale: f32) -> Vec<Route> {
    let mut slots = by_weight(row);
    slots.truncate(active(&shares_before(row, &slots), t));
    slots.sort_unstable();
    let kept: f32 = slots.iter().map(|&s| row[s].1).sum();
    slots.iter().map(|&s| (row[s].0, row[s].1 / kept * routed_scale)).collect()
}

/// Rows of one step in one block. An expert that several of them keep is read once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Window {
    block: u32,
    rows: usize,
}

/// The routes of a run: of every row all that the router chose, before pruning.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RouteTrace {
    top_k: usize,
    windows: Vec<Window>,
    /// `top_k` a row, in the order in which the router chose them.
    routes: Vec<Route>,
}

impl RouteTrace {
    /// Adds a window: its block, and all routes of each of its rows as `(expert, weight)`.
    pub fn push(&mut self, block: u32, rows: &[Vec<Route>]) -> Result<()> {
        self.add(block, rows).map_err(PruneError::Invalid)
    }

    fn add(&mut self, block: u32, rows: &[Vec<Route>]) -> std::result::Result<(), String> {
        let top_k = if self.windows.is_empty() { rows.first().map_or(0, Vec::len) } else { self.top_k };
        if rows.is_empty() || top_k == 0 {
            return Err("a window has rows, and a row routes".to_string());
        }
        for row in rows {
            if row.len() != top_k {
                return Err(format!("a row of {} routes among rows of {top_k}: a trace has all of them, before pruning", row.len()));
            }
            let total: f32 = row.iter().map(|r| r.1).sum();
            if !(row.iter().all(|r| r.1 >= 0.0) && total > 0.0 && total.is_finite()) {
                return Err("route weights are finite and not negative, and not all of a row are 0".to_string());
            }
            if let Some((_, (expert, _))) = row.iter().enumerate().find(|(i, r)| row[..*i].iter().any(|before| before.0 == r.0)) {
                return Err(format!("a row routes to expert {expert} twice"));
            }
        }
        self.top_k = top_k;
        self.windows.push(Window { block, rows: rows.len() });
        self.routes.extend(rows.iter().flatten());
        Ok(())
    }

    /// Reads JSON Lines, a window in one block per line:
    /// `{"block": 3, "experts": [[17, 3, …], …], "weights": [[0.93, 0.41, …], …]}`, a list for every
    /// row. Blank lines and other members are skipped.
    pub fn parse(text: impl BufRead) -> Result<RouteTrace> {
        let mut trace = RouteTrace::default();
        for (i, line) in text.lines().enumerate() {
            let line = line.map_err(|e| PruneError::io(format!("line {}", i + 1), e))?;
            if !line.trim().is_empty() {
                let added = window_of(&line).and_then(|(block, rows)| trace.add(block, &rows));
                added.map_err(|why| PruneError::invalid(format!("line {}: {why}", i + 1)))?;
            }
        }
        Ok(trace)
    }

    pub fn open(path: &Path) -> Result<RouteTrace> {
        let file = std::fs::File::open(path).map_err(|e| PruneError::io(path.display(), e))?;
        RouteTrace::parse(std::io::BufReader::new(file)).map_err(|e| match e {
            PruneError::Invalid(why) => PruneError::invalid(format!("{}, {why}", path.display())),
            PruneError::Io(why) => PruneError::Io(format!("{}, {why}", path.display())),
            other => other,
        })
    }

    /// Writes what [`parse`](Self::parse) reads. Weights are written as the exact value of their FP32.
    pub fn write(&self, out: &mut impl Write) -> std::io::Result<()> {
        let mut rows = self.rows();
        for w in &self.windows {
            let (experts, weights): (Vec<Vec<usize>>, Vec<Vec<f32>>) = rows.by_ref().take(w.rows).map(|row| row.iter().copied().unzip()).unzip();
            writeln!(out, "{}", serde_json::json!({"block": w.block, "experts": experts, "weights": weights}))?;
        }
        Ok(())
    }

    /// All routes of every row, window by window.
    pub fn rows(&self) -> impl Iterator<Item = &[Route]> + '_ {
        self.routes.chunks_exact(self.top_k.max(1))
    }

    pub fn blocks(&self) -> BTreeSet<u32> {
        self.windows.iter().map(|w| w.block).collect()
    }

    pub fn describe(&self) -> String {
        let rows = self.windows.iter().map(|w| w.rows).sum::<usize>();
        format!("route trace: {} windows, {rows} rows of {} routes, {} blocks", self.windows.len(), self.top_k, self.blocks().len())
    }
}

/// One line of a trace: the block, and the routes of its rows.
fn window_of(line: &str) -> std::result::Result<(u32, Vec<Vec<Route>>), String> {
    let record: serde_json::Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let whole = |v: &serde_json::Value| v.as_u64().and_then(|n| u32::try_from(n).ok());
    let rows = |name: &str| record.get(name).and_then(|v| v.as_array()?.iter().map(|row| row.as_array()).collect::<Option<Vec<_>>>());
    let block = record.get("block").and_then(whole).ok_or("`block` is the index of a block")?;
    let (Some(experts), Some(weights)) = (rows("experts"), rows("weights")) else {
        return Err("`experts` and `weights` are a list for every row".to_string());
    };
    if experts.len() != weights.len() || experts.iter().zip(&weights).any(|(e, w)| e.len() != w.len()) {
        return Err("`experts` and `weights` differ in shape".to_string());
    }
    let route = |(e, w): (&serde_json::Value, &serde_json::Value)| Some((whole(e)? as usize, w.as_f64()? as f32));
    let row = |(e, w): (&Vec<serde_json::Value>, &Vec<serde_json::Value>)| e.iter().zip(w).map(route).collect::<Option<Vec<Route>>>();
    let rows = experts.into_iter().zip(weights).map(row).collect::<Option<Vec<_>>>();
    Ok((block, rows.ok_or("an expert is a number from 0, −1 being one that was pruned already, and a weight a number")?))
}

/// What a setting keeps of a trace. The means are over all rows, those of blocks that are not
/// pruned included, so that `mean_active` is what `router_routes_total ÷ router_rows_total` of the
/// engine's `/metrics` would be.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Score {
    pub mean_active: f64,
    /// Divergence of a row's route weights after pruning from those of all its routes, in nats:
    /// `KL(kept ‖ all) = −ln(share of the weight that is kept)`. (The other direction is infinite as
    /// soon as one route is gone.)
    pub kl: f64,
    /// The divergence that 99 of 100 rows do not exceed.
    pub kl_p99: f64,
    /// Share of a row's weight that is gone with its pruned routes.
    pub dropped: f64,
}

/// What thresholds are looked for. The cap always holds; the target is met as far as it allows.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Goal {
    /// Come down to this mean active k, with the least divergence.
    pub mean_active: Option<f64>,
    /// Never exceed this mean divergence, in nats. Without a target: the fewest routes within it.
    pub max_kl: Option<f64>,
}

/// The best threshold on the mass at one `min_k`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub thresholds: Thresholds,
    pub score: Score,
    /// False if the cap keeps it above the target, or if there is no target.
    pub on_target: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    pub goal: Goal,
    /// One for every `min_k` that can meet the goal, ascending.
    pub candidates: Vec<Candidate>,
    pub best: Candidate,
}

/// What the windows of a trace stream at one setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Reads {
    pub windows: u64,
    /// Expert records: each distinct expert of a window once.
    pub records: u64,
    /// The bytes of these records, dense and as a prune pack has them, where one was given.
    pub bytes: Option<(u64, u64)>,
}

/// Bytes that a visit of every expert streams, by block: of its dense record, and of what a prune
/// pack stores instead, with the index that a kernel needs for it.
#[derive(Debug, Clone, PartialEq)]
pub struct VisitBytes(BTreeMap<u32, (u64, Vec<u64>)>);

impl VisitBytes {
    pub fn of_pack(pack: &PackView) -> Result<VisitBytes> {
        let mut blocks = BTreeMap::new();
        for layer in pack.layers() {
            let mut visits = Vec::with_capacity(layer.entry().n_experts as usize);
            for expert in layer.experts() {
                // From the plan and not the entry: a masks-only pack has no records to be sized.
                let plan = expert?.plan()?;
                visits.push((plan.compact_layout()?.bytes + hot_index_bytes(&plan)) as u64);
            }
            blocks.insert(layer.entry().layer_id, (layer.entry().dense_record_bytes, visits));
        }
        Ok(VisitBytes(blocks))
    }

    fn of(&self, block: u32, expert: usize) -> Result<(u64, u64)> {
        let visit = self.0.get(&block).and_then(|(dense, visits)| Some((*dense, *visits.get(expert)?)));
        visit.ok_or_else(|| PruneError::invalid(format!("the trace routes to expert {expert} of block {block}, which the pack does not have")))
    }
}

/// The pruning of the router, replayed on a trace under any thresholds.
///
/// The routes are those that were recorded. An engine that prunes more computes other activations,
/// and its later routers see those: what it keeps in the end, its own metrics say.
#[derive(Debug, Clone)]
pub struct Replay<'a> {
    trace: &'a RouteTrace,
    unpruned_blocks: Vec<u32>,
    // Of every row `top_k` values, by falling weight of its routes.
    experts: Vec<usize>,
    /// The share of the row's weight before each route. 0 throughout in a block that is not pruned:
    /// every threshold then keeps all of them.
    shares: Vec<f32>,
    /// The row's divergence if this route stays and none after it.
    kl: Vec<f64>,
}

impl<'a> Replay<'a> {
    pub fn new(trace: &'a RouteTrace, unpruned_blocks: &[u32]) -> Result<Replay<'a>> {
        if trace.windows.is_empty() {
            return Err(PruneError::invalid("a route trace without a window"));
        }
        let n = trace.routes.len();
        let (mut experts, mut shares, mut kl) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let blocks = trace.windows.iter().flat_map(|w| std::iter::repeat_n(w.block, w.rows));
        for (block, row) in blocks.zip(trace.rows()) {
            let slots = by_weight(row);
            experts.extend(slots.iter().map(|&s| row[s].0));
            if unpruned_blocks.contains(&block) {
                shares.resize(shares.len() + trace.top_k, 0.0);
            } else {
                shares.extend(shares_before(row, &slots));
            }
            let total: f64 = slots.iter().map(|&s| f64::from(row[s].1)).sum();
            let mut kept = 0.0;
            kl.extend(slots.iter().map(|&s| {
                kept += f64::from(row[s].1);
                (total / kept).ln()
            }));
        }
        Ok(Replay { trace, unpruned_blocks: unpruned_blocks.to_vec(), experts, shares, kl })
    }

    /// Of every row, the routes that stay and the divergence of what they leave out.
    fn kept(&self, t: Thresholds) -> impl Iterator<Item = (usize, f64)> + '_ {
        let k = self.trace.top_k;
        self.shares.chunks_exact(k).zip(self.kl.chunks_exact(k)).map(move |(shares, kl)| {
            let n = active(shares, t);
            (n, kl[n - 1])
        })
    }

    fn n_rows(&self) -> f64 {
        (self.kl.len() / self.trace.top_k) as f64
    }

    fn mean_active(&self, t: Thresholds) -> f64 {
        self.kept(t).map(|(n, _)| n).sum::<usize>() as f64 / self.n_rows()
    }

    fn mean_kl(&self, t: Thresholds) -> f64 {
        self.kept(t).map(|(_, kl)| kl).sum::<f64>() / self.n_rows()
    }

    pub fn score(&self, t: Thresholds) -> Score {
        let mut kl: Vec<f64> = self.kept(t).map(|(_, kl)| kl).collect();
        let dropped = kl.iter().map(|kl| -(-kl).exp_m1()).sum::<f64>() / self.n_rows();
        kl.sort_unstable_by(f64::total_cmp);
        Score { mean_active: self.mean_active(t), kl: self.mean_kl(t), kl_p99: kl[(99 * kl.len()).div_ceil(100) - 1], dropped }
    }

    /// The most of `masses` that is on the target or, if the cap asks for more, the least that is
    /// within the cap. `None` if there is neither.
    fn best_at(&self, min_k: usize, masses: &[f32], goal: &Goal) -> Option<Candidate> {
        let at = |cum_mass: f32| Thresholds { min_k, cum_mass };
        // More mass keeps more routes and diverges less. So those on the target are the first ones,
        // and those within the cap the last ones.
        let few_enough = goal.mean_active.map_or(0, |k| masses.partition_point(|&m| self.mean_active(at(m)) <= k));
        let over_cap = goal.max_kl.map_or(0, |cap| masses.partition_point(|&m| self.mean_kl(at(m)) > cap));
        let on_target = few_enough > over_cap;
        if !on_target && goal.max_kl.is_none() {
            return None;
        }
        let thresholds = at(*masses.get(if on_target { few_enough - 1 } else { over_cap })?);
        Some(Candidate { thresholds, score: self.score(thresholds), on_target })
    }

    /// The thresholds for `goal`.
    pub fn calibrate(&self, goal: Goal) -> Result<Calibration> {
        if goal.max_kl.is_some_and(|cap| cap.is_nan() || cap < 0.0) {
            return Err(PruneError::invalid("a divergence is 0 nats or more"));
        }
        let masses: Vec<f32> = (1..=MASS_STEPS).map(|i| f32::from(i) / f32::from(MASS_STEPS)).collect();
        let candidates: Vec<Candidate> = (1..=self.trace.top_k).filter_map(|min_k| self.best_at(min_k, &masses, &goal)).collect();
        // On the target the least divergence counts, and short of it the fewest routes. Of settings
        // that keep the same routes of this trace the largest `min_k` is taken: it promises more of
        // rows that the trace does not have.
        let rank = |c: &Candidate| if c.on_target { (0, c.score.kl, c.score.mean_active) } else { (1, c.score.mean_active, c.score.kl) };
        let best = candidates.iter().rev().min_by(|a, b| rank(a).partial_cmp(&rank(b)).unwrap_or(Ordering::Equal)).copied();
        let least = Thresholds { min_k: 1, cum_mass: f32::MIN_POSITIVE };
        // A target that no thresholds meet is out of reach with any cap and with none. A cap would give it a setting
        // all the same, the nearest that it allows, and the report would say that the cap is what keeps the target away.
        let fewest = self.mean_active(Thresholds { min_k: 1, cum_mass: masses[0] });
        let best = best.filter(|_| goal.mean_active.is_none_or(|k| fewest <= k));
        let best = best.ok_or_else(|| match goal.mean_active {
            Some(k) => PruneError::invalid(format!(
                "no thresholds keep {k} routes a row or fewer: this trace has {:.3} with one in every row that is pruned",
                self.mean_active(least)
            )),
            None => PruneError::invalid("a goal is a mean active k, a divergence or both"),
        })?;
        Ok(Calibration { goal, candidates, best })
    }

    /// What the windows stream under `t`, and with `pack` in how many bytes.
    pub fn reads(&self, t: Thresholds, pack: Option<&VisitBytes>) -> Result<Reads> {
        let k = self.trace.top_k;
        let mut rows = self.experts.chunks_exact(k).zip(self.shares.chunks_exact(k));
        let mut sum = Reads { bytes: pack.map(|_| (0, 0)), ..Reads::default() };
        let mut read: Vec<usize> = Vec::new();
        for w in &self.trace.windows {
            read.clear();
            rows.by_ref().take(w.rows).for_each(|(experts, shares)| read.extend(&experts[..active(shares, t)]));
            read.sort_unstable();
            read.dedup();
            sum.windows += 1;
            sum.records += read.len() as u64;
            if let (Some(pack), Some(bytes)) = (pack, &mut sum.bytes) {
                for &expert in &read {
                    let (dense, stored) = pack.of(w.block, expert)?;
                    *bytes = (bytes.0 + dense, bytes.1 + stored);
                }
            }
        }
        Ok(sum)
    }

    /// `t` beside the engine's default.
    pub fn compare(&self, t: Thresholds, pack: Option<&VisitBytes>) -> Result<Comparison> {
        let outcome = |thresholds: Thresholds| Ok(Outcome { thresholds, score: self.score(thresholds), reads: self.reads(thresholds, pack)? });
        Ok(Comparison {
            blocks: self.trace.blocks().len(),
            top_k: self.trace.top_k,
            unpruned_blocks: self.unpruned_blocks.clone(),
            default: outcome(Thresholds::DEFAULT)?,
            setting: outcome(t)?,
        })
    }
}

/// One setting on one trace.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    pub thresholds: Thresholds,
    pub score: Score,
    pub reads: Reads,
}

/// A setting beside the engine's default, on the same trace.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    pub blocks: usize,
    pub top_k: usize,
    pub unpruned_blocks: Vec<u32>,
    pub default: Outcome,
    pub setting: Outcome,
}

impl Calibration {
    /// True if there was a target and the cap on the divergence keeps the best setting above it.
    pub fn misses_target(&self) -> bool {
        self.goal.mean_active.is_some() && !self.best.on_target
    }

    pub fn to_markdown(&self) -> String {
        let target = self.goal.mean_active.map(|k| format!("a mean active k of {k} or less"));
        let cap = self.goal.max_kl.map(|kl| format!("a mean KL of {kl} nats or less"));
        let goal: Vec<String> = [target, cap].into_iter().flatten().collect();
        let mut s = format!("goal: {}. The best threshold on the mass at every `min_k`:\n\n", goal.join(" and "));
        s += "| `--router-min-k` | `--router-cum-mass` | mean active k | mean KL | KL, 99th percentile | weight dropped | |\n|---:|---:|---:|---:|---:|---:|---|\n";
        for c in &self.candidates {
            s += &format!(
                "| {} | {} | {:.3} | {:.4} | {:.4} | {:.2}% | {} |\n",
                c.thresholds.min_k,
                c.thresholds.cum_mass,
                c.score.mean_active,
                c.score.kl,
                c.score.kl_p99,
                100.0 * c.score.dropped,
                if *c == self.best { "calibrated" } else { "" }
            );
        }
        if self.misses_target() {
            s += "\nThe cap on the KL keeps the target out of reach: this is as near as it allows.\n";
        }
        s
    }

    pub fn to_json(&self) -> serde_json::Value {
        let candidate = |c: &Candidate| {
            let mut v = setting_json(c.thresholds, &c.score);
            v["on_target"] = c.on_target.into();
            v
        };
        serde_json::json!({
            "goal": {"mean_active": self.goal.mean_active, "max_kl": self.goal.max_kl},
            "candidates": self.candidates.iter().map(candidate).collect::<Vec<_>>(),
            "best": candidate(&self.best),
            "misses_target": self.misses_target(),
        })
    }
}

fn setting_json(t: Thresholds, score: &Score) -> serde_json::Value {
    // The decimal that the flag takes, and not the longer value of its FP32.
    let cum_mass: f64 = t.cum_mass.to_string().parse().expect("a float prints as a number");
    serde_json::json!({
        "min_k": t.min_k,
        "cum_mass": cum_mass,
        "lossy": t.is_lossy(),
        "mean_active": score.mean_active,
        "kl_nats": score.kl,
        "kl_p99_nats": score.kl_p99,
        "weight_dropped": score.dropped,
    })
}

impl Comparison {
    /// The setting as flags of `sparkplug serve`, `run` and `bench`. (They cannot say that no block is
    /// exempt: without the last one the engine exempts block 27.)
    pub fn flags(&self) -> String {
        let t = self.setting.thresholds;
        let blocks: Vec<String> = self.unpruned_blocks.iter().map(u32::to_string).collect();
        let exempt = if blocks.is_empty() { String::new() } else { format!(" --router-unpruned-blocks {}", blocks.join(",")) };
        format!("--router-min-k {} --router-cum-mass {}{exempt}", t.min_k, t.cum_mass)
    }

    /// The step of `model` at the default's mean active k and at the setting's, if the trace has the
    /// routers that the model has. (The drafter's router is never pruned, so its routes are top-k.)
    pub fn steps(&self, model: &StepModel) -> Option<(StepModel, StepModel)> {
        let same = self.blocks == model.routed_layers && self.top_k as f64 == model.drafter_routes;
        same.then(|| (model.with_mean_active(self.default.score.mean_active), model.with_mean_active(self.setting.score.mean_active)))
    }

    /// Every compared quantity by name, at the default and at the setting, and its decimals.
    fn quantities(&self) -> Vec<(&'static str, f64, f64, usize)> {
        let of = |name, f: &dyn Fn(&Outcome) -> f64, decimals| (name, f(&self.default), f(&self.setting), decimals);
        let mut all = vec![
            of("mean active k", &|o| o.score.mean_active, 3),
            of("mean KL, nats", &|o| o.score.kl, 4),
            of("KL, 99th percentile, nats", &|o| o.score.kl_p99, 4),
            of("weight dropped, %", &|o| 100.0 * o.score.dropped, 2),
            of("expert records a window reads", &|o| o.reads.records as f64 / o.reads.windows as f64, 2),
        ];
        if self.setting.reads.bytes.is_some() {
            let mb = |o: &Outcome, pick: fn((u64, u64)) -> u64| pick(o.reads.bytes.unwrap_or_default()) as f64 / o.reads.windows as f64 / 1e6;
            all.push(of("MB a window reads, dense records", &|o| mb(o, |b| b.0), 3));
            all.push(of("MB a window reads, prune pack", &|o| mb(o, |b| b.1), 3));
        }
        all
    }

    pub fn to_markdown(&self, model: &StepModel) -> String {
        let (default, setting) = (self.default.thresholds, self.setting.thresholds);
        let mut s =
            format!("| | default, {} and {} | {} and {} | change |\n|---|---:|---:|---:|\n", default.min_k, default.cum_mass, setting.min_k, setting.cum_mass);
        for (name, before, after, decimals) in self.quantities() {
            let change = if before > 0.0 { format!("{:+.1}%", 100.0 * (after / before - 1.0)) } else { "n/a".to_string() };
            s += &format!("| {name} | {before:.decimals$} | {after:.decimals$} | {change} |\n");
        }
        s += &format!("\nflags: `{}`{}\n", self.flags(), if setting.is_lossy() { " (`lossy`)" } else { "" });
        s += "\nThe KL is that of a row's route weights after pruning from those of all its routes: −ln of the share of the weight that stays. It ranks settings and passes no gate; ADR-012 has those for a lever that changes tokens (G-Q4, G-Q5, G-A2, G-Q2).\n";
        let Some((before, after)) = self.steps(model) else {
            s += &format!(
                "\nThe trace has {} blocks and {} routes a row, and the step model {} and {:.0}: no throughput is projected.\n",
                self.blocks, self.top_k, model.routed_layers, model.drafter_routes
            );
            return s;
        };
        s += &format!(
            "\nGB10 projection, c1, K = {:.0}: at {:.2} → {:.2} routes a row the occupancy model has {:.1} → {:.1} routed-expert records a step, {:.1} → {:.1} MB `[ESTIMATE]`\n\n",
            model.draft_tokens,
            before.mean_active,
            after.mean_active,
            before.routed_records(),
            after.routed_records(),
            before.routed_bytes / 1e6,
            after.routed_bytes / 1e6
        );
        s + &rows_markdown(model, &bandwidth_rows(model, before.step_bytes, after.step_bytes))
    }

    pub fn to_json(&self, model: &StepModel) -> serde_json::Value {
        let outcome = |o: &Outcome| {
            let mut v = setting_json(o.thresholds, &o.score);
            v["windows"] = o.reads.windows.into();
            v["records_read"] = o.reads.records.into();
            v["dense_bytes_read"] = o.reads.bytes.map(|b| b.0).into();
            v["pack_bytes_read"] = o.reads.bytes.map(|b| b.1).into();
            v
        };
        serde_json::json!({
            "blocks": self.blocks,
            "top_k": self.top_k,
            "unpruned_blocks": self.unpruned_blocks,
            "default": outcome(&self.default),
            "setting": outcome(&self.setting),
            "flags": self.flags(),
            "estimate_step_bytes": self.steps(model).map(|(before, after)| [before.step_bytes, after.step_bytes]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{route_trace, Rng};

    fn t(min_k: usize, cum_mass: f32) -> Thresholds {
        Thresholds::new(min_k, cum_mass).unwrap()
    }

    fn goal(mean_active: impl Into<Option<f64>>, max_kl: impl Into<Option<f64>>) -> Goal {
        Goal { mean_active: mean_active.into(), max_kl: max_kl.into() }
    }

    /// One window of one row in block 3.
    fn one_row(row: &[Route]) -> RouteTrace {
        let mut trace = RouteTrace::default();
        trace.push(3, &[row.to_vec()]).unwrap();
        trace
    }

    /// Weights whose shares are exact in FP32: 1, ½, ¼ and ¼ of 2, in no order.
    const ROW: [Route; 4] = [(7, 0.5), (2, 1.0), (9, 0.25), (4, 0.25)];

    #[test]
    fn a_worked_row_keeps_its_heaviest_routes() {
        let stay = |t| kept_routes(&ROW, t, 3.0).iter().map(|r| r.0).collect::<Vec<_>>();
        // By weight: experts 2, 7, 4 and 9, with 0, ½, ¾ and ⅞ of the weight before them.
        assert_eq!(stay(t(1, 0.5)), [2], "a route stays while less than the threshold is before it");
        assert_eq!(stay(t(1, 0.51)), [7, 2], "in the order in which they were chosen");
        assert_eq!(stay(t(3, 0.1)), [7, 2, 4], "of equal weights the lower expert is first");
        assert_eq!((stay(t(1, 1.0)).len(), stay(t(9, 0.1)).len()), (4, 4), "no row has more than all its routes");
        assert_eq!(kept_routes(&ROW, t(2, 0.1), 3.0), [(7, 1.0), (2, 2.0)], "rescaled to sum up to 3");

        let trace = one_row(&ROW);
        let score = Replay::new(&trace, &[]).unwrap().score(t(2, 0.1));
        assert_eq!((score.mean_active, score.kl, score.kl_p99), (2.0, (2.0f64 / 1.5).ln(), score.kl));
        assert!((score.dropped - 0.25).abs() < 1e-15);
    }

    /// Mean active k, and the KL of every row, as they are defined: from the routes that K05 hands on.
    fn by_definition(trace: &RouteTrace, unpruned: u32, t: Thresholds) -> (f64, Vec<f64>) {
        let sum = |row: &[Route]| row.iter().map(|r| f64::from(r.1)).sum::<f64>();
        let blocks = trace.windows.iter().flat_map(|w| std::iter::repeat_n(w.block, w.rows));
        let (mut routes, mut kl) = (0, Vec::new());
        for (block, row) in blocks.zip(trace.rows()) {
            let kept = if block == unpruned { row.to_vec() } else { kept_routes(row, t, 3.16) };
            let shares = |r: &Route| (f64::from(r.1) / sum(&kept), f64::from(row.iter().find(|all| all.0 == r.0).unwrap().1) / sum(row));
            kl.push(kept.iter().map(shares).map(|(q, p)| q * (q / p).ln()).sum());
            routes += kept.len();
        }
        (routes as f64 / kl.len() as f64, kl)
    }

    #[test]
    fn a_replay_scores_what_the_definitions_say() {
        let trace = route_trace(&[3, 27, 9], 20, 3, 64, 10, 5).unwrap();
        let replay = Replay::new(&trace, &[27]).unwrap();
        let mut rng = Rng::new(6);
        let some = (0..40).map(|_| t(1 + rng.below(10), 0.05 + 0.95 * rng.uniform())).collect::<Vec<_>>();
        for t in some.into_iter().chain([Thresholds::DEFAULT, t(1, 1.0), t(10, 0.1)]) {
            let (score, (mean_active, kl)) = (replay.score(t), by_definition(&trace, 27, t));
            assert_eq!(score.mean_active, mean_active, "{t:?}");
            assert!((score.kl - kl.iter().sum::<f64>() / kl.len() as f64).abs() < 1e-6, "{t:?}: {score:?}");
            let share_of_rows = |most: f64| kl.iter().filter(|kl| **kl <= most).count() as f64 / kl.len() as f64;
            assert!(share_of_rows(score.kl_p99 + 1e-6) >= 0.99 && share_of_rows(score.kl_p99 - 1e-6) < 0.99, "{t:?}: {score:?}");
            assert!(score.dropped <= score.kl, "1 − s ≤ −ln s");
        }
        // Block 27 is a third of the rows and keeps its ten routes whatever the thresholds are.
        assert!((replay.score(t(1, 1e-6)).mean_active - 4.0).abs() < 1e-12);
        assert_eq!(replay.score(t(10, 0.1)).kl, 0.0, "with every route kept nothing diverges");
    }

    #[test]
    fn calibration_finds_the_best_of_all_thresholds() {
        let (mut met, mut missed) = (0, 0);
        for seed in 0..12 {
            let trace = route_trace(&[3, 27, 5], 4, 3, 24, 6, seed).unwrap();
            let replay = Replay::new(&trace, &[27]).unwrap();
            // Mean active k and mean KL of every pair there is.
            let pairs = (1..=6).flat_map(|min_k| (1..=10_000).map(move |i| t(min_k, format!("{}", f64::from(i) / 1e4).parse().unwrap())));
            let all: Vec<(f64, f64)> = pairs.map(|t| (replay.mean_active(t), replay.mean_kl(t))).collect();
            let fewest = |cap: f64| all.iter().filter(|s| s.1 <= cap).map(|s| s.0).fold(f64::INFINITY, f64::min);
            let closest = |k: f64| all.iter().filter(|s| s.0 <= k).map(|s| s.1).fold(f64::INFINITY, f64::min);
            for target in [2.7, 3.0, 3.7, 4.4, 5.2, 6.0] {
                let found = replay.calibrate(goal(target, None)).unwrap();
                assert!(found.best.on_target && found.best.score.mean_active <= target && found.candidates.contains(&found.best));
                assert_eq!(found.best.score.kl, closest(target), "seed {seed}, {target} routes");
                assert!(found.candidates.iter().all(|c| c.score == replay.score(c.thresholds) && c.score.mean_active <= target));
            }
            for cap in [0.0, 0.03, 0.1, 0.2, 0.4, 2.0] {
                let found = replay.calibrate(goal(None, cap)).unwrap();
                assert_eq!((found.best.score.mean_active, found.misses_target()), (fewest(cap), false), "seed {seed}, {cap} nats");
                assert!(found.candidates.iter().all(|c| c.score.kl <= cap));
                for target in [3.0, 4.4, 5.2] {
                    let found = replay.calibrate(goal(target, cap)).unwrap();
                    let within = closest(target) <= cap;
                    assert_eq!((found.best.on_target, found.misses_target()), (within, !within));
                    if within {
                        assert_eq!(found.best.score.kl, closest(target), "the cap changes nothing where the target is within it");
                        met += 1;
                    } else {
                        assert_eq!(found.best.score.mean_active, fewest(cap), "as near to the target as the cap allows");
                        missed += 1;
                    }
                }
            }
        }
        assert!(met > 30 && missed > 30, "both ways out were taken: {met} and {missed}");
    }

    #[test]
    fn what_keeps_fewer_routes_than_the_default_is_lossy() {
        let trace = route_trace(&[3, 4], 30, 3, 92, 10, 8).unwrap();
        let replay = Replay::new(&trace, &[]).unwrap();
        let default = replay.score(Thresholds::DEFAULT);
        assert!(!Thresholds::DEFAULT.is_lossy() && !t(8, 0.95).is_lossy() && t(5, 0.95).is_lossy() && t(6, 0.89).is_lossy());
        for target in [default.mean_active - 0.05, 7.5, 7.0, 6.0, 3.0] {
            let found = replay.calibrate(goal(target, None)).unwrap();
            assert!(found.candidates.iter().all(|c| c.thresholds.is_lossy()), "{target}: {:?}", found.candidates);
        }
        // At the default's own routes the best pair is at least as close as the default.
        assert!(replay.calibrate(goal(default.mean_active, None)).unwrap().best.score.kl <= default.kl);
    }

    #[test]
    fn of_settings_that_keep_the_same_routes_the_largest_min_k_is_taken() {
        let trace = one_row(&[(1, 0.5), (2, 0.5), (3, 0.5), (4, 0.5)]);
        let found = Replay::new(&trace, &[]).unwrap().calibrate(goal(3.0, None)).unwrap();
        assert_eq!(
            found.candidates.iter().map(|c| (c.thresholds, c.score.mean_active)).collect::<Vec<_>>(),
            [(t(1, 0.75), 3.0), (t(2, 0.75), 3.0), (t(3, 0.75), 3.0)]
        );
        assert_eq!(found.best.thresholds, t(3, 0.75));
    }

    #[test]
    fn a_goal_that_cannot_be_met_is_an_error() {
        let trace = route_trace(&[3, 27], 4, 3, 24, 6, 1).unwrap();
        let replay = Replay::new(&trace, &[27]).unwrap();
        let why = |g| replay.calibrate(g).unwrap_err().to_string();
        assert!(why(goal(3.4, None)).contains("this trace has 3.500 with one in every row that is pruned"), "{}", why(goal(3.4, None)));
        assert!(why(goal(f64::NAN, None)).contains("no thresholds"));
        assert!(why(goal(None, f64::NAN)).contains("0 nats or more") && why(goal(5.0, -0.1)).contains("0 nats or more"));
        assert!(why(goal(None, None)).contains("a goal is"));
        assert!(Replay::new(&RouteTrace::default(), &[]).is_err());
        for (min_k, cum_mass) in [(0, 0.9), (6, 0.0), (6, -0.5), (6, 1.5), (6, f32::NAN)] {
            assert!(Thresholds::new(min_k, cum_mass).is_err(), "{min_k} and {cum_mass}");
        }
    }

    #[test]
    fn a_calibrated_threshold_is_a_short_flag() {
        let trace = route_trace(&[3, 4], 60, 3, 92, 10, 11).unwrap();
        let replay = Replay::new(&trace, &[]).unwrap();
        for target in [2.0, 5.5, 7.0, 7.77, 9.2] {
            for c in replay.calibrate(goal(target, None)).unwrap().candidates {
                let flag = c.thresholds.cum_mass.to_string();
                assert!(flag.len() <= "0.1234".len(), "{flag}");
                assert_eq!(Thresholds::parse(&format!("{}:{flag}", c.thresholds.min_k)).unwrap(), c.thresholds, "the engine reads the same number");
            }
        }
        assert_eq!(Thresholds::parse("4:0.812").unwrap(), t(4, 0.812));
        for bad in ["6", "6:", ":0.9", "6:0.9:1", "six:0.9", "0:0.9", "6:1.01", "-1:0.9", "6:nan"] {
            assert!(Thresholds::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_window_reads_an_expert_once() {
        let mut trace = RouteTrace::default();
        trace.push(3, &[vec![(1, 0.75), (2, 0.25)], vec![(2, 0.75), (1, 0.25)]]).unwrap();
        trace.push(4, &[vec![(1, 0.75), (3, 0.25)], vec![(1, 0.75), (2, 0.25)]]).unwrap();
        let replay = Replay::new(&trace, &[]).unwrap();
        let pack = VisitBytes([(3, (100, vec![100, 60, 80])), (4, (100, vec![100, 90, 100, 10]))].into());
        // One route a row: experts 1 and 2 of block 3, expert 1 of block 4 for both rows.
        let one = replay.reads(t(1, 0.5), Some(&pack)).unwrap();
        assert_eq!(one, Reads { windows: 2, records: 3, bytes: Some((300, 60 + 80 + 90)) });
        let all = replay.reads(t(2, 0.5), Some(&pack)).unwrap();
        assert_eq!(all, Reads { windows: 2, records: 5, bytes: Some((500, 60 + 80 + 90 + 100 + 10)) });
        assert_eq!(replay.reads(t(2, 0.5), None).unwrap(), Reads { bytes: None, ..all });
        // An expert or a block that the pack does not have is an error, not a guess.
        let short = VisitBytes([(3, (100, vec![100, 60, 80])), (4, (100, vec![100, 90, 100]))].into());
        assert!(replay.reads(t(2, 0.5), Some(&short)).unwrap_err().to_string().contains("expert 3 of block 4"));
        assert!(replay.reads(t(1, 0.5), Some(&short)).is_ok());
        assert!(replay.reads(t(1, 0.5), Some(&VisitBytes(BTreeMap::new()))).is_err());
    }

    #[test]
    fn a_trace_reads_back_what_was_written() {
        let trace = route_trace(&[3, 27], 5, 3, 40, 10, 2).unwrap();
        let mut text = Vec::new();
        trace.write(&mut text).unwrap();
        let read = RouteTrace::parse(&text[..]).unwrap();
        assert_eq!(read, trace);
        assert!(read.routes.iter().zip(&trace.routes).all(|(a, b)| a.1.to_bits() == b.1.to_bits()));
        assert_eq!(trace.describe(), "route trace: 10 windows, 30 rows of 10 routes, 2 blocks");
        assert_eq!(trace, route_trace(&[3, 27], 5, 3, 40, 10, 2).unwrap());
        assert_ne!(trace, route_trace(&[3, 27], 5, 3, 40, 10, 3).unwrap());
        // Windows may have different sizes, and records members that this reader does not know.
        let text = "{\"block\": 3, \"experts\": [[1, 2]], \"weights\": [[0.5, 1]], \"step\": 7}\n\n{\"weights\": [[1, 0], [0.5, 0.5]], \"experts\": [[2, 1], [5, 6]], \"block\": 4}\n";
        let mixed = RouteTrace::parse(text.as_bytes()).unwrap();
        assert_eq!(mixed.windows, [Window { block: 3, rows: 1 }, Window { block: 4, rows: 2 }]);
        assert_eq!(mixed.rows().last().unwrap(), [(5, 0.5), (6, 0.5)]);
    }

    #[test]
    fn a_record_that_is_no_window_is_refused_by_its_line() {
        let good = r#"{"block": 3, "experts": [[1, 2]], "weights": [[0.5, 1]]}"#;
        for (bad, why) in [
            (r#"{"block": 3, "experts": [[1, 2]], "weights""#, "EOF"),
            (r#"[3]"#, "`block`"),
            (r#"{"experts": [[1, 2]], "weights": [[0.5, 1]]}"#, "`block`"),
            (r#"{"block": -3, "experts": [[1, 2]], "weights": [[0.5, 1]]}"#, "`block`"),
            (r#"{"block": 3, "chain": [[1, 2]]}"#, "a list for every row"),
            (r#"{"block": 3, "experts": [1, 2], "weights": [0.5, 1]}"#, "a list for every row"),
            (r#"{"block": 3, "experts": [[1, 2]], "weights": [[0.5]]}"#, "differ in shape"),
            (r#"{"block": 3, "experts": [[1, 2]], "weights": [[0.5, 1], [0.5, 1]]}"#, "differ in shape"),
            (r#"{"block": 3, "experts": [[1, -1]], "weights": [[0.5, 0]]}"#, "pruned already"),
            (r#"{"block": 3, "experts": [[1, 2]], "weights": [[0.5, null]]}"#, "a weight a number"),
            (r#"{"block": 3, "experts": [[1]], "weights": [[0.5]]}"#, "a row of 1 routes among rows of 2"),
            (r#"{"block": 3, "experts": [], "weights": []}"#, "a window has rows"),
            (r#"{"block": 3, "experts": [[1, 1]], "weights": [[0.5, 1]]}"#, "expert 1 twice"),
            (r#"{"block": 3, "experts": [[1, 2]], "weights": [[0.5, -1]]}"#, "not negative"),
            (r#"{"block": 3, "experts": [[1, 2]], "weights": [[0, 0]]}"#, "not all of a row are 0"),
            (r#"{"block": 3, "experts": [[1, 2]], "weights": [[1, 1e39]]}"#, "finite"),
        ] {
            let e = RouteTrace::parse(format!("{good}\n{bad}\n").as_bytes()).unwrap_err().to_string();
            assert!(e.starts_with("invalid: line 2: ") && e.contains(why), "{bad}: {e}");
        }
        assert!(RouteTrace::default().push(3, &[vec![]]).is_err());
    }

    #[test]
    fn a_step_is_projected_for_the_routers_of_the_model_only() {
        let model = StepModel::C1_K2;
        let blocks: Vec<u32> = (0..28).collect();
        let trace = route_trace(&blocks, 6, 3, 92, 10, 4).unwrap();
        let replay = Replay::new(&trace, &[27]).unwrap();
        let best = replay.calibrate(goal(L6_MEAN_ACTIVE, None)).unwrap().best;
        let c = replay.compare(best.thresholds, None).unwrap();
        let (before, after) = c.steps(&model).unwrap();
        assert_eq!((before.mean_active, after.mean_active), (replay.score(Thresholds::DEFAULT).mean_active, best.score.mean_active));
        assert!(after.step_bytes < before.step_bytes);
        let text = c.to_markdown(&model);
        assert!(
            text.contains("[ESTIMATE]") && text.contains("tok/s before") && text.contains("(`lossy`)") && text.contains("--router-unpruned-blocks 27`"),
            "{text}"
        );
        for (blocks, top_k) in [(27, 10), (28, 8)] {
            let trace = route_trace(&(0..blocks).collect::<Vec<_>>(), 2, 3, 92, top_k, 4).unwrap();
            let c = Replay::new(&trace, &[]).unwrap().compare(t(4, 0.7), None).unwrap();
            let text = c.to_markdown(&model);
            assert!(c.steps(&model).is_none() && text.contains("no throughput is projected") && !text.contains("tok/s"), "{text}");
            assert!(c.to_json(&model)["estimate_step_bytes"].is_null() && !c.flags().contains("unpruned"));
        }
    }
}

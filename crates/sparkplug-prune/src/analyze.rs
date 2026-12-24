//! The dead-unit analyzer: which hidden units of which experts are dead, how they cluster, and
//! how many bytes each payload kind stops storing for them.
//!
//! A unit is **dead** when its `down_proj` column is exactly zero as stored (or, with an
//! epsilon, when no weight of the column exceeds it). Whatever `up_proj` and `gate_proj`
//! compute for that unit is multiplied by zero, so the unit can go without changing an output.
//! (That takes a finite activation. Only a gated expert can lack one, if a row of the unit holds Inf
//! or NaN: the census goes by the column alone and counts such a unit, and the repacker keeps it.)
//! All-zero `up_proj` / `gate_proj` rows are counted too, as a statistic only: a zero row makes
//! the activation zero for the clamped-ReLU² experts, but that is a property of an activation
//! function, not of the stored bytes, and this crate does not prune on it.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use crate::bits::LiveMask;
use crate::codec::{scan_record_columns, scan_record_rows};
use crate::error::{PruneError, Result};
use crate::payload::{up, FfnGeom, PayloadKind, RecordLayout};
use crate::plan::{epsilon_mask, lossless_mask};
use crate::policy::{Granularity, Policy};
use crate::source::{sample_ids, select, ExpertSource, Parts, SourceLayer};

#[derive(Debug, Clone, PartialEq)]
pub struct AnalyzeOptions {
    /// `None`: exact zero. `Some(ε)`: a column is dead when no weight exceeds `ε` in magnitude,
    /// which is lossy for `ε > 0`.
    pub epsilon: Option<f32>,
    /// Also read `up_proj` / `gate_proj` and count their all-zero rows. Doubles the I/O.
    pub companions: bool,
    /// Experts read per layer, evenly spaced ([`sample_ids`]); `None` reads all of them.
    pub per_layer: Option<u32>,
    /// Only the layers with these ids.
    pub layers: Option<Vec<u32>>,
    pub threads: usize,
    /// Payload kinds to price the masks in, besides each layer's own kind.
    pub targets: Vec<PayloadKind>,
    /// Keep every analysed expert's mask in the report.
    pub keep_masks: bool,
}

impl Default for AnalyzeOptions {
    fn default() -> AnalyzeOptions {
        AnalyzeOptions { epsilon: None, companions: false, per_layer: None, layers: None, threads: 4, targets: Vec::new(), keep_masks: false }
    }
}

/// Sums over experts of what a policy removes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Tally {
    /// Experts counted.
    pub experts: u64,
    /// Experts the policy prunes; the others stay dense.
    pub pruned: u64,
    /// `up_proj` rows removed.
    pub rows: u64,
    /// `down_proj` columns removed.
    pub cols: u64,
    /// Bytes the compact records are smaller than the dense ones.
    pub record_bytes_saved: u64,
    /// Bytes of mask and index table a kernel reads per visit, summed over the experts.
    pub index_bytes: u64,
}

impl Tally {
    /// Bytes one visit of each expert stops streaming, summed.
    pub fn net_bytes(&self) -> u64 {
        self.record_bytes_saved - self.index_bytes
    }

    pub fn add(&mut self, o: &Tally) {
        self.experts += o.experts;
        self.pruned += o.pruned;
        self.rows += o.rows;
        self.cols += o.cols;
        self.record_bytes_saved += o.record_bytes_saved;
        self.index_bytes += o.index_bytes;
    }
}

/// What the dead units of one expert are worth in one payload kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetSaving {
    pub target: PayloadKind,
    pub unit: Tally,
    pub aligned: Tally,
}

impl TargetSaving {
    pub fn tally(&self, g: Granularity) -> &Tally {
        match g {
            Granularity::Unit => &self.unit,
            Granularity::Aligned => &self.aligned,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExpertReport {
    pub expert: u32,
    /// Units whose `down_proj` column is exactly zero as stored.
    pub zero_units: u32,
    /// Units the criterion calls dead. Equal to `zero_units` for the exact criterion, except in
    /// `W25Q2`, where a unit is dead only together with its whole 64-unit block.
    pub dead_units: u32,
    /// 32-unit groups whose units are all dead.
    pub dead_groups32: u32,
    /// 64-unit blocks whose units are all dead.
    pub dead_blocks64: u32,
    /// Units whose `down_proj` column holds an Inf or NaN weight; never dead.
    pub nonfinite_units: u32,
    /// All-zero rows of `up_proj`; with `companions` only.
    pub zero_up_rows: Option<u32>,
    /// All-zero rows of `gate_proj`; with `companions`, gated experts only.
    pub zero_gate_rows: Option<u32>,
    /// Dead units whose `up_proj` row is all zero too; with `companions` only.
    pub dead_with_zero_row: Option<u32>,
    pub savings: Vec<TargetSaving>,
    pub mask: Option<LiveMask>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerReport {
    pub name: String,
    pub layer_id: u32,
    pub kind: PayloadKind,
    pub geom: FfnGeom,
    pub n_experts: u32,
    /// The analysed experts, by id.
    pub experts: Vec<ExpertReport>,
}

impl LayerReport {
    pub fn sampled(&self) -> u32 {
        self.experts.len() as u32
    }

    /// Experts of the layer per analysed expert.
    pub fn scale(&self) -> f64 {
        self.n_experts as f64 / self.sampled().max(1) as f64
    }

    pub fn units(&self) -> u64 {
        self.n_experts as u64 * self.geom.hidden as u64
    }

    pub fn sum(&self, f: impl Fn(&ExpertReport) -> u64) -> u64 {
        self.experts.iter().map(f).sum()
    }

    pub fn dead_units(&self) -> u64 {
        self.sum(|e| e.dead_units as u64)
    }

    /// Dead units scaled from the sample to the whole layer.
    pub fn dead_units_scaled(&self) -> f64 {
        self.dead_units() as f64 * self.scale()
    }

    pub fn dead_share(&self) -> f64 {
        self.dead_units() as f64 / (self.sampled().max(1) as f64 * self.geom.hidden as f64)
    }

    /// Smallest, median and largest dead count of one expert. Of an even number of experts the median is the upper
    /// of the two counts in the middle, as `tools/dead_units.py` has it: a count that an expert has, not a mean of two.
    pub fn min_median_max(&self) -> (u32, u32, u32) {
        let mut c: Vec<u32> = self.experts.iter().map(|e| e.dead_units).collect();
        c.sort_unstable();
        match c.len() {
            0 => (0, 0, 0),
            n => (c[0], c[n / 2], c[n - 1]),
        }
    }

    pub fn targets(&self) -> Vec<PayloadKind> {
        self.experts.first().map_or(Vec::new(), |e| e.savings.iter().map(|s| s.target).collect())
    }

    /// The sum over the analysed experts of what `granularity` removes in `target`.
    pub fn tally(&self, target: PayloadKind, granularity: Granularity) -> Option<Tally> {
        let mut t = Tally::default();
        for e in &self.experts {
            t.add(e.savings.iter().find(|s| s.target == target)?.tally(granularity));
        }
        Some(t)
    }

    /// Bytes of one unpruned record of `target` with this layer's geometry; `None` if it cannot hold it.
    pub fn dense_record_bytes(&self, target: PayloadKind) -> Option<u64> {
        RecordLayout::dense(target, self.geom).ok().map(|l| l.bytes as u64)
    }

    /// Mean bytes one visit of an expert of this layer stops streaming, index included: what the
    /// step model multiplies by the visits per step when experts are routed uniformly.
    pub fn mean_saved_per_visit(&self, target: PayloadKind, granularity: Granularity) -> Option<f64> {
        self.tally(target, granularity).map(|t| t.net_bytes() as f64 / t.experts.max(1) as f64)
    }

    /// ADR-012's bound for a re-encoder that permutes live units first: `up_proj` kept in whole
    /// 16-row tiles, `down_proj` in whole 64-column groups, as a share of the expert's bytes
    /// (both projections weighted equally). Not something this crate does; kept to compare
    /// against `tools/dead_units.py`.
    pub fn whole_tile_share(&self) -> f64 {
        let h = self.geom.hidden;
        let removed: usize = self.experts.iter().map(|e| (h - up(h - e.dead_units as usize, 16).min(h)) + (h - up(h - e.dead_units as usize, 64).min(h))).sum();
        removed as f64 / (2.0 * h as f64 * self.sampled().max(1) as f64)
    }

    pub fn is_drafter(&self) -> bool {
        self.name.starts_with("mtp")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelReport {
    pub source: String,
    pub source_id: [u8; 16],
    pub epsilon: Option<f32>,
    pub companions: bool,
    pub per_layer: Option<u32>,
    pub layers: Vec<LayerReport>,
    /// Bytes of expert payload read from the source.
    pub bytes_read: u64,
    pub seconds: f64,
}

/// Everything the analysis of one expert of a layer needs.
struct LayerJob<'a> {
    source: &'a dyn ExpertSource,
    index: usize,
    layer: &'a SourceLayer,
    layout: RecordLayout,
    opts: &'a AnalyzeOptions,
    targets: Vec<PayloadKind>,
}

fn analyze_expert(job: &LayerJob, expert: u32, buf: &mut Vec<u8>) -> Result<ExpertReport> {
    let (layer, layout, opts) = (job.layer, &job.layout, job.opts);
    let ctx = |e: PruneError| e.within(format!("{} expert {expert}", layer.name));
    job.source.read(job.index, expert, if opts.companions { Parts::All } else { Parts::Down }, buf).map_err(ctx)?;
    let scan = scan_record_columns(buf, layout, opts.epsilon.is_some_and(|eps| eps > 0.0)).map_err(ctx)?;
    let dead = match opts.epsilon {
        Some(eps) => epsilon_mask(layer.kind, &scan, eps)?,
        None => lossless_mask(layer.kind, &scan),
    };
    let h = layer.geom.hidden;
    let fully_dead = |width: usize| (0..h / width).filter(|&g| !dead.bits().any_in(g * width, width)).count() as u32;
    let (mut zero_up_rows, mut zero_gate_rows, mut dead_with_zero_row) = (None, None, None);
    if opts.companions {
        let rows = scan_record_rows(buf, layout).map_err(ctx)?;
        zero_up_rows = Some(rows[0].zero.count_ones() as u32);
        zero_gate_rows = rows.get(1).map(|r| r.zero.count_ones() as u32);
        dead_with_zero_row = Some(dead.iter_dead().filter(|&u| rows[0].zero.get(u)).count() as u32);
    }
    let mut savings = Vec::with_capacity(job.targets.len());
    for &target in &job.targets {
        let price = |granularity: Granularity| -> Result<Tally> {
            let d = Policy { granularity, ..Policy::default() }.decide(target, layer.geom, &dead)?;
            Ok(Tally {
                experts: 1,
                pruned: !d.plan.is_dense() as u64,
                rows: d.plan.n_dead() as u64,
                cols: (h - d.plan.n_cols()) as u64,
                record_bytes_saved: d.record_bytes_saved as u64,
                index_bytes: d.index_bytes as u64,
            })
        };
        savings.push(TargetSaving { target, unit: price(Granularity::Unit)?, aligned: price(Granularity::Aligned)? });
    }
    Ok(ExpertReport {
        expert,
        zero_units: scan.zero.count_ones() as u32,
        dead_units: dead.n_dead() as u32,
        dead_groups32: fully_dead(32),
        dead_blocks64: fully_dead(64),
        nonfinite_units: scan.nonfinite.count_ones() as u32,
        zero_up_rows,
        zero_gate_rows,
        dead_with_zero_row,
        savings,
        mask: opts.keep_masks.then_some(dead),
    })
}

/// A pool of `threads` worker threads, so that a census does not take every core of a machine
/// that is also serving.
pub fn pool(threads: usize) -> Result<rayon::ThreadPool> {
    if threads == 0 {
        return Err(PruneError::invalid("0 threads do no work"));
    }
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| PruneError::Io(format!("thread pool: {e}")))
}

/// What `work` makes of every item, in the order of the items, on the threads of `workers` with a buffer
/// for each. If it fails for several, the first of them is reported, whichever failed first: the same
/// damaged file gets the same message on every run. What comes behind a failure is not begun.
pub(crate) fn in_order<T: Sync, R: Send>(workers: &rayon::ThreadPool, items: &[T], work: impl Fn(&T, &mut Vec<u8>) -> Result<R> + Sync) -> Result<Vec<R>> {
    let failed = AtomicUsize::new(usize::MAX);
    let done: Vec<Option<Result<R>>> = workers.install(|| {
        let each = |buf: &mut Vec<u8>, (i, item): (usize, &T)| {
            let result = (i < failed.load(Ordering::Relaxed)).then(|| work(item, buf));
            if matches!(result, Some(Err(_))) {
                failed.fetch_min(i, Ordering::Relaxed);
            }
            result
        };
        items.par_iter().enumerate().map_init(Vec::new, each).collect()
    });
    done.into_iter().flatten().collect()
}

/// Analyses the experts of a source.
pub fn analyze(source: &dyn ExpertSource, opts: &AnalyzeOptions) -> Result<ModelReport> {
    if let Some(eps) = opts.epsilon {
        if !eps.is_finite() || eps < 0.0 {
            return Err(PruneError::invalid(format!("epsilon {eps} is not a finite non-negative number")));
        }
    }
    if opts.per_layer == Some(0) {
        return Err(PruneError::invalid("a census reads at least one expert per layer; with no number given it reads them all"));
    }
    let started = Instant::now();
    let selected = select("the source", source.layers().iter().enumerate(), |(_, l)| l.layer_id, opts.layers.as_deref())?;
    let workers = pool(opts.threads)?;
    let mut layers = Vec::with_capacity(selected.len());
    let mut bytes_read = 0u64;
    for (li, layer) in selected {
        // The layer's own kind first, then every other requested kind that can hold its shape.
        let mut targets = vec![layer.kind];
        for &t in &opts.targets {
            if !targets.contains(&t) && layer.geom.validate(t).is_ok() {
                targets.push(t);
            }
        }
        let ids = sample_ids(layer.n_experts, opts.per_layer);
        let job = LayerJob { source, index: li, layer, layout: layer.layout()?, opts, targets };
        let experts = in_order(&workers, &ids, |&e, buf| analyze_expert(&job, e, buf))?;
        bytes_read += ids.len() as u64 * layer.read_bytes(if opts.companions { Parts::All } else { Parts::Down })?;
        layers.push(LayerReport {
            name: layer.name.clone(),
            layer_id: layer.layer_id,
            kind: layer.kind,
            geom: layer.geom,
            n_experts: layer.n_experts,
            experts,
        });
    }
    Ok(ModelReport {
        source: source.describe(),
        source_id: source.source_id(),
        epsilon: opts.epsilon,
        companions: opts.companions,
        per_layer: opts.per_layer,
        layers,
        bytes_read,
        seconds: started.elapsed().as_secs_f64(),
    })
}

fn pct(x: f64) -> String {
    format!("{:.3}%", 100.0 * x)
}

fn thousands(v: f64) -> String {
    let s = format!("{:.0}", v.abs());
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    if v < 0.0 {
        out.insert(0, '-');
    }
    out
}

impl ModelReport {
    pub fn total_units(&self) -> u64 {
        self.layers.iter().map(|l| l.units()).sum()
    }

    pub fn dead_units_scaled(&self) -> f64 {
        self.layers.iter().map(|l| l.dead_units_scaled()).sum()
    }

    pub fn is_sampled(&self) -> bool {
        self.layers.iter().any(|l| l.sampled() < l.n_experts)
    }

    /// Every kind some layer was priced in, the layers' own kinds first.
    pub fn targets(&self) -> Vec<PayloadKind> {
        let mut out: Vec<PayloadKind> = Vec::new();
        for pass in 0..2 {
            for l in &self.layers {
                for t in l.targets() {
                    if (pass == 0) == (t == l.kind) && !out.contains(&t) {
                        out.push(t);
                    }
                }
            }
        }
        out
    }

    /// `(saved, dense)` bytes over the layers selected by `pick`, scaled to every expert, when
    /// each layer is stored in `target` — or in its own kind if `target` is `None`.
    pub fn stored_saving(&self, target: Option<PayloadKind>, granularity: Granularity, pick: impl Fn(&LayerReport) -> bool) -> (f64, f64) {
        let (mut saved, mut dense) = (0.0, 0.0);
        for l in self.layers.iter().filter(|l| pick(l)) {
            let t = target.unwrap_or(l.kind);
            if let (Some(tally), Some(bytes)) = (l.tally(t, granularity), l.dense_record_bytes(t)) {
                saved += tally.net_bytes() as f64 * l.scale();
                dense += bytes as f64 * l.n_experts as f64;
            }
        }
        (saved, dense)
    }

    /// The report as Markdown tables.
    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        let criterion = match self.epsilon {
            Some(e) => format!("epsilon: no weight of the down_proj column above {e:e} (lossy for ε > 0)"),
            None => "exact zero: every stored weight of the down_proj column is zero".to_string(),
        };
        s += &format!("source: {}\ncriterion: {criterion}\n", self.source);
        let read: u64 = self.layers.iter().map(|l| l.sampled() as u64).sum();
        let all: u64 = self.layers.iter().map(|l| l.n_experts as u64).sum();
        s += &format!(
            "experts read: {} of {}{}; {:.1} MB of payload in {:.1} s\n\n",
            thousands(read as f64),
            thousands(all as f64),
            if self.is_sampled() { " (counts below are scaled to every expert)" } else { "" },
            self.bytes_read as f64 / 1e6,
            self.seconds
        );

        s += "| layer | name | kind | experts read | dead units | share of units | min / median / max per expert | dead 32-groups | dead 64-blocks | non-finite |";
        s += if self.companions { " zero up rows | dead ∧ zero up row |\n" } else { "\n" };
        s += "|---:|---|---|---:|---:|---:|---|---:|---:|---:|";
        s += if self.companions { "---:|---:|\n" } else { "\n" };
        for l in &self.layers {
            let (lo, mid, hi) = l.min_median_max();
            let scaled = |f: &dyn Fn(&ExpertReport) -> u64| thousands(l.sum(f) as f64 * l.scale());
            s += &format!(
                "| {} | {} | {} | {} of {} | {} | {} | {lo} / {mid} / {hi} | {} | {} | {} |",
                l.layer_id,
                l.name,
                l.kind,
                l.sampled(),
                l.n_experts,
                thousands(l.dead_units_scaled()),
                pct(l.dead_share()),
                scaled(&|e| e.dead_groups32 as u64),
                scaled(&|e| e.dead_blocks64 as u64),
                scaled(&|e| e.nonfinite_units as u64),
            );
            if self.companions {
                s += &format!(" {} | {} |", scaled(&|e| e.zero_up_rows.unwrap_or(0) as u64), scaled(&|e| e.dead_with_zero_row.unwrap_or(0) as u64));
            }
            s += "\n";
        }
        let (dead, units) = (self.dead_units_scaled(), self.total_units() as f64);
        s += &format!("\ndead units: {} of {} ({})\n", thousands(dead), thousands(units), pct(dead / units.max(1.0)));
        let main: Vec<&LayerReport> = self.layers.iter().filter(|l| !l.is_drafter()).collect();
        if main.len() > 8 {
            let main_dead: f64 = main.iter().map(|l| l.dead_units_scaled()).sum();
            let first8: f64 = main[..8].iter().map(|l| l.dead_units_scaled()).sum();
            let ids: Vec<String> = main[..8].iter().map(|l| l.layer_id.to_string()).collect();
            s += &format!(
                "in the first eight routed layers (blocks {}): {} of the routed layers' dead units\n",
                ids.join(", "),
                pct(first8 / main_dead.max(1.0))
            );
        }

        for target in self.targets() {
            s += &format!("\nbytes removed if the experts are stored as `{target}`\n\n");
            s += "| layer | experts pruned (unit) | rows removed | columns removed | record bytes | net of index | experts pruned (aligned) | net (aligned) | whole tiles, live first (ADR-012) |\n";
            s += "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
            for l in &self.layers {
                let (Some(u), Some(a), Some(dense)) = (l.tally(target, Granularity::Unit), l.tally(target, Granularity::Aligned), l.dense_record_bytes(target))
                else {
                    continue;
                };
                let total = dense as f64 * l.sampled() as f64;
                s += &format!(
                    "| {} | {} of {} | {} | {} | {} | {} | {} of {} | {} | {} |\n",
                    l.layer_id,
                    u.pruned,
                    u.experts,
                    thousands(u.rows as f64 * l.scale()),
                    thousands(u.cols as f64 * l.scale()),
                    pct(u.record_bytes_saved as f64 / total),
                    pct(u.net_bytes() as f64 / total),
                    a.pruned,
                    a.experts,
                    pct(a.net_bytes() as f64 / total),
                    pct(l.whole_tile_share()),
                );
            }
            for (label, drafter) in [("routed layers", false), ("drafter", true)] {
                let (unit, dense) = self.stored_saving(Some(target), Granularity::Unit, |l| l.is_drafter() == drafter);
                let (aligned, _) = self.stored_saving(Some(target), Granularity::Aligned, |l| l.is_drafter() == drafter);
                if dense > 0.0 {
                    s += &format!(
                        "\n{label} as `{target}`: {:.1} MB of {:.1} MB stored ({}) at unit granularity; {:.1} MB ({}) aligned",
                        unit / 1e6,
                        dense / 1e6,
                        pct(unit / dense),
                        aligned / 1e6,
                        pct(aligned / dense)
                    );
                }
            }
            s += "\n";
        }
        s
    }

    /// The report as JSON, one object per analysed expert.
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::json;
        let tally = |t: &Tally| json!({"experts": t.experts, "pruned": t.pruned, "rows": t.rows, "cols": t.cols, "record_bytes_saved": t.record_bytes_saved, "index_bytes": t.index_bytes, "net_bytes": t.net_bytes()});
        let layers: Vec<serde_json::Value> = self
            .layers
            .iter()
            .map(|l| {
                let (lo, mid, hi) = l.min_median_max();
                let experts: Vec<serde_json::Value> = l
                    .experts
                    .iter()
                    .map(|e| {
                        json!({
                            "expert": e.expert,
                            "zero_units": e.zero_units,
                            "dead_units": e.dead_units,
                            "dead_groups32": e.dead_groups32,
                            "dead_blocks64": e.dead_blocks64,
                            "nonfinite_units": e.nonfinite_units,
                            "zero_up_rows": e.zero_up_rows,
                            "zero_gate_rows": e.zero_gate_rows,
                            "dead_with_zero_row": e.dead_with_zero_row,
                            "dead": e.mask.as_ref().map(|m| m.iter_dead().collect::<Vec<usize>>()),
                        })
                    })
                    .collect();
                let targets: Vec<serde_json::Value> = l
                    .targets()
                    .into_iter()
                    .filter_map(|t| {
                        Some(json!({
                            "target": t.name(),
                            "dense_record_bytes": l.dense_record_bytes(t)?,
                            "unit": tally(&l.tally(t, Granularity::Unit)?),
                            "aligned": tally(&l.tally(t, Granularity::Aligned)?),
                            "mean_saved_per_visit_unit": l.mean_saved_per_visit(t, Granularity::Unit)?,
                            "mean_saved_per_visit_aligned": l.mean_saved_per_visit(t, Granularity::Aligned)?,
                        }))
                    })
                    .collect();
                json!({
                    "layer_id": l.layer_id,
                    "name": l.name,
                    "kind": l.kind.name(),
                    "hidden": l.geom.hidden,
                    "d_in": l.geom.d_in,
                    "d_out": l.geom.d_out,
                    "gated": l.geom.gated,
                    "n_experts": l.n_experts,
                    "sampled": l.sampled(),
                    "dead_units_sampled": l.dead_units(),
                    "dead_units_scaled": l.dead_units_scaled(),
                    "dead_share": l.dead_share(),
                    "dead_per_expert_min_median_max": [lo, mid, hi],
                    "whole_tile_share": l.whole_tile_share(),
                    "targets": targets,
                    "experts": experts,
                })
            })
            .collect();
        json!({
            "source": self.source,
            "source_id": self.source_id.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "criterion": if self.epsilon.is_some() { "epsilon" } else { "exact-zero" },
            "epsilon": self.epsilon,
            "companions": self.companions,
            "per_layer": self.per_layer,
            "total_units": self.total_units(),
            "dead_units_scaled": self.dead_units_scaled(),
            "bytes_read": self.bytes_read,
            "layers": layers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{ExpertFixture, LayerFixture, Planted};
    use crate::source::{small_geom, FixtureSource};

    fn layer_of(kind: PayloadKind, planted: &[Planted]) -> LayerFixture {
        let geom = small_geom(kind, false);
        LayerFixture {
            layer_id: 3,
            kind,
            geom,
            experts: planted.iter().enumerate().map(|(i, p)| ExpertFixture::generate(kind, geom, 100 + i as u64, p)).collect(),
        }
    }

    #[test]
    fn the_analyzer_counts_what_was_planted() {
        for kind in PayloadKind::ALL {
            let fx = layer_of(kind, &[Planted::none(), Planted::mixed(), Planted { dead_blocks: vec![0, 1, 2, 3], ..Planted::default() }]);
            let src = FixtureSource::new(vec![("layers.5".into(), fx.clone())]);
            let rep = analyze(&src, &AnalyzeOptions { companions: true, keep_masks: true, ..AnalyzeOptions::default() }).unwrap();
            let l = &rep.layers[0];
            assert_eq!((l.sampled(), l.n_experts, l.scale()), (3, 3, 1.0));
            for (e, x) in l.experts.iter().enumerate() {
                assert_eq!(x.dead_units as usize, fx.experts[e].dead_units.len(), "{kind} expert {e}");
                assert_eq!(x.mask.as_ref().unwrap(), &fx.experts[e].planted_mask(), "{kind} expert {e}");
                assert_eq!(x.zero_up_rows.unwrap() as usize, fx.experts[e].zero_rows.len());
                assert_eq!(x.nonfinite_units, 0);
            }
            let mixed = &l.experts[1];
            if kind == PayloadKind::W25Q2 {
                assert_eq!((mixed.dead_units, mixed.dead_groups32, mixed.dead_blocks64, mixed.dead_with_zero_row), (64, 2, 1, Some(1)));
            } else {
                // Block 0, group 2 (units 64..96) and units 100, 101, 110; zero rows 5 and 120.
                assert_eq!((mixed.dead_units, mixed.dead_groups32, mixed.dead_blocks64, mixed.dead_with_zero_row), (99, 3, 1, Some(1)));
            }
            assert_eq!((l.experts[2].dead_units, l.experts[2].dead_blocks64), (256, 4));
            assert_eq!(l.min_median_max(), (0, mixed.dead_units, 256));
            assert_eq!(l.dead_units_scaled(), (mixed.dead_units + 256) as f64);
            assert_eq!(rep.total_units(), 768);
            assert!(!rep.is_sampled());
            // The empty expert stores nothing in its own kind; the untouched one stays dense.
            let t = l.tally(kind, Granularity::Unit).unwrap();
            let dense = l.dense_record_bytes(kind).unwrap();
            assert_eq!((t.experts, t.pruned), (3, 2), "{kind}");
            assert!(t.record_bytes_saved > dense && t.record_bytes_saved < 2 * dense, "{kind}: one record gone, one shrunk");
            assert!(l.tally(kind, Granularity::Aligned).unwrap().net_bytes() <= t.net_bytes(), "{kind}: aligned removes no more than unit");
            assert!(
                rep.to_markdown().contains("layers.5")
                    && rep.to_json()["layers"][0]["experts"][1]["dead"].as_array().unwrap().len() == mixed.dead_units as usize
            );
        }
    }

    #[test]
    fn masks_are_priced_in_other_kinds_too() {
        // An MXFP4 source priced as W25: rows go one by one, columns only as whole 64-blocks.
        // Block 0, group 2 and twenty scattered units are dead: enough scattered rows to pay for
        // the index in this small geometry.
        let fx = layer_of(PayloadKind::Mxfp4, &[Planted { dead_blocks: vec![0], dead_groups: vec![2], dead_units: (100..120).collect(), zero_rows: vec![] }]);
        let src = FixtureSource::new(vec![("layers.5".into(), fx)]);
        let rep =
            analyze(&src, &AnalyzeOptions { targets: vec![PayloadKind::W25Q2, PayloadKind::Mxfp4, PayloadKind::Int4G32T16], ..AnalyzeOptions::default() })
                .unwrap();
        let l = &rep.layers[0];
        assert_eq!(l.targets(), vec![PayloadKind::Mxfp4, PayloadKind::W25Q2, PayloadKind::Int4G32T16]);
        assert_eq!(rep.targets(), l.targets());
        let own = l.tally(PayloadKind::Mxfp4, Granularity::Unit).unwrap();
        assert_eq!((own.rows, own.cols), (116, 116), "MXFP4 loses the row and the column of every dead unit");
        let int4 = l.tally(PayloadKind::Int4G32T16, Granularity::Unit).unwrap();
        assert_eq!((int4.rows, int4.cols), (116, 96), "INT4 columns go in whole groups: block 0 and group 2");
        let w25 = l.tally(PayloadKind::W25Q2, Granularity::Unit).unwrap();
        assert_eq!((w25.rows, w25.cols), (116, 64), "only block 0 is a whole W25 group");
        let aligned = l.tally(PayloadKind::W25Q2, Granularity::Aligned).unwrap();
        assert_eq!((aligned.rows, aligned.cols, aligned.index_bytes), (64, 64, 0));
        assert!(w25.index_bytes > 0, "rows and columns differ: mask and index table are read per visit");
        assert_eq!(l.mean_saved_per_visit(PayloadKind::W25Q2, Granularity::Unit).unwrap(), w25.net_bytes() as f64);
        assert!(l.tally(PayloadKind::RawF32, Granularity::Unit).is_none(), "a kind that was not asked for");
        let (saved, dense) = rep.stored_saving(Some(PayloadKind::W25Q2), Granularity::Unit, |_| true);
        assert_eq!((saved, dense), (w25.net_bytes() as f64, l.dense_record_bytes(PayloadKind::W25Q2).unwrap() as f64));
        assert_eq!(rep.stored_saving(None, Granularity::Unit, |l| l.is_drafter()), (0.0, 0.0));
    }

    #[test]
    fn a_gated_expert_is_priced_only_in_kinds_that_store_a_gate() {
        // A record without the gate is not a smaller record of this expert, it is another expert's.
        let geom = small_geom(PayloadKind::RawF16, true);
        let src = FixtureSource::new(vec![("layers.5".into(), LayerFixture::generate(3, PayloadKind::RawF16, geom, 4, 8, 0.3))]);
        let rep = analyze(&src, &AnalyzeOptions { targets: PayloadKind::ALL.to_vec(), ..AnalyzeOptions::default() }).unwrap();
        let l = &rep.layers[0];
        assert_eq!(l.targets(), [PayloadKind::RawF16, PayloadKind::RawBf16, PayloadKind::RawF32, PayloadKind::Int4G32T16]);
        for kind in PayloadKind::ALL {
            let dense = RecordLayout::dense(kind, geom).ok().map(|r| r.bytes as u64);
            assert_eq!((l.dense_record_bytes(kind), l.tally(kind, Granularity::Unit).is_some()), (dense, kind.supports_gate()), "{kind}");
        }
        assert!(!rep.to_markdown().contains("stored as `w25`"));
    }

    #[test]
    fn a_census_of_no_expert_is_refused() {
        let src = FixtureSource::new(vec![("layers.5".into(), layer_of(PayloadKind::Mxfp4, &[Planted::mixed()]))]);
        let e = analyze(&src, &AnalyzeOptions { per_layer: Some(0), ..AnalyzeOptions::default() }).unwrap_err();
        assert!(matches!(&e, PruneError::Invalid(m) if m.contains("at least one expert")), "{e}");
    }

    #[test]
    fn sampling_scales_counts_to_the_layer() {
        let geom = small_geom(PayloadKind::Mxfp4, false);
        let fx = LayerFixture::generate(4, PayloadKind::Mxfp4, geom, 8, 5, 0.3);
        let truth: Vec<usize> = fx.experts.iter().map(|e| e.dead_units.len()).collect();
        let src = FixtureSource::new(vec![("layers.7".into(), fx), ("mtp_layers.0".into(), LayerFixture::generate(40, PayloadKind::Mxfp4, geom, 2, 6, 0.3))]);
        let rep = analyze(&src, &AnalyzeOptions { per_layer: Some(2), ..AnalyzeOptions::default() }).unwrap();
        let l = &rep.layers[0];
        assert_eq!(l.experts.iter().map(|e| e.expert).collect::<Vec<_>>(), vec![2, 6]);
        assert_eq!((l.sampled(), l.scale()), (2, 4.0));
        assert_eq!(l.dead_units_scaled(), 4.0 * (truth[2] + truth[6]) as f64);
        assert!(rep.is_sampled() && rep.layers[1].is_drafter() && !l.is_drafter());
        assert_eq!(rep.layers[1].sampled(), 2, "a sample larger than the layer reads all of it");
        assert_eq!(rep.bytes_read, 4 * (32 * 128 + 32 * 8), "down_proj only: codes and scales of four experts");
        // Layer selection.
        let only = analyze(&src, &AnalyzeOptions { layers: Some(vec![40]), ..AnalyzeOptions::default() }).unwrap();
        assert_eq!(only.layers.iter().map(|l| l.layer_id).collect::<Vec<_>>(), vec![40]);
        assert!(analyze(&src, &AnalyzeOptions { layers: Some(vec![9]), ..AnalyzeOptions::default() }).is_err());
    }

    #[test]
    fn epsilon_finds_near_zero_columns_and_never_a_non_finite_one() {
        let geom = small_geom(PayloadKind::RawF16, false);
        let mut e0 = ExpertFixture::generate(PayloadKind::RawF16, geom, 1, &Planted::mixed());
        e0.shrink_down(200, 1e-4).unwrap();
        e0.poison_down(201);
        let src = FixtureSource::new(vec![("layers.5".into(), LayerFixture { layer_id: 3, kind: PayloadKind::RawF16, geom, experts: vec![e0] })]);
        let exact = analyze(&src, &AnalyzeOptions::default()).unwrap();
        assert_eq!((exact.layers[0].experts[0].dead_units, exact.layers[0].experts[0].nonfinite_units), (99, 1));
        let loose = analyze(&src, &AnalyzeOptions { epsilon: Some(1e-3), ..AnalyzeOptions::default() }).unwrap();
        assert_eq!((loose.layers[0].experts[0].dead_units, loose.layers[0].experts[0].zero_units), (100, 99));
        assert!(loose.to_markdown().contains("lossy"));
        assert!(analyze(&src, &AnalyzeOptions { epsilon: Some(f32::NAN), ..AnalyzeOptions::default() }).is_err());
        assert!(analyze(&src, &AnalyzeOptions { epsilon: Some(-1.0), ..AnalyzeOptions::default() }).is_err());
    }

    /// An epsilon without an end is a number, and not below zero: what it lacks is an end. It was told that it is
    /// "not a non-negative number".
    #[test]
    fn an_epsilon_that_is_refused_is_told_what_it_lacks() {
        let src = FixtureSource::new(vec![("layers.5".into(), layer_of(PayloadKind::Mxfp4, &[Planted::mixed()]))]);
        for (epsilon, said) in [(f32::INFINITY, "inf"), (f32::NAN, "NaN"), (-1.0, "-1")] {
            let e = analyze(&src, &AnalyzeOptions { epsilon: Some(epsilon), ..AnalyzeOptions::default() }).unwrap_err();
            assert!(matches!(&e, PruneError::Invalid(m) if m == &format!("epsilon {said} is not a finite non-negative number")), "{e}");
        }
    }

    #[test]
    fn the_whole_tile_bound_is_the_census_formula() {
        // 3,101 dead of 4,096: w1 keeps ceil16(995) = 1,008 rows, w2 keeps ceil64(995) = 1,024 columns.
        let geom = FfnGeom::NEMOCHONK_EXPERT;
        let e = ExpertReport {
            expert: 0,
            zero_units: 3101,
            dead_units: 3101,
            dead_groups32: 0,
            dead_blocks64: 0,
            nonfinite_units: 0,
            zero_up_rows: None,
            zero_gate_rows: None,
            dead_with_zero_row: None,
            savings: vec![],
            mask: None,
        };
        let l = LayerReport { name: "layers.5".into(), layer_id: 3, kind: PayloadKind::Mxfp4, geom, n_experts: 512, experts: vec![e] };
        assert_eq!(l.whole_tile_share(), ((4096 - 1008) + (4096 - 1024)) as f64 / 8192.0);
        assert_eq!((l.scale(), l.dead_units_scaled(), l.units()), (512.0, 3101.0 * 512.0, 2_097_152));
        // The median of an even number of experts is the upper of the two in the middle, as in tools/dead_units.py.
        let of =
            |dead: &[u32]| LayerReport { experts: dead.iter().map(|&dead_units| ExpertReport { dead_units, ..l.experts[0].clone() }).collect(), ..l.clone() };
        assert_eq!((of(&[]).min_median_max(), of(&[7]).min_median_max(), of(&[9, 1, 5]).min_median_max()), ((0, 0, 0), (7, 7, 7), (1, 5, 9)));
        assert_eq!((of(&[4, 1, 3, 2]).min_median_max(), of(&[1, 100]).min_median_max()), ((1, 3, 4), (1, 100, 100)));
        assert_eq!(thousands(1_248_176.0), "1,248,176");
        assert_eq!((thousands(999.0), thousands(1000.0), thousands(-1234.4)), ("999".to_string(), "1,000".to_string(), "-1,234".to_string()));
    }
}

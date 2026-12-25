//! GB10 byte-savings projections: what the bytes a pruned model stops streaming are worth in a
//! decode step.
//!
//! Nothing here is a measurement. Two kinds of number are printed, labelled as the project
//! labels them (docs/V2_DEAD_NEURON_PRUNING.md §6):
//!
//! - `[ROOFLINE]` — streamed bytes ÷ a bandwidth, and nothing else. An upper bound on
//!   throughput, not a forecast.
//! - `[ESTIMATE]` — the step model of docs/SPEC.md §4.1, `step = streamed bytes ÷ bandwidth +
//!   launches × 2.5 µs + x` with `x = 0`, and `tok/s = tokens per step ÷ step`.
//!
//! Bytes saved per step are themselves an `[ESTIMATE]`: they assume that the experts of a layer
//! are visited uniformly, which no route census has confirmed.
use crate::analyze::ModelReport;
use crate::payload::{FfnGeom, PayloadKind};
use crate::policy::Granularity;

/// GB10 peak memory bandwidth (SPEC.md §3). Never observed as a sustained rate.
pub const BANDWIDTH_PEAK: f64 = 273e9;
/// The measured DRAM bound of Spark A (ADR-012).
pub const BANDWIDTH_MEASURED: f64 = 233e9;
/// The practical bandwidth the step model plans with (SPEC.md §4.3).
pub const BANDWIDTH_PLANNING: f64 = 225e9;

pub const BANDWIDTHS: [(f64, &str); 3] =
    [(BANDWIDTH_PEAK, "273 GB/s (peak)"), (BANDWIDTH_MEASURED, "233 GB/s (measured DRAM bound)"), (BANDWIDTH_PLANNING, "225 GB/s (planning)")];

/// The reference point of the step model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepModel {
    /// Bytes one decode step streams.
    pub step_bytes: f64,
    /// Of which routed-expert records, in recipe `w25-int4-mxfp8`.
    pub routed_bytes: f64,
    pub launches: f64,
    pub launch_seconds: f64,
    /// Draft tokens verified per step (K).
    pub draft_tokens: f64,
    /// Acceptance rate of a draft token.
    pub acceptance: f64,
    /// The occupancy model `distinct(M) = pool × (1 − e^(−mean_active × M ÷ pool))`.
    pub pool: f64,
    pub mean_active: f64,
    /// Latent MoE layers of the model.
    pub routed_layers: usize,
    /// Experts of one routed layer.
    pub experts_per_layer: u32,
    /// Shape of a routed expert.
    pub geom: FfnGeom,
    /// Experts the drafter visits in one draft step.
    pub drafter_routes: f64,
}

impl StepModel {
    /// One stream, two draft tokens per step: SPEC.md §4.2 and §4.3, CUDA_KERNELS.md §3 (K06).
    pub const C1_K2: StepModel = StepModel {
        step_bytes: 4_049.7e6,
        routed_bytes: 1_098.9e6,
        launches: 526.0,
        launch_seconds: 2.5e-6,
        draft_tokens: 2.0,
        acceptance: 0.5714,
        pool: 92.0,
        mean_active: 8.46,
        routed_layers: 28,
        experts_per_layer: 512,
        geom: FfnGeom::NEMOCHONK_EXPERT,
        drafter_routes: 10.0,
    };

    /// Rows a step runs through the routed experts: the committed token and the drafts.
    pub fn rows(&self) -> f64 {
        1.0 + self.draft_tokens
    }

    /// Distinct experts a step reads in one routed layer.
    pub fn distinct_per_layer(&self) -> f64 {
        self.pool * (1.0 - (-self.mean_active * self.rows() / self.pool).exp())
    }

    /// Routed-expert records a step reads, over all routed layers.
    pub fn routed_records(&self) -> f64 {
        self.distinct_per_layer() * self.routed_layers as f64
    }

    /// The same step with a router that keeps `mean_active` routes a row on average (lever L6):
    /// its rows read fewer distinct experts by the occupancy model, and nothing else changes.
    pub fn with_mean_active(&self, mean_active: f64) -> StepModel {
        let step = StepModel { mean_active, ..*self };
        let routed_bytes = self.routed_bytes * (step.distinct_per_layer() / self.distinct_per_layer());
        StepModel { step_bytes: self.step_bytes - self.routed_bytes + routed_bytes, routed_bytes, ..step }
    }

    pub fn tokens_per_step(&self) -> f64 {
        1.0 + self.draft_tokens * self.acceptance
    }

    /// Expert records the drafter reads per step.
    pub fn drafter_visits(&self) -> f64 {
        self.draft_tokens * self.drafter_routes
    }

    /// `[ROOFLINE]` seconds to stream `bytes`.
    pub fn stream_seconds(bytes: f64, bandwidth: f64) -> f64 {
        bytes / bandwidth
    }

    /// `[ESTIMATE]` seconds of a step that streams `bytes`, with `x = 0`.
    pub fn step_seconds(&self, bytes: f64, bandwidth: f64) -> f64 {
        bytes / bandwidth + self.launches * self.launch_seconds
    }
}

/// One bandwidth of a projection, before and after pruning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandwidthRow {
    pub bandwidth: f64,
    pub name: &'static str,
    /// `[ROOFLINE]`: streaming time of the step's bytes.
    pub stream_ms: (f64, f64),
    /// `[ROOFLINE]`: tokens per step ÷ streaming time.
    pub roofline_tok_s: (f64, f64),
    /// `[ESTIMATE]`: step time with launches.
    pub step_ms: (f64, f64),
    /// `[ESTIMATE]`: tokens per step ÷ step time.
    pub tok_s: (f64, f64),
}

/// The rows of a step that streams `before` bytes and then `after`.
pub fn bandwidth_rows(model: &StepModel, before: f64, after: f64) -> Vec<BandwidthRow> {
    let tokens = model.tokens_per_step();
    BANDWIDTHS
        .iter()
        .map(|&(bandwidth, name)| {
            let stream = (StepModel::stream_seconds(before, bandwidth), StepModel::stream_seconds(after, bandwidth));
            let step = (model.step_seconds(before, bandwidth), model.step_seconds(after, bandwidth));
            BandwidthRow {
                bandwidth,
                name,
                stream_ms: (stream.0 * 1e3, stream.1 * 1e3),
                roofline_tok_s: (tokens / stream.0, tokens / stream.1),
                step_ms: (step.0 * 1e3, step.1 * 1e3),
                tok_s: (tokens / step.0, tokens / step.1),
            }
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct Projection {
    /// The kind the routed layers are priced in; `None` is each layer's own.
    pub routed_target: Option<PayloadKind>,
    pub granularity: Granularity,
    /// True if the analysed model has the routed layers the step model describes. Without it only
    /// the expert bytes are known and no throughput is projected.
    pub matches_reference: bool,
    pub routed_layers: usize,
    pub distinct_per_layer: f64,
    pub routed_bytes: f64,
    pub routed_saved: f64,
    pub drafter_bytes: f64,
    pub drafter_saved: f64,
    pub step_bytes: f64,
    pub rows: Vec<BandwidthRow>,
}

impl Projection {
    pub fn saved(&self) -> f64 {
        self.routed_saved + self.drafter_saved
    }
}

/// Projects an analysis onto the step model: each routed layer is visited
/// [`StepModel::distinct_per_layer`] times per step (at most once per expert it has) and each
/// drafter layer [`StepModel::drafter_visits`] times, and a visit saves the layer's mean net bytes.
///
/// The routed layers are priced in `routed_target` (the kind the artifact stores them in);
/// drafter layers always in their own kind, which is what every recipe stores.
pub fn project(report: &ModelReport, routed_target: Option<PayloadKind>, granularity: Granularity, model: &StepModel) -> Projection {
    let distinct = model.distinct_per_layer();
    let (mut routed_bytes, mut routed_saved, mut drafter_bytes, mut drafter_saved, mut routed_layers) = (0.0, 0.0, 0.0, 0.0, 0usize);
    let mut same_shape = true;
    for l in &report.layers {
        let (target, visits) =
            if l.is_drafter() { (l.kind, model.drafter_visits()) } else { (routed_target.unwrap_or(l.kind), distinct.min(l.n_experts as f64)) };
        let (Some(saved), Some(dense)) = (l.mean_saved_per_visit(target, granularity), l.dense_record_bytes(target)) else { continue };
        if l.is_drafter() {
            drafter_bytes += visits * dense as f64;
            drafter_saved += visits * saved;
        } else {
            routed_layers += 1;
            routed_bytes += visits * dense as f64;
            routed_saved += visits * saved;
            same_shape &= l.geom == model.geom && l.n_experts == model.experts_per_layer;
        }
    }
    let matches_reference = same_shape && routed_layers == model.routed_layers;
    // The reference step holds the routed experts of recipe `w25-int4-mxfp8`; another kind replaces them.
    let step_bytes = if matches_reference { model.step_bytes - model.routed_bytes + routed_bytes } else { routed_bytes + drafter_bytes };
    let rows = bandwidth_rows(model, step_bytes, step_bytes - routed_saved - drafter_saved);
    Projection {
        routed_target,
        granularity,
        matches_reference,
        routed_layers,
        distinct_per_layer: distinct,
        routed_bytes,
        routed_saved,
        drafter_bytes,
        drafter_saved,
        step_bytes,
        rows,
    }
}

fn share(part: f64, whole: f64) -> String {
    if whole > 0.0 {
        format!("{:.3}%", 100.0 * part / whole)
    } else {
        "n/a".to_string()
    }
}

/// The two labelled tables of a step that goes from `before` to `after` bytes.
pub fn rows_markdown(model: &StepModel, rows: &[BandwidthRow]) -> String {
    let mut s = String::new();
    s += "`[ROOFLINE]` streamed bytes ÷ bandwidth, nothing else — an upper bound on throughput, not a forecast:\n\n";
    s += "| bandwidth | streaming before | after | Δ | tok/s ceiling before | after | Δ |\n|---|---:|---:|---:|---:|---:|---:|\n";
    for r in rows {
        s += &format!(
            "| {} | {:.3} ms | {:.3} ms | {:+.3} ms | {:.1} | {:.1} | {:+.2} |\n",
            r.name,
            r.stream_ms.0,
            r.stream_ms.1,
            r.stream_ms.1 - r.stream_ms.0,
            r.roofline_tok_s.0,
            r.roofline_tok_s.1,
            r.roofline_tok_s.1 - r.roofline_tok_s.0
        );
    }
    s += &format!(
        "\n`[ESTIMATE]` step model of SPEC.md §4.1: + {:.0} launches × {:.1} µs, x = 0, {:.3} tokens per step ({:.2}% acceptance):\n\n",
        model.launches,
        model.launch_seconds * 1e6,
        model.tokens_per_step(),
        100.0 * model.acceptance
    );
    s += "| bandwidth | step before | after | Δ | tok/s before | after | Δ |\n|---|---:|---:|---:|---:|---:|---:|\n";
    for r in rows {
        s += &format!(
            "| {} | {:.3} ms | {:.3} ms | {:+.3} ms | {:.2} | {:.2} | {:+.2} ({:+.2}%) |\n",
            r.name,
            r.step_ms.0,
            r.step_ms.1,
            r.step_ms.1 - r.step_ms.0,
            r.tok_s.0,
            r.tok_s.1,
            r.tok_s.1 - r.tok_s.0,
            100.0 * (r.tok_s.1 / r.tok_s.0 - 1.0)
        );
    }
    s
}

impl Projection {
    pub fn to_markdown(&self, model: &StepModel) -> String {
        let kind = self.routed_target.map_or("their own kind".to_string(), |k| format!("`{k}`"));
        let mut s = format!("GB10 projection, c1, K = {:.0}: routed experts stored as {kind}, {} granularity\n\n", model.draft_tokens, self.granularity.name());
        s += &format!(
            "- routed experts: {} distinct per layer × {} layers = {:.1} MB per step; saved {:.2} MB ({}) `[ESTIMATE]` (uniform routing inside a layer)\n",
            if self.matches_reference { format!("{:.2}", self.distinct_per_layer) } else { format!("up to {:.2}", self.distinct_per_layer) },
            self.routed_layers,
            self.routed_bytes / 1e6,
            self.routed_saved / 1e6,
            share(self.routed_saved, self.routed_bytes)
        );
        if self.drafter_bytes > 0.0 {
            s += &format!(
                "- drafter experts: {:.0} visits per step = {:.1} MB; saved {:.2} MB ({}) `[ESTIMATE]` (uniform routing)\n",
                model.drafter_visits(),
                self.drafter_bytes / 1e6,
                self.drafter_saved / 1e6,
                share(self.drafter_saved, self.drafter_bytes)
            );
        }
        if !self.matches_reference {
            s += &format!(
                "- this is not the model the step model describes ({} routed layers of {} experts of {:?}): only expert bytes are projected, no throughput\n",
                model.routed_layers, model.experts_per_layer, model.geom
            );
            s += &format!(
                "- `[ROOFLINE]` the saved {:.3} MB are {:.4} ms at 273 GB/s, {:.4} ms at 225 GB/s\n",
                self.saved() / 1e6,
                1e3 * self.saved() / BANDWIDTH_PEAK,
                1e3 * self.saved() / BANDWIDTH_PLANNING
            );
            return s;
        }
        s += &format!(
            "- step: {:.1} MB streamed → {:.1} MB ({} of the step) `[ESTIMATE]`\n\n",
            self.step_bytes / 1e6,
            (self.step_bytes - self.saved()) / 1e6,
            share(self.saved(), self.step_bytes)
        );
        s += &rows_markdown(model, &self.rows);
        s
    }

    pub fn to_json(&self) -> serde_json::Value {
        let rows: Vec<serde_json::Value> = self
            .rows
            .iter()
            .map(|r| {
                serde_json::json!({
                    "bandwidth_gb_s": r.bandwidth / 1e9,
                    "roofline_stream_ms": [r.stream_ms.0, r.stream_ms.1],
                    "roofline_tok_s": [r.roofline_tok_s.0, r.roofline_tok_s.1],
                    "estimate_step_ms": [r.step_ms.0, r.step_ms.1],
                    "estimate_tok_s": [r.tok_s.0, r.tok_s.1],
                })
            })
            .collect();
        serde_json::json!({
            "routed_target": self.routed_target.map(|k| k.name()),
            "granularity": self.granularity.name(),
            "matches_reference": self.matches_reference,
            "routed_layers": self.routed_layers,
            "distinct_per_layer": self.distinct_per_layer,
            "routed_bytes_per_step": self.routed_bytes,
            "routed_bytes_saved_per_step": self.routed_saved,
            "drafter_bytes_per_step": self.drafter_bytes,
            "drafter_bytes_saved_per_step": self.drafter_saved,
            "step_bytes": self.step_bytes,
            "rows": if self.matches_reference { rows } else { Vec::new() },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::{ExpertReport, LayerReport, Tally, TargetSaving};

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn the_reference_point_reproduces_the_specification() {
        let m = StepModel::C1_K2;
        // CUDA_KERNELS.md K06: 22.18 distinct experts per layer; SPEC.md §4.2: 1,098.9 MB.
        assert!(close(m.distinct_per_layer(), 22.18, 0.005), "{}", m.distinct_per_layer());
        assert!(close(m.distinct_per_layer() * 28.0 * 1_769_472.0 / 1e6, 1_098.9, 0.05));
        assert!(close(m.tokens_per_step(), 2.143, 0.0005));
        assert_eq!((m.rows(), m.drafter_visits()), (3.0, 20.0));
        // SPEC.md §4.3: 225 GB/s → 18.00 ms + 1.32 ms = 19.31 ms, 111.0 tok/s; 273 → 14.83, 16.15, 132.7.
        let rows = bandwidth_rows(&m, m.step_bytes, m.step_bytes);
        let (peak, planning) = (&rows[0], &rows[2]);
        // (The specification prints one decimal of tok/s: 110.95 is its 111.0.)
        assert!(close(planning.stream_ms.0, 18.00, 0.005) && close(planning.step_ms.0, 19.31, 0.005) && close(planning.tok_s.0, 111.0, 0.06));
        assert!(close(peak.stream_ms.0, 14.83, 0.005) && close(peak.step_ms.0, 16.15, 0.005) && close(peak.tok_s.0, 132.7, 0.06));
        assert!(close(m.launches * m.launch_seconds * 1e3, 1.32, 0.005));
        assert!(peak.roofline_tok_s.0 > peak.tok_s.0, "the roofline ignores launches: it is the ceiling");
        assert_eq!(rows[1].bandwidth, 233e9);
    }

    #[test]
    fn adr_012_dead_unit_row_is_reproduced_from_its_inputs() {
        // ADR-012 table 6: 1.95% of routed-expert bytes → −21.4 MB at K = 2 → +0.5% tok/s on top
        // of L1–L4 (3,903.6 MB, 526 launches) at 225 GB/s.
        let m = StepModel { step_bytes: 3_903.6e6, ..StepModel::C1_K2 };
        let saved = 0.01954 * m.distinct_per_layer() * 28.0 * 1_769_472.0;
        assert!(close(saved / 1e6, 21.4, 0.1), "{}", saved / 1e6);
        let r = &bandwidth_rows(&m, m.step_bytes, m.step_bytes - saved)[2];
        assert!(close(100.0 * (r.tok_s.1 / r.tok_s.0 - 1.0), 0.5, 0.05));
    }

    #[test]
    fn fewer_routes_save_what_the_documents_say_of_l6() {
        // V2_IDEAS.md §3.2: mean active k 8.46 → 7.0 is 621.0 → 525.7 records, −168.7 MB. At 225 GB/s
        // that is SPEC.md §4.5's −0.75 ms, and 115.4 tok/s (115.5 with the study's rounder 170 MB).
        let m = StepModel::C1_K2;
        let l6 = m.with_mean_active(7.0);
        assert!(close(m.routed_records(), 621.0, 0.05) && close(l6.routed_records(), 525.7, 0.05), "{} → {}", m.routed_records(), l6.routed_records());
        assert!(close((m.step_bytes - l6.step_bytes) / 1e6, 168.7, 0.05));
        assert!(close(m.step_bytes - l6.step_bytes, m.routed_bytes - l6.routed_bytes, 1e-3), "only the routed experts change");
        let r = &bandwidth_rows(&m, m.step_bytes, l6.step_bytes)[2];
        assert!(close(r.step_ms.1 - r.step_ms.0, -0.75, 0.005) && close(r.tok_s.1, 115.43, 0.01), "{r:?}");
        // ADR-012 table 6, on top of L1–L4 (3,903.6 MB): −168.7 MB and +4.2% at K = 2, −281.3 MB at K = 6.
        let on_top = StepModel { step_bytes: 3_903.6e6, ..m };
        let r = &bandwidth_rows(&on_top, on_top.step_bytes, on_top.with_mean_active(7.0).step_bytes)[2];
        assert!(close(100.0 * (r.tok_s.1 / r.tok_s.0 - 1.0), 4.2, 0.05));
        let k6 = StepModel { draft_tokens: 6.0, ..m };
        let k6 = StepModel { routed_bytes: k6.routed_records() * 1_769_472.0, ..k6 };
        assert!(close((k6.routed_bytes - k6.with_mean_active(7.0).routed_bytes) / 1e6, 281.3, 0.1));
        assert_eq!(m.with_mean_active(m.mean_active), m, "today's mean active k is today's step");
    }

    fn layer(name: &str, id: u32, kind: PayloadKind, saved_per_expert: u64) -> LayerReport {
        let t = Tally { experts: 1, pruned: 1, rows: 0, cols: 0, record_bytes_saved: saved_per_expert, index_bytes: 0 };
        let savings = vec![
            TargetSaving { target: kind, unit: t, aligned: t },
            TargetSaving { target: PayloadKind::W25Q2, unit: Tally { record_bytes_saved: saved_per_expert / 2, ..t }, aligned: Tally::default() },
        ];
        let e = ExpertReport {
            expert: 0,
            zero_units: 0,
            dead_units: 0,
            dead_groups32: 0,
            dead_blocks64: 0,
            nonfinite_units: 0,
            zero_up_rows: None,
            zero_gate_rows: None,
            dead_with_zero_row: None,
            savings,
            mask: None,
        };
        LayerReport { name: name.into(), layer_id: id, kind, geom: FfnGeom::NEMOCHONK_EXPERT, n_experts: 512, experts: vec![e] }
    }

    fn report(layers: Vec<LayerReport>) -> ModelReport {
        ModelReport { source: "test".into(), source_id: [0; 16], epsilon: None, companions: false, per_layer: Some(1), layers, bytes_read: 0, seconds: 0.0 }
    }

    #[test]
    fn a_projection_weights_layers_by_their_visits() {
        let m = StepModel::C1_K2;
        let mut layers: Vec<LayerReport> = (0..28).map(|i| layer(&format!("layers.{i}"), i, PayloadKind::Mxfp4, if i < 8 { 200_000 } else { 0 })).collect();
        layers.push(layer("mtp_layers.0", 40, PayloadKind::Mxfp4, 100_000));
        let rep = report(layers);
        // Routed experts priced in W25 (half the saving in this fixture), the drafter in its own kind.
        let p = project(&rep, Some(PayloadKind::W25Q2), Granularity::Unit, &m);
        assert!(p.matches_reference);
        assert_eq!(p.routed_layers, 28);
        assert!(close(p.routed_saved, m.distinct_per_layer() * 8.0 * 100_000.0, 1e-3));
        assert!(close(p.routed_bytes / 1e6, 1_098.9, 0.05));
        assert!(close(p.drafter_saved, 20.0 * 100_000.0, 1e-6) && close(p.drafter_bytes, 20.0 * 3_342_336.0, 1e-6));
        assert!(close(p.step_bytes / 1e6, 4_049.7, 0.05), "W25 is the recipe of the reference step");
        assert!(close(p.saved(), p.routed_saved + p.drafter_saved, 1e-9));
        let r = &p.rows[0];
        assert!(close(r.stream_ms.0 - r.stream_ms.1, 1e3 * p.saved() / 273e9, 1e-9), "Δt = saved bytes ÷ bandwidth");
        assert!(r.tok_s.1 > r.tok_s.0 && r.roofline_tok_s.1 > r.roofline_tok_s.0);
        let text = p.to_markdown(&m);
        assert!(text.contains("[ROOFLINE]") && text.contains("[ESTIMATE]") && text.contains("273 GB/s (peak)"));
        assert_eq!(p.to_json()["rows"].as_array().unwrap().len(), 3);
        // In their own kind the routed records are MXFP4: a larger step, the whole saving.
        let own = project(&rep, None, Granularity::Unit, &m);
        assert!(close(own.routed_saved, m.distinct_per_layer() * 8.0 * 200_000.0, 1e-3));
        assert!(close(own.step_bytes, m.step_bytes - m.routed_bytes + m.distinct_per_layer() * 28.0 * 3_342_336.0, 1.0));
        // Aligned granularity removes nothing in W25 in this fixture.
        assert_eq!(project(&rep, Some(PayloadKind::W25Q2), Granularity::Aligned, &m).routed_saved, 0.0);
    }

    #[test]
    fn another_model_gets_bytes_but_no_throughput() {
        let rep = report(vec![layer("layers.0", 0, PayloadKind::Mxfp4, 1_000)]);
        let p = project(&rep, None, Granularity::Unit, &StepModel::C1_K2);
        assert!(!p.matches_reference);
        assert_eq!(p.step_bytes, p.routed_bytes);
        // A layer of three experts is read at most three times a step, not 22.18 times.
        let mut tiny = layer("layers.0", 0, PayloadKind::Mxfp4, 1_000);
        tiny.n_experts = 3;
        assert_eq!(project(&report(vec![tiny]), None, Granularity::Unit, &StepModel::C1_K2).routed_saved, 3.0 * 1_000.0);
        let text = p.to_markdown(&StepModel::C1_K2);
        assert!(text.contains("no throughput") && !text.contains("tok/s ceiling"));
        assert!(p.to_json()["rows"].as_array().unwrap().is_empty());
        assert_eq!(share(1.0, 0.0), "n/a");
    }
}

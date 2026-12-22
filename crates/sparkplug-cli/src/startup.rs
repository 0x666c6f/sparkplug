//! The start-up timeline: one duration per stage of API_AND_CLI.md §6.8, held against the
//! cold-start budget of WEIGHT_FORMAT.md §7.5 (gate G-C3: under 3 s from `exec` to the first 200
//! from `/healthz`). `serve` logs it and exports it as `sparkplug_cold_start_seconds{stage=…}`;
//! `bench --suite cold-start` reads it back from a child's `/metrics`.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use serde_json::{json, Value};
use sparkplug_core::telemetry::Telemetry;

/// The stages, in start-up order.
pub const STAGES: [&str; 8] = ["verify", "context", "map", "register", "state", "tokenizer", "graph", "warmup"];

/// WEIGHT_FORMAT.md §7.5: the stages one budget line covers, and its seconds.
pub const BUDGET: [(&[&str], f64); 7] = [
    (&["verify"], 0.10),
    (&["context"], 0.60),
    (&["map", "register"], 1.20),
    (&["state"], 0.20),
    (&["tokenizer"], 0.05),
    (&["graph"], 0.60),
    (&["warmup"], 0.25),
];

/// Gate G-C3.
pub const TOTAL_BUDGET_S: f64 = 3.0;

const HELP: &str = "Start-up time by stage (WEIGHT_FORMAT.md §7.5); total is wall time from process start to ready.";

static PROCESS_START: OnceLock<Instant> = OnceLock::new();

/// Called first thing in `main`: the origin of the timeline.
pub fn mark_process_start() {
    let _ = PROCESS_START.set(Instant::now());
}

/// Seconds since [`mark_process_start`].
pub fn since_process_start() -> f64 {
    PROCESS_START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

static FIRST_LOAD_CLAIMED: AtomicBool = AtomicBool::new(false);

/// Where one load's timeline starts: at process start for the first engine a process opens —
/// the cold start G-C3 measures — and at the call for any later one (`bench --suite all` opens
/// several), whose timeline would otherwise count everything that ran before it.
pub fn origin() -> Instant {
    let start = *PROCESS_START.get_or_init(Instant::now);
    if FIRST_LOAD_CLAIMED.swap(true, Ordering::Relaxed) {
        Instant::now()
    } else {
        start
    }
}

/// What each stage of one start cost. A stage's seconds are the time spent in it; stages that run
/// side by side (the artifact is prepared while the device context is created, the page cache is
/// populated while device memory is allocated) make `total_s` smaller than their sum.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Startup {
    seconds: [f64; STAGES.len()],
    /// `serve --verify-payload`: outside the budget by design.
    pub verify_payload_s: f64,
    /// `serve --self-check`: outside the budget as well.
    pub self_check_s: f64,
    /// Wall time from the timeline's [`origin`] (process start, for the first load) to ready.
    pub total_s: f64,
}

impl Startup {
    pub fn add(&mut self, stage: &str, seconds: f64) {
        let i = STAGES.iter().position(|s| *s == stage).expect("a stage of STAGES");
        self.seconds[i] += seconds.max(0.0);
    }

    pub fn get(&self, stage: &str) -> f64 {
        STAGES.iter().position(|s| *s == stage).map_or(0.0, |i| self.seconds[i])
    }

    /// Seconds spent in the stages of one budget line.
    fn spent(&self, stages: &[&str]) -> f64 {
        stages.iter().map(|s| self.get(s)).sum()
    }

    /// One line per budget line, then the total against G-C3.
    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![];
        for (stages, budget) in BUDGET {
            let spent = self.spent(stages);
            let detail = if stages.len() > 1 {
                format!(" ({})", stages.iter().map(|s| format!("{s} {:.3} s", self.get(s))).collect::<Vec<_>>().join(", "))
            } else {
                String::new()
            };
            out.push(format!("startup {:<14} {spent:>7.3} s of {budget:.2} s{}{detail}", stages.join("+"), if spent > budget { "  OVER" } else { "" }));
        }
        for (name, seconds) in [("verify-payload", self.verify_payload_s), ("self-check", self.self_check_s)] {
            if seconds > 0.0 {
                out.push(format!("startup {name:<14} {seconds:>7.3} s (--{name}; outside the budget)"));
            }
        }
        out
    }

    /// The stages and the budget verdicts, for reports.
    pub fn to_json(&self) -> Value {
        let stages: serde_json::Map<String, Value> = STAGES.iter().map(|s| (s.to_string(), json!(self.get(s)))).collect();
        let budget: Vec<Value> = BUDGET
            .iter()
            .map(|(stages, b)| json!({"stages": stages, "seconds": self.spent(stages), "budget_s": b, "within": self.spent(stages) <= *b}))
            .collect();
        json!({
            "total_s": self.total_s, "total_budget_s": TOTAL_BUDGET_S, "within_total": self.total_s <= TOTAL_BUDGET_S,
            "stage_sum_s": self.seconds.iter().sum::<f64>(), "verify_payload_s": self.verify_payload_s, "self_check_s": self.self_check_s,
            "stages": stages, "budget": budget,
        })
    }

    /// Exports the timeline as `sparkplug_cold_start_seconds{stage=…}`.
    pub fn publish(&self, t: &Telemetry) {
        t.set_gauge("cold_start_seconds", HELP, "{stage=\"total\"}", self.total_s);
        for s in STAGES {
            t.set_gauge("cold_start_seconds", HELP, &format!("{{stage=\"{s}\"}}"), self.get(s));
        }
    }

    /// Reads the timeline back from a Prometheus exposition; `None` if the server exports none.
    pub fn from_metrics(text: &str) -> Option<Startup> {
        let mut s = Startup::default();
        let mut seen = false;
        for line in text.lines() {
            let Some(rest) = line.strip_prefix("sparkplug_cold_start_seconds{stage=\"") else { continue };
            let Some((stage, value)) = rest.split_once("\"} ") else { continue };
            let Ok(v) = value.trim().parse::<f64>() else { continue };
            seen = true;
            if stage == "total" {
                s.total_s = v;
            } else if let Some(i) = STAGES.iter().position(|x| *x == stage) {
                s.seconds[i] = v;
            }
        }
        seen.then_some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_lines_cover_every_stage_once_and_sum_to_the_gate() {
        let covered: Vec<&str> = BUDGET.iter().flat_map(|(s, _)| s.iter().copied()).collect();
        assert_eq!(covered, STAGES, "WEIGHT_FORMAT.md §7.5 in the order of API_AND_CLI.md §6.8");
        assert!((BUDGET.iter().map(|(_, b)| b).sum::<f64>() - TOTAL_BUDGET_S).abs() < 1e-9);
    }

    #[test]
    fn a_timeline_survives_the_metrics_round_trip() {
        let mut s = Startup::default();
        for (stage, v) in
            [("verify", 0.004), ("context", 0.29), ("map", 0.02), ("register", 1.4), ("state", 0.07), ("tokenizer", 0.05), ("graph", 0.01), ("warmup", 0.002)]
        {
            s.add(stage, v);
        }
        s.add("map", 0.01);
        s.total_s = 1.61;
        assert!((s.get("map") - 0.03).abs() < 1e-12, "a stage accumulates");
        let t = Telemetry::default();
        s.publish(&t);
        let mut text = String::new();
        t.render_prometheus(&mut text);
        assert!(text.contains("sparkplug_cold_start_seconds{stage=\"total\"} 1.61\n"), "{text}");
        assert!(text.contains("sparkplug_cold_start_seconds{stage=\"register\"} 1.4\n"));
        let back = Startup::from_metrics(&text).expect("exported");
        assert_eq!(back, s);
        assert_eq!(Startup::from_metrics("sparkplug_itl_seconds_count 5\n"), None);
    }

    #[test]
    fn lines_and_json_hold_each_stage_against_its_budget() {
        let mut s = Startup::default();
        s.add("map", 0.2);
        s.add("register", 1.3);
        s.add("tokenizer", 0.04);
        s.total_s = 1.7;
        let lines = s.lines();
        assert_eq!(lines.len(), BUDGET.len());
        let both = lines.iter().find(|l| l.contains("map+register")).unwrap();
        assert!(both.contains("1.500 s of 1.20 s") && both.contains("OVER") && both.contains("map 0.200 s, register 1.300 s"), "{both}");
        assert!(lines.iter().any(|l| l.contains("tokenizer") && l.contains("0.040 s of 0.05 s") && !l.contains("OVER")));
        let j = s.to_json();
        assert_eq!(j["within_total"], true);
        assert_eq!(j["budget"][2]["within"], false);
        assert_eq!(j["budget"][2]["stages"], json!(["map", "register"]));
        assert_eq!(j["stages"]["register"], 1.3);
        s.verify_payload_s = 2.5;
        assert!(s.lines().last().unwrap().contains("verify-payload"));
        s.self_check_s = 1.5;
        assert_eq!(s.lines().last().unwrap(), "startup self-check       1.500 s (--self-check; outside the budget)");
        assert_eq!(s.lines().len(), BUDGET.len() + 2);
    }
}

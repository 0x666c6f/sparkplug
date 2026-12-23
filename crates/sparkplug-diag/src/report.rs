//! A bundle on one page, for a person and for a program: what `sparkplug doctor --bundle FILE` prints.
use std::fmt;

use serde_json::{json, Value};

use crate::examine::{count, harmless, plain, quantile, time, Case};
use crate::{utc, Bundle, Finding, Manifest, Reason};

/// What a bundle says.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub manifest: Manifest,
    /// Of the engine: `ready`, `busy`, `failed` and so on. `None` if no file of the bundle has it, as with all below.
    pub state: Option<String>,
    pub uptime_s: Option<f64>,
    pub active: Option<u64>,
    pub queued: Option<u64>,
    /// The architecture, and the backend or the recipe.
    pub serves: Option<String>,
    /// What is wrong, the worst first.
    pub findings: Vec<Finding>,
    /// How long the trace is.
    pub trace_s: f64,
    /// The steps in it by their shape, the slowest first.
    pub steps: Vec<StepRow>,
}

/// The steps of one shape, as `/metrics` tells shapes apart.
#[derive(Debug, Clone, PartialEq)]
pub struct StepRow {
    pub streams: u32,
    /// The drafts that the windows had rows for. A stream may have had fewer of its own.
    pub k: u32,
    /// Where the drafts come from: `none`, `mtp`, `lookup`, `prediction` or `forced`.
    pub source: &'static str,
    /// One whose streams had drafts from several sources is in the row of each.
    pub steps: u64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub max_us: u64,
    /// For each stream.
    pub tokens_per_step: f64,
    /// The share of the streams' own drafts that was right. `None` if they had none.
    pub acceptance: Option<f64>,
}

impl Report {
    pub fn of(bundle: &Bundle) -> Report {
        let case = Case::of(bundle);
        let steps = case.trace.by_shape().into_iter().map(|(shape, steps)| {
            let us = |q| quantile(steps.iter().map(|s| s.us), q);
            let sum = |of: fn(&crate::examine::Step) -> u32| steps.iter().map(|s| of(s) as f64).sum::<f64>();
            let drafted = sum(|s| s.drafted);
            StepRow {
                streams: shape.streams,
                k: shape.k,
                source: shape.source,
                steps: steps.len() as u64,
                p50_us: us(0.5),
                p95_us: us(0.95),
                max_us: us(1.0),
                tokens_per_step: sum(|s| s.tokens) / sum(|s| s.seen),
                acceptance: (drafted > 0.0).then(|| sum(|s| s.accepted) / drafted),
            }
        });
        let mut steps: Vec<StepRow> = steps.collect();
        steps.sort_by_key(|s| std::cmp::Reverse(s.p50_us));
        let field = |path: &str| case.snapshot.pointer(path);
        let word = |path: &str| field(path).and_then(Value::as_str).map(plain);
        let serves = word("/engine/arch").map(|arch| format!("{arch} on {}", word("/engine/backend").unwrap_or("an unknown backend".into())));
        let by_metrics = || Some(format!("{} by the recipe {}", plain(case.build("arch")?), plain(case.build("recipe")?)));
        Report {
            manifest: bundle.manifest.clone(),
            state: case.state().map(plain),
            uptime_s: case.number("/frame/uptime_s"),
            active: case.active(),
            queued: case.queued(),
            serves: serves.or_else(by_metrics),
            findings: case.findings(),
            trace_s: case.trace.lasted() as f64 / 1e6,
            steps,
        }
    }

    /// For `--json`. That may be printed on a terminal too, and JSON escapes only some of what does more there than to be read.
    pub fn to_json(&self) -> Value {
        let m = &self.manifest;
        let whole = |text: &str| harmless(text, usize::MAX);
        let reason = match &m.reason {
            Reason::Asked => json!("asked"),
            Reason::Fault { message } => json!({"fault": {"message": whole(message)}}),
        };
        let files: Vec<Value> = m.files.iter().map(|f| json!({"path": f.path, "bytes": f.bytes, "crc32": format!("{:08x}", f.crc32)})).collect();
        let findings: Vec<Value> =
            self.findings.iter().map(|f| json!({"kind": f.kind, "severity": f.severity.name(), "text": f.text, "advice": f.advice})).collect();
        let steps = self.steps.iter().map(|s| {
            json!({
                "streams": s.streams, "k": s.k, "source": s.source, "steps": s.steps, "p50_us": s.p50_us, "p95_us": s.p95_us, "max_us": s.max_us,
                "tokens_per_step": s.tokens_per_step, "acceptance": s.acceptance,
            })
        });
        let bundle =
            json!({"created_unix_ms": m.created_unix_ms, "reason": reason, "version": whole(&m.version), "git_sha": whole(&m.git_sha), "files": files});
        json!({
            "bundle": bundle, "state": self.state, "uptime_s": self.uptime_s, "active": self.active, "queued": self.queued, "serves": self.serves,
            "findings": findings, "trace_s": self.trace_s, "steps": steps.collect::<Vec<_>>(),
        })
    }
}

/// For a terminal, in the manner of `sparkplug doctor`.
impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let m = &self.manifest;
        let why = match m.reason {
            Reason::Asked => "somebody asked for it",
            Reason::Fault { .. } => "the engine failed",
        };
        writeln!(f, "{:<9}of {}, because {why}", "bundle", utc(m.created_unix_ms, "-"))?;
        let bytes = m.files.iter().fold(0, |sum: u64, f| sum.saturating_add(f.bytes));
        writeln!(f, "{:<9}{} with {bytes} bytes, as the manifest says", "files", count(m.files.len() as u64, "file"))?;
        writeln!(f, "{:<9}sparkplug {}, commit {}", "version", plain(&m.version), plain(&m.git_sha))?;
        if let Some(serves) = &self.serves {
            writeln!(f, "{:<9}{serves}", "serves")?;
        }
        if let Some(state) = &self.state {
            write!(f, "{:<9}{state}", "state")?;
            if let Some(s) = self.uptime_s {
                write!(f, " after {}", time((s * 1e6) as u64))?;
            }
            if let (Some(active), Some(queued)) = (self.active, self.queued) {
                write!(f, "; {} active, {queued} waiting", count(active, "request"))?;
            }
            writeln!(f)?;
        }
        writeln!(f)?;
        for x in &self.findings {
            writeln!(f, "{:<9}{:<18} {}", x.severity.name(), x.kind, x.text)?;
            if let Some(advice) = &x.advice {
                writeln!(f, "{:<27} → {advice}", "")?;
            }
        }
        if self.findings.is_empty() {
            writeln!(f, "nothing here is wrong")?;
        }
        if self.steps.is_empty() {
            return Ok(());
        }
        writeln!(f, "\nthe steps in {:.0} s of trace, the slowest first:", self.trace_s)?;
        writeln!(
            f,
            "{:>8}{:>4}  {:<10}{:>6}{:>10}{:>10}{:>10}{:>9}{:>10}",
            "streams", "K", "drafts", "steps", "p50 ms", "p95 ms", "max ms", "tokens", "accepted"
        )?;
        for s in &self.steps {
            let ms = |us: u64| us as f64 / 1e3;
            let accepted = s.acceptance.map_or("-".into(), |a| format!("{:.0} %", 100.0 * a));
            writeln!(
                f,
                "{:>8}{:>4}  {:<10}{:>6}{:>10.2}{:>10.2}{:>10.2}{:>9.2}{accepted:>10}",
                s.streams,
                s.k,
                s.source,
                s.steps,
                ms(s.p50_us),
                ms(s.p95_us),
                ms(s.max_us),
                s.tokens_per_step
            )?;
        }
        Ok(())
    }
}

//! What a bench suite hands back and the report built from it (API_AND_CLI.md §4): one section
//! per suite — headline, tables, notes, numbers — the gates it judged, and the envelope that makes
//! two reports comparable or visibly not (versions, artifact, backend, residency, mode, full
//! configuration). One section prints three ways: text on stdout, Markdown, JSON.
//!
//! A gate is a list of criteria. It passes only when every criterion was judged and held, fails
//! as soon as one was judged and did not hold, and is `not_judged` otherwise — on the reference
//! backend (a CPU oracle's speed is not a sparkplug number) or when the run is not the gate's
//! protocol. A number is never turned into a verdict it cannot carry.
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use super::exactness::{compare_digests, digest_summary, DIGEST_FIELD};
use super::k::K;
use crate::fail::Fail;

pub const SCHEMA: &str = "sparkplug.bench/1";
/// What the figures of a run over HTTP mean, as a number that goes up when that changes ([`compare`] says so of two
/// reports). 1, which no report names: the first token was the first with text, a first pass was cold whatever the server
/// had cached, answers ended where the model did, `mean_accepted_tokens` was over the server's life, and the soak took
/// two lengths of one answer with reasoning for two answers.
const FIGURES: u64 = 2;

/// What the gates of SPEC.md §10 are measured on: every speed and every size in them is this artifact's.
const GATE_ARCH: &str = "nemochonk_nano";
const GATE_RECIPE: &str = "w25-int4-mxfp8";
/// What `convert` makes by default (ADR-018). A gate without a speed or a size in it, such as G-X1, is judged on it too.
const DEFAULT_RECIPE: &str = "mxfp4";

/// Why a criterion was not judged.
#[derive(Debug, Clone, PartialEq)]
pub enum Why {
    /// The reference backend.
    Backend,
    /// The run is not the gate's protocol, or the target does not expose the measurement.
    Protocol(String),
}

impl Why {
    pub fn text(&self) -> String {
        match self {
            Why::Backend => "reference backend; gates are judged on the CUDA backend only".into(),
            Why::Protocol(s) => s.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Held {
    Yes,
    No,
    NotJudged(Why),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    AtLeast,
    AtMost,
    Below,
}

impl Cmp {
    fn holds(self, v: f64, limit: f64) -> bool {
        match self {
            Cmp::AtLeast => v >= limit,
            Cmp::AtMost => v <= limit,
            Cmp::Below => v < limit,
        }
    }
    fn sign(self) -> &'static str {
        match self {
            Cmp::AtLeast => "≥",
            Cmp::AtMost => "≤",
            Cmp::Below => "<",
        }
    }
    fn ascii(self) -> &'static str {
        match self {
            Cmp::AtLeast => ">=",
            Cmp::AtMost => "<=",
            Cmp::Below => "<",
        }
    }
}

/// One measured value against one bound.
#[derive(Debug, Clone, PartialEq)]
pub struct Criterion {
    pub what: String,
    pub value: f64,
    pub cmp: Cmp,
    pub limit: f64,
    pub unit: &'static str,
    pub held: Held,
}

impl Criterion {
    pub fn new(what: impl Into<String>, value: f64, cmp: Cmp, limit: f64, unit: &'static str) -> Criterion {
        let held = if value.is_finite() && cmp.holds(value, limit) { Held::Yes } else { Held::No };
        Criterion { what: what.into(), value, cmp, limit, unit, held }
    }

    /// The value is reported and the verdict withheld, whichever way it would have gone: a speed
    /// on the reference backend, a drift over windows shorter than the gate's.
    pub fn withheld(mut self, why: Option<Why>) -> Criterion {
        if let Some(w) = why {
            self.held = Held::NotJudged(w);
        }
        self
    }

    /// A violated bound stays a failure — an error is an error on any backend and in a run of any
    /// length — but a bound that held is not evidence outside the gate's protocol.
    pub fn withheld_if_held(mut self, why: Option<Why>) -> Criterion {
        if let (Held::Yes, Some(w)) = (&self.held, why) {
            self.held = Held::NotJudged(w);
        }
        self
    }

    pub fn text(&self) -> String {
        let unit = if self.unit.is_empty() { String::new() } else { format!(" {}", self.unit) };
        format!("{} {}{unit} {} {}", self.what, num(self.value), self.cmp.sign(), num(self.limit))
    }

    fn to_json(&self) -> Value {
        let (held, why) = match &self.held {
            Held::Yes => (json!(true), Value::Null),
            Held::No => (json!(false), Value::Null),
            Held::NotJudged(w) => (Value::Null, json!(w.text())),
        };
        json!({"what": self.what, "value": finite(self.value), "cmp": self.cmp.ascii(), "limit": self.limit, "unit": self.unit, "held": held, "why": why})
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    Fail,
    NotJudged,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Pass => "pass",
            Verdict::Fail => "fail",
            Verdict::NotJudged => "not_judged",
        }
    }
}

/// A gate of SPEC.md §10 as one run judged it.
#[derive(Debug, Clone, PartialEq)]
pub struct Gate {
    pub id: &'static str,
    pub title: String,
    pub criteria: Vec<Criterion>,
}

impl Gate {
    pub fn new(id: &'static str, title: impl Into<String>, criteria: Vec<Criterion>) -> Gate {
        Gate { id, title: title.into(), criteria }
    }

    pub fn verdict(&self) -> Verdict {
        if self.criteria.iter().any(|c| c.held == Held::No) {
            Verdict::Fail
        } else if !self.criteria.is_empty() && self.criteria.iter().all(|c| c.held == Held::Yes) {
            Verdict::Pass
        } else {
            Verdict::NotJudged
        }
    }

    /// Why it was not judged: the backend before any other reason, else every reason once.
    pub fn why(&self) -> Option<Why> {
        let mut whys: Vec<&Why> = vec![];
        for c in &self.criteria {
            match &c.held {
                Held::NotJudged(w) if !whys.contains(&w) => whys.push(w),
                _ => {}
            }
        }
        if whys.contains(&&Why::Backend) {
            return Some(Why::Backend);
        }
        (!whys.is_empty()).then(|| Why::Protocol(whys.iter().map(|w| w.text()).collect::<Vec<_>>().join("; ")))
    }

    pub fn line(&self) -> String {
        let texts = |keep: &dyn Fn(&Criterion) -> bool| self.criteria.iter().filter(|c| keep(c)).map(|c| c.text()).collect::<Vec<_>>().join("; ");
        let tail = match self.verdict() {
            Verdict::Pass => format!("PASS ({})", texts(&|_| true)),
            Verdict::Fail => format!("FAIL ({})", texts(&|c| c.held == Held::No)),
            Verdict::NotJudged => {
                let why = self.why().map(|w| w.text()).unwrap_or_else(|| "nothing was measured".into());
                let measured = texts(&|c| c.value.is_finite());
                if measured.is_empty() {
                    format!("not judged ({why})")
                } else {
                    format!("not judged ({why}) · measured: {measured}")
                }
            }
        };
        format!("gate {} ({}): {tail}", self.id, self.title)
    }

    pub fn to_json(&self, suite: &str) -> Value {
        json!({
            "id": self.id, "suite": suite, "title": self.title, "verdict": self.verdict().name(),
            "why": self.why().map(|w| w.text()),
            "criteria": self.criteria.iter().map(Criterion::to_json).collect::<Vec<_>>(),
        })
    }
}

/// What `--gate` makes of the gates of a run.
#[derive(Debug, Clone, PartialEq)]
pub enum GateOutcome {
    /// Every gate was judged and passed.
    Passed(usize),
    /// No gate applies to what was run.
    NoGates,
    /// Exit 8: the lines of the failed gates.
    Failed(Vec<String>),
    /// Exit 4: nothing failed, and the backend cannot be judged.
    Backend(Vec<String>),
    /// Exit 8: nothing failed, the backend could be judged, and the run was not the protocol of these gates.
    NotEstablished(Vec<String>),
}

pub fn gate_outcome(sections: &[Section]) -> GateOutcome {
    let gates: Vec<&Gate> = sections.iter().flat_map(|s| s.gates.iter()).collect();
    if gates.is_empty() {
        return GateOutcome::NoGates;
    }
    let lines = |keep: &dyn Fn(&Gate) -> bool| gates.iter().filter(|g| keep(g)).map(|g| g.line()).collect::<Vec<_>>();
    let failed = lines(&|g| g.verdict() == Verdict::Fail);
    if !failed.is_empty() {
        return GateOutcome::Failed(failed);
    }
    let backend = lines(&|g| g.verdict() == Verdict::NotJudged && g.why() == Some(Why::Backend));
    if !backend.is_empty() {
        return GateOutcome::Backend(backend);
    }
    let open = lines(&|g| g.verdict() == Verdict::NotJudged);
    if !open.is_empty() {
        return GateOutcome::NotEstablished(open);
    }
    GateOutcome::Passed(gates.len())
}

/// A table that prints as aligned text and as Markdown.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Table {
    pub title: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

impl Table {
    pub fn new(title: &str, columns: &[&str]) -> Table {
        Table { title: title.into(), columns: columns.iter().map(|c| c.to_string()).collect(), rows: vec![] }
    }

    pub fn push(&mut self, row: Vec<String>) {
        debug_assert_eq!(row.len(), self.columns.len(), "a row of table {:?}", self.title);
        self.rows.push(row);
    }

    /// The first column left-aligned, the others right-aligned, two spaces apart.
    pub fn text(&self) -> String {
        let width = |s: &str| s.chars().count();
        let widths: Vec<usize> =
            (0..self.columns.len()).map(|i| self.rows.iter().map(|r| width(&r[i])).chain([width(&self.columns[i])]).max().unwrap_or(0)).collect();
        let mut out = String::new();
        if !self.title.is_empty() {
            out.push_str(&self.title);
            out.push('\n');
        }
        for row in std::iter::once(&self.columns).chain(&self.rows) {
            let cells: Vec<String> = row
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let pad = " ".repeat(widths[i] - width(c));
                    if i == 0 {
                        format!("{c}{pad}")
                    } else {
                        format!("{pad}{c}")
                    }
                })
                .collect();
            out.push_str(cells.join("  ").trim_end());
            out.push('\n');
        }
        out
    }

    pub fn markdown(&self) -> String {
        let esc = |s: &String| s.replace('|', "\\|").replace('\n', " ");
        let line = |cells: Vec<String>| format!("| {} |\n", cells.join(" | "));
        let mut out = String::new();
        if !self.title.is_empty() {
            out.push_str(&format!("**{}**\n\n", self.title));
        }
        out.push_str(&line(self.columns.iter().map(esc).collect()));
        // A column without a heading holds text, not numbers.
        out.push_str(&line(
            self.columns.iter().enumerate().map(|(i, c)| if i == 0 || c.is_empty() { ":---".to_string() } else { "---:".to_string() }).collect(),
        ));
        for r in &self.rows {
            out.push_str(&line(r.iter().map(esc).collect()));
        }
        out
    }
}

/// What was measured: the in-process engine or a server behind a URL.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TargetInfo {
    /// `local` or `url`.
    pub kind: &'static str,
    pub backend: String,
    pub residency: Option<String>,
    pub artifact_path: Option<String>,
    pub artifact_uuid: Option<String>,
    pub arch: Option<String>,
    pub recipe: Option<String>,
    pub url: Option<String>,
    pub model: Option<String>,
    /// The runtime profile the engine runs (ADR-011), and the one that was asked of it. `None`
    /// for a server that does not say.
    pub runtime_profile: Option<String>,
    pub runtime_profile_requested: Option<String>,
    /// The commit a server behind a URL was built from, when it says. What ran in process was built
    /// from the report's own.
    pub git_sha: Option<String>,
    /// Whether a speed measured on this target is a number a gate can judge.
    pub judged: bool,
}

impl TargetInfo {
    /// Why nothing measured on this target is judged: `Some(Why::Backend)` where a speed is not a
    /// sparkplug number, a protocol reason for another model than the gates', or for one that does
    /// not say what it is.
    pub fn unjudged(&self) -> Option<Why> {
        self.unjudged_but_in(&[GATE_RECIPE])
    }

    fn unjudged_but_in(&self, recipes: &[&str]) -> Option<Why> {
        if !self.judged {
            return Some(Why::Backend);
        }
        match (self.arch.as_deref(), self.recipe.as_deref()) {
            (Some(GATE_ARCH), Some(recipe)) if recipes.contains(&recipe) => None,
            (Some(arch), Some(recipe)) => {
                Some(Why::Protocol(format!("the gate is measured on {GATE_ARCH} in recipe {}, this is {arch} in {recipe}", recipes.join(" or "))))
            }
            _ => Some(Why::Protocol("the server does not say which model and recipe it runs".into())),
        }
    }

    /// Why a verdict is withheld: the target, and every way the run left the gate's protocol — so
    /// that one more run is enough to be judged.
    pub fn withheld(&self, off: Vec<String>) -> Option<Why> {
        Self::with_the_protocol(self.unjudged(), off)
    }

    /// The same for a gate that names no speed and no size: it holds for the default recipe as for that of the gates.
    pub fn withheld_in_either_recipe(&self, off: Vec<String>) -> Option<Why> {
        Self::with_the_protocol(self.unjudged_but_in(&[GATE_RECIPE, DEFAULT_RECIPE]), off)
    }

    fn with_the_protocol(unjudged: Option<Why>, off: Vec<String>) -> Option<Why> {
        match unjudged {
            Some(Why::Protocol(first)) => Some(Why::Protocol(std::iter::once(first).chain(off).collect::<Vec<_>>().join("; "))),
            Some(Why::Backend) => Some(Why::Backend),
            None => (!off.is_empty()).then(|| Why::Protocol(off.join("; "))),
        }
    }

    /// The target every gate is measured on.
    #[cfg(test)]
    pub fn of_the_gates() -> TargetInfo {
        TargetInfo { judged: true, arch: Some(GATE_ARCH.into()), recipe: Some(GATE_RECIPE.into()), ..TargetInfo::default() }
    }

    /// The target as a headline names it. The runtime profile follows the backend, so that a
    /// `moe` number is never read as a `dense` one (ADR-011).
    pub fn describe(&self) -> String {
        let target = match (&self.url, &self.model) {
            (Some(u), Some(m)) => format!("{u} (model {m}) · backend {}", self.backend),
            (Some(u), None) => format!("{u} · backend {}", self.backend),
            _ => format!("backend {}", self.backend),
        };
        match &self.runtime_profile {
            Some(profile) => format!("{target} · profile {profile}"),
            None => target,
        }
    }

    fn to_json(&self) -> Value {
        json!({"kind": self.kind, "backend": self.backend, "residency": self.residency, "url": self.url, "model": self.model, "git_sha": self.git_sha,
               "judged": self.judged, "runtime_profile": self.runtime_profile, "runtime_profile_requested": self.runtime_profile_requested})
    }
}

/// One suite's results.
#[derive(Debug, Clone, Default)]
pub struct Section {
    /// `decode`, `decode-t0.6`, `prefill`, `cold-start`, `soak`.
    pub name: String,
    pub headline: String,
    pub tables: Vec<Table>,
    pub notes: Vec<String>,
    /// The suite's numbers: everything printed, structured.
    pub body: Map<String, Value>,
    pub gates: Vec<Gate>,
    /// Flat `name → number` pairs for `--compare`, each name prefixed with the section's.
    pub metrics: Vec<(String, f64)>,
    pub target: TargetInfo,
    /// `lossless_k0`, `speculative`, `lossy`, `mixed`, or `external` for a server that does not say.
    pub mode: String,
    /// The K it ran at, or `auto` where the engine chose it.
    pub k: Option<K>,
    /// The trace that was asked for and could not be written whole. The numbers hold without it.
    pub lost: Option<Fail>,
}

impl Section {
    pub fn metric(&mut self, name: &str, value: f64) {
        if value.is_finite() {
            self.metrics.push((format!("{}.{name}", self.name), value));
        }
    }

    pub fn text(&self) -> String {
        let mut out = format!("{}\n", self.headline);
        for t in &self.tables {
            out.push_str(&t.text());
        }
        for n in &self.notes {
            out.push_str(n);
            out.push('\n');
        }
        for g in &self.gates {
            out.push_str(&g.line());
            out.push('\n');
        }
        out
    }

    fn markdown(&self) -> String {
        let mut out = format!("## Suite `{}`\n\n{}\n\n", self.name, self.headline);
        for t in &self.tables {
            out.push_str(&t.markdown());
            out.push('\n');
        }
        for n in &self.notes {
            out.push_str(&format!("- {n}\n"));
        }
        if !self.notes.is_empty() {
            out.push('\n');
        }
        out
    }

    fn body_json(&self) -> Map<String, Value> {
        let mut b = Map::new();
        b.insert("headline".into(), json!(self.headline));
        b.insert("notes".into(), json!(self.notes));
        b.insert("mode".into(), json!(self.mode));
        b.insert("k".into(), json!(self.k.map(K::json)));
        for (k, v) in &self.body {
            b.insert(k.clone(), v.clone());
        }
        b
    }
}

/// What does not depend on the suite.
pub struct Run<'a> {
    /// The `--suite` value.
    pub suite: &'a str,
    /// Every flag that shaped the run.
    pub config: Value,
    pub stamp: Stamp,
    /// What ended the run before all of it was measured.
    pub incomplete: Option<&'a Fail>,
}

/// A run that has begun.
pub struct Started {
    at: SystemTime,
    clock: Instant,
    load: Value,
}

impl Started {
    pub fn now() -> Started {
        Started { at: SystemTime::now(), clock: Instant::now(), load: load_average() }
    }

    /// The run ends here.
    pub fn stamp(self) -> Stamp {
        let started_unix = self.at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        Stamp { started_unix, elapsed_s: self.clock.elapsed().as_secs_f64(), host_load: [self.load, load_average()] }
    }
}

/// When a run took place, and how busy this machine was before and after it. With the commit that ran it
/// is what a measured number is worth keeping with (docs/PERF_LEDGER.md).
pub struct Stamp {
    pub started_unix: u64,
    pub elapsed_s: f64,
    pub host_load: [Value; 2],
}

impl Stamp {
    /// Writes the stamp and the build into a report.
    pub fn onto(&self, report: &mut Map<String, Value>) {
        let build = json!({"version": env!("CARGO_PKG_VERSION"), "git_sha": env!("SPARKPLUG_GIT_SHA"), "features": env!("SPARKPLUG_FEATURES"),
                           "abi": env!("SPARKPLUG_ABI_VERSION")});
        report.insert("sparkplug".into(), build);
        report.insert("started_unix".into(), json!(self.started_unix));
        report.insert("started".into(), json!(iso8601(self.started_unix)));
        report.insert("elapsed_s".into(), json!(self.elapsed_s));
        report.insert("host_load".into(), json!({"before": self.host_load[0], "after": self.host_load[1]}));
    }
}

/// This machine's load averages over 1, 5 and 15 minutes; `null` where the system does not say. The CPU
/// and the GPU share one memory, so a busy host slows the device.
fn load_average() -> Value {
    let text = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    let of: Vec<f64> = text.split_whitespace().take(3).filter_map(|x| x.parse().ok()).collect();
    if of.len() == 3 {
        json!(of)
    } else {
        Value::Null
    }
}

fn finite(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else {
        Value::Null
    }
}

/// A number as a person reads it: integers without a fraction, the rest to four significant digits.
pub fn num(v: f64) -> String {
    if !v.is_finite() {
        return "n/a".into();
    }
    if v == v.trunc() && v.abs() < 1e15 {
        return format!("{v:.0}");
    }
    let digits = (3 - v.abs().log10().floor() as i32).clamp(0, 6) as usize;
    format!("{v:.digits$}")
}

/// `1970-01-01T00:00:00Z` for 0.
pub fn iso8601(unix: u64) -> String {
    let (days, rem) = ((unix / 86_400) as i64, unix % 86_400);
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// The mode every generating section ran in, or `mixed`; `none` when nothing generated (a
/// cold-start run starts servers and asks them for nothing).
fn common_mode(sections: &[Section]) -> String {
    let mut modes = sections.iter().map(|s| s.mode.as_str()).filter(|m| *m != "none");
    match modes.next() {
        Some(first) if modes.all(|m| m == first) => first.to_string(),
        Some(_) => "mixed".into(),
        None => "none".into(),
    }
}

/// The K every section that names one ran at; `None` when they differ or none does.
fn common_k(sections: &[Section]) -> Option<K> {
    let mut ks = sections.iter().filter_map(|s| s.k);
    let first = ks.next()?;
    ks.all(|k| k == first).then_some(first)
}

/// The JSON report. A single suite's numbers sit at the top level (as the M1 decode report had
/// them); `--suite all` keeps each suite's under `suites.<name>`. `gates` and `metrics` are at the
/// top level either way.
///
/// A run that ended early says why under `incomplete`, and has not passed: a suite it did not get to may
/// have had a gate.
pub fn build(run: &Run, sections: &[Section]) -> Value {
    let target = sections.first().map(|s| s.target.clone()).unwrap_or_default();
    let gates: Vec<Value> = sections.iter().flat_map(|s| s.gates.iter().map(|g| g.to_json(&s.name))).collect();
    let verdicts: Vec<Verdict> = sections.iter().flat_map(|s| s.gates.iter().map(Gate::verdict)).collect();
    let verdict = if verdicts.contains(&Verdict::Fail) {
        "fail"
    } else if verdicts.contains(&Verdict::NotJudged) || run.incomplete.is_some() {
        "not_judged"
    } else if verdicts.is_empty() {
        "none"
    } else {
        "pass"
    };
    let metrics: Map<String, Value> = sections.iter().flat_map(|s| s.metrics.iter().map(|(k, v)| (k.clone(), json!(v)))).collect();
    let mut r = Map::new();
    r.insert("schema".into(), json!(SCHEMA));
    r.insert("figures".into(), json!(FIGURES));
    r.insert("suite".into(), json!(run.suite));
    run.stamp.onto(&mut r);
    let mem_total = sparkplug_core::telemetry::MemInfo::read().map(|m| m.total);
    r.insert("host".into(), json!({"cpus": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0), "mem_total_bytes": mem_total}));
    r.insert("target".into(), target.to_json());
    r.insert("artifact".into(), json!({"path": target.artifact_path, "uuid": target.artifact_uuid, "arch": target.arch, "recipe": target.recipe}));
    r.insert("backend".into(), json!(target.backend));
    r.insert("residency".into(), json!(target.residency));
    r.insert("runtime_profile".into(), json!(target.runtime_profile));
    r.insert("runtime_profile_requested".into(), json!(target.runtime_profile_requested));
    r.insert("mode".into(), json!(common_mode(sections)));
    r.insert("k".into(), json!(common_k(sections).map(K::json)));
    r.insert("config".into(), run.config.clone());
    r.insert("gates".into(), json!(gates));
    r.insert("verdict".into(), json!(verdict));
    r.insert("metrics".into(), Value::Object(metrics));
    if let Some(f) = run.incomplete {
        r.insert("incomplete".into(), json!({"exit_code": f.code, "why": f.message}));
    }
    match sections {
        // One section of a run over several K that ended after it stays under its name.
        [one] if run.suite != "all" && run.incomplete.is_none() => {
            for (key, v) in one.body_json() {
                r.entry(key).or_insert(v);
            }
        }
        many => {
            let suites: Map<String, Value> = many.iter().map(|s| (s.name.clone(), Value::Object(s.body_json()))).collect();
            r.insert("suites".into(), Value::Object(suites));
        }
    }
    Value::Object(r)
}

/// The report as Markdown: the envelope, the gates, then each suite as it printed.
pub fn markdown(report: &Value, sections: &[Section], comparison: Option<&Comparison>) -> String {
    let s = |v: &Value| v.as_str().unwrap_or("—").to_string();
    let sp = &report["sparkplug"];
    let mut head = Table::new("", &["", ""]);
    head.push(vec!["sparkplug".into(), format!("{} (git {}; {}; abi {})", s(&sp["version"]), s(&sp["git_sha"]), s(&sp["features"]), s(&sp["abi"]))]);
    head.push(vec!["started".into(), format!("{} · {} s", s(&report["started"]), num(report["elapsed_s"].as_f64().unwrap_or(0.0)))]);
    let minute = |when: &str| report["host_load"][when][0].as_f64().map_or("—".to_string(), |v| format!("{v:.2}"));
    head.push(vec!["load average".into(), format!("{} before · {} after", minute("before"), minute("after"))]);
    let t = &report["target"];
    let target = match t["url"].as_str() {
        Some(u) => format!("{u} · model {} · built from {}", s(&t["model"]), s(&t["git_sha"])),
        None => "in-process engine".into(),
    };
    head.push(vec!["target".into(), target]);
    head.push(vec!["backend".into(), format!("{} · residency {}", s(&report["backend"]), s(&report["residency"]))]);
    if let Some(profile) = report["runtime_profile"].as_str() {
        head.push(vec!["runtime profile".into(), format!("{profile} (requested {})", s(&report["runtime_profile_requested"]))]);
    }
    let config = &report["config"];
    let engine = &config["engine"];
    if config["url"].is_null() && engine["vision"].as_bool() == Some(true) {
        if let Some(next_use) = engine.get("vision_cache_next_use") {
            let policy = if next_use.as_bool().unwrap_or(false) { "on" } else { "off" };
            head.push(vec!["vision cache next use (requested)".into(), policy.into()]);
        }
        if let Some(repetition) = engine.get("vision_repetition_penalty") {
            let policy = if repetition.as_bool().unwrap_or(false) { "on" } else { "off" };
            head.push(vec!["vision repetition penalty (requested)".into(), policy.into()]);
        }
    }
    let a = &report["artifact"];
    if a["uuid"].is_string() || a["path"].is_string() {
        head.push(vec!["artifact".into(), format!("{} · uuid {} · {} · {}", s(&a["path"]), s(&a["uuid"]), s(&a["arch"]), s(&a["recipe"]))]);
    }
    let k = K::from_json(&report["k"]).map_or("—".to_string(), |k| k.to_string());
    head.push(vec!["mode".into(), format!("{} · k {k}", s(&report["mode"]))]);
    head.push(vec!["gates".into(), s(&report["verdict"])]);
    if let Some(why) = report["incomplete"]["why"].as_str() {
        head.push(vec!["incomplete".into(), format!("{why} (exit code {})", report["incomplete"]["exit_code"])]);
    }
    let mut out = format!("# sparkplug bench — suite `{}`\n\n{}\n", s(&report["suite"]), head.markdown());
    let gates: Vec<(&Section, &Gate)> = sections.iter().flat_map(|sec| sec.gates.iter().map(move |g| (sec, g))).collect();
    if !gates.is_empty() {
        let mut gt = Table::new("", &["gate", "suite", "verdict", "criterion", "held"]);
        for (sec, g) in gates {
            for (i, c) in g.criteria.iter().enumerate() {
                let held = match &c.held {
                    Held::Yes => "yes".to_string(),
                    Held::No => "**no**".to_string(),
                    Held::NotJudged(w) => format!("not judged: {}", w.text()),
                };
                let first = i == 0;
                gt.push(vec![
                    if first { format!("{} — {}", g.id, g.title) } else { String::new() },
                    if first { sec.name.clone() } else { String::new() },
                    if first { g.verdict().name().to_string() } else { String::new() },
                    c.text(),
                    held,
                ]);
            }
            if g.criteria.is_empty() {
                gt.push(vec![format!("{} — {}", g.id, g.title), sec.name.clone(), g.verdict().name().into(), "—".into(), "nothing was measured".into()]);
            }
        }
        out.push_str(&format!("## Gates\n\n{}\n", gt.markdown()));
    }
    for sec in sections {
        out.push_str(&sec.markdown());
    }
    if let Some(c) = comparison {
        out.push_str(&format!("## Against `{}`\n\n", c.against));
        for d in &c.differences {
            out.push_str(&format!("- {d}\n"));
        }
        let digest = digest_summary(&c.json[DIGEST_FIELD]);
        if let Some(line) = &digest {
            out.push_str(&format!("- {line}\n"));
        }
        if !c.differences.is_empty() || digest.is_some() {
            out.push('\n');
        }
        out.push_str(&c.table.markdown());
    }
    out
}

/// `--compare`: this run against a saved report.
#[derive(Debug, Clone)]
pub struct Comparison {
    pub against: String,
    /// False when the two runs differ in mode or suite: their numbers do not measure the same thing.
    pub comparable: bool,
    /// What differs between the two envelopes, one line each.
    pub differences: Vec<String>,
    pub table: Table,
    pub json: Value,
}

impl Comparison {
    pub fn text(&self) -> String {
        let mut out = format!("against {}{}\n", self.against, if self.comparable { "" } else { " — NOT COMPARABLE (see the differences)" });
        for d in &self.differences {
            out.push_str(&format!("  differs: {d}\n"));
        }
        if let Some(line) = digest_summary(&self.json[DIGEST_FIELD]) {
            out.push_str(&format!("  {line}\n"));
        }
        out.push_str(&self.table.text());
        out
    }
}

/// The flat metrics of a report; a report saved by the M1 `decode` suite (no `metrics`) is read
/// from its `warm_mean`.
fn metrics_of(report: &Value) -> Map<String, Value> {
    if let Some(m) = report["metrics"].as_object() {
        return m.clone();
    }
    let mut m = Map::new();
    if let (Some("decode"), Some(w)) = (report["suite"].as_str(), report["warm_mean"].as_object()) {
        for (key, name) in
            [("tok_s_incl_ttft", "decode.warm.tok_s_incl_ttft"), ("decode_tok_s", "decode.warm.decode_tok_s"), ("ttft_ms", "decode.warm.ttft_ms")]
        {
            if let Some(v) = w.get(key).filter(|v| v.is_number()) {
                m.insert(name.into(), v.clone());
            }
        }
    }
    m
}

fn flatten(prefix: &str, v: &Value, out: &mut Vec<(String, Value)>) {
    match v {
        Value::Object(o) => {
            for (k, x) in o {
                flatten(&if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") }, x, out);
            }
        }
        other => out.push((prefix.to_string(), other.clone())),
    }
}

pub fn compare(old: &Value, new: &Value, against: &str) -> Comparison {
    let mut differences = vec![];
    let show = |v: &Value| match v {
        Value::Null => "—".to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let mut differ = |name: &str, a: &Value, b: &Value| {
        if a != b {
            differences.push(format!("{name}: {} → {}", show(a), show(b)));
        }
    };
    for key in ["suite", "mode", "k", "backend", "residency"] {
        differ(key, &old[key], &new[key]);
    }
    // A report that names no runtime profile (one saved before ADR-011) has none to hold against this one.
    if old.get("runtime_profile").is_some() {
        differ("runtime_profile", &old["runtime_profile"], &new["runtime_profile"]);
    }
    differ("incomplete", &old["incomplete"]["why"], &new["incomplete"]["why"]);
    differ("artifact.uuid", &old["artifact"]["uuid"], &new["artifact"]["uuid"]);
    differ("target.kind", &old["target"]["kind"], &new["target"]["kind"]);
    for key in ["version", "git_sha", "features"] {
        differ(&format!("sparkplug.{key}"), &old["sparkplug"][key], &new["sparkplug"][key]);
    }
    let (mut a, mut b) = (vec![], vec![]);
    flatten("config", &old["config"], &mut a);
    flatten("config", &new["config"], &mut b);
    let keys: std::collections::BTreeSet<&String> = a.iter().chain(&b).map(|(k, _)| k).collect();
    let find = |side: &[(String, Value)], key: &str| side.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone()).unwrap_or(Value::Null);
    for key in keys {
        // A report from before the envelope has no configuration to hold against this one.
        if old["config"].is_object() {
            differ(key, &find(&a, key), &find(&b, key));
        }
    }
    if [old, new].iter().all(|r| r["target"]["kind"] == "url") && old["figures"] != new["figures"] {
        differences.push(
            "figures: over HTTP the two do not mean the same by TTFT and decode tok/s of a model that reasons, by a cold pass, by mean_accepted_tokens and by the violations of a soak (docs/API_AND_CLI.md §4)"
                .into(),
        );
    }
    let comparable = old["mode"] == new["mode"] && old["suite"] == new["suite"];
    let (om, nm) = (metrics_of(old), metrics_of(new));
    let mut table = Table::new("", &["metric", "saved", "this run", "delta", "delta %"]);
    let mut deltas = Map::new();
    for (name, v) in &nm {
        let (Some(o), Some(n)) = (om.get(name).and_then(Value::as_f64), v.as_f64()) else { continue };
        let pct = if o != 0.0 { (n - o) / o.abs() * 100.0 } else { f64::NAN };
        table.push(vec![
            name.clone(),
            num(o),
            num(n),
            format!("{}{}", if n >= o { "+" } else { "" }, num(n - o)),
            if pct.is_finite() { format!("{pct:+.2}") } else { "n/a".into() },
        ]);
        deltas.insert(name.clone(), json!({"saved": o, "now": n, "delta": n - o, "delta_pct": finite(pct)}));
    }
    let only = |x: &Map<String, Value>, y: &Map<String, Value>| x.keys().filter(|k| !y.contains_key(*k)).cloned().collect::<Vec<_>>();
    let mut json = json!({"against": against, "comparable": comparable, "differences": differences, "deltas": deltas,
                          "only_saved": only(&om, &nm), "only_now": only(&nm, &om)});
    if let Some(digests) = compare_digests(old, new) {
        json[DIGEST_FIELD] = digests;
    }
    Comparison { against: against.into(), comparable, differences, table, json }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(name: &str, mode: &str, gates: Vec<Gate>) -> Section {
        let mut s = Section { name: name.into(), headline: format!("suite {name}"), mode: mode.into(), k: Some(K::Fixed(0)), gates, ..Section::default() };
        s.target = TargetInfo { kind: "local", backend: "reference (CPU FP32)".into(), artifact_uuid: Some("ab".into()), ..TargetInfo::default() };
        s.body.insert("passes".into(), json!([1, 2]));
        s.metric("warm.decode_tok_s", 61.5);
        s
    }

    fn run(suite: &str) -> Run<'_> {
        let stamp = Stamp { started_unix: 1_797_724_800, elapsed_s: 1.5, host_load: [json!([3.25, 2.0, 1.0]), Value::Null] };
        Run { suite, config: json!({"max_tokens": 256, "engine": {"router_min_k": 6}}), stamp, incomplete: None }
    }

    #[test]
    fn a_gate_passes_only_when_every_criterion_was_judged_and_held() {
        let speed = |v: f64| Criterion::new("decode", v, Cmp::AtLeast, 60.0, "tok/s");
        assert_eq!(Gate::new("G-D0", "t", vec![speed(61.0)]).verdict(), Verdict::Pass);
        assert_eq!(Gate::new("G-D0", "t", vec![speed(59.9)]).verdict(), Verdict::Fail);
        assert_eq!(Gate::new("G-D0", "t", vec![speed(f64::NAN)]).verdict(), Verdict::Fail, "a missing value does not hold");
        assert_eq!(Gate::new("G-D0", "t", vec![]).verdict(), Verdict::NotJudged);
        // On the reference backend the speed is reported and the verdict withheld, both ways.
        for v in [10.0, 1000.0] {
            let g = Gate::new("G-D0", "exact decode", vec![speed(v).withheld(Some(Why::Backend))]);
            assert_eq!(g.verdict(), Verdict::NotJudged);
            assert!(
                g.line().starts_with("gate G-D0 (exact decode): not judged (reference backend; gates are judged on the CUDA backend only)"),
                "{}",
                g.line()
            );
        }
        // An error fails a soak of any length on any backend; no error proves nothing outside the protocol.
        let errors = |n: f64, why| Criterion::new("errors", n, Cmp::AtMost, 0.0, "").withheld_if_held(why);
        let short = Some(Why::Protocol("60 s is not the gate's 1800 s".into()));
        assert_eq!(Gate::new("G-S1", "soak", vec![errors(3.0, short.clone())]).verdict(), Verdict::Fail);
        let held = Gate::new("G-S1", "soak", vec![errors(0.0, short.clone()), errors(0.0, Some(Why::Backend))]);
        assert_eq!(held.verdict(), Verdict::NotJudged);
        assert_eq!(held.why(), Some(Why::Backend), "the backend is named before the protocol");
        assert_eq!(Gate::new("G-S1", "soak", vec![errors(0.0, None)]).verdict(), Verdict::Pass);
        let j = Gate::new("G-S1", "soak", vec![errors(3.0, short)]).to_json("soak");
        assert_eq!(j["verdict"], "fail");
        assert_eq!(j["criteria"][0]["held"], false);
        assert_eq!(j["criteria"][0]["cmp"], "<=");
    }

    /// ADR-018: the thresholds of speed and size were set on the 2.25-bit recipe and are no measure of another. That the
    /// tokens are the same at every K, or that a soak has no error, is promised in the default recipe as well.
    #[test]
    fn a_speed_is_judged_in_the_recipe_of_the_gates_and_the_rest_in_the_default_too() {
        let gates = TargetInfo::of_the_gates();
        let of = |recipe: &str| TargetInfo { recipe: Some(recipe.into()), ..gates.clone() };
        assert_eq!((gates.withheld(vec![]), gates.withheld_in_either_recipe(vec![])), (None, None));
        let says = |w: Option<Why>| w.map(|w| w.text()).unwrap_or_default();
        let speed = says(of("mxfp4").withheld(vec!["too short".into()]));
        assert_eq!(speed, "the gate is measured on nemochonk_nano in recipe w25-int4-mxfp8, this is nemochonk_nano in mxfp4; too short");
        assert_eq!(of("mxfp4").withheld_in_either_recipe(vec![]), None);
        assert_eq!(says(of("mxfp4").withheld_in_either_recipe(vec!["too short".into()])), "too short");
        let other = says(of("int4").withheld_in_either_recipe(vec![]));
        assert_eq!(other, "the gate is measured on nemochonk_nano in recipe w25-int4-mxfp8 or mxfp4, this is nemochonk_nano in int4");
        // What makes no verdict in the one makes none in the other.
        for off in [
            TargetInfo { judged: false, ..of("mxfp4") },
            TargetInfo { arch: Some("tiny_fixture".into()), ..of("mxfp4") },
            TargetInfo { recipe: None, ..of("mxfp4") },
        ] {
            assert!(off.withheld(vec![]).is_some() && off.withheld_in_either_recipe(vec![]).is_some(), "{off:?}");
        }
    }

    #[test]
    fn gate_outcomes_rank_failure_then_backend_then_protocol() {
        let c = |v: f64| Criterion::new("x", v, Cmp::AtLeast, 1.0, "");
        let pass = Gate::new("G-A", "a", vec![c(2.0)]);
        let fail = Gate::new("G-B", "b", vec![c(0.0)]);
        let backend = Gate::new("G-C", "c", vec![c(2.0).withheld(Some(Why::Backend))]);
        let protocol = Gate::new("G-D", "d", vec![c(2.0).withheld(Some(Why::Protocol("too short".into())))]);
        let of = |gates: Vec<Gate>| gate_outcome(&[section("s", "lossless_k0", gates)]);
        assert_eq!(of(vec![]), GateOutcome::NoGates);
        assert_eq!(of(vec![pass.clone()]), GateOutcome::Passed(1));
        assert!(
            matches!(of(vec![pass.clone(), backend.clone(), fail.clone(), protocol.clone()]), GateOutcome::Failed(l) if l.len() == 1 && l[0].contains("G-B"))
        );
        assert!(matches!(of(vec![pass.clone(), protocol.clone(), backend.clone()]), GateOutcome::Backend(l) if l.len() == 1 && l[0].contains("G-C")));
        assert!(matches!(of(vec![pass, protocol]), GateOutcome::NotEstablished(l) if l[0].contains("too short")));
    }

    #[test]
    fn tables_print_aligned_text_and_markdown() {
        let mut t = Table::new("runs", &["run", "total_s", "µs"]);
        t.push(vec!["1".into(), "0.250".into(), "12".into()]);
        t.push(vec!["median".into(), "10.125".into(), "7".into()]);
        assert_eq!(t.text(), "runs\nrun     total_s  µs\n1         0.250  12\nmedian   10.125   7\n");
        assert_eq!(t.markdown(), "**runs**\n\n| run | total_s | µs |\n| :--- | ---: | ---: |\n| 1 | 0.250 | 12 |\n| median | 10.125 | 7 |\n");
    }

    #[test]
    fn one_suite_reports_flat_and_all_reports_by_suite() {
        let one = build(&run("decode"), &[section("decode", "lossless_k0", vec![])]);
        assert_eq!(one["schema"], SCHEMA);
        assert_eq!(one["suite"], "decode");
        assert_eq!(one["passes"], json!([1, 2]), "the numbers of a single suite sit at the top level");
        assert_eq!(one["mode"], "lossless_k0");
        assert_eq!(one["k"], 0);
        assert_eq!(one["verdict"], "none");
        assert_eq!(one["metrics"]["decode.warm.decode_tok_s"], 61.5);
        assert_eq!(one["artifact"]["uuid"], "ab");
        assert_eq!(one["started"], "2026-12-20T00:00:00Z");
        assert!(one["sparkplug"]["git_sha"].is_string() && one["config"]["engine"]["router_min_k"] == 6);
        assert_eq!(one["host_load"], json!({"before": [3.25, 2.0, 1.0], "after": null}));
        assert!(one.get("suites").is_none());
        let fail = Gate::new("G-D0", "t", vec![Criterion::new("decode", 1.0, Cmp::AtLeast, 60.0, "tok/s")]);
        let all = build(&run("all"), &[section("decode", "lossless_k0", vec![fail]), section("soak", "lossy", vec![])]);
        assert_eq!(all["mode"], "mixed");
        assert_eq!(all["verdict"], "fail");
        // A section that generated nothing names no mode and no K: it does not make a run mixed.
        let mut starts = section("cold-start", "none", vec![]);
        starts.k = None;
        let with_starts = build(&run("all"), &[section("decode", "lossless_k0", vec![]), starts.clone()]);
        assert_eq!((with_starts["mode"].as_str(), with_starts["k"].as_u64()), (Some("lossless_k0"), Some(0)));
        let only_starts = build(&run("cold-start"), &[starts]);
        assert_eq!((only_starts["mode"].as_str(), only_starts["k"].is_null()), (Some("none"), true));
        assert_eq!(all["suites"]["soak"]["passes"], json!([1, 2]));
        assert_eq!(all["suites"]["decode"]["mode"], "lossless_k0");
        assert_eq!(all["gates"][0]["suite"], "decode");
        assert!(all.get("passes").is_none());
        let md = markdown(&all, &[section("decode", "lossless_k0", vec![])], None);
        assert!(md.starts_with("# sparkplug bench — suite `all`") && md.contains("## Suite `decode`") && md.contains("| mode | mixed · k 0 |"), "{md}");
        assert!(md.contains("| load average | 3.25 before · — after |"), "{md}");
    }

    #[test]
    fn a_run_that_ended_early_says_why_and_has_not_passed() {
        let gate = |v: f64| Gate::new("G-D0", "t", vec![Criterion::new("decode", v, Cmp::AtLeast, 60.0, "tok/s")]);
        let of = |suite: &'static str, sections: &[Section], why: Option<&Fail>| build(&Run { incomplete: why, ..run(suite) }, sections);
        let (passed, failed) = (section("decode", "lossless_k0", vec![gate(61.0)]), section("decode", "lossless_k0", vec![gate(59.0)]));
        let why = Fail::new(6, "cold-start: no such file |\nor folder");
        let whole = of("all", std::slice::from_ref(&passed), None);
        assert_eq!((whole["verdict"].as_str(), whole.get("incomplete")), (Some("pass"), None));
        let cut = of("all", std::slice::from_ref(&passed), Some(&why));
        assert_eq!((cut["verdict"].as_str(), cut["gates"][0]["verdict"].as_str()), (Some("not_judged"), Some("pass")), "the gates it did not get to");
        assert_eq!(cut["incomplete"], json!({"exit_code": 6, "why": "cold-start: no such file |\nor folder"}));
        assert_eq!(of("all", &[failed], Some(&why))["verdict"], "fail");
        assert_eq!(of("all", &[section("prefill", "none", vec![])], Some(&why))["verdict"], "not_judged", "and not `none`");
        // One K of several: the suite is found where the whole run has it.
        let one_k = of("decode", &[section("decode-k0", "lossless_k0", vec![])], Some(&why));
        assert!(one_k["suites"]["decode-k0"]["passes"].is_array() && one_k.get("passes").is_none(), "{one_k}");
        let row = "| incomplete | cold-start: no such file \\| or folder (exit code 6) |\n";
        assert!(markdown(&cut, &[passed], None).contains(row) && !markdown(&whole, &[], None).contains("incomplete"));
        let differs = |old: &Value, new: &Value| compare(old, new, "saved.json").differences.into_iter().find(|d| d.starts_with("incomplete"));
        assert_eq!(differs(&cut, &whole), Some("incomplete: cold-start: no such file |\nor folder → —".into()));
        assert_eq!((differs(&cut, &cut), differs(&whole, &whole)), (None, None));
    }

    #[test]
    fn a_comparison_lists_what_differs_and_the_deltas() {
        let old = build(&run("decode"), &[section("decode", "lossless_k0", vec![])]);
        let mut now = section("decode", "speculative", vec![]);
        now.metrics = vec![("decode.warm.decode_tok_s".into(), 123.0), ("decode.warm.new".into(), 1.0)];
        let mut r = run("decode");
        r.config = json!({"max_tokens": 128, "engine": {"router_min_k": 6}});
        let new = build(&r, &[now]);
        let c = compare(&old, &new, "saved.json");
        assert!(!c.comparable, "a speculative number is not held against a lossless one");
        assert!(c.differences.contains(&"mode: lossless_k0 → speculative".to_string()), "{:?}", c.differences);
        assert!(c.differences.contains(&"config.max_tokens: 256 → 128".to_string()), "{:?}", c.differences);
        assert_eq!(c.table.rows, vec![vec!["decode.warm.decode_tok_s".to_string(), "61.50".into(), "123".into(), "+61.50".into(), "+100.00".into()]]);
        assert_eq!(c.json["deltas"]["decode.warm.decode_tok_s"]["delta"], 61.5);
        assert_eq!(c.json["only_now"], json!(["decode.warm.new"]));
        assert!(c.text().contains("NOT COMPARABLE"));
        // A report the M1 decode suite saved.
        let m1 = json!({"suite": "decode", "mode": "speculative", "k": 0, "backend": "reference (CPU FP32)",
                        "warm_mean": {"ttft_ms": 2.0, "tok_s_incl_ttft": 50.0, "decode_tok_s": 100.0}});
        let c = compare(&m1, &new, "m1.json");
        assert!(c.comparable);
        assert_eq!(c.json["deltas"]["decode.warm.decode_tok_s"]["delta_pct"], 23.0);
        assert!(!c.differences.iter().any(|d| d.starts_with("config.")), "no configuration to hold against: {:?}", c.differences);
    }

    /// The figures over HTTP meant something else before. In process they are what they were.
    #[test]
    fn a_report_from_before_a_figure_changed_is_not_compared_in_silence() {
        let of = |kind: &'static str| {
            let mut s = section("decode", "speculative", vec![]);
            s.target.kind = kind;
            build(&run("decode"), &[s])
        };
        let before = |kind: &'static str| {
            let mut r = of(kind);
            r.as_object_mut().unwrap().remove("figures").unwrap();
            r
        };
        let says = |old: &Value, new: &Value| compare(old, new, "saved.json").differences.iter().filter(|d| d.starts_with("figures: ")).count();
        assert_eq!((says(&before("url"), &of("url")), says(&of("url"), &of("url"))), (1, 0));
        assert_eq!((says(&before("local"), &of("local")), says(&before("local"), &of("url"))), (0, 0));
    }

    #[test]
    fn the_runtime_profile_is_on_the_headline_the_envelope_and_the_comparison() {
        let of = |profile: &str, requested: &str| {
            let mut s = section("decode", "lossless_k0", vec![]);
            (s.target.runtime_profile, s.target.runtime_profile_requested) = (Some(profile.into()), Some(requested.into()));
            s
        };
        // A target that says which profile it runs is named with it; one that does not is named as before.
        assert_eq!(of("moe", "auto").target.describe(), "backend reference (CPU FP32) · profile moe");
        assert_eq!(section("decode", "lossless_k0", vec![]).target.describe(), "backend reference (CPU FP32)");
        let moe = build(&run("decode"), &[of("moe", "auto")]);
        assert_eq!((moe["runtime_profile"].as_str(), moe["runtime_profile_requested"].as_str()), (Some("moe"), Some("auto")));
        assert_eq!((moe["target"]["runtime_profile"].as_str(), moe["target"]["runtime_profile_requested"].as_str()), (Some("moe"), Some("auto")));
        assert!(markdown(&moe, &[of("moe", "auto")], None).contains("| runtime profile | moe (requested auto) |"));
        let silent = build(&run("decode"), &[section("decode", "lossless_k0", vec![])]);
        assert!(silent["runtime_profile"].is_null() && !markdown(&silent, &[], None).contains("runtime profile"));
        // Two profiles over one artifact are a control arm and its subject: a difference that is listed, and numbers that are compared.
        let c = compare(&build(&run("decode"), &[of("dense", "dense")]), &moe, "dense.json");
        assert!(c.comparable && c.differences.contains(&"runtime_profile: dense → moe".to_string()), "{:?}", c.differences);
        assert!(compare(&silent, &moe, "url.json").differences.contains(&"runtime_profile: — → moe".to_string()));
        // A report saved before ADR-011 names no profile to hold against this one.
        let mut before = moe.clone();
        before.as_object_mut().unwrap().remove("runtime_profile");
        assert!(!compare(&before, &moe, "before.json").differences.iter().any(|d| d.starts_with("runtime_profile")));
    }

    #[test]
    fn numbers_and_dates_read_as_a_person_writes_them() {
        assert_eq!([num(60.0), num(61.54), num(0.012344), num(1234.5678), num(f64::NAN)], ["60", "61.54", "0.01234", "1235", "n/a"]);
        assert_eq!(iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso8601(951_782_400 + 86_399), "2000-02-29T23:59:59Z");
        assert_eq!(iso8601(1_797_724_800), "2026-12-20T00:00:00Z");
    }
}

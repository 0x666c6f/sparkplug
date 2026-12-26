//! What got worse between two results of the same thing: `prod-bench diff`, for a server before and
//! after a change.
//!
//! [`report::compare`] holds a candidate against a control and judges its gates. This holds a result
//! against an earlier one, setting by setting, item by item and gate by gate, and calls each of them
//! worse, better or the same. What the two did not measure in the same way is *not compared*: its
//! numbers are shown, and `--gate` does not pass over it. What changed in the server (its revision, its
//! artifact, its K) is the point of a diff, so it is listed and withholds nothing.
//!
//! A later result can hold a second measurement of a decode setting ([`crate::matrix`] takes one of
//! whatever came out slower). A rate or a latency of it is then worse only if it is worse both times.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde_json::{json, Value};

use crate::report::{self, Gate};
use crate::stats::{self, Difference};
use crate::{gsm8k, long, real_bench};

const SOLO: &str = "streams that leave the text of their prompt alone";

/// A latency is worse or better beyond this, and beyond two standard errors of the difference. The
/// rates have the study's margins ([`stats::REGRESSION_REL`] and [`stats::WIN_REL`]).
pub const LATENCY_REL: f64 = 0.05;
/// What was measured once has no standard error: its margin is wider instead.
pub const SINGLE_REL: f64 = 0.10;
/// The level of the paired tests.
pub const ALPHA: f64 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Worse,
    NotCompared,
    Better,
    Same,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Worse => "worse",
            Verdict::NotCompared => "not compared",
            Verdict::Better => "better",
            Verdict::Same => "the same",
        }
    }
}

struct Row {
    /// What was measured (`decode c4_t0_suite`, `gate G-D1`), and the number or the item of it.
    of: String,
    metric: String,
    before: String,
    after: String,
    change: String,
    verdict: Verdict,
    /// Why it was not compared, or what else there is to say.
    note: String,
    detail: Value,
}

impl Row {
    fn json(&self) -> Value {
        json!({
            "of": self.of, "metric": self.metric, "before": self.before, "after": self.after, "change": self.change,
            "verdict": self.verdict.name(), "note": self.note, "detail": self.detail,
        })
    }
}

/// The difference between two sets of results.
pub struct Diff {
    pub json: Value,
    pub markdown: String,
    /// How many are worse, not compared, better and the same, in words.
    pub summary: String,
    pub worse: usize,
    pub not_compared: usize,
    /// How many have a verdict: worse, better or the same.
    pub compared: usize,
    /// The decode settings, by key, of which a rate or a latency is worse.
    pub slower: Vec<String>,
    /// What only the later side measured.
    pub after_only: Vec<String>,
}

/// One thing a side measured: the result it is in, and the part of it (a decode setting, or all of it).
type Part<'a> = (&'a Value, &'a Value);

/// What a side measured, by name, in the order of its files.
fn measured(side: &[Value]) -> Vec<(String, Vec<Part<'_>>)> {
    let mut all: Vec<(String, Vec<Part>)> = vec![];
    let mut add = |name: String, part| match all.iter_mut().find(|(n, _)| *n == name) {
        Some((_, parts)) => parts.push(part),
        None => all.push((name, vec![part])),
    };
    for e in side {
        match e["kind"].as_str().unwrap_or_default() {
            "decode" => report::settings(e).into_iter().for_each(|s| add(format!("decode {}", s["key"].as_str().unwrap_or("?")), (e, s))),
            "long" => add(format!("long {}", e["config"]["window"]), (e, e)),
            kind @ ("gsm8k" | "needle" | "load" | "real-bench") => add(kind.into(), (e, e)),
            _ => {}
        }
    }
    all
}

fn text(v: &Value) -> String {
    match v {
        Value::Null => "—".into(),
        Value::String(s) => s.clone(),
        v => v.to_string(),
    }
}

/// The fields of the client's protocol in which two results differ, or which one does not state.
fn off_config(x: &Value, y: &Value, fields: &[&str]) -> Vec<String> {
    let same = |a: &Value, b: &Value| !a.is_null() && (a == b || a.as_f64().is_some_and(|a| b.as_f64() == Some(a)));
    let mut off: Vec<String> = vec![];
    for f in fields {
        let (a, b) = (&x["config"][*f], &y["config"][*f]);
        if !same(a, b) {
            off.push(format!("`{f}` {} before, {} after", text(a), text(b)));
        }
    }
    // A request's own K is a setting of the server like its default: it is listed with those.
    let extra = |e: &Value| {
        let mut m = e["config"]["extra_body"].as_object().cloned().unwrap_or_default();
        m.remove("x_mtp_k");
        Value::Object(m)
    };
    if extra(x) != extra(y) {
        off.push(format!("--extra-body {} before, {} after", extra(x), extra(y)));
    }
    off
}

/// The request settings that must agree for a decode comparison.
pub(crate) fn off_decode_config(before: &Value, after: &Value) -> Vec<String> {
    off_config(before, after, &["max_tokens", "ignore_eos", "warmup_passes"])
}

/// The prompts the streams of a setting sent, by fingerprint. Older results name the first one only.
pub(crate) fn prompts_of(e: &Value, s: &Value) -> Value {
    match &s["prompts_blake3_16"] {
        Value::Null => json!(vec![&e["config"]["prompt_blake3_16"]; s["concurrency"].as_u64().unwrap_or(1) as usize]),
        p => p.clone(),
    }
}

/// A percentile of every warm pass.
fn per_pass(setting: &Value, of: &str, percentile: &str) -> Vec<f64> {
    setting["passes"].as_array().into_iter().flatten().filter(|p| p["kind"] == "warm").filter_map(|p| p[of][percentile].as_f64()).collect()
}

/// The texts each stream gave over the warm passes, by fingerprint.
fn texts(setting: &Value) -> BTreeMap<u64, BTreeSet<&str>> {
    let mut m: BTreeMap<u64, BTreeSet<&str>> = BTreeMap::new();
    for s in setting["passes"].as_array().into_iter().flatten().filter(|p| p["kind"] == "warm").flat_map(|p| p["streams"].as_array().into_iter().flatten()) {
        m.entry(s["stream"].as_u64().unwrap_or(0)).or_default().extend(s["text_blake3_16"].as_str());
    }
    m
}

fn latency_verdict(d: &Difference) -> Verdict {
    match d.rel {
        _ if d.diff.abs() <= stats::SE_MULTIPLE * d.se => Verdict::Same,
        r if r > LATENCY_REL => Verdict::Worse,
        r if r < -LATENCY_REL => Verdict::Better,
        _ => Verdict::Same,
    }
}

fn rate_verdict(d: &Difference) -> Verdict {
    match d.verdict {
        stats::Verdict::Win => Verdict::Better,
        stats::Verdict::Regression => Verdict::Worse,
        stats::Verdict::Parity => Verdict::Same,
    }
}

/// Better or worse for something that is right or wrong.
fn flip(before: bool, after: bool) -> Verdict {
    match (before, after) {
        (true, false) => Verdict::Worse,
        (false, true) => Verdict::Better,
        _ => Verdict::Same,
    }
}

#[derive(Default)]
struct Rows {
    rows: Vec<Row>,
    /// What else changed: `(what, before, after)`.
    changed: Vec<(String, String, String)>,
}

impl Rows {
    fn push(&mut self, of: &str, metric: impl Into<String>, (before, after): (String, String), change: String, verdict: Verdict) -> &mut Row {
        let at = self.rows.len();
        self.rows.push(Row { of: of.into(), metric: metric.into(), before, after, change, verdict, note: String::new(), detail: Value::Null });
        &mut self.rows[at]
    }

    fn not_compared(&mut self, of: &str, metric: impl Into<String>, why: String) {
        self.push(of, metric, ("—".into(), "—".into()), "—".into(), Verdict::NotCompared).note = why;
    }

    fn changed(&mut self, what: String, before: String, after: String) {
        let line = (what, before, after);
        if line.1 != line.2 && !self.changed.contains(&line) {
            self.changed.push(line);
        }
    }

    /// One value a pass on each side, and those of a second measurement of the later one, if there was one.
    fn series(&mut self, of: &str, metric: &str, before: &[f64], after: &[f64], again: &[f64], verdict: fn(&Difference) -> Verdict) {
        if before.is_empty() && after.is_empty() {
            return;
        }
        let show = |v: &[f64]| report::pm(&json!({"mean": stats::mean(v), "sd": stats::sample_sd(v)}), 2);
        let d = stats::difference(before, after);
        let change = |d: &Difference| format!("{:+.2} %", 100.0 * d.rel);
        let row = self.push(of, metric, (show(before), show(after)), d.as_ref().map_or("—".into(), change), d.as_ref().map_or(Verdict::NotCompared, verdict));
        let Some(d) = d else {
            row.note = "needs at least 2 passes a side".into();
            return;
        };
        row.detail = json!({"before": d.control_mean, "after": d.candidate_mean, "rel": d.rel, "se": d.se});
        if let Some(second) = stats::difference(before, again).filter(|_| row.verdict == Verdict::Worse) {
            row.verdict = if verdict(&second) == Verdict::Worse { Verdict::Worse } else { Verdict::Same };
            row.note = format!("measured once more: {} ({})", show(again), change(&second));
            row.detail["again"] = json!({"after": second.candidate_mean, "rel": second.rel, "se": second.se});
        }
    }

    /// Items that are right or wrong, paired. `judged` is what the counts say by themselves.
    fn paired(&mut self, of: &str, metric: &str, sides: (String, String), lost: Vec<String>, gained: Vec<String>, judged: Option<(Verdict, String)>) {
        let (l, g) = (lost.len(), gained.len());
        let p = stats::mcnemar_exact(l as u64, g as u64);
        let ids = |ids: &[String]| match ids.len() {
            0 => String::new(),
            n => format!(" ({}{})", ids[..n.min(12)].join(", "), if n > 12 { ", …" } else { "" }),
        };
        let change = format!("lost {l}{}, gained {g}{}, p = {p:.4}", ids(&lost), ids(&gained));
        let tested = match l.cmp(&g) {
            std::cmp::Ordering::Greater if p < ALPHA => Verdict::Worse,
            std::cmp::Ordering::Less if p < ALPHA => Verdict::Better,
            _ => Verdict::Same,
        };
        let (verdict, note) = judged.filter(|_| tested != Verdict::Worse).unwrap_or((tested, String::new()));
        let row = self.push(of, metric, sides, change, verdict);
        row.note = note;
        row.detail = json!({"lost": lost, "gained": gained, "exact_two_sided_p": p});
    }

    /// Requests that failed: any more than before is worse.
    fn failures(&mut self, of: &str, before: u64, after: u64) {
        if before + after > 0 {
            let verdict = match after.cmp(&before) {
                std::cmp::Ordering::Greater => Verdict::Worse,
                std::cmp::Ordering::Less => Verdict::Better,
                std::cmp::Ordering::Equal => Verdict::Same,
            };
            self.push(of, "failed requests", (before.to_string(), after.to_string()), format!("{:+}", after as i64 - before as i64), verdict);
        }
    }

    /// Questions with one right answer, matched by prompt.
    fn answers(&mut self, of: &str, x: &Value, y: &Value) {
        let cases = |e: &Value| e["results"]["cases"].as_array().cloned().unwrap_or_default();
        let show = |c: &Value| match c["error"].as_str() {
            _ if c["passed"] == true => "pass".into(),
            Some(error) => format!("**FAIL**: {}", report::cell(error, 60)),
            None => format!("**FAIL**: `{}`", report::cell(c["answer"].as_str().unwrap_or_default().trim(), 40)),
        };
        let after = cases(y);
        for c in cases(x) {
            let project = c["project"].as_str().map(|p| format!("{p}, ")).unwrap_or_default();
            let metric = format!("{project}depth {}", c["depth"]);
            if let Some(d) = after.iter().find(|d| d["prompt_blake3_16"] == c["prompt_blake3_16"]) {
                self.push(of, metric, (show(&c), show(d)), "—".into(), flip(c["passed"] == true, d["passed"] == true));
            } else {
                self.not_compared(of, metric, "this question was asked before only".into());
            }
        }
    }

    /// A decode setting. Like every one of these, it returns what keeps the two from being compared.
    fn decode(&mut self, of: &str, x: Part, y: Part) -> Vec<String> {
        let mut off = off_decode_config(x.0, y.0);
        if prompts_of(x.0, x.1) != prompts_of(y.0, y.1) {
            off.push("the streams did not send the same prompts".into());
        }
        let (a, b) = (&x.1["summary"], &y.1["summary"]);
        for (side, s) in [("before", a), ("after", b)] {
            if s["conformance"]["ok"] != true {
                let notes: Vec<&str> = s["conformance"]["notes"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
                off.push(format!("the passes {side} did not follow the protocol ({})", notes.join("; ")));
            }
        }
        // A setting of a sweep over K is named after its K, so it must be what a server makes of that K.
        for (side, (e, s)) in [("before", x), ("after", y)] {
            off.extend(report::off_asked_k(e, s).filter(|_| !s["k"].is_null()).map(|why| format!("{side}: {why}")));
        }
        // The reference can also be the complete result of an earlier matrix.
        if let Err(why) = report::repeat(x.0, x.1) {
            off.push(format!("before: {why}"));
        }
        let again = match report::repeat(y.0, y.1) {
            Ok(again) => again.unwrap_or(&Value::Null),
            Err(why) => {
                off.push(why);
                &Value::Null
            }
        };
        self.rates(of, a, b, &again["summary"]);
        for (metric, field, percentile) in [("TTFT p50, ms", "ttft_ms", "p50"), ("ITL p50, ms", "itl_ms", "p50"), ("ITL p99, ms", "itl_ms", "p99")] {
            let of_passes = |s: &Value| per_pass(s, field, percentile);
            self.series(of, metric, &of_passes(x.1), &of_passes(y.1), &of_passes(again), latency_verdict);
        }
        // Greedy streams are held to the text their prompt gets alone. Only sparkplug promises it, and a
        // wrong text is no noise: once is enough.
        let share = |s: &Value| s["differing"].as_f64().unwrap_or(0.0) / s["streams"].as_f64().unwrap_or(1.0).max(1.0);
        let alone_a = &a["as_solo"];
        let repeated = y.0["results"]["again"].as_array().into_iter().flatten().filter(|s| s["key"] == y.1["key"]);
        let alone_b = repeated.map(|s| &s["summary"]["as_solo"]).chain([&b["as_solo"]]).max_by(|a, b| share(a).total_cmp(&share(b))).unwrap();
        if alone_a.is_object() && alone_b.is_object() && [x.0, y.0].iter().all(|e| e["target"]["server"] == "sparkplug") {
            let verdict = match share(alone_b).total_cmp(&share(alone_a)) {
                std::cmp::Ordering::Greater => Verdict::Worse,
                std::cmp::Ordering::Less => Verdict::Better,
                std::cmp::Ordering::Equal => Verdict::Same,
            };
            let show = |s: &Value| format!("{} of {}", s["differing"], s["streams"]);
            let row = self.push(of, SOLO, (show(alone_a), show(alone_b)), "—".into(), verdict);
            row.note = alone_b["first"].as_str().unwrap_or_default().into();
        }
        self.decoding(of, a, b);
        let tokens = |s: &Value| s["conformance"]["prompt_tokens"].to_string();
        self.changed(format!("{of}: prompt tokens"), tokens(a), tokens(b));
        if x.1["temperature"].as_f64() == Some(0.0) && off.is_empty() {
            let (ta, tb) = (texts(x.1), texts(y.1));
            let moved = ta.iter().filter(|(i, t)| tb.get(i) != Some(t)).count();
            if moved > 0 {
                self.changed(format!("{of}: greedy text"), "—".into(), format!("another one in {moved} of {} streams", ta.len()));
            }
        }
        off
    }

    fn rates(&mut self, of: &str, a: &Value, b: &Value, again: &Value) {
        for (metric, field) in [("decode tok/s", "decode_tok_s"), ("tok/s incl. TTFT", "tok_s_incl_ttft")] {
            self.series(of, metric, &report::values(&a[field]), &report::values(&b[field]), &report::values(&again[field]), rate_verdict);
        }
    }

    /// How the server decoded, by its own counters.
    fn decoding(&mut self, of: &str, a: &Value, b: &Value) {
        let modes = |s: &Value| s["modes"].as_array().into_iter().flatten().filter_map(Value::as_str).collect::<Vec<_>>().join(" and ");
        self.changed(format!("{of}: mode"), modes(a), modes(b));
        let moved = |field: &str, by: f64| match (a[field].as_f64(), b[field].as_f64()) {
            (Some(x), Some(y)) => (x - y).abs() > by,
            (x, y) => x != y,
        };
        if moved("drafts_per_step", 0.05) {
            let show = |s: &Value| report::num(s["drafts_per_step"].as_f64(), 2);
            self.changed(format!("{of}: drafts/step"), show(a), show(b));
        }
        if moved("acceptance", 0.01) {
            let show = |s: &Value| report::pct(s["acceptance"].as_f64());
            self.changed(format!("{of}: MTP acceptance"), show(a), show(b));
        }
    }

    fn gsm8k(&mut self, of: &str, x: &Value, y: &Value) -> Vec<String> {
        let mut off = off_config(x, y, &["dataset_blake3_16", "concurrency", "max_tokens", "temperature"]);
        let rows = |e: &Value| e["results"]["rows"].as_array().cloned().unwrap_or_default();
        let p = match gsm8k::pair(&rows(x), &rows(y)) {
            Ok(p) => p,
            Err(e) => {
                off.push(e);
                return off;
            }
        };
        if p.only_control.len() + p.only_candidate.len() > 0 {
            off.push(format!("{} item(s) before only, {} after only", p.only_control.len(), p.only_candidate.len()));
        }
        let count = |e: &Value, k: &str| e["results"]["summary"][k].as_u64().unwrap_or(0);
        let floor = gsm8k::GATE_MIN_CORRECT;
        let fell = (p.items == gsm8k::GATE_ITEMS && p.control_correct >= floor && p.candidate_correct < floor)
            .then(|| (Verdict::Worse, format!("below the floor of {floor} of G-Q1")));
        let ids = |v: &[u64]| v.iter().map(u64::to_string).collect::<Vec<_>>();
        let sides = (format!("{} of {}", p.control_correct, p.items), format!("{} of {}", p.candidate_correct, p.items));
        self.paired(of, "correct", sides, ids(&p.lost), ids(&p.gained), fell);
        self.failures(of, count(x, "errors"), count(y, "errors"));
        self.changed(format!("{of}: answers cut off"), count(x, "truncated_count").to_string(), count(y, "truncated_count").to_string());
        off
    }

    fn long(&mut self, of: &str, x: &Value, y: &Value) -> Vec<String> {
        self.answers(of, x, y);
        // The first question pays for the prefill, unless the archives were in the cache already.
        let cached = |e: &Value| e["results"]["cases"][0]["cached_tokens"].as_u64();
        if let (Some(a), Some(b)) = (long::first_ttft(x), long::first_ttft(y)) {
            let rel = b / a - 1.0;
            let verdict = match rel {
                _ if cached(x).is_none() || cached(x) != cached(y) => Verdict::NotCompared,
                r if r > SINGLE_REL => Verdict::Worse,
                r if r < -SINGLE_REL => Verdict::Better,
                _ => Verdict::Same,
            };
            let row = self.push(of, "TTFT of the first question, s", (format!("{a:.2}"), format!("{b:.2}")), format!("{:+.2} %", 100.0 * rel), verdict);
            if verdict == Verdict::NotCompared {
                row.note = match (cached(x), cached(y)) {
                    (Some(before), Some(after)) => format!("{before} prompt tokens were cached before, {after} after"),
                    _ => "missing cached token count for the first question".into(),
                };
            }
            row.detail = json!({"before": a, "after": b, "rel": rel});
        }
        let (a, b) = (&x["results"]["decode"], &y["results"]["decode"]);
        match (a["error"].as_str(), b["error"].as_str()) {
            (None, None) => {
                self.rates(of, &a["summary"], &b["summary"], &Value::Null);
                self.decoding(of, &a["summary"], &b["summary"]);
            }
            (a, b) => {
                let show = |e: Option<&str>| e.map_or("ran".into(), |e| format!("**FAIL**: {}", report::cell(e, 60)));
                self.push(of, "decode passes", (show(a), show(b)), "—".into(), flip(a.is_none(), b.is_none()));
            }
        }
        off_config(x, y, &["max_tokens", "temperature"])
    }

    /// Any number of runs a side: a task counts as passed when most of a side's runs pass it.
    fn real_bench(&mut self, of: &str, x: &[Part], y: &[Part]) -> Vec<String> {
        let (x, y) = (x.iter().map(|p| p.0).collect::<Vec<_>>(), y.iter().map(|p| p.0).collect::<Vec<_>>());
        let mut off: Vec<String> = vec![];
        for r in x.iter().chain(&y) {
            let mut why = off_config(x[0], r, &["suite_fingerprint", "max_tokens", "temperature", "concurrency"]);
            if !real_bench::tasks(r).keys().eq(real_bench::tasks(x[0]).keys()) {
                why.push("not the same tasks".into());
            }
            why.retain(|w| !off.contains(w));
            off.extend(why);
        }
        let (a, b) = (real_bench::majority(&x), real_bench::majority(&y));
        let differ = |was: bool| a.iter().filter(|(id, ok)| **ok == was && b.get(*id) == Some(&!was)).map(|(id, _)| id.to_string()).collect::<Vec<_>>();
        let (ma, mb) = (real_bench::median(&x), real_bench::median(&y));
        let margin = real_bench::GATE_MARGIN;
        let judged = if mb + margin < ma {
            Some((Verdict::Worse, format!("more than {margin} tasks fewer")))
        } else {
            (ma + margin < mb).then(|| (Verdict::Better, format!("more than {margin} tasks more")))
        };
        let show = |runs: &[&Value], median: u64| match runs {
            [r] => format!("{median} of {}", real_bench::count(r, "n")),
            _ => format!("median {median} of {} runs", runs.len()),
        };
        self.paired(of, "tasks passed", (show(&x, ma), show(&y, mb)), differ(true), differ(false), judged);
        let failed = |runs: &[&Value]| runs.iter().map(|r| real_bench::count(r, "errors")).sum();
        self.failures(of, failed(&x), failed(&y));
        off
    }

    /// The gates both sides carry, judged by the rules of this version. A gate that several results of
    /// a side carry is worth its worst verdict.
    fn gates(&mut self, before: &[Value], after: &[Value]) {
        use report::Verdict::{Fail, NotJudged, Pass};
        let rank = |g: &Gate| [Fail, NotJudged, Pass].iter().position(|v| *v == g.verdict);
        let worst = |side: &[Value]| {
            let mut m: BTreeMap<&'static str, Gate> = BTreeMap::new();
            for g in report::all_gates(side) {
                if m.get(g.id).is_none_or(|h| rank(&g) < rank(h)) {
                    m.insert(g.id, g);
                }
            }
            m
        };
        let after = worst(after);
        for (id, a) in &worst(before) {
            let Some(b) = after.get(id) else { continue };
            let verdict = match (a.verdict, b.verdict) {
                (NotJudged, NotJudged) => continue,
                (Pass, Fail) => Verdict::Worse,
                (Fail | NotJudged, Pass) => Verdict::Better,
                (NotJudged, Fail) | (_, NotJudged) => Verdict::NotCompared,
                (Pass, Pass) | (Fail, Fail) => Verdict::Same,
            };
            let show = |g: &Gate| format!("{} ({})", g.verdict.name(), report::cell(&g.value, 60));
            let row = self.push(&format!("gate {id}"), "", (show(a), show(b)), "—".into(), verdict);
            if verdict == Verdict::NotCompared {
                let (side, g) = if b.verdict == NotJudged { ("after", b) } else { ("before", a) };
                row.note = format!("not judged {side}: {}", g.reason.as_deref().unwrap_or("?"));
            }
        }
    }

    /// What the server says of itself, and the revision of this tool.
    fn server(&mut self, x: &Value, y: &Value) {
        fn leaves(name: &str, v: &Value, out: &mut BTreeMap<String, String>) {
            match v {
                Value::Object(m) => m.iter().for_each(|(k, v)| leaves(&if name.is_empty() { k.clone() } else { format!("{name}.{k}") }, v, out)),
                Value::Null => {}
                v => drop(out.insert(name.into(), text(v))),
            }
        }
        let of = |e: &Value| {
            let mut m = BTreeMap::new();
            leaves("", &e["target"], &mut m);
            m.retain(|k, _| !matches!(k.as_str(), "url" | "x_sparkplug.mtp_k"));
            m.insert("x_mtp_k of the requests".into(), text(&e["config"]["extra_body"]["x_mtp_k"]));
            m.insert("prod-bench".into(), text(&e["git_sha"]));
            m
        };
        let (a, b) = (of(x), of(y));
        let get = |m: &BTreeMap<String, String>, k: &str| m.get(k).cloned().unwrap_or("—".into());
        for k in a.keys().chain(b.keys()) {
            self.changed(k.clone(), get(&a, k), get(&b, k));
        }
    }
}

/// `after` against `before`, both as [`report::load`] reads them.
pub fn diff(before: &[Value], after: &[Value]) -> Diff {
    let (a, b) = (measured(before), measured(after));
    let mut t = Rows::default();
    for (name, x) in &a {
        let Some((_, y)) = b.iter().find(|(n, _)| n == name) else {
            t.not_compared(name, "", "measured before only".into());
            continue;
        };
        let from = t.rows.len();
        t.server(x[0].0, y[0].0);
        let off = match (x[0].0["kind"].as_str().unwrap_or_default(), &x[..], &y[..]) {
            ("real-bench", x, y) => t.real_bench(name, x, y),
            ("decode", [x], [y]) => t.decode(name, *x, *y),
            ("gsm8k", [x], [y]) => t.gsm8k(name, x.0, y.0),
            ("needle", [x], [y]) => {
                t.answers(name, x.0, y.0);
                off_config(x.0, y.0, &["max_tokens", "temperature", "seed"])
            }
            ("long", [x], [y]) => t.long(name, x.0, y.0),
            // Each rate is measured once, and nothing says how much of a difference is chance.
            ("load", ..) => vec!["a rate is measured once: `compare` puts the two side by side, without a verdict".into()],
            _ => vec![format!("{} results before and {} after: name one of each", x.len(), y.len())],
        };
        if !off.is_empty() {
            if t.rows.len() == from {
                t.not_compared(name, "", String::new());
            }
            for r in &mut t.rows[from..] {
                if r.metric != SOLO || r.verdict != Verdict::Worse {
                    (r.verdict, r.note) = (Verdict::NotCompared, off.join("; "));
                }
            }
        }
    }
    t.gates(before, after);
    let only_after: Vec<&str> = b.iter().map(|(n, _)| n.as_str()).filter(|n| !a.iter().any(|(m, _)| m == n)).collect();
    render(before, after, &t, &only_after)
}

fn render(before: &[Value], after: &[Value], t: &Rows, only_after: &[&str]) -> Diff {
    const ORDER: [Verdict; 4] = [Verdict::Worse, Verdict::NotCompared, Verdict::Better, Verdict::Same];
    let of = |v: Verdict| t.rows.iter().filter(move |r| r.verdict == v);
    let summary = ORDER.map(|v| format!("{} {}", of(v).count(), v.name())).join(", ");
    let started = |side: &[Value]| side.iter().filter_map(|e| e["started_unix"].as_u64()).filter(|t| *t > 0).min();
    let apart = started(before).zip(started(after)).map(|(a, b)| (b as f64 - a as f64) / 3600.0);

    let (la, lb) = (report::label_of(before), report::label_of(after));
    let mut md = format!("# prod-bench diff — {lb} (after) against {la} (before)\n\n");
    for (name, side) in [("Before", before), ("After", after)] {
        if let Some(e) = side.iter().find(|e| e["target"]["url"].is_string()) {
            let _ = writeln!(md, "{name}: {}  ", report::target_line(e));
        }
    }
    if let Some(h) = apart {
        let swapped = if h < 0.0 { " **The result given as *after* is the older one.**" } else { "" };
        let _ = writeln!(md, "Measured {:.1} h apart.{swapped}", h.abs());
    }
    let _ = writeln!(md, "\n**{summary}.**");
    if !only_after.is_empty() {
        let _ = writeln!(md, "\nMeasured after only: {}.", only_after.join(", "));
    }
    let table = |md: &mut String, v: Verdict, title: &str, last: &str| {
        if of(v).next().is_none() {
            return;
        }
        let _ = writeln!(md, "\n## {title}\n\n| | | before | after | change | {last} |\n|---|---|---|---|---|---|");
        for r in of(v) {
            let _ = writeln!(md, "| {} | {} | {} | {} | {} | {} |", r.of, r.metric, r.before, r.after, r.change, report::cell(&r.note, 240));
        }
    };
    table(&mut md, Verdict::Worse, "Worse", "note");
    table(&mut md, Verdict::NotCompared, "Not compared", "why");
    if !t.changed.is_empty() {
        let _ = writeln!(md, "\n## What changed besides\n\n| | before | after |\n|---|---|---|");
        for (what, a, b) in &t.changed {
            let _ = writeln!(md, "| {what} | {} | {} |", report::cell(a, 80), report::cell(b, 80));
        }
    }
    table(&mut md, Verdict::Better, "Better", "note");
    table(&mut md, Verdict::Same, "The same", "note");
    let _ = writeln!(
        md,
        "\nWorse and better are beyond two standard errors of the difference and beyond a margin: {:.0} % down and {:.0} % up for a rate, \
         {:.0} % for a latency; {:.0} % alone for what was measured once. Paired items take an exact McNemar p < {ALPHA}.",
        100.0 * stats::REGRESSION_REL,
        100.0 * stats::WIN_REL,
        100.0 * LATENCY_REL,
        100.0 * SINGLE_REL
    );

    let side = |s: &[Value], label: &str| json!({"label": label, "target": s.first().map(|e| e["target"].clone()), "started_unix": started(s)});
    let json = json!({
        "tool": report::TOOL, "version": env!("CARGO_PKG_VERSION"), "git_sha": report::GIT_SHA, "kind": "diff", "summary": summary,
        "before": side(before, &la), "after": side(after, &lb), "rows": t.rows.iter().map(Row::json).collect::<Vec<_>>(),
        "changed": t.changed.iter().map(|(what, a, b)| json!({"what": what, "before": a, "after": b})).collect::<Vec<_>>(), "after_only": only_after,
    });
    let (worse, not_compared) = (of(Verdict::Worse).count(), of(Verdict::NotCompared).count());
    // Only what is measured pass by pass has a standard error.
    let mut slower: Vec<String> =
        of(Verdict::Worse).filter(|r| r.detail["se"].is_number()).filter_map(|r| r.of.strip_prefix("decode ").map(str::to_string)).collect();
    slower.dedup();
    let after_only = only_after.iter().map(|s| s.to_string()).collect();
    Diff { json, markdown: md, summary, worse, not_compared, compared: t.rows.len() - not_compared, slower, after_only }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A c1 result at temperature 0 that passes G-D1, with these rates and latencies in its passes.
    fn decode(rate: [f64; 3], latency: [f64; 3]) -> Value {
        let series = json!({"values": rate, "mean": stats::mean(&rate), "sd": stats::sample_sd(&rate)});
        let pass = |l: f64| {
            let d = json!({"p50": l, "p99": 2.0 * l});
            json!({"kind": "warm", "ttft_ms": d, "itl_ms": d, "streams": [{"stream": 0, "text_blake3_16": "aa"}]})
        };
        let summary = json!({
            "warm_passes": 5, "tok_s_incl_ttft": series, "decode_tok_s": series, "drafts_per_step": 1.98, "acceptance": 0.6, "modes": ["speculative"],
            "as_solo": null, "conformance": {"ok": true, "usage_reported": true, "prompt_tokens": [crate::prompts::BENCH_PROMPT_TOKENS], "notes": []},
        });
        let bench = crate::prompts::BENCH_PROMPT_BLAKE3_16;
        let setting = json!({"key": "c1_t0", "concurrency": 1, "temperature": 0.0, "prompts_blake3_16": [bench], "summary": summary, "passes": latency.map(pass).to_vec()});
        let build = json!({"git_sha": "one"});
        json!({
            "tool": "prod-bench", "git_sha": "tool", "kind": "decode", "label": "sparkplug", "started_unix": 7200,
            "target": {"url": "http://h:1", "model": "m", "server": "sparkplug", "mtp_k": 2, "build_info": build,
                       "x_sparkplug": {"arch": report::GATE_ARCH, "recipe": report::GATE_RECIPE}},
            "config": {"warmup_passes": 1, "warm_passes": 5, "seeds": report::GATE_SEEDS, "max_tokens": 256, "ignore_eos": true, "prompts": "same",
                       "prompt_blake3_16": bench, "extra_body": {}},
            "results": {"settings": [setting]},
        })
    }

    const FLAT: [f64; 3] = [99.9, 100.0, 100.1];

    fn around(mean: f64) -> [f64; 3] {
        FLAT.map(|x| x - 100.0 + mean)
    }

    /// The verdict on one row of a diff, with its change and its note.
    fn row(d: &Diff, of: &str, metric: &str) -> (String, String, String) {
        let r = d.json["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["of"] == of && r["metric"] == metric)
            .unwrap_or_else(|| panic!("{of} {metric}: {}", d.markdown));
        let text = |k: &str| r[k].as_str().unwrap().to_string();
        (text("verdict"), text("change"), text("note"))
    }

    fn with(mut e: Value, at: &str, v: Value) -> Value {
        *e.pointer_mut(at).unwrap_or_else(|| panic!("{at}")) = v;
        e
    }

    #[test]
    fn a_rate_or_a_latency_changes_beyond_its_margin_and_its_noise() {
        let before = [decode(FLAT, FLAT)];
        let verdict = |after: Value, metric: &str| row(&diff(&before, &[after]), "decode c1_t0", metric).0;
        for (mean, want) in [(98.5, "worse"), (99.5, "the same"), (101.5, "the same"), (102.5, "better")] {
            assert_eq!(verdict(decode(around(mean), FLAT), "decode tok/s"), want, "{mean} tok/s");
            assert_eq!(verdict(decode(around(mean), FLAT), "tok/s incl. TTFT"), want, "{mean} tok/s");
        }
        assert_eq!(verdict(decode([90.0, 96.0, 102.0], FLAT), "decode tok/s"), "the same", "−4 % in a noise of 6 %");
        for (mean, want) in [(106.0, "worse"), (104.0, "the same"), (96.0, "the same"), (94.0, "better")] {
            for metric in ["TTFT p50, ms", "ITL p50, ms", "ITL p99, ms"] {
                assert_eq!(verdict(decode(FLAT, around(mean)), metric), want, "{metric}: {mean} ms");
            }
        }
        let one = |e: Value| with(e, "/results/settings/0/summary/decode_tok_s/values", json!([50.0]));
        let d = diff(&before, &[one(decode(FLAT, FLAT))]);
        assert_eq!(row(&d, "decode c1_t0", "decode tok/s"), ("not compared".into(), "—".into(), "needs at least 2 passes a side".into()));
    }

    #[test]
    fn a_setting_measured_twice_is_slower_only_if_it_is_slower_both_times() {
        let after = |first: f64, second: f64| {
            let mut e = decode(around(first), FLAT);
            e["results"]["again"] = decode(around(second), FLAT)["results"]["settings"].clone();
            e
        };
        let judge = |first: f64, second: f64| {
            let d = diff(&[decode(FLAT, FLAT)], &[after(first, second)]);
            (row(&d, "decode c1_t0", "decode tok/s"), d.slower)
        };
        let one = ["c1_t0".to_string()];
        assert_eq!(judge(97.0, 96.0), (("worse".into(), "-3.00 %".into(), "measured once more: 96.00 ± 0.10 (-4.00 %)".into()), one.to_vec()));
        assert_eq!(judge(97.0, 99.5), (("the same".into(), "-3.00 %".into(), "measured once more: 99.50 ± 0.10 (-0.50 %)".into()), vec![]));
        assert_eq!(judge(99.5, 90.0).0 .0, "the same", "what was not slower is not looked at again");
        for (field, value) in [
            ("/summary/conformance/ok", json!(false)),
            ("/summary/conformance/usage_reported", json!(false)),
            ("/summary/conformance/prompt_tokens", json!([1])),
            ("/summary/warm_passes", json!(4)),
            ("/summary/decode_tok_s/values", json!([99.4, 99.6])),
            ("/summary/modes", json!([])),
            ("/summary/drafts_per_step", json!(0)),
            ("/prompts_blake3_16", json!(["other"])),
            ("/passes", json!([])),
            ("/k", json!(1)),
            ("/concurrency", json!(2)),
            ("/temperature", json!(0.6)),
            ("/key", json!("orphan")),
        ] {
            let mut bad = after(97.0, 99.5);
            let repeat = &mut bad["results"]["again"][0];
            if field == "/k" {
                repeat["k"] = value;
            } else {
                *repeat.pointer_mut(field).unwrap() = value;
            }
            let d = diff(&[decode(FLAT, FLAT)], &[bad]);
            assert_eq!(row(&d, "decode c1_t0", "decode tok/s").0, "not compared", "{field}: {}", d.markdown);
        }
        let mut bad = after(97.0, 99.5);
        let repeat = &bad["results"]["again"][0];
        bad["results"]["again"] = json!([repeat, repeat]);
        assert!(diff(std::slice::from_ref(&bad), &[decode(FLAT, FLAT)]).not_compared > 0);
        assert!(diff(&[decode(FLAT, FLAT)], &[bad]).not_compared > 0);
        // A wrong text is no noise.
        let solo = |differing: u64| json!({"streams": 6, "differing": differing, "first": null});
        let mut e = with(after(100.0, 100.0), "/results/settings/0/summary/as_solo", solo(0));
        e["results"]["again"][0]["summary"]["as_solo"] = solo(1);
        let before = with(decode(FLAT, FLAT), "/results/settings/0/summary/as_solo", solo(0));
        let d = diff(&[before], &[e]);
        assert_eq!(row(&d, "decode c1_t0", "streams that leave the text of their prompt alone").0, "worse");
        assert!(d.slower.is_empty(), "and measuring it again would not make it right");
    }

    #[test]
    fn a_setting_named_after_a_k_must_have_run_at_it() {
        let at = |k: Value, drafts: f64| {
            let mut e = decode(FLAT, FLAT);
            let s = &mut e["results"]["settings"][0];
            (s["k"], s["summary"]["drafts_per_step"]) = (k, json!(drafts));
            e
        };
        let judge = |after: Value| row(&diff(&[at(json!(1), 0.99)], &[after]), "decode c1_t0", "decode tok/s");
        assert_eq!(judge(at(json!(1), 0.98)).0, "the same");
        assert_eq!(judge(at(json!(1), 1.98)).2, "after: the server drafted 1.98 tokens a step, not 1");
        // How many drafts a batch gets for K = 2 is the engine's to decide: a new rule is held against the old one.
        let batch = |drafts: f64| with(at(json!(2), drafts), "/results/settings/0/concurrency", json!(8));
        let d = diff(&[batch(1.98)], &[with(batch(1.01), "/results/settings/0/key", json!("c1_t0"))]);
        assert_eq!((d.worse, d.not_compared), (0, 0), "{}", d.markdown);
        assert!(d.markdown.contains("decode c1_t0: drafts/step") && d.markdown.contains("1.98") && d.markdown.contains("1.01"), "{}", d.markdown);
    }

    #[test]
    fn the_same_result_twice_has_nothing_worse_and_nothing_left_out() {
        let e = [decode(around(112.0), FLAT)];
        let d = diff(&e, &e);
        assert_eq!((d.worse, d.not_compared, d.compared), (0, 0, 6), "five numbers and G-D1: {}", d.markdown);
        assert_eq!(d.summary, "0 worse, 0 not compared, 0 better, 6 the same");
        assert!(!d.markdown.contains("What changed besides"), "{}", d.markdown);
        assert_eq!((diff(&[], &e).compared, diff(&[], &e).json["after_only"].clone()), (0, json!(["decode c1_t0"])));
    }

    #[test]
    fn what_was_measured_in_another_way_is_not_compared() {
        let good = || decode(FLAT, FLAT);
        let (config, setting) = ("/config", "/results/settings/0");
        let changes = [
            (format!("{config}/max_tokens"), json!(128), "`max_tokens` 256 before, 128 after"),
            (format!("{config}/max_tokens"), Value::Null, "`max_tokens` 256 before, — after"),
            (format!("{config}/ignore_eos"), json!(false), "`ignore_eos` true before, false after"),
            (format!("{config}/warmup_passes"), json!(0), "`warmup_passes` 1 before, 0 after"),
            (format!("{config}/extra_body"), json!({"top_p": 0.5}), "--extra-body {} before, {\"top_p\":0.5} after"),
            (format!("{setting}/prompts_blake3_16"), json!(["other"]), "the streams did not send the same prompts"),
            (format!("{setting}/summary/conformance"), json!({"ok": false, "notes": ["short"]}), "the passes after did not follow the protocol (short)"),
        ];
        for (at, v, why) in changes {
            let d = diff(&[good()], &[with(decode(around(50.0), FLAT), &at, v)]);
            let (verdict, change, note) = row(&d, "decode c1_t0", "decode tok/s");
            assert_eq!((verdict.as_str(), change.as_str(), note.as_str()), ("not compared", "-50.00 %", why));
            assert_eq!(d.worse, 0, "{}", d.markdown);
        }
        // An older result names its prompt in the configuration only.
        let old = with(good(), "/results/settings/0/prompts_blake3_16", Value::Null);
        assert_eq!(diff(&[old], &[good()]).not_compared, 0);
        // What one side did not measure, or measured twice.
        assert_eq!(row(&diff(&[good()], &[]), "decode c1_t0", ""), ("not compared".into(), "—".into(), "measured before only".into()));
        assert_eq!(row(&diff(&[good()], &[good(), good()]), "decode c1_t0", "").2, "1 results before and 2 after: name one of each");
    }

    #[test]
    fn what_changed_in_the_server_is_listed_and_withholds_nothing() {
        let mut after = decode(around(80.0), FLAT);
        after["started_unix"] = json!(3600);
        after["config"]["extra_body"]["x_mtp_k"] = json!(0);
        after["target"]["build_info"]["git_sha"] = json!("two");
        let s = &mut after["results"]["settings"][0];
        (s["summary"]["modes"], s["summary"]["drafts_per_step"], s["summary"]["acceptance"]) = (json!(["lossless_k0"]), json!(0.0), Value::Null);
        s["passes"][1]["streams"][0]["text_blake3_16"] = json!("bb");
        s["summary"]["conformance"]["prompt_tokens"] = json!([5621]);
        let d = diff(&[decode(FLAT, FLAT)], &[after]);
        assert_eq!(row(&d, "decode c1_t0", "decode tok/s").0, "worse");
        for line in [
            "| build_info.git_sha | one | two |",
            "| x_mtp_k of the requests | — | 0 |",
            "| decode c1_t0: mode | speculative | lossless_k0 |",
            "| decode c1_t0: drafts/step | 1.98 | 0.00 |",
            "| decode c1_t0: MTP acceptance | 60.00 % | — |",
            "| decode c1_t0: greedy text | — | another one in 1 of 1 streams |",
            "| decode c1_t0: prompt tokens | [5633] | [5621] |",
            "Measured 1.0 h apart. **The result given as *after* is the older one.**",
        ] {
            assert!(d.markdown.contains(line), "{line}: {}", d.markdown);
        }
    }

    #[test]
    fn a_stream_that_leaves_the_text_of_its_prompt_is_worse_on_sparkplug_only() {
        let solo = |differing: u64, server: &str| {
            let e = with(decode(FLAT, FLAT), "/results/settings/0/summary/as_solo", json!({"streams": 24, "differing": differing, "first": "pass 1 stream 2"}));
            with(e, "/target/server", json!(server))
        };
        let metric = "streams that leave the text of their prompt alone";
        let verdict = |a: u64, b: u64| row(&diff(&[solo(a, "sparkplug")], &[solo(b, "sparkplug")]), "decode c1_t0", metric).0;
        assert_eq!((verdict(0, 1).as_str(), verdict(3, 3).as_str(), verdict(3, 0).as_str()), ("worse", "the same", "better"));
        assert_eq!(diff(&[solo(0, "vllm")], &[solo(9, "vllm")]).worse, 0);
    }

    #[test]
    fn a_gate_that_stops_passing_or_stops_being_judged_does_not_go_unsaid() {
        let (pass, fail) = (decode(around(112.0), FLAT), decode(around(109.0), FLAT));
        let unknown = with(pass.clone(), "/results/settings/0/summary/modes", json!([]));
        let gate = |a: &Value, b: &Value| row(&diff(std::slice::from_ref(a), std::slice::from_ref(b)), "gate G-D1", "");
        let verdicts = [(&pass, &fail), (&fail, &pass), (&fail, &fail), (&pass, &unknown), (&unknown, &fail), (&unknown, &pass)].map(|(a, b)| gate(a, b).0);
        assert_eq!(verdicts, ["worse", "better", "the same", "not compared", "not compared", "better"]);
        assert!(gate(&pass, &unknown).2.starts_with("not judged after: the mode the server decoded in is not known"));
        let d = diff(std::slice::from_ref(&unknown), std::slice::from_ref(&unknown));
        assert!(!d.markdown.contains("gate G-D1"), "there is nothing to say of a gate that was never judged");
    }

    fn gsm8k(wrong: std::ops::Range<u64>, failed: &[u64]) -> Value {
        let error = |i: u64| if failed.contains(&i) { json!("timed out") } else { Value::Null };
        let rows: Vec<Value> = (0..300).map(|i| json!({"idx": i, "gold": "1", "correct": !wrong.contains(&i), "error": error(i)})).collect();
        json!({
            "kind": "gsm8k", "label": "s", "target": {"server": "sparkplug"}, "results": {"summary": gsm8k::summary(&rows, None), "rows": rows},
            "config": {"dataset_blake3_16": "d", "concurrency": 1, "max_tokens": 1024, "temperature": 0.0, "extra_body": {}},
        })
    }

    #[test]
    fn gsm8k_is_paired_by_item_and_held_to_its_floor() {
        let judge = |a: Value, b: Value| row(&diff(&[a], &[b]), "gsm8k", "correct");
        assert_eq!(judge(gsm8k(0..5, &[]), gsm8k(3..8, &[])), ("the same".into(), "lost 3 (5, 6, 7), gained 3 (0, 1, 2), p = 1.0000".into(), String::new()));
        assert_eq!(judge(gsm8k(0..0, &[]), gsm8k(0..5, &[])).0, "the same", "5 lost: p = 0.0625");
        assert_eq!(judge(gsm8k(0..0, &[]), gsm8k(0..6, &[])).0, "worse", "6 lost: p = 0.03125");
        assert_eq!(judge(gsm8k(0..6, &[]), gsm8k(0..0, &[])).0, "better");
        let (verdict, _, note) = judge(gsm8k(0..15, &[]), gsm8k(0..16, &[]));
        assert_eq!((verdict.as_str(), note.as_str()), ("worse", "below the floor of 285 of G-Q1"), "285 to 284 by one item");
        // Requests that failed, and another protocol.
        let d = diff(&[gsm8k(0..0, &[])], &[gsm8k(0..0, &[7])]);
        assert_eq!((row(&d, "gsm8k", "failed requests").0.as_str(), row(&d, "gsm8k", "correct").1.as_str()), ("worse", "lost 1 (7), gained 0, p = 1.0000"));
        let at = |c: u64| with(gsm8k(0..9, &[]), "/config/concurrency", json!(c));
        assert_eq!(
            judge(gsm8k(0..0, &[]), at(16)),
            ("not compared".into(), "lost 9 (0, 1, 2, 3, 4, 5, 6, 7, 8), gained 0, p = 0.0039".into(), "`concurrency` 1 before, 16 after".into())
        );
        let mut other = gsm8k(0..0, &[]);
        other["results"]["rows"][4]["gold"] = json!("2");
        assert!(row(&diff(&[gsm8k(0..0, &[])], &[other]), "gsm8k", "").2.contains("not the same test set"));
    }

    /// A long-context result: which of the three questions got the right answer, and the first TTFT.
    fn long(passed: &[bool], ttft: f64, cached: u64) -> Value {
        let pins = crate::prompts::LONG[1].prompts;
        let case = |(i, ok): (usize, &bool)| json!({"project": crate::prompts::LONG_PROJECTS[i], "depth": 0.5, "prompt_blake3_16": pins[i].0, "prompt_tokens": pins[i].1, "cached_tokens": cached, "ttft_s": ttft, "answer": "WLW-000", "passed": ok, "error": null});
        let rate = json!({"values": [95.0, 95.1], "mean": 95.05, "sd": 0.07});
        json!({
            "kind": "long", "label": "s", "target": {"server": "vllm"}, "config": {"window": 524_288, "max_tokens": 1024, "temperature": 0.0, "extra_body": {}},
            "results": {"cases": passed.iter().enumerate().map(case).collect::<Vec<_>>(), "decode": {"summary": {"decode_tok_s": rate, "tok_s_incl_ttft": rate}}},
        })
    }

    #[test]
    fn a_long_context_loses_an_answer_or_a_slower_prefill() {
        let all = [true; 3];
        let judge = |b: Value, metric: &str| row(&diff(&[long(&all, 100.0, 0)], &[b]), "long 524288", metric);
        let ttft = "TTFT of the first question, s";
        assert_eq!(judge(long(&[true, false, true], 100.0, 0), "Aspen, depth 0.5").0, "worse");
        assert_eq!(judge(long(&[true, false], 100.0, 0), "Linden, depth 0.5").2, "this question was asked before only");
        assert_eq!([90.5, 109.5, 111.0, 89.0].map(|s| judge(long(&all, s, 0), ttft).0), ["the same", "the same", "worse", "better"]);
        assert_eq!(judge(long(&all, 1.0, 500_000), ttft).2, "0 prompt tokens were cached before, 500000 after");
        let unknown = with(long(&all, 1.0, 0), "/results/cases/0/cached_tokens", Value::Null);
        assert_eq!(judge(unknown, ttft).2, "missing cached token count for the first question");
        assert_eq!(judge(long(&all, 100.0, 0), "decode tok/s").0, "the same");
        let broken = with(long(&all, 100.0, 0), "/results/decode", json!({"error": "HTTP 500"}));
        assert_eq!(judge(broken, "decode passes").0, "worse");
    }

    #[test]
    fn real_bench_is_paired_by_what_most_runs_of_a_side_pass() {
        let run =
            |at: &str, wrong: std::ops::Range<usize>| real_bench::envelope_of_run_file(&real_bench::tests::run_file("s", at, 30, &wrong.collect::<Vec<_>>()));
        let before = [run("1", 0..3), run("2", 0..4), run("3", 0..5)];
        let judge = |after: &[Value]| row(&diff(&before, after), "real-bench", "tasks passed");
        assert_eq!(judge(&[run("4", 0..6)]), ("the same".into(), "lost 2 (t-04, t-05), gained 0, p = 0.5000".into(), String::new()));
        let (verdict, _, note) = judge(&[run("4", 0..7)]);
        assert_eq!((verdict.as_str(), note.as_str()), ("worse", "more than 2 tasks fewer"));
        assert_eq!(judge(&[run("4", 0..9), run("5", 0..4), run("6", 0..4)]).0, "the same", "one bad run of three");
        assert_eq!(judge(&[run("4", 0..1)]).0, "better");
        let other = with(run("4", 0..4), "/config/max_tokens", json!(16384));
        assert_eq!(judge(&[other]).2, "`max_tokens` 4096 before, 16384 after");
    }
}

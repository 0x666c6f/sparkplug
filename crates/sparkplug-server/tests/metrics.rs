//! `GET /metrics` as Prometheus reads it, and what reads Prometheus: the dashboard and the alert
//! rules of `deploy/observability`. A renamed series fails here, not as an empty panel or an alert
//! that never fires.
mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use common::*;
use serde_json::Value;
use sparkplug_core::telemetry::{DraftSource, Mode, StepShapeWord};
use sparkplug_core::Health;

const DASHBOARD: &str = include_str!("../../../deploy/observability/grafana/sparkplug.json");
const RULES: &str = include_str!("../../../deploy/observability/prometheus/sparkplug.rules.yml");
const README: &str = include_str!("../../../deploy/observability/README.md");

/// What the dashboard and the rules read that `sparkplug serve` adds to the page from outside this crate: the plan
/// of its memory, and the SSD prefix cache if it has one. That these are the names it writes is tested with the
/// program (crates/sparkplug-cli/tests/deploy.rs).
const OF_THE_PROGRAM: &str = "\
# TYPE sparkplug_memory_plan_bytes gauge
sparkplug_memory_plan_bytes{part=\"weights\"} 5
sparkplug_memory_plan_bytes{part=\"slots\"} 4
# TYPE sparkplug_ssd_prefix_cache_unsaved_slots gauge
sparkplug_ssd_prefix_cache_unsaved_slots 0
# TYPE sparkplug_ssd_prefix_cache_writes_disabled gauge
sparkplug_ssd_prefix_cache_writes_disabled 0
# TYPE sparkplug_ssd_prefix_cache_txns_refused_total counter
sparkplug_ssd_prefix_cache_txns_refused_total 0
# TYPE sparkplug_ssd_prefix_cache_spilled_bytes_total counter
sparkplug_ssd_prefix_cache_spilled_bytes_total 0
# TYPE sparkplug_ssd_prefix_cache_restored_bytes_total counter
sparkplug_ssd_prefix_cache_restored_bytes_total 0
";

/// The page of the idle server after an answer with `k` drafts a step, and the answer's tokens: twelve,
/// or fewer if the fixture ends it sooner. At temperature 0 it does so every time or never.
async fn page_after(rig: &Rig, k: u32) -> (Page, f64) {
    let body = format!(r#"{{"model":"spark","messages":[{{"role":"user","content":"hello"}}],"max_tokens":12,"temperature":0,"x_mtp_k":{k}}}"#);
    let tokens = rig.complete(&body).await["usage"]["completion_tokens"].as_f64().unwrap();
    assert!(tokens >= 6.0, "an answer of {tokens} tokens has too few steps to look at; ask for something else");
    // When the server ends an answer, the engine may be at a step of it that is not counted yet.
    let deadline = Instant::now() + Duration::from_secs(20);
    while rig.engine.health() == Health::Busy {
        assert!(Instant::now() < deadline, "the engine is still busy with an answer that has ended");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    (Page::parse(&rig.metrics().await), tokens)
}

/// The page of a server that has run every number of streams with drafts of every source: all the
/// label values the code can write, whatever the fixture's engine does.
async fn full_page() -> Page {
    let rig = real(server_config(), EngineOptions::default());
    rig.engine.telemetry().add_source(Box::new(|page| page.push_str(OF_THE_PROGRAM)));
    page_after(&rig, 0).await;
    page_after(&rig, 2).await;
    for source in DraftSource::ALL {
        for streams in 1..=16 {
            let shape = StepShapeWord { batch: streams, graph_batch: streams.min(8), k: 7, rows: 8, n_emit: 3, n_acc: 2 };
            rig.engine.telemetry().step_from(source, Mode::Speculative, 1, 0, Instant::now(), Duration::from_millis(20), 64, shape, 0);
        }
    }
    Page::parse(&rig.metrics().await)
}

// ------------------------------------------------------------------------------------ the page

type Labels = BTreeMap<String, String>;

/// A scrape: the type of each family, and its samples by series name.
#[derive(Default)]
struct Page {
    kinds: BTreeMap<String, String>,
    samples: BTreeMap<String, Vec<(Labels, f64)>>,
}

impl Page {
    /// Parses the text format 0.0.4, with what makes Prometheus refuse a scrape as a panic.
    fn parse(text: &str) -> Page {
        let mut p = Page::default();
        for line in text.lines() {
            if let Some(t) = line.strip_prefix("# TYPE ") {
                let (name, kind) = t.split_once(' ').unwrap();
                assert!(p.kinds.insert(name.into(), kind.into()).is_none(), "{name} is declared twice");
            } else if !line.starts_with('#') {
                let (series, value) = line.rsplit_once(' ').unwrap_or_else(|| panic!("not a sample: {line}"));
                let (name, labels) = series.split_once('{').map_or((series, ""), |(n, l)| (n, l.strip_suffix('}').expect(line)));
                let labels: Labels = labels
                    .split_terminator("\",")
                    .map(|l| l.split_once("=\"").unwrap_or_else(|| panic!("not a label: {line}")))
                    .map(|(k, v)| (k.to_string(), v.trim_end_matches('"').to_string()))
                    .collect();
                assert!(p.kind(name).is_some(), "{name} has no TYPE line above it");
                let of = p.samples.entry(name.into()).or_default();
                assert!(of.iter().all(|(l, _)| *l != labels), "{series} is there twice");
                of.push((labels, value.parse().unwrap_or_else(|_| panic!("not a number: {line}"))));
            }
        }
        p
    }

    /// The type of the family a series belongs to.
    fn kind(&self, series: &str) -> Option<&str> {
        let family = ["_bucket", "_sum", "_count"].iter().filter_map(|s| series.strip_suffix(s)).find(|f| self.kinds.get(*f).is_some_and(|k| k == "histogram"));
        self.kinds.get(family.unwrap_or(series)).map(String::as_str)
    }

    fn sum(&self, series: &str, with: &[(&str, &str)]) -> f64 {
        let hit = |l: &Labels| with.iter().all(|(k, v)| l.get(*k).is_some_and(|x| x == v));
        self.samples.get(series).unwrap_or_else(|| panic!("no series {series}")).iter().filter(|(l, _)| hit(l)).map(|(_, v)| v).sum()
    }
}

/// M-1: what a scrape must hold for Prometheus to take it. The parser refuses undeclared and
/// repeated series; a histogram's buckets rise to its count.
#[tokio::test(flavor = "multi_thread")]
async fn m1_the_page_is_one_prometheus_takes() {
    let p = full_page().await;
    for (family, _) in p.kinds.iter().filter(|(_, k)| *k == "histogram") {
        let mut series: BTreeMap<Labels, Vec<(f64, f64)>> = BTreeMap::new();
        for (labels, v) in &p.samples[&format!("{family}_bucket")] {
            let mut rest = labels.clone();
            let le = rest.remove("le").unwrap();
            series.entry(rest).or_default().push((if le == "+Inf" { f64::INFINITY } else { le.parse().unwrap() }, *v));
        }
        for (labels, buckets) in &series {
            assert!(buckets.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 <= w[1].1), "{family}{labels:?}: {buckets:?}");
            let count = p.samples[&format!("{family}_count")].iter().find(|(l, _)| l == labels).unwrap().1;
            assert_eq!(buckets.last(), Some(&(f64::INFINITY, count)), "{family}{labels:?}");
        }
        assert_eq!(series.len(), p.samples[&format!("{family}_sum")].len(), "{family}");
    }
    assert!(p.kinds.len() > 50, "{:?}", p.kinds);
}

/// M-2: the steps of the shapes add up to the steps of the engine, and so do their drafts.
#[tokio::test(flavor = "multi_thread")]
async fn m2_steps_and_drafts_are_counted_under_their_shape() {
    let rig = real(server_config(), EngineOptions::default());
    let steps = "sparkplug_decode_step_by_shape_seconds_count";
    let (p, tokens) = page_after(&rig, 0).await;
    let all = p.sum("sparkplug_decode_step_seconds_count", &[]);
    assert_eq!((p.sum(steps, &[("streams", "1"), ("k", "0"), ("source", "none")]), p.samples[steps].len()), (all, 1));
    // The first token is not a step's, and a step may be on its way when the server ends the answer.
    assert!(all >= tokens - 1.0, "{all} steps for {tokens} tokens");
    assert!(p.kind("sparkplug_draft_tokens_total") == Some("counter") && !p.samples.contains_key("sparkplug_draft_tokens_total"));

    let (p, _) = page_after(&rig, 2).await;
    assert!(p.sum(steps, &[("streams", "1"), ("k", "2"), ("source", "mtp")]) >= 1.0);
    assert_eq!(p.sum(steps, &[]), p.sum("sparkplug_decode_step_seconds_count", &[]));
    for position in ["0", "1"] {
        let at = [("position", position)];
        assert!(p.sum("sparkplug_draft_tokens_total", &at) >= 1.0);
        assert_eq!(p.sum("sparkplug_draft_tokens_total", &at), p.sum("sparkplug_mtp_drafted_total", &at));
        assert_eq!(p.sum("sparkplug_draft_tokens_accepted_total", &at), p.sum("sparkplug_mtp_accepted_total", &at));
    }
    // Nothing exports traces here, and the series are there all the same.
    for result in ["accepted", "rejected", "dropped"] {
        assert_eq!(p.sum("sparkplug_trace_export_spans_total", &[("result", result)]), 0.0);
    }
    assert_eq!(p.sum("sparkplug_trace_export_failures_total", &[]), 0.0);
}

// --------------------------------------------------------------------------------- the queries

/// The series an expression yields: their labels, the labels a matcher pins to one value, and
/// whether they only grow.
#[derive(Debug, Clone, Default, PartialEq)]
struct Series {
    labels: BTreeSet<String>,
    pinned: Labels,
    counter: bool,
}

#[derive(Debug, Clone, PartialEq)]
enum Yields {
    Number,
    Vector(Series),
    Range(Series),
}

/// Which labels two vectors are matched by.
enum Matching {
    Same,
    On(BTreeSet<String>),
    Ignoring(BTreeSet<String>),
}

const BINARY: [(&str, u8); 14] =
    [("or", 1), ("and", 2), ("unless", 2), ("==", 3), ("!=", 3), (">=", 3), ("<=", 3), (">", 3), ("<", 3), ("+", 4), ("-", 4), ("*", 5), ("/", 5), ("%", 5)];

/// Reads a PromQL expression and works out what it yields on `page`. An error is a name that is
/// not there, or a query that Prometheus refuses or that can never match anything. It knows the
/// functions the dashboard and the rules use; a new one is an error until it is added here.
struct Query<'a> {
    page: &'a Page,
    /// The dashboard's variables; none in a rule.
    variables: &'a [String],
    tokens: Vec<String>,
    at: usize,
    /// The values each label has in the series the expression reads.
    values: BTreeMap<String, BTreeSet<String>>,
}

impl<'a> Query<'a> {
    fn check(page: &'a Page, variables: &'a [String], text: &str) -> Result<(Yields, BTreeMap<String, BTreeSet<String>>), String> {
        let mut q = Query { page, variables, tokens: tokens(text)?, at: 0, values: BTreeMap::new() };
        let y = q.expr(1)?;
        match q.peek() {
            "" => Ok((y, q.values)),
            t => Err(format!("`{t}` after the end")),
        }
    }

    fn peek(&self) -> &str {
        self.tokens.get(self.at).map_or("", String::as_str)
    }

    fn next(&mut self) -> String {
        self.at += 1;
        self.tokens.get(self.at - 1).cloned().unwrap_or_default()
    }

    fn accept(&mut self, t: &str) -> bool {
        let hit = self.peek() == t;
        self.at += hit as usize;
        hit
    }

    fn expect(&mut self, t: &str) -> Result<(), String> {
        if self.accept(t) {
            Ok(())
        } else {
            Err(format!("`{t}` expected at `{}`", self.peek()))
        }
    }

    fn expr(&mut self, level: u8) -> Result<Yields, String> {
        let mut left = self.operand()?;
        while let Some(&(op, l)) = BINARY.iter().find(|(op, l)| *op == self.peek() && *l >= level) {
            self.at += 1;
            let matching = match self.peek() {
                "on" => Matching::On(self.names_after()?),
                "ignoring" => Matching::Ignoring(self.names_after()?),
                _ => Matching::Same,
            };
            let many = self.peek() == "group_left";
            if many {
                self.names_after()?;
            }
            let right = self.expr(l + 1)?;
            left = combine(op, matching, many, left, right)?;
        }
        Ok(left)
    }

    /// A keyword and the label names in parentheses behind it.
    fn names_after(&mut self) -> Result<BTreeSet<String>, String> {
        self.next();
        self.expect("(")?;
        let mut names = BTreeSet::new();
        while !self.accept(")") {
            names.insert(self.next());
            if !self.accept(",") && self.peek() != ")" {
                return Err(format!("`)` expected at `{}`", self.peek()));
            }
        }
        Ok(names)
    }

    fn operand(&mut self) -> Result<Yields, String> {
        let t = self.next();
        if t == "(" {
            let y = self.expr(1)?;
            self.expect(")")?;
            return Ok(y);
        }
        if t.parse::<f64>().is_ok() {
            return Ok(Yields::Number);
        }
        if !t.starts_with(|c: char| c.is_ascii_alphabetic()) || BINARY.iter().any(|(op, _)| *op == t) {
            return Err(format!("`{t}` where a value belongs"));
        }
        match self.peek() {
            "by" | "(" => self.call(&t),
            _ => self.selector(&t),
        }
    }

    fn call(&mut self, name: &str) -> Result<Yields, String> {
        let by = if self.peek() == "by" { self.names_after()? } else { BTreeSet::new() };
        self.expect("(")?;
        if name == "time" && self.accept(")") {
            return Ok(Yields::Number);
        }
        let mut args = vec![self.expr(1)?];
        while self.accept(",") {
            args.push(self.expr(1)?);
        }
        self.expect(")")?;
        let over_time = |s: &Series| Yields::Vector(Series { counter: false, ..s.clone() });
        match (name, &args[..]) {
            ("sum", [Yields::Vector(s)]) => match by.difference(&s.labels).next() {
                Some(l) => Err(format!("sum by {l}, which the series do not have")),
                None => {
                    let pinned = s.pinned.iter().filter(|(l, _)| by.contains(*l)).map(|(l, v)| (l.clone(), v.clone())).collect();
                    Ok(Yields::Vector(Series { labels: by, pinned, counter: false }))
                }
            },
            ("rate" | "increase" | "resets", [Yields::Range(s)]) if s.counter => Ok(over_time(s)),
            ("rate" | "increase" | "resets", [Yields::Range(_)]) => Err(format!("{name} of a gauge")),
            ("min_over_time", [Yields::Range(s)]) => Ok(over_time(s)),
            ("histogram_quantile", [Yields::Number, Yields::Vector(s)]) => {
                let mut s = s.clone();
                if s.labels.remove("le") {
                    Ok(Yields::Vector(s))
                } else {
                    Err("histogram_quantile without the label le".into())
                }
            }
            ("vector", [Yields::Number]) => Ok(Yields::Vector(Series::default())),
            _ => Err(format!("{name} does not take {args:?}")),
        }
    }

    fn selector(&mut self, name: &str) -> Result<Yields, String> {
        // Prometheus adds `job` and `instance` to what it scrapes, and `up` to the rest.
        let mut series = Series { labels: ["job", "instance"].map(String::from).into(), counter: false, pinned: Labels::new() };
        let mut samples: Vec<&Labels> = vec![];
        if name != "up" {
            samples = self.page.samples.get(name).ok_or(format!("no series {name} on /metrics"))?.iter().map(|(l, _)| l).collect();
            series.counter = self.page.kind(name) != Some("gauge");
            series.labels.extend(samples.iter().flat_map(|l| l.keys().cloned()));
        }
        if self.accept("{") {
            while !self.accept("}") {
                let (label, op, value) = (self.next(), self.next(), self.next());
                let value = value.strip_prefix('"').ok_or(format!("{name}: `{value}` is not a string"))?.to_string();
                if !series.labels.contains(&label) {
                    return Err(format!("{name} has no label {label}"));
                }
                if let Some(v) = value.strip_prefix('$') {
                    if !self.variables.iter().any(|x| x == v) {
                        return Err(format!("no variable {v}"));
                    }
                } else if label != "job" && label != "instance" {
                    let one_of: Vec<&str> = if op.ends_with('~') { value.split('|').collect() } else { vec![&value] };
                    if let Some(v) = one_of.iter().find(|v| !self.page.samples[name].iter().any(|(l, _)| l[&label] == **v)) {
                        return Err(format!("{name} has no {label}=\"{v}\""));
                    }
                    samples.retain(|l| one_of.contains(&l[&label].as_str()) != op.starts_with('!'));
                    if samples.is_empty() {
                        return Err(format!("{name}: no series matches all of its matchers"));
                    }
                }
                match op.as_str() {
                    "=" => drop(series.pinned.insert(label, value)),
                    "!=" | "=~" | "!~" => {}
                    _ => return Err(format!("{name}: `{op}` is not a matcher")),
                }
                if !self.accept(",") && self.peek() != "}" {
                    return Err(format!("`}}` expected at `{}`", self.peek()));
                }
            }
        }
        for (label, value) in samples.iter().flat_map(|l| l.iter()) {
            self.values.entry(label.clone()).or_default().insert(value.clone());
        }
        let range = self.peek().strip_prefix('[').map(String::from);
        if let Some(r) = &range {
            self.at += 1;
            let grafana = !self.variables.is_empty() && ["$__rate_interval", "$__range"].contains(&r.as_str());
            if !grafana && !duration(r) {
                return Err(format!("`{r}` is not a duration"));
            }
        }
        if self.accept("offset") && !duration(&self.next()) {
            return Err("offset without a duration".into());
        }
        Ok(if range.is_some() { Yields::Range(series) } else { Yields::Vector(series) })
    }
}

fn duration(t: &str) -> bool {
    t.strip_suffix(['s', 'm', 'h', 'd']).is_some_and(|n| n.parse::<u32>().is_ok())
}

/// What `left op right` yields, if the two can match.
fn combine(op: &str, matching: Matching, many: bool, left: Yields, right: Yields) -> Result<Yields, String> {
    let set = ["and", "or", "unless"].contains(&op);
    let (l, r) = match (left, right) {
        (Yields::Range(_), _) | (_, Yields::Range(_)) => return Err(format!("`{op}` of a range")),
        (Yields::Vector(l), Yields::Vector(r)) => (l, r),
        _ if set => return Err(format!("`{op}` takes two vectors")),
        (Yields::Number, Yields::Number) => return Ok(Yields::Number),
        (Yields::Vector(s), _) | (_, Yields::Vector(s)) => return Ok(Yields::Vector(Series { counter: false, ..s })),
    };
    let both: BTreeSet<String> = match &matching {
        Matching::Same => l.labels.union(&r.labels).cloned().collect(),
        Matching::On(on) => on.clone(),
        Matching::Ignoring(not) => l.labels.union(&r.labels).filter(|x| !not.contains(*x)).cloned().collect(),
    };
    for label in &both {
        if !(l.labels.contains(label) && r.labels.contains(label)) {
            return Err(format!("`{op}` needs the label {label} on both sides"));
        }
        if let (Some(a), Some(b)) = (l.pinned.get(label), r.pinned.get(label)) {
            if a != b {
                return Err(format!("`{op}` never matches: {label} is {a} on one side and {b} on the other"));
            }
        }
    }
    // One series of a side for each on the other: what the match leaves out must be one value.
    let single = |s: &Series| s.labels.iter().all(|x| both.contains(x) || s.pinned.contains_key(x));
    if !set && !(single(&r) && (many || single(&l))) {
        return Err(format!("`{op}` matches many series with one"));
    }
    let keep = |s: &Series, labels: BTreeSet<String>| {
        let pinned = s.pinned.iter().filter(|(k, _)| labels.contains(*k)).map(|(k, v)| (k.clone(), v.clone())).collect();
        Yields::Vector(Series { labels, pinned, counter: false })
    };
    Ok(match op {
        "and" | "unless" => keep(&l, l.labels.clone()),
        "or" => keep(&l, l.labels.intersection(&r.labels).cloned().collect()),
        _ if many => keep(&l, l.labels.clone()),
        _ => keep(&l, both),
    })
}

/// Names, numbers, durations, operators; a string as `"` and its text, a range as `[` and its text.
fn tokens(text: &str) -> Result<Vec<String>, String> {
    let mut out = vec![];
    let mut rest = text.trim_start();
    while let Some(c) = rest.chars().next() {
        let word = |c: char| c.is_ascii_alphanumeric() || "_:.".contains(c);
        let (token, len) = match c {
            '"' | '[' => {
                let close = if c == '"' { '"' } else { ']' };
                let end = rest[1..].find(close).ok_or(format!("no `{close}` for `{rest}`"))? + 1;
                (rest[..end].to_string(), end + 1)
            }
            _ if word(c) => {
                let end = rest.find(|c| !word(c)).unwrap_or(rest.len());
                (rest[..end].to_string(), end)
            }
            _ => {
                let len = if ["==", "!=", ">=", "<=", "=~", "!~"].iter().any(|op| rest.starts_with(op)) { 2 } else { c.len_utf8() };
                (rest[..len].to_string(), len)
            }
        };
        out.push(token);
        rest = rest[len..].trim_start();
    }
    Ok(out)
}

/// M-3: the checker finds what would leave a panel empty or an alert silent.
#[tokio::test(flavor = "multi_thread")]
async fn m3_a_query_that_cannot_work_is_found() {
    let page = full_page().await;
    let vars = ["instance".to_string()];
    let check = |q: &str| Query::check(&page, &vars, q).map(|(y, _)| y);
    for (query, why) in [
        ("sparkplug_ttft_seconds", "no series sparkplug_ttft_seconds"),
        ("rate(sparkplug_request_total[5m])", "no series sparkplug_request_total"),
        ("sparkplug_engine_state{status=\"ready\"}", "no label status"),
        ("sparkplug_engine_state{state=\"broken\"}", "no state=\"broken\""),
        ("sparkplug_engine_state{state!=\"broken\"}", "no state=\"broken\""),
        ("sparkplug_checkpoints{kind=~\"tail|head\"}", "no kind=\"head\""),
        ("sparkplug_itl_seconds_bucket{le=\"0.9\"}", "no le=\"0.9\""),
        ("sparkplug_draft_tokens_total{k=\"2\",position=\"5\"}", "no series matches all"),
        ("sparkplug_queue_depth{instance=\"$server\"}", "no variable server"),
        ("rate(sparkplug_queue_depth[5m])", "rate of a gauge"),
        ("rate(sparkplug_requests_total)", "rate does not take"),
        ("sparkplug_queue_depth[5m] > 1", "of a range"),
        ("rate(sparkplug_requests_total[5 minutes])", "not a duration"),
        ("sum by (cause) (rate(sparkplug_requests_total[5m]))", "by cause"),
        ("histogram_quantile(0.5, sum by (cache) (rate(sparkplug_ttft_seconds_bucket[5m])))", "without the label le"),
        ("rate(sparkplug_head_rescore_candidates_total[5m]) / rate(sparkplug_head_steps_total{mode=\"screen\"}[5m])", "`/` needs the label mode on both sides"),
        ("sparkplug_unified_memory_bytes{kind=\"available\"} / sparkplug_unified_memory_bytes{kind=\"total\"}", "never matches"),
        ("sparkplug_state_bytes / ignoring (kind) sparkplug_unified_memory_bytes{kind=\"total\"}", "many series with one"),
        ("sparkplug_queue_depth or vector(0)", "`or` needs the label instance on both sides"),
        ("sparkplug_queue_depth and 1", "takes two vectors"),
        ("(sparkplug_queue_depth > 1", "`)` expected"),
        ("sparkplug_queue_depth > 1)", "after the end"),
        ("sparkplug_queue_depth >", "where a value belongs"),
        ("time(sparkplug_queue_depth)", "time does not take"),
        ("predict_linear(sparkplug_queue_depth[5m], 60)", "predict_linear does not take"),
    ] {
        let e = check(query).expect_err(query);
        assert!(e.contains(why), "{query}\n  found: {e}\n  expected: {why}");
    }
    let labels = |q: &str| match check(q) {
        Ok(Yields::Vector(s)) => s.labels.into_iter().collect::<Vec<_>>().join(" "),
        y => panic!("{q}: {y:?}"),
    };
    assert_eq!(labels("sum by (cache, le) (rate(sparkplug_ttft_seconds_bucket[5m]))"), "cache le");
    assert_eq!(
        labels("sparkplug_unified_memory_bytes{kind=\"available\"} / ignoring (kind) sparkplug_unified_memory_bytes{kind=\"total\"} < 0.05"),
        "instance job"
    );
    assert_eq!(labels("sum(1 + 2 * sparkplug_queue_depth{instance=\"$instance\"} offset 1h) or vector(0)"), "");
    assert_eq!(labels("up{job=\"sparkplug\"} == 0"), "instance job");
    assert_eq!(labels("time() - (sparkplug_self_check_last_pass_timestamp_seconds > 0) > 60"), "instance job");
    assert_eq!(check("1 - 2 / 4"), Ok(Yields::Number));
    assert!(Query::check(&page, &[], "rate(sparkplug_requests_total[$__range])").is_err(), "a rule has no Grafana variables");
}

// ------------------------------------------------------------------------------- the dashboard

/// The names a legend such as `position {{position}}` can take.
fn legends(format: &str, values: &BTreeMap<String, BTreeSet<String>>) -> Vec<String> {
    let mut names = vec![String::new()];
    for (i, part) in format.split("{{").enumerate() {
        let (label, text) = if i == 0 { (None, part) } else { part.split_once("}}").map(|(l, t)| (Some(l.trim()), t)).expect(format) };
        let fill: Vec<String> = label.map_or(vec![String::new()], |l| values.get(l).into_iter().flatten().cloned().collect());
        names = names.iter().flat_map(|n| fill.iter().map(move |v| format!("{n}{v}{text}"))).collect();
    }
    names
}

fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}

/// The label names between `open` and `close` in a template.
fn labels_in<'t>(template: &'t str, open: &str, close: &str) -> Vec<&'t str> {
    template.split(open).skip(1).map(|p| p.split(close).next().unwrap().trim()).collect()
}

/// M-4: every query of the dashboard works on the page, every legend names labels its query keeps,
/// and every colour or unit set by name is that of a series or column the panel can show.
#[tokio::test(flavor = "multi_thread")]
async fn m4_the_dashboard_shows_series_that_exist() {
    let page = full_page().await;
    let d: Value = serde_json::from_str(DASHBOARD).unwrap();
    let vars: Vec<String> = list(&d["templating"]["list"]).iter().map(|v| text(&v["name"]).to_string()).collect();
    let mut wrong = vec![];
    for v in list(&d["templating"]["list"]).iter().filter(|v| v["type"] == "query") {
        let q = text(&v["query"]["query"]);
        let (series, label) = q.strip_prefix("label_values(").and_then(|q| q.strip_suffix(')')).and_then(|q| q.split_once(", ")).expect(q);
        assert!(page.samples.contains_key(series) && label == "instance" && v["definition"] == q, "{q}");
    }
    for a in list(&d["annotations"]["list"]) {
        if let Err(e) = Query::check(&page, &vars, text(&a["expr"])) {
            wrong.push(format!("annotation {}: {e}", a["name"]));
        }
    }
    let (mut ids, mut queries) = (BTreeSet::new(), 0);
    let panels = list(&d["panels"]);
    for p in panels {
        let title = text(&p["title"]);
        assert!(ids.insert(p["id"].as_u64().unwrap()) && !title.is_empty(), "{title}: id {}", p["id"]);
        if p["type"] == "row" {
            assert!(list(&p["panels"]).is_empty(), "{title}: a collapsed row hides its panels from this test");
            continue;
        }
        assert!(!text(&p["description"]).is_empty() && p["datasource"]["uid"] == "${datasource}", "{title}");
        let (mut names, mut labels, mut refs) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for t in list(&p["targets"]) {
            queries += 1;
            assert!(refs.insert(text(&t["refId"]).to_string()), "{title}: refId {}", t["refId"]);
            match Query::check(&page, &vars, text(&t["expr"])) {
                Ok((Yields::Vector(s), values)) => {
                    let legend = text(&t["legendFormat"]);
                    wrong.extend(labels_in(legend, "{{", "}}").iter().filter(|l| !s.labels.contains(**l)).map(|l| format!("{title}: legend {l}")));
                    names.extend(legends(legend, &values));
                    labels.extend(s.labels);
                }
                Ok((y, _)) => wrong.push(format!("{title}: {y:?} is nothing to draw")),
                Err(e) => wrong.push(format!("{title}: {e}\n    {}", text(&t["expr"]))),
            }
        }
        // A table's columns: the labels, and `Value #A` of query A.
        for t in list(&p["transformations"]) {
            let columns: BTreeSet<String> = labels.iter().cloned().chain(refs.iter().map(|r| format!("Value #{r}"))).collect();
            for c in list(&t["options"]["conversions"]) {
                wrong.extend(Some(text(&c["targetField"])).filter(|c| !columns.contains(*c)).map(|c| format!("{title}: column {c}")));
            }
            if let Some(renamed) = t["options"]["renameByName"].as_object() {
                wrong.extend(renamed.keys().filter(|c| !columns.contains(*c)).map(|c| format!("{title}: column {c}")));
                names = renamed.values().map(|v| text(v).to_string()).collect();
            }
        }
        for o in list(&p["fieldConfig"]["overrides"]) {
            let name = text(&o["matcher"]["options"]);
            if o["matcher"]["id"] != "byName" || !names.contains(name) {
                wrong.push(format!("{title}: an override for {name:?}, the panel shows {names:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(queries > 40, "{queries}");

    // The grid is 24 columns wide, and no panel covers another.
    let at = |p: &Value| ["x", "y", "w", "h"].map(|k| p["gridPos"][k].as_u64().unwrap());
    for (i, p) in panels.iter().enumerate() {
        let [x, y, w, h] = at(p);
        assert!(x + w <= 24, "{}", p["title"]);
        for q in &panels[..i] {
            let [x2, y2, w2, h2] = at(q);
            assert!(x + w <= x2 || x2 + w2 <= x || y + h <= y2 || y2 + h2 <= y, "{} covers {}", p["title"], q["title"]);
        }
    }
}

// ----------------------------------------------------------------------------------- the rules

#[derive(Debug, Default)]
struct Rule {
    alert: String,
    expr: String,
    severity: String,
    summary: String,
    description: String,
}

/// The rules of the file, line by line: there is no YAML crate in the lock file, and the file says
/// what this reads.
fn rules(file: &str) -> Vec<Rule> {
    let mut out: Vec<Rule> = vec![];
    // The indent of an `expr: |` whose lines are being read.
    let mut block = None;
    for line in file.lines().filter(|l| !l.trim_start().is_empty() && !l.trim_start().starts_with('#')) {
        let body = line.trim_start();
        let indent = line.len() - body.len();
        if block.is_some_and(|i| indent > i) {
            let expr = &mut out.last_mut().unwrap().expr;
            *expr = format!("{expr} {body}");
            continue;
        }
        block = None;
        let (key, value) = body.split_once(':').expect(line);
        let value = value.trim().trim_matches('"').to_string();
        if key == "- alert" {
            out.push(Rule { alert: value, ..Default::default() });
        } else if let Some(r) = out.last_mut() {
            match key {
                "expr" if value == "|" => block = Some(indent),
                "expr" => r.expr = value,
                "severity" => r.severity = value,
                "summary" => r.summary = value,
                "description" => r.description = value,
                "for" => assert!(duration(&value), "{line}"),
                "labels" | "annotations" => assert!(value.is_empty(), "{line}"),
                _ => panic!("{line}: not a key of a rule"),
            }
        }
    }
    out
}

/// M-5: every alert's expression works on the page and keeps the labels its texts name, and the
/// README says what to do about it.
#[tokio::test(flavor = "multi_thread")]
async fn m5_the_alerts_watch_series_that_exist() {
    let page = full_page().await;
    let rules = rules(RULES);
    assert_eq!(rules.len(), RULES.lines().filter(|l| l.trim_start().starts_with("- ") && !l.contains("- name:")).count());
    assert!(rules.len() > 10, "{rules:?}");
    let (mut wrong, mut names) = (vec![], BTreeSet::new());
    for r in &rules {
        let name = &r.alert;
        assert!(names.insert(name), "{name} is there twice");
        assert!(["critical", "warning", "info"].contains(&r.severity.as_str()) && !r.summary.is_empty() && !r.description.is_empty(), "{r:?}");
        match Query::check(&page, &[], &r.expr) {
            Ok((Yields::Vector(s), _)) => {
                let texts = format!("{} {}", r.summary, r.description);
                wrong.extend(labels_in(&texts, "$labels.", " }}").iter().filter(|l| !s.labels.contains(**l)).map(|l| format!("{name}: $labels.{l}")));
            }
            Ok((y, _)) => wrong.push(format!("{name}: {y:?} is no condition")),
            Err(e) => wrong.push(format!("{name}: {e}\n    {}", r.expr)),
        }
        if !README.contains(&format!("| `{name}` |")) {
            wrong.push(format!("{name}: not in the README"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

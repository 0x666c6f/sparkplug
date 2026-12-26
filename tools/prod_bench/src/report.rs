//! Results on disk and on screen: the JSON envelope every runner writes, the gates a result can
//! carry (SPEC §10, and those of README.md that the specification does not have yet), a Markdown
//! rendering of one side's results, and the comparison of a candidate against a control measured
//! with the same protocol.
//!
//! Every envelope names the tool and its git revision, the target (URL, model, what the server
//! said about itself — never the API key), how busy the client's machine was, the full configuration
//! and the raw results, so two reports are comparable or visibly not.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::decode;
use crate::gsm8k::{self, Paired};
use crate::k::K;
use crate::load;
use crate::long;
use crate::prompts::{self, KINDS};
use crate::real_bench;
use crate::stats::{self, Difference, Dist};

pub const TOOL: &str = "prod-bench";
pub const GIT_SHA: &str = env!("PROD_BENCH_GIT_SHA");

/// SPEC §10 thresholds.
pub const G_D1_TOK_S: f64 = 110.0;
pub const G_D2_TOK_S: f64 = 79.74;
/// And the protocol they hold for. A gate is judged on nothing else: a result that differs in any
/// of it, or does not say, is *not judged*, whatever its numbers are.
pub const GATE_WARM_PASSES: u64 = 5;
pub const GATE_MAX_TOKENS: u64 = 256;
pub const GATE_SEEDS: [u64; 5] = [42, 43, 44, 45, 46];
/// The K of the speed gates on a server that runs one K. They promise a rate, not a K: where the
/// engine chooses K itself, that is what its users get, and the gates are judged on it.
pub const GATE_K: u64 = 2;
/// What a sparkplug server must run, as `/v1/models` names it.
pub const GATE_ARCH: &str = "nemochonk_nano";
pub const GATE_RECIPE: &str = "w25-int4-mxfp8";
/// What `sparkplug convert` makes by default (ADR-018). A gate that holds neither a speed nor the baseline's answers
/// against a server is judged on it too: G-I1, G-A2 and those of the long contexts.
pub const DEFAULT_RECIPE: &str = "mxfp4";
/// The gates of a batch, `(id, streams, tok/s incl. TTFT)`: every stream on a suite prompt of its own,
/// against the baseline's rates in the study's table. The baseline was never measured at c16: until
/// it is, sixteen streams must reach what it gave eight.
pub const G_B: [(&str, usize, f64); 3] = [("G-B4", 4, 180.69), ("G-B8", 8, 237.96), ("G-B16", 16, 237.96)];
pub const G_A2_CASES: usize = 3;
/// A server that counts fewer prompt tokens did not read a 32K context (the study's counted 31,729 and 31,730).
pub const G_A2_MIN_PROMPT_TOKENS: u64 = 31_000;

/// The envelope of one run.
pub fn envelope(kind: &str, label: &str, target: Value, config: Value, results: Value, started_unix: u64, elapsed_s: f64) -> Value {
    let mut e = json!({
        "tool": TOOL, "version": env!("CARGO_PKG_VERSION"), "git_sha": GIT_SHA, "kind": kind, "label": label,
        "started_unix": started_unix, "elapsed_s": elapsed_s, "target": target, "config": config, "results": results,
    });
    e["gates"] = Value::Array(gates(&e).iter().map(Gate::json).collect());
    e
}

/// A run from its first request on: when that was, and how busy this machine was then.
pub struct Run {
    started: Instant,
    started_unix: u64,
    load: Value,
}

impl Run {
    pub fn start() -> Run {
        let started_unix = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        Run { started: Instant::now(), started_unix, load: load_average() }
    }

    /// The envelope of what was measured since.
    pub fn envelope(&self, kind: &str, label: &str, target: Value, config: Value, results: Value) -> Value {
        let mut e = envelope(kind, label, target, config, results, self.started_unix, self.started.elapsed().as_secs_f64());
        e["host_load"] = json!({"before": self.load, "after": load_average()});
        e
    }
}

/// This machine's load averages over 1, 5 and 15 minutes; `null` where the system does not say.
fn load_average() -> Value {
    let text = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    let of: Vec<f64> = text.split_whitespace().take(3).filter_map(|x| x.parse().ok()).collect();
    if of.len() == 3 {
        json!(of)
    } else {
        Value::Null
    }
}

/// How busy the client's machine was around each result, as far as they say.
fn load_line(results: &[Value]) -> Option<String> {
    let one = |e: &Value| {
        let minute = |when: &str| e["host_load"][when][0].as_f64();
        Some(format!("{:.2} → {:.2} ({})", minute("before")?, minute("after")?, e["kind"].as_str()?))
    };
    let of: Vec<String> = results.iter().filter_map(one).collect();
    (!of.is_empty()).then(|| format!("Load average of this machine, before → after: {}.", of.join(", ")))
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
            Verdict::NotJudged => "not judged",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gate {
    pub id: &'static str,
    pub criterion: String,
    pub value: String,
    pub verdict: Verdict,
    /// Why a gate was not judged, or what failed.
    pub reason: Option<String>,
}

impl Gate {
    pub(crate) fn new(id: &'static str, criterion: impl Into<String>, value: impl Into<String>, verdict: Verdict, reason: Option<String>) -> Gate {
        Gate { id, criterion: criterion.into(), value: value.into(), verdict, reason }
    }

    pub fn json(&self) -> Value {
        json!({"id": self.id, "criterion": self.criterion, "value": self.value, "verdict": self.verdict.name(), "reason": self.reason})
    }

    pub fn line(&self) -> String {
        format!(
            "{} {}: {} — {}{}",
            self.id,
            self.verdict.name(),
            self.value,
            self.criterion,
            self.reason.as_ref().map(|r| format!(" ({r})")).unwrap_or_default()
        )
    }
}

/// The gates a result carries.
pub fn gates(e: &Value) -> Vec<Gate> {
    gates_with_gsm8k_issue(e, None)
}

fn gates_with_gsm8k_issue(e: &Value, pairing_issue: Option<&str>) -> Vec<Gate> {
    match e["kind"].as_str() {
        Some("decode") if e["config"]["prompts"] == "suite" => batch_gates(e),
        // No gate is defined on a kind of text.
        Some("decode") if e["config"]["prompts"] == "kinds" => vec![],
        Some("decode") => decode_gates(e),
        Some("gsm8k") => gsm8k_gates(e, pairing_issue),
        Some("needle") => needle_gates(e),
        Some("long") => long::gates(e),
        Some("real-bench") => real_bench::gates(e),
        _ => vec![],
    }
}

pub(crate) fn settings(e: &Value) -> Vec<&Value> {
    e["results"]["settings"].as_array().map(|a| a.iter().collect()).unwrap_or_default()
}

/// The second measurement of a setting, only if it can speak for the first. In particular a
/// short answer still gives a rate, but cannot clear a regression.
pub(crate) fn repeat<'a>(e: &'a Value, first: &Value) -> Result<Option<&'a Value>, String> {
    let Some(again) = e["results"].get("again") else { return Ok(None) };
    let rows = again.as_array().ok_or("the repeated settings are not a list")?;
    let originals = settings(e);
    let mut found = None;
    for s in rows {
        let key = s["key"].as_str().ok_or("a repeated setting has no key")?;
        if originals.iter().filter(|p| p["key"] == key).count() != 1 {
            return Err(format!("no unique original for repeated setting {key}"));
        }
        if first["key"] == key && found.replace(s).is_some() {
            return Err(format!("{key} was repeated twice"));
        }
    }
    let Some(s) = found else { return Ok(None) };
    for field in ["prompts_blake3_16", "concurrency", "temperature", "k"] {
        if first[field] != s[field] {
            return Err(format!("the repeat changed {field}"));
        }
    }
    let (a, b) = (&first["summary"], &s["summary"]);
    let same_passes = first["passes"]
        .as_array()
        .zip(s["passes"].as_array())
        .is_some_and(|(x, y)| !x.is_empty() && x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p["kind"] == q["kind"] && p["seed"] == q["seed"]));
    let rates_match = ["decode_tok_s", "tok_s_incl_ttft"].iter().all(|&field| values(&a[field]).len() == values(&b[field]).len());
    if !same_passes || !rates_match || a["warm_passes"] != b["warm_passes"] {
        return Err("the repeat did not run the same passes".into());
    }
    let c = &b["conformance"];
    if c["ok"] != true || c["usage_reported"] != true || a["conformance"]["usage_reported"] != true || c["prompt_tokens"] != a["conformance"]["prompt_tokens"] {
        return Err("the repeat did not follow the protocol or report matching usage".into());
    }
    if let Some(why) = off_asked_k(e, s).or_else(|| off_mode(e, s)) {
        return Err(format!("the repeat: {why}"));
    }
    if a["as_solo"]["streams"] != b["as_solo"]["streams"] {
        return Err("the repeat did not check the same streams against their prompts alone".into());
    }
    Ok(Some(s))
}

/// The settings of c streams at a temperature, one for each K that ran. The first is the one a speed
/// gate is judged on: the engine's choice where it was measured, else the gates' fixed K.
fn settings_of(e: &Value, c: usize, temperature: f64) -> Vec<&Value> {
    let is = |s: &&Value| s["concurrency"].as_u64() == Some(c as u64) && s["temperature"].as_f64().is_some_and(|t| (t - temperature).abs() < 1e-9);
    let mut found: Vec<&Value> = settings(e).into_iter().filter(is).collect();
    found.sort_by_key(|s| match asked_k(e, s) {
        Some(K::Auto) => 0,
        Some(K::Fixed(GATE_K)) | None => 1,
        Some(K::Fixed(_)) => 2,
    });
    found
}

/// Why a result's server is not what the gates are defined on. Only sparkplug says what it runs.
pub(crate) fn off_model(e: &Value) -> Option<String> {
    off_recipes(e, &[GATE_RECIPE])
}

/// [`off_model`] for a gate that is judged in the default recipe too.
pub(crate) fn off_model_in_either_recipe(e: &Value) -> Option<String> {
    off_recipes(e, &[GATE_RECIPE, DEFAULT_RECIPE])
}

fn off_recipes(e: &Value, recipes: &[&str]) -> Option<String> {
    let t = &e["target"];
    if t["server"] != "sparkplug" {
        return None;
    }
    let name = |k: &str| t["x_sparkplug"][k].as_str().unwrap_or("?");
    let (arch, recipe) = (name("arch"), name("recipe"));
    let on_it = arch == GATE_ARCH && recipes.contains(&recipe);
    (!on_it).then(|| format!("the server runs {arch} / {recipe}, the gate is defined on {GATE_ARCH} / {}", recipes.join(" or ")))
}

/// The K a setting asked for: the sweep's, else the one in `--extra-body`, else the server's own.
fn asked_k(e: &Value, setting: &Value) -> Option<K> {
    [&setting["k"], &e["config"]["extra_body"]["x_mtp_k"], &e["target"]["mtp_k"]].into_iter().find_map(K::from_json)
}

/// Whether steps that drafted `ran` tokens on average can be those of requests for K = `k`. K is the most
/// a step drafts, not a promise: in a program over many streams the engine makes one draft for each,
/// because a second does not pay there (ADR-003). It never makes more than it was asked for, nor none,
/// and a stream alone gets its K.
fn drafted_for(k: u64, ran: f64, streams: u64) -> bool {
    let ran = ran.round() as u64;
    ran == k || (streams > 1 && (1..k).contains(&ran))
}

/// Why a setting is not known to have run at the K it asked for. What was asked for and what the
/// server's counters saw must agree, where there is both; where there is neither, nothing says which
/// K the numbers belong to. What the engine chose, only its counters can say.
pub(crate) fn off_asked_k(e: &Value, setting: &Value) -> Option<String> {
    let streams = setting["concurrency"].as_u64().unwrap_or(1);
    match (asked_k(e, setting), setting["summary"]["drafts_per_step"].as_f64()) {
        (None, None) => Some("K is not known: the server does not say it, and no counter of its steps was read".into()),
        (Some(K::Auto), None) => Some("the server chose K, and no counter of its steps was read to say which".into()),
        (Some(K::Fixed(k)), Some(ran)) if !drafted_for(k, ran, streams) => Some(format!("the server drafted {ran:.2} tokens a step, not {k}")),
        _ => None,
    }
}

/// Why a setting ran at a K the speed gates are not judged at.
fn off_gate_k(e: &Value, setting: &Value) -> Option<String> {
    match (asked_k(e, setting), setting["summary"]["drafts_per_step"].as_f64()) {
        (Some(K::Fixed(k)), _) if k != GATE_K => Some(format!("the server ran K = {k}")),
        (None, Some(ran)) if ran.round() != GATE_K as f64 => Some(format!("the server drafted {ran:.2} tokens a step, not {GATE_K}")),
        _ => None,
    }
}

/// Why a setting's requests did not all decode in a lossless mode of its K. Only sparkplug tags its requests.
fn off_mode(e: &Value, setting: &Value) -> Option<String> {
    if e["target"]["server"] != "sparkplug" {
        return None;
    }
    let modes: Vec<&str> = setting["summary"]["modes"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let k = asked_k(e, setting).unwrap_or(K::Fixed(GATE_K));
    if modes.is_empty() {
        Some("the mode the server decoded in is not known: /metrics was not read".into())
    } else if modes.iter().all(|m| k.allows_mode(m)) {
        None
    } else {
        let expected = ["speculative", "lossless_k0"].into_iter().filter(|m| k.allows_mode(m)).collect::<Vec<_>>().join(" or ");
        Some(format!("the server decoded in mode {}, not {expected}", modes.join(" and ")))
    }
}

/// The drafts a step of a setting made, where its K does not say: the engine chose them, or made fewer
/// than it was asked for.
pub(crate) fn chosen_drafts(e: &Value, setting: &Value) -> Option<(K, f64)> {
    let (k, ran) = (asked_k(e, setting)?, setting["summary"]["drafts_per_step"].as_f64()?);
    (k == K::Auto || k != K::Fixed(ran.round() as u64)).then_some((k, ran))
}

/// A rate as a gate shows it: with the drafts a step made, where K does not say.
fn rate_value(e: &Value, setting: &Value) -> String {
    let rate = setting["summary"]["tok_s_incl_ttft"]["mean"].as_f64().map_or("—".into(), |m| format!("{m:.2} tok/s"));
    match (chosen_drafts(e, setting), asked_k(e, setting)) {
        (Some((k, ran)), _) => format!("{rate} at K = {k}, {ran:.2} drafts a step"),
        (None, Some(K::Auto)) => format!("{rate} at K = auto"),
        _ => rate,
    }
}

/// `--extra-body` fields that change what a request measures. Harmless are a per-request K (checked
/// on its own), a floor on the tokens of a stream that must emit all of them anyway (`streams`),
/// sampling fields at temperature 0, and at any temperature the values sparkplug applies by default.
pub(crate) fn off_fields(e: &Value, temperature: f64, streams: bool) -> Option<String> {
    let extra = e["config"]["extra_body"].as_object()?;
    let odd: Vec<String> = extra
        .iter()
        .filter(|(k, v)| match k.as_str() {
            "x_mtp_k" => false,
            "min_tokens" => !streams,
            "top_p" | "min_p" | "top_k" if temperature == 0.0 => false,
            "top_p" => v.as_f64() != Some(1.0),
            "min_p" => v.as_f64() != Some(0.005),
            "reasoning_effort" => *v != "high",
            _ => true,
        })
        .map(|(k, v)| format!("`{k}`: {v}"))
        .collect();
    (!odd.is_empty()).then(|| format!("--extra-body changes the requests ({})", odd.join(", ")))
}

/// What keeps every setting of a run from being judged, whatever it measures: its passes, tokens and seeds, the
/// fields it adds and the model the server runs. All of it is known before the first request, from the `config`
/// and the `target` of a result.
pub(crate) fn off_plan(e: &Value, warm_passes: &Value, temperature: f64, model: fn(&Value) -> Option<String>) -> Vec<String> {
    let cfg = &e["config"];
    let mut why = vec![];
    if warm_passes.as_u64() != Some(GATE_WARM_PASSES) || cfg["warmup_passes"].as_u64().unwrap_or(0) == 0 || cfg["max_tokens"].as_u64() != Some(GATE_MAX_TOKENS)
    {
        why.push(format!("this run: {} warm-up and {warm_passes} warm passes, max_tokens {}", cfg["warmup_passes"], cfg["max_tokens"]));
    }
    if cfg["seeds"] != json!(GATE_SEEDS) {
        why.push(format!("seeds {}, not {}", cfg["seeds"], json!(GATE_SEEDS)));
    }
    why.extend(off_fields(e, temperature, true));
    why.extend(model(e));
    why
}

/// What keeps a decode setting from being judged besides its prompt, at whichever K it ran: the
/// passes, the seeds, the tokens, the server, the K that ran against the one asked for, and the mode.
fn off_decode_protocol(e: &Value, setting: &Value, model: fn(&Value) -> Option<String>) -> Vec<String> {
    let sum = &setting["summary"];
    let mut why = off_plan(e, &sum["warm_passes"], setting["temperature"].as_f64().unwrap_or(0.0), model);
    if sum["conformance"]["ok"] != true || sum["conformance"]["usage_reported"] != true {
        why.push("the passes did not follow the protocol (see the conformance notes)".into());
    }
    why.extend(off_asked_k(e, setting));
    why.extend(off_mode(e, setting));
    why
}

/// A measured mean against a floor, if nothing in `why` keeps it from being judged.
fn judged(why: Vec<String>, mean: Option<f64>, floor: f64) -> (Verdict, Option<String>) {
    match mean {
        _ if !why.is_empty() => (Verdict::NotJudged, Some(why.join("; "))),
        None => (Verdict::NotJudged, Some("no warm pass".into())),
        Some(m) if m >= floor => (Verdict::Pass, None),
        Some(_) => (Verdict::Fail, None),
    }
}

/// G-D1 and G-D2: c1 decode on the bench prompt, tokens ÷ wall time including TTFT, mean of 5 warm
/// passes of 256 tokens, at K = 2 or at the K the engine chooses.
fn decode_gates(e: &Value) -> Vec<Gate> {
    let cfg = &e["config"];
    let mut out = vec![];
    for (id, temperature, limit) in [("G-D1", 0.0, G_D1_TOK_S), ("G-D2", 0.6, G_D2_TOK_S)] {
        let Some(&s) = settings_of(e, 1, temperature).first() else { continue };
        let criterion = format!(
            "c1, temperature {temperature}, K = {GATE_K} or the engine's choice, bench prompt {}: tok/s incl. TTFT, mean of {GATE_WARM_PASSES} warm passes of {GATE_MAX_TOKENS} tokens ≥ {limit}",
            prompts::BENCH_PROMPT_BLAKE3_16
        );
        let mean = s["summary"]["tok_s_incl_ttft"]["mean"].as_f64();
        let mut why = vec![];
        if cfg["prompts"] != "same" || cfg["prompt_blake3_16"] != prompts::BENCH_PROMPT_BLAKE3_16 {
            why.push(format!(
                "the gate is measured on the bench prompt, BLAKE3 {}; this run sent {}",
                prompts::BENCH_PROMPT_BLAKE3_16,
                cfg["prompt_blake3_16"].as_str().unwrap_or("an unnamed prompt")
            ));
        } else if s["summary"]["conformance"]["prompt_tokens"] != json!([prompts::BENCH_PROMPT_TOKENS]) {
            // The text is the bench prompt; what the server made of it is not.
            let seen = &s["summary"]["conformance"]["prompt_tokens"];
            why.push(format!("the server counted {seen} prompt tokens, not {}", prompts::BENCH_PROMPT_TOKENS));
        }
        why.extend(off_decode_protocol(e, s, off_model));
        why.extend(off_gate_k(e, s));
        let (verdict, reason) = judged(why, mean, limit);
        out.push(Gate::new(id, criterion, rate_value(e, s), verdict, reason));
    }
    out
}

/// Why c streams cannot have a suite prompt each, as those of a gate and of a reference do.
pub(crate) fn off_suite(c: usize) -> Option<String> {
    (c > prompts::SUITE_PROMPTS).then(|| format!("{c} streams on {} suite prompts: some of them share one", prompts::SUITE_PROMPTS))
}

/// What a setting named for a prompt of its own for each stream sent instead, by the fingerprints in its result: `None` where
/// no two streams sent the same. Streams that share a prompt share its tokens and the experts these route to, which is less work.
pub(crate) fn shared_prompts(setting: &Value) -> Option<String> {
    let sent: Vec<&str> = setting["prompts_blake3_16"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let own: std::collections::BTreeSet<&str> = sent.iter().copied().collect();
    (own.len() < sent.len()).then(|| {
        format!(
            "{} streams sent {} different prompts: those that share one share its tokens, and this is not the rate of {} texts",
            sent.len(),
            own.len(),
            sent.len()
        )
    })
}

/// What keeps a setting from being the batch its gate is defined on, at whichever K it ran.
pub(crate) fn off_batch_protocol(e: &Value, setting: &Value, c: usize, model: fn(&Value) -> Option<String>) -> Vec<String> {
    let mut why = vec![];
    if let Some(shared) = off_suite(c) {
        why.push(shared);
    } else if setting["prompts_blake3_16"] != json!(prompts::SUITE_BLAKE3_16[..c]) {
        why.push(format!("the gate is measured on suite prompts 0 to {}, one a stream; this run sent others", c.saturating_sub(1)));
    } else if setting["summary"]["conformance"]["prompt_tokens_ok"] != true {
        why.push("the server is not known to have counted the prompts' own tokens".into());
    }
    if e["target"]["server"] == "sparkplug" {
        match e["target"]["x_sparkplug"]["max_concurrency"].as_u64() {
            Some(n) if n >= c as u64 => {}
            Some(n) => why.push(format!("the server runs at most {n} sequences at once, not {c}")),
            None => why.push("the server does not say how many sequences it runs at once".into()),
        }
    }
    why.extend(off_decode_protocol(e, setting, model));
    why
}

/// G-B4, G-B8 and G-B16: the aggregate rate of c streams on c prompts at temperature 0, against the
/// baseline's historical rate and, in a comparison, against what the control reached there.
///
/// G-I1, isolation: speed is worth nothing if the streams of a batch disturb each other. Every one of
/// them must emit the text its prompt gets alone, at every K that ran. Only sparkplug claims that (the
/// baseline's kernels round differently in a batch), so only sparkplug is judged on it.
fn batch_gates(e: &Value) -> Vec<Gate> {
    let mut out = vec![];
    let (mut streams, mut differing, mut first, mut off) = (0, 0, None, vec![]);
    // G-I1 promises no speed, so that the recipe of the speed gates is no condition of it.
    for (id, c, floor) in G_B {
        let ran = settings_of(e, c, 0.0);
        if ran.is_empty() {
            off.push(format!("c{c} did not run"));
            continue;
        }
        for s in &ran {
            for w in off_batch_protocol(e, s, c, off_model_in_either_recipe) {
                if !off.contains(&w) {
                    off.push(w);
                }
            }
            let name = K::from_json(&s["k"]).map_or(format!("c{c}"), |k| format!("c{c} at K = {k}"));
            let alone = &s["summary"]["as_solo"];
            if alone.is_null() {
                off.push(format!("{name} was not held against its prompts alone"));
            }
            streams += alone["streams"].as_u64().unwrap_or(0);
            differing += alone["differing"].as_u64().unwrap_or(0);
            first = first.or(alone["first"].as_str().map(|f| format!("{name} {f}")));
        }

        let s = ran[0];
        let mut why = off_batch_protocol(e, s, c, off_model);
        why.extend(off_gate_k(e, s));
        let mean = s["summary"]["tok_s_incl_ttft"]["mean"].as_f64();
        let mut value = rate_value(e, s);
        let control = &s["control"];
        let reached = control["tok_s_incl_ttft"].as_f64();
        if control.is_object() {
            let _ = write!(value, " · control {} {} tok/s", control["label"].as_str().unwrap_or("?"), num(reached, 2));
            why.extend(control["off"].as_array().into_iter().flatten().filter_map(Value::as_str).map(|w| format!("the control: {w}")));
        }
        let criterion = format!(
            "c{c}, temperature 0, K = {GATE_K} or the engine's choice, suite prompt i on stream i: tok/s incl. TTFT, mean of {GATE_WARM_PASSES} warm passes of {GATE_MAX_TOKENS} tokens a stream ≥ {floor}, and in a comparison ≥ the control's"
        );
        let (verdict, reason) = judged(why, mean, reached.map_or(floor, |r| r.max(floor)));
        out.push(Gate::new(id, criterion, value, verdict, reason));
    }
    if !out.is_empty() && e["target"]["server"] == "sparkplug" {
        let (verdict, reason) = match (off.is_empty(), differing) {
            (false, _) => (Verdict::NotJudged, Some(off.join("; "))),
            (true, 0) => (Verdict::Pass, None),
            (true, _) => (Verdict::Fail, first),
        };
        let batches = G_B.map(|(_, c, _)| format!("c{c}")).join(", ");
        let criterion = format!("{batches}, temperature 0, every K that ran: every stream emits the text its prompt gets alone");
        out.push(Gate::new("G-I1", criterion, format!("{differing} of {streams} streams differ"), verdict, reason));
    }
    out
}

/// A setting's key without the K it asked for. Only a sparkplug server can be asked for one, so this
/// is what the same setting is called on any other.
fn key_of_any_k(s: &Value) -> &str {
    let key = s["key"].as_str().unwrap_or("?");
    K::from_json(&s["k"]).and_then(|k| key.strip_suffix(&format!("_k{k}"))).unwrap_or(key)
}

/// Puts next to each batch setting what the control reached there. A sparkplug control is not the baseline.
fn attach_control(e: &mut Value, control: &BTreeMap<String, (&Value, &Value)>) {
    if e["config"]["prompts"] != "suite" {
        return;
    }
    for s in e["results"]["settings"].as_array_mut().into_iter().flatten() {
        let Some((ce, cs)) = control.get(key_of_any_k(s)).filter(|(ce, _)| ce["target"]["server"] != "sparkplug") else { continue };
        let c = s["concurrency"].as_u64().unwrap_or(0) as usize;
        if G_B.iter().any(|g| g.1 == c) {
            let mut off = off_batch_protocol(ce, cs, c, off_model);
            off.extend(off_gate_k(ce, cs));
            s["control"] = json!({"label": ce["label"], "tok_s_incl_ttft": cs["summary"]["tok_s_incl_ttft"]["mean"], "off": off});
        }
    }
}

/// What keeps a GSM8K result from being judged at all: another run than the gate's.
fn off_gsm8k_protocol(e: &Value) -> Vec<String> {
    let (cfg, n) = (&e["config"], e["results"]["summary"]["n"].as_u64().unwrap_or(0));
    let mut why = vec![];
    if n != gsm8k::GATE_ITEMS as u64 {
        why.push(format!("the gate is {} items; this run has {n}", gsm8k::GATE_ITEMS));
    }
    if cfg["concurrency"].is_null() {
        why.push("per-item rows alone do not say how they were measured".into());
    } else {
        let (one, eight) = (gsm8k::GATE_CONCURRENCY, gsm8k::BATCHED_CONCURRENCY);
        if ![Some(one), Some(eight)].contains(&cfg["concurrency"].as_u64()) {
            why.push(format!("concurrency {}, not {one} or {eight}", cfg["concurrency"]));
        }
        for (field, want) in [("max_tokens", json!(gsm8k::GATE_MAX_TOKENS)), ("temperature", json!(0.0))] {
            if cfg[field] != want {
                why.push(format!("{field} {}, not {want}", cfg[field]));
            }
        }
        if cfg["instruction"] != gsm8k::INSTRUCTION {
            why.push("another instruction than the baseline harness's".into());
        }
    }
    why.extend(off_fields(e, 0.0, false));
    why.extend(off_model(e));
    why
}

/// What keeps a pairing from standing for the baseline: a pairing that does not exist, or one whose
/// control is incomplete or not the baseline.
fn off_pairing(paired: &Value) -> Option<String> {
    let some = |k: &str| list_len(&paired[k]) > 0;
    if !paired.is_object() {
        Some("no baseline per-item results to pair with (--gsm8k-baseline FILE)".into())
    } else if some("only_control") || some("only_candidate") {
        Some("the baseline's items are not this run's items".into())
    } else if !paired["control_failed"].is_array() {
        Some("the pairing does not say whether every baseline request succeeded: pair again with `compare`".into())
    } else if some("control_failed") {
        Some(format!("{} baseline request(s) failed, which is not a wrong answer: measure the baseline again", list_len(&paired["control_failed"])))
    } else if paired["control_server"] == "sparkplug" {
        Some("the control is a sparkplug server, not the baseline".into())
    } else {
        None
    }
}

/// G-Q1: GSM8K-300 at concurrency 1, ≥ 285 correct and McNemar p ≥ 0.05 against the baseline's
/// per-item results. G-Q1@c8: the same with eight questions at a time. What the run shows by itself
/// (a failed request, too few correct) fails it without a pairing.
fn gsm8k_gates(e: &Value, pairing_issue: Option<&str>) -> Vec<Gate> {
    let r = &e["results"];
    let s = &r["summary"];
    let (n, correct, errors) = (s["n"].as_u64().unwrap_or(0), s["correct"].as_u64().unwrap_or(0), s["errors"].as_u64().unwrap_or(0));
    let paired = &r["paired"];
    let p = paired["exact_two_sided_p"].as_f64();
    let (id, concurrency) = match e["config"]["concurrency"].as_u64() {
        Some(gsm8k::BATCHED_CONCURRENCY) => ("G-Q1@c8", gsm8k::BATCHED_CONCURRENCY),
        _ => ("G-Q1", gsm8k::GATE_CONCURRENCY),
    };
    let criterion = format!(
        "GSM8K-{} at concurrency {concurrency}: ≥ {} correct and exact McNemar p ≥ {} against the baseline's per-item results",
        gsm8k::GATE_ITEMS,
        gsm8k::GATE_MIN_CORRECT,
        gsm8k::GATE_ALPHA
    );
    let mut value = format!("{correct} / {n} correct");
    if let Some(p) = p {
        let _ = write!(
            value,
            " · p = {p:.4} vs {} (lost {}, gained {})",
            paired["control_label"].as_str().unwrap_or("baseline"),
            list_len(&paired["lost"]),
            list_len(&paired["gained"])
        );
    }
    let why = off_gsm8k_protocol(e);
    let (verdict, reason) = if !why.is_empty() {
        (Verdict::NotJudged, Some(why.join("; ")))
    } else if errors > 0 {
        (Verdict::Fail, Some(format!("{errors} request(s) failed")))
    } else if correct < gsm8k::GATE_MIN_CORRECT {
        (Verdict::Fail, Some(format!("{correct} < {}", gsm8k::GATE_MIN_CORRECT)))
    } else {
        let why = pairing_issue.map(str::to_owned).or_else(|| off_pairing(paired));
        match (why, p) {
            (Some(why), _) => (Verdict::NotJudged, Some(why)),
            (None, None) => (Verdict::NotJudged, Some("the pairing has no p".into())),
            (None, Some(p)) if p >= gsm8k::GATE_ALPHA => (Verdict::Pass, None),
            (None, Some(p)) => (Verdict::Fail, Some(format!("p = {p:.4} < {}", gsm8k::GATE_ALPHA))),
        }
    };
    vec![Gate::new(id, criterion, value, verdict, reason)]
}

pub(crate) fn list_len(v: &Value) -> usize {
    v.as_array().map_or(0, Vec::len)
}

/// G-A2: Needle at 32K, 3 / 3, on the study's three prompts.
fn needle_gates(e: &Value) -> Vec<Gate> {
    let cfg = &e["config"];
    let cases = e["results"]["cases"].as_array().cloned().unwrap_or_default();
    let passed = cases.iter().filter(|c| c["passed"] == true).count();
    let errors = cases.iter().filter(|c| c["error"].is_string()).count();
    let mut why = vec![];
    if cases.len() != G_A2_CASES {
        why.push(format!("{} of {G_A2_CASES} cases ran", cases.len()));
    } else if cases.iter().zip(prompts::NEEDLE_BLAKE3_16).any(|(c, pin)| c["prompt_blake3_16"] != pin) {
        why.push(format!("the prompts are not the gate's (BLAKE3 {})", prompts::NEEDLE_BLAKE3_16.join(", ")));
    }
    if cfg["max_tokens"].as_u64() != Some(GATE_MAX_TOKENS) || cfg["temperature"].as_f64() != Some(0.0) {
        why.push(format!("max_tokens {} and temperature {}, not {GATE_MAX_TOKENS} and 0", cfg["max_tokens"], cfg["temperature"]));
    }
    if let Some(n) = cases.iter().filter_map(|c| c["prompt_tokens"].as_u64()).min().filter(|n| *n < G_A2_MIN_PROMPT_TOKENS) {
        why.push(format!("the server counted {n} prompt tokens: not a 32K context"));
    } else if cases.iter().any(|c| c["prompt_tokens"].is_null() && !c["error"].is_string()) {
        // A failed request has no usage to check.
        why.push("the server does not say how many tokens it read: not known to be a 32K context".into());
    }
    why.extend(off_fields(e, 0.0, false));
    why.extend(off_model_in_either_recipe(e));
    let (verdict, reason) = if !why.is_empty() {
        (Verdict::NotJudged, Some(why.join("; ")))
    } else if passed == G_A2_CASES {
        (Verdict::Pass, None)
    } else {
        (Verdict::Fail, (errors > 0).then(|| format!("{errors} request(s) failed")))
    };
    vec![Gate::new("G-A2", "Needle at 32K: 3 / 3 (depths 0.1, 0.5, 0.9; temperature 0; 256 tokens)", format!("{passed} / {}", cases.len()), verdict, reason)]
}

/// Every gate of a set of results: fails first decide the exit code of `--gate`.
pub fn all_gates(results: &[Value]) -> Vec<Gate> {
    results.iter().flat_map(gates).collect()
}

// ---------------------------------------------------------------------------------------------
// Loading.

/// Results from files and directories: a directory contributes every `*.json` envelope in it (and,
/// where it has no envelope of the kind, its `*.jsonl` GSM8K rows and the run files of
/// `spark-real-bench`); a `.jsonl` file is read as GSM8K per-item rows — this tool's or the baseline
/// harness's own `gsm.jsonl`.
pub fn load(paths: &[PathBuf]) -> Result<Vec<Value>, String> {
    let mut out = vec![];
    for p in paths {
        if p.is_dir() {
            let mut files: Vec<PathBuf> = std::fs::read_dir(p).map_err(|e| format!("{}: {e}", p.display()))?.filter_map(|d| d.ok().map(|d| d.path())).collect();
            files.sort();
            let (mut here, mut run_files): (Vec<Value>, Vec<Value>) = (vec![], vec![]);
            for f in files.iter().filter(|f| f.extension().is_some_and(|x| x == "json")) {
                let v = read_json(f)?;
                if v["tool"] == TOOL {
                    here.push(v);
                } else if v["schema"] == real_bench::RUN_SCHEMA {
                    run_files.push(v);
                }
            }
            if !here.iter().any(|v| v["kind"] == "real-bench") {
                here.extend(run_files.iter().map(real_bench::envelope_of_run_file));
            }
            if !here.iter().any(|v| v["kind"] == "gsm8k") {
                for f in files.iter().filter(|f| f.extension().is_some_and(|x| x == "jsonl")) {
                    if let Ok(v) = gsm8k_rows_envelope(f) {
                        here.push(v);
                    }
                }
            }
            if here.is_empty() {
                return Err(format!("{}: no prod-bench result in this directory", p.display()));
            }
            out.extend(here);
        } else if p.extension().is_some_and(|x| x == "jsonl") {
            out.push(gsm8k_rows_envelope(p)?);
        } else {
            let v = read_json(p)?;
            if v["schema"] == real_bench::RUN_SCHEMA {
                out.push(real_bench::envelope_of_run_file(&v));
            } else if v["tool"] == TOOL {
                out.push(v);
            } else {
                return Err(format!("{}: not a prod-bench result", p.display()));
            }
        }
    }
    Ok(out)
}

pub(crate) fn read_json(p: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: not JSON: {e}", p.display()))
}

/// GSM8K per-item rows wrapped as a result.
fn gsm8k_rows_envelope(p: &Path) -> Result<Value, String> {
    let rows = gsm8k::load_rows(p)?;
    let label = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let results = json!({"summary": gsm8k::summary(&rows, None), "rows": gsm8k::compact(&rows), "source": p.display().to_string()});
    Ok(envelope("gsm8k", &label, json!({"source": p.display().to_string()}), json!({"rows_file": p.display().to_string()}), results, 0, 0.0))
}

// ---------------------------------------------------------------------------------------------
// Markdown.

pub(crate) fn num(x: Option<f64>, decimals: usize) -> String {
    x.filter(|v| v.is_finite()).map_or("—".into(), |v| format!("{v:.decimals$}"))
}

pub(crate) fn pm(series: &Value, decimals: usize) -> String {
    match (series["mean"].as_f64(), series["sd"].as_f64()) {
        (Some(m), Some(sd)) => format!("{m:.decimals$} ± {sd:.decimals$}"),
        (Some(m), None) => format!("{m:.decimals$}"),
        _ => "—".into(),
    }
}

pub(crate) fn pct(x: Option<f64>) -> String {
    x.map_or("—".into(), |v| format!("{:.2} %", 100.0 * v))
}

/// Text that is safe in a Markdown table cell.
pub(crate) fn cell(s: &str, max: usize) -> String {
    let flat: String = s.chars().map(|c| if c == '\n' || c == '\r' { ' ' } else { c }).collect();
    let cut: String = flat.chars().take(max).collect();
    let cut = if flat.chars().count() > max { format!("{cut}…") } else { cut };
    cut.replace('|', "\\|")
}

pub(crate) fn target_line(e: &Value) -> String {
    let t = &e["target"];
    let mut s =
        format!("`{}` · model `{}` · server {}", t["url"].as_str().unwrap_or("?"), t["model"].as_str().unwrap_or("?"), t["server"].as_str().unwrap_or("?"));
    if let Some(k) = K::from_json(&t["mtp_k"]) {
        let _ = write!(s, " (mtp_k {k})");
    }
    if let Some(sha) = t["build_info"]["git_sha"].as_str() {
        let _ = write!(s, " · server git {sha}");
    }
    if let Some(u) = t["x_sparkplug"]["artifact_uuid"].as_str() {
        let _ = write!(s, " · artifact {u}");
    }
    s
}

/// The Markdown of one decode result.
pub fn decode_markdown(e: &Value) -> String {
    let cfg = &e["config"];
    let mut md = String::new();
    let (title, of) = match cfg["prompts"].as_str() {
        Some("suite") => ("a prompt of its own for each stream", " (stream 0)"),
        Some("kinds") => ("five kinds of text, one stream", " (the first)"),
        _ => ("protocol of the baseline study (vLLM fork at commit f3884eb)", ""),
    };
    let ks: Vec<String> = cfg["k"].as_array().into_iter().flatten().filter_map(K::from_json).map(|k| k.to_string()).collect();
    let _ = writeln!(md, "## Decode — {title}\n");
    let _ = writeln!(md, "Target: {}  ", target_line(e));
    let _ = writeln!(
        md,
        "Prompt: {} · BLAKE3 `{}`{} · {} prompt set · {}max_tokens {} · ignore_eos {} · {} warm-up + {} warm passes · seeds {} · order interleaved\n",
        cfg["prompt_source"].as_str().unwrap_or("?"),
        cfg["prompt_blake3_16"].as_str().unwrap_or("?"),
        of,
        cfg["prompts"].as_str().unwrap_or("?"),
        if ks.is_empty() { String::new() } else { format!("K {} · ", ks.join(", ")) },
        cfg["max_tokens"],
        cfg["ignore_eos"],
        cfg["warmup_passes"],
        cfg["warm_passes"],
        cfg["seeds"]
    );
    let _ = writeln!(
        md,
        "| setting | warm passes | decode tok/s (mean ± SD) | tok/s incl. TTFT (mean ± SD) | TTFT p50 / p95 ms | ITL p50 / p95 / p99 ms | TPOT ms | tokens/chunk | MTP acceptance | drafts/step | mode | cached (min) | protocol |"
    );
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|");
    let mut notes = vec![];
    for s in settings(e) {
        let sm = &s["summary"];
        let (ttft, itl, tpot) = (Dist::from_json(&sm["ttft_ms"]), Dist::from_json(&sm["itl_ms"]), Dist::from_json(&sm["tpot_ms"]));
        let conf = &sm["conformance"];
        let key = s["key"].as_str().unwrap_or("?");
        for n in conf["notes"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            notes.push(format!("{key}: {n}"));
        }
        // Only where the name says otherwise: on the bench prompt every stream sends the same on purpose.
        let shared = shared_prompts(s).filter(|_| cfg["prompts"] == "suite");
        notes.extend(shared.iter().map(|n| format!("{key}: {n}")));
        let _ = writeln!(
            md,
            "| {key} | {} | {} | {} | {} / {} | {} / {} / {} | {} | {} | {} | {} | {} | {} | {} |",
            sm["warm_passes"],
            pm(&sm["decode_tok_s"], 2),
            pm(&sm["tok_s_incl_ttft"], 2),
            num(ttft.as_ref().map(|d| d.p50), 1),
            num(ttft.as_ref().map(|d| d.p95), 1),
            num(itl.as_ref().map(|d| d.p50), 2),
            num(itl.as_ref().map(|d| d.p95), 2),
            num(itl.as_ref().map(|d| d.p99), 2),
            num(tpot.as_ref().map(|d| d.mean), 2),
            num(sm["tokens_per_chunk"].as_f64(), 2),
            pct(sm["acceptance"].as_f64()),
            num(sm["drafts_per_step"].as_f64(), 2),
            Some(sm["modes"].as_array().into_iter().flatten().filter_map(Value::as_str).collect::<Vec<_>>().join(", "))
                .filter(|m| !m.is_empty())
                .unwrap_or("—".into()),
            pct(conf["min_cached_ratio"].as_f64()),
            match (conf["ok"] == true, &shared) {
                (false, _) => "**not comparable**",
                (true, Some(_)) => "**shared prompts**",
                (true, None) => "ok",
            },
        );
    }
    let _ = writeln!(
        md,
        "\ndecode tok/s = Σ(completion_tokens − 1) ÷ (t_last − t_first) over the c streams of a pass = 255 · c ÷ (t_last − t_first) at 256 tokens a stream; \
         tok/s incl. TTFT = Σ completion_tokens ÷ (last stream end − first request sent). TTFT = request sent → first chunk with text. ITL = gap between consecutive chunks with text (with MTP a chunk can carry several tokens: tokens/chunk); TPOT = (t_last − t_first) ÷ (completion_tokens − 1) per stream. Percentiles interpolate linearly; TTFT, ITL and TPOT pool every stream of every warm pass."
    );
    let held: Vec<(&Value, &Value)> = settings(e).into_iter().map(|s| (&s["key"], &s["summary"]["as_solo"])).filter(|(_, a)| a.is_object()).collect();
    if !held.is_empty() {
        let _ = writeln!(md, "\nStreams whose text is not what their prompt gets alone at temperature 0:\n");
        for (key, a) in held {
            let first = a["first"].as_str().map(|f| format!("; the first: {f}")).unwrap_or_default();
            let _ = writeln!(md, "- {}: {} of {}{first}", key.as_str().unwrap_or("?"), a["differing"], a["streams"]);
        }
    }
    if cfg["prompts"] == "kinds" {
        md.push_str(&kinds_markdown(e));
    }
    if !notes.is_empty() {
        let _ = writeln!(md, "\nProtocol notes:\n");
        for n in notes {
            let _ = writeln!(md, "- {n}");
        }
    }
    md
}

/// What the kinds of text turned out to be, and how far the edit is from the rate the project aims for.
fn kinds_markdown(e: &Value) -> String {
    let mut md = String::from(
        "\nWhat was written, in the last pass:\n\n| setting | asked for | from the prompt | said before | against the first K | begins |\n|---|---|---:|---:|---|---|\n",
    );
    let all = settings(e);
    let share = |x: &Value| x.as_f64().map_or("—".into(), |x| format!("{:.0} %", 100.0 * x));
    let mut best: Option<(f64, &str)> = None;
    for s in &all {
        let pin = &s["prompts_blake3_16"][0];
        let kind = KINDS.iter().find(|k| *pin == k.blake3_16);
        let (key, text) = (s["key"].as_str().unwrap_or("?"), s["text"].as_str().unwrap_or_default());
        // At temperature 0 speculation changes no token, so neither does K.
        let reference = all.iter().find(|r| r["prompts_blake3_16"][0] == *pin && r["temperature"] == s["temperature"]);
        let same = match reference.filter(|r| r["key"] != s["key"] && s["temperature"].as_f64() == Some(0.0)) {
            None => "—".into(),
            Some(r) => match decode::leaves_at(r["text"].as_str().unwrap_or_default(), text) {
                None => "the same text".into(),
                Some(at) => format!("**another text** from character {at}"),
            },
        };
        let _ = writeln!(
            md,
            "| {key} | {} | {} | {} | {same} | `{}` |",
            kind.map_or("?", |k| k.what),
            share(&s["copied"]),
            share(&s["repeated"]),
            cell(text.trim(), 60).replace('`', "'")
        );
        if kind == Some(&KINDS[0]) {
            let rate = s["summary"]["tok_s_incl_ttft"]["mean"].as_f64().filter(|r| best.is_none_or(|(b, _)| *r > b));
            best = rate.map(|r| (r, key)).or(best);
        }
    }
    let _ = writeln!(
        md,
        "\nAn edit or a quotation is mostly from the prompt, new text is not. Text that mostly repeats what it said before is a model going round in circles: its rate means nothing."
    );
    if let Some((rate, key)) = best {
        let aim = prompts::EDIT_AIM_TOK_S;
        let _ = writeln!(
            md,
            "\nAimed for on a whole-file edit, and not a gate: {aim:.0} tok/s incl. TTFT. Best here: {rate:.2} ({key}), {:.0} % of it.",
            100.0 * rate / aim
        );
    }
    md
}

/// The Markdown of one GSM8K result.
pub fn gsm8k_markdown(e: &Value) -> String {
    let (cfg, s) = (&e["config"], &e["results"]["summary"]);
    let mut md = String::new();
    let _ = writeln!(md, "## GSM8K\n");
    if e["target"]["url"].is_string() {
        let _ = writeln!(md, "Target: {}  ", target_line(e));
        let _ = writeln!(
            md,
            "Dataset: `{}` (BLAKE3 `{}`) · first {} items · temperature 0 · max_tokens {} · concurrency {}\n",
            cfg["dataset"].as_str().unwrap_or("?"),
            cfg["dataset_blake3_16"].as_str().unwrap_or("?"),
            cfg["limit"],
            cfg["max_tokens"],
            cfg["concurrency"]
        );
    } else {
        let _ = writeln!(md, "Per-item rows from `{}`\n", cfg["rows_file"].as_str().unwrap_or("?"));
    }
    let _ = writeln!(md, "| items | correct | accuracy | truncated | no extraction | errors | tokens generated | wall s | agg tok/s |");
    let _ = writeln!(md, "|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let _ = writeln!(
        md,
        "| {} | {} | {} % | {} | {} | {} | {} | {} | {} |",
        s["n"],
        s["correct"],
        num(s["accuracy_pct"].as_f64(), 2),
        s["truncated_count"],
        s["no_extract_count"],
        s["errors"],
        s["total_completion_tokens"],
        num(s["wall_s"].as_f64(), 1),
        num(s["agg_tok_s"].as_f64(), 2)
    );
    let p = &e["results"]["paired"];
    if p.is_object() {
        let _ = writeln!(md, "\nPaired by idx against `{}`:\n", p["control_label"].as_str().unwrap_or("baseline"));
        md.push_str(&paired_table(p, "baseline", "this run"));
    }
    md
}

fn paired_table(p: &Value, control: &str, candidate: &str) -> String {
    let mut md = String::new();
    let _ = writeln!(
        md,
        "| items paired | {control} correct | {candidate} correct | both correct | both wrong | lost | gained | {control} failed | exact McNemar p |"
    );
    let _ = writeln!(md, "|---:|---:|---:|---:|---:|---|---|---|---:|");
    let ids = |v: &Value| {
        let a: Vec<String> = v.as_array().into_iter().flatten().map(|x| x.to_string()).collect();
        if a.is_empty() {
            "—".to_string()
        } else {
            format!("{} ({})", a.len(), a.join(", "))
        }
    };
    let _ = writeln!(
        md,
        "| {} | {} | {} | {} | {} | {} | {} | {} | {} |",
        p["items"],
        p["control_correct"],
        p["candidate_correct"],
        p["both_correct"],
        p["both_wrong"],
        ids(&p["lost"]),
        ids(&p["gained"]),
        ids(&p["control_failed"]),
        num(p["exact_two_sided_p"].as_f64(), 4)
    );
    md
}

/// The Markdown of one Needle result.
pub fn needle_markdown(e: &Value) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "## Needle at 32K\n");
    let _ = writeln!(md, "Target: {}\n", target_line(e));
    let _ = writeln!(md, "| depth | row | prompt tokens | expected | answer | finish | result |");
    let _ = writeln!(md, "|---:|---:|---:|---|---|---|---|");
    for c in e["results"]["cases"].as_array().into_iter().flatten() {
        let answer = c["answer"]
            .as_str()
            .map(|a| format!("`{}`", cell(a.trim(), 48)))
            .unwrap_or_else(|| format!("error: {}", cell(c["error"].as_str().unwrap_or("?"), 60)));
        let _ = writeln!(
            md,
            "| {} | {} | {} | `{}` | {answer} | {} | {} |",
            c["depth"],
            c["position"],
            c["prompt_tokens"].as_u64().map_or("—".into(), |n| n.to_string()),
            c["code"].as_str().unwrap_or("?"),
            c["finish_reason"].as_str().unwrap_or("—"),
            if c["passed"] == true { "pass" } else { "**FAIL**" }
        );
    }
    md
}

pub(crate) fn gates_markdown(gates: &[Gate]) -> String {
    let mut md = String::new();
    if gates.is_empty() {
        return md;
    }
    let _ = writeln!(md, "## Gates\n");
    let _ = writeln!(md, "| gate | criterion | value | verdict |");
    let _ = writeln!(md, "|---|---|---|---|");
    for g in gates {
        let verdict = match (g.verdict, &g.reason) {
            (Verdict::Pass, _) => "pass".to_string(),
            (Verdict::Fail, None) => "**FAIL**".to_string(),
            (Verdict::Fail, Some(r)) => format!("**FAIL** ({})", cell(r, 200)),
            (Verdict::NotJudged, r) => format!("not judged ({})", cell(r.as_deref().unwrap_or("?"), 200)),
        };
        let _ = writeln!(md, "| {} | {} | {} | {verdict} |", g.id, cell(&g.criterion, 200), cell(&g.value, 120));
    }
    md
}

/// One side's results as one Markdown document.
pub fn markdown(results: &[Value]) -> String {
    let label = results.first().and_then(|e| e["label"].as_str()).unwrap_or("results");
    let mut md = format!("# prod-bench — {label}\n\n");
    if let Some(e) = results.first() {
        let _ = writeln!(md, "Harness: {} {} (git {}).\n", TOOL, e["version"].as_str().unwrap_or("?"), e["git_sha"].as_str().unwrap_or("?"));
    }
    if let Some(line) = load_line(results) {
        let _ = writeln!(md, "{line}\n");
    }
    for e in results {
        md.push_str(&match e["kind"].as_str() {
            Some("decode") => decode_markdown(e),
            Some("gsm8k") => gsm8k_markdown(e),
            Some("needle") => needle_markdown(e),
            Some("long") => long::markdown(e),
            Some("load") => load::markdown(e),
            Some("real-bench") => real_bench::markdown(e),
            _ => continue,
        });
        md.push('\n');
    }
    md.push_str(&gates_markdown(&all_gates(results)));
    md
}

// ---------------------------------------------------------------------------------------------
// Comparison.

/// A candidate's results against a control's.
pub struct Comparison {
    pub json: Value,
    pub markdown: String,
    /// The candidate's gates, judged with what this comparison measured.
    pub gates: Vec<Gate>,
}

pub(crate) fn label_of(side: &[Value]) -> String {
    side.iter().find_map(|e| e["label"].as_str()).unwrap_or("?").to_string()
}

fn of_kind<'a>(side: &'a [Value], kind: &str) -> Vec<&'a Value> {
    side.iter().filter(|e| e["kind"] == kind).collect()
}

/// A GSM8K pairing has one control. Other result kinds do not count.
pub fn one_gsm8k_control(side: &[Value]) -> Result<Option<&Value>, String> {
    let controls = of_kind(side, "gsm8k");
    match controls.as_slice() {
        [] => Ok(None),
        [only] => Ok(Some(only)),
        _ => Err(format!("ambiguous GSM8K control: found {} GSM8K results; select one result file", controls.len())),
    }
}

pub(crate) fn values(series: &Value) -> Vec<f64> {
    series["values"].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default()
}

pub(crate) fn diff_json(d: &Option<Difference>) -> Value {
    match d {
        Some(d) => {
            json!({"control_mean": d.control_mean, "candidate_mean": d.candidate_mean, "diff": d.diff, "rel": d.rel, "se": d.se, "verdict": d.verdict.name()})
        }
        None => Value::Null,
    }
}

pub(crate) fn diff_cells(d: &Option<Difference>) -> (String, String, String) {
    match d {
        Some(d) => (format!("{:+.2} %", 100.0 * d.rel), format!("{:.2}", d.se), d.verdict.name().to_string()),
        None => ("—".into(), "—".into(), "needs ≥ 2 passes a side".into()),
    }
}

/// Settings of every decode result of a side, by key (`c1_t0`); a later result's setting replaces an earlier one's.
fn decode_settings(side: &[Value]) -> BTreeMap<String, (&Value, &Value)> {
    let mut m = BTreeMap::new();
    for e in of_kind(side, "decode") {
        for s in settings(e) {
            m.insert(s["key"].as_str().unwrap_or("?").to_string(), (e, s));
        }
    }
    m
}

pub fn compare(control: &[Value], candidate: &[Value]) -> Comparison {
    let (cl, dl) = (label_of(control), label_of(candidate));
    // The candidate as it is judged here: its files may hold a pairing with another control.
    let mut judged: Vec<Value> = candidate.to_vec();
    let mut warnings: Vec<String> = vec![];
    let mut md = format!("# prod-bench comparison — {dl} (candidate) against {cl} (control)\n\n");
    if let (Some(a), Some(b)) = (control.iter().find(|e| e["target"]["url"].is_string()), candidate.iter().find(|e| e["target"]["url"].is_string())) {
        let _ = writeln!(md, "Control: {}  \nCandidate: {}\n", target_line(a), target_line(b));
    }

    // Decode.
    let (a, b) = (decode_settings(control), decode_settings(candidate));
    let mut decode_rows = vec![];
    if !a.is_empty() || !b.is_empty() {
        let _ = writeln!(md, "## Decode\n");
        let _ = writeln!(
            md,
            "Verdict (the study's gate G4): **win** = candidate mean above the control's by > {:.0} % and by > {:.0} standard errors of the difference; \
             **regression** = below by > {:.0} % and by > {:.0} SE; otherwise **parity**. SE = √(sd²ₐ/nₐ + sd²ᵦ/nᵦ).\n",
            100.0 * stats::WIN_REL,
            stats::SE_MULTIPLE,
            100.0 * stats::REGRESSION_REL,
            stats::SE_MULTIPLE
        );
        let _ = writeln!(
            md,
            "| setting | decode tok/s control | candidate | Δ | SE | verdict | tok/s incl. TTFT control | candidate | Δ | verdict | TTFT p50 ms ctl / cand | ITL p50 ms ctl / cand | ITL p99 ms ctl / cand |"
        );
        let _ = writeln!(md, "|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|");
        // A control that runs one K stands against each K of the candidate.
        let of = |sb: &Value| [sb["key"].as_str().unwrap_or("?"), key_of_any_k(sb)].into_iter().find_map(|k| a.get_key_value(k));
        for key in a.keys().filter(|k| !b.values().any(|(_, sb)| of(sb).is_some_and(|(key, _)| key == *k))) {
            warnings.push(format!("decode {key}: measured on the control only"));
        }
        for (key, (eb, sb)) in &b {
            let Some((_, (ea, sa))) = of(sb) else {
                warnings.push(format!("decode {key}: measured on the candidate only"));
                continue;
            };
            for field in ["prompt_blake3_16", "max_tokens", "ignore_eos", "prompts", "warm_passes"] {
                if ea["config"][field] != eb["config"][field] {
                    warnings.push(format!("decode {key}: `{field}` differs ({} against {}): not the same protocol", ea["config"][field], eb["config"][field]));
                }
            }
            if sa["prompts_blake3_16"] != sb["prompts_blake3_16"] {
                warnings.push(format!("decode {key}: the streams did not send the same prompts"));
            }
            for (side, s) in [("control", sa), ("candidate", sb)] {
                if s["summary"]["conformance"]["ok"] != true {
                    warnings.push(format!("decode {key}: the {side}'s passes did not follow the protocol"));
                }
            }
            let (ma, mb) = (&sa["summary"], &sb["summary"]);
            let dd = stats::difference(&values(&ma["decode_tok_s"]), &values(&mb["decode_tok_s"]));
            let di = stats::difference(&values(&ma["tok_s_incl_ttft"]), &values(&mb["tok_s_incl_ttft"]));
            let (d_rel, d_se, d_v) = diff_cells(&dd);
            let (i_rel, _, i_v) = diff_cells(&di);
            let q = |s: &Value, k: &str, f: fn(&Dist) -> f64| num(Dist::from_json(&s[k]).as_ref().map(f), 2);
            let _ = writeln!(
                md,
                "| {key} | {} | {} | {d_rel} | {d_se} | {d_v} | {} | {} | {i_rel} | {i_v} | {} / {} | {} / {} | {} / {} |",
                pm(&ma["decode_tok_s"], 2),
                pm(&mb["decode_tok_s"], 2),
                pm(&ma["tok_s_incl_ttft"], 2),
                pm(&mb["tok_s_incl_ttft"], 2),
                q(ma, "ttft_ms", |d| d.p50),
                q(mb, "ttft_ms", |d| d.p50),
                q(ma, "itl_ms", |d| d.p50),
                q(mb, "itl_ms", |d| d.p50),
                q(ma, "itl_ms", |d| d.p99),
                q(mb, "itl_ms", |d| d.p99),
            );
            decode_rows.push(json!({"key": key, "control": ma, "candidate": mb, "decode_tok_s": diff_json(&dd), "tok_s_incl_ttft": diff_json(&di)}));
        }
        judged.iter_mut().filter(|e| e["kind"] == "decode").for_each(|e| attach_control(e, &a));
        md.push('\n');
    }

    // GSM8K.
    let (ga, gb) = (one_gsm8k_control(control), of_kind(candidate, "gsm8k"));
    let pairing_issue = ga.as_ref().err().filter(|_| !gb.is_empty()).map(String::as_str);
    let mut gsm = Value::Null;
    if let Some(reason) = pairing_issue {
        warnings.push(format!("gsm8k: cannot pair: {reason}"));
        for e in judged.iter_mut().filter(|e| e["kind"] == "gsm8k") {
            if let Some(results) = e["results"].as_object_mut() {
                results.remove("paired");
            }
        }
    } else if let (Ok(Some(x)), Some(y)) = (ga.as_ref(), gb.first()) {
        let _ = writeln!(md, "## GSM8K (paired by idx)\n");
        let against = Control::of(x);
        let mut paired: Vec<_> = judged.iter_mut().filter(|e| e["kind"] == "gsm8k").map(|e| attach_pairing(e, &against)).collect();
        match paired.remove(0) {
            Ok(p) => {
                let _ = writeln!(md, "| | {cl} (control) | {dl} (candidate) |");
                let _ = writeln!(md, "|---|---:|---:|");
                let (sx, sy) = (&x["results"]["summary"], &y["results"]["summary"]);
                for (name, k) in [
                    ("items", "n"),
                    ("correct", "correct"),
                    ("truncated", "truncated_count"),
                    ("no extraction", "no_extract_count"),
                    ("tokens generated", "total_completion_tokens"),
                ] {
                    let _ = writeln!(md, "| {name} | {} | {} |", sx[k], sy[k]);
                }
                let _ = writeln!(md);
                md.push_str(&paired_table(&p.json(), "control", "candidate"));
                if !p.only_control.is_empty() || !p.only_candidate.is_empty() {
                    warnings.push(format!("gsm8k: {} item(s) on the control only, {} on the candidate only", p.only_control.len(), p.only_candidate.len()));
                }
                if !p.control_failed.is_empty() {
                    warnings
                        .push(format!("gsm8k: {} control request(s) failed and are paired with nothing: measure the control again", p.control_failed.len()));
                }
                gsm = json!({"control": sx, "candidate": sy, "paired": p.json()});
            }
            Err(err) => warnings.push(format!("gsm8k: cannot pair: {err}")),
        }
        md.push('\n');
    }

    // Needle.
    let (na, nb) = (of_kind(control, "needle"), of_kind(candidate, "needle"));
    let mut needle = Value::Null;
    if let (Some(x), Some(y)) = (na.first(), nb.first()) {
        let _ = writeln!(md, "## Needle at 32K\n");
        let _ = writeln!(md, "| depth | {cl} (control) | {dl} (candidate) |");
        let _ = writeln!(md, "|---:|---|---|");
        let cases = |e: &Value| e["results"]["cases"].as_array().cloned().unwrap_or_default();
        let (cx, cy) = (cases(x), cases(y));
        let show = |c: Option<&Value>| c.map_or("—".to_string(), |c| if c["passed"] == true { "pass".into() } else { "**FAIL**".into() });
        for i in 0..cx.len().max(cy.len()) {
            let depth = cx.get(i).or(cy.get(i)).map(|c| c["depth"].to_string()).unwrap_or_default();
            let _ = writeln!(md, "| {depth} | {} | {} |", show(cx.get(i)), show(cy.get(i)));
        }
        let passed = |c: &[Value]| c.iter().filter(|c| c["passed"] == true).count();
        needle = json!({"control_passed": passed(&cx), "candidate_passed": passed(&cy), "cases": cx.len().max(cy.len())});
        md.push('\n');
    }

    // Long contexts, by window.
    let mut longs = vec![];
    for y in of_kind(candidate, "long") {
        let Some(x) = of_kind(control, "long").into_iter().find(|x| x["config"]["window"] == y["config"]["window"]) else { continue };
        if longs.is_empty() {
            let _ = writeln!(md, "## Long contexts\n");
            let _ = writeln!(md, "| tokens | answers control | candidate | first TTFT s ctl / cand | decode tok/s control | candidate | Δ | verdict |");
            let _ = writeln!(md, "|---:|---|---|---:|---:|---:|---:|---|");
        }
        let (row, j) = long::comparison(x, y);
        md.push_str(&row);
        longs.push(j);
    }
    if !longs.is_empty() {
        md.push('\n');
    }

    // Requests that arrive at random.
    let mut loads = Value::Null;
    if let (Some(x), Some(y)) = (of_kind(control, "load").first(), of_kind(candidate, "load").first()) {
        let (table, differs, j) = load::comparison(x, y);
        let _ = writeln!(md, "## Load\n\n{table}");
        warnings.extend(differs);
        loads = j;
    }

    // spark-real-bench, paired by task with the control's runs.
    let runs = of_kind(control, "real-bench");
    let mut real = vec![];
    if !runs.is_empty() {
        for e in judged.iter_mut().filter(|e| e["kind"] == "real-bench") {
            real_bench::attach_baseline(e, &runs);
            md.push_str(&real_bench::markdown(e));
            md.push('\n');
            real.push(json!({"candidate": e["results"]["summary"], "paired": e["results"]["paired"]}));
        }
    }

    let gates: Vec<_> = judged.iter().flat_map(|e| gates_with_gsm8k_issue(e, pairing_issue)).collect();
    md.push_str(&gates_markdown(&gates).replace("## Gates", "## Gates of the candidate"));
    if !warnings.is_empty() {
        let _ = writeln!(md, "\n## Warnings\n");
        for w in &warnings {
            let _ = writeln!(md, "- {w}");
        }
    }
    let json = json!({
        "tool": TOOL, "version": env!("CARGO_PKG_VERSION"), "git_sha": GIT_SHA, "kind": "comparison",
        "control": {"label": cl, "target": control.first().map(|e| e["target"].clone())},
        "candidate": {"label": dl, "target": candidate.first().map(|e| e["target"].clone())},
        "decode": decode_rows, "gsm8k": gsm, "needle": needle, "long": longs, "load": loads, "real_bench": real,
        "gates": gates.iter().map(Gate::json).collect::<Vec<_>>(), "warnings": warnings,
    });
    Comparison { json, markdown: md, gates }
}

/// The control side of a GSM8K pairing: its per-item rows and what is known of where they are from.
pub struct Control {
    pub rows: Vec<Value>,
    pub label: String,
    /// The kind of server that gave the answers; a file of bare rows does not say.
    pub server: Option<String>,
}

impl Control {
    /// The control a GSM8K result makes.
    pub fn of(e: &Value) -> Control {
        Control { rows: rows_of(e), label: e["label"].as_str().unwrap_or("baseline").to_string(), server: e["target"]["server"].as_str().map(str::to_string) }
    }
}

fn rows_of(e: &Value) -> Vec<Value> {
    e["results"]["rows"].as_array().cloned().unwrap_or_default()
}

/// Pairs a GSM8K result with a control and keeps the pairing in it, in place of any it had: a
/// result that cannot be paired with this control is left without one.
pub fn attach_pairing(e: &mut Value, control: &Control) -> Result<Paired, String> {
    let paired = gsm8k::pair(&control.rows, &rows_of(e));
    if let Some(results) = e["results"].as_object_mut() {
        results.remove("paired");
        if let Ok(p) = &paired {
            let mut j = p.json();
            j["control_label"] = json!(control.label);
            j["control_server"] = json!(control.server);
            results.insert("paired".into(), j);
        }
    }
    paired
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_whose_streams_share_a_prompt_says_so() {
        let setting = |key: &str, sent: &[&str]| json!({"key": key, "concurrency": sent.len(), "prompts_blake3_16": sent, "summary": {"warm_passes": 1, "conformance": {"ok": true, "notes": []}}});
        let md = |prompts: &str, s: Value| decode_markdown(&json!({"config": {"prompts": prompts}, "results": {"settings": [s]}}));
        let own = md("suite", setting("c2_t0_suite", &["a", "b"]));
        assert!(own.contains("| ok |") && !own.contains("share"), "{own}");
        let shared = md("suite", setting("c3_t0_suite", &["a", "b", "a"]));
        assert!(shared.contains("| **shared prompts** |") && !shared.contains("| ok |"), "{shared}");
        assert!(shared.contains("c3_t0_suite: 3 streams sent 2 different prompts: those that share one share its tokens"), "{shared}");
        // On the bench prompt every stream sends the same, and the setting's name says so.
        let same = md("same", setting("c2_t0", &["a", "a"]));
        assert!(same.contains("| ok |") && !same.contains("share"), "{same}");
        // A result that broke the protocol is that first.
        let mut broken = setting("c3_t0_suite", &["a", "b", "a"]);
        broken["summary"]["conformance"]["ok"] = json!(false);
        assert!(md("suite", broken).contains("| **not comparable** |"));
    }

    /// A c1 result at temperature 0 that follows the protocol of G-D1 in everything.
    fn decode_env(mean_incl: f64) -> Value {
        let series = |m: f64| json!({"values": [m], "mean": m, "sd": null});
        let summary = json!({
            "warm_passes": 5, "tok_s_incl_ttft": series(mean_incl), "decode_tok_s": series(mean_incl + 3.0), "drafts_per_step": 1.98, "modes": ["speculative"],
            "conformance": {"ok": true, "usage_reported": true, "prompt_tokens": [5633], "notes": []},
        });
        envelope(
            "decode",
            "x",
            json!({"url": "http://h:1", "model": "m", "server": "sparkplug", "mtp_k": 2, "x_sparkplug": {"arch": GATE_ARCH, "recipe": GATE_RECIPE}}),
            json!({"warmup_passes": 1, "warm_passes": 5, "seeds": [42, 43, 44, 45, 46], "max_tokens": 256, "prompts": "same",
                   "prompt_blake3_16": prompts::BENCH_PROMPT_BLAKE3_16, "extra_body": {}}),
            json!({"settings": [{"key": "c1_t0", "concurrency": 1, "temperature": 0.0, "summary": summary}]}),
            0,
            0.0,
        )
    }

    /// `e` with the values at some JSON pointers replaced.
    fn with(e: &Value, changes: &[(&str, Value)]) -> Value {
        let mut e = e.clone();
        for (at, v) in changes {
            *e.pointer_mut(at).unwrap_or_else(|| panic!("{at}")) = v.clone();
        }
        e
    }

    const SUMMARY: &str = "/results/settings/0/summary";

    #[test]
    fn g_d1_is_judged_only_on_its_protocol() {
        let good = decode_env(111.0);
        let verdict = |e: &Value| gates(e)[0].verdict;
        assert_eq!((verdict(&good), verdict(&decode_env(109.9))), (Verdict::Pass, Verdict::Fail));
        assert_eq!((&good["gates"][0]["id"], &good["gates"][0]["verdict"]), (&json!("G-D1"), &json!("pass")));
        assert!(decode_markdown(&good).contains("| c1_t0 | 5 | 114.00 | 111.00 |"), "{}", decode_markdown(&good));
        let at = |field: &str| format!("{SUMMARY}/{field}");
        for (changed, value, reason) in [
            ("/config/prompt_blake3_16", json!("c1ee811437de8471"), "this run sent c1ee811437de8471"),
            ("/config/prompt_blake3_16", Value::Null, "this run sent an unnamed prompt"),
            (&at("conformance/prompt_tokens"), json!([128]), "the server counted [128] prompt tokens, not 5633"),
            (&at("warm_passes"), json!(3), "3 warm passes"),
            ("/config/warmup_passes", json!(0), "0 warm-up and 5 warm passes"),
            ("/config/max_tokens", json!(16), "max_tokens 16"),
            ("/config/seeds", json!([1, 2, 3, 4, 5]), "seeds [1,2,3,4,5], not [42,43,44,45,46]"),
            (&at("conformance/ok"), json!(false), "did not follow the protocol"),
            (&at("conformance/usage_reported"), json!(false), "did not follow the protocol"),
            ("/target/x_sparkplug/arch", json!("tiny_fixture"), "the server runs tiny_fixture / w25-int4-mxfp8"),
            ("/target/x_sparkplug", Value::Null, "the server runs ? / ?"),
            ("/target/mtp_k", json!(0), "the server ran K = 0"),
            ("/config/extra_body", json!({"x_mtp_k": 0}), "the server ran K = 0"),
            (&at("drafts_per_step"), json!(0.4), "the server drafted 0.40 tokens a step, not 2"),
            (&at("modes"), json!([]), "/metrics was not read"),
            (&at("modes"), json!(["lossy"]), "in mode lossy, not speculative"),
            (&at("modes"), json!(["lossy", "speculative"]), "in mode lossy and speculative"),
            ("/config/extra_body", json!({"stop": ["a"]}), "--extra-body changes the requests (`stop`: [\"a\"])"),
        ] {
            let g = &gates(&with(&good, &[(changed, value.clone())]))[0];
            assert_eq!(g.verdict, Verdict::NotJudged, "{changed} = {value}");
            assert!(g.reason.as_ref().is_some_and(|r| r.contains(reason)), "{changed} = {value}: {:?}", g.reason);
        }
        // K said by one side alone is known; said by neither it is not.
        let k = |claimed: Value, ran: Value| verdict(&with(&good, &[("/target/mtp_k", claimed), (&at("drafts_per_step"), ran)]));
        assert_eq!((k(json!(2), Value::Null), k(Value::Null, json!(2.0)), k(Value::Null, Value::Null)), (Verdict::Pass, Verdict::Pass, Verdict::NotJudged));
        for harmless in [json!({"x_mtp_k": 2}), json!({"min_tokens": 256, "top_p": 0.9, "min_p": 0.1, "top_k": 1}), json!({"reasoning_effort": "high"})] {
            assert_eq!(verdict(&with(&good, &[("/config/extra_body", harmless.clone())])), Verdict::Pass, "{harmless}");
        }
        // The baseline says neither its model nor a mode; its counters say K = 2.
        let vllm = with(&decode_env(92.94), &[("/target/server", json!("vllm")), ("/target/mtp_k", Value::Null), (&at("modes"), json!([]))]);
        assert_eq!(verdict(&vllm), Verdict::Fail);
    }

    #[test]
    fn a_speed_gate_is_judged_at_k_2_and_at_the_ks_the_engine_chooses() {
        let judge = |e: &Value| (gates(e)[0].verdict, gates(e)[0].value.clone(), gates(e)[0].reason.clone().unwrap_or_default());
        let at = |field: &str| format!("{SUMMARY}/{field}");
        let auto = with(&decode_env(111.0), &[("/target/mtp_k", json!("auto")), (&at("drafts_per_step"), json!(1.21))]);
        assert_eq!(judge(&auto), (Verdict::Pass, "111.00 tok/s at K = auto, 1.21 drafts a step".into(), String::new()));
        assert_eq!(judge(&with(&auto, &[(&at("modes"), json!(["lossless_k0", "speculative"]))])).0, Verdict::Pass, "some requests took no draft");
        for (field, value, reason) in [
            ("modes", json!(["lossy"]), "in mode lossy, not speculative or lossless_k0"),
            ("drafts_per_step", Value::Null, "the server chose K, and no counter of its steps was read to say which"),
        ] {
            let (verdict, _, why) = judge(&with(&auto, &[(&at(field), value)]));
            assert!(verdict == Verdict::NotJudged && why.contains(reason), "{field}: {why}");
        }

        // A sweep over K is judged once: at the engine's choice, else at K = 2, and at nothing else.
        let sweep = |ran: &[(Value, f64, f64)]| {
            let mut e = decode_env(0.0);
            let one = e["results"]["settings"][0].clone();
            let settings = ran.iter().map(|(k, drafts, rate)| {
                let mut s = one.clone();
                s["k"] = k.clone();
                s["summary"]["drafts_per_step"] = json!(drafts);
                s["summary"]["modes"] = json!([if *drafts == 0.0 { "lossless_k0" } else { "speculative" }]);
                s["summary"]["tok_s_incl_ttft"]["mean"] = json!(rate);
                s
            });
            e["results"]["settings"] = settings.collect();
            e
        };
        let (k0, k1, k2, chosen) = ((json!(0), 0.0, 60.0), (json!(1), 0.99, 109.0), (json!(2), 1.98, 115.0), (json!("auto"), 1.98, 114.0));
        assert_eq!(judge(&sweep(&[k0.clone(), k1.clone(), k2.clone()])), (Verdict::Pass, "115.00 tok/s".into(), String::new()));
        assert_eq!(judge(&sweep(&[k0.clone(), k2, chosen])).1, "114.00 tok/s at K = auto, 1.98 drafts a step");
        assert_eq!(gates(&sweep(&[k0.clone(), k1.clone()])).len(), 1);
        assert_eq!(judge(&sweep(&[k1])), (Verdict::NotJudged, "109.00 tok/s".into(), "the server ran K = 1".into()));
        let ignored = judge(&sweep(&[(json!(2), 0.99, 115.0)]));
        assert_eq!((ignored.0, ignored.2.as_str()), (Verdict::NotJudged, "the server drafted 0.99 tokens a step, not 2"), "it was asked for 2 and ran 1");
    }

    #[test]
    fn in_a_batch_the_engine_may_draft_less_than_it_was_asked_for() {
        let streams = [1, 8];
        let ran = |k: u64, ran: f64| streams.map(|c| drafted_for(k, ran, c));
        assert_eq!((ran(2, 1.98), ran(1, 0.99), ran(0, 0.0)), ([true, true], [true, true], [true, true]));
        assert_eq!(ran(2, 1.02), [false, true], "one draft a slot in a large program; a stream alone gets both");
        assert_eq!((ran(2, 0.0), ran(1, 1.98), ran(0, 0.99), ran(0, 1.98)), ([false; 2], [false; 2], [false; 2], [false; 2]), "none, or more than asked for");

        // The rate is then judged, with the drafts next to it.
        let c8 = "/results/settings/1/summary/drafts_per_step";
        let g = &gates(&with(&batch_env("sparkplug", [181.0, 290.0, 290.0]), &[(c8, json!(1.02))]))[1];
        assert_eq!((g.verdict, g.value.as_str()), (Verdict::Pass, "290.00 tok/s at K = 2, 1.02 drafts a step"));
    }

    /// A sweep of c4, c8 and c16 on the suite prompts that follows the protocol of the batch gates in everything.
    fn batch_env(server: &str, rates: [f64; 3]) -> Value {
        let mut e = decode_env(0.0);
        e["label"] = json!(server);
        e["target"]["server"] = json!(server);
        e["target"]["x_sparkplug"]["max_concurrency"] = json!(16);
        e["config"]["prompts"] = json!("suite");
        let one = e["results"]["settings"][0].clone();
        let settings = G_B.iter().zip(rates).map(|((_, c, _), rate)| {
            let mut s = one.clone();
            s["key"] = json!(format!("c{c}_t0_suite"));
            s["concurrency"] = json!(c);
            s["prompts_blake3_16"] = json!(prompts::SUITE_BLAKE3_16[..*c]);
            s["summary"]["tok_s_incl_ttft"] = json!({"values": [rate], "mean": rate, "sd": null});
            s["summary"]["conformance"]["prompt_tokens_ok"] = json!(true);
            s["summary"]["as_solo"] = json!({"streams": 6 * c, "differing": 0, "first": null});
            s
        });
        e["results"]["settings"] = settings.collect();
        e
    }

    fn verdicts(gates: &[Gate]) -> Vec<(&'static str, Verdict)> {
        gates.iter().map(|g| (g.id, g.verdict)).collect()
    }

    #[test]
    fn a_batch_is_judged_on_its_rate_and_on_what_each_stream_says() {
        use Verdict::{Fail, NotJudged, Pass};
        let good = batch_env("sparkplug", [181.0, 238.0, 238.0]);
        assert_eq!(verdicts(&gates(&good)), [("G-B4", Pass), ("G-B8", Pass), ("G-B16", Pass), ("G-I1", Pass)]);
        let slow = batch_env("sparkplug", [180.6, 147.0, 237.9]);
        assert_eq!(verdicts(&gates(&slow)), [("G-B4", Fail), ("G-B8", Fail), ("G-B16", Fail), ("G-I1", Pass)], "slow and right");
        let c8 = |field: &str| format!("/results/settings/1/{field}");
        let mixed = with(&good, &[(&c8("summary/as_solo"), json!({"streams": 48, "differing": 2, "first": "pass 3 stream 5 leaves …"}))]);
        assert_eq!(verdicts(&gates(&mixed)), [("G-B4", Pass), ("G-B8", Pass), ("G-B16", Pass), ("G-I1", Fail)], "fast and wrong");
        assert_eq!((gates(&mixed)[3].value.as_str(), gates(&mixed)[3].reason.as_deref()), ("2 of 168 streams differ", Some("c8 pass 3 stream 5 leaves …")));

        for (changed, value, reason) in [
            (c8("prompts_blake3_16"), json!(prompts::SUITE_BLAKE3_16[..7]), "suite prompts 0 to 7, one a stream; this run sent others"),
            (c8("prompts_blake3_16"), json!(vec![prompts::BENCH_PROMPT_BLAKE3_16; 8]), "this run sent others"),
            (c8("summary/conformance/prompt_tokens_ok"), Value::Null, "not known to have counted the prompts' own tokens"),
            (c8("summary/conformance/ok"), json!(false), "did not follow the protocol"),
            (c8("summary/drafts_per_step"), json!(0.0), "the server drafted 0.00 tokens a step"),
            (c8("summary/modes"), json!(["lossy"]), "in mode lossy"),
        ] {
            let g = gates(&with(&good, &[(&changed, value.clone())]));
            assert_eq!(verdicts(&g), [("G-B4", Pass), ("G-B8", NotJudged), ("G-B16", Pass), ("G-I1", NotJudged)], "{changed} = {value}");
            for g in [&g[1], &g[3]] {
                assert!(g.reason.as_ref().is_some_and(|r| r.contains(reason)), "{changed} = {value}: {:?}", g.reason);
            }
        }
        let eight_slots = gates(&with(&good, &[("/target/x_sparkplug/max_concurrency", json!(8))]));
        assert_eq!(verdicts(&eight_slots), [("G-B4", Pass), ("G-B8", Pass), ("G-B16", NotJudged), ("G-I1", NotJudged)]);
        assert_eq!(eight_slots[2].reason.as_deref(), Some("the server runs at most 8 sequences at once, not 16"));
        let unheld = gates(&with(&good, &[(&c8("summary/as_solo"), Value::Null)]));
        assert_eq!((unheld[3].verdict, unheld[3].reason.as_deref()), (NotJudged, Some("c8 was not held against its prompts alone")));
        let mut partial = good.clone();
        partial["results"]["settings"].as_array_mut().unwrap().truncate(2);
        assert_eq!(verdicts(&gates(&partial)), [("G-B4", Pass), ("G-B8", Pass), ("G-I1", NotJudged)]);
        // The baseline makes no claim about its texts, and one stream makes no batch.
        assert_eq!(verdicts(&gates(&batch_env("vllm", [180.69, 237.96, 238.0]))), [("G-B4", Pass), ("G-B8", Pass), ("G-B16", Pass)]);
        assert!(gates(&with(&decode_env(111.0), &[("/config/prompts", json!("suite"))])).is_empty(), "c1 on suite prompt 0 is not G-D1");
    }

    #[test]
    fn a_batch_keeps_its_streams_apart_at_every_k_that_ran() {
        use Verdict::{Fail, NotJudged, Pass};
        // c4, c8 and c16 at K = 0, then at K = 2.
        let mut e = batch_env("sparkplug", [181.0, 238.0, 238.0]);
        let twos: Vec<Value> = settings(&e).into_iter().cloned().collect();
        let of_k = |k: u64, drafts: f64, mode: &str| {
            let mut all = twos.clone();
            for s in &mut all {
                s["key"] = json!(format!("{}_k{k}", s["key"].as_str().unwrap()));
                (s["k"], s["summary"]["drafts_per_step"], s["summary"]["modes"]) = (json!(k), json!(drafts), json!([mode]));
            }
            all
        };
        e["results"]["settings"] = json!([of_k(0, 0.0, "lossless_k0"), of_k(2, 1.98, "speculative")].concat());
        let slow_exact = with(&e, &[("/results/settings/0/summary/tok_s_incl_ttft/mean", json!(100.0))]);
        assert_eq!(verdicts(&gates(&slow_exact)), [("G-B4", Pass), ("G-B8", Pass), ("G-B16", Pass), ("G-I1", Pass)], "K = 0 has no floor");
        let mixed = with(&e, &[("/results/settings/1/summary/as_solo", json!({"streams": 48, "differing": 1, "first": "pass 0 stream 3 leaves …"}))]);
        let g = gates(&mixed);
        assert_eq!(
            (g[3].verdict, g[3].value.as_str(), g[3].reason.as_deref()),
            (Fail, "1 of 336 streams differ", Some("c8 at K = 0 pass 0 stream 3 leaves …"))
        );
        // In the default recipe (ADR-018) the rates have no floor of their own, and isolation is promised all the same.
        let mxfp4 = with(&slow_exact, &[("/target/x_sparkplug/recipe", json!(DEFAULT_RECIPE))]);
        let g = gates(&mxfp4);
        assert_eq!(verdicts(&g), [("G-B4", NotJudged), ("G-B8", NotJudged), ("G-B16", NotJudged), ("G-I1", Pass)]);
        assert!(
            g[0].reason.as_ref().unwrap().contains("the server runs nemochonk_nano / mxfp4, the gate is defined on nemochonk_nano / w25-int4-mxfp8"),
            "{g:?}"
        );
        let g = gates(&with(&slow_exact, &[("/target/x_sparkplug/recipe", json!("int4"))]));
        assert!(g[3].verdict == NotJudged && g[3].reason.as_ref().unwrap().contains("/ int4"), "{g:?}");
        // Without the gates' K the rates are not judged, and the isolation still is.
        e["results"]["settings"] = json!(of_k(1, 0.99, "speculative"));
        assert_eq!(verdicts(&gates(&e)), [("G-B4", NotJudged), ("G-B8", NotJudged), ("G-B16", NotJudged), ("G-I1", Pass)]);

        // The baseline runs one K, and stands against each of them.
        let candidate = with(&slow_exact, &[("/results/settings/3/summary/tok_s_incl_ttft/mean", json!(185.0))]);
        let c = compare(&[batch_env("vllm", [184.0, 200.0, 200.0])], &[candidate]);
        assert_eq!(c.gates[0].value, "185.00 tok/s · control vllm 184.00 tok/s");
        assert_eq!((c.json["decode"].as_array().unwrap().len(), &c.json["warnings"]), (6, &json!([])));
    }

    #[test]
    fn the_kinds_of_text_are_shown_with_what_was_written_and_carry_no_gate() {
        let setting = |kind: usize, k: u64, rate: f64, text: &str| {
            json!({"key": format!("c1_t0_{}_k{k}", KINDS[kind].name), "concurrency": 1, "temperature": 0.0, "k": k, "prompts_blake3_16": [KINDS[kind].blake3_16],
                   "summary": {"tok_s_incl_ttft": {"mean": rate}}, "text": text, "copied": 0.95, "repeated": 0.1})
        };
        let mut e = decode_env(0.0);
        e["config"]["prompts"] = json!("kinds");
        e["config"]["k"] = json!([0, 2]);
        e["results"]["settings"] = json!([
            setting(0, 0, 60.0, "class Rack:\n    pass"),
            setting(3, 0, 60.0, "The `sea` | the wind"),
            setting(0, 2, 170.0, "class Rack:\n    pass"),
            setting(3, 2, 90.0, "The `sea` | a storm"),
        ]);
        assert!(gates(&e).is_empty());
        let md = decode_markdown(&e);
        for part in [
            "## Decode — five kinds of text, one stream",
            " · K 0, 2 · ",
            "| c1_t0_edit_k0 | a whole file with two names changed | 95 % | 10 % | — | `class Rack:     pass` |",
            "| c1_t0_edit_k2 | a whole file with two names changed | 95 % | 10 % | the same text | ",
            "| **another text** from character 12 | `The 'sea' \\| a storm` |",
            "200 tok/s incl. TTFT. Best here: 170.00 (c1_t0_edit_k2), 85 % of it.",
        ] {
            assert!(md.contains(part), "{part}: {md}");
        }
    }

    #[test]
    fn a_comparison_holds_a_batch_against_the_control_too() {
        let candidate = batch_env("sparkplug", [185.0, 245.0, 245.0]);
        let against = |control: Value| compare(std::slice::from_ref(&control), std::slice::from_ref(&candidate)).gates;
        let g = against(batch_env("vllm", [184.0, 250.0, 240.0]));
        assert_eq!(verdicts(&g), [("G-B4", Verdict::Pass), ("G-B8", Verdict::Fail), ("G-B16", Verdict::Pass), ("G-I1", Verdict::Pass)]);
        assert_eq!(g[1].value, "245.00 tok/s · control vllm 250.00 tok/s");
        // A slower control does not lower the floor, and an earlier sparkplug is no baseline.
        assert_eq!(against(batch_env("vllm", [100.0; 3]))[1].verdict, Verdict::Pass);
        assert_eq!(verdicts(&against(batch_env("sparkplug", [999.0; 3])))[..3], [("G-B4", Verdict::Pass), ("G-B8", Verdict::Pass), ("G-B16", Verdict::Pass)]);
        let sloppy = with(&batch_env("vllm", [100.0; 3]), &[("/config/seeds", json!([1]))]);
        let g = against(sloppy);
        assert_eq!((g[0].verdict, g[0].reason.as_deref()), (Verdict::NotJudged, Some("the control: seeds [1], not [42,43,44,45,46]")));
    }

    #[test]
    fn g_d2_takes_the_default_sampling_and_no_other() {
        let sampled = with(&decode_env(85.0), &[("/results/settings/0/temperature", json!(0.6))]);
        let judged = |extra: Value| gates(&with(&sampled, &[("/config/extra_body", extra)])).remove(0);
        assert_eq!((judged(json!({})).id, judged(json!({})).verdict), ("G-D2", Verdict::Pass));
        assert_eq!(judged(json!({"top_p": 1.0, "min_p": 0.005})).verdict, Verdict::Pass, "the pins of docs/OPS_DEPLOY.md §9");
        for narrowed in [json!({"top_k": 1}), json!({"top_p": 0.1}), json!({"min_p": 0.9})] {
            assert_eq!(judged(narrowed.clone()).verdict, Verdict::NotJudged, "{narrowed} makes the tokens easier to draft");
        }
    }

    /// GSM8K rows right on every idx but `wrong`.
    fn gsm_rows(n: u64, wrong: &[u64]) -> Vec<Value> {
        (0..n).map(|i| json!({"idx": i, "gold": "1", "correct": !wrong.contains(&i), "finish_reason": "stop"})).collect()
    }

    /// A GSM8K result that follows the protocol of G-Q1, not yet paired.
    fn gsm_env(server: &str, rows: Vec<Value>) -> Value {
        envelope(
            "gsm8k",
            server,
            json!({"url": "http://h:1", "server": server, "x_sparkplug": {"arch": GATE_ARCH, "recipe": GATE_RECIPE}}),
            json!({"concurrency": 1, "max_tokens": 1024, "temperature": 0.0, "instruction": gsm8k::INSTRUCTION, "extra_body": {}}),
            json!({"summary": gsm8k::summary(&rows, None), "rows": rows}),
            0,
            0.0,
        )
    }

    fn paired_with(mut e: Value, control: &Value) -> Value {
        attach_pairing(&mut e, &Control::of(control)).unwrap();
        e
    }

    #[test]
    fn g_q1_needs_300_items_the_floor_and_the_pairing() {
        let gate = |e: &Value| gates(e).remove(0);
        let judge = |e: &Value| (gate(e).verdict, gate(e).reason.unwrap_or_default());
        let control = gsm_env("vllm", gsm_rows(300, &(0..11).collect::<Vec<_>>()));
        let good = paired_with(gsm_env("sparkplug", gsm_rows(300, &(5..15).collect::<Vec<_>>())), &control);
        assert_eq!((judge(&good), gate(&good).id), ((Verdict::Pass, String::new()), "G-Q1"));
        // Eight questions at a time are held to the same limits, under a name of their own.
        let at_8 = |e: &Value| with(e, &[("/config/concurrency", json!(8))]);
        let (g, too_few) = (gate(&at_8(&good)), at_8(&gsm_env("sparkplug", gsm_rows(300, &(0..16).collect::<Vec<_>>()))));
        assert!((g.id, g.verdict) == ("G-Q1@c8", Verdict::Pass) && g.criterion.contains("at concurrency 8:"), "{g:?}");
        assert_eq!((judge(&too_few), gate(&too_few).id), ((Verdict::Fail, "284 < 285".into()), "G-Q1@c8"));
        let (verdict, reason) = judge(&gsm_env("sparkplug", gsm_rows(300, &[])));
        assert!(verdict == Verdict::NotJudged && reason.contains("--gsm8k-baseline"), "{reason}");
        // What the run shows by itself fails without a pairing.
        assert_eq!(judge(&gsm_env("sparkplug", gsm_rows(300, &(0..16).collect::<Vec<_>>()))), (Verdict::Fail, "284 < 285".into()));
        let mut broken = gsm_rows(300, &[]);
        broken[7]["error"] = json!("HTTP 500");
        assert_eq!(judge(&gsm_env("sparkplug", broken)), (Verdict::Fail, "1 request(s) failed".into()));
        // Eleven items lost and none gained: p = 2 / 2^11.
        let perfect = gsm_env("vllm", gsm_rows(300, &[]));
        let (verdict, reason) = judge(&paired_with(gsm_env("sparkplug", gsm_rows(300, &(0..11).collect::<Vec<_>>())), &perfect));
        assert!(verdict == Verdict::Fail && reason.starts_with("p = 0.0010 <"), "{reason}");
        for (changed, value, reason) in [
            ("/config/concurrency", json!(16), "concurrency 16, not 1 or 8"),
            ("/config/concurrency", Value::Null, "do not say how they were measured"),
            ("/config/max_tokens", json!(4096), "max_tokens 4096, not 1024"),
            ("/config/temperature", json!(0.6), "temperature 0.6, not 0"),
            ("/config/instruction", json!("Think hard."), "another instruction"),
            ("/config/extra_body", json!({"min_tokens": 5}), "--extra-body changes the requests"),
            ("/results/summary/n", json!(30), "this run has 30"),
            ("/target/x_sparkplug/recipe", json!("mxfp4"), "the server runs nemochonk_nano / mxfp4"),
            ("/results/paired/only_control", json!([300]), "not this run's items"),
            ("/results/paired/control_failed", json!([1, 2]), "2 baseline request(s) failed"),
            ("/results/paired/control_failed", Value::Null, "does not say whether every baseline request succeeded"),
            ("/results/paired/control_server", json!("sparkplug"), "not the baseline"),
        ] {
            let (verdict, why) = judge(&with(&good, &[(changed, value.clone())]));
            assert!(verdict == Verdict::NotJudged && why.contains(reason), "{changed} = {value}: {verdict:?} {why}");
        }
    }

    #[test]
    fn a_comparison_judges_the_pairing_it_makes() {
        // The file holds a pairing with a control the candidate matches; the control at hand is one
        // it loses 11 items to.
        let matched = gsm_env("vllm", gsm_rows(300, &(0..11).collect::<Vec<_>>()));
        let candidate = paired_with(gsm_env("sparkplug", gsm_rows(300, &(0..11).collect::<Vec<_>>())), &matched);
        assert_eq!(gates(&candidate)[0].verdict, Verdict::Pass);
        let gate_against = |control: &Value| {
            let c = compare(std::slice::from_ref(control), std::slice::from_ref(&candidate));
            assert_eq!(c.json["gates"][0]["verdict"], c.gates[0].verdict.name());
            (c.gates[0].verdict, c.gates[0].reason.clone().unwrap_or_default(), c.json["warnings"].to_string())
        };
        assert_eq!(gate_against(&gsm_env("vllm", gsm_rows(300, &[]))).0, Verdict::Fail);
        // A control that cannot be paired leaves the gate without a pairing, not with the old one.
        let mut other = gsm_rows(300, &[]);
        other[3]["gold"] = json!("2");
        let (verdict, reason, warnings) = gate_against(&gsm_env("vllm", other));
        assert!(verdict == Verdict::NotJudged && reason.contains("no baseline per-item results") && warnings.contains("not the same test set"), "{reason}");
        let mut failing = gsm_rows(300, &[]);
        failing[0] = json!({"idx": 0, "gold": "1", "correct": false, "finish_reason": "error", "error": "HTTP 500"});
        let (verdict, reason, warnings) = gate_against(&gsm_env("vllm", failing));
        assert!(
            verdict == Verdict::NotJudged && reason.contains("1 baseline request(s) failed") && warnings.contains("1 control request(s) failed"),
            "{reason}"
        );
        // Without a GSM8K result on the control's side the candidate's own pairing stands.
        assert_eq!(compare(&[], std::slice::from_ref(&candidate)).gates[0].verdict, Verdict::Pass);
    }

    #[test]
    fn g_a2_is_three_of_three_on_the_studys_prompts() {
        let env = |passed: &[bool]| {
            let case = |(i, p): (usize, &bool)| json!({"passed": p, "depth": 0.5, "prompt_tokens": 31_730, "prompt_blake3_16": prompts::NEEDLE_BLAKE3_16[i], "error": null});
            let cases: Vec<Value> = passed.iter().enumerate().map(case).collect();
            let config = json!({"max_tokens": 256, "temperature": 0.0, "extra_body": {}});
            envelope("needle", "x", json!({"server": "vllm"}), config, json!({"cases": cases}), 0, 0.0)
        };
        let good = env(&[true, true, true]);
        assert_eq!(gates(&good)[0].verdict, Verdict::Pass);
        assert_eq!(gates(&env(&[true, false, true]))[0].verdict, Verdict::Fail);
        assert_eq!(gates(&env(&[true]))[0].verdict, Verdict::NotJudged);
        // Whether a fact is found in a long text is asked of sparkplug's default recipe too, and of no third one.
        for (recipe, verdict) in [(DEFAULT_RECIPE, Verdict::Pass), (GATE_RECIPE, Verdict::Pass), ("int4", Verdict::NotJudged)] {
            let target = json!({"server": "sparkplug", "x_sparkplug": {"arch": GATE_ARCH, "recipe": recipe}});
            assert_eq!(gates(&with(&good, &[("/target", target)]))[0].verdict, verdict, "{recipe}");
        }
        assert_eq!(
            gates(&with(&env(&[true, true, false]), &[("/results/cases/2/error", json!("HTTP 500"))]))[0].reason.as_deref(),
            Some("1 request(s) failed")
        );
        // As it is written when a request fails: without a count of its prompt.
        let gone = with(
            &env(&[true, true, false]),
            &[("/results/cases/2", json!({"passed": false, "error": "HTTP 500", "prompt_blake3_16": prompts::NEEDLE_BLAKE3_16[2]}))],
        );
        assert_eq!((gates(&gone)[0].verdict, gates(&gone)[0].reason.as_deref()), (Verdict::Fail, Some("1 request(s) failed")));
        for (changed, value, reason) in [
            ("/results/cases/1/prompt_tokens", Value::Null, "does not say how many tokens"),
            ("/results/cases/1/prompt_blake3_16", json!("dd3d9ff2d2ea746c"), "the prompts are not the gate's"),
            ("/results/cases/0/prompt_tokens", json!(4096), "counted 4096 prompt tokens: not a 32K context"),
            ("/config/max_tokens", json!(4096), "max_tokens 4096"),
            ("/config/temperature", json!(1.0), "temperature 1"),
            ("/config/extra_body", json!({"logit_bias": {"1": 9}}), "--extra-body changes the requests"),
        ] {
            let g = &gates(&with(&good, &[(changed, value.clone())]))[0];
            assert!(g.verdict == Verdict::NotJudged && g.reason.as_ref().is_some_and(|r| r.contains(reason)), "{changed} = {value}: {g:?}");
        }
    }

    #[test]
    fn markdown_cells_stay_in_their_column() {
        assert_eq!(cell("a|b\nc", 10), "a\\|b c");
        assert_eq!(cell("abcdef", 3), "abc…");
        assert_eq!(num(None, 2), "—");
        assert_eq!(num(Some(f64::NAN), 2), "—");
        assert_eq!(pm(&json!({"mean": 1.234, "sd": 0.5}), 1), "1.2 ± 0.5");
    }
}

//! Results on disk and on screen: the JSON envelope every runner writes, the gates of SPEC §10 that
//! a result can carry, a Markdown rendering of one side's results, and the comparison of a
//! candidate against a control measured with the same protocol.
//!
//! Every envelope names the tool and its git revision, the target (URL, model, what the server
//! said about itself — never the API key), the full configuration and the raw results, so two
//! reports are comparable or visibly not.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::gsm8k::{self, Paired};
use crate::prompts;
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
pub const GATE_K: u64 = 2;
/// What a sparkplug server must run, as `/v1/models` names it.
pub const GATE_ARCH: &str = "nemochonk_nano";
pub const GATE_RECIPE: &str = "w25-int4-mxfp8";
pub const G_A2_CASES: usize = 3;

/// The envelope of one run.
pub fn envelope(kind: &str, label: &str, target: Value, config: Value, results: Value, started_unix: u64, elapsed_s: f64) -> Value {
    let mut e = json!({
        "tool": TOOL, "version": env!("CARGO_PKG_VERSION"), "git_sha": GIT_SHA, "kind": kind, "label": label,
        "started_unix": started_unix, "elapsed_s": elapsed_s, "target": target, "config": config, "results": results,
    });
    e["gates"] = Value::Array(gates(&e).iter().map(Gate::json).collect());
    e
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
    fn new(id: &'static str, criterion: impl Into<String>, value: impl Into<String>, verdict: Verdict, reason: Option<String>) -> Gate {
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
    match e["kind"].as_str() {
        Some("decode") => decode_gates(e),
        Some("gsm8k") => gsm8k_gates(e),
        Some("needle") => needle_gates(e),
        _ => vec![],
    }
}

fn settings(e: &Value) -> Vec<&Value> {
    e["results"]["settings"].as_array().map(|a| a.iter().collect()).unwrap_or_default()
}

fn find_setting(e: &Value, c: u64, temperature: f64) -> Option<&Value> {
    settings(e).into_iter().find(|s| s["concurrency"].as_u64() == Some(c) && s["temperature"].as_f64().is_some_and(|t| (t - temperature).abs() < 1e-9))
}

/// Why a result's server is not what the gates are defined on. Only sparkplug says what it runs.
fn off_model(e: &Value) -> Option<String> {
    let t = &e["target"];
    if t["server"] != "sparkplug" {
        return None;
    }
    let name = |k: &str| t["x_sparkplug"][k].as_str().unwrap_or("?");
    let (arch, recipe) = (name("arch"), name("recipe"));
    ((arch, recipe) != (GATE_ARCH, GATE_RECIPE)).then(|| format!("the server runs {arch} / {recipe}, the gate is defined on {GATE_ARCH} / {GATE_RECIPE}"))
}

/// The K a run asked for: the request's own, else the server's.
fn declared_k(e: &Value) -> Option<u64> {
    e["config"]["extra_body"]["x_mtp_k"].as_u64().or(e["target"]["mtp_k"].as_u64())
}

/// Why a setting did not run at the gates' K, or is not known to have. What was asked for and what
/// the server's counters saw must both agree, where there is one; where there is neither, nothing
/// says which K the numbers belong to.
fn off_k(e: &Value, setting: &Value) -> Option<String> {
    let ran = setting["summary"]["drafts_per_step"].as_f64();
    match (declared_k(e), ran) {
        (None, None) => Some("K is not known: the server does not say it, and no counter of its steps was read".into()),
        (Some(k), _) if k != GATE_K => Some(format!("the server ran K = {k}")),
        (_, Some(d)) if d.round() != GATE_K as f64 => Some(format!("the server drafted {d:.2} tokens a step, not {GATE_K}")),
        _ => None,
    }
}

/// Why a setting's requests did not all decode losslessly at K > 0. Only sparkplug tags its requests.
fn off_mode(e: &Value, setting: &Value) -> Option<String> {
    if e["target"]["server"] != "sparkplug" {
        return None;
    }
    let modes: Vec<&str> = setting["summary"]["modes"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    match modes[..] {
        ["speculative"] => None,
        [] => Some("the mode the server decoded in is not known: /metrics was not read".into()),
        _ => Some(format!("the server decoded in mode {}, not speculative", modes.join(" and "))),
    }
}

/// `--extra-body` fields that change what a request measures. Harmless are a per-request K (checked
/// on its own), a floor on the tokens of a stream that must emit all of them anyway (`streams`),
/// sampling fields at temperature 0, and at any temperature the values sparkplug applies by default.
fn off_fields(e: &Value, temperature: f64, streams: bool) -> Option<String> {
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

/// What keeps a decode setting from being judged besides its prompt: the passes, the seeds, the
/// tokens, the server, its K and its mode.
fn off_decode_protocol(e: &Value, setting: &Value) -> Vec<String> {
    let (cfg, sum) = (&e["config"], &setting["summary"]);
    let mut why = vec![];
    let warm = sum["warm_passes"].as_u64();
    if warm != Some(GATE_WARM_PASSES) || cfg["warmup_passes"].as_u64().unwrap_or(0) == 0 || cfg["max_tokens"].as_u64() != Some(GATE_MAX_TOKENS) {
        why.push(format!("this run: {} warm-up and {} warm passes, max_tokens {}", cfg["warmup_passes"], sum["warm_passes"], cfg["max_tokens"]));
    }
    if cfg["seeds"] != json!(GATE_SEEDS) {
        why.push(format!("seeds {}, not {}", cfg["seeds"], json!(GATE_SEEDS)));
    }
    why.extend(off_fields(e, setting["temperature"].as_f64().unwrap_or(0.0), true));
    if sum["conformance"]["ok"] != true || sum["conformance"]["usage_reported"] != true {
        why.push("the passes did not follow the protocol (see the conformance notes)".into());
    }
    why.extend(off_model(e));
    why.extend(off_k(e, setting));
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
/// passes of 256 tokens, K = 2.
fn decode_gates(e: &Value) -> Vec<Gate> {
    let cfg = &e["config"];
    let mut out = vec![];
    for (id, temperature, limit) in [("G-D1", 0.0, G_D1_TOK_S), ("G-D2", 0.6, G_D2_TOK_S)] {
        let Some(s) = find_setting(e, 1, temperature) else { continue };
        let criterion = format!(
            "c1, temperature {temperature}, K = {GATE_K}, bench prompt {}: tok/s incl. TTFT, mean of {GATE_WARM_PASSES} warm passes of {GATE_MAX_TOKENS} tokens ≥ {limit}",
            prompts::BENCH_PROMPT_BLAKE3_16
        );
        let mean = s["summary"]["tok_s_incl_ttft"]["mean"].as_f64();
        let mut why = vec![];
        if cfg["prompts"] != "same" || cfg["prompt_blake3_16"] != prompts::BENCH_PROMPT_BLAKE3_16 {
            why.push(format!(
                "the gate is measured on the bench prompt, BLAKE3 {}; this run sent {}",
                prompts::BENCH_PROMPT_BLAKE3_16,
                if cfg["prompts"] == "same" { cfg["prompt_blake3_16"].as_str().unwrap_or("an unnamed prompt") } else { "several prompts" }
            ));
        } else if s["summary"]["conformance"]["prompt_tokens"] != json!([prompts::BENCH_PROMPT_TOKENS]) {
            // The text is the bench prompt; what the server made of it is not.
            let seen = &s["summary"]["conformance"]["prompt_tokens"];
            why.push(format!("the server counted {seen} prompt tokens, not {}", prompts::BENCH_PROMPT_TOKENS));
        }
        why.extend(off_decode_protocol(e, s));
        let (verdict, reason) = judged(why, mean, limit);
        out.push(Gate::new(id, criterion, mean.map_or("—".into(), |m| format!("{m:.2} tok/s")), verdict, reason));
    }
    out
}

/// G-Q1: GSM8K-300, ≥ 285 correct and McNemar p ≥ 0.05 against the baseline's per-item results.
fn gsm8k_gates(e: &Value) -> Vec<Gate> {
    let r = &e["results"];
    let s = &r["summary"];
    let (n, correct, errors) = (s["n"].as_u64().unwrap_or(0), s["correct"].as_u64().unwrap_or(0), s["errors"].as_u64().unwrap_or(0));
    let paired = &r["paired"];
    let p = paired["exact_two_sided_p"].as_f64();
    let criterion = format!(
        "GSM8K-{}: ≥ {} correct and exact McNemar p ≥ {} against the baseline's per-item results",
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
    let (verdict, reason) = if n != gsm8k::GATE_ITEMS as u64 {
        (Verdict::NotJudged, Some(format!("the gate is {} items; this run has {n}", gsm8k::GATE_ITEMS)))
    } else if errors > 0 {
        (Verdict::Fail, Some(format!("{errors} request(s) failed")))
    } else if correct < gsm8k::GATE_MIN_CORRECT {
        (Verdict::Fail, Some(format!("{correct} < {}", gsm8k::GATE_MIN_CORRECT)))
    } else if paired["only_control"].as_array().is_some_and(|a| !a.is_empty()) || paired["only_candidate"].as_array().is_some_and(|a| !a.is_empty()) {
        (Verdict::NotJudged, Some("the baseline's items are not this run's items".into()))
    } else {
        match p {
            None => (Verdict::NotJudged, Some("no baseline per-item results to pair with (--baseline FILE.jsonl)".into())),
            Some(p) if p >= gsm8k::GATE_ALPHA => (Verdict::Pass, None),
            Some(p) => (Verdict::Fail, Some(format!("p = {p:.4} < {}", gsm8k::GATE_ALPHA))),
        }
    };
    vec![Gate::new("G-Q1", criterion, value, verdict, reason)]
}

fn list_len(v: &Value) -> usize {
    v.as_array().map_or(0, Vec::len)
}

/// G-A2: Needle at 32K, 3 / 3.
fn needle_gates(e: &Value) -> Vec<Gate> {
    let cases = e["results"]["cases"].as_array().cloned().unwrap_or_default();
    let passed = cases.iter().filter(|c| c["passed"] == true).count();
    let errors = cases.iter().filter(|c| c["error"].is_string()).count();
    let (verdict, reason) = if cases.len() < G_A2_CASES {
        (Verdict::NotJudged, Some(format!("{} of {G_A2_CASES} cases ran", cases.len())))
    } else if passed == G_A2_CASES {
        (Verdict::Pass, None)
    } else if errors > 0 {
        (Verdict::Fail, Some(format!("{errors} request(s) failed")))
    } else {
        (Verdict::Fail, None)
    };
    vec![Gate::new("G-A2", "Needle at 32K: 3 / 3 (depths 0.1, 0.5, 0.9; temperature 0; 256 tokens)", format!("{passed} / {}", cases.len()), verdict, reason)]
}

/// Every gate of a set of results: fails first decide the exit code of `--gate`.
pub fn all_gates(results: &[Value]) -> Vec<Gate> {
    results.iter().flat_map(gates).collect()
}

// ---------------------------------------------------------------------------------------------
// Loading.

/// Results from files and directories: a directory contributes every `*.json` envelope in it
/// (and its `*.jsonl` GSM8K rows when it has no GSM8K envelope); a `.jsonl` file is read as
/// GSM8K per-item rows — this tool's or the baseline harness's own `gsm.jsonl`.
pub fn load(paths: &[PathBuf]) -> Result<Vec<Value>, String> {
    let mut out = vec![];
    for p in paths {
        if p.is_dir() {
            let mut files: Vec<PathBuf> = std::fs::read_dir(p).map_err(|e| format!("{}: {e}", p.display()))?.filter_map(|d| d.ok().map(|d| d.path())).collect();
            files.sort();
            let mut here: Vec<Value> = vec![];
            for f in files.iter().filter(|f| f.extension().is_some_and(|x| x == "json")) {
                let v = read_json(f)?;
                if v["tool"] == TOOL {
                    here.push(v);
                }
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
            if v["tool"] != TOOL {
                return Err(format!("{}: not a prod-bench result", p.display()));
            }
            out.push(v);
        }
    }
    Ok(out)
}

fn read_json(p: &Path) -> Result<Value, String> {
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

fn num(x: Option<f64>, decimals: usize) -> String {
    x.filter(|v| v.is_finite()).map_or("—".into(), |v| format!("{v:.decimals$}"))
}

fn pm(series: &Value, decimals: usize) -> String {
    match (series["mean"].as_f64(), series["sd"].as_f64()) {
        (Some(m), Some(sd)) => format!("{m:.decimals$} ± {sd:.decimals$}"),
        (Some(m), None) => format!("{m:.decimals$}"),
        _ => "—".into(),
    }
}

fn pct(x: Option<f64>) -> String {
    x.map_or("—".into(), |v| format!("{:.2} %", 100.0 * v))
}

/// Text that is safe in a Markdown table cell.
fn cell(s: &str, max: usize) -> String {
    let flat: String = s.chars().map(|c| if c == '\n' || c == '\r' { ' ' } else { c }).collect();
    let cut: String = flat.chars().take(max).collect();
    let cut = if flat.chars().count() > max { format!("{cut}…") } else { cut };
    cut.replace('|', "\\|")
}

fn target_line(e: &Value) -> String {
    let t = &e["target"];
    let mut s =
        format!("`{}` · model `{}` · server {}", t["url"].as_str().unwrap_or("?"), t["model"].as_str().unwrap_or("?"), t["server"].as_str().unwrap_or("?"));
    if let Some(k) = t["mtp_k"].as_u64() {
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

fn dist(v: &Value) -> Option<Dist> {
    Dist::from_json(v)
}

/// The Markdown of one decode result.
pub fn decode_markdown(e: &Value) -> String {
    let cfg = &e["config"];
    let mut md = String::new();
    let _ = writeln!(md, "## Decode — W25 v3 protocol\n");
    let _ = writeln!(md, "Target: {}  ", target_line(e));
    let _ = writeln!(
        md,
        "Prompt: {} · BLAKE3 `{}` · {} prompt set · max_tokens {} · ignore_eos {} · {} warm-up + {} warm passes · seeds {} · order interleaved\n",
        cfg["prompt_source"].as_str().unwrap_or("?"),
        cfg["prompt_blake3_16"].as_str().unwrap_or("?"),
        cfg["prompts"].as_str().unwrap_or("?"),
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
        let (ttft, itl, tpot) = (dist(&sm["ttft_ms"]), dist(&sm["itl_ms"]), dist(&sm["tpot_ms"]));
        let conf = &sm["conformance"];
        let key = s["key"].as_str().unwrap_or("?");
        for n in conf["notes"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            notes.push(format!("{key}: {n}"));
        }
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
            if conf["ok"] == true { "ok" } else { "**not comparable**" },
        );
    }
    let _ = writeln!(
        md,
        "\ndecode tok/s = Σ(completion_tokens − 1) ÷ (t_last − t_first) over the c streams of a pass = 255 · c ÷ (t_last − t_first) at 256 tokens a stream; \
         tok/s incl. TTFT = Σ completion_tokens ÷ (last stream end − first request sent). TTFT = request sent → first chunk with text. ITL = gap between consecutive chunks with text (with MTP a chunk can carry several tokens: tokens/chunk); TPOT = (t_last − t_first) ÷ (completion_tokens − 1) per stream. Percentiles interpolate linearly; TTFT, ITL and TPOT pool every stream of every warm pass."
    );
    if !notes.is_empty() {
        let _ = writeln!(md, "\nProtocol notes:\n");
        for n in notes {
            let _ = writeln!(md, "- {n}");
        }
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
    let _ = writeln!(md, "| items paired | {control} correct | {candidate} correct | both correct | both wrong | lost | gained | exact McNemar p |");
    let _ = writeln!(md, "|---:|---:|---:|---:|---:|---|---|---:|");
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
        "| {} | {} | {} | {} | {} | {} | {} | {} |",
        p["items"],
        p["control_correct"],
        p["candidate_correct"],
        p["both_correct"],
        p["both_wrong"],
        ids(&p["lost"]),
        ids(&p["gained"]),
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

fn gates_markdown(gates: &[Gate]) -> String {
    let mut md = String::new();
    if gates.is_empty() {
        return md;
    }
    let _ = writeln!(md, "## Gates (SPEC §10)\n");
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
    for e in results {
        md.push_str(&match e["kind"].as_str() {
            Some("decode") => decode_markdown(e),
            Some("gsm8k") => gsm8k_markdown(e),
            Some("needle") => needle_markdown(e),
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
}

fn label_of(side: &[Value]) -> String {
    side.iter().find_map(|e| e["label"].as_str()).unwrap_or("?").to_string()
}

fn of_kind<'a>(side: &'a [Value], kind: &str) -> Vec<&'a Value> {
    side.iter().filter(|e| e["kind"] == kind).collect()
}

fn values(series: &Value) -> Vec<f64> {
    series["values"].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default()
}

fn diff_json(d: &Option<Difference>) -> Value {
    match d {
        Some(d) => {
            json!({"control_mean": d.control_mean, "candidate_mean": d.candidate_mean, "diff": d.diff, "rel": d.rel, "se": d.se, "verdict": d.verdict.name()})
        }
        None => Value::Null,
    }
}

fn diff_cells(d: &Option<Difference>) -> (String, String, String) {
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
        for (key, (ea, sa)) in &a {
            let Some((eb, sb)) = b.get(key) else {
                warnings.push(format!("decode {key}: measured on the control only"));
                continue;
            };
            for field in ["prompt_blake3_16", "max_tokens", "ignore_eos", "prompts", "warm_passes"] {
                if ea["config"][field] != eb["config"][field] {
                    warnings.push(format!("decode {key}: `{field}` differs ({} against {}): not the same protocol", ea["config"][field], eb["config"][field]));
                }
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
            let q = |s: &Value, k: &str, f: fn(&Dist) -> f64| num(dist(&s[k]).as_ref().map(f), 2);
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
        for key in b.keys().filter(|k| !a.contains_key(*k)) {
            warnings.push(format!("decode {key}: measured on the candidate only"));
        }
        md.push('\n');
    }

    // GSM8K.
    let (ga, gb) = (of_kind(control, "gsm8k"), of_kind(candidate, "gsm8k"));
    let mut gsm = Value::Null;
    if let (Some(x), Some(y)) = (ga.first(), gb.first()) {
        let _ = writeln!(md, "## GSM8K (paired by idx)\n");
        let rows = |e: &Value| e["results"]["rows"].as_array().cloned().unwrap_or_default();
        match gsm8k::pair(&rows(x), &rows(y)) {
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

    let gates = all_gates(candidate);
    md.push_str(&gates_markdown(&gates).replace("## Gates (SPEC §10)", "## Gates of the candidate (SPEC §10)"));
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
        "decode": decode_rows, "gsm8k": gsm, "needle": needle,
        "gates": gates.iter().map(Gate::json).collect::<Vec<_>>(), "warnings": warnings,
    });
    Comparison { json, markdown: md }
}

/// Adds the pairing of a GSM8K run against a control's rows to its results.
pub fn attach_pairing(results: &mut Value, control_label: &str, p: &Paired) {
    let mut j = p.json();
    j["control_label"] = json!(control_label);
    results["paired"] = j;
}

#[cfg(test)]
mod tests {
    use super::*;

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
            ("/config/prompts", json!("suite"), "this run sent several prompts"),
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
    fn g_d2_takes_the_default_sampling_and_no_other() {
        let sampled = with(&decode_env(85.0), &[("/results/settings/0/temperature", json!(0.6))]);
        let judged = |extra: Value| gates(&with(&sampled, &[("/config/extra_body", extra)])).remove(0);
        assert_eq!((judged(json!({})).id, judged(json!({})).verdict), ("G-D2", Verdict::Pass));
        assert_eq!(judged(json!({"top_p": 1.0, "min_p": 0.005})).verdict, Verdict::Pass, "the pins of docs/OPS_DEPLOY.md §9");
        for narrowed in [json!({"top_k": 1}), json!({"top_p": 0.1}), json!({"min_p": 0.9})] {
            assert_eq!(judged(narrowed.clone()).verdict, Verdict::NotJudged, "{narrowed} makes the tokens easier to draft");
        }
    }

    #[test]
    fn g_q1_needs_300_items_the_floor_and_the_pairing() {
        let env = |n: u64, correct: u64, errors: u64, p: Option<f64>| {
            let mut r = json!({"summary": {"n": n, "correct": correct, "errors": errors}});
            if let Some(p) = p {
                r["paired"] = json!({"exact_two_sided_p": p, "lost": [1], "gained": [], "only_control": [], "only_candidate": []});
            }
            envelope("gsm8k", "x", json!({}), json!({}), r, 0, 0.0)
        };
        let v = |e: Value| gates(&e)[0].verdict;
        assert_eq!(v(env(300, 289, 0, Some(0.73))), Verdict::Pass);
        assert_eq!(v(env(300, 289, 0, None)), Verdict::NotJudged);
        assert_eq!(v(env(300, 284, 0, None)), Verdict::Fail, "below the floor fails without a pairing");
        assert_eq!(v(env(300, 290, 0, Some(0.01))), Verdict::Fail);
        assert_eq!(v(env(300, 299, 1, Some(1.0))), Verdict::Fail, "a failed request fails the gate");
        assert_eq!(v(env(30, 30, 0, Some(1.0))), Verdict::NotJudged);
    }

    #[test]
    fn g_a2_is_three_of_three() {
        let env = |passed: &[bool]| {
            let cases: Vec<Value> = passed.iter().map(|p| json!({"passed": p, "depth": 0.5})).collect();
            envelope("needle", "x", json!({}), json!({}), json!({"cases": cases}), 0, 0.0)
        };
        assert_eq!(gates(&env(&[true, true, true]))[0].verdict, Verdict::Pass);
        assert_eq!(gates(&env(&[true, false, true]))[0].verdict, Verdict::Fail);
        assert_eq!(gates(&env(&[true]))[0].verdict, Verdict::NotJudged);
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

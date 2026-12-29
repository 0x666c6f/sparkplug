//! Needle and decode in a long context (G-L128, G-L512 and G-L1024).
//!
//! A single text fills the window but for 1,024 tokens. Its delivery rows contain the identifiers
//! of three projects at 10 %, 50 % and 90 %. Three streamed questions ask for one identifier each,
//! then a few decode passes of 256 tokens run on the same archives. Even the first question can
//! find a prefix in the cache. Only a reported zero proves that the prefill was cold.
use std::fmt::Write as _;

use serde_json::{json, Map, Value};

use crate::decode::{DecodeConfig, Prompt, Setting, Solo};
use crate::needle;
use crate::openai::Target;
use crate::prompts::{self, Long, LONG};
use crate::report::{self, Gate, Verdict};

/// Room for the reasoning before an identifier: what the archives leave free of the window.
pub const MAX_TOKENS: u64 = 1024;

#[derive(Debug, Clone)]
pub struct LongConfig {
    pub long: &'static Long,
    pub decode_passes: usize,
    pub ignore_eos: bool,
    pub extra_body: Map<String, Value>,
    pub scrape_metrics: bool,
}

impl LongConfig {
    pub fn json(&self) -> Value {
        json!({
            "window": self.long.window, "rows": self.long.rows, "max_tokens": MAX_TOKENS, "temperature": 0.0, "seed": self.decode().seeds[0],
            "decode_passes": self.decode_passes, "decode_max_tokens": self.decode().max_tokens, "ignore_eos": self.ignore_eos,
            "extra_body": self.extra_body, "scrape_metrics": self.scrape_metrics,
        })
    }

    /// The requests of the decode passes: the decode protocol's, on another prompt.
    fn decode(&self) -> DecodeConfig {
        DecodeConfig { ignore_eos: self.ignore_eos, extra_body: self.extra_body.clone(), scrape_metrics: self.scrape_metrics, ..DecodeConfig::protocol() }
    }

    /// The requests of the questions: room to think, and an end of its own.
    fn question(&self) -> DecodeConfig {
        DecodeConfig { max_tokens: MAX_TOKENS, ignore_eos: false, scrape_metrics: false, ..self.decode() }
    }
}

/// The questions, then the decode passes. The first failed request ends the run: at this length the
/// next one would cost minutes to fail the same way.
pub fn run(t: &Target, cfg: &LongConfig, log: &mut dyn FnMut(String)) -> Value {
    let archives = prompts::long_context(cfg.long.rows);
    let prompt = |i: usize| Prompt { text: format!("{archives}{}", prompts::long_endings()[i]), start: None, suite: None, tokens: Some(cfg.long.prompts[i].1) };
    let seed = cfg.decode().seeds[0];
    let mut cases = vec![];
    for (i, project) in prompts::LONG_PROJECTS.into_iter().enumerate() {
        log(format!("long {}: asking for {project} (depth {})", cfg.long.window, prompts::NEEDLE_DEPTHS[i]));
        let mut s = Setting::new(format!("needle_{project}"), vec![prompt(i)], 0.0, None);
        let error = s.run_pass(t, &cfg.question(), seed, 0, false).err();
        let answered = s.passes.pop().and_then(|p| p.streams.into_iter().next()).unwrap_or_default();
        let usage = answered.usage.clone().unwrap_or_default();
        let case = json!({
            "depth": prompts::NEEDLE_DEPTHS[i], "project": project, "code": prompts::NEEDLE_CODES[i], "prompt_blake3_16": prompts::fingerprint(&s.prompts[0].text),
            "prompt_tokens": usage.prompt_tokens, "cached_tokens": usage.cached_tokens, "completion_tokens": usage.completion_tokens,
            "ttft_s": answered.ttft_ms().map(|ms| ms / 1e3), "finish_reason": answered.finish_reason, "answer": answered.content,
            "reasoning_chars": answered.reasoning.chars().count(), "passed": error.is_none() && needle::passes(&answered.content, prompts::NEEDLE_CODES[i], answered.finish_reason.as_deref()),
            "error": error,
        });
        log(format!(
            "long {}: {project} {} · TTFT {} s · {} of {} prompt tokens cached{}",
            cfg.long.window,
            if case["passed"] == true { "pass" } else { "FAIL" },
            report::num(case["ttft_s"].as_f64(), 2),
            case["cached_tokens"],
            case["prompt_tokens"],
            error.as_ref().map(|e| format!(" · {e}")).unwrap_or_default()
        ));
        let wrong = cfg.long.window == prompts::NATIVE_WINDOW && case["passed"] != true;
        cases.push(case);
        if error.is_some() || wrong {
            return json!({"cases": cases, "decode": null});
        }
    }
    let mut s = Setting::new("c1_t0_long".into(), vec![prompt(prompts::LONG_PROJECTS.len())], 0.0, None);
    for number in 0..cfg.decode_passes {
        match s.run_pass(t, &cfg.decode(), seed, number, false) {
            Ok(p) => log(format!("long {}: decode pass {number}: {} tok/s", cfg.long.window, report::num(p.decode_tok_s, 2))),
            Err(error) => return json!({"cases": cases, "decode": {"error": error}}),
        }
    }
    json!({"cases": cases, "decode": if s.passes.is_empty() { Value::Null } else { s.json(&cfg.decode(), &Solo::new()) }})
}

fn cases(e: &Value) -> &[Value] {
    e["results"]["cases"].as_array().map_or(&[], Vec::as_slice)
}

fn passed(e: &Value) -> usize {
    cases(e).iter().filter(|c| c["passed"] == true).count()
}

/// The three identifiers, and no request that fails, in a window of that size. The
/// decode rate is reported, not gated (SPEC §4.6).
pub fn gates(e: &Value) -> Vec<Gate> {
    let cfg = &e["config"];
    let Some(long) = LONG.iter().find(|l| cfg["window"] == l.window) else { return vec![] };
    let mut why = vec![];
    // A failed request has no usage to check.
    for (c, (pin, tokens)) in cases(e).iter().zip(long.prompts).filter(|(c, _)| !c["error"].is_string()) {
        if c["prompt_blake3_16"] != pin {
            why.push(format!("the question for {} is not the gate's (BLAKE3 {pin})", c["project"].as_str().unwrap_or("?")));
        } else if c["prompt_tokens"] != tokens {
            why.push(format!("the server counted {} prompt tokens, not {tokens}", c["prompt_tokens"]));
        }
    }
    if cfg["max_tokens"] != MAX_TOKENS || cfg["temperature"].as_f64() != Some(0.0) {
        why.push(format!("max_tokens {} and temperature {}, not {MAX_TOKENS} and 0", cfg["max_tokens"], cfg["temperature"]));
    }
    why.extend(report::off_fields(e, 0.0, false));
    why.extend(report::off_model_in_either_recipe(e));
    let error = cases(e).iter().chain([&e["results"]["decode"]]).find_map(|c| c["error"].as_str());
    let native = long.window == prompts::NATIVE_WINDOW;
    let decode = &e["results"]["decode"];
    let complete = || {
        let (pin, tokens) = long.prompts[prompts::LONG_PROJECTS.len()];
        let summary = &decode["summary"];
        let counts = &summary["conformance"];
        cfg["decode_max_tokens"] == 256
            && decode["prompts_blake3_16"] == json!([pin])
            && summary["warm_passes"].as_u64().unwrap_or(0) > 0
            && counts["prompt_tokens"] == json!([tokens])
            && counts["usage_reported"] == true
            && counts["ok"] == true
    };
    let (verdict, reason) = match error {
        _ if !why.is_empty() => (Verdict::NotJudged, Some(why.join("; "))),
        Some(error) => (Verdict::Fail, Some(error.to_string())),
        None if native && passed(e) < cases(e).len() => (Verdict::Fail, Some("wrong archival identifier".into())),
        None if cases(e).len() != prompts::LONG_PROJECTS.len() => (Verdict::NotJudged, Some(format!("{} of 3 questions were asked", cases(e).len()))),
        None if native && !complete() => (Verdict::Fail, Some("missing a complete 256-token decode on the pinned archives".into())),
        None if passed(e) == prompts::LONG_PROJECTS.len() => (Verdict::Pass, None),
        None => (Verdict::Fail, None),
    };
    let mut criterion =
        format!("a context of {} tokens: the identifiers at depths 0.1, 0.5 and 0.9, 3 / 3 (temperature 0), and no failed request", long.window);
    if native {
        criterion.push_str(", including a complete 256-token decode");
    }
    vec![Gate::new(long.gate, criterion, format!("{} / {}", passed(e), cases(e).len()), verdict, reason)]
}

pub(crate) fn first_ttft(e: &Value) -> Option<f64> {
    cases(e).first()?["ttft_s"].as_f64()
}

fn cold_ttft(e: &Value) -> Option<f64> {
    first_ttft(e).filter(|_| e["results"]["cases"][0]["cached_tokens"] == 0)
}

pub fn markdown(e: &Value) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "## Long context — {} tokens\n", e["config"]["window"]);
    let _ = writeln!(md, "Target: {}\n", report::target_line(e));
    let _ = writeln!(md, "| depth | project | prompt tokens | cached | TTFT s | expected | answer | finish | result |");
    let _ = writeln!(md, "|---:|---|---:|---:|---:|---|---|---|---|");
    for c in cases(e) {
        let count = |k: &str| c[k].as_u64().map_or("—".into(), |n| n.to_string());
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} | {} | `{}` | {} | {} | {} |",
            c["depth"],
            c["project"].as_str().unwrap_or("?"),
            count("prompt_tokens"),
            count("cached_tokens"),
            report::num(c["ttft_s"].as_f64(), 2),
            c["code"].as_str().unwrap_or("?"),
            match c["error"].as_str() {
                Some(error) => format!("error: {}", report::cell(error, 60)),
                None => format!("`{}`", report::cell(c["answer"].as_str().unwrap_or_default().trim(), 48)),
            },
            c["finish_reason"].as_str().unwrap_or("—"),
            if c["passed"] == true { "pass" } else { "**FAIL**" }
        );
    }
    if let Some(ttft) = cold_ttft(e).filter(|&s| s > 0.0) {
        let rate = cases(e)[0]["prompt_tokens"].as_f64().map(|n| n / ttft);
        let _ = writeln!(md, "\nCold prefill of the first question: {ttft:.2} s, {} tok/s.", report::num(rate, 0));
    }
    let d = &e["results"]["decode"];
    if let Some(error) = d["error"].as_str() {
        let _ = writeln!(md, "\nDecode on the same archives failed: {}", report::cell(error, 200));
    } else if d.is_object() {
        let s = &d["summary"];
        let _ = writeln!(
            md,
            "\nDecode on the same archives: {} tok/s over {} passes · TTFT p50 {} ms · MTP acceptance {} · drafts/step {} · {}.",
            report::pm(&s["decode_tok_s"], 2),
            s["warm_passes"],
            report::num(s["ttft_ms"]["p50"].as_f64(), 1),
            report::pct(s["acceptance"].as_f64()),
            report::num(s["drafts_per_step"].as_f64(), 2),
            if s["conformance"]["ok"] == true { "protocol ok" } else { "**not comparable**: the passes did not follow the protocol" }
        );
    }
    md
}

/// Two results of the same window side by side.
pub fn comparison(control: &Value, candidate: &Value) -> (String, Value) {
    let rate = |e: &Value| e["results"]["decode"]["summary"]["decode_tok_s"].clone();
    let d = crate::stats::difference(&report::values(&rate(control)), &report::values(&rate(candidate)));
    let (rel, _, verdict) = report::diff_cells(&d);
    let side =
        |e: &Value| json!({"passed": passed(e), "asked": cases(e).len(), "first_ttft_s": first_ttft(e), "cold_ttft_s": cold_ttft(e), "decode_tok_s": rate(e)});
    let row = format!(
        "| {} | {} / {} | {} / {} | {} / {} | {} | {} | {rel} | {verdict} |\n",
        candidate["config"]["window"],
        passed(control),
        cases(control).len(),
        passed(candidate),
        cases(candidate).len(),
        report::num(first_ttft(control), 2),
        report::num(first_ttft(candidate), 2),
        report::pm(&rate(control), 2),
        report::pm(&rate(candidate), 2),
    );
    (row, json!({"window": candidate["config"]["window"], "control": side(control), "candidate": side(candidate), "decode_tok_s": report::diff_json(&d)}))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A result that passes G-L512 on a sparkplug server.
    fn env() -> Value {
        let l = &LONG[1];
        let case = |i: usize| json!({"project": prompts::LONG_PROJECTS[i], "prompt_blake3_16": l.prompts[i].0, "prompt_tokens": l.prompts[i].1, "cached_tokens": 0, "ttft_s": 100.0, "passed": true, "error": null});
        json!({
            "kind": "long", "target": {"server": "sparkplug", "x_sparkplug": {"arch": report::GATE_ARCH, "recipe": report::GATE_RECIPE}},
            "config": {"window": l.window, "max_tokens": MAX_TOKENS, "temperature": 0.0, "extra_body": {}},
            "results": {"cases": [case(0), case(1), case(2)], "decode": {"summary": {"decode_tok_s": {"values": [95.0, 96.0], "mean": 95.5, "sd": 0.7}}}},
        })
    }

    #[test]
    fn a_long_context_is_three_answers_over_the_whole_window() {
        let judge = |change: &dyn Fn(&mut Value)| {
            let mut e = env();
            change(&mut e);
            let g = gates(&e).remove(0);
            (g.id, g.verdict, g.reason.unwrap_or_default())
        };
        assert_eq!(judge(&|_| ()), ("G-L512", Verdict::Pass, String::new()));
        assert_eq!(judge(&|e| e["target"]["x_sparkplug"]["recipe"] = json!(report::DEFAULT_RECIPE)).1, Verdict::Pass, "what it finds has no speed");
        assert_eq!(judge(&|e| e["results"]["cases"][1]["passed"] = json!(false)).1, Verdict::Fail);
        let broken = judge(&|e| {
            e["results"]["cases"].as_array_mut().unwrap().truncate(1);
            e["results"]["cases"][0] = json!({"passed": false, "error": "timed out"});
        });
        assert_eq!(broken, ("G-L512", Verdict::Fail, "timed out".into()), "a request that fails is not a question that was not asked");
        assert_eq!(judge(&|e| e["results"]["decode"] = json!({"error": "HTTP 500"})).1, Verdict::Fail);
        type Change = fn(&mut Value);
        let off: [(Change, &str); 7] = [
            (|e| e["results"]["cases"][2]["prompt_tokens"] = json!(131_000), "counted 131000 prompt tokens, not 523207"),
            (|e| e["results"]["cases"][2]["prompt_tokens"] = Value::Null, "counted null prompt tokens"),
            (|e| e["results"]["cases"][0]["prompt_blake3_16"] = json!("x"), "the question for Willow is not the gate's"),
            (|e| drop(e["results"]["cases"].as_array_mut().unwrap().pop()), "2 of 3 questions were asked"),
            (|e| e["config"]["max_tokens"] = json!(9), "max_tokens 9"),
            (|e| e["config"]["extra_body"] = json!({"logit_bias": {}}), "--extra-body changes the requests"),
            (|e| e["target"]["x_sparkplug"]["arch"] = json!("tiny_fixture"), "the server runs tiny_fixture"),
        ];
        for (change, reason) in off {
            let (_, verdict, why) = judge(&change);
            assert!(verdict == Verdict::NotJudged && why.contains(reason), "{reason}: {verdict:?} {why}");
        }
        assert_eq!(judge(&|e| e["config"]["window"] = json!(131_072)).1, Verdict::NotJudged, "the prompts of another window");
    }

    #[test]
    fn only_a_reported_cache_miss_is_a_cold_prefill() {
        let mut e = env();
        assert_eq!(cold_ttft(&e), Some(100.0));
        assert!(markdown(&e).contains("Cold prefill of the first question: 100.00 s, 5232 tok/s."));
        for cached in [Value::Null, json!(523_108)] {
            e["results"]["cases"][0]["cached_tokens"] = cached;
            assert_eq!(cold_ttft(&e), None);
            assert!(!markdown(&e).contains("Cold prefill"));
            let (_, j) = comparison(&env(), &e);
            assert_eq!(j["control"]["cold_ttft_s"], 100.0);
            assert_eq!(j["candidate"]["first_ttft_s"], 100.0);
            assert!(j["candidate"]["cold_ttft_s"].is_null());
        }
        let (row, j) = comparison(&env(), &e);
        assert!(row.starts_with("| 524288 | 3 / 3 | 3 / 3 | 100.00 / 100.00 | 95.50 ± 0.70 |") && row.ends_with("| +0.00 % | parity |\n"), "{row}");
        assert_eq!(j["decode_tok_s"]["verdict"], "parity");
    }
}

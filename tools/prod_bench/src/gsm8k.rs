//! GSM8K-300, as the baseline's harness ran it (`eval_gsm8k_ab.py`, the source of the 289 / 300
//! of the vLLM fork at commit f3884eb): the first 300 rows of the test set, one non-streaming chat completion each —
//! the instruction below followed by the question, temperature 0, `max_tokens` 1,024, no seed —
//! and the answer read from the **content** only (not the reasoning): the last `#### <number>`,
//! else the last `\boxed{<number>}`, else the last number. Numbers compare as decimals after
//! commas and `$` are dropped (`Decimal(…).normalize()`). Per-item rows use the harness's schema,
//! so a run pairs with the baseline's own `gsm.jsonl`.
//!
//! Gate G-Q1 (SPEC §10): ≥ 285 correct of 300 and an exact two-sided McNemar p ≥ 0.05 against the
//! baseline's per-item results. The gated run uses concurrency 1; the baseline's used 16. A run at
//! concurrency 8 is held to the same limits as a gate of its own, `G-Q1@c8`.
//!
//! Known difference from Python: digits are ASCII here, where Python's `\d` and `Decimal` also take
//! other Unicode decimal digits; and numbers longer than 28 significant digits are not rounded as
//! Python's default decimal context would round them.
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use crate::openai::{self, Target};
use crate::stats;

pub const INSTRUCTION: &str =
    "Solve the math problem concisely step-by-step. End with a final line of the form #### <number> with no units or commas in the number.\n\n";

/// G-Q1 (SPEC §10), and the run it is judged on.
pub const GATE_CONCURRENCY: u64 = 1;
/// That of `G-Q1@c8`, which has the same limits.
pub const BATCHED_CONCURRENCY: u64 = 8;
pub const GATE_MAX_TOKENS: u64 = 1024;
pub const GATE_ITEMS: usize = 300;
pub const GATE_MIN_CORRECT: u64 = 285;
pub const GATE_ALPHA: f64 = 0.05;

/// The harness's number: an optional sign and `$`, digits with optional thousands groups and decimals, or a bare decimal.
const NUM: &str = r"[+-]?\$?(?:[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|\.[0-9]+)";

fn patterns() -> &'static [(&'static str, Regex); 3] {
    static P: OnceLock<[(&'static str, Regex); 3]> = OnceLock::new();
    P.get_or_init(|| {
        let re = |p: String| Regex::new(&p).expect("a fixed pattern compiles");
        [("hash", re(format!(r"####\s*\$?\s*({NUM})"))), ("boxed", re(format!(r"\\boxed\{{\s*({NUM})\s*\}}"))), ("last_number", re(format!("({NUM})")))]
    })
}

/// `format(Decimal(v.replace(",", "").replace("$", "").strip()).normalize(), "f")`: no leading
/// zeros, no trailing fractional zeros, no `+`; a negative zero stays `-0`. `None` if not a number.
pub fn normalize(value: &str) -> Option<String> {
    let s: String = value.chars().filter(|&c| c != ',' && c != '$').collect();
    let s = s.trim();
    let (negative, digits) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let (int, frac) = digits.split_once('.').unwrap_or((digits, ""));
    if (int.is_empty() && frac.is_empty()) || !int.bytes().all(|b| b.is_ascii_digit()) || !frac.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (int, frac) = (int.trim_start_matches('0'), frac.trim_end_matches('0'));
    let mut out = String::with_capacity(digits.len() + 1);
    if negative {
        out.push('-');
    }
    out.push_str(if int.is_empty() { "0" } else { int });
    if !frac.is_empty() {
        out.push('.');
        out.push_str(frac);
    }
    Some(out)
}

/// Decimal equality of two normalized numbers: `-0` equals `0`.
pub fn numeric_eq(a: &str, b: &str) -> bool {
    fn unsigned_zero(s: &str) -> &str {
        if s == "-0" {
            "0"
        } else {
            s
        }
    }
    unsigned_zero(a) == unsigned_zero(b)
}

/// The predicted answer of a reply's content and the pattern that found it.
pub fn extract(content: &str) -> Option<(String, &'static str)> {
    for (method, re) in patterns() {
        let last = re.captures_iter(content).filter_map(|c| c.ok()?.get(1).map(|m| m.as_str().to_string())).last();
        if let Some(m) = last {
            return normalize(&m).map(|n| (n, *method));
        }
    }
    None
}

/// One test item.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    pub idx: u64,
    pub question: String,
    pub gold: String,
}

/// The first `limit` rows of a JSONL test set. A row has `question` and either `gold` (the
/// harness's preprocessed set) or `answer` (the upstream GSM8K format, whose last `#### N` is the
/// gold); `idx` defaults to the row's position. By its `idx` an item is paired with the baseline's, so
/// one that names two items, or that cannot be read, is refused before the first request.
pub fn load_dataset(path: &Path, limit: usize) -> Result<Vec<Item>, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (mut items, mut seen) = (vec![], BTreeSet::new());
    for (n, line) in io::BufReader::new(f).lines().enumerate() {
        if items.len() == limit {
            break;
        }
        let line = line.map_err(|e| format!("{}: {e}", path.display()))?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line).map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?;
        let question = v["question"].as_str().ok_or_else(|| format!("{}:{}: no `question`", path.display(), n + 1))?.to_string();
        let gold = match (&v["gold"], v["answer"].as_str()) {
            (Value::String(g), _) => g.clone(),
            (Value::Number(g), _) => g.to_string(),
            (_, Some(answer)) => answer.rsplit("####").next().unwrap_or_default().trim().replace(',', ""),
            _ => return Err(format!("{}:{}: neither `gold` nor `answer`", path.display(), n + 1)),
        };
        if normalize(&gold).is_none() {
            return Err(format!("{}:{}: gold {gold:?} is not a number", path.display(), n + 1));
        }
        let idx = match &v["idx"] {
            Value::Null => items.len() as u64,
            idx => idx.as_u64().ok_or_else(|| format!("{}:{}: `idx` {idx} is not a whole number from 0 on", path.display(), n + 1))?,
        };
        if !seen.insert(idx) {
            return Err(format!("{}:{}: idx {idx} occurs twice", path.display(), n + 1));
        }
        items.push(Item { idx, question, gold });
    }
    if items.len() < limit {
        return Err(format!("{}: {} items, fewer than the {limit} asked for (ask for {} to run them all)", path.display(), items.len(), items.len()));
    }
    Ok(items)
}

#[derive(Debug, Clone)]
pub struct GsmConfig {
    pub concurrency: usize,
    pub max_tokens: u64,
    pub extra_body: Map<String, Value>,
}

/// A JSON object with its keys in the given order, `json.dumps`'s separators: the harness's line format.
pub fn ordered_json(pairs: &[(&str, Value)]) -> String {
    let fields: Vec<String> = pairs.iter().map(|(k, v)| format!("{}: {}", Value::String(k.to_string()), v)).collect();
    format!("{{{}}}", fields.join(", "))
}

/// One item's result in the harness's schema (plus `error` when the request failed).
pub fn row(item: &Item, reply: Result<&crate::openai::ChatReply, &str>) -> Value {
    match reply {
        Ok(r) => {
            let extracted = extract(&r.content);
            let gold = normalize(&item.gold).unwrap_or_default();
            let correct = extracted.as_ref().is_some_and(|(p, _)| numeric_eq(p, &gold));
            json!({
                "idx": item.idx, "gold": item.gold, "pred": extracted.as_ref().map(|e| e.0.clone()), "correct": correct,
                "method": extracted.map(|e| e.1), "finish_reason": r.finish_reason, "truncated": r.finish_reason.as_deref() == Some("length"),
                "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens, "latency_s": r.latency_s,
                "content": r.content, "reasoning_len": r.reasoning.chars().count(),
            })
        }
        Err(e) => json!({
            "idx": item.idx, "gold": item.gold, "pred": null, "correct": false, "method": null, "finish_reason": "error", "truncated": false,
            "prompt_tokens": null, "completion_tokens": 0, "latency_s": null, "content": "", "reasoning_len": 0, "error": e,
        }),
    }
}

/// A row as the harness's line: its keys in the harness's order.
pub fn row_line(r: &Value) -> String {
    const KEYS: [&str; 13] = [
        "idx",
        "gold",
        "pred",
        "correct",
        "method",
        "finish_reason",
        "truncated",
        "prompt_tokens",
        "completion_tokens",
        "latency_s",
        "content",
        "reasoning_len",
        "error",
    ];
    let pairs: Vec<(&str, Value)> = KEYS.iter().filter(|k| **k != "error" || r.get("error").is_some()).map(|k| (*k, r[*k].clone())).collect();
    ordered_json(&pairs)
}

/// Every item through `concurrency` workers that each take the next item when free, as the
/// harness's workers did. Rows are written to `out` as they finish (one line each, flushed) and
/// returned sorted by `idx`, with the wall time of the whole run and whether all of them were written.
/// After the first that could not be, none is: a file with a gap would pass for a whole one.
pub fn run(
    t: &Target,
    items: &[Item],
    cfg: &GsmConfig,
    out: Option<&mut (dyn Write + Send)>,
    log: &mut (dyn FnMut(String) + Send),
) -> (Vec<Value>, f64, io::Result<()>) {
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::with_capacity(items.len()));
    let sink = Mutex::new((out, log, 0usize, Ok(())));
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..cfg.concurrency.clamp(1, items.len().max(1)) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                let Some(item) = items.get(i) else { break };
                let body = t.body(
                    json!({"temperature": 0.0, "max_tokens": cfg.max_tokens, "messages": [{"role": "user", "content": format!("{INSTRUCTION}{}", item.question)}]}),
                    &cfg.extra_body,
                );
                let reply = t.chat(&body);
                let r = row(item, reply.as_ref().map_err(String::as_str));
                let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
                let (out, log, done, written) = &mut *s;
                if let Some(Err(e)) = out.as_mut().map(|w| writeln!(w, "{}", row_line(&r)).and_then(|()| w.flush())) {
                    log(format!("gsm8k: the row of idx {} could not be written ({e}), and the later ones will not be", item.idx));
                    (*out, *written) = (None, Err(e));
                }
                *done += 1;
                if *done % 25 == 0 || *done == items.len() || r.get("error").is_some() {
                    log(format!(
                        "gsm8k {}/{}{}",
                        *done,
                        items.len(),
                        r.get("error").map(|e| format!(" · idx {} failed: {}", item.idx, e.as_str().unwrap_or_default())).unwrap_or_default()
                    ));
                }
                drop(s);
                rows.lock().unwrap_or_else(|e| e.into_inner()).push(r);
            });
        }
    });
    let wall_s = t0.elapsed().as_secs_f64();
    let mut rows = rows.into_inner().unwrap_or_else(|e| e.into_inner());
    rows.sort_by_key(|r| r["idx"].as_u64().unwrap_or(u64::MAX));
    (rows, wall_s, sink.into_inner().unwrap_or_else(|e| e.into_inner()).3)
}

/// The harness's summary of a run's rows (`wall_s` as measured by the caller), plus `errors`. What came of a failed request
/// is no correct answer, whatever its row says.
pub fn summary(rows: &[Value], wall_s: Option<f64>) -> Value {
    let n = rows.len();
    let correct = rows.iter().filter(|r| r["correct"] == true && !failed(r)).count();
    let tokens: u64 = rows.iter().filter_map(|r| r["completion_tokens"].as_u64()).sum();
    json!({
        "n": n, "correct": correct, "accuracy_pct": if n > 0 { 100.0 * correct as f64 / n as f64 } else { 0.0 },
        "truncated_count": rows.iter().filter(|r| r["truncated"] == true).count(),
        "no_extract_count": rows.iter().filter(|r| r["pred"].is_null()).count(),
        "mean_completion_tokens": if n > 0 { tokens as f64 / n as f64 } else { 0.0 }, "total_completion_tokens": tokens,
        "wall_s": wall_s, "agg_tok_s": wall_s.filter(|w| *w > 0.0).map(|w| tokens as f64 / w),
        "errors": rows.iter().filter(|r| failed(r)).count(),
    })
}

/// Per-item rows from a JSONL file of the harness's schema (a run of this tool or the baseline's `gsm.jsonl`).
pub fn load_rows(path: &Path) -> Result<Vec<Value>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut rows = vec![];
    for (n, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line).map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?;
        if v["idx"].as_u64().is_none() || !v["correct"].is_boolean() {
            return Err(format!("{}:{}: not a GSM8K result row (needs `idx` and `correct`)", path.display(), n + 1));
        }
        rows.push(v);
    }
    Ok(rows)
}

/// Whether a row stands for a request that failed rather than for an answer. A harness that took what the server sent for
/// one has written no error, and the `finish_reason` still tells.
pub fn failed(row: &Value) -> bool {
    row.get("error").is_some_and(|e| !e.is_null()) || row["finish_reason"].as_str().is_some_and(openai::gave_up)
}

/// Rows keyed by `idx`, with the compact fields a pairing and a report need.
pub fn compact(rows: &[Value]) -> Vec<Value> {
    rows.iter()
        .map(|r| {
            json!({"idx": r["idx"], "gold": r["gold"], "pred": r["pred"], "correct": r["correct"], "method": r["method"],
                   "finish_reason": r["finish_reason"], "completion_tokens": r["completion_tokens"], "error": r.get("error").cloned().unwrap_or(Value::Null)})
        })
        .collect()
}

/// A paired comparison of a candidate's rows against a control's, by `idx`.
#[derive(Debug, Clone, PartialEq)]
pub struct Paired {
    pub items: usize,
    pub control_correct: u64,
    pub candidate_correct: u64,
    pub both_correct: u64,
    pub both_wrong: u64,
    /// Right on the control, wrong on the candidate.
    pub lost: Vec<u64>,
    /// Wrong on the control, right on the candidate.
    pub gained: Vec<u64>,
    pub p: f64,
    /// `idx` present on one side only.
    pub only_control: Vec<u64>,
    pub only_candidate: Vec<u64>,
    /// `idx` whose request failed on the control: paired with nothing.
    pub control_failed: Vec<u64>,
}

impl Paired {
    pub fn json(&self) -> Value {
        json!({
            "items": self.items, "control_correct": self.control_correct, "candidate_correct": self.candidate_correct,
            "both_correct": self.both_correct, "both_wrong": self.both_wrong, "lost": self.lost, "gained": self.gained,
            "exact_two_sided_p": self.p, "only_control": self.only_control, "only_candidate": self.only_candidate, "control_failed": self.control_failed,
        })
    }
}

/// Pairs two runs; the gold of every shared item must agree (as the baseline's analysis asserts).
///
/// A failure is never counted in the candidate's favour. A request that failed on the control is not
/// a wrong answer the candidate can beat: its item is left out and listed. One that failed on the
/// candidate is an answer it did not give, and wrong.
pub fn pair(control: &[Value], candidate: &[Value]) -> Result<Paired, String> {
    let by_idx = |rows: &[Value]| -> Result<BTreeMap<u64, Value>, String> {
        let mut m = BTreeMap::new();
        for r in rows {
            let idx = r["idx"].as_u64().ok_or("a row without `idx`")?;
            if m.insert(idx, r.clone()).is_some() {
                return Err(format!("idx {idx} occurs twice"));
            }
        }
        Ok(m)
    };
    let (a, b) = (by_idx(control)?, by_idx(candidate)?);
    let gold = |r: &Value| match &r["gold"] {
        Value::String(s) => normalize(s),
        Value::Number(n) => normalize(&n.to_string()),
        _ => None,
    };
    let mut p = Paired {
        items: 0,
        control_correct: 0,
        candidate_correct: 0,
        both_correct: 0,
        both_wrong: 0,
        lost: vec![],
        gained: vec![],
        p: 1.0,
        only_control: a.keys().filter(|k| !b.contains_key(k)).copied().collect(),
        only_candidate: b.keys().filter(|k| !a.contains_key(k)).copied().collect(),
        control_failed: vec![],
    };
    for (idx, x) in &a {
        let Some(y) = b.get(idx) else { continue };
        if let (Some(gx), Some(gy)) = (gold(x), gold(y)) {
            if !numeric_eq(&gx, &gy) {
                return Err(format!("idx {idx}: gold {gx} on one side, {gy} on the other: not the same test set"));
            }
        }
        if failed(x) {
            p.control_failed.push(*idx);
            continue;
        }
        p.items += 1;
        let (cx, cy) = (x["correct"] == true, y["correct"] == true && !failed(y));
        p.control_correct += cx as u64;
        p.candidate_correct += cy as u64;
        match (cx, cy) {
            (true, true) => p.both_correct += 1,
            (false, false) => p.both_wrong += 1,
            (true, false) => p.lost.push(*idx),
            (false, true) => p.gained.push(*idx),
        }
    }
    p.p = stats::mcnemar_exact(p.lost.len() as u64, p.gained.len() as u64);
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_normalize_as_python_decimal_formats_them() {
        let n = |s: &str| normalize(s);
        assert_eq!(n("18"), Some("18".into()));
        assert_eq!(n("1,000"), Some("1000".into()));
        assert_eq!(n("$1,234.50"), Some("1234.5".into()));
        assert_eq!(n("0.000"), Some("0".into()));
        assert_eq!(n("-0.0"), Some("-0".into()));
        assert_eq!(n("+5"), Some("5".into()));
        assert_eq!(n(".5"), Some("0.5".into()));
        assert_eq!(n("007"), Some("7".into()));
        assert_eq!(n("5."), Some("5".into()));
        assert_eq!(n(" 42 "), Some("42".into()));
        assert_eq!(n("1000000"), Some("1000000".into()));
        for bad in ["", ".", "-", "abc", "1e3", "1.2.3", "--1"] {
            assert_eq!(n(bad), None, "{bad:?}");
        }
        assert!(numeric_eq("-0", "0") && numeric_eq("12.5", "12.5") && !numeric_eq("12.5", "12.50"));
    }

    #[test]
    fn answers_are_read_as_the_harness_reads_them() {
        assert_eq!(extract("Total: 2 + 1 = 3 bolts\n\n#### 3"), Some(("3".into(), "hash")));
        assert_eq!(extract("#### 5\nthen later #### $1,200.00"), Some(("1200".into(), "hash")), "the last match wins");
        assert_eq!(extract("####   -7"), Some(("-7".into(), "hash")));
        assert_eq!(extract("So the answer is \\boxed{ 42 }."), Some(("42".into(), "boxed")));
        assert_eq!(extract("\\boxed{x} but 12 and then 13."), Some(("13".into(), "last_number")));
        assert_eq!(extract("1,2345"), Some(("5".into(), "last_number")), "a group of four digits is two numbers, as in Python");
        assert_eq!(extract("costs .75 each"), Some(("0.75".into(), "last_number")));
        assert_eq!(extract("no digits at all"), None);
        assert_eq!(extract("#####9"), Some(("9".into(), "hash")));
    }

    #[test]
    fn rows_carry_the_harness_schema_in_its_order() {
        let item = Item { idx: 7, question: "q".into(), gold: "18".into() };
        let reply = crate::openai::ChatReply {
            content: "#### 18".into(),
            reasoning: "abc".into(),
            finish_reason: Some("stop".into()),
            prompt_tokens: Some(72),
            completion_tokens: Some(9),
            latency_s: 0.5,
            ..Default::default()
        };
        let r = row(&item, Ok(&reply));
        assert_eq!(
            (r["correct"].as_bool(), r["pred"].as_str(), r["method"].as_str(), r["reasoning_len"].as_u64()),
            (Some(true), Some("18"), Some("hash"), Some(3))
        );
        let line = row_line(&r);
        assert!(
            line.starts_with(r#"{"idx": 7, "gold": "18", "pred": "18", "correct": true, "method": "hash", "finish_reason": "stop", "truncated": false,"#),
            "{line}"
        );
        assert!(!line.contains("\"error\""));
        let failed = row(&item, Err("HTTP 500: boom"));
        assert_eq!((failed["correct"].as_bool(), failed["finish_reason"].as_str()), (Some(false), Some("error")));
        assert!(row_line(&failed).ends_with(r#""error": "HTTP 500: boom"}"#));
        let s = summary(&[r, failed], Some(2.0));
        assert_eq!((s["n"].as_u64(), s["correct"].as_u64(), s["no_extract_count"].as_u64(), s["errors"].as_u64()), (Some(2), Some(1), Some(1), Some(1)));
        assert_eq!(s["agg_tok_s"].as_f64(), Some(4.5));
    }

    #[test]
    fn pairing_counts_discordant_items_and_refuses_another_test_set() {
        let rows = |c: &[bool]| c.iter().enumerate().map(|(i, &ok)| json!({"idx": i, "gold": "1", "correct": ok})).collect::<Vec<_>>();
        let p = pair(&rows(&[true, true, false, false, true]), &rows(&[true, false, true, false, true])).unwrap();
        assert_eq!((p.items, p.both_correct, p.both_wrong, p.lost.clone(), p.gained.clone()), (5, 2, 1, vec![1], vec![2]));
        assert_eq!((p.control_correct, p.candidate_correct, p.p), (3, 3, 1.0));
        let mut other = rows(&[true]);
        other[0]["gold"] = json!("2");
        assert!(pair(&rows(&[true]), &other).unwrap_err().contains("not the same test set"));
        let p = pair(&rows(&[true, true]), &rows(&[true])).unwrap();
        assert_eq!((p.items, p.only_control.clone()), (1, vec![1]));
        assert!(pair(&[json!({"idx": 1}), json!({"idx": 1})], &[]).unwrap_err().contains("twice"));
    }

    #[test]
    fn a_failed_control_request_is_not_a_wrong_answer() {
        // The control answered 288 of 300 and failed on 12 the candidate answers; the candidate
        // loses 12 others. Counted as wrong answers the 12 failures would hide the loss: p = 1.
        let row = |idx: u64, correct: bool| json!({"idx": idx, "gold": "1", "correct": correct, "finish_reason": "stop"});
        let error = |idx: u64| json!({"idx": idx, "gold": "1", "correct": false, "finish_reason": "error", "error": "HTTP 500"});
        // The row of a harness that took for an answer what vLLM sent when it shut down.
        let aborted = |idx: u64| json!({"idx": idx, "gold": "1", "correct": false, "finish_reason": "abort"});
        let one = |i: u64| match i {
            0..=5 => error(i),
            6..=11 => aborted(i),
            _ => row(i, true),
        };
        let control: Vec<Value> = (0..300).map(one).collect();
        let candidate: Vec<Value> = (0..300).map(|i| row(i, !(100..112).contains(&i))).collect();
        assert_eq!(mcnemar_as_wrong_answers(&control, &candidate), 1.0);
        let p = pair(&control, &candidate).unwrap();
        assert_eq!((p.items, p.lost.len(), p.gained.len(), p.control_failed.clone()), (288, 12, 0, (0..12).collect::<Vec<u64>>()));
        assert!(p.p < 0.001, "{}", p.p);
        assert_eq!(p.json()["control_failed"].as_array().map(Vec::len), Some(12));
        // The other way round every failure is a loss, whatever `correct` says.
        let mut broken = candidate.clone();
        broken[50] = json!({"idx": 50, "gold": "1", "correct": true, "finish_reason": "error"});
        let p = pair(&(0..300).map(|i| row(i, true)).collect::<Vec<_>>(), &broken).unwrap();
        assert_eq!((p.items, p.lost.len(), p.control_failed.len()), (300, 13, 0));
        let counts = |rows: &[Value]| ["correct", "errors"].map(|k| summary(rows, None)[k].as_u64().unwrap());
        assert_eq!((counts(&control), counts(&candidate), counts(&broken)), ([288, 12], [288, 0], [287, 1]));
        assert!(!failed(&json!({"idx": 1, "error": null, "finish_reason": "length"})) && failed(&json!({"finish_reason": "error"})));
    }

    fn mcnemar_as_wrong_answers(control: &[Value], candidate: &[Value]) -> f64 {
        let differ = |a: bool| control.iter().zip(candidate).filter(|(x, y)| (x["correct"] == true) == a && (y["correct"] == true) != a).count() as u64;
        stats::mcnemar_exact(differ(true), differ(false))
    }

    #[test]
    fn datasets_load_in_both_formats() {
        let dir = std::env::temp_dir().join(format!("prod-bench-gsm-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("t.jsonl");
        std::fs::write(&f, "{\"idx\": 4, \"question\": \"a?\", \"gold\": \"3\"}\n\n{\"question\": \"b?\", \"answer\": \"x <<1+1=2>>\\n#### 1,002\"}\n")
            .unwrap();
        let items = load_dataset(&f, 2).unwrap();
        assert_eq!(items[0], Item { idx: 4, question: "a?".into(), gold: "3".into() });
        assert_eq!((items[1].idx, items[1].gold.as_str()), (1, "1002"));
        assert!(load_dataset(&f, 3).unwrap_err().contains("2 items, fewer than the 3 asked for"));
        std::fs::write(&f, "{\"question\": \"c?\", \"gold\": \"many\"}\n").unwrap();
        assert!(load_dataset(&f, 1).unwrap_err().contains("not a number"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_idx_names_one_item_of_a_dataset() {
        let dir = tempfile::tempdir().unwrap();
        let load = |idx: &[&str]| {
            let f = dir.path().join("t.jsonl");
            std::fs::write(&f, idx.iter().map(|idx| format!("{{{idx}\"question\": \"q?\", \"gold\": \"3\"}}\n")).collect::<String>()).unwrap();
            load_dataset(&f, idx.len()).map(|items| items.iter().map(|i| i.idx).collect::<Vec<_>>())
        };
        assert_eq!(load(&["\"idx\": 4, ", "", "\"idx\": null, "]), Ok(vec![4, 1, 2]), "a row without one goes by its place");
        for bad in ["\"idx\": \"7\", ", "\"idx\": -1, ", "\"idx\": 1.5, "] {
            assert!(load(&["", bad]).is_err_and(|why| why.contains("t.jsonl:2: ") && why.contains("`idx`")), "{bad}: {:?}", load(&["", bad]));
        }
        for twice in [["\"idx\": 3, ", "\"idx\": 3, "], ["\"idx\": 1, ", ""]] {
            assert!(load(&twice).is_err_and(|why| why.contains("t.jsonl:2: ") && why.contains("twice")), "{twice:?}: {:?}", load(&twice));
        }
    }
}

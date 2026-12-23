//! `spark-real-bench` quality parity (gate G-Q2): 30 infrastructure, AI and security tasks with
//! deterministic verifiers. The benchmark's own harness, a separate Python project, runs them as it
//! is; this module calls it, keeps what the gate needs of its run file, and pairs runs by task.
//!
//! On 30 tasks one run says little, so SPEC §10 measures the baseline three times. The candidate must
//! pass at least the median of the three counts minus 2, and the exact McNemar test must see no
//! difference between it and what the baseline does on most of its runs: the baseline passes a task
//! when two of its three runs do.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{json, Map, Value};

use crate::gsm8k::failed;
use crate::openai::Target;
use crate::report::{self, Gate, Verdict};
use crate::stats;

/// The schema of the harness's run files.
pub const RUN_SCHEMA: &str = "spark-real-bench/run/v1";

/// The protocol of the gate (SPEC §9.2) and its thresholds (§10).
pub const GATE_TASKS: usize = 30;
pub const GATE_MAX_TOKENS: u64 = 4096;
pub const GATE_BASELINE_RUNS: usize = 3;
pub const GATE_MARGIN: u64 = 2;
pub const GATE_ALPHA: f64 = 0.05;

#[derive(Debug, Clone)]
pub struct RealBenchConfig {
    /// The directory that holds the `spark_real_bench` package.
    pub harness: PathBuf,
    pub python: PathBuf,
    pub max_tokens: u64,
    pub extra_body: Map<String, Value>,
}

/// One run of the harness, which writes its own file to `out`. Its progress goes to stderr.
pub fn run(t: &Target, cfg: &RealBenchConfig, label: &str, api_key: Option<&str>, out: &Path) -> Result<Value, String> {
    let absolute = |p: &Path| std::path::absolute(p).map_err(|e| format!("{}: {e}", p.display()));
    // The child runs in the harness's directory: a path is resolved here, a bare name in PATH.
    let python = if cfg.python.components().count() > 1 { absolute(&cfg.python)? } else { cfg.python.clone() };
    let mut c = Command::new(python);
    c.current_dir(&cfg.harness)
        .args(["-m", "spark_real_bench", "run", "--concurrency", "1", "--temperature", "0"])
        .args(["--base-url", &format!("{}/v1", t.ep.url()), "--model", &t.model, "--label", label])
        .args(["--max-tokens", &cfg.max_tokens.to_string(), "--timeout", &t.timeout.as_secs().to_string()])
        .arg("--out")
        .arg(absolute(out)?)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env_remove("SRB_API_KEY")
        .stdin(Stdio::null())
        .stdout(std::io::stderr());
    if !cfg.extra_body.is_empty() {
        c.args(["--extra-body", &Value::Object(cfg.extra_body.clone()).to_string()]);
    }
    // In the environment, where no process list shows it.
    if let Some(key) = api_key {
        c.env("SRB_API_KEY", key);
    }
    let status = c.status().map_err(|e| format!("cannot run {} in {}: {e}", cfg.python.display(), cfg.harness.display()))?;
    // 3: every task had an error. The run file says so, and so does the gate.
    if !matches!(status.code(), Some(0 | 3)) {
        return Err(format!("spark-real-bench: {status}"));
    }
    let v = report::read_json(out)?;
    if v["schema"] != RUN_SCHEMA {
        return Err(format!("{}: schema {}, not {RUN_SCHEMA}", out.display(), v["schema"]));
    }
    Ok(v)
}

/// Whether a task counts: a request that failed passed nothing, whatever the verifier made of the rest.
fn passed(row: &Value) -> bool {
    row["passed"] == true && !failed(row)
}

/// The configuration and the results of an envelope, from a run file: what the harness says it did,
/// and its rows without the texts.
pub fn from_run_file(run: &Value) -> (Value, Value) {
    let (meta, params) = (&run["meta"], &run["meta"]["params"]);
    const KEPT: [&str; 14] = [
        "task_id",
        "domain",
        "difficulty",
        "context_bucket",
        "passed",
        "score",
        "format_ok",
        "finish_reason",
        "error",
        "prompt_tokens",
        "completion_tokens",
        "ttft_ms",
        "decode_tok_s",
        "wall_ms",
    ];
    let rows: Vec<Value> =
        run["results"].as_array().into_iter().flatten().map(|r| Value::Object(KEPT.iter().map(|k| (k.to_string(), r[*k].clone())).collect())).collect();
    let count = |f: &dyn Fn(&Value) -> bool| rows.iter().filter(|r| f(r)).count();
    let summary = json!({
        "n": rows.len(), "passed": count(&passed), "errors": count(&failed), "truncated": count(&|r| r["finish_reason"] == "length"),
        "completion_tokens": rows.iter().filter_map(|r| r["completion_tokens"].as_u64()).sum::<u64>(), "wall_s": meta["run_wall_s"],
    });
    let mut config: Map<String, Value> =
        ["concurrency", "temperature", "max_tokens", "timeout", "stream", "seed", "extra_body"].iter().map(|k| (k.to_string(), params[*k].clone())).collect();
    for k in ["tool_version", "suite_fingerprint", "started_at"] {
        config.insert(k.into(), meta[k].clone());
    }
    (Value::Object(config), json!({"summary": summary, "rows": rows}))
}

/// The harness's own run file as a result. It names no server, so it can be a baseline but not a candidate.
pub fn envelope_of_run_file(run: &Value) -> Value {
    let meta = &run["meta"];
    let (config, results) = from_run_file(run);
    let target = json!({"url": meta["base_url"], "model": meta["model"]});
    report::envelope("real-bench", meta["label"].as_str().unwrap_or("spark-real-bench"), target, config, results, 0, meta["run_wall_s"].as_f64().unwrap_or(0.0))
}

pub(crate) fn count(e: &Value, field: &str) -> u64 {
    e["results"]["summary"][field].as_u64().unwrap_or(0)
}

/// Every task of a run and whether it was passed.
pub(crate) fn tasks(e: &Value) -> BTreeMap<&str, bool> {
    e["results"]["rows"].as_array().into_iter().flatten().filter_map(|r| Some((r["task_id"].as_str()?, passed(r)))).collect()
}

/// Every task of several runs and whether most of them pass it.
pub(crate) fn majority<'a>(runs: &[&'a Value]) -> BTreeMap<&'a str, bool> {
    let mut passes: BTreeMap<&str, usize> = BTreeMap::new();
    for (id, ok) in runs.iter().copied().flat_map(tasks) {
        *passes.entry(id).or_default() += ok as usize;
    }
    passes.into_iter().map(|(id, n)| (id, 2 * n > runs.len())).collect()
}

/// The median of how many tasks the runs passed; of an even number of them, the higher middle one.
pub(crate) fn median(runs: &[&Value]) -> u64 {
    let mut counts: Vec<u64> = runs.iter().map(|r| count(r, "passed")).collect();
    counts.sort_unstable();
    counts.get(counts.len() / 2).copied().unwrap_or(0)
}

/// What keeps a run from being one of the gate's.
fn off_protocol(e: &Value) -> Vec<String> {
    let cfg = &e["config"];
    let mut why = vec![];
    if tasks(e).len() != GATE_TASKS || count(e, "n") != GATE_TASKS as u64 {
        why.push(format!("{} task(s), not {GATE_TASKS}", count(e, "n")));
    }
    for (field, want) in [("concurrency", 1.0), ("temperature", 0.0), ("max_tokens", GATE_MAX_TOKENS as f64)] {
        if cfg[field].as_f64() != Some(want) {
            why.push(format!("{field} {}, not {want}", cfg[field]));
        }
    }
    why.extend(report::off_fields(e, 0.0, false));
    why
}

/// What keeps the runs of a control from being the baseline of the gate.
fn off_baseline(e: &Value, runs: &[&Value]) -> Vec<String> {
    let mut why = vec![];
    if runs.len() != GATE_BASELINE_RUNS {
        why.push(format!("{} baseline run(s), not {GATE_BASELINE_RUNS}", runs.len()));
    }
    let started: BTreeSet<&str> = runs.iter().filter_map(|r| r["config"]["started_at"].as_str()).collect();
    if started.len() != runs.len() {
        why.push("a baseline run is given twice, or does not say when it started".into());
    }
    for (i, r) in runs.iter().enumerate() {
        let mut off = off_protocol(r);
        if count(r, "errors") > 0 {
            off.push(format!("{} request(s) failed, which is not a wrong answer: measure it again", count(r, "errors")));
        }
        if r["target"]["server"] == "sparkplug" {
            off.push("a sparkplug server is not the baseline".into());
        }
        if r["config"]["suite_fingerprint"] != e["config"]["suite_fingerprint"] || !tasks(r).keys().eq(tasks(e).keys()) {
            off.push("not this run's tasks".into());
        }
        why.extend(off.into_iter().map(|w| format!("baseline run {}: {w}", i + 1)));
    }
    why
}

/// Pairs a result with the runs of a control, keeps the pairing in it, in place of any it had, and
/// judges it again.
pub fn attach_baseline(e: &mut Value, runs: &[&Value]) {
    let mine: BTreeMap<String, bool> = tasks(e).into_iter().map(|(id, ok)| (id.to_string(), ok)).collect();
    // The tasks a judge passes and this run does not, and the other way round.
    let against = |judge: &dyn Fn(&str) -> bool| {
        let differ = |theirs: bool| mine.iter().filter(|(id, ok)| judge(id) == theirs && **ok != theirs).map(|(id, _)| id.clone()).collect::<Vec<_>>();
        let (lost, gained) = (differ(true), differ(false));
        let p = stats::mcnemar_exact(lost.len() as u64, gained.len() as u64);
        json!({"lost": lost, "gained": gained, "exact_two_sided_p": p})
    };
    let most = majority(runs);
    let mut paired = against(&|id| most.get(id) == Some(&true));
    paired["runs"] = runs
        .iter()
        .map(|r| {
            let theirs = tasks(r);
            let p = against(&|id| theirs.get(id) == Some(&true))["exact_two_sided_p"].take();
            json!({"label": r["label"], "server": r["target"]["server"], "started_at": r["config"]["started_at"], "passed": count(r, "passed"), "exact_two_sided_p": p})
        })
        .collect();
    paired["median"] = json!(median(runs));
    paired["off"] = json!(off_baseline(e, runs));
    e["results"]["paired"] = paired;
    e["gates"] = gates(e).iter().map(Gate::json).collect();
}

/// G-Q2. What the run shows by itself (a failed request) fails it without a baseline.
pub fn gates(e: &Value) -> Vec<Gate> {
    let (n, right, errors) = (count(e, "n"), count(e, "passed"), count(e, "errors"));
    let paired = &e["results"]["paired"];
    let (median, p) = (paired["median"].as_u64(), paired["exact_two_sided_p"].as_f64());
    let mut value = format!("{right} / {n} passed");
    if let Some((median, p)) = median.zip(p) {
        let runs: Vec<String> = paired["runs"].as_array().into_iter().flatten().map(|r| r["passed"].to_string()).collect();
        let (lost, gained) = (report::list_len(&paired["lost"]), report::list_len(&paired["gained"]));
        let _ = write!(value, " · baseline {} (median {median}) · lost {lost}, gained {gained}, p = {p:.4}", runs.join(", "));
    }
    let mut why = off_protocol(e);
    if e["target"]["server"].is_null() {
        why.push("a bare run file does not say which server answered: measure it with `prod-bench real-bench`".into());
    }
    why.extend(report::off_model(e));
    let off: Vec<&str> = paired["off"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let (verdict, reason) = if !why.is_empty() {
        (Verdict::NotJudged, Some(why.join("; ")))
    } else if errors > 0 {
        (Verdict::Fail, Some(format!("{errors} request(s) failed")))
    } else {
        match median.zip(p) {
            None => (Verdict::NotJudged, Some("no baseline runs to pair with (--baseline)".into())),
            Some(_) if !off.is_empty() => (Verdict::NotJudged, Some(off.join("; "))),
            // A floor of zero is no floor: whatever broke the baseline, it judges nothing.
            Some((median, _)) if median <= GATE_MARGIN => (Verdict::NotJudged, Some(format!("the baseline's median of {median} leaves no floor"))),
            Some((median, _)) if right + GATE_MARGIN < median => (Verdict::Fail, Some(format!("{right} < {median} − {GATE_MARGIN}"))),
            Some((_, p)) if p < GATE_ALPHA => (Verdict::Fail, Some(format!("p = {p:.4} < {GATE_ALPHA}"))),
            Some(_) => (Verdict::Pass, None),
        }
    };
    let criterion = format!(
        "spark-real-bench, {GATE_TASKS} tasks at concurrency 1: passes ≥ the median of {GATE_BASELINE_RUNS} baseline runs − {GATE_MARGIN}, and exact McNemar p ≥ {GATE_ALPHA} against what most of them pass"
    );
    vec![Gate::new("G-Q2", criterion, value, verdict, reason)]
}

pub fn markdown(e: &Value) -> String {
    let (cfg, s) = (&e["config"], &e["results"]["summary"]);
    let mut md = String::new();
    let _ = writeln!(md, "## spark-real-bench\n");
    let _ = writeln!(md, "Target: {}  ", report::target_line(e));
    let _ = writeln!(
        md,
        "Suite `{}` · temperature {} · max_tokens {} · concurrency {} · started {}\n",
        cfg["suite_fingerprint"].as_str().unwrap_or("?"),
        cfg["temperature"],
        cfg["max_tokens"],
        cfg["concurrency"],
        cfg["started_at"].as_str().unwrap_or("?")
    );
    let domains: BTreeSet<&str> = e["results"]["rows"].as_array().into_iter().flatten().filter_map(|r| r["domain"].as_str()).collect();
    let of = |d: &str| {
        let rows: Vec<&Value> = e["results"]["rows"].as_array().into_iter().flatten().filter(|r| r["domain"] == d).collect();
        format!("{} / {}", rows.iter().filter(|r| passed(r)).count(), rows.len())
    };
    let _ =
        writeln!(md, "| tasks | passed |{} errors | truncated | tokens generated | wall s |", domains.iter().map(|d| format!(" {d} |")).collect::<String>());
    let _ = writeln!(md, "|---:|---:|{}---:|---:|---:|---:|", "---:|".repeat(domains.len()));
    let _ = writeln!(
        md,
        "| {} | {} |{} {} | {} | {} | {} |",
        s["n"],
        s["passed"],
        domains.iter().map(|d| format!(" {} |", of(d))).collect::<String>(),
        s["errors"],
        s["truncated"],
        s["completion_tokens"],
        report::num(s["wall_s"].as_f64(), 1)
    );
    let paired = &e["results"]["paired"];
    if paired.is_object() {
        let ids = |k: &str| paired[k].as_array().into_iter().flatten().filter_map(Value::as_str).collect::<Vec<_>>().join(", ");
        let _ = writeln!(md, "\n| baseline run | started | passed | McNemar p |\n|---|---|---:|---:|");
        for r in paired["runs"].as_array().into_iter().flatten() {
            let text = |k: &str| report::cell(r[k].as_str().unwrap_or("?"), 60);
            let _ = writeln!(md, "| {} | {} | {} | {} |", text("label"), text("started_at"), r["passed"], report::num(r["exact_two_sided_p"].as_f64(), 4));
        }
        let _ = writeln!(
            md,
            "\nAgainst the tasks most of these runs pass: lost {} ({}), gained {} ({}), p = {}.",
            report::list_len(&paired["lost"]),
            ids("lost"),
            report::list_len(&paired["gained"]),
            ids("gained"),
            report::num(paired["exact_two_sided_p"].as_f64(), 4)
        );
    }
    md
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A run file as the harness writes it: `n` tasks, wrong on `wrong`.
    pub(crate) fn run_file(label: &str, started_at: &str, n: usize, wrong: &[usize]) -> Value {
        let row = |i: usize| {
            let domain = ["infra", "ai", "security"][i % 3];
            json!({"task_id": format!("t-{i:02}"), "domain": domain, "passed": !wrong.contains(&i), "score": 1.0, "finish_reason": "stop",
                   "error": null, "raw_response": "…", "completion_tokens": 100})
        };
        json!({
            "schema": RUN_SCHEMA,
            "meta": {"tool_version": "0.1", "suite_fingerprint": "5u1te", "label": label, "model": "m", "base_url": "http://h:1/v1", "started_at": started_at,
                     "run_wall_s": 12.5, "params": {"concurrency": 1, "temperature": 0.0, "max_tokens": 4096, "timeout": 900.0, "stream": true, "seed": null, "extra_body": {}}},
            "results": (0..n).map(row).collect::<Vec<_>>(),
        })
    }

    fn on_sparkplug(run: &Value) -> Value {
        let mut e = envelope_of_run_file(run);
        e["target"] = json!({"url": "http://h:1", "server": "sparkplug", "x_sparkplug": {"arch": report::GATE_ARCH, "recipe": report::GATE_RECIPE}});
        e
    }

    /// Three baseline runs that pass 22, 21 and 20 tasks; most of them pass 0 to 20.
    fn baseline() -> [Value; 3] {
        [21, 22, 20].map(|n| envelope_of_run_file(&run_file("vllm", &format!("T{n}"), 30, &(n..30).collect::<Vec<_>>())))
    }

    fn judge(mut e: Value, runs: &[Value]) -> (Verdict, String) {
        if !runs.is_empty() {
            attach_baseline(&mut e, &runs.iter().collect::<Vec<_>>());
        }
        let g = gates(&e).remove(0);
        (g.verdict, g.reason.unwrap_or_default())
    }

    #[test]
    fn a_run_is_held_to_the_median_and_to_the_tasks_most_runs_pass() {
        let wrong_from = |n: usize| on_sparkplug(&run_file("s", "S", 30, &(n..30).collect::<Vec<_>>()));
        let mut good = wrong_from(21);
        attach_baseline(&mut good, &baseline().iter().collect::<Vec<_>>());
        let g = gates(&good).remove(0);
        assert_eq!((g.verdict, g.value.as_str()), (Verdict::Pass, "21 / 30 passed · baseline 21, 22, 20 (median 21) · lost 0, gained 0, p = 1.0000"));
        assert_eq!(judge(wrong_from(19), &baseline()).0, Verdict::Pass, "two below the median");
        assert_eq!(judge(wrong_from(18), &baseline()), (Verdict::Fail, "18 < 21 − 2".into()));
        // Other tasks than the baseline's: as many lost as gained is parity, all on one side is not.
        let other = |wrong: &[usize]| on_sparkplug(&run_file("s", "S", 30, wrong));
        assert_eq!(judge(other(&(0..9).collect::<Vec<_>>()), &baseline()).0, Verdict::Pass, "9 lost, 9 gained");
        let low = [9, 10, 8].map(|n| envelope_of_run_file(&run_file("vllm", &format!("T{n}"), 30, &(n..30).collect::<Vec<_>>())));
        let (verdict, reason) = judge(other(&(0..8).chain(17..30).collect::<Vec<_>>()), &low);
        assert_eq!((verdict, reason.as_str()), (Verdict::Pass, ""), "8 lost, 8 gained");
        let (verdict, reason) = judge(other(&(0..1).chain(16..30).collect::<Vec<_>>()), &low);
        assert_eq!((verdict, reason.as_str()), (Verdict::Pass, ""), "1 lost, 7 gained: p = 0.07");
        let (verdict, reason) = judge(other(&(16..30).collect::<Vec<_>>()), &low);
        assert_eq!((verdict, reason.as_str()), (Verdict::Fail, "p = 0.0156 < 0.05"), "0 lost, 7 gained: not the same model");
    }

    #[test]
    fn g_q2_is_judged_on_its_protocol_and_on_three_whole_baseline_runs() {
        let good = || run_file("s", "S", 30, &[]);
        let base = || [1, 2, 3].map(|n| run_file("vllm", &format!("T{n}"), 30, &[]));
        let judge_runs = |e: Value, runs: &[Value]| judge(e, &runs.iter().map(envelope_of_run_file).collect::<Vec<_>>());
        assert_eq!(judge_runs(on_sparkplug(&good()), &base()).0, Verdict::Pass);
        type Change = fn(&mut Value);
        let candidate: [(Change, Verdict, &str); 7] = [
            (|r| r["results"][3]["error"] = json!("HTTP 500"), Verdict::Fail, "1 request(s) failed"),
            (|r| r["results"][3]["finish_reason"] = json!("abort"), Verdict::Fail, "1 request(s) failed"),
            (|r| r["meta"]["params"]["max_tokens"] = json!(16384), Verdict::NotJudged, "max_tokens 16384, not 4096"),
            (|r| r["meta"]["params"]["temperature"] = json!(0.6), Verdict::NotJudged, "temperature 0.6, not 0"),
            (|r| r["meta"]["params"]["concurrency"] = json!(8), Verdict::NotJudged, "concurrency 8, not 1"),
            (|r| r["meta"]["params"]["extra_body"] = json!({"stop": ["x"]}), Verdict::NotJudged, "--extra-body changes the requests"),
            (|r| drop(r["results"].as_array_mut().unwrap().pop()), Verdict::NotJudged, "29 task(s), not 30"),
        ];
        for (change, want, reason) in candidate {
            let mut r = good();
            change(&mut r);
            let (verdict, why) = judge_runs(on_sparkplug(&r), &base());
            assert!(verdict == want && why.contains(reason), "{reason}: {verdict:?} {why}");
        }
        let mut aborted = good();
        aborted["results"][3]["finish_reason"] = json!("abort");
        let e = on_sparkplug(&aborted);
        assert_eq!((count(&e, "n"), count(&e, "passed"), count(&e, "errors")), (30, 29, 1), "whatever the verifier made of half an answer");
        let one_baseline_run: [(Change, &str); 6] = [
            (|r| r["results"][3]["error"] = json!("HTTP 500"), "baseline run 2: 1 request(s) failed, which is not a wrong answer"),
            (|r| r["results"][3]["finish_reason"] = json!("abort"), "baseline run 2: 1 request(s) failed, which is not a wrong answer"),
            (|r| r["meta"]["suite_fingerprint"] = json!("other"), "baseline run 2: not this run's tasks"),
            (|r| r["results"][0]["task_id"] = json!("other"), "baseline run 2: not this run's tasks"),
            (|r| r["meta"]["params"]["max_tokens"] = json!(16), "baseline run 2: max_tokens 16, not 4096"),
            (|r| r["meta"]["started_at"] = json!("T1"), "a baseline run is given twice"),
        ];
        for (change, reason) in one_baseline_run {
            let mut runs = base();
            change(&mut runs[1]);
            let (verdict, why) = judge_runs(on_sparkplug(&good()), &runs);
            assert!(verdict == Verdict::NotJudged && why.contains(reason), "{reason}: {verdict:?} {why}");
        }
        assert!(judge_runs(on_sparkplug(&good()), &base()[..2]).1.contains("2 baseline run(s), not 3"));
        assert!(judge(on_sparkplug(&good()), &[]).1.contains("no baseline runs"));
        assert!(judge_runs(envelope_of_run_file(&good()), &base()).1.contains("does not say which server answered"));
        let ours = [1, 2, 3].map(|n| on_sparkplug(&run_file("s", &format!("T{n}"), 30, &[])));
        assert!(judge(on_sparkplug(&good()), &ours).1.contains("a sparkplug server is not the baseline"));
        // A baseline that passes nothing would let everything pass.
        let broken = [1, 2, 3].map(|n| run_file("vllm", &format!("T{n}"), 30, &(2..30).collect::<Vec<_>>()));
        assert_eq!(judge_runs(on_sparkplug(&run_file("s", "S", 30, &(0..30).collect::<Vec<_>>())), &broken).1, "the baseline's median of 2 leaves no floor");
    }
}

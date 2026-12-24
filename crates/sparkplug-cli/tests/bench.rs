//! `sparkplug bench` end to end (API_AND_CLI.md §4): every suite that runs without a device, on
//! the tiny fixture through the reference backend and over HTTP against the stub server; the
//! reports; `--compare`; and what a gate and `--gate` exit with.
mod common;

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use common::stub::{Fault, Options, Stub};
use common::{bin, code, fixture, run, s, stderr, stdout, turn, Server};
use serde_json::Value;

/// The prompt of G-D1 and G-D2, the baseline's at c1.
const C1: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/bench/baseline_c1.txt");

/// A small engine: the suites measure the harness here, not the model.
const SMALL: [&str; 4] = ["--max-context", "1024", "--checkpoint-budget", "64MiB"];

fn bench(artifact: &Path, suite: &str, extra: &[&str]) -> std::process::Output {
    let mut args = vec!["bench", s(artifact), "--suite", suite];
    args.extend_from_slice(&SMALL);
    args.extend_from_slice(extra);
    run(&args)
}

fn bench_url(url: &str, suite: &str, extra: &[&str]) -> std::process::Output {
    let mut args = vec!["bench", "--url", url, "--suite", suite];
    args.extend_from_slice(extra);
    run(&args)
}

fn json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn gate<'a>(report: &'a Value, id: &str) -> &'a Value {
    report["gates"].as_array().unwrap().iter().find(|g| g["id"] == id).unwrap_or_else(|| panic!("no gate {id} in {}", report["gates"]))
}

#[test]
fn bench_decode_reports_mode_mean_a_and_event_gaps() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let (report, md, trace) = (dir.path().join("bench.json"), dir.path().join("bench.md"), dir.path().join("bench.jsonl"));
    let o = run(&[
        "bench",
        s(&f.artifact),
        "--suite",
        "decode",
        "--mtp-k",
        "0",
        "--max-tokens",
        "6",
        "--warm-passes",
        "2",
        "--report",
        s(&report),
        "--report-md",
        s(&md),
        "--trace-out",
        s(&trace),
    ]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let out = stdout(&o);
    for needle in ["mode lossless_k0", "backend reference", "mean_a", "itl_p99_ms", "gap_p50_ms", "gap_p95_ms", "gap_p99_ms", "gap_max_ms", "not judged"] {
        assert!(out.contains(needle), "missing {needle:?} in\n{out}");
    }
    let r = json(&report);
    assert_eq!(r["suite"], "decode");
    assert_eq!(r["mode"], "lossless_k0");
    assert_eq!(r["k"], 0);
    let passes = r["passes"].as_array().unwrap();
    assert_eq!(passes.len(), 3, "one cold and two warm passes");
    assert_eq!(passes[0]["kind"], "cold");
    assert_eq!(passes[1]["kind"], "warm");
    for p in passes {
        assert_eq!(p["mode"], "lossless_k0");
        assert_eq!(p["mean_a"], 1.0);
        assert_eq!(p["completion_tokens"], 6);
        for k in ["p50", "p95", "p99", "max"] {
            assert!(p["event_gap_us"][k].is_u64(), "{p}");
        }
        assert_eq!(p["event_gap_us"]["count"], 5);
    }
    assert!(passes[1]["cached_tokens"].as_u64().unwrap() > 0 || passes[1]["prompt_tokens"].as_u64().unwrap() < 64);
    assert!(std::fs::read_to_string(&trace).unwrap().lines().filter(|l| l.contains("\"type\":\"request\"")).count() == 3);

    // The envelope: what makes two reports comparable, or visibly not.
    assert_eq!(r["schema"], "sparkplug.bench/1");
    assert_eq!((r["target"]["kind"].as_str(), r["residency"].as_str()), (Some("local"), Some("host")));
    assert!(r["backend"].as_str().unwrap().starts_with("reference"));
    assert_eq!(r["artifact"]["uuid"].as_str().unwrap().len(), 32);
    assert_eq!((r["artifact"]["arch"].as_str(), r["artifact"]["path"].as_str()), (Some("tiny_fixture"), Some(s(&f.artifact))));
    assert!(r["sparkplug"]["git_sha"].is_string() && r["sparkplug"]["version"] == "0.1.0" && r["started"].as_str().unwrap().ends_with('Z'));
    assert_eq!(
        (r["config"]["max_tokens"].as_u64(), r["config"]["warm_passes"].as_u64(), r["config"]["engine"]["backend"].as_str()),
        (Some(6), Some(2), Some("auto"))
    );
    assert_eq!(r["prompt_source"], "builtin");
    // The gate this run is the protocol of, measured and not judged on the CPU oracle.
    let g = gate(&r, "G-D0");
    assert_eq!((g["verdict"].as_str(), g["suite"].as_str(), r["verdict"].as_str()), (Some("not_judged"), Some("decode"), Some("not_judged")));
    assert!(g["why"].as_str().unwrap().contains("reference backend"));
    assert!(g["criteria"][0]["value"].as_f64().unwrap() > 0.0 && g["criteria"][0]["limit"] == 60.0 && g["criteria"][0]["held"].is_null());
    assert!(r["metrics"]["decode.warm.decode_tok_s"].as_f64().unwrap() > 0.0);
    // The start this process made, stage by stage.
    let timeline = &r["cold_start"]["timeline"];
    assert_eq!(timeline["stages"].as_object().unwrap().len(), 8);
    assert!(timeline["total_s"].as_f64().unwrap() > 0.0 && timeline["budget"].as_array().unwrap().len() == 7);

    let md = std::fs::read_to_string(&md).unwrap();
    for needle in [
        "# sparkplug bench — suite `decode`",
        "| backend | reference (CPU FP32) · residency host |",
        "## Gates",
        "G-D0 — exact decode",
        "## Suite `decode`",
        "| pass | kind | mode |",
    ] {
        assert!(md.contains(needle), "missing {needle:?} in\n{md}");
    }

    // The gates are judged only on the CUDA backend.
    let o = run(&["bench", s(&f.artifact), "--suite", "decode", "--mtp-k", "0", "--max-tokens", "2", "--warm-passes", "1", "--gate"]);
    assert_eq!(code(&o), 4, "{}", stderr(&o));
    assert!(stderr(&o).contains("judged on the CUDA backend only") && stderr(&o).contains("gate G-D0"), "{}", stderr(&o));
}

#[test]
fn bench_compare_prints_deltas_and_names_what_differs() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let (first, second) = (dir.path().join("first.json"), dir.path().join("second.json"));
    let o = bench(&f.artifact, "decode", &["--max-tokens", "6", "--passes", "1", "--report", s(&first)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let o = bench(&f.artifact, "decode", &["--max-tokens", "4", "--passes", "1", "--report", s(&second), "--compare", s(&first)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains(&format!("against {}\n", s(&first))), "{out}");
    assert!(!out.contains("NOT COMPARABLE"), "the same suite in the same mode: {out}");
    assert!(out.contains("differs: config.max_tokens: 6 → 4") && out.contains("decode.warm.decode_tok_s"), "{out}");
    let r = json(&second);
    assert_eq!(r["compare"]["comparable"], true);
    assert_eq!(r["compare"]["against"].as_str(), Some(s(&first)));
    let d = &r["compare"]["deltas"]["decode.warm.decode_tok_s"];
    assert!((d["now"].as_f64().unwrap() - d["saved"].as_f64().unwrap() - d["delta"].as_f64().unwrap()).abs() < 1e-9, "{d}");
    // The next report may take the place of the one it is held against.
    let o = bench(&f.artifact, "decode", &["--max-tokens", "5", "--passes", "1", "--report", s(&second), "--compare", s(&second)]);
    assert!(code(&o) == 0 && stdout(&o).contains("differs: config.max_tokens: 4 → 5"), "{}\n{}", stdout(&o), stderr(&o));
    assert_eq!(json(&second)["config"]["max_tokens"], 5);
    // Another suite is another measurement.
    let o = bench(&f.artifact, "prefill", &["--prefill-tokens", "64", "--passes", "1", "--compare", s(&first)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stdout(&o).contains("NOT COMPARABLE") && stdout(&o).contains("differs: suite: decode → prefill"), "{}", stdout(&o));
    // A saved report that is not there, or not one.
    assert_eq!(code(&bench(&f.artifact, "decode", &["--max-tokens", "2", "--passes", "1", "--compare", s(&dir.path().join("missing.json"))])), 6);
    let junk = dir.path().join("junk.json");
    std::fs::write(&junk, "not json").unwrap();
    assert_eq!(code(&bench(&f.artifact, "decode", &["--max-tokens", "2", "--passes", "1", "--compare", s(&junk)])), 2);
}

#[test]
fn bench_prefill_times_never_seen_prompts_of_exact_length() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("prefill.json");
    let o = bench(&f.artifact, "prefill", &["--prefill-tokens", "64,200,5960", "--passes", "2", "--report", s(&report)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("suite prefill") && out.contains("ttft_median_ms") && out.contains("probe 5960 skipped"), "{out}");
    let r = json(&report);
    let probes = r["probes"].as_array().unwrap();
    assert_eq!(probes.len(), 3);
    for (p, tokens) in probes.iter().zip([64u64, 200]) {
        let runs = p["runs"].as_array().unwrap();
        assert_eq!(runs.len(), 2);
        for run in runs {
            assert_eq!(run["prompt_tokens"], tokens, "exact by construction");
            assert_eq!(run["cached_tokens"], 0, "no two prompts share a prefix the cache could restore");
            assert!(run["ttft_s"].as_f64().unwrap() > 0.0 && run["engine_prefill_s"].as_f64().unwrap() > 0.0);
        }
        assert!(p["ttft_s"]["min"].as_f64().unwrap() <= p["ttft_s"]["median"].as_f64().unwrap());
        assert!(r["metrics"][format!("prefill.{tokens}.tok_s_at_median")].as_f64().unwrap() > 0.0);
    }
    // 5,960 tokens do not fit a context of 1,024: the probe is skipped and its gate left open.
    assert!(probes[2]["skipped"].as_str().unwrap().contains("do not fit the context of 1024"));
    assert_eq!(gate(&r, "G-P1")["verdict"], "not_judged");
    assert_eq!(code(&bench(&f.artifact, "prefill", &["--prefill-tokens", "5960", "--gate"])), 4, "the reference backend is named before the skipped probe");
    // Probes without a gate: nothing was judged, and --gate does not call that a pass.
    let o = bench(&f.artifact, "prefill", &["--prefill-tokens", "64", "--passes", "1", "--gate"]);
    assert_eq!(code(&o), 8, "{}", stderr(&o));
    assert!(stderr(&o).contains("no gate applies to what was run, so none was judged"), "{}", stderr(&o));
}

#[test]
fn bench_cold_start_times_spawned_servers_stage_by_stage() {
    // Its own copy of the artifact: the cold-disk start evicts the file from the page cache.
    let dir = tempfile::tempdir().unwrap();
    let artifact = dir.path().join("cold.splug");
    std::fs::copy(&fixture().artifact, &artifact).unwrap();
    let report = dir.path().join("cold.json");
    let o = bench(&artifact, "cold-start", &["--passes", "2", "--max-concurrency", "2", "--report", s(&report)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let out = stdout(&o);
    for needle in [
        "suite cold-start",
        "exec → first 200 from /healthz",
        "median startup state",
        "median startup map+register",
        "cold disk (after posix_fadvise(DONTNEED)",
        "gate G-C3",
    ] {
        assert!(out.contains(needle), "missing {needle:?} in\n{out}");
    }
    let r = json(&report);
    let runs = r["runs"].as_array().unwrap();
    assert_eq!(runs.iter().map(|x| x["kind"].as_str().unwrap()).collect::<Vec<_>>(), ["prime", "page-cache", "page-cache", "cold-disk"]);
    for x in runs {
        assert_eq!((x["exit_code"].as_i64(), x["killed"].as_bool()), (Some(0), Some(false)), "SIGTERM drains and exits 0: {x}");
        assert_eq!(x["timeline"]["stages"].as_object().unwrap().len(), 8, "{x}");
        // The child's own clock stops at ready; ours when /healthz has answered.
        assert!(x["ready_s"].as_f64().unwrap() > 0.0 && x["total_s"].as_f64().unwrap() >= x["listening_s"].as_f64().unwrap());
        assert_eq!(x["residency"], "host");
        assert!(x["weights_bytes"].as_u64().unwrap() > 0);
    }
    assert_eq!(r["all_stopped_cleanly"], true);
    assert_eq!((r["summary"]["starts"].as_u64(), r["mode"].as_str(), r["k"].is_null()), (Some(2), Some("none"), true));
    assert!(r["summary"]["total_s"]["median"].as_f64().unwrap() > 0.0);
    assert!(r["summary"]["stages"]["state"]["median"].as_f64().unwrap() > 0.0);
    assert!(r["metrics"]["cold-start.total_median_s"].as_f64().unwrap() > 0.0 && r["metrics"]["cold-start.cold_disk.total_s"].as_f64().unwrap() > 0.0);
    let argv: Vec<&str> = r["serve_argv"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
    assert!(argv.starts_with(&["serve", s(&artifact), "--host", "127.0.0.1", "--port", "0", "--max-concurrency", "2"]), "{argv:?}");
    let g = gate(&r, "G-C3");
    assert_eq!(g["verdict"], "not_judged");
    assert!(g["criteria"][0]["what"].as_str().unwrap().contains("median of 2") && g["criteria"][0]["limit"] == 3.0);

    // --no-cold-disk leaves the page cache alone; --serve-arg is handed to the child as it is.
    let warm = dir.path().join("warm.json");
    let o = bench(&artifact, "cold-start", &["--passes", "1", "--no-cold-disk", "--serve-arg=--warmup", "--report", s(&warm)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let w = json(&warm);
    assert_eq!(w["runs"].as_array().unwrap().len(), 2);
    assert!(w["cold_disk"].is_null() && w["cold_disk_dropped"].is_null());
    assert_eq!(w["serve_argv"].as_array().unwrap().last().unwrap(), "--warmup");
    assert!(w["summary"]["stages"]["warmup"]["median"].as_f64().unwrap() > 0.0);
    let o = bench(&artifact, "cold-start", &["--passes", "1", "--no-cold-disk", "--serve-arg=--no-such-flag"]);
    assert_eq!(code(&o), 2, "the child's usage error is ours: {}", stderr(&o));
    // A server that cannot start hands its exit code on: a device tier asked of the CPU oracle is 4.
    let o = bench(&artifact, "cold-start", &["--passes", "1", "--no-cold-disk", "--residency", "registered"]);
    assert_eq!(code(&o), 4, "{}", stderr(&o));
    assert!(stderr(&o).contains("the server exited with Some(4) before it was ready"), "{}", stderr(&o));
    assert_eq!(code(&bench_url("http://127.0.0.1:1", "cold-start", &[])), 2, "cold-start starts the server itself");
}

/// M3 item 9: the synthetic soak on the reference backend at `--max-concurrency 8`.
#[test]
fn bench_soak_at_max_concurrency_8_keeps_every_invariant_on_the_reference_backend() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let (report, md) = (dir.path().join("soak.json"), dir.path().join("soak.md"));
    // What happens in a given time depends on the machine: a soak in which something has not come up yet is repeated, longer.
    let mut soaks = ["6", "30", "120"].iter().map(|seconds| {
        let o = bench(&f.artifact, "soak", &["--duration", seconds, "--max-concurrency", "8", "--report", s(&report), "--report-md", s(&md)]);
        assert_eq!(code(&o), 0, "{}\n{}", stdout(&o), stderr(&o));
        json(&report)
    });
    let r = soaks.find(|r| r["engine"]["cached_tokens"] != 0).expect("turns extend a conversation the prefix cache holds");
    assert_eq!((r["errors"].as_u64(), r["invariant_violations"].as_u64()), (Some(0), Some(0)), "{}\n{}", r["error_lines"], r["violation_lines"]);
    assert!(r["invariant_checks"].as_u64().unwrap() > 500, "{}", r["invariant_checks"]);
    assert_eq!(
        (r["clients"].as_u64(), r["max_concurrency"].as_u64(), r["slots"].as_u64(), r["queue_capacity"].as_u64()),
        (Some(10), Some(8), Some(8), Some(8))
    );
    // Every scenario ran and ended the way it should.
    let n = |kind: &str, outcome: &str| r["scenarios"][kind][outcome].as_u64().unwrap_or_else(|| panic!("scenario {kind} in {}", r["scenarios"]));
    for kind in ["short", "long", "sampled", "turn", "stop"] {
        assert!(n(kind, "completed") > 0, "{kind}: {}", r["scenarios"]);
    }
    assert!(n("cancel", "cancelled") > 0 && n("cancel", "completed") == 0, "a cancelled request ends cancelled");
    assert!(n("drop", "cancelled") > 0, "a dropped handle is a client that went away");
    assert!(n("burst", "completed") > 0 && n("burst", "rejected") > 0, "a burst past the queue is refused in part: {}", r["scenarios"]["burst"]);
    assert!(r["scenarios"].as_object().unwrap().values().all(|k| k["failed"] == 0));
    // The engine's own account, at rest.
    let e = &r["engine"];
    let c = |k: &str| e[k].as_u64().unwrap();
    assert_eq!(c("submitted"), c("completed") + c("cancelled") + c("failed") + c("rejected_queue_full"), "{e}");
    assert!(c("max_active") <= 8 && c("max_active") >= 2 && c("failed") == 0 && c("cancelled") > 0 && c("rejected_queue_full") > 0, "{e}");
    assert!(c("cached_tokens") > 0, "{e}");
    assert!(r["drain_s"].as_f64().unwrap() < 10.0);
    // Six windows; memory held against the plan.
    let windows = r["windows"].as_array().unwrap();
    assert_eq!(windows.len(), 6);
    assert!(windows.iter().all(|w| w["failed"] == 0) && windows.iter().any(|w| w["tok_s"].as_f64().unwrap() > 0.0));
    let memory = |k: &str| r["memory"][k].as_i64().unwrap_or_else(|| panic!("{k} in {}", r["memory"]));
    assert!(memory("state_plan_bytes") >= 64 << 20 && memory("samples") > 10);
    // The reference backend's state is the process's own memory: what it did not hold of the plan at
    // the first request it may still gain, and nothing on top but the slack.
    assert_eq!(memory("growth_limit_bytes"), (memory("state_plan_bytes") - memory("rss_anon_first_bytes")).max(0) + memory("slack_bytes"));
    assert!((0..=memory("growth_limit_bytes")).contains(&memory("rss_anon_peak_growth_bytes")), "{}", r["memory"]);
    assert!(r["memory"]["available_change_bytes"].is_i64() && r["memory"]["available_second_half_change_bytes"].is_i64(), "{}", r["memory"]);
    assert_eq!((r["mode"].as_str(), r["k"].as_u64()), (Some("mixed"), Some(2)), "it drafts, and an answer of two tokens leaves no room for a draft");
    // G-S1 is a 30-minute soak on the device: measured here, not judged.
    let g = gate(&r, "G-S1");
    assert_eq!(g["verdict"], "not_judged");
    assert_eq!(g["criteria"].as_array().unwrap().len(), 6);
    assert!(g["why"].as_str().unwrap().contains("reference backend"));
    let md = std::fs::read_to_string(&md).unwrap();
    assert!(md.contains("## Suite `soak`") && md.contains("| scenario | completed |") && md.contains("G-S1 — 30-minute soak"), "{md}");
    assert_eq!(code(&bench(&f.artifact, "soak", &["--duration", "0"])), 2);
}

/// Without `--mtp-k 0` a bench speculates (K = 2 is the default): the mode says so and the gate is
/// the K = 2 one.
#[test]
fn bench_decode_speculates_by_default() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("k2.json");
    let o = bench(&f.artifact, "decode", &["--max-tokens", "6", "--warm-passes", "1", "--report", s(&report)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("mode speculative · k 2") && out.contains("gate G-D1"), "{out}");
    let r = json(&report);
    assert_eq!((r["mode"].as_str(), r["k"].as_u64()), (Some("speculative"), Some(2)));
    assert_eq!(gate(&r, "G-D1")["verdict"], "not_judged");
    assert!(r["mtp"]["drafted"][0].as_u64().unwrap() > 0, "{}", r["mtp"]);
    // The fixture's router has two routes a row, and the default pruning keeps six at least: both, in every step.
    assert_eq!(r["mean_active_k"], 2.0);
    // Without telemetry nothing is counted, and nothing is made up.
    let silent = dir.path().join("silent.json");
    let o = bench(&f.artifact, "decode", &["--max-tokens", "6", "--warm-passes", "1", "--no-telemetry", "--report", s(&silent)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(json(&silent)["mean_active_k"].is_null());
}

/// `--cpu-affinity` takes CPUs from the threads of the run. The report says what was asked for, and of the
/// host how many it has, not how many were left.
#[cfg(target_os = "linux")]
#[test]
fn bench_names_the_cpus_of_the_host_whatever_it_ran_on() {
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("pinned.json");
    let one = sparkplug_core::cpu_affinity::allowed().unwrap().iter().last().unwrap().to_string();
    let o = bench(&fixture().artifact, "decode", &["--max-tokens", "4", "--warm-passes", "1", "--cpu-affinity", &one, "--report", s(&report)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let r = json(&report);
    assert_eq!(r["config"]["engine"]["cpu_affinity"], one);
    assert_eq!(r["host"]["cpus"], std::thread::available_parallelism().unwrap().get());
}

/// `bench` with K as its axis: `--k 0,1,2,auto`.
fn bench_over_k(axis: &str, args: &[&str]) -> std::process::Output {
    run(&[&["bench", "--k", axis], args].concat())
}

#[test]
fn bench_decode_over_k_measures_each_on_an_engine_of_its_own() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let (report, trace) = (dir.path().join("k.json"), dir.path().join("k.jsonl"));
    let mut args = vec![s(&f.artifact), "--suite", "decode", "--max-tokens", "8", "--passes", "1", "--gate"];
    args.extend(SMALL);
    let mut with_reports = args.clone();
    with_reports.extend(["--report", s(&report), "--trace-out", s(&trace)]);
    let o = bench_over_k("0,1,2", &with_reports);
    assert_eq!(code(&o), 4, "{}\n{}", stdout(&o), stderr(&o));
    // One gate is open, the one of the K its users get, and not that of K = 0 as well.
    assert!(stderr(&o).contains("gate G-D1") && !stderr(&o).contains("gate G-D0"), "{}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("suite decode over K, warm tok/s incl. TTFT: K = 0: ") && out.contains(" · K = 2: "), "{out}");
    let r = json(&report);
    assert_eq!((r["config"]["k"].to_string(), r["config"]["engine"]["mtp_k"].as_u64()), ("[0,1,2]".into(), Some(2)));
    let suites = r["suites"].as_object().unwrap();
    assert_eq!(suites.keys().map(String::as_str).collect::<Vec<_>>(), ["decode-k0", "decode-k1", "decode-k2"]);
    for (k, x) in suites.values().enumerate() {
        assert_eq!(x["k"], k, "{}", x["headline"]);
        assert_eq!(x["mode"], if k == 0 { "lossless_k0" } else { "speculative" });
        // The furthest draft of each engine's own steps; a step near the end of an answer makes fewer.
        let drafted = |p: usize| x["mtp"]["drafted"][p].as_u64().unwrap() > 0;
        assert_eq!((drafted(0), drafted(1)), (k > 0, k > 1), "{}", x["mtp"]);
        assert!(r["metrics"][format!("decode-k{k}.warm.tok_s_incl_ttft")].as_f64().unwrap() > 0.0, "{}", r["metrics"]);
    }
    assert_eq!((r["k"].is_null(), r["mode"].as_str()), (true, Some("mixed")), "there is no one K to name at the top");
    assert_eq!(std::fs::read_to_string(&trace).unwrap().lines().filter(|l| l.contains("\"type\":\"request\"")).count(), 2, "the first engine's");

    // The engine's own choice, up to the command's `--mtp-k` and not to the K of the section before.
    let o = bench_over_k("0,auto", &with_reports);
    assert_eq!(code(&o), 4, "{}\n{}", stdout(&o), stderr(&o));
    let r = json(&report);
    let auto = &r["suites"]["decode-kauto"];
    assert_eq!((auto["k"].as_str(), r["suites"]["decode-k0"]["k"].as_u64()), (Some("auto"), Some(0)), "{}", r["suites"]);
    assert!(auto["mtp"]["drafted"][0].as_u64().unwrap() > 0, "{}", auto["mtp"]);
    assert!(stderr(&o).contains("gate G-D1") && !stderr(&o).contains("gate G-D0"), "{}", stderr(&o));

    // What no engine here would run is refused before one is opened.
    let mut none = args.clone();
    none.extend(["--mtp-k", "0"]);
    let o = bench_over_k("0,auto", &none);
    assert!(code(&o) == 2 && stderr(&o).contains("leaves the engine nothing to choose") && stdout(&o).is_empty(), "{}\n{}", stdout(&o), stderr(&o));
    for (axis, suite, says) in [
        ("2,3", "decode", "`3` is not one of 0 to 2, or auto"),
        ("2,2", "all", "2 is there twice"),
        ("0,2", "soak", "it goes with --suite decode or all, not soak"),
    ] {
        args[2] = suite;
        let o = bench_over_k(axis, &args);
        assert!(code(&o) == 2 && stderr(&o).contains(says) && stdout(&o).is_empty(), "{axis} {suite}: {}\n{}", stdout(&o), stderr(&o));
    }
}

#[test]
fn bench_over_http_asks_a_server_for_every_k() {
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("k.json");
    // The real server, whose own K is 2: each request got the K it named, by the server's own counters.
    let srv = Server::start(&["--k-policy", "fixed"]);
    let ask = |axis: &str| bench_over_k(axis, &["--url", &srv.addr, "--suite", "decode", "--max-tokens", "8", "--passes", "1", "--report", s(&report)]);
    let o = ask("0,1,2");
    assert_eq!(code(&o), 0, "{}\n{}", stdout(&o), stderr(&o));
    let r = json(&report);
    for k in 0..3 {
        let x = &r["suites"][format!("decode-k{k}")];
        assert_eq!((x["k"].as_u64(), x["mode"].as_str()), (Some(k), Some(if k == 0 { "lossless_k0" } else { "speculative" })), "{}", x["mtp"]);
    }
    let o = ask("auto");
    assert!(code(&o) == 2 && stderr(&o).contains("a request that names none runs at K = 2"), "{}", stderr(&o));
    // One whose engine chooses its K: the gate is judged on that, and the report calls it `auto`.
    let choosing = Stub::start(Options { mtp_k: None, ..Options::default() });
    let o = bench_over_k("0,2,auto", &["--url", &choosing.url, "--suite", "decode", "--prompt-file", C1, "--gate", "--report", s(&report)]);
    assert_eq!(code(&o), 0, "{}\n{}", stdout(&o), stderr(&o));
    assert!(stdout(&o).contains("gate G-D1 (decode at c1 ≥ 110 tok/s incl. TTFT, K = auto, temperature 0): PASS"), "{}", stdout(&o));
    assert!(stderr(&o).contains("1 gate(s) judged, all passed"), "{}", stderr(&o));
    let r = json(&report);
    assert_eq!((r["suites"]["decode-kauto"]["k"].as_str(), r["config"]["k"].to_string()), (Some("auto"), "[0,2,\"auto\"]".into()));
}

/// `--suite exactness` (G-X1): K = 2 against K = 0, token for token, on prompts from a file.
#[test]
fn bench_exactness_compares_k2_with_k0_token_for_token() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let (report, prompts) = (dir.path().join("x.json"), dir.path().join("prompts.txt"));
    std::fs::write(&prompts, "The quick brown fox\n\nOnce upon a time there was\nOne two three four five six\n").unwrap();
    let o = bench(&f.artifact, "exactness", &["--max-tokens", "24", "--prompt-file", s(&prompts), "--report", s(&report)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("suite exactness") && out.contains("K = 2 against K = 0") && out.contains("3 of 3 prompts identical"), "{out}");
    let r = json(&report);
    assert_eq!(r["suite"], "exactness");
    assert_eq!((r["differing_prompts"].as_u64(), r["tokens_compared"].as_u64(), r["k"].as_u64()), (Some(0), Some(72), Some(2)));
    assert_eq!(r["prompts"].as_array().unwrap().len(), 3);
    assert!(r["prompts"].as_array().unwrap().iter().all(|p| p["identical"] == true && p["tokens"] == 24), "{}", r["prompts"]);
    assert!(r["host_load"]["before"][0].is_number() && r["host_load"]["after"][2].is_number(), "{}", r["host_load"]);
    // The gate's heads, whatever `--no-head-screen` says of them: every token comes from the LM head in full,
    // every draft through the draft head's screen. Without the second, G-X1 tests a drafter no user runs.
    let screens = |r: &Value| (r["screens"]["lm_head"].as_bool(), r["screens"]["draft_head"].as_bool());
    assert_eq!((screens(&r), r["full_head"].as_bool()), ((Some(false), Some(true)), Some(true)), "{}", r["screens"]);
    assert!(out.contains("temperature 0 · LM head in full, draft head screened · 3 prompts × 24 tokens"), "{out}");
    let heads = |flag: &str| {
        let o = bench(&f.artifact, "exactness", &[flag, "--max-tokens", "4", "--prompt", "One two three", "--report", s(&report)]);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        screens(&json(&report))
    };
    assert_eq!(heads("--no-head-screen"), (Some(false), Some(true)));
    assert_eq!(heads("--no-draft-screen"), (Some(false), Some(false)), "this one is the user's to turn off");
    // Three prompts on the reference backend are not the gate's protocol: reported, not judged.
    let g = gate(&r, "G-X1");
    assert_eq!(g["verdict"], "not_judged");
    // It compares two runs of one engine: there is nothing to compare over HTTP.
    assert_eq!(code(&bench_url("http://127.0.0.1:1", "exactness", &[])), 2);
}

#[test]
fn bench_all_runs_every_suite_into_one_report() {
    let dir = tempfile::tempdir().unwrap();
    let artifact = dir.path().join("all.splug");
    std::fs::copy(&fixture().artifact, &artifact).unwrap();
    let (report, md, trace) = (dir.path().join("all.json"), dir.path().join("all.md"), dir.path().join("all.jsonl"));
    let flags = ["--mtp-k", "0", "--passes", "1", "--max-tokens", "4", "--prefill-tokens", "64", "--duration", "2", "--max-concurrency", "2", "--no-cold-disk"];
    let mut with_reports = flags.to_vec();
    with_reports.extend(["--prompt", "Tell me about rivers."]);
    with_reports.extend(["--report", s(&report), "--report-md", s(&md), "--trace-out", s(&trace), "--gate"]);
    let o = bench(&artifact, "all", &with_reports);
    // Nothing failed; on the reference backend nothing is judged either.
    assert_eq!(code(&o), 4, "{}\n{}", stdout(&o), stderr(&o));
    let out = stdout(&o);
    for suite in [
        "suite decode",
        "temperature 0.6",
        "suite prefill",
        "suite cold-start",
        "suite exactness",
        "suite soak",
        "suite all ran decode (temperature 0 and 0.6), prefill, cold-start, exactness, soak",
    ] {
        assert!(out.contains(suite), "missing {suite:?} in\n{out}");
    }
    let r = json(&report);
    assert_eq!(r["suite"], "all");
    assert_eq!(
        r["suites"].as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>(),
        ["cold-start", "decode", "decode-t0.6", "exactness", "prefill", "soak"]
    );
    assert!(r.get("passes").is_none(), "with several suites nothing sits at the top level");
    let mode = |suite: &str| (r["suites"][suite]["mode"].as_str().unwrap(), r["suites"][suite]["k"].as_u64());
    assert_eq!((mode("decode"), mode("cold-start"), mode("exactness")), (("lossless_k0", Some(0)), ("none", None), ("speculative", Some(2))));
    assert_eq!((r["mode"].as_str(), r["k"].is_null()), (Some("mixed"), true), "exactness speculates whatever --mtp-k says");
    // Its gate has its own prompts and its own heads, whatever the other suites were given.
    let x = &r["suites"]["exactness"];
    assert_eq!((x["screens"]["lm_head"].as_bool(), x["screens"]["draft_head"].as_bool()), (Some(false), Some(true)), "{}", x["screens"]);
    assert_eq!((x["prompt_source"].as_str(), x["prompts"].as_array().unwrap().len(), x["full_head"].as_bool()), (Some("builtin"), 32, Some(true)));
    assert_eq!((x["differing_prompts"].as_u64(), r["suites"]["decode"]["prompt_source"].as_str()), (Some(0), Some("flag")));
    assert_eq!(r["config"]["engine"]["no_head_screen"], false, "the other suites ran as asked");
    assert_eq!(r["suites"]["decode-t0.6"]["temperature"].as_f64().map(|t| (t * 10.0).round()), Some(6.0));
    assert_eq!(r["suites"]["soak"]["errors"], 0);
    assert_eq!(r["suites"]["soak"]["invariant_violations"], 0);
    let ids: Vec<&str> = r["gates"].as_array().unwrap().iter().map(|g| g["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["G-D0", "G-C3", "G-X1", "G-S1"], "decode at 0.6 and a 64-token probe carry no gate at K = 0");
    assert_eq!(r["verdict"], "not_judged");
    for key in ["decode.warm.decode_tok_s", "decode-t0.6.warm.decode_tok_s", "prefill.64.ttft_median_s", "cold-start.total_median_s", "soak.requests"] {
        assert!(r["metrics"][key].is_number(), "{key} in {}", r["metrics"]);
    }
    // The script that fills docs/PERF_LEDGER.md finds its way in this report: a row for every suite.
    let ledger = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/prod_bench/ledger.py");
    let o = std::process::Command::new("python3").args(["-IB", ledger, "show", s(&report)]).output().expect("python3 runs");
    let rows = stdout(&o);
    let methods: Vec<&str> = rows.lines().filter_map(|row| row.split(" | ").nth(3)).collect();
    let suites: Vec<&str> = methods.iter().filter_map(|m| m.split(',').next()).collect();
    assert_eq!(suites, ["bench cold-start", "bench decode", "bench decode", "bench exactness", "bench prefill", "bench soak"], "{rows}{}", stderr(&o));
    assert!(methods[3].contains("LM head in full, draft head screened"), "{}", methods[3]);
    // Each engine's start is timed from where it began, not from the start of the process.
    let ready = |suite: &str| r["suites"][suite]["cold_start"]["ready_s"].as_f64().unwrap();
    assert!(ready("decode-t0.6") < ready("decode") + 0.5, "{} then {}", ready("decode"), ready("decode-t0.6"));
    // The trace is the first decode suite's: one cold and one warm request.
    assert_eq!(std::fs::read_to_string(&trace).unwrap().lines().filter(|l| l.contains("\"type\":\"request\"")).count(), 2);
    let md = std::fs::read_to_string(&md).unwrap();
    for needle in ["# sparkplug bench — suite `all`", "## Suite `decode-t0.6`", "## Suite `cold-start`", "## Suite `soak`", "| gates | not_judged |"] {
        assert!(md.contains(needle), "missing {needle:?} in\n{md}");
    }
}

#[test]
fn bench_over_http_measures_any_openai_compatible_server() {
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("url.json");
    let stub = Stub::start(Options { api_key: Some("sekrit-key"), ..Options::default() });
    // The key comes from the environment and stays out of the report.
    let o = bin()
        .args(["bench", "--url", &format!("{}/v1", stub.url), "--suite", "decode", "--prompt-file", C1, "--gate", "--report", s(&report)])
        .env("SPARKPLUG_API_KEY", "sekrit-key")
        .output()
        .unwrap();
    assert_eq!(code(&o), 0, "{}\n{}", stdout(&o), stderr(&o));
    assert!(stderr(&o).contains("1 gate(s) judged, all passed"), "{}", stderr(&o));
    assert!(stdout(&o).contains("gate G-D1 (decode at c1 ≥ 110 tok/s incl. TTFT, K = 2, temperature 0): PASS"), "{}", stdout(&o));
    let text = std::fs::read_to_string(&report).unwrap();
    assert!(!text.contains("sekrit-key"));
    let r = json(&report);
    assert_eq!(
        (r["target"]["kind"].as_str(), r["target"]["url"].as_str(), r["target"]["model"].as_str()),
        (Some("url"), Some(stub.url.as_str()), Some("stub-model"))
    );
    assert_eq!(r["target"]["git_sha"], "0a1b2c3d4e5f", "the server's commit; `sparkplug.git_sha` is the client's");
    assert_eq!(
        (r["mode"].as_str(), r["k"].as_u64(), r["verdict"].as_str(), r["residency"].as_str()),
        (Some("speculative"), Some(2), Some("pass"), Some("device"))
    );
    assert_eq!(r["artifact"]["uuid"], "00112233445566778899aabbccddeeff");
    assert_eq!(r["passes"].as_array().unwrap().len(), 6);
    assert_eq!((r["prompt_blake3_16"].as_str(), r["prompt_source"].as_str()), (Some("c1ee811437de8471"), Some(format!("file:{C1}").as_str())));
    assert_eq!(code(&bench_url(&stub.url, "decode", &["--passes", "1"])), 2, "no key: the server's 401 is a usage error");

    // Every suite a client can run, in one report; a short soak leaves G-S1 open, which --gate does not let pass.
    let open = Stub::start(Options::default());
    // As fast on another prompt, which is not the gate's.
    let o = bench_url(&open.url, "decode", &["--gate"]);
    assert_eq!(code(&o), 8, "{}\n{}", stdout(&o), stderr(&o));
    assert!(stderr(&o).contains("not established by this run") && stderr(&o).contains("baseline_c1.txt"), "{}", stderr(&o));
    let all = dir.path().join("all.json");
    let flags = ["--prompt-file", C1, "--prefill-tokens", "5960", "--duration", "1", "--max-concurrency", "4", "--report", s(&all), "--gate"];
    let o = bench_url(&open.url, "all", &flags);
    assert_eq!(code(&o), 8, "{}\n{}", stdout(&o), stderr(&o));
    assert!(stdout(&o).contains("suite all ran decode (temperature 0 and 0.6), prefill, soak;"), "{}", stdout(&o));
    assert!(stdout(&o).contains("cold-start and exactness need the artifact"), "{}", stdout(&o));
    assert!(stderr(&o).contains("not established by this run") && stderr(&o).contains("gate G-S1"), "{}", stderr(&o));
    let r = json(&all);
    assert_eq!(
        r["suites"].as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>(),
        ["decode", "decode-t0.6", "prefill", "soak"],
        "no cold start of someone else's server"
    );
    let verdicts: Vec<(&str, &str)> = r["gates"].as_array().unwrap().iter().map(|g| (g["id"].as_str().unwrap(), g["verdict"].as_str().unwrap())).collect();
    assert_eq!(verdicts, [("G-D1", "pass"), ("G-D2", "pass"), ("G-P1", "pass"), ("G-S1", "not_judged")]);
    assert_eq!(r["suites"]["soak"]["invariant_violations"], 0, "{}", r["suites"]["soak"]["violation_lines"]);
    // What comes up in a second depends on the machine: a soak that has not got as far is repeated, longer.
    for seconds in ["8", "60"] {
        if open.disconnects() == 0 {
            bench_url(&open.url, "soak", &["--duration", seconds, "--max-concurrency", "4"]);
        }
    }
    assert!(open.disconnects() > 0, "the soak hung up on streams");

    // A server that answers the same request two ways fails the soak, however short.
    let unstable = Stub::start(Options { fault: Fault::Unstable, ..Options::default() });
    let mut soaks = ["1", "8", "60"].iter().map(|seconds| bench_url(&unstable.url, "soak", &["--duration", seconds, "--max-concurrency", "4", "--gate"]));
    let o = soaks.find(|o| stdout(o).contains("violation: ")).expect("the same request comes twice");
    assert_eq!(code(&o), 8, "{}\n{}", stdout(&o), stderr(&o));
    assert!(stderr(&o).contains("gate G-S1") && stderr(&o).contains("FAIL (invariant violations"), "{}", stderr(&o));
    assert!(stdout(&o).contains("violation: ") && stdout(&o).contains("the same request answered differently"), "{}", stdout(&o));
    // The device suites measure a device, not a server.
    assert_eq!(code(&bench_url(&open.url, "kernels", &[])), 2);
    assert_eq!(code(&bench_url(&open.url, "residency", &[])), 2);
}

/// Nobody has to ask for the gates to be told that one has failed: a script that looks at the exit code alone took a
/// FAIL for a success. The gates of `cold-start`, `kernels`, `parity` and `residency` are judged on the device only: that
/// one of theirs ends the command in the same way is a unit test of the crate.
#[test]
fn a_failed_gate_ends_the_command_with_8_whether_it_was_asked_for_or_not() {
    let dir = tempfile::tempdir().unwrap();
    let failed = |o: &std::process::Output, report: &Path, suite: &str, id: &str| {
        assert_eq!(code(o), 8, "--suite {suite}: {}\n{}", stdout(o), stderr(o));
        assert!(stderr(o).lines().any(|l| l.contains(&format!("gate {id} (")) && l.contains("FAIL (")), "--suite {suite}: {}", stderr(o));
        assert!(stdout(o).contains(&format!("gate {id} (")), "--suite {suite}: {}", stdout(o));
        let r = json(report);
        assert_eq!((r["verdict"].as_str(), gate(&r, id)["verdict"].as_str()), (Some("fail"), Some("fail")), "--suite {suite}");
    };
    // 256 tokens in 2.6 s, where 110 a second are asked for; 5,960 tokens of a prompt in 1.9 s instead of 1.703.
    let slow = Options { token_delay: Duration::from_millis(10), ..Options::default() };
    let late = Options { prompt_token_delay: Duration::from_micros(320), ..Options::default() };
    let unstable = Options { fault: Fault::Unstable, ..Options::default() };
    let prefill = ["--prefill-tokens", "5960", "--prompt-file", C1];
    let soak = ["--duration", "1", "--max-concurrency", "4"];
    let runs = [
        ("decode", "G-D1", slow, &prefill[2..]),
        ("prefill", "G-P1", late.clone(), &[&prefill[..2], &["--passes", "1"]].concat()),
        ("soak", "G-S1", unstable.clone(), &soak),
        ("all", "G-P1", late, &[&prefill[..], &soak].concat()),
        ("all", "G-S1", unstable, &[&prefill[..], &soak].concat()),
    ];
    // Side by side: the stub waits most of the time, and one that is held up is only slower.
    std::thread::scope(|scope| {
        for (i, (suite, id, options, flags)) in runs.into_iter().enumerate() {
            let (failed, report) = (&failed, dir.path().join(format!("{i}.json")));
            scope.spawn(move || {
                let stub = Stub::start(options);
                failed(&bench_url(&stub.url, suite, &[flags, &["--report", s(&report)]].concat()), &report, suite, id);
            });
        }
    });
    // The model changes while the two runs of a prompt are compared.
    let (artifact, report) = (dir.path().join("turning.splug"), dir.path().join("exactness.json"));
    std::fs::copy(&fixture().artifact, &artifact).unwrap();
    let mut c = bin();
    c.args(["bench", s(&artifact), "--backend", "reference", "--max-context", "1024", "--suite", "exactness", "--max-tokens", "64", "--report", s(&report)]);
    let mut running = c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    while running.try_wait().unwrap().is_none() {
        turn(&artifact);
        std::thread::sleep(Duration::from_millis(20));
    }
    failed(&running.wait_with_output().unwrap(), &report, "exactness", "G-X1");
}

/// The mode is the one the engine ran, as in every other suite: a router that prunes more is not `speculative`.
#[test]
fn bench_exactness_is_tagged_with_the_mode_that_ran() {
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("mode.json");
    for (flags, mode) in [(&[][..], "speculative"), (&["--router-min-k", "1", "--router-cum-mass", "0.1"], "lossy")] {
        let common = ["--max-tokens", "4", "--prompt", "One two three", "--report", s(&report)];
        let o = bench(&fixture().artifact, "exactness", &[&common[..], flags].concat());
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        assert_eq!(json(&report)["mode"], mode, "{flags:?}");
    }
}

/// Against the real `serve`, whose `/metrics` the stub only imitates: the report says what ran.
#[test]
fn bench_over_http_records_the_k_a_sparkplug_server_drafted_at() {
    let dir = tempfile::tempdir().unwrap();
    let measure = |serve: &[&str]| {
        let report = dir.path().join("real.json");
        let srv = Server::start(serve);
        let o = bench_url(&srv.addr, "decode", &["--max-tokens", "8", "--passes", "1", "--report", s(&report), "--gate"]);
        assert_eq!(code(&o), 4, "the reference backend is measured and not judged: {}\n{}", stdout(&o), stderr(&o));
        json(&report)
    };
    let two = measure(&["--k-policy", "fixed"]);
    assert_eq!((two["k"].as_u64(), two["mode"].as_str(), two["artifact"]["arch"].as_str()), (Some(2), Some("speculative"), Some("tiny_fixture")));
    assert!(two["mtp"]["steps"].as_u64().unwrap() > 0 && two["mtp"]["drafted"][1].as_u64().unwrap() > 0, "{}", two["mtp"]);
    // Where the engine picks K, as `serve` lets it unless told otherwise, the counters say what became of it.
    let auto = measure(&[]);
    assert_eq!(auto["k"], "auto");
    assert!(auto["mtp"]["steps"].as_u64().unwrap() > 0 && auto["mtp"]["drafted"][0].as_u64().unwrap() > 0, "{}", auto["mtp"]);
    let zero = measure(&["--mtp-k", "0"]);
    assert_eq!((zero["k"].as_u64(), zero["mode"].as_str(), zero["mtp"]["drafted"].to_string()), (Some(0), Some("lossless_k0"), "[0,0]".into()));
    // Without telemetry its counters stand still: that is not K = 0, and what it says of K is all there is.
    let silent = |policy: &str| {
        let r = measure(&["--no-telemetry", "--k-policy", policy]);
        assert!(r.get("mtp").is_none(), "{}", r["mtp"]);
        r["k"].clone()
    };
    assert_eq!((silent("fixed"), silent("auto")), (2.into(), "auto".into()));
}

/// The real server on its reference backend: what the suite reads of `/metrics` is there under these names, and adds up.
#[test]
fn bench_smoothness_reads_what_a_sparkplug_server_says_of_its_streams() {
    let dir = tempfile::tempdir().unwrap();
    let files = ["r.json", "r.md"].map(|name| dir.path().join(name));
    let mut serve = bin();
    serve.args(["serve", s(&fixture().artifact), "--port", "0", "--max-context", "4096", "--checkpoint-budget", "64MiB", "--max-concurrency", "3"]);
    let srv = Server::try_start(serve).unwrap_or_else(|(code, log)| panic!("serve exited with {code:?} before listening:\n{log}"));
    let measure =
        |more: &[&str]| bench_url(&srv.addr, "smoothness", &[&["--streams", "1,2", "--report", s(&files[0]), "--report-md", s(&files[1])], more].concat());
    let o = measure(&[]);
    assert_eq!(code(&o), 0, "{}\n{}", stdout(&o), stderr(&o));
    let r = json(&files[0]);
    assert_eq!((r["suite"].as_str(), r["config"]["streams"].to_string(), r["seed"].as_u64()), (Some("smoothness"), "[1,2]".into(), Some(42)));
    for stage in r["stages"].as_array().unwrap() {
        let requests = ["new", "turn", "edited"].map(|kind| stage["cache"][kind]["requests"].as_u64().unwrap());
        assert_eq!(requests, [8, 6, 4]);
        assert!(stage["cache"]["turn"]["cached_tokens"].as_u64().unwrap() > 0, "{}", stage["cache"]);
        let (visitors, told) = (stage["visitors"].as_array().unwrap(), &stage["server"]);
        assert!(told["written_s"].as_f64().unwrap() > 0.0 && told["tokens_per_piece"].as_f64().unwrap() >= 1.0, "{told}");
        let causes: Vec<&String> = told["lost_s"].as_object().unwrap().keys().collect();
        assert_eq!(causes, ["client", "graph", "other_steps", "prompt", "restore_ram", "restore_ssd", "slot", "slow_step", "unknown"]);
        // Every token of a visitor is cached, read for some reason, or its last. A stream whose answer ended adds its own prompt.
        let of = |key: &str| visitors.iter().map(|v| v[key].as_u64().unwrap()).sum::<u64>();
        let read: f64 = told["read_tokens"].as_object().unwrap().values().map(|n| n.as_f64().unwrap()).sum();
        assert_eq!(told["read_tokens"].as_object().unwrap().len(), 7);
        assert!(read >= (of("prompt_tokens") - of("cached_tokens") - visitors.len() as u64) as f64, "{told}\n{visitors:?}");
        // What was edited has the same beginning as the one before it, and then another text.
        assert!(told["read_tokens"]["differs"].as_f64().unwrap() > 0.0, "{told}");
    }
    let markdown = std::fs::read_to_string(&files[1]).unwrap();
    for table in [
        "Pauses between two pieces of text",
        "Time that the streams lost",
        "Prompts that came meanwhile",
        "Time to the first text",
        "Prompt tokens that were read",
    ] {
        assert!(markdown.contains(table) && stdout(&o).contains(table), "{table}\n{markdown}");
    }
    // Held against itself, and there is no gate to pass.
    let o = measure(&["--compare", s(&files[0]), "--seeds", "7", "--gate"]);
    assert!(code(&o) == 8 && stderr(&o).contains("no gate applies"), "{}\n{}", stdout(&o), stderr(&o));
    let compared = &json(&files[0])["compare"];
    assert!(
        compared["comparable"] == true
            && compared["deltas"]["smoothness.c2.pause_p99_ms"].is_object()
            && compared["deltas"]["smoothness.c2.lost_pct"].is_object()
    );
    // More streams than it decodes at once, and a target that is no server.
    let o = bench_url(&srv.addr, "smoothness", &["--streams", "1,3"]);
    assert!(code(&o) == 2 && stderr(&o).contains("--max-concurrency 4"), "{}", stderr(&o));
    let o = bench(&fixture().artifact, "smoothness", &[]);
    assert!(code(&o) == 2 && stderr(&o).contains("it needs --url"), "{}", stderr(&o));
}

/// A mistyped `--report` would else be found when the soak is over, and its results with it.
#[test]
fn bench_says_what_is_wrong_with_its_files_before_it_measures() {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name).to_str().unwrap().to_string();
    let (old, other, new, nowhere) = (at("old.json"), at("other.json"), at("new.json"), at("no/such.json"));
    std::fs::write(&old, "{\"suite\": \"decode\"}").unwrap();
    std::fs::write(&other, "{}").unwrap();
    let stub = Stub::start(Options::default());
    for (flags, exit, says) in [
        (["--report", &nowhere, "--report-md", &new], 6, format!("sparkplug: --report {nowhere}: No such file or directory")),
        (["--report", &new, "--report-md", s(dir.path())], 6, format!("sparkplug: --report-md {}: Is a directory", s(dir.path()))),
        (["--report", &new, "--report-md", &new], 2, format!("sparkplug: --report-md {new}: this is also --report, and would overwrite it")),
        (["--report", &old, "--compare", &nowhere], 6, format!("sparkplug: --compare {nowhere}: No such file or directory")),
        (["--report", &old, "--compare", &other], 2, format!("sparkplug: --compare {other}: not a bench report: it names no suite")),
        (["--report", &old, "--temperature", "nan"], 2, "the temperature is a finite number, 0 or more".into()),
        (["--report", &old, "--duration", "0"], 2, "invalid value '0' for '--duration <SECS>'".into()),
    ] {
        // Neither the server that would answer is asked, nor the artifact looked for that is not there.
        for o in [bench_url(&stub.url, "all", &flags), bench(Path::new("/no/such.splug"), "all", &flags)] {
            assert!(code(&o) == exit && stderr(&o).contains(&says) && stdout(&o).is_empty(), "{flags:?}: {}\n{}", stdout(&o), stderr(&o));
        }
    }
    assert_eq!((stub.completions(), std::fs::read_to_string(&old).unwrap().as_str()), (0, "{\"suite\": \"decode\"}"));
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2, "and none is made");
}

/// The exit code is that of the suite that failed. What was measured before it is in the reports, which say that the
/// run is not whole.
#[test]
fn bench_keeps_what_was_measured_before_a_suite_failed() {
    let dir = tempfile::tempdir().unwrap();
    let (report, md) = (dir.path().join("all.json"), dir.path().join("all.md"));
    let small = ["--max-tokens", "4", "--passes", "1", "--prefill-tokens", "64", "--report", s(&report), "--report-md", s(&md)];
    let suites = |r: &Value| r["suites"].as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    // `serve` has no such flag, which only cold-start finds out.
    let flags = [&small[..], &["--no-cold-disk", "--serve-arg=--no-such-flag", "--gate"]].concat();
    let o = bench(&fixture().artifact, "all", &flags);
    assert_eq!(code(&o), 2, "{}\n{}", stdout(&o), stderr(&o));
    let err = stderr(&o);
    assert!(err.contains("sparkplug: cold-start: the server exited with Some(2) before it was ready: "), "{err}");
    assert!(err.contains(&format!("\nmeasured before that, and in {} and {}: decode, decode-t0.6, prefill\n", s(&report), s(&md))), "{err}");
    let r = json(&report);
    assert_eq!((suites(&r), r["verdict"].as_str()), (["decode", "decode-t0.6", "prefill"].map(String::from).to_vec(), Some("not_judged")));
    assert!(r["metrics"]["prefill.64.ttft_median_s"].is_number(), "{}", r["metrics"]);
    assert_eq!(r["incomplete"]["exit_code"], 2);
    assert!(r["incomplete"]["why"].as_str().unwrap().starts_with("cold-start: the server exited with Some(2)"), "{}", r["incomplete"]);
    let text = std::fs::read_to_string(&md).unwrap();
    assert!(text.contains("\n| incomplete | cold-start: the server exited with Some(2)") && text.contains("## Suite `prefill`"), "{text}");
    // Nothing was measured: the reports that are there stay.
    let o = bench(Path::new("/no/such.splug"), "all", &flags);
    assert!(code(&o) == 6 && !stderr(&o).contains("measured before that"), "{}", stderr(&o));
    assert_eq!((json(&report), std::fs::read_to_string(&md).unwrap()), (r.clone(), text));

    // One suite over several K: a server that answers the cold and the warm pass of the first, and then no more.
    let over_k = |extra: &[&str]| {
        let stub = Stub::start(Options { fault: Fault::BrokenAfter(2), ..Options::default() });
        let o = bench_over_k("0,1,2", &[&["--url", &stub.url, "--suite", "decode"], &small[..], extra].concat());
        assert!(stderr(&o).contains("sparkplug: K = 1: bench pass 0: "), "{}", stderr(&o));
        (code(&o) as i64, stderr(&o), json(&report))
    };
    // What such a run is held against stays.
    let (exit, err, kept) = over_k(&["--compare", s(&report)]);
    assert_eq!(kept, r, "{err}");
    assert!(err.contains(&format!("\n--report {}: this is also --compare, and a run that ended early does not replace it\n", s(&report))), "{err}");
    let (again, err, r) = over_k(&[]);
    assert_eq!((again, r["incomplete"]["exit_code"].as_i64(), suites(&r)), (exit, Some(exit), vec!["decode-k0".to_string()]), "{err}");
}

/// What an engine takes is held against the machine before any of it is taken, in every suite that opens one here.
#[test]
fn bench_opens_no_engine_that_the_machine_has_no_memory_for() {
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("r.json");
    let (artifact, beyond) = (&fixture().artifact, ["--ram-tier", "1000000GiB", "--report", s(&report)]);
    let refused = |o: std::process::Output, at: &str| {
        let says = format!("\nsparkplug: {at}not enough memory for an engine: 1000000.");
        assert!(code(&o) == 5 && format!("\n{}", stderr(&o)).contains(&says), "exit {}: {}", code(&o), stderr(&o));
        assert!(stderr(&o).contains("ram tier 1000000.00 GiB") && stderr(&o).contains(" GiB; this machine is too small for it, "), "{}", stderr(&o));
        assert!(stdout(&o).is_empty() && !report.exists(), "{}", stdout(&o));
    };
    for suite in ["decode", "prefill", "exactness", "soak"] {
        refused(bench(artifact, suite, &beyond), "");
    }
    refused(bench(artifact, "all", &beyond), "decode: ");
    refused(bench(artifact, "decode", &[&beyond[..], &["--k", "0,1"]].concat()), "K = 0: ");
}

/// A full disk shows when something is written to it. It costs the run its exit code, and of the rest nothing.
#[test]
fn bench_loses_no_more_than_what_there_was_no_room_for() {
    let dir = tempfile::tempdir().unwrap();
    let (report, md) = (dir.path().join("r.json"), dir.path().join("r.md"));
    let full = "No space left on device (os error 28)";
    let artifact = &fixture().artifact;
    let short = ["--max-tokens", "4", "--passes", "1", "--prefill-tokens", "64", "--prompt", "One two", "--duration", "1"];
    // The trace, of every suite that writes one.
    for suite in ["decode", "prefill", "exactness", "soak"] {
        let o = bench(artifact, suite, &[&short[..], &["--trace-out", "/dev/full", "--report", s(&report)]].concat());
        assert!(code(&o) == 6 && stderr(&o).ends_with(&format!("sparkplug: --trace-out: {full}\n")), "{suite}: {}\n{}", stdout(&o), stderr(&o));
        let r = json(&report);
        assert!(r["suite"] == suite && r.get("incomplete").is_none() && !r["metrics"].as_object().unwrap().is_empty(), "{r}");
        std::fs::remove_file(&report).unwrap();
    }
    // One report of two. The verdict of the gates is said too, and has the exit code.
    let o = bench(artifact, "decode", &[&short[..], &["--report", "/dev/full", "--report-md", s(&md), "--gate"]].concat());
    let err = stderr(&o);
    assert!(code(&o) == 4 && err.contains("judged on the CUDA backend only") && err.ends_with(&format!("\n--report /dev/full: {full}\n")), "{err}");
    assert!(std::fs::read_to_string(&md).unwrap().contains("## Suite `decode`"));
    // The text: with a report the run goes on, and without one nobody would see what it measures.
    for flags in [&["--report", s(&report)][..], &[]] {
        let stdout = std::fs::OpenOptions::new().write(true).open("/dev/full").unwrap();
        let o = bin().args(["bench", s(artifact), "--suite", "decode"]).args(SMALL).args(short).args(flags).stdout(stdout).output().unwrap();
        assert!(code(&o) == 6 && stderr(&o).ends_with(&format!("sparkplug: stdout: {full}\n")), "{flags:?}: {}", stderr(&o));
    }
    assert_eq!(json(&report)["passes"].as_array().unwrap().len(), 2);
}

#[test]
fn bench_refuses_what_it_cannot_run() {
    let f = fixture();
    assert_eq!(code(&run(&["bench", "--suite", "decode"])), 2, "an artifact or --url");
    assert_eq!(code(&run(&["bench", s(&f.artifact), "--suite", "frobnicate"])), 2);
    assert_eq!(code(&run(&["bench", s(&f.artifact), "--suite", "decode", "--prompt", "x", "--prompt-file", "y"])), 2);
    assert_eq!(code(&run(&["bench", s(&f.artifact), "--suite", "decode", "--max-concurrency", "17"])), 2);
    let o = run(&["bench", s(&f.artifact), "--suite", "decode", "--ref-dir", "/tmp/none"]);
    assert_eq!(code(&o), 1, "{}", stderr(&o));
    assert!(stderr(&o).contains("model parity against reference logits is owed"), "{}", stderr(&o));
    assert_eq!(code(&run(&["bench", s(&f.artifact), "--suite", "decode", "--prompt-file", "/tmp/sparkplug-no-such-prompt"])), 6);
    assert_eq!(code(&run(&["bench", s(&f.dir.path().join("missing.splug")), "--suite", "soak", "--duration", "1"])), 6);
    if !cfg!(feature = "cuda") {
        for suite in ["kernels", "parity", "residency"] {
            let o = run(&["bench", s(&f.artifact), "--suite", suite]);
            assert_eq!(code(&o), 4, "{suite}: {}", stderr(&o));
            assert!(stderr(&o).contains("measures the CUDA backend"), "{}", stderr(&o));
        }
    }
    // A prompt from a file is named in the report by its source and its fingerprint.
    let dir = tempfile::tempdir().unwrap();
    let (prompt, report) = (dir.path().join("prompt.txt"), dir.path().join("r.json"));
    std::fs::write(&prompt, "Tell me about rivers.").unwrap();
    let o = bench(&f.artifact, "decode", &["--prompt-file", s(&prompt), "--max-tokens", "2", "--passes", "1", "--report", s(&report)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let r = json(&report);
    assert_eq!(r["prompt_source"].as_str(), Some(format!("file:{}", s(&prompt)).as_str()));
    assert_eq!(r["prompt_blake3_16"].as_str().unwrap().len(), 16);
}

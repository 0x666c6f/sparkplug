//! `bench --suite cold-start` (API_AND_CLI.md §4, gate G-C3): spawns `sparkplug serve` on the
//! artifact, measures `exec` → the first 200 from `/healthz`, reads the per-stage timeline back
//! from the child's `/metrics`, and stops it with SIGTERM — once to put the artifact in the page
//! cache the way the loader leaves it, then N timed starts (five by default), then one start
//! after `posix_fadvise(DONTNEED)` for the cold-disk figure, which is reported and not gated.
//!
//! The child is this binary, with the engine flags of this command and `serve`'s defaults for
//! everything else; `--serve-arg` passes one more argument through.
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use clap::{CommandFactory, ValueEnum};
use serde_json::{json, Value};
use sparkplug_core::ids::RecipeId;

use super::http::Endpoint;
use super::report::{Cmp, Criterion, Gate, Section, Table, TargetInfo};
use super::{min_median_max, off_default, target, DEFAULT_CHECKPOINT_BUDGET, DEFAULT_CONCURRENCY};
use crate::cli::{BenchArgs, Cli, EngineArgs};
use crate::fail::{Fail, Result, IO, UNCLASSIFIED, USAGE};
use crate::startup::{Startup, STAGES, TOTAL_BUDGET_S};

/// G-C3 is the median of this many starts.
const GATE_RUNS: usize = 5;
/// A start that has not answered by then has failed (a cold disk reads 54 GB in seconds, not minutes).
const START_DEADLINE: Duration = Duration::from_secs(600);
/// A drain with nothing active is immediate; past this the child is killed and the run says so.
const STOP_DEADLINE: Duration = Duration::from_secs(30);

/// What `runs` starts of this command's server did that G-C3 does not.
fn off_protocol(a: &BenchArgs, runs: usize) -> Vec<String> {
    let served = [
        ("--max-concurrency", a.max_concurrency != DEFAULT_CONCURRENCY),
        ("--checkpoint-budget", a.checkpoint_budget != DEFAULT_CHECKPOINT_BUDGET),
        ("--serve-arg", !a.serve_args.is_empty()),
    ];
    let few = (runs < GATE_RUNS).then(|| format!("the gate is the median of {GATE_RUNS} starts; this run made {runs}"));
    few.into_iter().chain(off_default(&a.engine, &[], &served)).collect()
}

/// The engine flags of this command as `serve` takes them.
fn engine_argv(e: &EngineArgs) -> Vec<String> {
    let name = |v: &dyn Fn() -> Option<clap::builder::PossibleValue>| v().map(|p| p.get_name().to_string()).unwrap_or_default();
    let mut v = vec![
        "--backend".into(),
        name(&|| e.backend.to_possible_value()),
        "--profile".into(),
        e.runtime_profile.name().into(),
        "--max-context".into(),
        e.max_context.to_string(),
        "--mtp-k".into(),
        e.mtp_k.to_string(),
        "--residency".into(),
        e.residency.name().into(),
        "--mlock".into(),
        name(&|| e.mlock.to_possible_value()),
        "--router-min-k".into(),
        e.router_min_k.to_string(),
        "--router-cum-mass".into(),
        e.router_cum_mass.to_string(),
        "--precapture".into(),
        name(&|| e.precapture.to_possible_value()),
        "--head-audit".into(),
        e.head_audit.to_string(),
        "--step-batch".into(),
        e.step_batch.to_string(),
        "--mtp-full-batch".into(),
        e.mtp_full_batch.to_string(),
        "--cpu-affinity".into(),
        e.cpu_affinity.to_string(),
        "--ram-tier".into(),
        e.ram_tier.to_string(),
        "--vision-max-pixels".into(),
        e.vision.vision_max_pixels.to_string(),
        "--vision-cache-budget".into(),
        e.vision.vision_cache_budget.to_string(),
        "--vision-max-new-pictures".into(),
        e.vision.vision_max_new_pictures.to_string(),
        "--vision-request-budget".into(),
        e.vision.vision_request_budget.to_string(),
    ];
    if let Some(dir) = &e.ssd_cache.dir {
        v.extend(["--ssd-cache".into(), dir.display().to_string(), "--ssd-cache-budget".into(), e.ssd_cache.budget.to_string()]);
    }
    v.extend(e.drafts.argv());
    if !e.prefill_fp8.is_empty() {
        v.extend(["--prefill-fp8".into(), e.prefill_fp8.to_string()]);
    }
    if !e.router_unpruned_blocks.is_empty() {
        v.extend(["--router-unpruned-blocks".into(), e.router_unpruned_blocks.iter().map(u16::to_string).collect::<Vec<_>>().join(",")]);
    }
    for (on, flag) in [
        (e.serial_start, "--serial-start"),
        (e.expert_ring, "--expert-ring"),
        (e.on_demand_kv, "--on-demand-kv"),
        (e.vision.vision, "--vision"),
        (e.vision.vision_cache_next_use, "--vision-cache-next-use"),
        (e.vision.vision_repetition_penalty, "--vision-repetition-penalty"),
        (e.no_router_pruning, "--no-router-pruning"),
        (e.packed_scales, "--packed-scales"),
        (e.no_w2_columns, "--no-w2-columns"),
        (e.no_head_screen, "--no-head-screen"),
        (e.no_draft_screen, "--no-draft-screen"),
        (e.no_dual_stream, "--no-dual-stream"),
        (e.mtp_reuse_selection, "--mtp-reuse-selection"),
        (e.no_telemetry, "--no-telemetry"),
    ] {
        if on {
            v.push(flag.into());
        }
    }
    v
}

/// The variables that `serve` reads its flags from. The child gets none of them: it runs with what its command line says,
/// which is what the report lists, whatever else is set in the shell that measures.
fn variables_of_serve() -> Vec<OsString> {
    let cli = Cli::command();
    let serve = cli.find_subcommand("serve").expect("a command of this binary");
    serve.get_arguments().filter_map(|flag| flag.get_env().map(OsString::from)).collect()
}

/// The command line of the child, after the program name.
fn serve_argv(a: &BenchArgs, artifact: &Path) -> Vec<String> {
    let mut v = vec!["serve".to_string(), artifact.display().to_string(), "--host".into(), "127.0.0.1".into(), "--port".into(), "0".into()];
    v.extend(["--max-concurrency".into(), a.max_concurrency.to_string(), "--checkpoint-budget".into(), a.checkpoint_budget.to_string()]);
    v.extend(engine_argv(&a.engine));
    v.extend(a.serve_args.iter().cloned());
    v
}

/// One start of the server, from `exec` to its exit.
#[derive(Debug, Clone, Default)]
struct Start {
    kind: &'static str,
    /// `exec` → the first 200 from `/healthz`: what G-C3 measures.
    total_s: f64,
    /// `exec` → the child's `listening on` line.
    listening_s: f64,
    /// The child's own timeline, from its `/metrics`.
    startup: Option<Startup>,
    residency: Option<String>,
    /// `(resolved, requested)` of the child's `sparkplug_runtime_profile` series.
    runtime_profile: Option<(String, String)>,
    weights_bytes: Option<u64>,
    pmd_mapped_bytes: Option<u64>,
    /// SIGTERM → exit.
    stop_s: f64,
    exit_code: Option<i32>,
    /// The child ignored SIGTERM for [`STOP_DEADLINE`] and was killed.
    killed: bool,
}

fn terminate(child: &Child) {
    // SAFETY: `kill` takes a pid and a signal number and touches no memory; the pid is our own
    // child's, which has not been waited for, so it cannot have been reused.
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
    }
}

/// Kills the child if the measurement is abandoned half-way, a start past its deadline included.
struct Reap(Child);

impl Drop for Reap {
    fn drop(&mut self) {
        if matches!(self.0.try_wait(), Ok(None)) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

/// The residency label of the largest `sparkplug_weights_bytes` series, and the bytes of all of them.
fn weights(metrics: &str) -> (Option<String>, Option<u64>) {
    let series: Vec<(String, u64)> = metrics
        .lines()
        .filter_map(|l| {
            let (label, value) = l.strip_prefix("sparkplug_weights_bytes{residency=\"")?.split_once("\"} ")?;
            Some((label.to_string(), value.trim().parse::<f64>().ok()? as u64))
        })
        .collect();
    let total: u64 = series.iter().map(|s| s.1).sum();
    (series.iter().max_by_key(|s| s.1).map(|s| s.0.clone()), (!series.is_empty()).then_some(total))
}

/// `(resolved, requested)`: the labels of the `sparkplug_runtime_profile` series whose value is 1 (ADR-011).
fn runtime_profile(metrics: &str) -> Option<(String, String)> {
    metrics.lines().find_map(|l| {
        let (resolved, rest) = l.strip_prefix("sparkplug_runtime_profile{runtime_profile=\"")?.split_once("\",requested=\"")?;
        let (requested, value) = rest.split_once("\"} ")?;
        (value.trim() == "1").then(|| (resolved.to_string(), requested.to_string()))
    })
}

/// What came of waiting for the child's `listening on` line.
enum Listening {
    /// When it came, and the address in it.
    On(Instant, String),
    /// The child closed its stderr without it: it has exited, or is about to.
    Gone,
    /// The child still runs and has not said it.
    NotYet,
}

/// The last lines the child wrote, for a message.
fn last_lines(tail: &[String]) -> String {
    if tail.is_empty() {
        "it wrote nothing".into()
    } else {
        tail[tail.len().saturating_sub(6)..].join(" | ")
    }
}

/// One start, given `deadline` to answer.
fn start_once(exe: &Path, argv: &[String], kind: &'static str, deadline: Duration) -> Result<Start> {
    let mut cmd = Command::new(exe);
    cmd.args(argv).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    for variable in variables_of_serve() {
        cmd.env_remove(variable);
    }
    // A suite before this one may have opened an engine under `--cpu-affinity`. A server that somebody else
    // starts has all CPUs to begin with, whatever it does with them.
    crate::cpu_affinity::give_back();
    let t0 = Instant::now();
    let child = cmd.spawn().map_err(|e| Fail::new(IO, format!("cannot start {}: {e}", exe.display())))?;
    let mut child = Reap(child);
    let stderr = child.0.stderr.take().expect("a piped stderr");
    let (tx, rx) = mpsc::channel::<(Instant, String)>();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(|l| l.ok()) {
            if tx.send((Instant::now(), line)).is_err() {
                break;
            }
        }
    });
    let mut tail: Vec<String> = vec![];
    // Waiting for a child that is still at work would last as long as it does; `Reap` ends it.
    let late = |tail: &[String]| {
        Fail::new(UNCLASSIFIED, format!("the server was not listening after {} s and was killed: {}", deadline.as_secs_f64(), last_lines(tail)))
    };
    // The child closed its stderr: it exits by the deadline or is as late as one that never spoke.
    let gone = |tail: &[String], child: &mut Child| loop {
        match child.try_wait() {
            Ok(None) if t0.elapsed() < deadline => std::thread::sleep(Duration::from_millis(2)),
            Ok(None) => return late(tail),
            exited => {
                let code = exited.ok().flatten().and_then(|s| s.code());
                // A start that fails keeps the child's exit code: 3, 4, 5 and 6 mean here what they mean there.
                let exit = code.filter(|c| (1..=9).contains(c)).map_or(UNCLASSIFIED, |c| c as u8);
                return Fail::new(exit, format!("the server exited with {code:?} before it was ready: {}", last_lines(tail)));
            }
        }
    };
    let wait_listening = |rx: &Receiver<(Instant, String)>, tail: &mut Vec<String>| -> Listening {
        loop {
            match rx.recv_timeout(deadline.saturating_sub(t0.elapsed())) {
                Ok((at, line)) => {
                    if let Some(addr) = line.strip_prefix("listening on ") {
                        return Listening::On(at, addr.trim().to_string());
                    }
                    tail.push(line);
                }
                Err(RecvTimeoutError::Timeout) => return Listening::NotYet,
                Err(RecvTimeoutError::Disconnected) => return Listening::Gone,
            }
        }
    };
    let (at, addr) = match wait_listening(&rx, &mut tail) {
        Listening::On(at, addr) => (at, addr),
        Listening::Gone => return Err(gone(&tail, &mut child.0)),
        Listening::NotYet => return Err(late(&tail)),
    };
    let ep = Endpoint::parse(&addr, None).map_err(|e| Fail::new(UNCLASSIFIED, format!("the server listens on {addr:?}: {e}")))?;
    let mut s = Start { kind, listening_s: at.duration_since(t0).as_secs_f64(), ..Start::default() };
    // The engine is ready before the socket is bound, so the first answer is the 200.
    loop {
        match ep.get("/healthz", Duration::from_secs(5)) {
            Ok(r) if r.status == 200 => break,
            _ if t0.elapsed() > deadline => return Err(Fail::new(UNCLASSIFIED, format!("{addr}/healthz never answered 200"))),
            _ => std::thread::sleep(Duration::from_millis(1)),
        }
    }
    s.total_s = t0.elapsed().as_secs_f64();
    // The 2 MiB-page gauge is set off the start-up path, a little after ready.
    let scrape_deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let text = ep.get("/metrics", Duration::from_secs(5)).ok().filter(|r| r.status == 200).map(|r| r.text()).unwrap_or_default();
        s.startup = Startup::from_metrics(&text);
        (s.residency, s.weights_bytes) = weights(&text);
        s.runtime_profile = runtime_profile(&text);
        s.pmd_mapped_bytes = target::metric(&text, "sparkplug_weights_pmd_mapped_bytes").map(|v| v as u64);
        if s.pmd_mapped_bytes.is_some() || Instant::now() > scrape_deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let t_stop = Instant::now();
    terminate(&child.0);
    loop {
        match child.0.try_wait() {
            Ok(Some(status)) => {
                s.exit_code = status.code();
                break;
            }
            Ok(None) if t_stop.elapsed() > STOP_DEADLINE => {
                s.killed = true;
                let _ = child.0.kill();
                let _ = child.0.wait();
                break;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(2)),
            Err(e) => return Err(Fail::new(IO, format!("waiting for the server: {e}"))),
        }
    }
    s.stop_s = t_stop.elapsed().as_secs_f64();
    let _ = reader.join();
    Ok(s)
}

impl Start {
    fn to_json(&self) -> Value {
        json!({
            "kind": self.kind, "total_s": self.total_s, "listening_s": self.listening_s,
            "ready_s": self.startup.as_ref().map(|t| t.total_s), "timeline": self.startup.as_ref().map(Startup::to_json),
            "residency": self.residency, "runtime_profile": self.runtime_profile.as_ref().map(|p| &p.0),
            "weights_bytes": self.weights_bytes, "pmd_mapped_bytes": self.pmd_mapped_bytes,
            "stop_s": self.stop_s, "exit_code": self.exit_code, "killed": self.killed,
        })
    }

    fn row(&self, label: String) -> Vec<String> {
        let stage = |name: &str| self.startup.as_ref().map_or("—".to_string(), |t| format!("{:.3}", t.get(name)));
        let mut row =
            vec![label, self.kind.to_string(), format!("{:.3}", self.total_s), self.startup.as_ref().map_or("—".to_string(), |t| format!("{:.3}", t.total_s))];
        row.extend(STAGES.iter().map(|name| stage(name)));
        row.push(self.pmd_mapped_bytes.map_or("—".to_string(), |b| format!("{:.3}", b as f64 / (1u64 << 30) as f64)));
        row.push(format!("{:.3}", self.stop_s));
        row
    }
}

/// The recipe the artifact's header declares, as [`crate::model::peek_arch`] reads its architecture.
fn peek_recipe(path: &Path) -> Result<RecipeId> {
    let mut b = [0u8; 256];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut b)).map_err(|e| Fail::new(IO, format!("{}: {e}", path.display())))?;
    Ok(RecipeId(sparkplug_format::header::FileHeader::decode(&b)?.recipe_id))
}

pub fn run(a: &BenchArgs) -> Result<Section> {
    if a.url.is_some() {
        return Err(Fail::new(USAGE, "bench --suite cold-start is local only: it starts the server itself"));
    }
    let artifact = a.artifact.as_deref().ok_or_else(|| Fail::new(USAGE, "bench --suite cold-start needs an artifact"))?;
    let (arch, recipe) = (crate::model::peek_arch(artifact)?, peek_recipe(artifact)?);
    let exe = std::env::current_exe().map_err(|e| Fail::new(IO, format!("cannot find this binary: {e}")))?;
    let argv = serve_argv(a, artifact);
    let runs = a.warm_passes.max(1) as usize;
    let prime = start_once(&exe, &argv, "prime", START_DEADLINE)?;
    let mut starts = vec![prime];
    for _ in 0..runs {
        starts.push(start_once(&exe, &argv, "page-cache", START_DEADLINE)?);
    }
    let mut cold_disk_dropped = None;
    if !a.no_cold_disk {
        let f = std::fs::File::open(artifact).map_err(|e| Fail::new(IO, format!("{}: {e}", artifact.display())))?;
        cold_disk_dropped = Some(sparkplug_format::pagecache::drop_file(&f));
        drop(f);
        starts.push(start_once(&exe, &argv, "cold-disk", START_DEADLINE)?);
    }
    let timed: Vec<&Start> = starts.iter().filter(|s| s.kind == "page-cache").collect();
    let residency = timed.iter().find_map(|s| s.residency.clone());
    let served = timed.iter().find_map(|s| s.runtime_profile.clone());
    // The reference backend reads the mapping: `host` is its residency and no device tier's.
    let reference = residency.as_deref() == Some("host");
    let info = TargetInfo {
        kind: "local",
        backend: if reference { "reference (CPU FP32), spawned".into() } else { "sparkplug serve, spawned".into() },
        residency: residency.clone(),
        artifact_path: Some(artifact.display().to_string()),
        artifact_uuid: None,
        arch: Some(arch.name().to_string()),
        recipe: Some(recipe.name().to_string()),
        url: None,
        model: None,
        runtime_profile: served.as_ref().map(|p| p.0.clone()),
        runtime_profile_requested: served.map(|p| p.1),
        git_sha: None,
        judged: !reference,
    };
    let mut s = Section { name: "cold-start".into(), target: info.clone(), mode: "none".into(), k: None, ..Section::default() };
    s.headline = format!(
        "sparkplug bench · suite cold-start · {} · residency {} · exec → first 200 from /healthz · {runs} starts with the artifact in the page cache{}",
        info.describe(),
        residency.as_deref().unwrap_or("?"),
        if a.no_cold_disk { "" } else { ", then one from a cold disk" }
    );
    let mut columns = vec!["run", "kind", "total_s", "ready_s"];
    columns.extend(STAGES);
    columns.extend(["2MiB_GiB", "stop_s"]);
    let mut t = Table::new("", &columns);
    let mut n = 0;
    for st in &starts {
        let label = if st.kind == "page-cache" {
            n += 1;
            n.to_string()
        } else {
            "-".to_string()
        };
        t.push(st.row(label));
    }
    let totals: Vec<f64> = timed.iter().map(|s| s.total_s).collect();
    let (min, median, max) = min_median_max(&totals).expect("at least one timed start");
    let ready = min_median_max(&timed.iter().filter_map(|s| s.startup.as_ref().map(|t| t.total_s)).collect::<Vec<_>>());
    let per_stage: Vec<Option<(f64, f64, f64)>> =
        STAGES.iter().map(|name| min_median_max(&timed.iter().filter_map(|s| s.startup.as_ref().map(|t| t.get(name))).collect::<Vec<_>>())).collect();
    for (label, pick) in [("min", 0usize), ("median", 1), ("max", 2)] {
        let of = |x: Option<(f64, f64, f64)>| x.map_or("—".to_string(), |x| format!("{:.3}", [x.0, x.1, x.2][pick]));
        let mut row = vec![label.to_string(), "page-cache".into(), of(Some((min, median, max))), of(ready)];
        row.extend(per_stage.iter().map(|x| of(*x)));
        row.extend(["".to_string(), "".to_string()]);
        t.push(row);
    }
    s.tables.push(t);
    // The median of each stage against its line of the budget (WEIGHT_FORMAT.md §7.5).
    let mut typical = Startup::default();
    for (name, x) in STAGES.iter().zip(&per_stage) {
        typical.add(name, x.map_or(0.0, |x| x.1));
    }
    typical.total_s = ready.map_or(0.0, |x| x.1);
    if per_stage.iter().any(Option::is_some) {
        s.notes.extend(typical.lines().into_iter().map(|l| format!("median {l}")));
    } else {
        s.notes.push("the server exports no sparkplug_cold_start_seconds: no per-stage timeline".into());
    }
    s.notes.push(format!(
        "exec → first 200: min {min:.3} s, median {median:.3} s, max {max:.3} s over {runs} starts (budget {TOTAL_BUDGET_S:.2} s); the server's own start to ready: median {} s",
        ready.map_or("—".to_string(), |x| format!("{:.3}", x.1))
    ));
    if let Some(c) = starts.iter().find(|s| s.kind == "cold-disk") {
        s.notes.push(format!(
            "cold disk (after posix_fadvise(DONTNEED){}): {:.3} s — reported, not gated",
            if cold_disk_dropped == Some(false) { "; the kernel refused the advice" } else { "" },
            c.total_s
        ));
        s.metric("cold_disk.total_s", c.total_s);
    }
    let unclean: Vec<String> = starts
        .iter()
        .filter(|s| s.killed || s.exit_code != Some(0))
        .map(|s| format!("{} (exit {:?}{})", s.kind, s.exit_code, if s.killed { ", killed" } else { "" }))
        .collect();
    if !unclean.is_empty() {
        s.notes.push(format!("SIGTERM did not end every start with exit 0: {}", unclean.join(", ")));
    }
    let c = Criterion::new(format!("exec → first 200 from /healthz, median of {runs}"), median, Cmp::Below, TOTAL_BUDGET_S, "s");
    s.gates.push(Gate::new("G-C3", "cold start < 3 s with the artifact in the page cache", vec![c.withheld(info.withheld(off_protocol(a, runs)))]));
    s.metric("total_median_s", median);
    s.metric("total_min_s", min);
    s.metric("total_max_s", max);
    for (name, x) in STAGES.iter().zip(&per_stage) {
        if let Some(x) = x {
            s.metric(&format!("stage.{name}_median_s"), x.1);
        }
    }
    let stats = |x: Option<(f64, f64, f64)>| x.map(|x| json!({"min": x.0, "median": x.1, "max": x.2}));
    let stages: serde_json::Map<String, Value> = STAGES.iter().zip(&per_stage).map(|(name, x)| (name.to_string(), json!(stats(*x)))).collect();
    s.body.insert("runs".into(), json!(starts.iter().map(Start::to_json).collect::<Vec<_>>()));
    s.body.insert(
        "summary".into(),
        json!({"starts": runs, "total_s": stats(Some((min, median, max))), "ready_s": stats(ready), "stages": stages, "median_timeline": typical.to_json()}),
    );
    s.body.insert("cold_disk".into(), json!(starts.iter().find(|s| s.kind == "cold-disk").map(Start::to_json)));
    s.body.insert("cold_disk_dropped".into(), json!(cold_disk_dropped));
    s.body.insert("serve_argv".into(), json!(argv));
    s.body.insert("all_stopped_cleanly".into(), json!(unclean.is_empty()));
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::collections::BTreeSet;

    #[test]
    fn the_child_gets_the_engine_flags_of_this_command() {
        let argv =
            ["sparkplug", "bench", "x.splug", "--suite", "cold-start", "--max-context", "1024", "--no-head-screen", "--mlock", "off", "--backend", "reference"];
        let more = ["--serve-arg=--warmup", "--checkpoint-budget", "64MiB", "--cpu-affinity", "5-9,15-19", "--ram-tier", "1MiB", "--ssd-cache", "/a/cache"];
        let a = match crate::cli::Cli::parse_from(argv.iter().chain(&more)).command {
            crate::cli::Command::Bench(a) => a,
            _ => unreachable!(),
        };
        let v = serve_argv(&a, Path::new("x.splug"));
        assert_eq!(&v[..6], ["serve", "x.splug", "--host", "127.0.0.1", "--port", "0"]);
        let has = |flag: &str, value: &str| v.windows(2).any(|w| w[0] == flag && w[1] == value);
        assert!(has("--max-context", "1024") && has("--mlock", "off") && has("--backend", "reference") && has("--residency", "auto"), "{v:?}");
        assert!(has("--max-concurrency", "8") && has("--checkpoint-budget", "67108864") && has("--router-unpruned-blocks", "27"), "{v:?}");
        assert!(v.contains(&"--no-head-screen".to_string()) && !v.contains(&"--no-telemetry".to_string()));
        assert_eq!(v.last().unwrap(), "--warmup");
        // `serve` parses what was built.
        let mut full = vec!["sparkplug".to_string()];
        full.extend(v);
        assert!(matches!(crate::cli::Cli::try_parse_from(full).map(|c| c.command), Ok(crate::cli::Command::Serve(_))));
        // A smaller server starts sooner: its start is not the gate's.
        let off = off_protocol(&a, GATE_RUNS);
        let changed = "changed --max-context, --no-head-screen, --cpu-affinity, --ram-tier, --ssd-cache, --checkpoint-budget, --serve-arg";
        assert!(off.len() == 1 && off[0].ends_with(changed), "{off:?}");
        let crate::cli::Command::Bench(plain) = crate::cli::Cli::parse_from(&argv[..5]).command else { unreachable!() };
        assert!(off_protocol(&plain, GATE_RUNS).is_empty());
        assert_eq!(off_protocol(&plain, 2), ["the gate is the median of 5 starts; this run made 2"]);
    }

    /// The report lists the engine flags of this command. One that the child does not get is not measured, as `--ram-tier`
    /// and `--ssd-cache` were not, and one that it cannot read ends it: with `--k-policy auto` it was given `--mtp-k auto`.
    #[test]
    fn the_child_runs_with_every_engine_flag_that_there_is() {
        let given = "--backend reference --profile moe --max-context 1024 --mtp-k 3 --k-policy auto --drafter hybrid --host-drafts 5 --step-costs row=1.6 \
                     --draft-rule residual --draft-temp-scale 0.5 \
                     --residency pageable --mlock off --serial-start --cpu-affinity 5-9,15-19 --router-min-k 4 --router-cum-mass 0.5 \
                     --router-unpruned-blocks 1,2 --no-router-pruning --no-head-screen --no-draft-screen --packed-scales --no-dual-stream --mtp-reuse-selection --step-batch 2 \
                     --mtp-full-batch 3 --expert-ring --on-demand-kv --prefill-fp8 gdp.wqkv_gate,mlp.w2 --head-audit 7 --precapture none --no-telemetry --ram-tier 1MiB --ssd-cache /a/cache \
                     --ssd-cache-budget 2MiB --vision --vision-max-pixels 1000000 --vision-cache-budget 3MiB --vision-cache-next-use --no-w2-columns \
                     --vision-max-new-pictures 7 --vision-repetition-penalty --vision-request-budget 5MiB";
        let given: Vec<&str> = given.split_whitespace().collect();
        let cli = Cli::command();
        let flags = |command: &str| cli.find_subcommand(command).unwrap().get_arguments().filter_map(|a| a.get_long()).collect::<BTreeSet<_>>();
        // The key is for the server at --url, the trace of an engine in this process, and the other two are no engine flags.
        let elsewhere = ["api-key", "checkpoint-budget", "max-concurrency", "trace-out"];
        let left_out: Vec<_> = flags("bench").intersection(&flags("serve")).copied().filter(|flag| !given.contains(&format!("--{flag}").as_str())).collect();
        assert_eq!(left_out, elsewhere, "an engine flag that this test does not know");

        let bench = Cli::try_parse_from(["sparkplug", "bench", "x.splug", "--suite", "cold-start"].iter().chain(&given)).unwrap();
        let crate::cli::Command::Bench(a) = bench.command else { unreachable!() };
        let child = serve_argv(&a, Path::new("x.splug"));
        let serve = Cli::try_parse_from(["sparkplug".to_string()].iter().chain(&child)).unwrap();
        let crate::cli::Command::Serve(serve) = serve.command else { unreachable!() };
        assert_eq!(format!("{:#?}", serve.engine), format!("{:#?}", a.engine), "{child:?}");
    }

    #[test]
    fn the_cold_start_child_gets_each_requested_vision_switch() {
        for (next_use, repetition) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut argv = vec!["sparkplug", "bench", "x.splug", "--suite", "cold-start", "--vision"];
            argv.extend(next_use.then_some("--vision-cache-next-use"));
            argv.extend(repetition.then_some("--vision-repetition-penalty"));
            let crate::cli::Command::Bench(a) = Cli::try_parse_from(argv).unwrap().command else { unreachable!() };
            let child = serve_argv(&a, Path::new("x.splug"));
            let serve = Cli::try_parse_from(["sparkplug".to_string()].iter().chain(&child)).unwrap();
            let crate::cli::Command::Serve(serve) = serve.command else { unreachable!() };
            assert_eq!((serve.engine.vision.vision_cache_next_use, serve.engine.vision.vision_repetition_penalty), (next_use, repetition));
        }
    }

    /// `/bin/sh -c script`, as a server that starts `kind`.
    fn sh(script: &str, deadline: Duration) -> (Fail, Duration) {
        let t0 = Instant::now();
        let r = start_once(Path::new("/bin/sh"), &["-c".to_string(), script.to_string()], "prime", deadline);
        (r.expect_err("no server came up"), t0.elapsed())
    }

    #[test]
    fn a_server_that_never_listens_fails_the_start_at_its_deadline() {
        // `exec`: the shell becomes the process that is killed, and leaves nothing behind. The second
        // one closes its stderr and lives on.
        for script in ["echo $$ >&2; echo loading >&2; exec sleep 60", "echo $$ >&2; echo loading >&2; exec sleep 60 2>&-"] {
            let (e, took) = sh(script, Duration::from_millis(400));
            let of = "the server was not listening after 0.4 s and was killed: ";
            assert!(e.code == UNCLASSIFIED && e.message.starts_with(of) && e.message.ends_with(" | loading"), "{script}: {e:?}");
            assert!(took >= Duration::from_millis(400) && took < Duration::from_secs(20), "{script}: {took:?}");
            let pid: u32 = e.message[of.len()..].split(' ').next().and_then(|p| p.parse().ok()).expect("the child's pid");
            assert!(!Path::new(&format!("/proc/{pid}")).exists(), "{script}: the child was killed and waited for");
        }
    }

    #[test]
    fn a_server_that_exits_before_it_listens_passes_its_exit_code_on() {
        let (e, _) = sh("echo no such artifact >&2; exit 6", Duration::from_secs(60));
        assert_eq!((e.code, e.message.as_str()), (IO, "the server exited with Some(6) before it was ready: no such artifact"));
        let (e, _) = sh("exit 77", Duration::from_secs(60));
        assert_eq!((e.code, e.message.as_str()), (UNCLASSIFIED, "the server exited with Some(77) before it was ready: it wrote nothing"));
    }

    /// `SPARKPLUG_SELF_CHECK_RECORD=1` in the shell made the child write known answers beside the artifact, and
    /// `SPARKPLUG_WARMUP=1` timed a start that the report did not describe.
    #[test]
    fn no_variable_of_serve_reaches_the_child() {
        let gone = variables_of_serve();
        for name in ["MODEL", "HOST", "PORT", "WARMUP", "TRACE_OUT", "SELF_CHECK_RECORD", "API_KEY", "SSD_CACHE", "RAM_TIER", "MTP_K"] {
            assert!(gone.contains(&OsString::from(format!("SPARKPLUG_{name}"))), "{name}: {gone:?}");
        }
        // What the child logs, and how, is no setting of what is measured.
        assert!(!gone.iter().any(|name| name.to_string_lossy().starts_with("SPARKPLUG_LOG_")), "{gone:?}");
    }

    /// Under `--cpu-affinity` an engine that ran here before has left this thread some of the CPUs. A server
    /// that takes them for all there are would find no better ones for its own engine.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_server_starts_with_the_cpus_this_process_started_with() {
        use sparkplug_core::cpu_affinity::{allowed, CpuAffinity};
        let of_a_child = std::thread::spawn(|| {
            let ours = allowed().unwrap();
            let one = ours.iter().last().unwrap().to_string().parse().unwrap();
            assert_eq!((crate::cpu_affinity::apply(&CpuAffinity::List(one)).is_some(), allowed().unwrap().iter().count()), (true, 1));
            let (e, _) = sh("grep Cpus_allowed_list: /proc/self/status >&2; exit 6", Duration::from_secs(60));
            (e.message, format!("Cpus_allowed_list:\t{ours}"))
        });
        let (said, all) = of_a_child.join().unwrap();
        assert!(said.ends_with(&all), "{said}");
    }

    #[test]
    fn the_child_gets_the_runtime_profile_of_this_command() {
        let child = |extra: &[&str]| {
            let argv = ["sparkplug", "bench", "x.splug", "--suite", "cold-start"];
            let a = match crate::cli::Cli::parse_from(argv.iter().chain(extra)).command {
                crate::cli::Command::Bench(a) => a,
                _ => unreachable!(),
            };
            serve_argv(&a, Path::new("x.splug"))
        };
        let has = |v: &[String], value: &str| v.windows(2).any(|w| w[0] == "--profile" && w[1] == value);
        assert!(has(&child(&[]), "auto"), "the default is passed as itself: the child's environment does not decide");
        assert!(has(&child(&["--profile", "moe"]), "moe"));
        let dense = child(&["--profile", "dense"]);
        assert!(has(&dense, "dense"));
        // `serve` parses what was built, and reads the same profile from it.
        let mut full = vec!["sparkplug".to_string()];
        full.extend(dense);
        match crate::cli::Cli::try_parse_from(full).map(|c| c.command) {
            Ok(crate::cli::Command::Serve(s)) => assert_eq!(s.engine.runtime_profile, crate::cli::engine::ProfileChoice::Dense),
            _ => panic!("the child's command line is not a serve command"),
        }
    }

    #[test]
    fn the_runtime_profile_is_read_from_its_series() {
        let m = "sparkplug_runtime_profile{runtime_profile=\"moe\",requested=\"auto\"} 1\nsparkplug_runtime_profile{runtime_profile=\"dense\",requested=\"auto\"} 0\n";
        assert_eq!(runtime_profile(m), Some(("moe".into(), "auto".into())));
        let m = "sparkplug_other 1\nsparkplug_runtime_profile{runtime_profile=\"moe\",requested=\"dense\"} 0\nsparkplug_runtime_profile{runtime_profile=\"dense\",requested=\"dense\"} 1\n";
        assert_eq!(runtime_profile(m), Some(("dense".into(), "dense".into())));
        assert_eq!(runtime_profile("sparkplug_weights_bytes{residency=\"host\"} 1\n"), None, "a server from before ADR-011, or one that is not sparkplug");
    }

    #[test]
    fn the_tier_is_read_from_the_weights_series() {
        let m = "sparkplug_weights_bytes{residency=\"device\"} 1000\nsparkplug_weights_bytes{residency=\"pageable\"} 3000\nsparkplug_other 1\n";
        assert_eq!(weights(m), (Some("pageable".into()), Some(4000)));
        assert_eq!(weights("sparkplug_weights_bytes{residency=\"host\"} 3768582144\n"), (Some("host".into()), Some(3_768_582_144)));
        assert_eq!(weights(""), (None, None));
    }
}

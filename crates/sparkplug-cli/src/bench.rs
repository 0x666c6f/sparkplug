//! `sparkplug bench --suite decode` (API_AND_CLI.md §4) through the in-process engine: one cold
//! pass, then N warm passes of the bench prompt at c1, greedy. Every pass and the report carry the
//! mode tag (`lossless_k0` / `speculative` / `lossy`), `mean_a`, engine-side ITL and the
//! client-side inter-event gap (p50 / p95 / p99 / max), so K = 0 lossless numbers are never mixed
//! with speculative or lossy ones (ADR-007). On the reference backend the numbers describe the
//! harness, not the machine: gates are judged only on the CUDA backend.
use std::io::Write;
use std::time::Instant;

use serde_json::{json, Value};
use sparkplug_core::engine::{Event, GenerateRequest};
use sparkplug_core::telemetry::{GapTracker, Mode, Quantiles};

use crate::cli::BenchArgs;
use crate::fail::{Fail, Result, DEVICE_FAULT, DEVICE_UNSUPPORTED, IO, OK, USAGE};
use crate::model::{self, PoolArgs};

/// The default user message of the decode suite.
pub const BENCH_PROMPT: &str = "Write a detailed, step-by-step explanation of how a hybrid state-space and attention language model \
generates text one token at a time, including what is cached between steps and why.";

fn q_json(q: &Quantiles) -> Value {
    json!({"count": q.count, "p50": q.p50, "p95": q.p95, "p99": q.p99, "max": q.max, "mean": q.mean})
}

fn ms(us: u64) -> f64 {
    us as f64 / 1e3
}

pub fn decode(a: BenchArgs) -> Result<u8> {
    let artifact = a.artifact.clone().ok_or_else(|| Fail::new(USAGE, "bench needs an artifact or --url"))?;
    let pool = PoolArgs { slots: 1, checkpoint_budget: 256 << 20, turn_keep: 8, queue_capacity: 1, max_prefill_rows: 8192, max_concurrency: 1, profile: false };
    let mut m = model::open(&artifact, &a.engine, &pool)?;
    let text = a.prompt.clone().unwrap_or_else(|| BENCH_PROMPT.to_string());
    let prompt = crate::chat::render(&m.tokenizer, None, &text, None)?;
    let backend = m.engine.info().backend.clone();
    let mut passes = vec![];
    for i in 0..=a.warm_passes {
        let kind = if i == 0 { "cold" } else { "warm" };
        let t0 = Instant::now();
        // A fixed token budget per pass, as the baseline's harness runs it.
        let req = GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt.clone(), a.max_tokens) };
        let mut g = m.engine.submit(req).map_err(|e| Fail::new(USAGE, e.to_string()))?;
        let (mut gaps, mut ttft, mut n, mut cached, mut fin) = (GapTracker::new(), None, 0u64, 0u32, None);
        while let Some(ev) = g.next_blocking() {
            match ev {
                Event::Started { cached_tokens, .. } => cached = cached_tokens,
                Event::Tokens { ids, .. } => {
                    gaps.event();
                    ttft.get_or_insert_with(|| t0.elapsed());
                    n += ids.len() as u64;
                }
                Event::Finished { timings, .. } => fin = Some(timings),
                Event::Failed(e) => return Err(Fail::new(DEVICE_FAULT, format!("bench pass {i}: {e}"))),
            }
        }
        let total = t0.elapsed().as_secs_f64();
        let t = fin.ok_or_else(|| Fail::new(DEVICE_FAULT, format!("bench pass {i} did not finish")))?;
        let ttft_s = ttft.map(|d| d.as_secs_f64()).unwrap_or(total);
        let decode_s = (total - ttft_s).max(0.0);
        let gap = gaps.summary();
        passes.push(json!({
            "pass": i, "kind": kind, "mode": t.mode.name(), "k": 0, "cache": t.cache.name(),
            "prompt_tokens": prompt.len(), "cached_tokens": cached, "completion_tokens": n,
            "ttft_ms": ttft_s * 1e3, "total_s": total,
            "tok_s_incl_ttft": if total > 0.0 { n as f64 / total } else { 0.0 },
            "decode_tok_s": if decode_s > 0.0 { n.saturating_sub(1) as f64 / decode_s } else { 0.0 },
            "mean_a": t.mean_a, "itl_us": q_json(&t.itl), "event_gap_us": q_json(&gap),
        }));
    }
    m.finish_trace()?;
    let modes: Vec<&str> = passes.iter().filter_map(|p| p["mode"].as_str()).collect();
    let mode = if modes.iter().all(|&x| x == modes[0]) { modes[0] } else { "mixed" };
    let warm: Vec<&Value> = passes.iter().filter(|p| p["kind"] == "warm").collect();
    let mean = |key: &str| if warm.is_empty() { 0.0 } else { warm.iter().filter_map(|p| p[key].as_f64()).sum::<f64>() / warm.len() as f64 };
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "sparkplug bench · suite decode · backend {backend} · mode {mode} · k 0 · concurrency 1 · prompt {} tokens · max_tokens {}",
        prompt.len(),
        a.max_tokens
    );
    let l = &m.load;
    let _ = writeln!(
        out,
        "cold start: ready in {:.3} s · residency {} · map {:.3} s · populate {:.3} s · register {:.3} s · alloc {:.3} s · copy {:.3} s · weights {:.3} s",
        m.ready_s, l.residency, l.map_s, l.populate_s, l.register_s, l.alloc_s, l.copy_s, l.total_s
    );
    let _ = writeln!(
        out,
        "{:>4} {:>5} {:>10} {:>9} {:>12} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>6} {:>6}",
        "pass",
        "kind",
        "mode",
        "ttft_ms",
        "decode_tok_s",
        "itl_p50_ms",
        "itl_p95_ms",
        "itl_p99_ms",
        "gap_p50_ms",
        "gap_p95_ms",
        "gap_p99_ms",
        "gap_max_ms",
        "mean_a",
        "cached",
        "tokens"
    );
    for p in &passes {
        let (it, gp) = (&p["itl_us"], &p["event_gap_us"]);
        let u = |v: &Value, k: &str| ms(v[k].as_u64().unwrap_or(0));
        let _ = writeln!(
            out,
            "{:>4} {:>5} {:>10} {:>9.3} {:>12.1} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>10.2} {:>6} {:>6}",
            p["pass"],
            p["kind"].as_str().unwrap_or(""),
            p["mode"].as_str().unwrap_or(""),
            p["ttft_ms"].as_f64().unwrap_or(0.0),
            p["decode_tok_s"].as_f64().unwrap_or(0.0),
            u(it, "p50"),
            u(it, "p95"),
            u(it, "p99"),
            u(gp, "p50"),
            u(gp, "p95"),
            u(gp, "p99"),
            u(gp, "max"),
            p["mean_a"].as_f64().unwrap_or(0.0),
            p["cached_tokens"],
            p["completion_tokens"]
        );
    }
    let _ = writeln!(
        out,
        "warm mean ({} passes, mode {mode}): ttft {:.3} ms, {:.1} tok/s incl. TTFT, {:.1} decode tok/s",
        warm.len(),
        mean("ttft_ms"),
        mean("tok_s_incl_ttft"),
        mean("decode_tok_s")
    );
    let judged = !backend.starts_with("reference");
    // G-D0 (ROADMAP M1): exact decode, K = 0, full head, eager. G-D1 (K = 2) needs the drafter.
    let g_d0 = mean("decode_tok_s") >= 60.0;
    let _ = writeln!(
        out,
        "gate G-D0 (exact decode ≥ 60 tok/s at c1, K = 0): {}",
        if !judged {
            "not judged (reference backend; gates are judged on the CUDA backend only)".to_string()
        } else {
            format!("{} ({:.1} tok/s warm mean)", if g_d0 { "PASS" } else { "FAIL" }, mean("decode_tok_s"))
        }
    );
    let report = json!({
        "suite": "decode", "backend": backend, "mode": mode, "k": 0, "concurrency": 1,
        "prompt_tokens": prompt.len(), "max_tokens": a.max_tokens, "warm_passes": a.warm_passes,
        "passes": passes,
        "warm_mean": {"ttft_ms": mean("ttft_ms"), "tok_s_incl_ttft": mean("tok_s_incl_ttft"), "decode_tok_s": mean("decode_tok_s")},
        "gate": if judged { json!({"G-D0": {"threshold_tok_s": 60.0, "decode_tok_s": mean("decode_tok_s"), "pass": g_d0}}) } else { json!("not_judged") },
        "cold_start": {"ready_s": m.ready_s, "residency": l.residency, "map_s": l.map_s, "populate_s": l.populate_s, "register_s": l.register_s,
                       "alloc_s": l.alloc_s, "copy_s": l.copy_s, "weights_s": l.total_s},
        "lossless_k0": mode == Mode::LosslessK0.name(),
    });
    if let Some(path) = &a.report {
        std::fs::write(path, serde_json::to_string_pretty(&report).unwrap_or_default()).map_err(|e| Fail::new(IO, format!("{}: {e}", path.display())))?;
    }
    if a.gate && !judged {
        return Err(Fail::new(DEVICE_UNSUPPORTED, "bench --gate: the gates of SPEC.md §10 are judged on the CUDA backend only (M1/M2)"));
    }
    if a.gate && !g_d0 {
        return Err(Fail::new(crate::fail::UNCLASSIFIED, format!("bench --gate: G-D0 not met ({:.1} tok/s < 60)", mean("decode_tok_s"))));
    }
    Ok(OK)
}

/// `bench --suite parity`: a short greedy generation on the shadow backend. Every launch runs on
/// CUDA and on the reference backend over the same memory, each output held to its tolerance
/// (CUDA_KERNELS.md §6.1). The reference is a CPU oracle: on NemoChonk-Nano a token takes it
/// seconds to minutes, so keep the prompt and `--max-tokens` small.
#[cfg(feature = "cuda")]
pub fn parity(mut a: BenchArgs) -> Result<u8> {
    let artifact = a.artifact.clone().ok_or_else(|| Fail::new(USAGE, "bench --suite parity needs an artifact"))?;
    a.engine.backend = crate::cli::BackendChoice::Shadow;
    let pool = PoolArgs { slots: 1, checkpoint_budget: 256 << 20, turn_keep: 8, queue_capacity: 1, max_prefill_rows: 8192, max_concurrency: 1, profile: false };
    let m = model::open(&artifact, &a.engine, &pool)?;
    let handle = m.parity.clone().ok_or_else(|| Fail::new(DEVICE_UNSUPPORTED, "the shadow backend did not open"))?;
    let text = a.prompt.clone().unwrap_or_else(|| "The quick brown fox".to_string());
    let prompt = crate::chat::render(&m.tokenizer, None, &text, None)?;
    let t0 = Instant::now();
    let req = GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt.clone(), a.max_tokens) };
    let mut g = m.engine.submit(req).map_err(|e| Fail::new(USAGE, e.to_string()))?;
    let mut tokens = vec![];
    while let Some(ev) = g.next_blocking() {
        match ev {
            Event::Tokens { ids, .. } => tokens.extend(ids.iter().copied()),
            Event::Failed(e) => return Err(Fail::new(DEVICE_FAULT, format!("parity run: {e}"))),
            _ => {}
        }
    }
    let rep = handle.snapshot();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "sparkplug bench · suite parity · backend {} · prompt {} tokens · {} tokens generated in {:.1} s",
        m.engine.info().backend,
        prompt.len(),
        tokens.len(),
        t0.elapsed().as_secs_f64()
    );
    let _ = write!(out, "{}", rep.table());
    let reference_only = rep.reference_only();
    for f in &rep.failures {
        let _ = writeln!(out, "FAIL {f}");
    }
    let pass = rep.failed == 0 && reference_only.is_empty();
    let _ = writeln!(
        out,
        "kernel parity (CUDA_KERNELS.md §6.1): {} · {} failed comparisons · families on the reference only: {:?}",
        if pass { "PASS" } else { "FAIL" },
        rep.failed,
        reference_only
    );
    if let Some(path) = &a.report {
        let fams: Vec<Value> = rep
            .families
            .iter()
            .flat_map(|(fam, f)| {
                f.outputs.iter().map(move |(label, o)| {
                    json!({"family": fam, "output": label, "launches": f.launches, "compared": o.compared, "failed": o.failed,
                           "max_rel": o.max_rel, "min_cos": o.min_cos, "max_abs": o.max_abs, "max_bf16_steps": o.max_ulp, "near_ties": o.near_ties})
                })
            })
            .collect();
        let report = json!({"suite": "parity", "prompt_tokens": prompt.len(), "generated": tokens, "pass": pass, "failed": rep.failed,
                            "reference_only": reference_only, "failures": rep.failures, "outputs": fams});
        std::fs::write(path, serde_json::to_string_pretty(&report).unwrap_or_default()).map_err(|e| Fail::new(IO, format!("{}: {e}", path.display())))?;
    }
    if pass {
        Ok(OK)
    } else {
        Err(Fail::new(DEVICE_FAULT, format!("kernel parity failed: {} comparisons", rep.failed)))
    }
}

/// `bench --suite kernels`: where a decode step spends its time. The backend runs in profiling
/// mode — a stream synchronisation after every launch — so each family's wall time includes
/// launch and sync overheads, and the step is slower than in normal operation. Bandwidth is the
/// weight bytes a family streamed over that time (G-D0: K03, K06 and K13 ≥ 200 GB/s).
#[cfg(feature = "cuda")]
pub fn kernels(a: BenchArgs) -> Result<u8> {
    let artifact = a.artifact.clone().ok_or_else(|| Fail::new(USAGE, "bench --suite kernels needs an artifact"))?;
    let pool = PoolArgs { slots: 1, checkpoint_budget: 256 << 20, turn_keep: 8, queue_capacity: 1, max_prefill_rows: 8192, max_concurrency: 1, profile: true };
    let m = model::open(&artifact, &a.engine, &pool)?;
    let profile = m.profile.clone().ok_or_else(|| Fail::new(DEVICE_UNSUPPORTED, "bench --suite kernels measures the CUDA backend"))?;
    let text = a.prompt.clone().unwrap_or_else(|| BENCH_PROMPT.to_string());
    let prompt = crate::chat::render(&m.tokenizer, None, &text, None)?;
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "sparkplug bench · suite kernels · backend {} · prompt {} tokens · max_tokens {} (profiling: one sync per launch)",
        m.engine.info().backend,
        prompt.len(),
        a.max_tokens
    );
    let (mut report, mut shape_report) = (vec![], vec![]);
    // Pass 0 warms the device; pass 1 is reported. Prefill launches are taken at the first token,
    // decode launches at the end of the pass.
    for pass in 0..2 {
        profile.reset();
        let req = GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt.clone(), a.max_tokens) };
        let mut g = m.engine.submit(req).map_err(|e| Fail::new(USAGE, e.to_string()))?;
        let (mut prefill, mut n, t0, mut first) = (None, 0u64, Instant::now(), None);
        while let Some(ev) = g.next_blocking() {
            match ev {
                Event::Tokens { ids, .. } => {
                    if prefill.is_none() {
                        prefill = Some(profile.snapshot());
                        profile.reset();
                        first = Some(t0.elapsed());
                    }
                    n += ids.len() as u64;
                }
                Event::Failed(e) => return Err(Fail::new(DEVICE_FAULT, format!("kernels pass {pass}: {e}"))),
                _ => {}
            }
        }
        if pass == 0 {
            continue;
        }
        let steps = n.saturating_sub(1).max(1);
        let decode_s = (t0.elapsed() - first.unwrap_or_default()).as_secs_f64();
        let shapes = profile.shapes();
        for (name, snap, per) in [("prefill", prefill.unwrap_or_default(), 1u64), ("decode", profile.snapshot(), steps)] {
            let total: f64 = snap.values().map(|f| f.seconds).sum();
            let _ = writeln!(
                out,
                "\n{name}: {} launches, {:.3} ms in kernels{}",
                snap.values().map(|f| f.launches).sum::<u64>(),
                total * 1e3,
                if name == "decode" {
                    format!(
                        " over {steps} steps = {:.3} ms/step ({:.3} ms/step wall, {:.1} tok/s while profiling)",
                        total * 1e3 / steps as f64,
                        decode_s * 1e3 / steps as f64,
                        steps as f64 / decode_s
                    )
                } else {
                    format!(" for {} rows", prompt.len())
                }
            );
            let _ = writeln!(
                out,
                "{:<5} {:>9} {:>11} {:>11} {:>8} {:>12} {:>9}",
                "fam",
                "launches",
                "ms",
                if per > 1 { "ms/step" } else { "ms/pass" },
                "share",
                "weight_MB",
                "GB/s"
            );
            for (fam, f) in &snap {
                let gbs = if f.weight_bytes > 0 && f.seconds > 0.0 { format!("{:.1}", f.weight_bytes as f64 / f.seconds / 1e9) } else { "-".into() };
                let _ = writeln!(
                    out,
                    "{:<5} {:>9} {:>11.3} {:>11.4} {:>7.1}% {:>12.1} {:>9}",
                    fam,
                    f.launches,
                    f.seconds * 1e3,
                    f.seconds * 1e3 / per as f64,
                    100.0 * f.seconds / total.max(1e-12),
                    f.weight_bytes as f64 / per as f64 / 1e6,
                    gbs
                );
                report.push(json!({"phase": name, "family": fam, "launches": f.launches, "seconds": f.seconds, "weight_bytes": f.weight_bytes,
                                   "gb_per_s": if f.seconds > 0.0 { f.weight_bytes as f64 / f.seconds / 1e9 } else { 0.0 }}));
            }
        }
        // The decode launches that stream weights, by matrix.
        let _ = writeln!(
            out,
            "\ndecode, by weight matrix:\n{:<52} {:>8} {:>10} {:>10} {:>10} {:>8}",
            "launch", "per step", "us/launch", "MB/launch", "ms/step", "GB/s"
        );
        for (shape, f) in &shapes {
            let n = f.launches.max(1) as f64;
            let _ = writeln!(
                out,
                "{:<52} {:>8.1} {:>10.1} {:>10.2} {:>10.4} {:>8.1}",
                shape,
                n / steps as f64,
                f.seconds * 1e6 / n,
                f.weight_bytes as f64 / n / 1e6,
                f.seconds * 1e3 / steps as f64,
                if f.seconds > 0.0 { f.weight_bytes as f64 / f.seconds / 1e9 } else { 0.0 }
            );
            shape_report.push(json!({"launch": shape, "launches": f.launches, "seconds": f.seconds, "weight_bytes": f.weight_bytes}));
        }
    }
    if let Some(path) = &a.report {
        let r = json!({"suite": "kernels", "prompt_tokens": prompt.len(), "max_tokens": a.max_tokens, "families": report, "decode_by_matrix": shape_report});
        std::fs::write(path, serde_json::to_string_pretty(&r).unwrap_or_default()).map_err(|e| Fail::new(IO, format!("{}: {e}", path.display())))?;
    }
    Ok(OK)
}

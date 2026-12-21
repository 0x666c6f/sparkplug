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
    let pool = PoolArgs { slots: 1, checkpoint_budget: 256 << 20, turn_keep: 8, queue_capacity: 1, max_prefill_rows: 8192, max_concurrency: 1 };
    let mut m = model::open(&artifact, &a.engine, &pool)?;
    let text = a.prompt.clone().unwrap_or_else(|| BENCH_PROMPT.to_string());
    let prompt = crate::chat::render(&m.tokenizer, None, &text, None);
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
    let _ = writeln!(
        out,
        "gate G-D1 (decode ≥ 110 tok/s at c1, K = 2): {}",
        if judged { "see the CUDA bench report" } else { "not judged (reference backend; gates are judged on the CUDA backend only)" }
    );
    let report = json!({
        "suite": "decode", "backend": backend, "mode": mode, "k": 0, "concurrency": 1,
        "prompt_tokens": prompt.len(), "max_tokens": a.max_tokens, "warm_passes": a.warm_passes,
        "passes": passes,
        "warm_mean": {"ttft_ms": mean("ttft_ms"), "tok_s_incl_ttft": mean("tok_s_incl_ttft"), "decode_tok_s": mean("decode_tok_s")},
        "gate": if judged { Value::Null } else { json!("not_judged") },
        "lossless_k0": mode == Mode::LosslessK0.name(),
    });
    if let Some(path) = &a.report {
        std::fs::write(path, serde_json::to_string_pretty(&report).unwrap_or_default()).map_err(|e| Fail::new(IO, format!("{}: {e}", path.display())))?;
    }
    if a.gate && !judged {
        return Err(Fail::new(DEVICE_UNSUPPORTED, "bench --gate: the gates of SPEC.md §10 are judged on the CUDA backend only (M1/M2)"));
    }
    Ok(OK)
}

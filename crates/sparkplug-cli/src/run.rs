//! `sparkplug run` (API_AND_CLI.md §3): one-shot generation through the engine.
use std::io::{Read, Write};
use std::time::{Duration, Instant};

use serde_json::json;
use sparkplug_core::engine::{Event, FinishReason, GenerateRequest};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::SamplingParams;

use crate::cli::{ReasoningEffort, RunArgs};
use crate::fail::{Fail, Result, DEVICE_FAULT, IO, OK, USAGE};
use crate::model::{self, PoolArgs};

/// `--ssd-cache`: how long the end of a run may take to save its prefix.
const SAVE_GRACE: Duration = Duration::from_secs(30);

pub fn run(a: RunArgs) -> Result<u8> {
    let text = match (&a.prompt, &a.prompt_file) {
        (Some(p), _) => p.clone(),
        (None, Some(f)) => std::fs::read_to_string(f).map_err(|e| Fail::new(IO, format!("{}: {e}", f.display())))?,
        (None, None) => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s).map_err(|e| Fail::new(IO, format!("stdin: {e}")))?;
            s
        }
    };
    let mut m = model::open_ready(&a.artifact, &a.engine, &PoolArgs::single())?;
    let t: &dyn Tokenizer = &m.tokenizer;
    let effort = (a.reasoning_effort != ReasoningEffort::None).then(|| a.reasoning_effort.name());
    let prompt = if a.raw { crate::chat::raw(t, &text) } else { crate::chat::render(t, a.system.as_deref(), &text, effort) };
    let seed = a.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0));
    let sampling = SamplingParams { temperature: a.temperature, top_p: a.top_p, top_k: a.top_k, min_p: a.min_p, seed, ..SamplingParams::greedy() };
    let req = GenerateRequest { sampling, ..GenerateRequest::greedy(prompt.clone(), a.max_tokens) };
    let t0 = Instant::now();
    let mut g = m.engine.submit(req).map_err(|e| Fail::new(USAGE, e.to_string()))?;
    let mut dec = t.decode_stream();
    let (mut ids, mut text_out, mut ttft, mut finish, mut usage, mut timings) = (vec![], String::new(), None, None, None, None);
    let mut stdout = std::io::stdout().lock();
    while let Some(ev) = g.next_blocking() {
        match ev {
            Event::Started { .. } => {}
            Event::Tokens { ids: new, .. } => {
                ttft.get_or_insert_with(|| t0.elapsed());
                for id in new {
                    ids.push(id);
                    let s = dec.push(id);
                    if !a.json {
                        let _ = stdout.write_all(s.as_bytes());
                        let _ = stdout.flush();
                    }
                    text_out.push_str(&s);
                }
            }
            Event::Finished { reason, usage: u, timings: t } => {
                finish = Some(reason);
                usage = Some(u);
                timings = Some(t);
            }
            Event::Failed(e) => return Err(Fail::new(DEVICE_FAULT, format!("generation failed: {e}"))),
        }
    }
    let tail = dec.finish();
    text_out.push_str(&tail);
    let elapsed = t0.elapsed();
    let reason = match finish {
        Some(FinishReason::Stop) => "stop",
        Some(FinishReason::Length) => "length",
        Some(FinishReason::Cancelled) | None => "cancelled",
    };
    let u = usage.unwrap_or_default();
    let tm = timings.unwrap_or_default();
    let profile = m.engine.info().runtime_profile.resolved.name();
    drop(g);
    m.finish_trace()?;
    if a.json {
        let v = json!({
            "text": text_out, "reasoning": null, "tool_calls": [], "token_ids": ids, "finish_reason": reason,
            "usage": {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens, "cached_tokens": u.cached_tokens},
            "timings": {"ttft_s": ttft.map(|d| d.as_secs_f64()), "total_s": elapsed.as_secs_f64(), "mode": tm.mode.name(), "mean_a": tm.mean_a,
                        "runtime_profile": profile, "cache": tm.cache.name(),
                        "itl_us": {"p50": tm.itl.p50, "p95": tm.itl.p95, "p99": tm.itl.p99, "max": tm.itl.max}},
        });
        let _ = writeln!(stdout, "{v}");
    } else {
        let _ = writeln!(stdout, "{tail}");
    }
    if a.stats {
        let ttft = ttft.unwrap_or(elapsed);
        let decode = elapsed.saturating_sub(ttft).as_secs_f64();
        let tps = if decode > 0.0 { ids.len().saturating_sub(1) as f64 / decode } else { 0.0 };
        eprintln!(
            "profile {profile}, mode {}, ttft {:.3} s, decode {:.1} tok/s, mean_a {:.2}, itl p50/p99 {:.2}/{:.2} ms, {} prompt tokens ({} cached), {} generated, finish {reason}",
            tm.mode.name(),
            ttft.as_secs_f64(),
            tps,
            tm.mean_a,
            tm.itl.p50 as f64 / 1e3,
            tm.itl.p99 as f64 / 1e3,
            prompt.len(),
            u.cached_tokens,
            ids.len()
        );
    }
    if a.engine.ssd_cache.dir.is_some() {
        // The next run resumes from what this one leaves on the drive.
        m.engine.drain(SAVE_GRACE).map_err(|e| Fail::new(DEVICE_FAULT, format!("--ssd-cache: {e}")))?;
    }
    Ok(OK)
}

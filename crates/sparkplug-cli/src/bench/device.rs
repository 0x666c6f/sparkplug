//! The suites that measure the device itself (CUDA builds): `parity` runs a short generation on
//! the shadow backend, `kernels` profiles one with a stream synchronisation after every launch.
//! Both print their own tables, write their own report and hand back the gate they bear on.
use std::io::Write;
use std::time::Instant;

use serde_json::{json, Value};
use sparkplug_core::engine::{Event, GenerateRequest};

use super::k::K;
use super::report::{Cmp, Criterion, Gate, Section, Started, Why};
use super::room::Room;
use super::{decode, target};
use crate::cli::BenchArgs;
use crate::fail::{message_of, print, Fail, Result, DEVICE_FAULT, DEVICE_UNSUPPORTED, IO, USAGE};
use crate::model::{next_event, PoolArgs};

/// `bench --suite parity`: a short generation on the shadow backend (greedy, or sampled by K14
/// at `--temperature`). Every launch runs on
/// CUDA and on the reference backend over the same memory, each output held to its tolerance
/// (CUDA_KERNELS.md §6.1). The reference is a CPU oracle: on NemoChonk-Nano a token takes it
/// seconds to minutes, so keep the prompt and `--max-tokens` small.
///
/// A failed comparison fails the run (exit 9). None is no more than part of the evidence for G-N1,
/// which is made of the device tests KP-01…KP-14 and P-11, so `--gate` never passes on this suite.
pub fn parity(mut a: BenchArgs, room: &mut Room) -> Result<Gate> {
    let artifact = a.artifact.clone().ok_or_else(|| Fail::new(USAGE, "bench --suite parity needs an artifact"))?;
    a.engine.backend = crate::cli::BackendChoice::Shadow;
    let m = room.open(&artifact, &a.engine, &PoolArgs::single())?;
    let handle = m.parity.clone().ok_or_else(|| Fail::new(DEVICE_UNSUPPORTED, "the shadow backend did not open"))?;
    let text = a.prompt.clone().unwrap_or_else(|| "The quick brown fox".to_string());
    let prompt = crate::chat::render(&m.tokenizer, None, &text, None);
    let t0 = Instant::now();
    let sampling = target::sampling(a.temperature, a.seeds.first().copied().unwrap_or(42));
    let req = GenerateRequest { ignore_eos: true, sampling, ..GenerateRequest::greedy(prompt.clone(), a.max_tokens) };
    let mut g = m.engine.submit(req)?;
    let mut tokens = vec![];
    loop {
        match next_event(g.next_blocking()) {
            Event::Started { .. } => {}
            Event::Tokens { ids, .. } => tokens.extend(ids.iter().copied()),
            Event::Finished { .. } => break,
            Event::Failed(e) => return Err(Fail::new(DEVICE_FAULT, format!("parity run: {}", message_of(&e)))),
        }
    }
    let rep = handle.snapshot();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "sparkplug bench · suite parity · backend {} · temperature {} · prompt {} tokens · {} tokens generated in {:.1} s",
        m.engine.info().backend,
        a.temperature,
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
    if !pass {
        return Err(Fail::new(DEVICE_FAULT, format!("kernel parity failed: {} comparisons", rep.failed)));
    }
    let tests = Why::Protocol("G-N1 is the device tests KP-01…KP-14 and P-11 (cargo test --release -p sparkplug-cuda --features cuda)".into());
    let c = Criterion::new("failed comparisons of this shadow run", rep.failed as f64, Cmp::AtMost, 0.0, "").withheld_if_held(Some(tests));
    let gate = Gate::new("G-N1", "every kernel family within its tolerance of the reference", vec![c]);
    let _ = writeln!(out, "{}", gate.line());
    Ok(gate)
}

/// `bench --suite kernels`: where a decode step spends its time. The backend runs in profiling
/// mode — a stream synchronisation after every launch — so each family's wall time includes
/// launch and sync overheads, and the step is slower than in normal operation. Bandwidth is the
/// weight bytes a family streamed over that time (G-D0: K03, K06 and K13 ≥ 200 GB/s). Times are
/// per token after the first; with drafts a step commits several, and the header gives both.
///
/// G-D0 also bounds a rate, which a profile cannot give: with `--gate` the decode suite measures it
/// first, on an engine of its own, and the gate is judged on both ([`decode::kernels_gate`]).
pub fn kernels(mut a: BenchArgs, room: &mut Room) -> Result<Gate> {
    let artifact = a.artifact.clone().ok_or_else(|| Fail::new(USAGE, "bench --suite kernels needs an artifact"))?;
    let rate = if a.gate && K::of(&a.engine) == K::Fixed(0) && a.temperature == 0.0 {
        // One trace file holds one engine's run: the profile's.
        let trace = a.engine.trace_out.take();
        let s = decode::run(&a, None, a.temperature, "decode", room);
        a.engine.trace_out = trace;
        let s = s?;
        print(format_args!("{}\n", Section { gates: vec![], ..s.clone() }.text()))?;
        Some(s)
    } else {
        None
    };
    let pool = PoolArgs { profile: true, ..PoolArgs::single() };
    let m = room.open(&artifact, &a.engine, &pool)?;
    let profile = m.profile.clone().ok_or_else(|| Fail::new(DEVICE_UNSUPPORTED, "bench --suite kernels measures the CUDA backend"))?;
    let (text, source) = target::bench_prompt(&a)?;
    let prompt = crate::chat::render(&m.tokenizer, None, &text, None);
    let k = K::of(&a.engine).on(m.engine.info().max_k);
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "sparkplug bench · suite kernels · backend {} · k {k} · temperature {} · prompt {} tokens · max_tokens {} (profiling: one sync per launch)",
        m.engine.info().backend,
        a.temperature,
        prompt.len(),
        a.max_tokens
    );
    let started = Started::now();
    let (mut report, mut shape_report, mut decode_gb_s) = (vec![], vec![], vec![]);
    // Pass 0 warms the device; pass 1 is reported. Prefill launches are taken at the first token,
    // decode launches at the end of the pass.
    for pass in 0..2 {
        profile.reset();
        let sampling = target::sampling(a.temperature, a.seeds.first().copied().unwrap_or(42));
        let req = GenerateRequest { ignore_eos: true, sampling, ..GenerateRequest::greedy(prompt.clone(), a.max_tokens) };
        let mut g = m.engine.submit(req)?;
        let (mut prefill, mut n, mut events, t0, mut first) = (None, 0u64, 0u64, Instant::now(), None);
        loop {
            match next_event(g.next_blocking()) {
                Event::Started { .. } => {}
                Event::Tokens { ids, .. } => {
                    if prefill.is_none() {
                        prefill = Some(profile.snapshot());
                        profile.reset();
                        first = Some(t0.elapsed());
                    }
                    n += ids.len() as u64;
                    events += 1;
                }
                Event::Finished { .. } => break,
                Event::Failed(e) => return Err(Fail::new(DEVICE_FAULT, format!("kernels pass {pass}: {}", message_of(&e)))),
            }
        }
        if pass == 0 {
            continue;
        }
        // Tokens after the first: at K = 0 a token is a step, with drafts a step commits several.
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
                    let engine_steps = events.saturating_sub(1).max(1);
                    format!(
                        " over {steps} tokens in {engine_steps} steps = {:.3} ms/token, {:.3} ms/step ({:.3} ms/token wall, {:.1} tok/s while profiling)",
                        total * 1e3 / steps as f64,
                        total * 1e3 / engine_steps as f64,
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
                if per > 1 { "ms/token" } else { "ms/pass" },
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
                if name == "decode" && f.weight_bytes > 0 && f.seconds > 0.0 {
                    decode_gb_s.push((*fam, f.weight_bytes as f64 / f.seconds / 1e9));
                }
                report.push(json!({"phase": name, "family": fam, "launches": f.launches, "seconds": f.seconds, "weight_bytes": f.weight_bytes,
                                   "gb_per_s": if f.seconds > 0.0 { f.weight_bytes as f64 / f.seconds / 1e9 } else { 0.0 }}));
            }
        }
        // The decode launches that stream weights, by matrix.
        let _ = writeln!(
            out,
            "\ndecode, by weight matrix:\n{:<52} {:>8} {:>10} {:>10} {:>10} {:>8}",
            "launch", "per token", "us/launch", "MB/launch", "ms/token", "GB/s"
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
    let fingerprint = target::fingerprint(&text);
    let gate = decode::kernels_gate(&a, &target::local_info(&m, &artifact), k, &fingerprint, &decode_gb_s, rate.as_ref());
    let _ = writeln!(out, "\n{}", gate.line());
    if let Some(path) = &a.report {
        let mut r = json!({"suite": "kernels", "k": k.json(), "temperature": a.temperature, "full_head": a.engine.no_head_screen, "prompt_source": source,
                           "prompt_blake3_16": fingerprint, "prompt_tokens": prompt.len(), "max_tokens": a.max_tokens, "families": report,
                           "decode_by_matrix": shape_report, "gates": [gate.to_json("kernels")]});
        started.stamp().onto(r.as_object_mut().expect("an object, just above"));
        std::fs::write(path, serde_json::to_string_pretty(&r).unwrap_or_default()).map_err(|e| Fail::new(IO, format!("{}: {e}", path.display())))?;
    }
    Ok(gate)
}

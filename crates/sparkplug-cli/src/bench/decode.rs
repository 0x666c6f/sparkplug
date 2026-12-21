//! `bench --suite decode` (API_AND_CLI.md §4): one cold pass, then N warm passes of the bench
//! prompt at c1 — through the in-process engine, or over HTTP against any OpenAI-compatible
//! server, which is how the baseline is measured for a like-for-like number. Every pass and the
//! report carry the mode tag (`lossless_k0` / `speculative` / `lossy`), `mean_a`, engine-side ITL
//! and the client-side gap between events, so a K = 0 lossless number is never mixed with a
//! speculative or lossy one (ADR-007). The headline, every pass and the report also carry the
//! runtime profile the engine ran, when the target says (ADR-011).
//!
//! Which gate a run can carry follows from what ran: G-D0 at K = 0 and temperature 0 (decode-only
//! tok/s); G-D1 at K = 2 and temperature 0, G-D2 at K = 2 and temperature 0.6 (tokens ÷ wall time,
//! five warm passes of 256 tokens). A server that does not say which K it runs is held to the
//! K = 2 gates: those are the numbers the baseline is compared on.
use serde_json::{json, Map, Value};
use sparkplug_core::telemetry::Quantiles;

use super::report::{Cmp, Criterion, Gate, Section, Table, TargetInfo, Why};
use super::target::{self, Pass, Remote};
use crate::cli::BenchArgs;
use crate::fail::{Fail, Result, USAGE};
use crate::model::{self, PoolArgs};

/// G-D0, G-D1, G-D2 (SPEC.md §10).
const G_D0_TOK_S: f64 = 60.0;
const G_D1_TOK_S: f64 = 110.0;
const G_D2_TOK_S: f64 = 79.74;
/// The protocol of G-D1 and G-D2.
const GATE_WARM_PASSES: u32 = 5;
const GATE_MAX_TOKENS: u32 = 256;

fn ms(us: u64) -> String {
    format!("{:.3}", us as f64 / 1e3)
}

/// The seed of pass `i`: one per warm pass, in order; the cold pass shares the first.
fn seed_of(seeds: &[u64], pass: u32) -> u64 {
    seeds[(pass.saturating_sub(1) as usize) % seeds.len()]
}

fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = xs.collect();
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

/// What was measured, whatever measured it.
struct Measured {
    info: TargetInfo,
    passes: Vec<Pass>,
    prompt_tokens: u64,
    /// The K that ran, when the target says.
    k: Option<u8>,
    /// The mode of a target that does not tag each pass.
    mode: Option<String>,
    extra: Map<String, Value>,
    notes: Vec<String>,
}

fn local(a: &BenchArgs, text: &str, temperature: f32) -> Result<Measured> {
    let artifact = a.artifact.as_deref().ok_or_else(|| Fail::new(USAGE, "bench needs an artifact or --url"))?;
    let mut m = model::open_ready(artifact, &a.engine, &PoolArgs::single())?;
    let prompt = crate::chat::render(&m.tokenizer, None, text, None);
    let mut passes = vec![];
    for i in 0..=a.warm_passes {
        let p = target::generate_local(&m, &prompt, a.max_tokens, temperature, seed_of(&a.seeds, i))
            .map_err(|f| Fail::new(f.code, format!("bench pass {i}: {}", f.message)))?;
        passes.push(p);
    }
    m.finish_trace()?;
    let tel = m.engine.telemetry();
    let (drafted, accepted) = ([tel.mtp_drafted(0), tel.mtp_drafted(1)], [tel.mtp_accepted(0), tel.mtp_accepted(1)]);
    let rate = |p: usize| if drafted[p] > 0 { json!(accepted[p] as f64 / drafted[p] as f64) } else { Value::Null };
    let l = &m.load;
    let (pmd, payload) = (m.pmd_mapped_bytes(), m.payload_bytes());
    let mut extra = Map::new();
    extra.insert(
        "cold_start".into(),
        json!({"ready_s": m.ready_s, "residency": l.residency, "map_s": l.map_s, "populate_s": l.populate_s, "register_s": l.register_s,
               "alloc_s": l.alloc_s, "copy_s": l.copy_s, "weights_s": l.total_s, "pmd_mapped_bytes": pmd, "payload_bytes": payload,
               "timeline": m.startup.to_json()}),
    );
    extra.insert("mtp".into(), json!({"drafted": drafted, "accepted": accepted, "acceptance_by_position": [rate(0), rate(1)]}));
    // The router's route and row counters are not exported by this build.
    extra.insert("mean_active_k".into(), Value::Null);
    let notes = vec![format!(
        "cold start: ready in {:.3} s · residency {} · map {:.3} s · populate {:.3} s · register {:.3} s · alloc {:.3} s · copy {:.3} s · weights {:.3} s · {:.3} of {:.3} GiB in 2 MiB pages",
        m.ready_s,
        l.residency,
        l.map_s,
        l.populate_s,
        l.register_s,
        l.alloc_s,
        l.copy_s,
        l.total_s,
        pmd as f64 / (1u64 << 30) as f64,
        payload as f64 / (1u64 << 30) as f64
    )];
    let k = m.engine.info().effective_k(a.engine.mtp_k);
    Ok(Measured { info: target::local_info(&m, artifact), passes, prompt_tokens: prompt.len() as u64, k: Some(k), mode: None, extra, notes })
}

fn remote(a: &BenchArgs, text: &str, temperature: f32) -> Result<Measured> {
    let r = Remote::connect(a)?;
    let before = r.metrics();
    let mut passes = vec![];
    for i in 0..=a.warm_passes {
        let p = target::generate_remote(&r, text, a.max_tokens, temperature, seed_of(&a.seeds, i))
            .map_err(|f| Fail::new(f.code, format!("bench pass {i}: {}", f.message)))?;
        passes.push(p);
    }
    let after = r.metrics();
    let mode = target::mode_between(before.as_deref(), after.as_deref());
    let mut notes = vec![];
    if passes.iter().any(|p| !p.counted) {
        notes.push("the server sent no usage: tokens are counted as stream events, a lower bound when one event carries several tokens".into());
    }
    if passes.iter().any(|p| p.completion_tokens != a.max_tokens as u64) {
        notes.push(format!("not every pass produced {} tokens (the server stopped early): tok/s of such a pass is not comparable", a.max_tokens));
    }
    let mut extra = Map::new();
    if let Some(m) = after.as_deref().and_then(|t| target::metric(t, "sparkplug_mean_accepted_tokens")) {
        extra.insert("mean_accepted_tokens".into(), json!(m));
    }
    let prompt_tokens = passes.first().map_or(0, |p| p.prompt_tokens);
    Ok(Measured { info: r.info.clone(), passes, prompt_tokens, k: r.k, mode: Some(mode), extra, notes })
}

/// The gates this configuration is the protocol of.
fn gates(a: &BenchArgs, m: &Measured, temperature: f32, warm_decode: f64, warm_incl: f64) -> (Vec<Gate>, Option<String>) {
    let warm: Vec<&Pass> = m.passes.iter().skip(1).collect();
    let none_warm = warm.is_empty().then(|| Why::Protocol("no warm pass was run".into()));
    let unjudged = m.info.unjudged().or(none_warm);
    let throughput = |id: &'static str, title: &str, limit: f64| {
        let protocol = (a.warm_passes != GATE_WARM_PASSES
            || a.max_tokens != GATE_MAX_TOKENS
            || warm.iter().any(|p| p.completion_tokens != GATE_MAX_TOKENS as u64))
        .then(|| {
            Why::Protocol(format!(
                "the gate is the mean of {GATE_WARM_PASSES} warm passes of {GATE_MAX_TOKENS} tokens; this run: {} warm passes, max_tokens {}",
                a.warm_passes, a.max_tokens
            ))
        });
        Gate::new(id, title, vec![Criterion::new("tok/s incl. TTFT, warm mean", warm_incl, Cmp::AtLeast, limit, "").withheld(unjudged.clone().or(protocol))])
    };
    let greedy = temperature == 0.0;
    match m.k {
        Some(0) if greedy => {
            let c = Criterion::new("decode-only tok/s, warm mean", warm_decode, Cmp::AtLeast, G_D0_TOK_S, "").withheld(unjudged);
            (vec![Gate::new("G-D0", "exact decode ≥ 60 tok/s at c1, K = 0", vec![c])], None)
        }
        Some(2) | None if greedy => (vec![throughput("G-D1", "decode at c1 ≥ 110 tok/s incl. TTFT, K = 2, temperature 0", G_D1_TOK_S)], None),
        Some(2) | None if (temperature - 0.6).abs() < 1e-6 => (vec![throughput("G-D2", "decode at c1 ≥ 79.74 tok/s incl. TTFT, K = 2, temperature 0.6", G_D2_TOK_S)], None),
        k => (
            vec![],
            Some(format!(
                "no decode gate is judged at K = {}, temperature {temperature}: G-D0 is K = 0 at temperature 0; G-D1 and G-D2 are K = 2 at temperature 0 and 0.6",
                k.map_or("?".to_string(), |k| k.to_string())
            )),
        ),
    }
}

/// Runs the suite at one temperature; `name` is the section's (`decode`, or `decode-t0.6` as the
/// second run of `--suite all`).
pub fn run(a: &BenchArgs, temperature: f32, name: &str) -> Result<Section> {
    let (text, source) = target::bench_prompt(a)?;
    let m = if a.url.is_some() { remote(a, &text, temperature)? } else { local(a, &text, temperature)? };
    let modes: Vec<String> = m.passes.iter().filter_map(|p| p.mode.clone()).collect();
    let mode = match (&m.mode, modes.first()) {
        (Some(mode), _) => mode.clone(),
        (None, Some(first)) if modes.iter().all(|x| x == first) => first.clone(),
        (None, Some(_)) => "mixed".into(),
        (None, None) => "external".into(),
    };
    let k = m.k.map_or("?".to_string(), |k| k.to_string());
    let warm = || m.passes.iter().skip(1);
    let (warm_ttft_ms, warm_incl, warm_decode) =
        (mean(warm().map(|p| p.ttft_s * 1e3)), mean(warm().map(Pass::tok_s_incl_ttft)), mean(warm().map(Pass::decode_tok_s)));
    let mut s = Section { name: name.into(), target: m.info.clone(), mode: mode.clone(), k: m.k, ..Section::default() };
    s.headline = format!(
        "sparkplug bench · suite decode · {} · mode {mode} · k {k} · concurrency 1 · temperature {temperature} · prompt {} tokens · max_tokens {}",
        m.info.describe(),
        m.prompt_tokens,
        a.max_tokens
    );
    let mut t = Table::new(
        "",
        &[
            "pass",
            "kind",
            "mode",
            "seed",
            "ttft_ms",
            "tok_s",
            "decode_tok_s",
            "itl_p50_ms",
            "itl_p95_ms",
            "itl_p99_ms",
            "gap_p50_ms",
            "gap_p95_ms",
            "gap_p99_ms",
            "gap_max_ms",
            "mean_a",
            "host_steps",
            "cached",
            "tokens",
        ],
    );
    let mut passes = vec![];
    for (i, p) in m.passes.iter().enumerate() {
        let kind = if i == 0 { "cold" } else { "warm" };
        let pass_mode = p.mode.clone().unwrap_or_else(|| mode.clone());
        let seed = seed_of(&a.seeds, i as u32);
        let itl = p.itl.unwrap_or_default();
        let itl_ms = |us: u64| if p.itl.is_some() { ms(us) } else { "—".to_string() };
        t.push(vec![
            i.to_string(),
            kind.into(),
            pass_mode.clone(),
            seed.to_string(),
            format!("{:.3}", p.ttft_s * 1e3),
            format!("{:.1}", p.tok_s_incl_ttft()),
            format!("{:.1}", p.decode_tok_s()),
            itl_ms(itl.p50),
            itl_ms(itl.p95),
            itl_ms(itl.p99),
            ms(p.gap.p50),
            ms(p.gap.p95),
            ms(p.gap.p99),
            ms(p.gap.max),
            p.mean_a.map_or("—".to_string(), |x| format!("{x:.2}")),
            p.host_steps.map_or("—".to_string(), |x| x.to_string()),
            p.cached_tokens.to_string(),
            p.completion_tokens.to_string(),
        ]);
        passes.push(json!({
            "pass": i, "kind": kind, "mode": pass_mode, "runtime_profile": m.info.runtime_profile, "k": m.k, "seed": seed, "cache": p.cache,
            "finish": p.finish,
            "prompt_tokens": p.prompt_tokens, "cached_tokens": p.cached_tokens, "completion_tokens": p.completion_tokens, "tokens_counted": p.counted,
            "ttft_ms": p.ttft_s * 1e3, "total_s": p.total_s, "tok_s_incl_ttft": p.tok_s_incl_ttft(), "decode_tok_s": p.decode_tok_s(),
            "mean_a": p.mean_a, "itl_us": p.itl.as_ref().map(target::quantiles_json), "event_gap_us": target::quantiles_json(&p.gap),
            "prefill_s": p.prefill_s, "queue_wait_s": p.queue_wait_s, "host_sampled_steps": p.host_steps,
            "step_graphs_captured": p.graphs.map(|g| g.0), "graph_capture_us": p.graphs.map(|g| g.1), "graph_programs": p.graphs.map(|g| g.2),
        }));
    }
    s.tables.push(t);
    s.notes = m.notes.clone();
    s.notes.push(format!(
        "warm mean ({} passes, mode {mode}): ttft {warm_ttft_ms:.3} ms, {warm_incl:.1} tok/s incl. TTFT, {warm_decode:.1} decode tok/s",
        a.warm_passes
    ));
    if let Some(g) = graphs_note(&m.passes) {
        s.notes.push(g);
    }
    let (gates, no_gate) = gates(a, &m, temperature, warm_decode, warm_incl);
    s.gates = gates;
    s.notes.extend(no_gate);
    let b = &mut s.body;
    b.insert("concurrency".into(), json!(1));
    b.insert("temperature".into(), json!(temperature));
    b.insert("seeds".into(), json!(a.seeds));
    b.insert("prompt_source".into(), json!(source));
    b.insert("prompt_blake3_16".into(), json!(target::fingerprint(&text)));
    b.insert("prompt_tokens".into(), json!(m.prompt_tokens));
    b.insert("max_tokens".into(), json!(a.max_tokens));
    b.insert("warm_passes".into(), json!(a.warm_passes));
    b.insert("passes".into(), json!(passes));
    b.insert("warm_mean".into(), json!({"ttft_ms": warm_ttft_ms, "tok_s_incl_ttft": warm_incl, "decode_tok_s": warm_decode}));
    b.insert("lossless_k0".into(), json!(mode == "lossless_k0"));
    for (key, v) in m.extra {
        b.insert(key, v);
    }
    if a.warm_passes > 0 {
        s.metric("warm.tok_s_incl_ttft", warm_incl);
        s.metric("warm.decode_tok_s", warm_decode);
        s.metric("warm.ttft_ms", warm_ttft_ms);
        let worst = |f: fn(&Quantiles) -> u64| warm().map(|p| f(&p.gap)).max().unwrap_or(0) as f64 / 1e3;
        s.metric("warm.gap_p99_ms_worst", worst(|q| q.p99));
        s.metric("warm.gap_max_ms", worst(|q| q.max));
    }
    if let Some(cold) = m.passes.first() {
        s.metric("cold.ttft_ms", cold.ttft_s * 1e3);
        s.metric("cold.tok_s_incl_ttft", cold.tok_s_incl_ttft());
    }
    Ok(s)
}

/// What the passes captured and replayed as step graphs (in-process only; nothing with
/// `--precapture none` or on a backend that does not capture).
fn graphs_note(passes: &[target::Pass]) -> Option<String> {
    let (mut captured, mut us, mut replayed) = (0u64, 0u64, 0u64);
    for g in passes.iter().filter_map(|p| p.graphs) {
        captured += g.0;
        us += g.1;
        replayed += g.2;
    }
    let first = passes.first().and_then(|p| p.graphs)?;
    Some(if captured == 0 && replayed == 0 {
        "step graphs: none (every step launched kernel by kernel)".to_string()
    } else {
        format!(
            "step graphs: {captured} captured on first use in {:.3} ms ({} of them in the cold pass), {replayed} step programs replayed",
            us as f64 / 1e3,
            first.0
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::report::Verdict;
    use clap::Parser;

    fn args(extra: &[&str]) -> BenchArgs {
        let mut argv = vec!["sparkplug", "bench", "--url", "http://x", "--suite", "decode"];
        argv.extend_from_slice(extra);
        match crate::cli::Cli::parse_from(argv).command {
            crate::cli::Command::Bench(a) => a,
            _ => unreachable!(),
        }
    }

    fn measured(k: Option<u8>, judged: bool, warm: usize, tokens: u64) -> Measured {
        let pass = Pass { completion_tokens: tokens, ttft_s: 0.1, total_s: 2.0, counted: true, ..Pass::default() };
        Measured {
            info: TargetInfo { judged, ..TargetInfo::default() },
            passes: vec![pass; warm + 1],
            prompt_tokens: 100,
            k,
            mode: None,
            extra: Map::new(),
            notes: vec![],
        }
    }

    #[test]
    fn seeds_go_to_the_warm_passes_in_order() {
        let seeds = [42, 43, 44, 45, 46];
        assert_eq!((0..=6).map(|i| seed_of(&seeds, i)).collect::<Vec<_>>(), [42, 42, 43, 44, 45, 46, 42]);
        assert_eq!(seed_of(&[7], 3), 7);
    }

    #[test]
    fn the_gate_follows_from_what_ran() {
        let a = args(&[]);
        let id = |m: &Measured, t: f32, decode: f64, incl: f64| {
            let (g, note) = gates(&a, m, t, decode, incl);
            (g.first().map(|g| (g.id, g.verdict())), note.is_some())
        };
        // K = 0, greedy: the decode-only gate.
        assert_eq!(id(&measured(Some(0), true, 5, 256), 0.0, 61.0, 50.0), (Some(("G-D0", Verdict::Pass)), false));
        assert_eq!(id(&measured(Some(0), true, 5, 256), 0.0, 59.0, 500.0), (Some(("G-D0", Verdict::Fail)), false));
        assert_eq!(id(&measured(Some(0), false, 5, 256), 0.0, 1e6, 1e6), (Some(("G-D0", Verdict::NotJudged)), false), "the reference backend");
        // K = 2, or a server that does not say: tokens ÷ wall time.
        assert_eq!(id(&measured(Some(2), true, 5, 256), 0.0, 0.0, 110.0), (Some(("G-D1", Verdict::Pass)), false));
        assert_eq!(id(&measured(None, true, 5, 256), 0.0, 500.0, 92.94), (Some(("G-D1", Verdict::Fail)), false), "the baseline's number");
        assert_eq!(id(&measured(None, true, 5, 256), 0.6, 0.0, 79.74), (Some(("G-D2", Verdict::Pass)), false));
        // Sampling at K = 0, or any other temperature: a number, no gate.
        assert_eq!(id(&measured(Some(0), true, 5, 256), 0.6, 61.0, 61.0), (None, true));
        assert_eq!(id(&measured(Some(2), true, 5, 256), 0.3, 61.0, 61.0), (None, true));
        assert_eq!(id(&measured(Some(1), true, 5, 256), 0.0, 61.0, 61.0), (None, true));
    }

    #[test]
    fn a_throughput_gate_needs_its_protocol() {
        let fast = |a: &BenchArgs, m: &Measured| gates(a, m, 0.0, 500.0, 500.0).0.remove(0);
        // A pass that stopped early, fewer passes, fewer tokens: the number is not the gate's.
        assert_eq!(fast(&args(&[]), &measured(Some(2), true, 5, 200)).verdict(), Verdict::NotJudged);
        assert_eq!(fast(&args(&["--warm-passes", "2"]), &measured(Some(2), true, 2, 256)).verdict(), Verdict::NotJudged);
        let short = fast(&args(&["--max-tokens", "64"]), &measured(Some(2), true, 5, 64));
        assert!(short.line().contains("not judged (the gate is the mean of 5 warm passes of 256 tokens"), "{}", short.line());
        // G-D0 has no pass count, but it needs a warm pass.
        let none = gates(&args(&["--warm-passes", "0"]), &measured(Some(0), true, 0, 256), 0.0, 0.0, 0.0).0.remove(0);
        assert_eq!(none.verdict(), Verdict::NotJudged);
    }
}

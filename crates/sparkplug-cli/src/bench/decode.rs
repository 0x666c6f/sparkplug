//! `bench --suite decode` (API_AND_CLI.md §4): one cold pass, then N warm passes of the bench
//! prompt at c1 — through the in-process engine, or over HTTP against any OpenAI-compatible
//! server, which is how the baseline is measured for a like-for-like number. Every pass and the
//! report carry the mode tag (`lossless_k0` / `speculative` / `lossy`), `mean_a`, engine-side ITL
//! and the client-side gap between events, so a K = 0 lossless number is never mixed with a
//! speculative or lossy one (ADR-007). The headline, every pass and the report also carry the
//! runtime profile the engine ran, when the target says (ADR-011).
//!
//! Which gate a run can carry follows from what ran: G-D0 at K = 0 and temperature 0 (decode-only
//! tok/s); G-D1 at temperature 0 and G-D2 at 0.6 (tokens ÷ wall time), at K = 2 or at the K the engine
//! chooses ([`super::k`], which also makes K an axis of this suite).
//! Whether it is judged follows from the protocol: five warm passes of 256 tokens with the seeds
//! 42–46 on the gate's own prompt, known by its fingerprint, in the mode its K names. A run that
//! leaves the protocol in anything, or a server that does not say (the baseline's says neither its
//! K nor its model), is measured and not judged.
//!
//! G-D0 has two halves. This suite measures its rate and never its kernel bandwidths, so it can fail
//! the gate and not pass it: `bench --suite kernels --gate` runs both ([`kernels_gate`]).
use std::sync::atomic::Ordering::Relaxed;

use serde_json::{json, Map, Value};
use sparkplug_core::ids::TokenId;
use sparkplug_core::telemetry::Quantiles;
use sparkplug_core::tokenizer::Tokenizer;

use super::k::{self, K};
use super::off_default;
use super::prefill::CACHE_GRAIN;
use super::report::{Cmp, Criterion, Gate, Section, Table, TargetInfo, Why};
use super::room::Room;
use super::target::{self, Drafts, Pass, Remote};
use crate::cli::BenchArgs;
use crate::fail::{Fail, Result, USAGE};
use crate::model::PoolArgs;

/// G-D0, G-D1, G-D2 (SPEC.md §10).
const G_D0_TOK_S: f64 = 60.0;
const G_D0_GB_S: f64 = 200.0;
const G_D1_TOK_S: f64 = 110.0;
const G_D2_TOK_S: f64 = 79.74;
/// The kernel families whose bandwidth G-D0 names: the linears, the routed experts, the heads.
const G_D0_FAMILIES: [&str; 3] = ["K03", "K06", "K13"];
/// The protocol the three share: what the suite runs unless it is told otherwise.
const GATE_WARM_PASSES: u32 = 5;
const GATE_MAX_TOKENS: u32 = 256;
const GATE_SEEDS: [u64; 5] = [42, 43, 44, 45, 46];
/// G-D0's criterion on the rate, whichever suite judges it.
const G_D0_RATE: &str = "decode-only tok/s, warm mean";

/// The prompt a gate is measured on, by its fingerprint: how many drafts a prompt gets accepted
/// moves the rate by a quarter, so a rate on another prompt is not the gate's.
struct GatePrompt {
    blake3_16: &'static str,
    /// Which one it is and how to ask for it.
    is: &'static str,
}

/// The built-in prompt ([`target::BENCH_PROMPT`]): G-D0's.
const BENCH: GatePrompt = GatePrompt { blake3_16: "313e198cb491baa8", is: "the built-in one" };
/// The prompt of the baseline's 92.94 tok/s at c1, G-D1's and G-D2's: suite prompt 0 of the study,
/// which `prod-bench prompt --suite 0` also prints.
const BASELINE_C1: GatePrompt =
    GatePrompt { blake3_16: "c1ee811437de8471", is: "the baseline's at c1 (--prompt-file crates/sparkplug-cli/src/bench/baseline_c1.txt)" };

fn ms(us: u64) -> String {
    format!("{:.3}", us as f64 / 1e3)
}

/// The seed of pass `i`: one per warm pass, in order; the cold pass shares the first.
fn seed_of(seeds: &[u64], pass: u32) -> u64 {
    seeds[(pass.saturating_sub(1) as usize) % seeds.len()]
}

/// Not a number if there are none.
fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = xs.collect();
    v.iter().sum::<f64>() / v.len() as f64
}

/// What was measured, whatever measured it.
struct Measured {
    info: TargetInfo,
    passes: Vec<Pass>,
    prompt_tokens: u64,
    timed_input_ids: Option<Vec<TokenId>>,
    /// The K that ran, when the target says.
    k: Option<K>,
    /// The steps it took and their drafts, when the target counts them.
    drafts: Option<Drafts>,
    /// The modes its requests ran in, each once; none for a target that does not say.
    modes: Vec<String>,
    extra: Map<String, Value>,
    notes: Vec<String>,
    lost: Option<Fail>,
}

fn local(a: &BenchArgs, asked: Option<K>, text: &str, temperature: f32, room: &mut Room) -> Result<Measured> {
    let artifact = a.artifact.as_deref().ok_or_else(|| Fail::new(USAGE, "bench needs an artifact or --url"))?;
    let mut m = room.open(artifact, &a.engine, &PoolArgs::single())?;
    let prompt = crate::chat::render(&m.tokenizer, None, text, None);
    let mut passes = vec![];
    for i in 0..=a.warm_passes {
        let p = target::generate_local_with_evidence(&m, &prompt, a.max_tokens, temperature, seed_of(&a.seeds, i), a.record_decode_evidence)
            .map_err(|f| Fail::new(f.code, format!("bench pass {i}: {}", f.message)))?;
        passes.push(p);
    }
    let lost = m.finish_trace().err();
    let l = &m.load;
    let (pmd, payload) = (m.pmd_mapped_bytes(), m.payload_bytes());
    let mut extra = Map::new();
    extra.insert(
        "cold_start".into(),
        json!({"ready_s": m.ready_s, "residency": l.residency, "map_s": l.map_s, "populate_s": l.populate_s, "register_s": l.register_s,
               "alloc_s": l.alloc_s, "copy_s": l.copy_s, "check_s": l.check_s, "weights_s": l.total_s, "pmd_mapped_bytes": pmd, "payload_bytes": payload,
               "timeline": m.startup.to_json()}),
    );
    // The trunk's routers add up in every decode step of the passes; `null` where they counted nothing.
    let live = &m.engine.telemetry().live;
    extra.insert("mean_active_k".into(), json!(target::mean_active_k(live.routes.load(Relaxed), live.routed_rows.load(Relaxed))));
    let mut notes = vec![format!(
        "cold start: ready in {:.3} s · residency {} · map {:.3} s · populate {:.3} s · register {:.3} s · alloc {:.3} s · copy {:.3} s · check {:.3} s · weights {:.3} s · {:.3} of {:.3} GiB in 2 MiB pages",
        m.ready_s,
        l.residency,
        l.map_s,
        l.populate_s,
        l.register_s,
        l.alloc_s,
        l.copy_s,
        l.check_s,
        l.total_s,
        pmd as f64 / (1u64 << 30) as f64,
        payload as f64 / (1u64 << 30) as f64
    )];
    if m.tokenizer.special("[MODEL_SETTINGS]").is_some() {
        notes.push(
            "in-process the prompt carries no [MODEL_SETTINGS] block; a server adds one, so the same text is 12 tokens longer over HTTP and its rates are not quite these"
                .into(),
        );
    }
    let (wanted, k) = (K::of(&a.engine), K::of(&a.engine).on(m.engine.info().max_k));
    if asked.is_some() && k != wanted {
        notes.push(format!("asked for K = {wanted}: this artifact and backend run K = {k}"));
    }
    let mut modes: Vec<String> = vec![];
    for mode in passes.iter().filter_map(|p| p.mode.as_ref()) {
        if !modes.contains(mode) {
            modes.push(mode.clone());
        }
    }
    let drafts = Drafts::of(m.engine.telemetry());
    Ok(Measured {
        info: target::local_info(&m, artifact),
        passes,
        prompt_tokens: prompt.len() as u64,
        timed_input_ids: a.record_decode_evidence.then_some(prompt),
        k: Some(k),
        drafts,
        modes,
        extra,
        notes,
        lost,
    })
}

fn remote(a: &BenchArgs, asked: Option<K>, text: &str, temperature: f32) -> Result<Measured> {
    let r = Remote::connect(a)?;
    let before = r.metrics();
    let mut passes = vec![];
    for i in 0..=a.warm_passes {
        let p = target::generate_remote(&r, text, a.max_tokens, temperature, seed_of(&a.seeds, i), asked)
            .map_err(|f| Fail::new(f.code, format!("bench pass {i}: {}", f.message)))?;
        passes.push(p);
    }
    let after = r.metrics();
    let modes = target::modes_between(before.as_deref(), after.as_deref());
    let mut notes = vec![];
    if passes.iter().any(|p| !p.counted) {
        notes.push("the server sent no usage: tokens are counted as stream events, a lower bound when one event carries several tokens".into());
    }
    if passes.iter().any(|p| p.completion_tokens != a.max_tokens as u64) {
        notes.push(format!("not every pass produced {} tokens (the server stopped early): tok/s of such a pass is not comparable", a.max_tokens));
    }
    let unseen = passes.iter().filter(|p| p.ttft_unseen).count();
    if unseen > 0 {
        notes.push(format!("{unseen} pass(es) streamed no text, so their TTFT is the time to the end of the answer"));
    }
    let mut extra = Map::new();
    // Of the steps of these passes, on a server that nobody else asks meanwhile.
    if let Some(m) = target::mean_a_between(before.as_deref(), after.as_deref()) {
        extra.insert("mean_accepted_tokens".into(), json!(m));
    }
    if let Some(k) = target::mean_active_k_between(before.as_deref(), after.as_deref()) {
        extra.insert("mean_active_k".into(), json!(k));
    }
    // The K the server drafted at while the passes ran, where it counts its steps, else the K it says it runs.
    let drafts = target::drafts_between(before.as_deref(), after.as_deref());
    let k = k::of_run(asked.or(r.k), drafts.map(|d| d.k()), 1);
    if let (Some(wanted), Some(ran)) = (asked.or(r.k), k) {
        if ran != wanted {
            let who = if asked.is_some() { "the requests asked for" } else { "the server says it runs" };
            notes.push(format!("{who} K = {wanted}, and its counters show it drafted at K = {ran}"));
        }
    }
    let prompt_tokens = passes.first().map_or(0, |p| p.prompt_tokens);
    Ok(Measured { info: r.info.clone(), passes, prompt_tokens, timed_input_ids: None, k, drafts, modes, extra, notes, lost: None })
}

/// G-D0 out of its two halves: a rate of the decode suite and the bandwidths of the kernels suite.
fn g_d0(rate: Criterion, bandwidth: Vec<Criterion>) -> Gate {
    let title = "exact decode at c1 (K = 0, full head, eager): ≥ 60 tok/s decode-only, and K03, K06 and K13 at ≥ 200 GB/s";
    Gate::new("G-D0", title, std::iter::once(rate).chain(bandwidth).collect())
}

/// What a run of this configuration and prompt did that G-D0 does not, in either of its halves.
fn off_g_d0(a: &BenchArgs, prompt: &str) -> Vec<String> {
    let mut off: Vec<String> = off_default(&a.engine, &["--mtp-k", "--no-head-screen", "--precapture"], &[]).into_iter().collect();
    if prompt != BENCH.blake3_16 {
        off.push(BENCH.not(prompt));
    }
    if !a.engine.no_head_screen {
        off.push("the gate runs the full head (--no-head-screen)".into());
    }
    off
}

impl GatePrompt {
    fn not(&self, ran: &str) -> String {
        format!("the gate's prompt is {}, BLAKE3 {}; this run's is {ran}", self.is, self.blake3_16)
    }
}

/// G-D0 as `bench --suite kernels` judges it: `gb_s` is the bandwidth of each family's launches while
/// decoding, `decode` the decode suite run for the gate's rate, if it was.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub fn kernels_gate(a: &BenchArgs, info: &TargetInfo, k: K, prompt: &str, gb_s: &[(&str, f64)], decode: Option<&Section>) -> Gate {
    let mut off = vec![];
    if k != K::Fixed(0) || a.temperature != 0.0 {
        off.push(format!("the gate is K = 0 at temperature 0 (--mtp-k 0), this profile K = {k} at {}", a.temperature));
    }
    if a.max_tokens != GATE_MAX_TOKENS {
        off.push(format!("the gate decodes {GATE_MAX_TOKENS} tokens, this profile {}", a.max_tokens));
    }
    off.extend(off_g_d0(a, prompt));
    let why = info.withheld(off);
    let bandwidth = G_D0_FAMILIES.iter().map(|f| {
        let measured = gb_s.iter().find(|(family, _)| family == f).map(|x| x.1);
        let missing = measured.is_none().then(|| Why::Protocol(format!("no launch of {f} was profiled")));
        Criterion::new(format!("{f} while decoding"), measured.unwrap_or(f64::NAN), Cmp::AtLeast, G_D0_GB_S, "GB/s").withheld(why.clone().or(missing))
    });
    let rate = decode.and_then(|s| s.gates.iter().find(|g| g.id == "G-D0")).and_then(|g| g.criteria.first()).cloned().unwrap_or_else(|| {
        let not_run = Why::Protocol("the decode suite measures its rate, and --gate runs both".into());
        Criterion::new(G_D0_RATE, f64::NAN, Cmp::AtLeast, G_D0_TOK_S, "").withheld(Some(why.clone().unwrap_or(not_run)))
    });
    g_d0(rate, bandwidth.collect())
}

/// A run as its gates see it.
struct Ran<'a> {
    a: &'a BenchArgs,
    m: &'a Measured,
    temperature: f32,
    /// The fingerprint of its prompt.
    prompt: &'a str,
    /// Warm means: tokens after the first ÷ the time after it, and tokens ÷ wall time.
    decode_tok_s: f64,
    incl_tok_s: f64,
}

impl Ran<'_> {
    /// What the run did that no decode gate does.
    fn off(&self) -> Vec<String> {
        let (a, warm) = (self.a, self.m.passes.iter().skip(1));
        let mut off = vec![];
        if a.warm_passes != GATE_WARM_PASSES || a.max_tokens != GATE_MAX_TOKENS {
            let of = format!("{} of {}", a.warm_passes, a.max_tokens);
            off.push(format!("the gate is the mean of {GATE_WARM_PASSES} warm passes of {GATE_MAX_TOKENS} tokens, this run {of}"));
        } else if let Some(p) = warm.clone().find(|p| p.completion_tokens != GATE_MAX_TOKENS as u64) {
            off.push(format!("a warm pass stopped at {} of {GATE_MAX_TOKENS} tokens", p.completion_tokens));
        }
        if warm.clone().any(|p| !p.counted) {
            off.push("the server does not count the tokens it sends".into());
        }
        match self.m.k {
            None => off.push("the server does not say which K it runs".into()),
            Some(K::Auto) if self.m.drafts.is_none() => off.push("the engine chose K, and no counter of its steps says which".into()),
            Some(_) => {}
        }
        let (k, modes) = (self.m.k.unwrap_or(k::GATE_K), &self.m.modes);
        if modes.is_empty() {
            off.push("the server does not say in which mode it answered".into());
        } else if !modes.iter().all(|m| k.allows_mode(m)) {
            let own = ["speculative", "lossless_k0"].into_iter().filter(|m| k.allows_mode(m)).collect::<Vec<_>>().join(" or ");
            off.push(format!("the gate's mode is {own}, this run's {}", modes.join(" and ")));
        }
        off
    }

    /// G-D1 or G-D2: tokens ÷ wall time at the K a speculating engine is judged at.
    fn throughput(&self, id: &'static str, temperature: f32, limit: f64) -> Gate {
        let title = format!("decode at c1 ≥ {limit} tok/s incl. TTFT, K = {}, temperature {temperature}", self.m.k.unwrap_or(k::GATE_K));
        let mut off = self.off();
        if self.prompt != BASELINE_C1.blake3_16 {
            off.push(BASELINE_C1.not(self.prompt));
        }
        if self.a.seeds != GATE_SEEDS {
            off.push(format!("the gate's seeds are 42 to 46, this run's {:?}", self.a.seeds));
        }
        if self.a.url.is_none() {
            off.extend(off_default(&self.a.engine, &[], &[]));
        }
        let c = Criterion::new("tok/s incl. TTFT, warm mean", self.incl_tok_s, Cmp::AtLeast, limit, "");
        Gate::new(id, title, vec![c.withheld(self.m.info.withheld(off))])
    }

    /// The half of G-D0 this suite measures; the other one is reported as not measured.
    fn exact(&self) -> Gate {
        let mut off = self.off();
        if self.a.url.is_some() {
            off.push("a server does not say which head ran, nor how its steps were launched: G-D0 is judged on the artifact".into());
        } else {
            off.extend(off_g_d0(self.a, self.prompt));
            if self.m.passes.iter().any(|p| p.graphs.is_none_or(|(captured, _, replayed)| captured + replayed > 0)) {
                off.push("the gate launches every step kernel by kernel (--precapture none), and this run replayed step graphs".into());
            }
        }
        let rate = Criterion::new(G_D0_RATE, self.decode_tok_s, Cmp::AtLeast, G_D0_TOK_S, "").withheld(self.m.info.withheld(off));
        let elsewhere = Why::Protocol("`bench --suite kernels --gate` measures its bandwidths and judges it whole".into());
        let bandwidth = Criterion::new("K03, K06 and K13 while decoding", f64::NAN, Cmp::AtLeast, G_D0_GB_S, "GB/s");
        g_d0(rate, vec![bandwidth.withheld(self.m.info.unjudged().filter(|w| *w == Why::Backend).or(Some(elsewhere)))])
    }

    /// The gate this configuration can carry, or why it carries none.
    fn gates(&self) -> (Vec<Gate>, Option<String>) {
        match self.m.k {
            Some(K::Fixed(0)) if self.temperature == 0.0 => (vec![self.exact()], None),
            k if k.is_none_or(K::is_gated) && self.temperature == 0.0 => (vec![self.throughput("G-D1", 0.0, G_D1_TOK_S)], None),
            k if k.is_none_or(K::is_gated) && (self.temperature - 0.6).abs() < 1e-6 => (vec![self.throughput("G-D2", 0.6, G_D2_TOK_S)], None),
            k => (
                vec![],
                Some(format!(
                    "no decode gate is judged at K = {}, temperature {}: G-D0 is K = 0 at temperature 0; G-D1 and G-D2 are K = 2, or the engine's choice, at temperature 0 and 0.6",
                    k::show(k),
                    self.temperature
                )),
            ),
        }
    }
}

/// Runs the suite at one temperature; `name` is the section's (`decode`, or `decode-t0.6` as the
/// second run of `--suite all`). `asked` is a K of the axis, which a request to a server names; the
/// engine in process was given it by `a`.
pub fn run(a: &BenchArgs, asked: Option<K>, temperature: f32, name: &str, room: &mut Room) -> Result<Section> {
    let (text, source) = target::bench_prompt(a)?;
    let m = if a.url.is_some() { remote(a, asked, &text, temperature)? } else { local(a, asked, &text, temperature, room)? };
    let mode = target::mode_of(&m.modes);
    let k = k::show(m.k);
    let warm = || m.passes.iter().skip(1);
    let (warm_ttft_ms, warm_incl, warm_decode) =
        (mean(warm().map(|p| p.ttft_s * 1e3)), mean(warm().map(Pass::tok_s_incl_ttft)), mean(warm().map(Pass::decode_tok_s)));
    let mut s = Section { name: name.into(), target: m.info.clone(), mode: mode.clone(), k: m.k, lost: m.lost.clone(), ..Section::default() };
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
    // A server that has seen the prompt before, or an engine with a cache on the SSD, does not prefill it again.
    let cold = m.passes.first().filter(|p| p.cached_tokens < CACHE_GRAIN);
    for (i, p) in m.passes.iter().enumerate() {
        let kind = match i {
            0 if cold.is_some() => "cold",
            0 => "first",
            _ => "warm",
        };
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
        let mut row = json!({
            "pass": i, "kind": kind, "mode": pass_mode, "runtime_profile": m.info.runtime_profile, "k": m.k.map(K::json), "seed": seed, "cache": p.cache,
            "finish": p.finish,
            "prompt_tokens": p.prompt_tokens, "cached_tokens": p.cached_tokens, "completion_tokens": p.completion_tokens, "tokens_counted": p.counted,
            "ttft_ms": p.ttft_s * 1e3, "total_s": p.total_s, "tok_s_incl_ttft": p.tok_s_incl_ttft(), "decode_tok_s": p.decode_tok_s(),
            "mean_a": p.mean_a, "itl_us": p.itl.as_ref().map(target::quantiles_json), "event_gap_us": target::quantiles_json(&p.gap),
            "prefill_s": p.prefill_s, "queue_wait_s": p.queue_wait_s, "host_sampled_steps": p.host_steps,
            "step_graphs_captured": p.graphs.map(|g| g.0), "graph_capture_us": p.graphs.map(|g| g.1), "graph_programs": p.graphs.map(|g| g.2),
        });
        if let Some(evidence) = &p.decode_evidence {
            row["timed_ids"] = json!(evidence.ids);
            row["decode_window_unix_ns"] = json!(evidence.window_unix_ns);
        }
        passes.push(row);
    }
    s.tables.push(t);
    s.notes = m.notes.clone();
    if a.warm_passes > 0 {
        s.notes.push(format!(
            "warm mean ({} passes, mode {mode}): ttft {warm_ttft_ms:.3} ms, {warm_incl:.1} tok/s incl. TTFT, {warm_decode:.1} decode tok/s",
            a.warm_passes
        ));
    } else {
        s.notes.push("no warm pass was run (--warm-passes 0), so there is no warm mean".into());
    }
    if let (None, Some(first)) = (cold, m.passes.first()) {
        s.notes.push(format!(
            "no pass was cold: {} of the {} prompt tokens of the first one came from the prefix cache, so there is no cold TTFT",
            first.cached_tokens, first.prompt_tokens
        ));
    }
    if let (Some(K::Auto), Some(d)) = (m.k, m.drafts) {
        s.notes.push(format!("the engine chose K: {:.2} drafts a step", d.per_step()));
    }
    if let Some(g) = graphs_note(&m.passes) {
        s.notes.push(g);
    }
    let prompt = target::fingerprint(&text);
    let ran = Ran { a, m: &m, temperature, prompt: &prompt, decode_tok_s: warm_decode, incl_tok_s: warm_incl };
    let (gates, no_gate) = ran.gates();
    s.gates = gates;
    s.notes.extend(no_gate);
    let b = &mut s.body;
    b.insert("concurrency".into(), json!(1));
    b.insert("temperature".into(), json!(temperature));
    b.insert("seeds".into(), json!(a.seeds));
    b.insert("prompt_source".into(), json!(source));
    b.insert("prompt_blake3_16".into(), json!(prompt));
    b.insert("prompt_tokens".into(), json!(m.prompt_tokens));
    b.insert("max_tokens".into(), json!(a.max_tokens));
    b.insert("warm_passes".into(), json!(a.warm_passes));
    b.insert("passes".into(), json!(passes));
    if let Some(input) = &m.timed_input_ids {
        b.insert("timed_input_ids".into(), json!(input));
    }
    b.insert("warm_mean".into(), json!({"ttft_ms": warm_ttft_ms, "tok_s_incl_ttft": warm_incl, "decode_tok_s": warm_decode}));
    b.insert("lossless_k0".into(), json!(mode == "lossless_k0"));
    if let Some(d) = m.drafts {
        b.insert("mtp".into(), d.to_json());
    }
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
    if let Some(cold) = cold {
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

    /// `--url` when it is the first of `extra`, else the artifact.
    fn args(extra: &[&str]) -> BenchArgs {
        let mut argv = vec!["sparkplug", "bench", "--suite", "decode"];
        if extra.first() != Some(&"--url") {
            argv.push("x.splug");
        }
        argv.extend_from_slice(extra);
        match crate::cli::Cli::parse_from(argv).command {
            crate::cli::Command::Bench(a) => a,
            _ => unreachable!(),
        }
    }

    /// Five warm passes of 256 tokens at K = `k`, on the artifact the gates are measured on.
    fn measured(k: Option<u8>) -> Measured {
        let modes = vec![if k == Some(0) { "lossless_k0" } else { "speculative" }.to_string()];
        let pass = Pass { completion_tokens: 256, ttft_s: 0.1, total_s: 2.0, counted: true, graphs: Some((0, 0, 0)), ..Pass::default() };
        let (k, info) = (k.map(K::Fixed), TargetInfo::of_the_gates());
        Measured {
            info,
            passes: vec![pass; 6],
            prompt_tokens: 100,
            timed_input_ids: None,
            k,
            drafts: None,
            modes,
            extra: Map::new(),
            notes: vec![],
            lost: None,
        }
    }

    /// `decode` and `incl` tok/s on the prompt with this fingerprint.
    fn judge(a: &BenchArgs, m: &Measured, temperature: f32, prompt: &GatePrompt, decode: f64, incl: f64) -> (Option<Gate>, bool) {
        let ran = Ran { a, m, temperature, prompt: prompt.blake3_16, decode_tok_s: decode, incl_tok_s: incl };
        let (gates, note) = ran.gates();
        assert!(gates.len() < 2);
        (gates.into_iter().next(), note.is_some())
    }

    #[test]
    fn seeds_go_to_the_warm_passes_in_order() {
        let seeds = [42, 43, 44, 45, 46];
        assert_eq!((0..=6).map(|i| seed_of(&seeds, i)).collect::<Vec<_>>(), [42, 42, 43, 44, 45, 46, 42]);
        assert_eq!(seed_of(&[7], 3), 7);
    }

    #[test]
    fn the_prompts_of_the_gates_are_pinned() {
        assert_eq!(target::fingerprint(target::BENCH_PROMPT), BENCH.blake3_16, "another text is another gate: its rates do not compare");
        let text = include_str!("baseline_c1.txt");
        assert_eq!((text.len(), target::fingerprint(text).as_str()), (12_478, BASELINE_C1.blake3_16));
        assert_eq!(args(&[]).seeds, GATE_SEEDS, "the suite's defaults are the gates' protocol");
        assert_eq!((args(&[]).warm_passes, args(&[]).max_tokens), (GATE_WARM_PASSES, GATE_MAX_TOKENS));
    }

    #[test]
    fn the_gate_follows_from_what_ran() {
        let a = args(&[]);
        let id = |m: &Measured, t: f32, incl: f64| {
            let (g, note) = judge(&a, m, t, &BASELINE_C1, 0.0, incl);
            (g.map(|g| (g.id, g.verdict())), note)
        };
        // K = 2: tokens ÷ wall time.
        assert_eq!(id(&measured(Some(2)), 0.0, 110.0), (Some(("G-D1", Verdict::Pass)), false));
        assert_eq!(id(&measured(Some(2)), 0.0, 108.1), (Some(("G-D1", Verdict::Fail)), false), "2762403");
        assert_eq!(id(&measured(Some(2)), 0.6, 79.74), (Some(("G-D2", Verdict::Pass)), false));
        assert_eq!(id(&measured(Some(2)), 0.6, 79.7), (Some(("G-D2", Verdict::Fail)), false));
        // Sampling at K = 0, or any other K or temperature: a number, no gate.
        assert_eq!(id(&measured(Some(0)), 0.6, 500.0), (None, true));
        assert_eq!(id(&measured(Some(2)), 0.3, 500.0), (None, true));
        assert_eq!(id(&measured(Some(1)), 0.0, 500.0), (None, true));
        // The reference backend, before anything else that is off.
        let mut reference = measured(Some(2));
        reference.info.judged = false;
        reference.passes[3].counted = false;
        assert_eq!(judge(&a, &reference, 0.0, &BENCH, 1e6, 1e6).0.unwrap().why(), Some(Why::Backend));
    }

    /// They promise a rate, not a K: where the engine chooses, its users get what it chose.
    #[test]
    fn the_throughput_gates_are_judged_on_the_k_the_engine_chooses() {
        let chosen = |change: &dyn Fn(&mut Measured)| {
            let mut m = measured(None);
            (m.k, m.drafts) = (Some(K::Auto), Some(Drafts { steps: 100, drafted: [90, 40, 0, 0, 0, 0, 0], accepted: [70, 20, 0, 0, 0, 0, 0] }));
            change(&mut m);
            m
        };
        let at = |m: &Measured, t: f32, incl: f64| judge(&args(&[]), m, t, &BASELINE_C1, 0.0, incl).0.unwrap();
        let g = at(&chosen(&|_| ()), 0.0, 115.0);
        assert_eq!((g.verdict(), g.title.as_str()), (Verdict::Pass, "decode at c1 ≥ 110 tok/s incl. TTFT, K = auto, temperature 0"));
        assert_eq!((at(&chosen(&|_| ()), 0.0, 109.0).verdict(), at(&chosen(&|_| ()), 0.6, 80.0).verdict()), (Verdict::Fail, Verdict::Pass));
        assert_eq!(at(&chosen(&|m| m.modes.push("lossless_k0".into())), 0.0, 115.0).verdict(), Verdict::Pass, "some requests took no draft");
        let lossy = at(&chosen(&|m| m.modes.push("lossy".into())), 0.0, 115.0);
        assert!(lossy.line().contains("the gate's mode is speculative or lossless_k0, this run's speculative and lossy"), "{}", lossy.line());
        let uncounted = at(&chosen(&|m| m.drafts = None), 0.0, 115.0);
        assert!(uncounted.line().contains("the engine chose K, and no counter of its steps says which"), "{}", uncounted.line());
        // At temperature 0 it is no G-D0, which is K = 0 and nothing else.
        assert_eq!((g.id, at(&measured(Some(0)), 0.0, 115.0).id), ("G-D1", "G-D0"));
    }

    #[test]
    fn a_throughput_gate_is_judged_on_its_protocol_and_nothing_else() {
        let fast = |a: &BenchArgs, m: &Measured, prompt: &GatePrompt| judge(a, m, 0.0, prompt, 500.0, 500.0).0.unwrap();
        let protocol = args(&[]);
        assert_eq!(fast(&protocol, &measured(Some(2)), &BASELINE_C1).verdict(), Verdict::Pass);
        let with = |change: &dyn Fn(&mut Measured)| {
            let mut m = measured(Some(2));
            change(&mut m);
            m
        };
        let runs: Vec<(BenchArgs, Measured, &GatePrompt, &str)> = vec![
            (args(&["--warm-passes", "2"]), with(&|m| m.passes.truncate(3)), &BASELINE_C1, "5 warm passes of 256 tokens, this run 2 of 256"),
            (args(&["--max-tokens", "64"]), with(&|m| m.passes.iter_mut().for_each(|p| p.completion_tokens = 64)), &BASELINE_C1, "this run 5 of 64"),
            (args(&[]), with(&|m| m.passes[4].completion_tokens = 200), &BASELINE_C1, "a warm pass stopped at 200 of 256 tokens"),
            (args(&[]), with(&|m| m.passes[1].counted = false), &BASELINE_C1, "the server does not count the tokens it sends"),
            (args(&[]), measured(Some(2)), &BENCH, "--prompt-file crates/sparkplug-cli/src/bench/baseline_c1.txt"),
            (args(&["--seeds", "1,2,3,4,5"]), measured(Some(2)), &BASELINE_C1, "seeds are 42 to 46, this run's [1, 2, 3, 4, 5]"),
            (args(&[]), measured(None), &BASELINE_C1, "the server does not say which K it runs"),
            (args(&[]), with(&|m| m.modes = vec![]), &BASELINE_C1, "does not say in which mode it answered"),
            (args(&[]), with(&|m| m.modes = vec!["lossy".into()]), &BASELINE_C1, "the gate's mode is speculative, this run's lossy"),
            (args(&[]), with(&|m| m.modes.insert(0, "lossless_k0".into())), &BASELINE_C1, "speculative, this run's lossless_k0 and speculative"),
            (args(&[]), with(&|m| m.info.recipe = Some("mxfp4".into())), &BASELINE_C1, "this is nemochonk_nano in mxfp4"),
            (args(&[]), with(&|m| m.info.arch = Some("tiny_fixture".into())), &BASELINE_C1, "this is tiny_fixture in w25-int4-mxfp8"),
            (args(&[]), with(&|m| m.info.arch = None), &BASELINE_C1, "does not say which model and recipe it runs"),
            (args(&["--no-telemetry", "--max-context", "8192"]), measured(Some(2)), &BASELINE_C1, "this run changed --max-context, --no-telemetry"),
        ];
        for (a, m, prompt, says) in &runs {
            let g = fast(a, m, prompt);
            assert!(g.verdict() == Verdict::NotJudged && g.line().contains(says), "{says:?} in {}", g.line());
            assert!(g.line().contains("measured: tok/s incl. TTFT, warm mean 500 ≥ 110"), "the number is still reported: {}", g.line());
        }
        // Everything that is off is named at once.
        let g = fast(&args(&["--seeds", "7"]), &with(&|m| m.passes[1].counted = false), &BENCH);
        for says in ["does not count", "baseline_c1.txt", "[7]"] {
            assert!(g.line().contains(says), "{says:?} in {}", g.line());
        }
        // No warm pass at all.
        let none = fast(&args(&["--warm-passes", "0"]), &with(&|m| m.passes.truncate(1)), &BASELINE_C1);
        assert_eq!(none.verdict(), Verdict::NotJudged);
    }

    /// The flags of G-D0's protocol.
    const EXACT: [&str; 5] = ["--mtp-k", "0", "--no-head-screen", "--precapture", "none"];

    #[test]
    fn the_decode_suite_can_fail_g_d0_and_not_pass_it() {
        let exact = |a: &BenchArgs, m: &Measured, prompt: &GatePrompt, tok_s: f64| judge(a, m, 0.0, prompt, tok_s, tok_s).0.unwrap();
        let slow = exact(&args(&EXACT), &measured(Some(0)), &BENCH, 59.5);
        assert_eq!((slow.id, slow.verdict()), ("G-D0", Verdict::Fail), "{}", slow.line());
        let fast = exact(&args(&EXACT), &measured(Some(0)), &BENCH, 70.0);
        assert_eq!((fast.verdict(), &fast.criteria[0].held), (Verdict::NotJudged, &crate::bench::report::Held::Yes));
        assert!(fast.line().contains("not judged (`bench --suite kernels --gate` measures its bandwidths and judges it whole)"), "{}", fast.line());
        assert!(fast.line().ends_with("measured: decode-only tok/s, warm mean 70 ≥ 60"), "{}", fast.line());
        // Off the protocol the rate is not judged either, slow or fast.
        let mut graphs = measured(Some(0));
        graphs.passes[2].graphs = Some((0, 0, 255));
        let mut lossy = measured(Some(0));
        lossy.modes = vec!["lossy".into()];
        let runs = [
            (args(&["--mtp-k", "0", "--precapture", "none"]), measured(Some(0)), &BENCH, "the gate runs the full head (--no-head-screen)"),
            (args(&["--mtp-k", "0", "--no-head-screen"]), graphs, &BENCH, "the gate launches every step kernel by kernel (--precapture none)"),
            (args(&EXACT), measured(Some(0)), &BASELINE_C1, "the gate's prompt is the built-in one"),
            (args(&EXACT), lossy, &BENCH, "the gate's mode is lossless_k0, this run's lossy"),
            (args(&["--url", "http://x"]), measured(Some(0)), &BENCH, "G-D0 is judged on the artifact"),
            (args(&[&EXACT[..], &["--no-dual-stream"]].concat()), measured(Some(0)), &BENCH, "this run changed --no-dual-stream"),
        ];
        for (a, m, prompt, says) in &runs {
            for tok_s in [1.0, 500.0] {
                let g = exact(a, m, prompt, tok_s);
                assert!(g.verdict() == Verdict::NotJudged && g.line().contains(says), "{says:?} in {}", g.line());
            }
        }
    }

    #[test]
    fn the_kernels_suite_judges_both_halves_of_g_d0() {
        let info = TargetInfo::of_the_gates();
        let section = |tok_s: f64| {
            let (gates, _) = (judge(&args(&EXACT), &measured(Some(0)), 0.0, &BENCH, tok_s, tok_s), ());
            Section { gates: vec![gates.0.unwrap()], ..Section::default() }
        };
        let judge =
            |extra: &[&str], k: u8, gb_s: &[(&str, f64)], rate: Option<&Section>| kernels_gate(&args(extra), &info, K::Fixed(k), BENCH.blake3_16, gb_s, rate);
        let good = [("K02", 3.0), ("K03", 201.0), ("K06", 200.0), ("K13", 208.7)];
        let whole = judge(&EXACT, 0, &good, Some(&section(70.0)));
        assert_eq!((whole.verdict(), whole.criteria.len()), (Verdict::Pass, 4), "{}", whole.line());
        // The profile of 2762403 (M2_NOTES.md §5): the rate holds, two bandwidths do not.
        let slow = judge(&EXACT, 0, &[("K03", 187.3), ("K06", 161.8), ("K13", 208.7)], Some(&section(70.0)));
        assert_eq!(slow.verdict(), Verdict::Fail);
        assert!(slow.line().ends_with("FAIL (K03 while decoding 187.3 GB/s ≥ 200; K06 while decoding 161.8 GB/s ≥ 200)"), "{}", slow.line());
        assert_eq!(judge(&EXACT, 0, &good, Some(&section(59.5))).verdict(), Verdict::Fail);
        // A half is not the whole.
        let half = judge(&EXACT, 0, &good, None);
        assert!(half.verdict() == Verdict::NotJudged && half.line().contains("the decode suite measures its rate, and --gate runs both"), "{}", half.line());
        assert!(!half.line().contains("n/a"), "what was not measured is not listed as measured: {}", half.line());
        let no_head = judge(&EXACT, 0, &good[..3], Some(&section(70.0)));
        assert!(no_head.verdict() == Verdict::NotJudged && no_head.line().contains("no launch of K13 was profiled"), "{}", no_head.line());
        // Nor is another profile: K = 2, the screened head, a shorter run.
        for (extra, k, says) in [
            (&["--no-head-screen"][..], 2, "the gate is K = 0 at temperature 0 (--mtp-k 0), this profile K = 2 at 0"),
            (&["--mtp-k", "0"][..], 0, "the gate runs the full head"),
            (&["--mtp-k", "0", "--no-head-screen", "--max-tokens", "8"][..], 0, "the gate decodes 256 tokens, this profile 8"),
            (&["--mtp-k", "0", "--no-head-screen", "--max-context", "8192"][..], 0, "this run changed --max-context"),
        ] {
            let g = judge(extra, k, &good, None);
            assert!(g.verdict() == Verdict::NotJudged && g.line().contains(says), "{says:?} in {}", g.line());
        }
    }
}

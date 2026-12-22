//! The dense GQA architecture (ADR-011's `dense` runtime profile) on the tiny dense fixture.
//!
//! Seam S1 (the engine): `auto` resolves `dense` from the tensor table, the program launches no
//! router or expert kernel, an explicit `dense` and the `moe` control arm emit the same tokens,
//! the logprobs match a textbook f64 forward pass over the *source* checkpoint, prefill and
//! decode agree bit for bit, and the prefix cache resumes a slot that has no recurrent state.
//!
//! Seam S2 (the bound program, [`BoundDense`]): speculation windows of K = 6…15 drafts — chains
//! and draft trees — give each row the logits sequential decoding gives its path, bit for bit,
//! and committing a tree's accepted path by KV moves leaves the state sequential decoding leaves.
mod common;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use common::dense::*;
use common::*;
use sparkplug_core::arch::ModelArch;
use sparkplug_core::backend::*;
use sparkplug_core::engine::{emitted_tokens, Engine, EngineConfig, EngineParts, Event, GenerateRequest, HeadConfig, RouterConfig};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::telemetry::{HeadFallback, SpanKind};
use sparkplug_core::testing::CallFilter;
use sparkplug_core::weights::WeightStore;
use sparkplug_core::{CachePolicy, EngineError, HostStatePool, PoolConfig, ProfileEvidence, ResolvedProfile, RuntimeProfile};
use sparkplug_format::convert::dense::SourceLayout;
use sparkplug_format::fixture::dense::{self as fx, ConfigStyle, RopeKind, Variant};
use sparkplug_format::MemStore;
use sparkplug_models::{model_from_store, DenseArch};

fn dense(o: RigOptions) -> Rig {
    rig_with(RigOptions { dense: Some(o.dense.unwrap_or(Variant::NATIVE)), ..o })
}

fn metrics(e: &Engine) -> String {
    let mut s = String::new();
    e.telemetry().render_prometheus(&mut s);
    s
}

/// The tiny dense artifact under a requested profile and router on `backend`; the start-up error
/// if it is refused.
fn open_on(backend: Box<dyn Backend>, profile: RuntimeProfile, router: RouterConfig) -> Result<Engine, EngineError> {
    let store = Arc::new(MemStore::from_bytes(&dense_artifact(Variant::NATIVE)).unwrap());
    let arch = model_from_store(store.as_ref(), &router).unwrap();
    let mut pool_backend = ReferenceBackend::new();
    let pool_cfg = PoolConfig { slots: 1, capacity_tokens: 1024, checkpoint_budget: 1 << 20, turn_keep: 4 };
    let pool = HostStatePool::new(arch.state_geometry(), pool_cfg, &mut pool_backend).unwrap();
    let cfg =
        EngineConfig { max_context: 1024, head: HeadConfig { screen: false, ..Default::default() }, router, runtime_profile: profile, ..Default::default() };
    Engine::open(cfg, EngineParts { arch, weights: store, backend, pool: Box::new(pool) })
}

fn refusal(r: Result<Engine, EngineError>) -> String {
    match r {
        Err(EngineError::Config(m)) => m,
        Err(e) => panic!("expected a configuration error, got {e:?}"),
        Ok(_) => panic!("the engine opened"),
    }
}

fn counts(r: &Rig) -> std::collections::BTreeMap<&'static str, u64> {
    r.backend.0.lock().unwrap().launch_counts().clone()
}

/// `auto` reads the tensor table: three blocks with a dense MLP, none that routes. The program it
/// runs launches no router, no route grouping and no expert kernel (K05–K12): embedding, norms,
/// linears, the dense attention families, the head and the sampler.
#[test]
fn auto_resolves_dense_and_the_program_never_routes() {
    let r = dense(RigOptions::default());
    let p = r.engine.info().runtime_profile;
    assert_eq!((p.requested, p.resolved), (RuntimeProfile::Auto, ResolvedProfile::Dense));
    assert_eq!(p.evidence, ProfileEvidence { routed_blocks: 0, dense_blocks: fx::LAYERS as u32 });
    assert!(!p.overrides_inference());
    assert_eq!(r.recurrent_bytes, 0, "a dense slot is its KV rows");
    let before = counts(&r);
    let out = emitted_tokens(&r.run(fixed(&r.prompt("The quick brown fox jumps over the lazy dog"), 16)));
    assert_eq!(out.len(), 16);
    let after = counts(&r);
    let launched: BTreeSet<&str> = after.iter().filter(|(k, &n)| n > before.get(*k).copied().unwrap_or(0)).map(|(k, _)| *k).collect();
    assert_eq!(launched, BTreeSet::from(["K01", "K02", "K03", "K04", "K13", "K14", "K15", "K16"]), "{after:?}");
    // One K15 and one K16 launch per block per program: a prefill pass and 16 steps.
    let k16 = after["K16"] - before.get("K16").copied().unwrap_or(0);
    assert_eq!(k16, 17 * fx::LAYERS as u64);
    let m = metrics(&r.engine);
    assert!(m.contains("sparkplug_runtime_profile{runtime_profile=\"dense\",requested=\"auto\"} 1\n"), "{m}");
}

/// Naming `dense` changes the label and nothing else; `moe` on a dense artifact is the control
/// arm (it overrides the inference, and warns in the CLI): the same program, the same tokens.
#[test]
fn an_explicit_dense_profile_and_the_moe_control_arm_emit_the_same_tokens() {
    let auto = dense(RigOptions::default());
    let prompt = auto.prompt("Hello there, how are you today?");
    let want = emitted_tokens(&auto.run(fixed(&prompt, 12)));
    assert_eq!(want.len(), 12);
    for (profile, resolved, overrides) in [(RuntimeProfile::Dense, ResolvedProfile::Dense, false), (RuntimeProfile::Moe, ResolvedProfile::Moe, true)] {
        let r = dense(RigOptions { runtime_profile: profile, ..Default::default() });
        let p = r.engine.info().runtime_profile;
        assert_eq!((p.requested, p.resolved, p.is_explicit(), p.overrides_inference()), (profile, resolved, true, overrides));
        assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 12))), want, "{profile:?}");
        let label = format!("sparkplug_runtime_profile{{runtime_profile=\"{}\",requested=\"{}\"}} 1\n", resolved.name(), profile.name());
        assert!(metrics(&r.engine).contains(&label), "{label}");
    }
}

/// Router settings are refused, not ignored, wherever the dense program runs.
#[test]
fn router_settings_are_refused_under_dense() {
    for profile in [RuntimeProfile::Auto, RuntimeProfile::Dense] {
        let tuned = RouterConfig { min_k: 4, ..Default::default() };
        let m = refusal(open_on(Box::new(ReferenceBackend::new()), profile, tuned));
        assert!(m.contains("no router"), "{profile:?}: {m}");
    }
    assert!(open_on(Box::new(ReferenceBackend::new()), RuntimeProfile::Dense, RouterConfig::default()).is_ok());
}

/// A backend without K15 and K16 (today: every device backend) is refused at start-up, before a
/// program is bound, with the way out.
#[test]
fn a_backend_without_the_dense_kernels_is_refused() {
    let m = refusal(open_on(Box::new(AsDevice::new(false)), RuntimeProfile::Auto, RouterConfig::default()));
    assert!(m.contains("tiny_dense needs the dense GQA kernels (K15, K16)") && m.contains("reference backend"), "{m}");
}

/// The engine against a textbook forward pass in f64 over the source checkpoint, in the source's
/// own RoPE convention and by its own parameters: what the converter permuted, the kernels rotate
/// and attend back — with the RoPE permutation (consolidated), a tied head, a base that is not the
/// usual one, Llama 3.1 and YaRN frequency scaling, and YaRN's attention factor, which the oracle
/// applies to `cos` and `sin` and the converter to the q and k rows. Greedy decoding emits the
/// oracle's argmax wherever the oracle's top two are not within the error.
#[test]
fn the_engine_matches_the_textbook_oracle_of_the_source_checkpoint() {
    // |engine − oracle| for a logprob, over the standard deviation of the position's logits: BF16
    // activations between kernels. Measured: at most 0.022 on the variants whose weights convert
    // exactly, 0.032 with YaRN's attention factor, whose scaled rows round to BF16 INT4 steps.
    const TOL: f64 = 0.04;
    let dir = tempfile::tempdir().unwrap();
    let variants = [
        Variant::NATIVE,
        Variant { tied: true, ..Variant::HF },
        Variant { rope: RopeKind::Llama3, ..Variant::NATIVE },
        Variant { rope: RopeKind::Theta1M, style: ConfigStyle::V5, ..Variant::HF },
        Variant { rope: RopeKind::Yarn, ..Variant::NATIVE },
        Variant { rope: RopeKind::Yarn, style: ConfigStyle::V5, ..Variant::HF },
        Variant { rope: RopeKind::YarnUnscaled, ..Variant::NATIVE },
    ];
    for v in variants {
        let ck = fx::write_checkpoint(dir.path(), DENSE_SEED, v).unwrap();
        let r = dense(RigOptions { dense: Some(v), ..Default::default() });
        let prompt = r.prompt("Spark plugs ignite the mixture in the cylinder; this one ignites tokens.");
        let ev = r.run(with_logprobs(&prompt, 24, CachePolicy::Bypass));
        let (out, lps) = (emitted_tokens(&ev), logprobs(&ev));
        assert_eq!((out.len(), lps.len()), (24, 24));
        let seq = [prompt.as_slice(), &out].concat();
        let oracle = fx::oracle_logits(&ck, &seq[..seq.len() - 1]).unwrap();
        let (worst, right, decided) = against_oracle(&lps, &oracle[prompt.len() - 1..], TOL);
        eprintln!("{v:?}: max |logprob − oracle| / SD(logits) = {worst:.4} over 24 positions × top 8; {decided} argmax decided");
        assert!(worst < TOL, "{v:?}: {worst}");
        assert_eq!(right, decided, "{v:?}: emitted tokens that are the oracle's clear argmax");
        assert!(decided >= 12, "{v:?}: only {decided} positions with a clear argmax");
    }
}

/// One model whose file spells its rotation in three ways emits one text. The converter once read
/// the base from `rope_theta` alone and fell back to 10,000: a `config.json` of transformers 5, which
/// has it in `rope_parameters`, converted, verified and generated the text of another model.
#[test]
fn the_spelling_of_the_rotation_does_not_change_a_token() {
    let run = |v: Variant| {
        let r = dense(RigOptions { dense: Some(v), ..Default::default() });
        let prompt = r.prompt("Spark plugs ignite the mixture in the cylinder; this one ignites tokens.");
        emitted_tokens(&r.run(fixed(&prompt, 32)))
    };
    let fallback = run(Variant::HF);
    for rope in [RopeKind::Theta1M, RopeKind::Yarn] {
        let v4 = Variant { rope, ..Variant::HF };
        let want = run(v4);
        assert_eq!(want.len(), 32);
        assert_eq!(run(Variant { style: ConfigStyle::V5, ..v4 }), want, "{rope:?}: rope_parameters");
        assert_eq!(run(v4.with_layout(SourceLayout::Consolidated)), want, "{rope:?}: Mistral's own file");
        let same = want.iter().zip(&fallback).filter(|(a, b)| a == b).count();
        assert!(same < 24, "{rope:?} and the fallback base agree on {same} of 32 tokens: the test cannot tell them apart");
    }
}

/// A token prefilled and the same token decoded see the same keys in the same order: the logits
/// agree bit for bit.
#[test]
fn prefill_and_decode_agree_bit_for_bit() {
    let r = dense(RigOptions::default());
    let prompt = r.prompt("Hello world! Numbers like 12, 345 and 6789.");
    let ev = r.run(with_logprobs(&prompt, 10, CachePolicy::Bypass));
    let (out, lps) = (emitted_tokens(&ev), logprobs(&ev));
    for j in [1, 4, 9] {
        let longer = [prompt.as_slice(), &out[..j]].concat();
        let ev = r.run(with_logprobs(&longer, 1, CachePolicy::Bypass));
        assert_eq!(logprobs(&ev)[0], lps[j], "token {j}: prefilled vs decoded");
    }
}

/// The prefix cache on a dense slot: nothing to snapshot but the KV rows, and a resumed request
/// emits what a cold one does.
#[test]
fn the_prefix_cache_resumes_a_dense_slot() {
    let warm = dense(RigOptions::default());
    let cold = dense(RigOptions::default());
    let p = long_prompt(&warm, 150);
    let first = warm.run(fixed(&p, 8));
    let follow = [p.as_slice(), &emitted_tokens(&first), &warm.prompt(" The engine keeps a queue.")[1..]].concat();
    let ev = warm.run(fixed(&follow, 8));
    let cached = match ev[0] {
        Event::Started { cached_tokens, .. } => cached_tokens,
        ref e => panic!("{e:?}"),
    };
    assert!(cached >= 128, "the first request's prefix is restored: {cached} tokens");
    let want = emitted_tokens(&cold.run(GenerateRequest { cache: CachePolicy::Bypass, ..fixed(&follow, 8) }));
    assert_eq!(emitted_tokens(&ev), want);
}

/// The Q2 screen of the dense head: with the recipe's margin every step is served by the screen
/// and emits the full head's token; with margin 2.0, audited at every step, it is exact.
#[test]
fn the_q2_screen_emits_what_the_full_head_does() {
    let full = dense(RigOptions::default());
    let screened = dense(RigOptions { head: HeadConfig::default(), ..Default::default() });
    let tight = dense(RigOptions { head: HeadConfig { screen: true, margin: 2.0, cap: 512, audit_every: 1, ..Default::default() }, ..Default::default() });
    let mut steps = 0;
    for len in [3, 64, 150] {
        let p = long_prompt(&full, len);
        let want = emitted_tokens(&full.run(fixed(&p, 64)));
        assert_eq!(emitted_tokens(&screened.run(fixed(&p, 64))), want, "prompt of {len}");
        assert_eq!(emitted_tokens(&tight.run(fixed(&p, 64))), want, "prompt of {len}, margin 2");
        steps += 64;
    }
    let tel = screened.engine.telemetry();
    assert_eq!((tel.head_steps(true), tel.head_steps(false)), (steps, 0), "the first token's step is one like the others");
    assert_eq!((tel.head_fallbacks(HeadFallback::Overflow), tel.head_fallbacks(HeadFallback::Audit)), (0, 0));
    let tel = tight.engine.telemetry();
    assert!(tel.head_candidates() < steps * 512, "margin 2 rescores a subset: {}", tel.head_candidates());
    assert_eq!(tel.head_fallbacks(HeadFallback::Audit), 0);
}

/// Two dense requests decode in two slots at once, each in step programs of its own; each emits
/// exactly what it emits alone.
#[test]
fn concurrent_dense_requests_match_isolated_runs() {
    let on = Arc::new(AtomicBool::new(true));
    // The dense program's prefill is its only K01 launch reading the engine's id buffer.
    let prefill: CallFilter = Box::new(|c: &KernelCall<'_>| matches!(c, KernelCall::EmbedGather(a) if a.ids != 0));
    let r = dense(RigOptions { slots: 2, pause_on: Some(armed(&on, prefill)), ..Default::default() });
    let pa = long_prompt(&r, 90);
    let pb = r.prompt("a completely different second request about foxes");
    let ga = r.engine.submit(fixed(&pa, 24)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(fixed(&pb, 24)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (ea, eb) = (ga.collect_blocking(), gb.collect_blocking());
    let alone = dense(RigOptions::default());
    assert_eq!(emitted_tokens(&ea), emitted_tokens(&alone.run(fixed(&pa, 24))));
    assert_eq!(emitted_tokens(&eb), emitted_tokens(&alone.run(fixed(&pb, 24))));
    assert_eq!(r.engine.stats().max_active, 2);
    // Ticks with two slots that decode, whose steps ran one after the other: K15 and K16 take the
    // window of one entry (`ModelArch::max_step_entries`).
    let mut spans = vec![];
    r.engine.telemetry().ring.read_from(&mut 0, &mut spans);
    let ticks: Vec<[u64; 2]> = spans.iter().filter(|s| s.kind == SpanKind::BatchStep).map(|s| [s.args[0], s.args[1]]).collect();
    assert!(ticks.iter().filter(|t| t[0] == 2).count() >= 16, "{ticks:?}");
    assert!(ticks.iter().all(|t| t[1] == 1), "{ticks:?}");
}

// --- Seam S2: windows on the bound program (`common::dense`) --------------------------------

#[test]
fn chain_windows_are_sequential_decoding_in_one_pass() {
    chain_windows_are_decoding(&dense_artifact(Variant::NATIVE));
}

#[test]
fn tree_windows_verify_and_commit_like_sequential_decoding() {
    tree_windows_are_decoding(&dense_artifact(Variant::NATIVE));
}

#[test]
fn the_dense_spec_comes_from_the_canonical_parameters() {
    let store = MemStore::from_bytes(&dense_artifact(Variant::NATIVE)).unwrap();
    let arch = DenseArch::from_store(&store).unwrap();
    let s = arch.spec();
    assert_eq!((s.name, s.vocab_size, s.d_model, s.n_blocks, s.max_context, s.max_k), ("tiny_dense", 512, 64, 3, 4096, 0));
    assert_eq!((arch.dims.q_heads, arch.dims.kv_heads, arch.dims.head_dim, arch.dims.hidden), (4, 2, 16, 128));
    assert!(arch.screen && arch.needs_dense_kernels());
    let g = arch.state_geometry();
    assert_eq!((g.kv_layers, g.kv_row_bytes, g.index_key_bytes, g.recurrent_bytes), (1, 3 * 2 * 2 * 16 * 2, 0, 0));
    assert!(store.arch_id().is_dense() && store.arch_id().is_test_fixture());
    // The hybrid adapter does not take a dense artifact; `model_from_store` picks the right one.
    assert!(sparkplug_models::arch_from_store(&store, &RouterConfig::default()).is_err());
    assert_eq!(model_from_store(&store, &RouterConfig::default()).unwrap().id(), sparkplug_core::ids::ArchId::TINY_DENSE);
}

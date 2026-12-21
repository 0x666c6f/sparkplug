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

use common::*;
use sparkplug_core::arch::{ControlAddrs, GridBitmap, HeadMode, Limits, ModelArch, PrefillRows, ScratchMap};
use sparkplug_core::backend::*;
use sparkplug_core::engine::{emitted_tokens, Engine, EngineConfig, EngineParts, Event, GenerateRequest, HeadConfig, RouterConfig, TokenLogprobs};
use sparkplug_core::error::BackendError;
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::speculation::{verify_tree, WindowShape};
use sparkplug_core::telemetry::HeadFallback;
use sparkplug_core::testing::CallFilter;
use sparkplug_core::weights::{HostRegion, WeightStore};
use sparkplug_core::{CachePolicy, EngineError, HostStatePool, PoolConfig, ProfileEvidence, ResolvedProfile, RuntimeProfile};
use sparkplug_format::convert::dense::SourceLayout;
use sparkplug_format::fixture::dense::{self as fx, ConfigStyle, RopeKind, Variant};
use sparkplug_format::MemStore;
use sparkplug_models::{model_from_store, BoundDense, DenseArch};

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

/// The logprobs of every emitted token, in order.
fn logprobs(ev: &[Event]) -> Vec<TokenLogprobs> {
    ev.iter().filter_map(|e| if let Event::Tokens { logprobs: Some(l), .. } = e { Some(l.clone()) } else { None }).flatten().collect()
}

fn with_logprobs(prompt: &[TokenId], n: u32, cache: CachePolicy) -> GenerateRequest {
    GenerateRequest { logprobs: Some(8), cache, ..fixed(prompt, n) }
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
    // One K15 and one K16 launch per block per program: a prefill pass and 15 steps.
    let k16 = after["K16"] - before.get("K16").copied().unwrap_or(0);
    assert_eq!(k16, 16 * fx::LAYERS as u64);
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
    let m = refusal(open_on(Box::new(NoDense(ReferenceBackend::new())), RuntimeProfile::Auto, RouterConfig::default()));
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
        let (mut worst, mut decided) = (0f64, 0);
        for (i, lp) in lps.iter().enumerate() {
            let logits = &oracle[prompt.len() - 1 + i];
            let n = logits.len() as f64;
            let mean = logits.iter().sum::<f64>() / n;
            let sd = (logits.iter().map(|l| (l - mean) * (l - mean)).sum::<f64>() / n).sqrt();
            let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let z = logits.iter().map(|l| (l - m).exp()).sum::<f64>().ln() + m;
            let ls: Vec<f64> = logits.iter().map(|l| l - z).collect();
            for &(tok, l) in &lp.top {
                worst = worst.max((ls[tok as usize] - l as f64).abs() / sd);
            }
            let mut order: Vec<usize> = (0..ls.len()).collect();
            order.sort_by(|&a, &b| ls[b].total_cmp(&ls[a]));
            if ls[order[0]] - ls[order[1]] > 2.0 * TOL * sd {
                assert_eq!(lp.token as usize, order[0], "{v:?}: emitted token {i}");
                decided += 1;
            }
        }
        eprintln!("{v:?}: max |logprob − oracle| / SD(logits) = {worst:.4} over 24 positions × top 8; {decided} argmax decided");
        assert!(worst < TOL, "{v:?}: {worst}");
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

/// The Q2 screen of the dense head: with the recipe's margin every decode step is served by the
/// screen and emits the full head's token; with margin 2.0, audited at every step, it is exact.
#[test]
fn the_q2_screen_emits_what_the_full_head_does() {
    let full = dense(RigOptions::default());
    let screened = dense(RigOptions { head: HeadConfig::default(), ..Default::default() });
    let tight = dense(RigOptions { head: HeadConfig { screen: true, margin: 2.0, cap: 512, audit_every: 1 }, ..Default::default() });
    let mut steps = 0;
    for len in [3, 64, 150] {
        let p = long_prompt(&full, len);
        let want = emitted_tokens(&full.run(fixed(&p, 64)));
        assert_eq!(emitted_tokens(&screened.run(fixed(&p, 64))), want, "prompt of {len}");
        assert_eq!(emitted_tokens(&tight.run(fixed(&p, 64))), want, "prompt of {len}, margin 2");
        steps += 63;
    }
    let tel = screened.engine.telemetry();
    assert_eq!((tel.head_steps(true), tel.head_steps(false)), (steps, 3), "the first token comes from the prefill's full head");
    assert_eq!((tel.head_fallbacks(HeadFallback::Overflow), tel.head_fallbacks(HeadFallback::Audit)), (0, 0));
    let tel = tight.engine.telemetry();
    assert!(tel.head_candidates() < steps * 512, "margin 2 rescores a subset: {}", tel.head_candidates());
    assert_eq!(tel.head_fallbacks(HeadFallback::Audit), 0);
}

/// Two dense requests decode in two slots at once; each emits exactly what it emits alone.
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
}

// --- Seam S2: windows on the bound program --------------------------------------------------

/// One slot of the tiny dense model on the reference backend, driven directly: prefill, then
/// windows at a position the host sets.
struct Seam {
    b: ReferenceBackend,
    bound: BoundDense,
    control: ControlAddrs,
    arena: Dev,
    row_bytes: u64,
    vocab: usize,
    _store: Arc<MemStore>,
}

const CAPACITY: u64 = 512;

impl Seam {
    fn new(bytes: &[u8]) -> Seam {
        let store = Arc::new(MemStore::from_bytes(bytes).unwrap());
        let arch = DenseArch::from_store(store.as_ref()).unwrap();
        let mut b = ReferenceBackend::new();
        b.adopt(store.payload_region(), true).unwrap();
        let ctl = b.alloc(SpkStepCtl::BYTES as u64, MemClass::Control).unwrap();
        let slot = b.alloc(SpkSlotView::BYTES as u64, MemClass::Control).unwrap();
        let ids = b.alloc(4 * CAPACITY, MemClass::Scratch).unwrap();
        let control = ControlAddrs { ctl: ctl.dev, slot: slot.dev, ids: ids.dev, checkpoint_bitmap: 0, checkpoint_out: 0 };
        let limits = Limits { max_prefill_rows: CAPACITY as u32, max_step_rows: SPK_MAX_WINDOW_ROWS, max_context: CAPACITY as u32 };
        let mut scratch = ScratchMap { control, ..Default::default() };
        for (name, bytes) in arch.scratch_plan(&limits).buffers {
            scratch.buffers.insert(name, b.alloc(bytes, MemClass::Scratch).unwrap());
        }
        let bound = arch.bind_dense(store.as_ref(), &scratch, RecipeId::INT4).unwrap();
        assert_eq!(bound.window_buffers().rows, SPK_MAX_WINDOW_ROWS);
        let geom = arch.state_geometry();
        let row_bytes = geom.kv_row_bytes as u64;
        let arena = b.alloc(CAPACITY * row_bytes, MemClass::State).unwrap().dev;
        let mut kv_rows = [0; 16];
        kv_rows[0] = arena;
        let view = SpkSlotView { kv_rows, index_keys: [0; 16], ring: 0, capacity_tokens: CAPACITY, kv_layers: 1, ring_entries: 1, recurrent_bytes: 0 };
        b.write(slot.dev, &view.to_bytes()).unwrap();
        Seam { b, bound, control, arena, row_bytes, vocab: arch.dims.vocab as usize, _store: store }
    }

    fn logits(&mut self, rows: usize) -> Vec<Vec<f32>> {
        let mut bytes = vec![0u8; rows * self.vocab * 4];
        self.b.read(self.bound_outputs_logits(), &mut bytes).unwrap();
        sparkplug_core::numerics::f32_slice(&bytes).chunks(self.vocab).map(<[f32]>::to_vec).collect()
    }

    fn bound_outputs_logits(&self) -> Dev {
        use sparkplug_core::arch::BoundArch;
        self.bound.outputs().logits
    }

    /// Prefills `tokens` at positions `0..len` and returns the logits after the last.
    fn prefill(&mut self, tokens: &[TokenId]) -> Vec<f32> {
        use sparkplug_core::arch::BoundArch;
        let ids: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.b.write(self.control.ids, &ids).unwrap();
        let rows = PrefillRows { start: 0, len: tokens.len() as u32, want_logits: true, checkpoints: GridBitmap(0), ring_in: 0, ring_out: 0, mtp: false };
        self.bound.emit_prefill(rows, &mut self.b).unwrap();
        self.logits(1).remove(0)
    }

    /// Runs a window of `tokens` at `position` (a chain without `parents`), returning every row's
    /// logits.
    fn window(&mut self, position: u64, tokens: &[TokenId], parents: Option<&[u32]>) -> Vec<Vec<f32>> {
        let ctl = SpkStepCtl { position, rows: tokens.len() as u32, ..Default::default() };
        self.b.write(self.control.ctl, &ctl.to_bytes()).unwrap();
        let w = self.bound.window_buffers();
        self.b.write(w.ids, &tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        if let Some(p) = parents {
            self.b.write(w.tree, &p.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
        self.bound.emit_window(tokens.len() as u32, parents.is_some(), HeadMode::Full, &mut self.b).unwrap();
        self.logits(tokens.len())
    }

    /// Sequential decoding: one-row windows at `position`, `position + 1`, …
    fn decode(&mut self, position: u64, tokens: &[TokenId]) -> Vec<Vec<f32>> {
        tokens.iter().enumerate().map(|(i, &t)| self.window(position + i as u64, &[t], None).remove(0)).collect()
    }

    /// Commits a verdict's moves (window rows → path rows) for a window of `rows` rows at `position`.
    fn commit(&mut self, position: u64, rows: u32, moves: &[(u32, u32)]) {
        let ctl = SpkStepCtl { position, ..Default::default() };
        self.b.write(self.control.ctl, &ctl.to_bytes()).unwrap();
        let m: Vec<u8> = moves.iter().flat_map(|&(f, t)| [f.to_le_bytes(), t.to_le_bytes()].concat()).collect();
        if !m.is_empty() {
            self.b.write(self.bound.window_buffers().moves, &m).unwrap();
        }
        self.bound.emit_kv_moves(rows, moves.len() as u32, &mut self.b).unwrap();
    }

    fn kv_rows(&mut self, from: u64, n: u64) -> Vec<u8> {
        let mut out = vec![0u8; (n * self.row_bytes) as usize];
        self.b.read(self.arena + from * self.row_bytes, &mut out).unwrap();
        out
    }
}

fn argmax(l: &[f32]) -> TokenId {
    l.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) }).0 as TokenId
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// A prompt and the greedy continuation of `n` tokens, sequentially decoded on `s`.
fn greedy_on(s: &mut Seam, prompt: &[TokenId], n: usize) -> Vec<TokenId> {
    let mut next = argmax(&s.prefill(prompt));
    let mut out = vec![next];
    for i in 0..n - 1 {
        next = argmax(&s.decode(prompt.len() as u64 + i as u64, &[next])[0]);
        out.push(next);
    }
    out
}

fn prompt_ids() -> Vec<TokenId> {
    // `<s>` and 40 regular tokens (no specials: the fixture's are 0..16).
    std::iter::once(1).chain((0..40u32).map(|i| 16 + (i * 37 + 11) % 496)).collect()
}

/// A chain window of K drafts computes, row for row, what K + 1 decode steps compute: the same
/// logits and the same KV rows, bit for bit — for K = 6 and 7 (one operand) and 12 and 15 (two).
#[test]
fn chain_windows_are_sequential_decoding_in_one_pass() {
    let bytes = dense_artifact(Variant::NATIVE);
    let prompt = prompt_ids();
    let p = prompt.len() as u64;
    for k in [6usize, 7, 12, 15] {
        let (mut win, mut seq) = (Seam::new(&bytes), Seam::new(&bytes));
        assert!(same_bits(&win.prefill(&prompt), &seq.prefill(&prompt)));
        // Row 0 the last emitted token, then K drafts — any tokens: a window computes what it is given.
        let tokens: Vec<TokenId> = (0..=k as u32).map(|i| 16 + (i * 101 + 7) % 496).collect();
        let got = win.window(p, &tokens, None);
        let want = seq.decode(p, &tokens);
        assert_eq!(got.len(), k + 1);
        for r in 0..=k {
            assert!(same_bits(&got[r], &want[r]), "K = {k}: row {r}");
        }
        assert_eq!(win.kv_rows(0, p + k as u64 + 1), seq.kv_rows(0, p + k as u64 + 1), "K = {k}: the KV arena");
    }
}

/// A draft tree runs every row against its own path: each row's logits are those sequential
/// decoding gives its root path. Verification walks the tree with the target's own tokens,
/// the KV moves put the accepted path in line, and decoding continues exactly as if the path had
/// been decoded one token at a time.
#[test]
fn tree_windows_verify_and_commit_like_sequential_decoding() {
    let bytes = dense_artifact(Variant::NATIVE);
    let prompt = prompt_ids();
    let p = prompt.len() as u64;
    // The target's own continuation, which the drafts below get partly right.
    let truth = greedy_on(&mut Seam::new(&bytes), &prompt, 16);
    // Each tree with the rows whose drafts are right; every other draft is off by one token.
    let cases = [
        // A deep tree of K = 12: the chain is right to draft 2, then draft 3's sibling (row 15).
        (WindowShape::deep(12, 16).unwrap(), vec![1, 2, 15]),
        // A comb of 4 levels of 2: the spine twice, then the third level's second child.
        (WindowShape::comb(4, 2).unwrap(), vec![1, 3, 6]),
        // Off the first draft at once: every row of the path moves.
        (WindowShape::from_parents(&[SPK_TREE_ROOT, 0, 0, 2, 2, 3, 5]).unwrap(), vec![2, 3, 5, 6]),
    ];
    for (shape, right) in &cases {
        let rows = shape.rows() as usize;
        let tokens: Vec<TokenId> = (0..rows)
            .map(|r| {
                let t = truth[shape.depth(r) as usize];
                if r == 0 || right.contains(&r) {
                    t
                } else {
                    (t + 1) % 512
                }
            })
            .collect();
        let mut win = Seam::new(&bytes);
        win.prefill(&prompt);
        // The window's input is the first emitted token, at position p.
        let got = win.window(p, &tokens, Some(shape.parents()));
        let mut seq = Seam::new(&bytes);
        seq.prefill(&prompt);
        for (r, logits) in got.iter().enumerate() {
            let mut path = vec![r];
            while let Some(q) = shape.parent(*path.last().unwrap()) {
                path.push(q);
            }
            let path_tokens: Vec<TokenId> = path.iter().rev().map(|&q| tokens[q]).collect();
            let want = seq.decode(p, &path_tokens).pop().unwrap();
            assert!(same_bits(logits, &want), "{:?}: row {r} (depth {})", shape.parents(), shape.depth(r));
        }
        let sampled: Vec<TokenId> = got.iter().map(|l| argmax(l)).collect();
        let v = verify_tree(shape, &tokens, &sampled);
        let accepted = v.accepted() as usize;
        let path: Vec<u32> = std::iter::once(0).chain(right.iter().map(|&r| r as u32)).collect();
        assert_eq!(v.path.as_slice(), path.as_slice(), "{:?}", shape.parents());
        assert_eq!(v.emitted.as_slice(), &truth[1..accepted + 2], "the tree emits the target's own tokens");
        let moves: Vec<(u32, u32)> = path.iter().enumerate().filter(|&(i, &n)| n as usize != i).map(|(i, &n)| (n, i as u32)).collect();
        assert_eq!(v.moves.as_slice(), moves.as_slice());
        win.commit(p, rows as u32, &v.moves);
        // The committed context is the path, in line; the next window starts after it.
        let mut cold = Seam::new(&bytes);
        cold.prefill(&prompt);
        cold.decode(p, &truth[..accepted + 1]);
        let next = p + accepted as u64 + 1;
        assert_eq!(win.kv_rows(0, next), cold.kv_rows(0, next), "{:?}: the committed KV rows", shape.parents());
        let a = win.decode(next, &truth[accepted + 1..accepted + 4]);
        let b = cold.decode(next, &truth[accepted + 1..accepted + 4]);
        assert!(a.iter().zip(&b).all(|(x, y)| same_bits(x, y)), "{:?}: decoding after the commit", shape.parents());
    }
}

/// The reference backend with its dense kernels hidden: what a device backend looks like today.
struct NoDense(ReferenceBackend);

impl Backend for NoDense {
    fn caps(&self) -> &DeviceCaps {
        self.0.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.0.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.0.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.0.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.0.copy(dst, src)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        self.0.launch(call)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.0.begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.0.end_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.0.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.0.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.0.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.0.read(src, out)
    }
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

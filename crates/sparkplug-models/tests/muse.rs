//! Muse-Glimmer's text model in the dense program (`dense/muse.rs`) on its tiny fixture: five
//! layers, the first and the last global and without positions, the others with a window of 8.
//!
//! What the numbers have to be comes from the source checkpoint: a forward pass in f64 which agrees
//! with transformers' own model to 2e-5 (crates/sparkplug-format/tests/muse.rs). What they have to be
//! exactly comes from the program itself: windows, passes and slots change no bit.
mod common;

use std::sync::{Arc, OnceLock};

use common::dense::*;
use common::fixed;
use serde_json::{json, Value};
use sparkplug_core::arch::{ChatDialect, ModelArch};
use sparkplug_core::backend::Backend;
use sparkplug_core::engine::{emitted_tokens, Engine, EngineConfig, EngineParts, Event, GenerateRequest, HeadConfig, RouterConfig};
use sparkplug_core::ids::{ArchId, TokenId};
use sparkplug_core::testing::SharedBackend;
use sparkplug_core::weights::{MetaKind, TensorRole, WeightStore};
use sparkplug_core::{CachePolicy, HostStatePool, PoolConfig, ProfileEvidence, ResolvedProfile};
use sparkplug_format::fixture::muse::{self as fx, Feature, Oracle, Variant};
use sparkplug_format::MemStore;
use sparkplug_models::{model_from_store, DenseArch, DenseDims};

const SEED: u64 = 7;
const SLIDING: usize = 3;
const GLOBAL: usize = 2;

fn convert(v: Variant) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let (_, report) = fx::build_artifact(dir.path(), SEED, v).unwrap();
    std::fs::read(&report.output).unwrap()
}

/// The fixture's artifact, converted once.
fn artifact() -> &'static [u8] {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(|| convert(Variant::default()))
}

/// An engine over `bytes` on `backend`, as `edit` configures it. The full head unless a test asks
/// for the screen.
fn open_on(bytes: &[u8], backend: Box<dyn Backend>, edit: impl FnOnce(&mut EngineConfig)) -> Engine {
    let store = Arc::new(MemStore::from_bytes(bytes).unwrap());
    let arch = model_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    let mut cfg = EngineConfig { max_context: 1024, head: HeadConfig { screen: false, ..Default::default() }, ..Default::default() };
    edit(&mut cfg);
    let mut backend = backend;
    let pool_cfg = PoolConfig { slots: 2, capacity_tokens: 1024, checkpoint_budget: 16 << 20, turn_keep: 8 };
    let pool = HostStatePool::new(arch.state_geometry(), pool_cfg, backend.as_mut()).unwrap();
    Engine::open(cfg, EngineParts { arch, weights: store, backend, pool: Box::new(pool) }).unwrap()
}

fn open(edit: impl FnOnce(&mut EngineConfig)) -> Engine {
    open_on(artifact(), Box::new(SharedBackend::new()), edit)
}

fn run(e: &Engine, req: GenerateRequest) -> Vec<Event> {
    e.submit(req).unwrap().collect_blocking()
}

fn cold(prompt: &[TokenId], n: u32) -> GenerateRequest {
    GenerateRequest { cache: CachePolicy::Bypass, ..fixed(prompt, n) }
}

/// A prompt of `n` tokens: five windows long at 41.
fn prompt(n: u32) -> Vec<TokenId> {
    std::iter::once(1).chain((1..n).map(|i| 16 + (i * 53 + 5) % 496)).collect()
}

/// The engine against the source checkpoint: prefilled past the window, then decoded past it again.
/// Once the reference keeps its vectors in BF16 as the program does, the two agree in every
/// rounding (measured: to 1e-6; the bound leaves room for a libm whose last bits differ). A
/// reference that lacks any one part of the block is twenty times the bound away or more, so the
/// program lacks none. Against the exact model the error is what BF16 costs so small a one.
#[test]
fn the_engine_matches_the_reference_model_and_misses_no_part_of_the_block() {
    // |engine − reference| for a logprob, over the standard deviation of the position's logits.
    const TOL: f64 = 0.01;
    let dir = tempfile::tempdir().unwrap();
    let ck = fx::write_checkpoint(dir.path(), SEED, Variant::default()).unwrap();
    let e = open(|_| ());
    let p = prompt(41);
    let ev = run(&e, with_logprobs(&p, 24, CachePolicy::Bypass));
    let (out, lps) = (emitted_tokens(&ev), logprobs(&ev));
    assert_eq!((out.len(), lps.len()), (24, 24));
    let seq = [p.as_slice(), &out].concat();
    let error = |o: Oracle| against_oracle(&lps, &o.logits(&ck, &seq[..seq.len() - 1]).unwrap()[p.len() - 1..], TOL);
    let (worst, right, decided) = error(Oracle { missing: None, bf16: true });
    eprintln!("max |logprob − reference| / SD(logits) = {worst:.2e} over 24 positions × top 8; {decided} argmax decided");
    assert!(worst < TOL, "{worst}");
    assert_eq!(right, decided, "emitted tokens that are the reference's clear argmax");
    assert!(decided >= 12, "only {decided} positions with a clear argmax");
    for f in Feature::ALL {
        let (without, ..) = error(Oracle { missing: Some(f), bf16: true });
        eprintln!("against a reference without {f:?}: {without:.4}");
        assert!(without > 15.0 * TOL, "{f:?}: {without}");
    }
    let (exact, ..) = error(Oracle::default());
    eprintln!("against the exact model: {exact:.4}");
    assert!(exact < 0.15, "{exact}");
}

/// The program of each layer is its own: K16 for a global layer, the host's window for a sliding
/// one, K15 for all of them.
#[test]
fn global_layers_run_k16_and_sliding_layers_their_window() {
    let backend = SharedBackend::new();
    let e = open_on(artifact(), Box::new(backend.clone()), |_| ());
    let i = e.info().runtime_profile;
    assert_eq!(i.resolved, ResolvedProfile::Dense);
    assert_eq!(i.evidence, ProfileEvidence { routed_blocks: 0, dense_blocks: fx::LAYERS as u32 });
    let count = |k: &str| backend.0.lock().unwrap().launch_counts().get(k).copied().unwrap_or(0) as usize;
    let before = [count("K15"), count("K16")];
    assert_eq!(emitted_tokens(&run(&e, cold(&prompt(20), 9))).len(), 9);
    // A prefill pass and eight steps.
    assert_eq!(count("K15") - before[0], 9 * fx::LAYERS);
    assert_eq!(count("K16") - before[1], 9 * GLOBAL);
    assert_eq!(GLOBAL + SLIDING, fx::LAYERS);
    assert!((5..=12).all(|k| count(&format!("K{k:02}")) == 0), "no router, no experts");
}

/// A window no context outgrows is full attention: the host's arithmetic is K16's, to the bit.
#[test]
fn a_window_longer_than_the_context_is_k16() {
    let wide = convert(Variant { window: 512, ..Default::default() });
    let all_k16 = |a: &mut DenseArch| a.dims.block.as_mut().unwrap().windows.fill(None);
    let (mut host, mut k16, mut narrow) = (Seam::new(&wide), Seam::with(&wide, all_k16), Seam::new(artifact()));
    let p = prompt(41);
    let want = k16.prefill(&p);
    assert!(same_bits(&host.prefill(&p), &want));
    assert!(!same_bits(&narrow.prefill(&p), &want), "a window of 8 does not see what the wide one sees");
    let draft: Vec<TokenId> = (0..12).map(|i| 30 + 7 * i).collect();
    let (a, b) = (host.window(41, &draft, None), k16.window(41, &draft, None));
    assert!(a.iter().zip(&b).all(|(x, y)| same_bits(x, y)));
}

/// However a prompt is cut into passes, and whether its tokens are prefilled or decoded: the same
/// logits and the same KV rows, though a pass may begin or end inside a window.
#[test]
fn passes_of_any_length_and_decoding_agree_bit_for_bit() {
    let p = prompt(41);
    let mut whole = Seam::new(artifact());
    let want = whole.prefill(&p);
    let rows = whole.kv_rows(0, 41);
    for pass in [1usize, 5, 8, 9, 20] {
        let mut s = Seam::new(artifact());
        let last = p.chunks(pass).enumerate().map(|(i, c)| s.prefill_at((i * pass) as u64, c)).last().unwrap();
        assert!(same_bits(&last, &want), "passes of {pass}");
        assert!(s.kv_rows(0, 41) == rows, "passes of {pass}: the KV arena");
    }
    let mut s = Seam::new(artifact());
    s.prefill(&p[..3]);
    let last = s.decode(3, &p[3..]).pop().unwrap();
    assert!(same_bits(&last, &want) && s.kv_rows(0, 41) == rows, "decoded from the fourth token on");
}

/// Speculation windows of up to 16 rows, twice the sliding window: the first drafts are out of
/// sight of the last, along a chain and along each path of a tree.
#[test]
fn draft_windows_are_sequential_decoding() {
    chain_windows_are_decoding(artifact());
    tree_windows_are_decoding(artifact());
}

/// The engine's other ways to the same tokens: a prompt in passes of 64, a resumed prefix, two
/// requests at a time.
#[test]
fn chunks_the_prefix_cache_and_a_second_slot_change_no_token() {
    let e = open(|_| ());
    let p = prompt(150);
    let want = emitted_tokens(&run(&e, cold(&p, 24)));
    assert_eq!(want.len(), 24);
    let chunked = open(|c| c.max_prefill_rows = 64);
    assert_eq!(emitted_tokens(&run(&chunked, cold(&p, 24))), want, "in passes of 64");

    let first = emitted_tokens(&run(&e, fixed(&p, 24)));
    assert_eq!(first, want);
    let follow = [p.as_slice(), &first, &prompt(30)[1..]].concat();
    let ev = run(&e, fixed(&follow, 16));
    let Event::Started { cached_tokens, .. } = ev[0] else { panic!("{:?}", ev[0]) };
    assert!(cached_tokens >= 128, "the first request's prefix is restored: {cached_tokens} tokens");
    let resumed = emitted_tokens(&run(&e, cold(&follow, 16)));
    assert_eq!(emitted_tokens(&ev), resumed, "resumed and cold");

    let q = prompt(77);
    let alone = emitted_tokens(&run(&e, cold(&q, 40)));
    let (a, b) = (e.submit(cold(&p, 24)).unwrap(), e.submit(cold(&q, 40)).unwrap());
    assert_eq!((emitted_tokens(&a.collect_blocking()), emitted_tokens(&b.collect_blocking())), (want, alone), "side by side");
}

/// The screen's margin is a distance between raw logits, which a softcap bends: the engine asks for
/// the screen, is refused it, and reads the full head.
#[test]
fn the_q2_screen_stays_off() {
    let (full, asked) = (open(|_| ()), open(|c| c.head = HeadConfig::default()));
    let p = prompt(41);
    assert_eq!(emitted_tokens(&run(&asked, cold(&p, 32))), emitted_tokens(&run(&full, cold(&p, 32))));
    let t = asked.telemetry();
    assert_eq!((t.head_steps(true), t.head_steps(false)), (0, 32));
}

/// A device has none of the four operations the block needs: a request ends with their names, not
/// with the tokens of a model without them.
#[test]
fn a_device_is_refused_by_the_names_of_the_kernels_it_lacks() {
    let e = open_on(artifact(), Box::new(AsDevice::new(true)), |_| ());
    let ev = run(&e, cold(&prompt(12), 4));
    assert!(emitted_tokens(&ev).is_empty(), "{ev:?}");
    let Some(Event::Failed(e)) = ev.last() else { panic!("{ev:?}") };
    let said = e.to_string();
    for name in ["QK-norm (K15)", "sliding window (K16)", "sigmoid gate (K03)", "softcap (K13)", "a device"] {
        assert!(said.contains(name), "{name}: {said}");
    }
}

/// Logits that are not numbers end the request, though a softcap would make finite ones of them.
#[test]
fn a_numeric_fault_is_not_capped_away() {
    let mut bytes = artifact().to_vec();
    let at = MemStore::from_bytes(&bytes).unwrap().tensor(TensorRole::FinalNorm, None).unwrap().desc.offset as usize;
    // An infinite factor in the final norm: every logit is an infinity or not a number.
    bytes[at..at + 2].copy_from_slice(&0x7f80u16.to_le_bytes());
    let ev = run(&open_on(&bytes, Box::new(SharedBackend::new()), |_| ()), cold(&prompt(12), 8));
    assert!(matches!(ev.last(), Some(Event::Failed(e)) if e.to_string().contains("finite")), "{ev:?}");
}

fn params() -> Value {
    let store = MemStore::from_bytes(artifact()).unwrap();
    serde_json::from_slice(store.metadata(MetaKind::Params).unwrap()).unwrap()
}

#[test]
fn the_spec_comes_from_the_artifact() {
    let store = MemStore::from_bytes(artifact()).unwrap();
    let arch = DenseArch::from_store(&store).unwrap();
    let s = arch.spec();
    assert_eq!((arch.id(), s.vocab_size, s.d_model, s.n_blocks, s.max_context), (ArchId::TINY_DENSE, 512, 64, 5, 4096));
    // The context is the model's, not the window's. The engine stops at the first end token; the
    // others are the request's to name.
    assert_eq!((s.bos, s.eos, arch.dims.eos.as_slice(), s.dialect), (fx::BOS, fx::EOS[0], &fx::EOS[..], ChatDialect::Raw));
    assert_eq!((arch.dims.qkv_rows(), arch.dims.gate_rows()), (12 * 16, 8 * 16));
    let b = arch.dims.block.as_ref().unwrap();
    assert_eq!(b.windows, [None, Some(8), Some(8), Some(8), None]);
    assert_eq!(b.rotary, [false, true, true, true, false]);
    assert_eq!((b.post_norm_eps, b.q_scale, b.logit_multiplier, b.logit_softcap), (1e-8, 3.87, 0.5, 20.0));
}

/// Parameters this runtime does not know, or that do not say the whole block, are refused: each is
/// a part of the model the program would run without.
#[test]
fn incomplete_or_unknown_parameters_are_refused() {
    let parse = |v: &Value| DenseDims::from_params(v.to_string().as_bytes());
    let good = params();
    assert!(parse(&good).is_ok());
    let refuse = |edit: &dyn Fn(&mut Value), says: &str| {
        let mut v = good.clone();
        edit(&mut v);
        let e = parse(&v).unwrap_err().to_string();
        assert!(e.contains(says), "expected `{says}`: {e}");
    };
    refuse(&|v| v["attn_bias"] = json!(true), "`attn_bias` is not known");
    refuse(&|v| v["block"]["kind"] = json!("muse_spark"), "muse_spark");
    refuse(&|v| v["block"]["scale"] = json!(1.0), "`scale` is not known");
    refuse(&|v| v["block"] = json!("muse_glimmer"), "params.json: block");
    for k in ["post_norm_eps", "q_scale", "logit_multiplier", "logit_softcap", "layer_windows", "layer_rotary"] {
        refuse(&|v| drop(v["block"].as_object_mut().unwrap().remove(k)), k);
    }
    refuse(&|v| v["block"]["layer_windows"][1] = json!(0), "layer_windows holds 0");
    refuse(&|v| v["block"]["layer_windows"] = json!([8]), "not a list of 5 layers");
    refuse(&|v| v["block"]["layer_rotary"][1] = json!(1), "layer_rotary holds 1");
    refuse(&|v| v["eos_token_ids"] = json!([]), "special tokens");
    refuse(&|v| v["eos_token_ids"] = json!([497, 512]), "special tokens");
}

/// The rotation of a layer without positions is a row of zeros, and the runtime checks that it is.
#[test]
fn a_rotation_where_there_should_be_none_is_refused() {
    let mut bytes = artifact().to_vec();
    let at = MemStore::from_bytes(&bytes).unwrap().tensor(TensorRole::RopeInvFreq, None).unwrap().desc.offset as usize;
    bytes[at + fx::HEAD_DIM / 2 * 4..][..4].copy_from_slice(&1.0f32.to_le_bytes());
    let e = DenseArch::from_store(&MemStore::from_bytes(&bytes).unwrap()).unwrap_err().to_string();
    assert!(e.contains("row of zeros"), "{e}");
}

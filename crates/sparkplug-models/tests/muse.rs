//! Muse-Glimmer's text model in the dense program (`dense/muse.rs`) on its tiny fixture: five
//! layers, the first and the last global and without positions, the others with a window of 8.
//!
//! What the numbers have to be comes from the source checkpoint: a forward pass in f64 which agrees
//! with transformers' own model to 2e-5 (crates/sparkplug-format/tests/muse.rs). What they have to be
//! exactly comes from the program itself: windows, passes and slots change no bit.
mod common;

use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use common::dense::*;
use common::fixed;
use serde_json::{json, Value};
use sparkplug_core::arch::{ChatDialect, ModelArch};
use sparkplug_core::backend::Backend;
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, HeadConfig, RouterConfig,
};
use sparkplug_core::ids::{ArchId, RecipeId, TokenId};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16};
use sparkplug_core::testing::SharedBackend;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::weights::{MetaKind, TensorRole, WeightStore};
use sparkplug_core::{CachePolicy, HostStatePool, PoolConfig, ProfileEvidence, ResolvedProfile};
use sparkplug_format::chat::{ChatFormat, Request};
use sparkplug_format::convert::safetensors::Checkpoint;
use sparkplug_format::fixture::muse::{self as fx, Feature, Oracle, Variant};
use sparkplug_format::fixture::{wide, D};
use sparkplug_format::{verify, ConvertOptions, MemStore, MmapStore, ResidencyPolicy, Tekken, VerifySources};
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
    open_store(Arc::new(MemStore::from_bytes(bytes).unwrap()), backend, edit)
}

fn open_store(store: Arc<dyn WeightStore>, backend: Box<dyn Backend>, edit: impl FnOnce(&mut EngineConfig)) -> Engine {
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

/// The program of each layer is its own: K16 for a global layer, K16 with a window for a sliding one,
/// K15 for all of them. The steps are replays of a graph.
#[test]
fn global_layers_run_k16_and_sliding_layers_their_window() {
    let backend = SharedBackend::new();
    let e = open_on(artifact(), Box::new(backend.clone()), |_| ());
    let i = e.info().runtime_profile;
    assert_eq!(i.resolved, ResolvedProfile::Dense);
    assert_eq!(i.evidence, ProfileEvidence { routed_blocks: 0, dense_blocks: fx::LAYERS as u32 });
    let count = |k: &str| backend.0.lock().unwrap().launch_counts().get(k).copied().unwrap_or(0) as usize;
    let (before, windows) = ([count("K15"), count("K16")], count("attend_window"));
    assert_eq!(emitted_tokens(&run(&e, cold(&prompt(20), 9))).len(), 9);
    // A prefill pass and nine steps, the first token's among them.
    assert_eq!(count("K15") - before[0], 10 * fx::LAYERS);
    assert_eq!((count("K16") - before[1], count("attend_window") - windows), (10 * GLOBAL, 10 * SLIDING));
    assert_eq!(e.stats().graph_programs, 9);
    assert!((5..=12).all(|k| count(&format!("K{k:02}")) == 0), "no router, no experts");
}

/// A window no context outgrows is full attention: the arithmetic is K16's, to the bit.
#[test]
fn a_window_longer_than_the_context_is_k16() {
    let wide = convert(Variant { window: 512, ..Default::default() });
    let all_k16 = |a: &mut DenseArch| a.dims.block.as_mut().unwrap().windows.fill(None);
    let (mut windows, mut k16, mut narrow) = (Seam::new(&wide), Seam::with(&wide, all_k16), Seam::new(artifact()));
    let p = prompt(41);
    let want = k16.prefill(&p);
    assert!(same_bits(&windows.prefill(&p), &want));
    assert!(!same_bits(&narrow.prefill(&p), &want), "a window of 8 does not see what the wide one sees");
    let draft: Vec<TokenId> = (0..12).map(|i| 30 + 7 * i).collect();
    let (a, b) = (windows.window(41, &draft, None), k16.window(41, &draft, None));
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

/// The program with the first layer alone, its window and its rotation as given: what of a prompt
/// reaches the last row is what one attention lets through.
fn one_layer(window: Option<u32>, rotary: bool) -> Seam {
    Seam::with(artifact(), |a| {
        a.dims.layers = 1;
        let b = a.dims.block.as_mut().unwrap();
        (b.windows[0], b.rotary[0]) = (window, rotary);
    })
}

/// `p` with another token `back` positions before its last.
fn changed(p: &[TokenId], back: usize) -> Vec<TokenId> {
    let mut q = p.to_vec();
    let at = p.len() - 1 - back;
    q[at] = 16 + (p[at] + 100) % 496;
    q
}

/// The largest difference between two rows of logits, in standard deviations of the first.
fn distance(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let mean = a.iter().map(|&x| x as f64).sum::<f64>() / n;
    let sd = (a.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
    a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max) / sd
}

/// The last row of a sliding layer sees its own token and the ones before it in the window, to the
/// bit nothing of any other; the last row of a global layer sees the whole prompt. Rotated or not:
/// the window and the rotation are two settings.
#[test]
fn a_sliding_layer_sees_its_window_and_a_global_layer_the_whole_prompt() {
    let p = prompt(41);
    for (window, rotary) in [(Some(8), true), (Some(8), false), (Some(1), true), (Some(40), true), (None, false), (None, true)] {
        let mut s = one_layer(window, rotary);
        let want = s.prefill(&p);
        let reach = window.map_or(p.len(), |w| w as usize);
        for back in 0..p.len() {
            let unseen = same_bits(&s.prefill(&changed(&p, back)), &want);
            assert_eq!(unseen, back >= reach, "window {window:?}, rotary {rotary}: the token {back} positions back");
        }
    }
}

/// Windows add up over the layers: through five of 8 positions the last row hears of 36 tokens, its
/// own included. The released pattern, whose first and last layers are global, hears of them all.
#[test]
fn windows_add_up_over_the_layers_and_global_layers_see_past_them() {
    let p = prompt(60);
    let mut sliding = Seam::with(artifact(), |a| a.dims.block.as_mut().unwrap().windows.fill(Some(8)));
    let mut released = Seam::new(artifact());
    let (a, b) = (sliding.prefill(&p), released.prefill(&p));
    for back in 0..p.len() {
        let q = changed(&p, back);
        let unseen = same_bits(&sliding.prefill(&q), &a);
        assert!(if back < 8 { !unseen } else { back < 36 || unseen }, "five windows: the token {back} positions back");
        assert!(!same_bits(&released.prefill(&q), &b), "the released pattern: the token {back} positions back");
    }
    assert!((8..36).any(|back| !same_bits(&sliding.prefill(&changed(&p, back)), &a)), "no layer passes on what it saw");
}

/// Without positions the last row sees a set of tokens, in whatever order they came. With them it
/// sees how far back each token is, but not where in the text that is.
#[test]
fn a_layer_without_positions_sees_a_set_and_a_rotary_layer_distances() {
    // Rounding to BF16 alone (a rotated key has other digits), and a difference in what is computed.
    const SAME: f64 = 0.05;
    const OTHER: f64 = 0.5;
    let p = prompt(41);
    let mut reversed = p.clone();
    reversed[..40].reverse();
    let moved = |s: &mut Seam, start: u64, q: &[TokenId]| {
        let want = s.prefill(&p);
        distance(&want, &s.prefill_at(start, q))
    };
    let (mut nope, mut rotary, mut sliding) = (one_layer(None, false), one_layer(None, true), one_layer(Some(8), true));
    let order = [moved(&mut nope, 0, &reversed), moved(&mut rotary, 0, &reversed)];
    let shift = moved(&mut sliding, 300, &p);
    eprintln!("the first 40 tokens reversed: {:.1e} without positions, {:.2} with them; 300 positions on: {shift:.1e}", order[0], order[1]);
    assert!(order[0] < SAME && order[1] > OTHER, "{order:?}");
    assert!(shift < SAME, "{shift}");
}

/// What the arena keeps of a token. In a layer without positions the key is the token's alone; in a
/// rotary layer it is that key turned by its position, which at position 0 is not at all. The value
/// is the same in both, and a key's mean square is one: K15 rotates what was normalised.
#[test]
fn the_arena_keeps_the_keys_of_a_layer_without_positions_unrotated() {
    let p = [77, 30, 77, 31, 77];
    let rows = |rotary: bool| -> Vec<[Vec<f32>; 2]> {
        let mut s = one_layer(None, rotary);
        s.prefill(&p);
        let row = |i| bf16_slice_to_f32(&s.kv_rows(i, 1));
        (0..5).map(row).map(|r| [r[..r.len() / 2].to_vec(), r[r.len() / 2..].to_vec()]).collect()
    };
    let (nope, rotary) = (rows(false), rows(true));
    assert_eq!(nope[0][0].len(), fx::KV_HEADS * fx::HEAD_DIM);
    assert!(nope[0] == nope[2] && nope[0] == nope[4] && nope[0] != nope[1], "the token alone");
    assert_eq!(rotary[0], nope[0], "position 0");
    for at in [2, 4] {
        assert!(rotary[at][0] != nope[at][0] && rotary[at][1] == nope[at][1], "position {at}");
    }
    assert_ne!(rotary[2][0], rotary[4][0]);
    for (at, r) in nope.iter().chain(&rotary).enumerate() {
        for head in r[0].chunks(fx::HEAD_DIM) {
            let square = head.iter().map(|x| x * x).sum::<f32>() / fx::HEAD_DIM as f32;
            assert!((square - 1.0).abs() < 0.01, "row {at}: the mean square of a key is {square}");
        }
    }
}

/// Forty windows into a prompt the bounds of the windows are still where the reference has them, and
/// its angles the reference's. The bound is wider than near the start: an angle of a hundred radians
/// has fewer digits in f32, and one rounding to BF16 that falls the other way moves a logprob by a
/// hundredth of a standard deviation. A window of one position more or less moves it by far more.
#[test]
fn far_beyond_the_window_the_engine_still_matches_the_reference_model() {
    const TOL: f64 = 0.05;
    let p = prompt(320);
    let ev = run(&open(|_| ()), with_logprobs(&p, 12, CachePolicy::Bypass));
    let (out, lps) = (emitted_tokens(&ev), logprobs(&ev));
    let seq = [p.as_slice(), &out[..11]].concat();
    let dir = tempfile::tempdir().unwrap();
    let error = |window: u64| {
        let ck = fx::write_checkpoint(dir.path(), SEED, Variant { window, ..Default::default() }).unwrap();
        let want = Oracle { missing: None, bf16: true }.logits(&ck, &seq).unwrap();
        against_oracle(&lps, &want[p.len() - 1..], TOL)
    };
    let (worst, right, decided) = error(fx::WINDOW);
    let off = [error(fx::WINDOW - 1).0, error(fx::WINDOW + 1).0];
    eprintln!("positions 319 to 330: {worst:.2e} from the reference, {off:.2?} from windows of 7 and 9; {decided} argmax decided");
    assert!(worst < TOL && right == decided && decided >= 6, "{worst}, {right} of {decided}");
    assert!(off.iter().all(|&o| o > 5.0 * TOL), "{off:?}");
}

/// Overwrites a BF16 tensor of a checkpoint with what `f` makes of its values.
fn edit(checkpoint: &Path, name: &str, f: impl FnOnce(&mut [f32])) {
    let c = Checkpoint::open(checkpoint).unwrap();
    let (e, mut v) = (c.entry(name).unwrap(), c.read_f32(name).unwrap());
    f(&mut v);
    let bytes: Vec<u8> = v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect();
    assert_eq!((e.dtype.as_str(), e.len), ("BF16", bytes.len() as u64));
    std::fs::OpenOptions::new().write(true).open(&c.shards[e.shard].path).unwrap().write_all_at(&bytes, e.start).unwrap();
}

/// The checkpoint of [`artifact`] with the gate of every element of every attention at `sign` times
/// something large. Element 0 of a residual is made to be positive and to stay what the embedding
/// put there, and the gates read it alone.
fn with_every_gate(dir: &Path, sign: f32) -> PathBuf {
    let ck = fx::write_checkpoint(dir, SEED, Variant::default()).unwrap();
    edit(&ck, "model.language_model.embed_tokens.weight", |v| {
        for row in v.chunks_mut(D) {
            row[0] = row[1..].iter().map(|x| x * x).sum::<f32>().sqrt();
        }
    });
    for l in 0..fx::LAYERS {
        let name = |s: &str| format!("model.language_model.layers.{l}.{s}.weight");
        // Factors 1 + w: one on what the gate reads, none on what a sublayer would add to it.
        edit(&ck, &name("input_layernorm"), |v| v[0] = 0.0);
        edit(&ck, &name("post_attention_layernorm"), |v| v[0] = -1.0);
        edit(&ck, &name("post_feedforward_layernorm"), |v| v[0] = -1.0);
        edit(&ck, &name("self_attn.gate_proj"), |v| {
            v.fill(0.0);
            v.chunks_mut(D).for_each(|row| row[0] = 50.0 * sign);
        });
    }
    ck
}

/// The bytes of the artifact of `ck`, converted with its default recipe and verified against it.
fn converted(ck: &Path, out: &Path) -> Vec<u8> {
    let mut o = ConvertOptions::new(ck, out);
    o.recipe = sparkplug_format::convert::default_recipe(ck, false).unwrap();
    (o.reproducible, o.threads) = (true, Some(2));
    sparkplug_format::convert(&o).unwrap();
    let r = verify(out, Some(&VerifySources { checkpoint: Some(ck.to_path_buf()), w25: None })).unwrap();
    assert!(r.tensors > 0 && r.sampled_tensors > 0, "{r:?}");
    std::fs::read(out).unwrap()
}

/// The gate decides what a token keeps of its attention. Shut everywhere, a token hears of no other:
/// its logits are its own, wherever it stands and whatever came before it. Open everywhere, the
/// model is the one without a gate.
#[test]
fn a_shut_gate_cuts_a_token_off_and_an_open_one_is_none() {
    let dir = tempfile::tempdir().unwrap();
    let p = prompt(41);
    let shut = converted(&with_every_gate(&dir.path().join("shut"), -1.0), &dir.path().join("shut.splug"));
    let alone = Seam::new(&shut).prefill(&p[40..]);
    let other: Vec<TokenId> = p[..40].iter().map(|t| 16 + (t + 9) % 496).chain([p[40]]).collect();
    for context in [&p, &other] {
        assert!(same_bits(&Seam::new(&shut).prefill(context), &alone), "shut");
    }
    assert!(!same_bits(&Seam::new(&shut).prefill(&p[39..40]), &alone), "another token has other logits");

    let ck = with_every_gate(&dir.path().join("open"), 1.0);
    let open = converted(&ck, &dir.path().join("open.splug"));
    assert!(!same_bits(&Seam::new(&open).prefill(&other), &Seam::new(&open).prefill(&p)), "open: the context counts");
    let ev = run(&open_on(&open, Box::new(SharedBackend::new()), |_| ()), with_logprobs(&p, 1, CachePolicy::Bypass));
    let ungated = Oracle { missing: Some(Feature::Gate), bf16: true }.logits(&ck, &p).unwrap();
    let (worst, ..) = against_oracle(&logprobs(&ev), &ungated[40..], 0.01);
    assert!(worst < 0.01, "open: {worst} from the reference without a gate");
}

/// Speculation windows of up to 16 rows, twice the sliding window: the first drafts are out of
/// sight of the last, along a chain and along each path of a tree.
#[test]
fn draft_windows_are_sequential_decoding() {
    chain_windows_are_decoding(artifact());
    tree_windows_are_decoding(artifact());
}

/// As wide as the released model, too, in one layer of each kind.
#[test]
fn at_the_released_widths_passes_and_windows_are_decoding() {
    let bytes = wide::artifact(&wide::muse(), RecipeId::INT4, SEED).unwrap();
    let p = prompt(4);
    let (one, many) = std::thread::scope(|s| {
        let one = s.spawn(|| Seam::new(&bytes).decode(0, &p));
        let mut seam = Seam::new(&bytes);
        let mut many = vec![seam.prefill(&p[..2])];
        many.extend(seam.window(2, &p[2..], None));
        (one.join().unwrap(), many)
    });
    for (r, (a, b)) in one[1..].iter().zip(&many).enumerate() {
        assert!(same_bits(a, b), "position {}", r + 1);
        // Scores as far apart as a model's, and within the softcap.
        let best = a[argmax(a) as usize];
        let mean = a.iter().sum::<f32>() / a.len() as f32;
        assert!(best - mean > 1.0 && a.iter().all(|z| z.abs() < 20.0), "position {}: {best} over {mean}", r + 1);
    }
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

/// A device has none of the four operations the block needs beyond K01 to K16: the engine does not
/// open, and says their names.
#[test]
fn a_device_is_refused_by_the_names_of_the_kernels_it_lacks() {
    let store = Arc::new(MemStore::from_bytes(artifact()).unwrap());
    let arch = model_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    let mut device = AsDevice::new(true);
    let pool = PoolConfig { slots: 1, capacity_tokens: 1024, checkpoint_budget: 0, turn_keep: 0 };
    let pool = Box::new(HostStatePool::new(arch.state_geometry(), pool, &mut device).unwrap());
    let parts = EngineParts { arch, weights: store, backend: Box::new(device), pool };
    let said = Engine::open(EngineConfig { max_context: 1024, ..Default::default() }, parts).err().unwrap().to_string();
    assert!(said.contains("qk_norm (K15), attend_window (K16), linear_gate (K03), softcap (K13) on a device"), "{said}");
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

/// From a chat request to a text, by what the artifact holds and nothing else: a checkpoint in the
/// shape of the release, with its `tokenizer.json`, is converted, verified and mapped; the request is
/// rendered in the model's format with the artifact's tokenizer; the engine answers, stops at the model's end
/// of turn, and the tokens are text again. The next turn resumes from the first.
#[test]
fn a_chat_request_is_answered_in_text_and_ends_with_the_turn() {
    const EOT: TokenId = fx::EOS[1];
    let dir = tempfile::tempdir().unwrap();
    let ck = fx::write_checkpoint(dir.path(), SEED, Variant::default()).unwrap();
    // What a server would hold: the mapped artifact, its tokenizer and its format.
    let served = |name: &str| {
        let out = dir.path().join(name);
        converted(&ck, &out);
        let store = Arc::new(MmapStore::open(&out, ResidencyPolicy::Auto).unwrap());
        let (tokenizer, format) = (Tekken::from_store(store.as_ref()).unwrap(), ChatFormat::of(store.as_ref()).unwrap());
        assert_eq!(format, ChatFormat::MuseGlimmer);
        let render = move |messages: Value| {
            let request = json!({"messages": messages, "reasoning_effort": "low"}).to_string();
            format.render(&Request::from_json(&request).unwrap()).unwrap().tokens(&tokenizer).unwrap()
        };
        (open_store(store.clone(), Box::new(SharedBackend::new()), |_| ()), render, Tekken::from_store(store.as_ref()).unwrap())
    };
    // The engine stops at the model's first end token; the other is the request's to name.
    let turn = |ids: &[TokenId]| GenerateRequest { stop_token_ids: fx::EOS[1..].iter().copied().collect(), ..GenerateRequest::greedy(ids.to_vec(), 24) };
    let first = json!([{"role": "system", "content": "Answer in one line."}, {"role": "user", "content": "Which lists are linked?"}]);

    let (e, render, t) = served("random.splug");
    let ids = render(first.clone());
    let mut opening = vec![t.special("<|start|>").unwrap()];
    t.encode("assistant", &mut opening);
    assert!(ids[0] == fx::BOS && ids.ends_with(&opening), "{ids:?}");
    let ev = run(&e, GenerateRequest { logprobs: Some(8), ..turn(&ids) });
    let said = emitted_tokens(&ev);
    // Random weights end no turn. They say what the reference model says, as closely as so far into
    // a text ([`far_beyond_the_window_the_engine_still_matches_the_reference_model`]).
    assert_eq!((said.len(), finish_reason(&ev)), (24, Some(FinishReason::Length)), "{ev:?}");
    let seq = [ids.as_slice(), &said].concat();
    let logits = Oracle { missing: None, bf16: true }.logits(&ck, &seq[..seq.len() - 1]).unwrap();
    let (worst, right, decided) = against_oracle(&logprobs(&ev), &logits[ids.len() - 1..], 0.05);
    eprintln!("a prompt of {} tokens: {worst:.2e} from the reference over 24 tokens; {decided} argmax decided", ids.len());
    assert!(worst < 0.05 && right == decided && decided >= 6, "{worst}, {right} of {decided}");

    // A model that ends its turn where this one says its sixth new token: the two rows of the head
    // change places.
    let end = (5..24).find(|&i| !said[..i].contains(&said[i]) && !t.is_special(said[i])).unwrap();
    assert!(!said.contains(&EOT));
    edit(&ck, "lm_head.weight", |v| (0..D).for_each(|i| v.swap(said[end] as usize * D + i, EOT as usize * D + i)));
    let (e, render, t) = served("ends.splug");
    let ev = run(&e, turn(&ids));
    let out = emitted_tokens(&ev);
    assert_eq!((out.split_last(), finish_reason(&ev)), (Some((&EOT, &said[..end])), Some(FinishReason::Stop)), "{ev:?}");
    let mut decoder = t.decode_stream();
    let mut text: String = out.iter().map(|&id| decoder.push(id)).collect();
    text += &decoder.finish();
    let bytes: Vec<u8> = said[..end].iter().flat_map(|&id| t.token_bytes(id)).collect();
    assert_eq!(text, String::from_utf8_lossy(&bytes));
    assert!(!text.is_empty() && !text.contains("<|"), "{text:?}");

    let mut next = first.as_array().unwrap().clone();
    next.extend([json!({"role": "assistant", "content": text}), json!({"role": "user", "content": "And which are not?"})]);
    let more = render(Value::Array(next));
    assert!(more.len() > ids.len() && ids.len() > 64, "{} tokens, then {}", ids.len(), more.len());
    let ev = run(&e, turn(&more));
    let Event::Started { cached_tokens, .. } = ev[0] else { panic!("{:?}", ev[0]) };
    assert!(cached_tokens >= 64, "the turn before is not read again: {cached_tokens} tokens");
    let mut again = turn(&more);
    again.cache = CachePolicy::Bypass;
    assert_eq!(emitted_tokens(&ev), emitted_tokens(&run(&e, again)), "resumed and cold");
}

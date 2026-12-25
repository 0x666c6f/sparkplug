//! Speculation on the device (feature `cuda`): the drafter's program and windows of 1 + K rows on
//! `CudaBackend`, against K = 0 — the logic of G-X1 on the tiny fixture, where every kernel the
//! program launches runs on the device.
//!
//! The tiny fixture's drafter is rarely right, so the windows that matter — drafts accepted,
//! rejected, and both in one window — are scripted: a hook rewrites the draft head's choices
//! right after it made them, which is where verification, the commit row, the state rings'
//! rollback and the drafter's own KV rows are exercised on demand. The same runs go through the
//! shadow backend, which holds every launch of a speculative step to its tolerance, and through
//! the host-sampled path (the trunk, the host's samples, then the drafter and verification as a
//! second program).
//!
//! At a temperature above 0 the tokens are K14's draws on the device (`tests/sample.rs` holds
//! the kernel to the reference); here the engine's use of them: the tokens of the reference
//! backend at every K, the shadow backend over sampled windows, and the step K14 hands back to
//! the host when a draw does not fit its working set.
#![cfg(feature = "cuda")]

mod common;

use std::sync::{Arc, Mutex};

use common::{rig, rig_cfg, rig_on, rig_window, Rig, Which};
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::{Backend, Dev, KernelCall, SpkSampleArgs, SpkStepCtl, SPK_HEAD_ARGMAX, SPK_SV_SAMPLE};
use sparkplug_core::engine::{emitted_tokens, EngineConfig, Event, GenerateRequest, HeadConfig, Precapture, Timings};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::state::CachePolicy;
use sparkplug_core::telemetry::HeadFallback;
use sparkplug_core::testing::{AfterLaunch, InterposedBackend};
use sparkplug_core::SamplingParams;
use sparkplug_cuda::shadow::ShadowBackend;
use sparkplug_cuda::CudaBackend;

const VOCAB: u32 = 512;

/// What a test makes of one draft.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Draft {
    /// What the drafter wrote.
    Natural,
    /// The token the request will emit at the draft's position.
    Right,
    /// Another token.
    Wrong,
}

#[derive(Default)]
struct ScriptState {
    prompt_len: usize,
    /// The tokens the request emits (from a run without drafts).
    truth: Vec<TokenId>,
    /// Per program that drafts (the first token, then each step), its drafts, the last of which
    /// goes for those after it; cycled.
    pattern: Vec<Vec<Draft>>,
    programs: usize,
    ctl: Dev,
    /// Drafts rewritten, `[right, wrong]`.
    rewritten: [u64; 2],
}

#[derive(Clone, Default)]
struct Script(Arc<Mutex<ScriptState>>);

impl Script {
    fn set(&self, prompt_len: usize, truth: &[TokenId], pattern: &[impl AsRef<[Draft]>]) {
        let mut s = self.0.lock().unwrap();
        let pattern = pattern.iter().map(|drafts| drafts.as_ref().to_vec()).collect();
        (s.prompt_len, s.truth, s.pattern, s.programs, s.rewritten) = (prompt_len, truth.to_vec(), pattern, 0, [0, 0]);
    }

    /// No drafts rewritten, for a run without any.
    fn clear(&self) {
        *self.0.lock().unwrap() = ScriptState::default();
    }

    fn rewritten(&self) -> (u64, u64) {
        let s = self.0.lock().unwrap();
        (s.rewritten[0], s.rewritten[1])
    }

    /// After the draft head (K13 over the shortlist, its argmax into `ctl->window_ids[1 + j]`):
    /// K14 has advanced the block, so draft `j` is the token at `position + 1 + j`. The device's
    /// launches are asynchronous: the hook waits for them before it reads or writes.
    fn hook(&self) -> AfterLaunch {
        let state = self.0.clone();
        Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| {
            let mut st = state.lock().unwrap();
            match call {
                KernelCall::SampleVerify(a) => st.ctl = a.ctl,
                KernelCall::HeadScreen(a) if a.ops & SPK_HEAD_ARGMAX != 0 && a.shortlist != 0 && st.ctl != 0 => {
                    let j = ((a.argmax_out - st.ctl - SpkStepCtl::window_id_offset(1)) / 4) as usize;
                    if j == 0 {
                        st.programs += 1;
                    }
                    if st.pattern.is_empty() {
                        return;
                    }
                    backend.sync().unwrap();
                    let mut bytes = [0u8; SpkStepCtl::BYTES];
                    backend.read(st.ctl, &mut bytes).unwrap();
                    let ctl = SpkStepCtl::from_bytes(&bytes);
                    let drafts = &st.pattern[(st.programs - 1) % st.pattern.len()];
                    let kind = drafts[j.min(drafts.len() - 1)];
                    let at = (ctl.position as usize + 1 + j).checked_sub(st.prompt_len);
                    let Some(&truth) = at.and_then(|i| st.truth.get(i)) else { return };
                    let token = match kind {
                        Draft::Natural => return,
                        Draft::Right => truth,
                        Draft::Wrong => (truth + 1) % VOCAB,
                    };
                    backend.write(a.argmax_out, &token.to_le_bytes()).unwrap();
                    st.rewritten[(kind == Draft::Wrong) as usize] += 1;
                }
                _ => {}
            }
        })
    }
}

fn generate(r: &Rig, prompt: &[TokenId], n: u32, k: u8, logprobs: Option<u8>) -> (Vec<TokenId>, Timings) {
    generate_with(r, prompt, n, k, logprobs, SamplingParams::greedy())
}

fn generate_with(r: &Rig, prompt: &[TokenId], n: u32, k: u8, logprobs: Option<u8>, sampling: SamplingParams) -> (Vec<TokenId>, Timings) {
    let req = GenerateRequest { k: Some(k), logprobs, sampling, cache: CachePolicy::Bypass, ignore_eos: true, ..GenerateRequest::greedy(prompt.to_vec(), n) };
    let ev = r.run(req);
    let timings = ev.iter().find_map(|e| if let Event::Finished { timings, .. } = e { Some(*timings) } else { None });
    (emitted_tokens(&ev), timings.unwrap_or_else(|| panic!("the generation did not finish: {ev:?}")))
}

/// The scripted patterns: every draft right, every draft wrong, and windows that accept none, one
/// or both in turn, with the drafter's own drafts in between.
fn patterns() -> Vec<(&'static str, Vec<[Draft; 2]>)> {
    use Draft::*;
    vec![
        ("all right", vec![[Right, Right]]),
        ("all wrong", vec![[Wrong, Wrong]]),
        ("first right", vec![[Right, Wrong]]),
        ("second right only", vec![[Wrong, Right]]),
        ("mixed", vec![[Right, Right], [Wrong, Right], [Right, Wrong], [Natural, Natural], [Right, Right], [Wrong, Wrong]]),
    ]
}

#[test]
fn k1_and_k2_on_the_device_emit_the_tokens_of_k0() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let reference = rig(Which::Reference, recipe, 8_192);
        let device = rig(Which::Cuda, recipe, 8_192);
        // Around the checkpoint grid (the commit of a window may cross a multiple of 64), a short
        // prompt and a long one.
        for len in [5usize, 62, 63, 64, 65, 150] {
            let prompt = reference.long_prompt(len);
            let (want, _) = generate(&reference, &prompt, 48, 0, None);
            assert_eq!(want.len(), 48);
            for k in [0u8, 1, 2] {
                let (got, t) = generate(&device, &prompt, 48, k, None);
                assert_eq!(got, want, "{}: a prompt of {len} tokens at K = {k}", recipe.name());
                assert!(k > 0 || t.mean_a == 1.0, "K = 0 commits one token per step: {}", t.mean_a);
            }
        }
    }
}

#[test]
fn scripted_drafts_of_every_outcome_commit_and_roll_back_exactly_on_the_device() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let script = Script::default();
        let device = rig_on(Box::new(InterposedBackend::new(CudaBackend::new().unwrap()).after(script.hook())), recipe, 8_192);
        for len in [40usize, 63] {
            let prompt = device.long_prompt(len);
            script.clear();
            let (truth, _) = generate(&device, &prompt, 64, 0, None);
            assert_eq!(truth.len(), 64);
            for (name, pattern) in patterns() {
                for k in [1u8, 2] {
                    script.set(len, &truth, &pattern);
                    let (got, t) = generate(&device, &prompt, 64, k, None);
                    let what = format!("{}: prompt {len}, K = {k}, drafts {name}", recipe.name());
                    assert_eq!(got, truth, "{what}");
                    let (right, wrong) = script.rewritten();
                    match name {
                        // Every window of 1 + K rows commits all of them (the last ones are cut
                        // by the token budget).
                        "all right" => assert!(wrong == 0 && t.mean_a > 0.8 * (1.0 + k as f64), "{what}: mean_a {} over {} steps", t.mean_a, t.steps),
                        // A wrong first draft rejects the second whatever it is.
                        "all wrong" | "second right only" => assert!(right + wrong > 0 && t.mean_a == 1.0, "{what}: mean_a {}", t.mean_a),
                        "first right" => assert!(t.mean_a > 1.7 && t.mean_a <= 2.0, "{what}: mean_a {}", t.mean_a),
                        _ => assert!(right > 0 && wrong > 0 && t.mean_a > 1.0, "{what}: mean_a {}", t.mean_a),
                    }
                }
            }
        }
    }
}

/// The host-sampled step with a drafter: the trunk and the head as one program, the host's
/// samples, then the drafter and K14's verification as a second one (`logprobs` forces the site).
#[test]
fn host_sampled_speculation_on_the_device_emits_the_tokens_of_k0() {
    let recipe = RecipeId::W25_INT4_MXFP8;
    let script = Script::default();
    let device = rig_on(Box::new(InterposedBackend::new(CudaBackend::new().unwrap()).after(script.hook())), recipe, 8_192);
    let prompt = device.long_prompt(50);
    let (truth, _) = generate(&device, &prompt, 40, 0, None);
    for (name, pattern) in patterns() {
        script.set(50, &truth, &pattern);
        let (got, t) = generate(&device, &prompt, 40, 2, Some(1));
        assert_eq!(got, truth, "host-sampled, drafts {name}");
        if name == "all right" {
            assert!(t.mean_a > 2.4, "host-sampled, every draft right: mean_a {}", t.mean_a);
        }
    }
}

/// Every launch of speculative steps — windows of three rows with drafts accepted and rejected —
/// on the device and on the reference backend over the same memory, each output within its
/// tolerance; and the tokens are those of K = 0.
#[test]
fn the_shadow_backend_holds_every_launch_of_scripted_speculation() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let script = Script::default();
        let (shadow, parity) = ShadowBackend::new().unwrap();
        let r = rig_on(Box::new(InterposedBackend::new(shadow).after(script.hook())), recipe, 8_192);
        let prompt = r.long_prompt(40);
        let (truth, _) = generate(&r, &prompt, 24, 0, None);
        let mixed = patterns().pop().unwrap().1;
        script.set(40, &truth, &mixed);
        let (got, t) = generate(&r, &prompt, 24, 2, None);
        assert_eq!(got, truth, "{}", recipe.name());
        assert!(t.mean_a > 1.0, "{}: no draft was accepted", recipe.name());
        let rep = parity.snapshot();
        eprintln!("{}", rep.table());
        assert!(rep.failures.is_empty(), "{}: {} parity failures, first:\n{}", recipe.name(), rep.failed, rep.failures.join("\n"));
        assert!(rep.reference_only().is_empty(), "{}: families on the reference only: {:?}", recipe.name(), rep.reference_only());
    }
}

/// Windows that commit 1, 2, … 1 + K rows in turn, then one of the drafter's own drafts.
fn ladder(k: u8) -> Vec<Vec<Draft>> {
    let first_right = |n: u8| (0..k).map(|j| if j < n { Draft::Right } else { Draft::Wrong }).collect();
    (0..=k).map(first_right).chain([vec![Draft::Natural]]).collect()
}

/// Windows of four to eight rows on the device (K = 3 … 7 over a ring of K + 2 states), committing
/// any number of their rows: the tokens of K = 0, greedy and sampled, drawn by K14 and by the host.
#[test]
fn windows_of_up_to_eight_rows_on_the_device_emit_the_tokens_of_k0() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        for k in 3..=7u8 {
            let script = Script::default();
            let cuda = InterposedBackend::new(CudaBackend::new().unwrap()).after(script.hook());
            let cfg = EngineConfig { max_prefill_rows: 8_192, ..Default::default() };
            let device = rig_window(Box::new(cuda), recipe, WindowLimits::for_k(k).unwrap(), cfg);
            assert_eq!(device.engine.info().max_k, k);
            for (len, logprobs, sampling) in
                [(40usize, None, SamplingParams::greedy()), (63, None, warm(k as u64).remove(0)), (17, Some(1), SamplingParams::greedy())]
            {
                let prompt = device.long_prompt(len);
                script.clear();
                let (truth, _) = generate_with(&device, &prompt, 90, 0, logprobs, sampling.clone());
                script.set(len, &truth, &ladder(k));
                let (got, t) = generate_with(&device, &prompt, 90, k, logprobs, sampling);
                let what = format!("{}: prompt {len}, K = {k}, host-sampled {}", recipe.name(), logprobs.is_some());
                assert_eq!(got, truth, "{what}");
                // A ladder commits 1 + 2 + … + (1 + K) tokens in 1 + K steps, and a few more in one.
                assert!(t.mean_a > 0.8 * (2.0 + k as f64) / 2.0, "{what}: mean_a {} over {} steps", t.mean_a, t.steps);
            }
        }
    }
}

/// The drafter's passes after the first reuse its selection (`--mtp-reuse-selection`): the tokens of K = 0, and every
/// launch of such steps within its tolerance of the reference backend's.
#[test]
fn a_reused_selection_changes_no_token_on_the_device() {
    for k in [2u8, 7] {
        let cfg = || EngineConfig { max_prefill_rows: 8_192, reuse_draft_selection: true, ..Default::default() };
        let (shadow, parity) = ShadowBackend::new().unwrap();
        let script = Script::default();
        let on: [(&str, Box<dyn Backend>); 2] = [
            ("the device", Box::new(InterposedBackend::new(CudaBackend::new().unwrap()).after(script.hook()))),
            ("the shadow backend", Box::new(InterposedBackend::new(shadow).after(script.hook()))),
        ];
        for (name, backend) in on {
            let r = rig_window(backend, RecipeId::MXFP4, WindowLimits::for_k(k).unwrap(), cfg());
            for (len, sampling) in [(63usize, SamplingParams::greedy()), (150, warm(k as u64).remove(0))] {
                let prompt = r.long_prompt(len);
                script.clear();
                let (truth, _) = generate_with(&r, &prompt, 90, 0, None, sampling.clone());
                script.set(len, &truth, &ladder(k));
                let (got, t) = generate_with(&r, &prompt, 90, k, None, sampling);
                assert_eq!(got, truth, "{name}: prompt {len}, K = {k}");
                assert!(t.mean_a > 0.8 * (2.0 + k as f64) / 2.0, "{name}: prompt {len}, K = {k}: mean_a {} over {} steps", t.mean_a, t.steps);
            }
        }
        let rep = parity.snapshot();
        assert!(rep.failures.is_empty(), "K = {k}: {} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
        assert!(rep.reference_only().is_empty(), "K = {k}: families on the reference only: {:?}", rep.reference_only());
    }
}

/// Every launch of windows of eight rows on the device and on the reference backend over the same
/// memory, each output within its tolerance.
#[test]
fn the_shadow_backend_holds_every_launch_of_windows_of_eight_rows() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let script = Script::default();
        let (shadow, parity) = ShadowBackend::new().unwrap();
        let cfg = EngineConfig { max_prefill_rows: 8_192, ..Default::default() };
        let r = rig_window(Box::new(InterposedBackend::new(shadow).after(script.hook())), recipe, WindowLimits::for_k(7).unwrap(), cfg);
        let prompt = r.long_prompt(40);
        let (truth, _) = generate(&r, &prompt, 45, 0, None);
        script.set(40, &truth, &ladder(7));
        let (got, t) = generate(&r, &prompt, 45, 7, None);
        assert_eq!(got, truth, "{}", recipe.name());
        assert!(t.mean_a > 3.0, "{}: mean_a {}", recipe.name(), t.mean_a);
        let rep = parity.snapshot();
        assert!(rep.failures.is_empty(), "{}: {} parity failures, first:\n{}", recipe.name(), rep.failed, rep.failures.join("\n"));
        assert!(rep.reference_only().is_empty(), "{}: families on the reference only: {:?}", recipe.name(), rep.reference_only());
    }
}

/// The parameters K14 draws with in these tests, by seed.
fn warm(seed: u64) -> Vec<SamplingParams> {
    vec![
        SamplingParams { temperature: 0.7, min_p: 0.01, seed, ..SamplingParams::greedy() },
        SamplingParams { temperature: 1.0, min_p: 0.005, seed, ..SamplingParams::greedy() },
        SamplingParams { temperature: 0.9, min_p: 0.005, top_p: 0.9, top_k: 20, seed, ..SamplingParams::greedy() },
    ]
}

/// Sampling at a temperature above 0 in the graph: the device's K14 draws, from the full head's
/// logits, the tokens the host sampler draws from those same logits — the first token included,
/// at K = 0 and in windows of two and three rows — and no step goes to the host.
///
/// The host-sampled run is the device's own (`logprobs` puts a request there), not the reference
/// backend's: the two backends' logits agree to the kernels' tolerances, not bit for bit, and a
/// draw compares sums of weights — a variate next to a boundary of the CDF falls on either side.
/// Across backends only the kernel is held exactly (`tests/sample.rs`, and the shadow backend
/// below, which hands both the same logits).
#[test]
fn sampled_generation_on_the_device_draws_the_tokens_of_the_host_sampler() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let host = rig(Which::Cuda, recipe, 8_192);
        let device = rig(Which::Cuda, recipe, 8_192);
        let mut distinct = std::collections::HashSet::new();
        for (len, seed) in [(5usize, 1u64), (63, 2), (150, 3)] {
            let prompt = device.long_prompt(len);
            for sampling in warm(seed) {
                let (want, _) = generate_with(&host, &prompt, 48, 0, Some(1), sampling.clone());
                assert_eq!(want.len(), 48);
                distinct.insert(want.clone());
                for k in [0u8, 1, 2] {
                    let (got, _) = generate_with(&device, &prompt, 48, k, None, sampling.clone());
                    assert_eq!(got, want, "{}: a prompt of {len} tokens at K = {k}, {sampling:?}", recipe.name());
                }
            }
        }
        assert!(distinct.len() >= 8, "{}: the draws depend on their parameters and seeds", recipe.name());
        let tel = device.engine.telemetry();
        assert_eq!(tel.sampler_steps(true), 0, "{}: K14 drew every token", recipe.name());
        assert!(tel.sampler_steps(false) > 500);
        assert_eq!(tel.head_fallbacks(HeadFallback::Overflow), 0);
        assert_eq!(host.engine.telemetry().sampler_steps(false), 0, "{}: the host sampled every token of its runs", recipe.name());
    }
}

/// Sampled windows with scripted drafts on the device, then through the shadow backend: every
/// launch — K14's draws and its control block bit for bit — within its tolerance.
#[test]
fn sampled_speculation_commits_and_rolls_back_exactly_on_the_device() {
    let recipe = RecipeId::W25_INT4_MXFP8;
    let sampling = warm(9).remove(0);
    let script = Script::default();
    let device = rig_on(Box::new(InterposedBackend::new(CudaBackend::new().unwrap()).after(script.hook())), recipe, 8_192);
    let prompt = device.long_prompt(50);
    script.clear();
    let (truth, _) = generate_with(&device, &prompt, 64, 0, None, sampling.clone());
    for (name, pattern) in patterns() {
        script.set(50, &truth, &pattern);
        let (got, t) = generate_with(&device, &prompt, 64, 2, None, sampling.clone());
        assert_eq!(got, truth, "sampled, drafts {name}");
        assert!(name != "all right" || t.mean_a > 2.4, "sampled, every draft right: mean_a {}", t.mean_a);
    }
    assert_eq!(device.engine.telemetry().sampler_steps(true), 0, "K14 drew every token");

    let script = Script::default();
    let (shadow, parity) = ShadowBackend::new().unwrap();
    let r = rig_on(Box::new(InterposedBackend::new(shadow).after(script.hook())), recipe, 8_192);
    let mixed = patterns().pop().unwrap().1;
    script.set(50, &truth, &mixed);
    let (got, t) = generate_with(&r, &prompt, 64, 2, None, sampling);
    assert_eq!(got, truth, "the shadow backend");
    assert!(t.mean_a > 1.0, "no draft was accepted");
    let rep = parity.snapshot();
    eprintln!("{}", rep.table());
    assert!(rep.failures.is_empty(), "{} parity failures, first:\n{}", rep.failed, rep.failures.join("\n"));
}

/// A draw that does not fit K14's working set (narrowed here to one token, at every second
/// launch that samples) is redone on the host from the device's logits: the same tokens, with
/// and without drafts, the first token included. The working set bounds draws from the logits —
/// from the screen's candidates (at most `cap` ≤ 512) it cannot overflow — so the engine runs
/// the full head here.
#[test]
fn a_draw_that_overflows_k14_on_the_device_is_redone_on_the_host() {
    let recipe = RecipeId::W25_INT4_MXFP8;
    let sampling = warm(4).remove(1);
    let full_head = || EngineConfig { max_prefill_rows: 8_192, head: HeadConfig { screen: false, ..Default::default() }, ..Default::default() };
    let plain = rig_cfg(Box::new(CudaBackend::new().unwrap()), recipe, full_head());
    let prompt = plain.long_prompt(40);
    let (truth, _) = generate_with(&plain, &prompt, 48, 0, None, sampling.clone());
    for every in [1u32, 2] {
        let script = Script::default();
        let mut launches = 0;
        let narrow = Box::new(move |a: SpkSampleArgs| {
            launches += u32::from(a.ops & SPK_SV_SAMPLE != 0);
            if a.ops & SPK_SV_SAMPLE != 0 && launches % every == 0 {
                SpkSampleArgs { cap: 1, ..a }
            } else {
                a
            }
        });
        let device = rig_cfg(Box::new(InterposedBackend::new(CudaBackend::new().unwrap()).after(script.hook()).rewrite_sample(narrow)), recipe, full_head());
        script.clear();
        let (got, _) = generate_with(&device, &prompt, 48, 0, None, sampling.clone());
        assert_eq!(got, truth, "every {every}, K = 0");
        let tel = device.engine.telemetry();
        let redone = tel.head_fallbacks(HeadFallback::Overflow);
        assert!(redone >= 48 / every as u64 / 2, "every {every}: {redone} steps redone");
        assert_eq!(tel.sampler_steps(true), redone);
        for (name, pattern) in patterns() {
            script.set(40, &truth, &pattern);
            let (got, _) = generate_with(&device, &prompt, 48, 2, None, sampling.clone());
            assert_eq!(got, truth, "every {every}, drafts {name}");
        }
        assert!(tel.head_fallbacks(HeadFallback::Overflow) > redone + 20, "every {every}: windows were redone too");
    }
}

/// Step programs as CUDA graphs: the engine captures the program of a step shape the first time
/// it runs and replays the graph afterwards — every launch of a step, with its programmatic
/// dependencies, as one `cudaGraphLaunch`. The replay emits the tokens of the same steps launched
/// kernel by kernel (`Precapture::None`): greedy and sampled, at K = 0, 1 and 2, host-sampled
/// (two programs per step), from prompts on both sides of the checkpoint grid, the later requests
/// replaying what the earlier ones captured.
#[test]
fn replayed_cuda_graphs_emit_the_tokens_of_steps_launched_one_by_one() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let cfg = |precapture| EngineConfig { max_prefill_rows: 8_192, precapture, ..Default::default() };
        let eager = rig_cfg(Box::new(CudaBackend::new().unwrap()), recipe, cfg(Precapture::None));
        let graphs = rig_cfg(Box::new(CudaBackend::new().unwrap()), recipe, cfg(Precapture::Default));
        let mut steps = 0;
        for (len, seed) in [(5usize, 1u64), (63, 2), (150, 3)] {
            let prompt = eager.long_prompt(len);
            for k in [0u8, 1, 2] {
                for (sampling, logprobs) in [(SamplingParams::greedy(), None), (warm(seed).remove(0), None), (warm(seed).remove(2), Some(1))] {
                    let (want, _) = generate_with(&eager, &prompt, 80, k, logprobs, sampling.clone());
                    let (got, t) = generate_with(&graphs, &prompt, 80, k, logprobs, sampling.clone());
                    assert_eq!(got, want, "{}: a prompt of {len} tokens at K = {k}, {sampling:?}, logprobs {logprobs:?}", recipe.name());
                    steps += t.steps as u64;
                }
            }
        }
        let (e, g) = (eager.engine.stats(), graphs.engine.stats());
        assert_eq!((e.step_graphs, e.graph_programs), (0, 0), "{}", recipe.name());
        // K = 0 … 2 with and without drafts for the next step, whole and in two parts.
        assert!(g.step_graphs >= 6, "{}: {} shapes captured", recipe.name(), g.step_graphs);
        assert!(g.graph_programs >= steps, "{}: {} programs replayed over {steps} steps", recipe.name(), g.graph_programs);
        eprintln!("{}: {} graphs, {} programs replayed, {} steps", recipe.name(), g.step_graphs, g.graph_programs, steps);
    }
}

/// Dual stream (ADR-013 §3) on the device: the routed experts of every trunk MoE block run on the
/// side stream beside the mixer, and the drafter's beside its attention and shared expert, in
/// replayed graphs and launched kernel by kernel. Both emit the tokens of the one-stream program
/// in as many steps (the same drafts), greedy and sampled, at K = 0, 1 and 2, for both recipes;
/// the graphs are cut after the join of the block the head part ends in.
#[test]
fn the_dual_stream_program_emits_the_tokens_of_the_one_stream_program() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let cfg = |precapture, dual_stream| EngineConfig { max_prefill_rows: 8_192, precapture, dual_stream, ..Default::default() };
        let one = rig_cfg(Box::new(CudaBackend::new().unwrap()), recipe, cfg(Precapture::Default, false));
        let dual = rig_cfg(Box::new(CudaBackend::new().unwrap()), recipe, cfg(Precapture::Default, true));
        let dual_eager = rig_cfg(Box::new(CudaBackend::new().unwrap()), recipe, cfg(Precapture::None, true));
        for (len, seed) in [(5usize, 4u64), (63, 5), (150, 6)] {
            let prompt = one.long_prompt(len);
            for k in [0u8, 1, 2] {
                for sampling in [SamplingParams::greedy(), warm(seed).remove(1)] {
                    let (want, wt) = generate_with(&one, &prompt, 64, k, None, sampling.clone());
                    for (name, r) in [("graphs", &dual), ("eager", &dual_eager)] {
                        let (got, gt) = generate_with(r, &prompt, 64, k, None, sampling.clone());
                        assert_eq!((got, gt.steps), (want.clone(), wt.steps), "{} {name}: a prompt of {len} tokens at K = {k}, {sampling:?}", recipe.name());
                    }
                }
            }
        }
        assert!(dual.engine.stats().step_graphs > 0, "{}: the dual-stream steps captured no graph", recipe.name());
    }
}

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
#![cfg(feature = "cuda")]

mod common;

use std::sync::{Arc, Mutex};

use common::{rig, rig_on, Rig, Which};
use sparkplug_core::backend::{Backend, Dev, KernelCall, SpkStepCtl, SPK_HEAD_ARGMAX};
use sparkplug_core::engine::{emitted_tokens, Event, GenerateRequest, Timings};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::state::CachePolicy;
use sparkplug_core::testing::{AfterLaunch, InterposedBackend};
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
    /// Per program that drafts (the first token, then each step), its two drafts; cycled.
    pattern: Vec<[Draft; 2]>,
    programs: usize,
    ctl: Dev,
    /// Drafts rewritten, `[right, wrong]`.
    rewritten: [u64; 2],
}

#[derive(Clone, Default)]
struct Script(Arc<Mutex<ScriptState>>);

impl Script {
    fn set(&self, prompt_len: usize, truth: &[TokenId], pattern: &[[Draft; 2]]) {
        let mut s = self.0.lock().unwrap();
        (s.prompt_len, s.truth, s.pattern, s.programs, s.rewritten) = (prompt_len, truth.to_vec(), pattern.to_vec(), 0, [0, 0]);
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
                    let kind = st.pattern[(st.programs - 1) % st.pattern.len()][j.min(1)];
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
    let req = GenerateRequest { k: Some(k), logprobs, cache: CachePolicy::Bypass, ignore_eos: true, ..GenerateRequest::greedy(prompt.to_vec(), n) };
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
            script.set(len, &[], &[]);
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

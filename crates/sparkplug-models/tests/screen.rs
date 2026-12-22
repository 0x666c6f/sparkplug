//! Q-1…Q-7: the Q2 screen in the step, its overflow fallback and its audit, at seam S1 on the
//! tiny fixture and the reference backend (the logic of parity test P-13: the tokens emitted
//! with the screen are those of the full head).
//!
//! The screen approximates every logit from 2-bit codes, keeps the rows within a margin of the
//! best one (and always the 16 best), and rescores those exactly; K14 samples from them. With the
//! recipe's margin (10.0) the tiny fixture's 512 logits are all candidates, so most tests tighten
//! the margin: 2.0 keeps about 90 candidates per row, 0.0 keeps the 16 best approximate ones —
//! too few to be exact, which is what the audit is tested against.
mod common;

use common::Draft::{Natural, Right, Wrong};
use common::*;
use sparkplug_core::engine::{emitted_tokens, Event, GenerateRequest, HeadConfig};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::telemetry::{HeadFallback, Mode};
use sparkplug_core::SamplingParams;

const MIXED: &[[Draft; 2]] = &[[Right, Right], [Right, Wrong], [Wrong, Right], [Right, Right], [Wrong, Wrong], [Right, Natural], [Natural, Natural]];
const ALL_RIGHT: &[[Draft; 2]] = &[[Right, Right]];

fn screen(margin: f32, cap: u32, audit_every: u32) -> HeadConfig {
    HeadConfig { screen: true, margin, cap, audit_every, draft_screen: true }
}

fn screened(recipe: RecipeId, head: HeadConfig) -> Rig {
    rig_with(RigOptions { recipe, head, ..Default::default() })
}

fn mode_of(ev: &[Event]) -> Mode {
    match ev.last() {
        Some(Event::Finished { timings, .. }) => timings.mode,
        other => panic!("{other:?}"),
    }
}

fn steps_of(ev: &[Event]) -> Vec<usize> {
    ev.iter().filter_map(|e| if let Event::Tokens { ids, .. } = e { Some(ids.len()) } else { None }).collect()
}

fn warm(prompt: &[TokenId], n: u32, seed: u64) -> GenerateRequest {
    GenerateRequest { sampling: SamplingParams { temperature: 0.8, min_p: 0.05, seed, ..SamplingParams::greedy() }, ..fixed(prompt, n) }
}

/// Q-1 (the logic of P-13): over long greedy runs, the screen with the recipe's margin and cap
/// emits the tokens of the full head, for both recipes; every decode step is served by the
/// screen, none falls back.
#[test]
fn q1_the_screen_emits_the_tokens_of_the_full_head() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let full = rig_with(RigOptions { recipe, ..Default::default() });
        let r = screened(recipe, HeadConfig::default());
        let mut steps = 0;
        for len in [3, 40, 64, 190] {
            let prompt = long_prompt(&full, len);
            let want = emitted_tokens(&full.run(fixed(&prompt, 300)));
            let ev = r.run(fixed(&prompt, 300));
            assert_eq!(emitted_tokens(&ev), want, "{recipe:?}, prompt of {len}");
            assert_eq!(mode_of(&ev), Mode::LosslessK0, "the recipe's screen is not an approximation");
            steps += 300;
        }
        let tel = r.engine.telemetry();
        assert_eq!((tel.head_steps(true), tel.head_steps(false)), (steps, 0), "the first token's step included");
        assert_eq!((tel.head_fallbacks(HeadFallback::Overflow), tel.head_fallbacks(HeadFallback::Audit)), (0, 0));
        assert_eq!(tel.head_candidates(), steps * 512, "margin 10 keeps the tiny fixture's whole vocabulary");
        assert_eq!(tel.sampler_steps(false), steps);
        assert_eq!(full.engine.telemetry().head_steps(true), 0);
    }
}

/// Q-2: a real subset of candidates. With margin 2.0 the screen rescores about a sixth of the
/// vocabulary; audited at every step, it is found to emit the full head's token every time.
#[test]
fn q2_a_screen_of_few_candidates_is_audited_exact() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let full = rig_with(RigOptions { recipe, ..Default::default() });
        let prompt = long_prompt(&full, 40);
        let want = emitted_tokens(&full.run(fixed(&prompt, 200)));
        let r = screened(recipe, screen(2.0, 512, 1));
        let ev = r.run(fixed(&prompt, 200));
        assert_eq!(emitted_tokens(&ev), want);
        assert_eq!(mode_of(&ev), Mode::Lossy, "a margin below the recipe's is tagged");
        let tel = r.engine.telemetry();
        assert_eq!(tel.head_audits(), (200, 0), "every step audited, none disagreed");
        assert_eq!((tel.head_steps(true), tel.head_fallbacks(HeadFallback::Audit)), (200, 0));
        let per_step = tel.head_candidates() / 200;
        assert!((16..200).contains(&per_step), "{per_step} candidates per step");
    }
}

/// Q-3: sampling with temperature in the graph, from the screen's candidates, draws the token
/// K14 draws from the full head's logits and the host sampler draws from them — the same
/// distribution, the same variate.
#[test]
fn q3_sampling_from_the_candidates_is_sampling_from_the_logits() {
    let full = rig();
    let prompt = long_prompt(&full, 50);
    for seed in [1, 2, 3] {
        // On the host (logprobs put the request there), and in the graph from the full logits.
        let want = emitted_tokens(&full.run(GenerateRequest { logprobs: Some(1), ..warm(&prompt, 120, seed) }));
        assert_eq!(emitted_tokens(&full.run(warm(&prompt, 120, seed))), want, "seed {seed}, the full head in the graph");
        // The recipe's margin, and a tighter one that still holds what min_p = 0.05 keeps at
        // temperature 0.8 (2.4 logits from the best one), audited.
        for head in [HeadConfig::default(), screen(4.0, 512, 1)] {
            let r = screened(RecipeId::W25_INT4_MXFP8, head.clone());
            assert_eq!(emitted_tokens(&r.run(warm(&prompt, 120, seed))), want, "seed {seed}, {head:?}");
            let tel = r.engine.telemetry();
            assert_eq!((tel.sampler_steps(false), tel.sampler_steps(true)), (120, 0), "K14 sampled every token");
            assert_eq!(tel.head_steps(true), 120);
            assert_eq!(tel.head_audits().1, 0);
        }
    }
    let tel = full.engine.telemetry();
    assert_eq!((tel.sampler_steps(false), tel.sampler_steps(true)), (360, 360));
    assert_ne!(emitted_tokens(&full.run(warm(&prompt, 120, 1))), emitted_tokens(&full.run(warm(&prompt, 120, 2))));
}

/// Q-4: a screen that keeps more candidates than its cap does not serve the step: the head runs
/// again in full over the same readout, the host samples its logits, and the tokens are the
/// full head's — greedy or sampled, with or without drafts.
#[test]
fn q4_an_overflowing_screen_falls_back_to_the_full_head() {
    let full = rig();
    let prompt = long_prompt(&full, 30);
    let want = emitted_tokens(&full.run(fixed(&prompt, 50)));
    // Margin 10 keeps 512 candidates; a cap of 64 overflows at every step.
    let r = screened(RecipeId::W25_INT4_MXFP8, screen(10.0, 64, 0));
    let ev = r.run(fixed(&prompt, 50));
    assert_eq!(emitted_tokens(&ev), want);
    let tel = r.engine.telemetry();
    assert_eq!(tel.head_fallbacks(HeadFallback::Overflow), 50);
    assert_eq!((tel.head_steps(true), tel.head_steps(false)), (0, 50), "no step was served by the screen");
    assert_eq!(tel.head_candidates(), 0);
    // The fallback's tokens are the host's, from the full logits.
    assert_eq!((tel.sampler_steps(false), tel.sampler_steps(true)), (0, 50));
    // A request K14 would draw for: the fallback draws from the full logits with the same
    // variate.
    let host = emitted_tokens(&full.run(warm(&prompt, 50, 5)));
    assert_eq!(emitted_tokens(&r.run(warm(&prompt, 50, 5))), host);
    assert_eq!(tel.head_fallbacks(HeadFallback::Overflow), 100);
    assert_eq!((tel.sampler_steps(false), tel.sampler_steps(true)), (0, 100));
    // Under speculation the fallback redoes verification and the drafts as well.
    let (k2, script) = scripted_rig(2, RigOptions { head: screen(10.0, 64, 0), ..Default::default() });
    script.set(prompt.len(), &want, ALL_RIGHT);
    let ev = k2.run(fixed(&prompt, 50));
    assert_eq!(emitted_tokens(&ev), want);
    assert_eq!(steps_of(&ev), [vec![1], vec![3; 16], vec![1]].concat());
    assert_eq!(k2.engine.telemetry().head_fallbacks(HeadFallback::Overflow), 18);
    // A margin that keeps few candidates does not overflow the same cap.
    let tight = screened(RecipeId::W25_INT4_MXFP8, screen(1.0, 64, 1));
    assert_eq!(emitted_tokens(&tight.run(fixed(&prompt, 50))), want);
    assert_eq!(tight.engine.telemetry().head_fallbacks(HeadFallback::Overflow), 0);
}

/// Q-4b: an overflow redoes a step only when it is in a row the step emits. A hook makes the last
/// row of every screened window overflow (its candidate list padded to `cap` with logits no draw
/// keeps, so what K14 samples is unchanged): with every first draft wrong the step commits row 0
/// and stands; with every draft right it emits that row and is redone from the full head. The
/// tokens are the full head's either way.
#[test]
fn q4b_an_overflow_in_a_row_the_step_does_not_emit_does_not_redo_it() {
    use sparkplug_core::backend::{Backend, KernelCall, SpkStepCtl, CTL_SCREEN_OVERFLOW, SPK_HEAD_RESCORE};
    use sparkplug_core::testing::AfterLaunch;
    let full = rig();
    let prompt = long_prompt(&full, 30);
    let want = emitted_tokens(&full.run(fixed(&prompt, 40)));
    let cap = 64u32;
    for (pattern, redone) in [(&[[Wrong, Right]][..], false), (ALL_RIGHT, true)] {
        let script = DraftScript::default();
        let mut inner = script.hook();
        let after: AfterLaunch = Box::new(move |call: &KernelCall<'_>, b: &mut dyn Backend| {
            inner(call, b);
            let KernelCall::HeadScreen(a) = call else { return };
            if a.ops & SPK_HEAD_RESCORE == 0 || a.ctl == 0 || a.rows < 2 {
                return;
            }
            let mut bytes = [0u8; SpkStepCtl::BYTES];
            b.read(a.ctl, &mut bytes).unwrap();
            let mut ctl = SpkStepCtl::from_bytes(&bytes);
            let r = a.rows as usize - 1;
            let n = ctl.cand_count[r];
            for i in n..cap {
                let at = (r as u64 * cap as u64 + i as u64) * 4;
                b.write(a.cand_ids + at, &i.to_le_bytes()).unwrap();
                b.write(a.cand_logits + at, &(-1.0e4f32).to_le_bytes()).unwrap();
            }
            ctl.cand_count[r] = cap;
            ctl.flags_out |= CTL_SCREEN_OVERFLOW;
            b.write(a.ctl, &ctl.to_bytes()).unwrap();
        });
        let r = rig_with(RigOptions { default_k: 2, head: screen(1.0, cap, 0), after: Some(after), ..Default::default() });
        script.set(prompt.len(), &want, pattern);
        let ev = r.run(fixed(&prompt, 40));
        assert_eq!(emitted_tokens(&ev), want, "drafts {pattern:?}");
        let fallbacks = r.engine.telemetry().head_fallbacks(HeadFallback::Overflow);
        if redone {
            assert!(fallbacks > 0, "an overflow in an emitted row must redo the step");
        } else {
            assert_eq!(fallbacks, 0, "an overflow after the commit row must not redo the step");
        }
    }
}

/// Q-4c: a row the step emits that kept exactly `cap` candidates counts as one that overflowed,
/// whatever the flag says. The flag is one bit for all rows of an entry, and some of these are there
/// only because another slot of the program has more drafts: if it decided, that slot would choose
/// this one's head and, behind a lossy screen, its tokens. Here every row keeps the 16 best
/// approximate logits under a cap of 16, and a hook sets the flag as such a row would.
#[test]
fn q4c_a_full_row_counts_as_an_overflow_whatever_the_flag_says() {
    use sparkplug_core::backend::{Backend, KernelCall, SpkStepCtl, CTL_SCREEN_OVERFLOW, SPK_HEAD_RESCORE};
    use sparkplug_core::testing::AfterLaunch;
    let full = rig();
    let prompt = long_prompt(&full, 40);
    let want = emitted_tokens(&full.run(fixed(&prompt, 100)));
    for flagged in [false, true] {
        let after: AfterLaunch = Box::new(move |call: &KernelCall<'_>, b: &mut dyn Backend| {
            let KernelCall::HeadScreen(a) = call else { return };
            if !flagged || a.ops & SPK_HEAD_RESCORE == 0 || a.ctl == 0 {
                return;
            }
            let mut bytes = [0u8; SpkStepCtl::BYTES];
            b.read(a.ctl, &mut bytes).unwrap();
            let mut ctl = SpkStepCtl::from_bytes(&bytes);
            assert_eq!((ctl.cand_count[0], ctl.flags_out), (16, 0), "an exact fit");
            ctl.flags_out |= CTL_SCREEN_OVERFLOW;
            b.write(a.ctl, &ctl.to_bytes()).unwrap();
        });
        let r = rig_with(RigOptions { head: screen(0.0, 16, 0), after: Some(after), ..Default::default() });
        assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 100))), want, "the flag set: {flagged}");
        assert_eq!(r.engine.telemetry().head_fallbacks(HeadFallback::Overflow), 100, "the flag set: {flagged}");
    }
}

/// Q-5: the audit. A screen that keeps only the 16 best approximate logits loses the full head's
/// token now and then; audited at every step, each loss is found, counted, and the step
/// finished from the full logits the audit already has — the tokens are the full head's again.
#[test]
fn q5_the_audit_finds_and_repairs_a_lossy_screen() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let full = rig_with(RigOptions { recipe, ..Default::default() });
        let prompt = long_prompt(&full, 40);
        let want = emitted_tokens(&full.run(fixed(&prompt, 200)));
        // Unaudited, the lossy screen goes its own way.
        let lossy = screened(recipe, screen(0.0, 512, 0));
        let ev = lossy.run(fixed(&prompt, 200));
        assert_ne!(emitted_tokens(&ev), want, "{recipe:?}: 16 candidates are too few to be exact");
        assert_eq!(mode_of(&ev), Mode::Lossy);
        assert_eq!(lossy.engine.telemetry().head_audits(), (0, 0));
        assert_eq!(lossy.engine.telemetry().head_candidates(), 200 * 16);
        // Audited at every step.
        let r = screened(recipe, screen(0.0, 512, 1));
        assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 200))), want, "{recipe:?}");
        let tel = r.engine.telemetry();
        let (audits, disagreements) = tel.head_audits();
        assert_eq!(audits, 200);
        assert!(disagreements > 0, "{recipe:?}");
        assert_eq!(tel.head_fallbacks(HeadFallback::Audit), disagreements);
        assert_eq!((tel.head_steps(true), tel.head_steps(false)), (200 - disagreements, disagreements));
    }
}

#[test]
fn periodic_audit_repairs_sampled_misses() {
    let r = screened(RecipeId::W25_INT4_MXFP8, screen(0.0, 512, 2));
    let prompt = long_prompt(&r, 40);
    r.run(fixed(&prompt, 200));
    let tel = r.engine.telemetry();
    let (audits, misses) = tel.head_audits();
    assert_eq!(audits, 100);
    assert!(misses > 0);
    assert_eq!(tel.head_fallbacks(HeadFallback::Audit), misses);
    assert_eq!(tel.head_steps(false), misses);
}

/// Q-6: `audit_every = N` audits every N-th screened step, whatever request it belongs to.
#[test]
fn q6_the_audit_runs_every_nth_screened_step() {
    let full = rig();
    let prompt = long_prompt(&full, 40);
    let want = emitted_tokens(&full.run(fixed(&prompt, 100)));
    for (every, audits) in [(HeadConfig::default().audit_every, 1), (4, 50), (7, 28), (1000, 0)] {
        let r = screened(RecipeId::W25_INT4_MXFP8, HeadConfig { audit_every: every, ..Default::default() });
        // Two requests of 100 screened steps each: the count runs across them.
        assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 100))), want);
        assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 100))), want);
        let tel = r.engine.telemetry();
        assert_eq!(tel.head_audits(), (audits, 0), "every {every}");
        assert_eq!(tel.head_steps(true), 200);
    }
}

/// Q-7: the screen under speculation. Windows of three rows are screened row by row; a lossy
/// screen audited at every step still emits the full head's tokens, and what the redone steps
/// left in the slot — KV rows of the trunk and of the drafter, GDP state — is what a run with
/// the full head leaves.
#[test]
fn q7_screened_windows_commit_what_the_full_head_commits() {
    let full = rig();
    let prompt = long_prompt(&full, 50);
    let want = emitted_tokens(&full.run(fixed(&prompt, 61)));
    let state = |head: HeadConfig, pattern: &[[Draft; 2]]| {
        let (r, script) = scripted_rig(2, RigOptions { head, ..Default::default() });
        script.set(prompt.len(), &want, pattern);
        let ev = r.run(fixed(&prompt, 61));
        assert_eq!(emitted_tokens(&ev), want, "{pattern:?}");
        let (ctl, view) = (r.ctl(&script), r.slot_view(&script));
        let n = ctl.context_len;
        assert_eq!(n as usize, prompt.len() + 60);
        let tel = r.engine.telemetry();
        (
            (r.kv(&view, 0, n), r.kv(&view, 1, n), r.gdp_state(&view, &ctl)),
            steps_of(&ev),
            tel.head_candidates(),
            tel.head_audits(),
            tel.head_fallbacks(HeadFallback::Audit),
        )
    };
    let (reference, steps, ..) = state(HeadConfig { screen: false, ..Default::default() }, ALL_RIGHT);
    assert_eq!(steps, [vec![1], vec![3; 20]].concat());
    // The recipe's screen: every row of every window screened.
    let (got, steps, candidates, ..) = state(HeadConfig::default(), ALL_RIGHT);
    assert_eq!(steps, [vec![1], vec![3; 20]].concat());
    assert_eq!(candidates, (1 + 20 * 3) * 512);
    assert!(got == reference);
    // A lossy screen, audited: steps are redone from the head on, with their verification and drafts.
    for pattern in [ALL_RIGHT, MIXED] {
        let (got, _, _, (audits, disagreements), fallbacks) = state(screen(0.0, 512, 1), pattern);
        assert!(audits > 0 && disagreements > 0 && fallbacks == disagreements, "{pattern:?}: {audits} audits, {disagreements} disagreements");
        assert!(got == reference, "{pattern:?}");
    }
    // Windows whose rows K14 draws from the candidates: the tokens the host draws at K = 0.
    let truth = emitted_tokens(&full.run(warm(&prompt, 61, 8)));
    for pattern in [ALL_RIGHT, MIXED] {
        let (r, script) = scripted_rig(2, RigOptions { head: HeadConfig::default(), ..Default::default() });
        script.set(prompt.len(), &truth, pattern);
        let ev = r.run(warm(&prompt, 61, 8));
        assert_eq!(emitted_tokens(&ev), truth, "{pattern:?}");
        assert!(steps_of(&ev).contains(&3), "{pattern:?}");
        assert_eq!(r.engine.telemetry().sampler_steps(true), 0, "K14 drew every token, the first included");
    }
}

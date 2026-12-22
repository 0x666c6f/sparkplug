//! H-1…H-13 and H-15…H-17: windows whose drafts the host wrote ([`HostDrafter`], docs/V2_SPEC_TREE.md
//! §7.1), at seam S1 on the tiny fixture and the reference backend. (`lookup_alloc` has H-14,
//! `hybrid_drafter` the host's windows between the MTP drafter's.) C-5: the windows a constraint writes.
//!
//! The reference for every test is the same request at K = 0: a host drafter changes how many tokens
//! a step commits, never which. The tiny fixture's random weights seldom repeat themselves, so most
//! tests draft from the tokens K = 0 emits ([`directed`]): right drafts make windows commit several
//! rows, wrong ones make the trunk run rows it then rolls back. A drafter that copies from the text
//! runs as it would on an answer that quotes a document of the prompt ([`Copying`]).
mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, Event, FinishReason, GenerateRequest, HeadConfig, HostDraftConfig, HostDrafter, HostDrafterFactory, KPolicy,
};
use sparkplug_core::ids::{Position, RecipeId, TokenId};
use sparkplug_core::telemetry::{DraftSource, Mode};
use sparkplug_core::{CachePolicy, Rejected, SamplingParams, StatePool};
use sparkplug_spec::{LookupConfig, LookupDrafter};

/// As many drafts as there is room for.
const ALL_RIGHT: &[(usize, usize)] = &[(7, 7)];
const ALL_WRONG: &[(usize, usize)] = &[(7, 0)];
/// Every outcome of a window, of every length, and steps without a proposal.
const MIXED: &[(usize, usize)] = &[(2, 2), (2, 1), (1, 0), (2, 0), (1, 1), (0, 0), (7, 7), (0, 0), (0, 0), (2, 1)];

/// A rig whose host drafter knows `conversations` and proposes `windows`; the calls it gets.
fn host_rig(conversations: &[Vec<TokenId>], windows: &'static [(usize, usize)], o: RigOptions) -> (Rig, CallLog) {
    let (host, log) = directed(conversations, proposals(windows));
    (rig_with(RigOptions { host: Some(host), ..o }), log)
}

/// The rooms the engine asked for drafts for.
fn rooms(log: &CallLog) -> Vec<usize> {
    log.all().into_iter().filter_map(|(_, c)| if let Call::Propose { room, .. } = c { Some(room) } else { None }).collect()
}

/// The windows that ended at a refused draft.
fn refusals(log: &CallLog) -> usize {
    log.all().iter().filter(|(_, c)| matches!(c, Call::Observe { refused: true, .. })).count()
}

/// H-1: host windows of every length emit the tokens of K = 0 whatever the drafts are, and commit what
/// verification says: all rows of an accepted window, the input row alone after a wrong draft.
#[test]
fn h1_host_windows_of_every_length_emit_the_tokens_of_k0() {
    let base = rig();
    let prompt = long_prompt(&base, 21);
    let want = emitted_tokens(&base.run(fixed(&prompt, 40)));
    let truth = [prompt.clone(), want.clone()].concat();
    for max_k in [1, 2] {
        for windows in [ALL_RIGHT, ALL_WRONG, MIXED] {
            let (r, log) = host_rig(std::slice::from_ref(&truth), windows, RigOptions { host_drafts: HostDraftConfig { max_k }, ..Default::default() });
            assert_eq!(r.engine.info().max_host_k, max_k);
            let ev = r.run(fixed(&prompt, 40));
            let at = format!("K ≤ {max_k}, {windows:?}");
            assert_eq!(emitted_tokens(&ev), want, "{at}");
            assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
            assert_eq!(r.pool.history(0), truth[..truth.len() - 1], "{at}: the slot holds what K = 0 leaves");
            assert_eq!(mode_of(&ev), Mode::Speculative);
            assert_eq!(rooms(&log).iter().max(), Some(&(max_k as usize)), "{at}");
            let (s, (drafted, accepted)) = (r.engine.stats(), log.observed());
            assert_eq!((s.host_drafted, s.host_accepted), (drafted, accepted), "{at}");
            let steps = token_events(&ev);
            if windows == ALL_RIGHT {
                // The first token, then windows that commit every row, as long as the budget leaves room.
                let per = 1 + max_k as usize;
                assert_eq!(steps[1..1 + 39 / per], vec![per; 39 / per], "{at}: {steps:?}");
                assert_eq!((accepted, refusals(&log)), (drafted, 0), "{at}");
            }
            if windows == ALL_WRONG {
                assert_eq!(steps, vec![1; 40], "{at}");
                assert_eq!((accepted, refusals(&log)), (0, 38), "{at}: every window but the last refused its first draft");
            }
            if windows == MIXED {
                assert!(accepted > 0 && refusals(&log) > 0, "{at}: {accepted} accepted");
            }
        }
    }
}

/// H-2: a drafter that copies, on answers that quote a document of the prompt with one token in nine
/// changed, emits the tokens of K = 0 for both recipes, accepting long chains and refusing the drafts
/// the changes make wrong; and with nothing to quote it still does.
#[test]
fn h2_a_drafter_that_copies_emits_the_tokens_of_k0() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let base = rig_with(RigOptions { recipe, ..Default::default() });
        for len in [9, 70, 130] {
            let prompt = long_prompt(&base, len);
            let want = base.greedy(&prompt, 60);
            let doc = want.iter().enumerate().map(|(i, &t)| if i % 9 == 8 { (t + 1) % 512 } else { t }).collect();
            let r = rig_with(RigOptions { recipe, host: Some(Copying::factory(doc)), ..Default::default() });
            let ev = r.run(GenerateRequest::greedy(prompt.clone(), 60));
            assert_eq!(emitted_tokens(&ev), want, "recipe {recipe:?}, prompt of {len}");
            let s = r.engine.stats();
            assert!(s.host_accepted > 15 && s.host_drafted > s.host_accepted, "recipe {recipe:?}, prompt of {len}: {s:?}");
            // Its own output is all it can match.
            let r = rig_with(RigOptions { recipe, host: Some(Copying::factory(vec![])), ..Default::default() });
            assert_eq!(r.greedy(&prompt, 60), want, "recipe {recipe:?}, prompt of {len}, no document");
        }
    }
}

/// H-2 with the lookup drafter that ships.
#[test]
fn h2_the_lookup_drafter_emits_the_tokens_of_k0() {
    let lookup = || LookupDrafter::new(LookupConfig { capacity: 1 << 12, ..Default::default() }, 7).unwrap();
    let window = WindowLimits::for_k(7).unwrap();
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let base = rig_with(RigOptions { recipe, ..Default::default() });
        for len in [9, 70, 130] {
            let prompt = long_prompt(&base, len);
            let want = base.greedy(&prompt, 60);
            let doc = want.iter().enumerate().map(|(i, &t)| if i % 9 == 8 { (t + 1) % 512 } else { t }).collect();
            let r = rig_with(RigOptions { recipe, host: Some(quoting(doc, lookup())), window, ..Default::default() });
            let ev = r.run(GenerateRequest::greedy(prompt.clone(), 60));
            assert_eq!(emitted_tokens(&ev), want, "recipe {recipe:?}, prompt of {len}");
            let s = r.engine.stats();
            assert!(s.host_accepted > 25 && s.host_drafted > s.host_accepted, "recipe {recipe:?}, prompt of {len}: {s:?}");
            assert!(token_events(&ev).iter().any(|&n| n >= 5), "windows that commit several rows");
            // Its own output is all it can match.
            let host = sparkplug_spec::engine::factory(lookup());
            let r = rig_with(RigOptions { recipe, host: Some(host), window, ..Default::default() });
            assert_eq!(r.greedy(&prompt, 60), want, "recipe {recipe:?}, prompt of {len}, no document");
        }
    }
}

/// H-3 (rollback, I6): after host windows were rolled back again and again, the committed KV rows,
/// indexer keys and GDP state are byte for byte those K = 0 leaves, and so is the checkpoint of a window
/// that crossed the grid, whichever of its rows ended at the grid position.
#[test]
fn h3_rolled_back_host_rows_leave_no_trace() {
    let base = rig();
    for len in [100, 103, 125] {
        let prompt = long_prompt(&base, len);
        let (plain, pscript) = scripted_rig(0, RigOptions::default());
        let want = plain.greedy(&prompt, 45);
        let (state, grid) = (slot_state(&plain, &pscript), checkpoint_bytes(&plain, 128));
        assert_eq!(state.context_len, (len + want.len() - 1) as Position);
        assert!(state.trunk.0.iter().any(|&b| b != 0) && state.gdp.iter().any(|&v| v != 0.0));
        for windows in [ALL_RIGHT, ALL_WRONG, MIXED] {
            let script = DraftScript::default();
            let (r, log) = host_rig(&[[prompt.clone(), want.clone()].concat()], windows, RigOptions { after: Some(script.hook()), ..Default::default() });
            let at = format!("prompt of {len}, {windows:?}");
            assert_eq!(r.greedy(&prompt, 45), want, "{at}");
            assert!(log.observed().0 > 0);
            let got = slot_state(&r, &script);
            assert_eq!(got.context_len, state.context_len, "{at}");
            assert!(got.trunk == state.trunk, "{at}: trunk KV rows and indexer keys");
            assert!(got.gdp == state.gdp, "{at}: GDP state");
            assert!(checkpoint_bytes(&r, 128) == grid, "{at}: the checkpoint at 128");
        }
    }
}

/// H-5 (I8, position-keyed randomness): with a seed, the token sampled at a position does not depend on
/// which row of which host window computed it — K14 sampling in the program, and the host sampler
/// (logprobs) from the logits of the window, with the same logprobs as K = 0.
#[test]
fn h5_seeded_sampling_is_the_same_in_host_windows() {
    let base = rig();
    let prompt = long_prompt(&base, 40);
    let logprobs_of =
        |ev: &[Event]| ev.iter().filter_map(|e| if let Event::Tokens { logprobs, .. } = e { logprobs.clone() } else { None }).flatten().collect::<Vec<_>>();
    for (temperature, top_p, top_k, logprobs) in [(0.7, 1.0, 0, None), (1.0, 0.9, 0, None), (1.3, 1.0, 20, None), (0.8, 0.95, 0, Some(3))] {
        let request =
            |seed| GenerateRequest { sampling: SamplingParams { temperature, top_p, top_k, seed, ..SamplingParams::greedy() }, logprobs, ..fixed(&prompt, 25) };
        let plain = rig().run(request(11));
        let want = emitted_tokens(&plain);
        assert_ne!(want, emitted_tokens(&rig().run(request(12))), "the seed matters");
        for windows in [ALL_RIGHT, MIXED, ALL_WRONG] {
            let (r, log) = host_rig(&[[prompt.clone(), want.clone()].concat()], windows, RigOptions::default());
            let ev = r.run(request(11));
            let at = format!("T = {temperature}, logprobs {logprobs:?}, {windows:?}");
            assert_eq!(emitted_tokens(&ev), want, "{at}");
            assert_eq!(logprobs_of(&ev), logprobs_of(&plain), "{at}: logprobs");
            assert!(log.observed().0 > 0, "{at}");
            assert!(logprobs.is_none() || r.engine.stats().host_sampler_steps >= r.engine.stats().host_draft_steps, "{at}");
        }
    }
}

/// H-6: a stop token ends the request at the row that samples it — the rows after it are not emitted
/// even when their drafts were right — and the slot holds what K = 0 leaves.
#[test]
fn h6_a_stop_token_inside_a_host_window_ends_it_there() {
    let base = rig();
    let prompt = long_prompt(&base, 33);
    let truth = base.greedy(&prompt, 30);
    for at in [1, 2, 3, 4, 6, 7, 8, 11] {
        let stop = truth[at];
        let first = truth.iter().position(|&t| t == stop).unwrap();
        let request = || GenerateRequest { stop_token_ids: [stop].into_iter().collect(), ..GenerateRequest::greedy(prompt.clone(), 30) };
        let plain = rig();
        assert_eq!(emitted_tokens(&plain.run(request())), truth[..=first]);
        for windows in [ALL_RIGHT, MIXED] {
            let (r, log) = host_rig(&[[prompt.clone(), truth.clone()].concat()], windows, RigOptions::default());
            let ev = r.run(request());
            assert_eq!(emitted_tokens(&ev), truth[..=first], "stop at token {at}, {windows:?}");
            assert_eq!(finish_reason(&ev), Some(FinishReason::Stop));
            assert_eq!(r.pool.history(0), plain.pool.history(0), "the stop token is emitted, not fed");
            assert!(windows != ALL_RIGHT || refusals(&log) == 0, "stop at token {at}: the draft behind the end was not refused");
        }
    }
}

/// H-7: a request never emits more than `max_new_tokens`, and no window writes past the slot's
/// capacity: both bound every window, and the request ends as it does at K = 0.
#[test]
fn h7_the_budget_and_the_capacity_bound_every_host_window() {
    let base = rig();
    let prompt = long_prompt(&base, 30);
    let truth = base.greedy(&prompt, 30);
    for budget in 1..=10 {
        let (r, log) = host_rig(&[[prompt.clone(), truth.clone()].concat()], ALL_RIGHT, RigOptions::default());
        let ev = r.run(fixed(&prompt, budget));
        assert_eq!(emitted_tokens(&ev), truth[..budget as usize], "budget {budget}");
        assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
        let accepted = budget as u64 - token_events(&ev).len() as u64;
        assert_eq!(log.observed(), (accepted, accepted), "budget {budget}: every draft that ran was used");
    }
    // A slot of 256 positions: the last steps have no window to draft in.
    let small = rig_with(RigOptions { max_context: 256, ..Default::default() });
    let prompt = long_prompt(&small, 200);
    let want = emitted_tokens(&small.run(fixed(&prompt, 200)));
    assert_eq!(want.len(), 57, "K = 0 ends at the capacity: the first token and 56 steps");
    for windows in [ALL_RIGHT, MIXED] {
        let (r, log) = host_rig(&[[prompt.clone(), want.clone()].concat()], windows, RigOptions { max_context: 256, ..Default::default() });
        let ev = r.run(fixed(&prompt, 200));
        assert_eq!(emitted_tokens(&ev), want, "{windows:?}");
        assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
        assert!(log.observed().1 > 0);
        assert_eq!(r.pool.history(0), small.pool.history(0), "{windows:?}");
        assert_eq!(r.pool.history(0).len(), 256);
    }
}

/// H-8: under the Q2 screen, host windows emit the tokens of the full head at K = 0: the screen's
/// candidates are exact for every row of a window.
#[test]
fn h8_host_windows_under_the_q2_screen() {
    let base = rig();
    let prompt = long_prompt(&base, 50);
    let want = base.greedy(&prompt, 40);
    for windows in [ALL_RIGHT, MIXED] {
        let o = RigOptions { head: HeadConfig::default(), ..Default::default() };
        let (r, log) = host_rig(&[[prompt.clone(), want.clone()].concat()], windows, o);
        assert_eq!(r.greedy(&prompt, 40), want, "{windows:?}");
        assert!(log.observed().0 > 0);
        assert!(r.engine.telemetry().head_steps(true) > 0, "the screen served the steps");
    }
}

/// Prompts that share nothing, the tokens K = 0 emits behind each, and the two put together.
fn conversations(n: usize, tokens: u32) -> (Vec<GenerateRequest>, Vec<Vec<TokenId>>, Vec<Vec<TokenId>>) {
    let r = rig();
    let requests: Vec<_> = (0..n).map(|i| fixed(&r.prompt(&format!("{i}: conversation number {i}")), tokens)).collect();
    let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&r.run(q.clone()))).collect();
    let whole = requests.iter().zip(&want).map(|(q, w)| [q.prompt.clone(), w.clone()].concat()).collect();
    (requests, want, whole)
}

/// H-9: the slots of a program have host windows of their own, one draft right and the other wrong in
/// some of them and none in others; each request emits what it emits alone at K = 0, and its slot holds
/// that.
#[test]
fn h9_slots_with_host_windows_share_a_program() {
    let (requests, want, whole) = conversations(8, 30);
    for windows in [ALL_RIGHT, MIXED] {
        let on = Arc::new(AtomicBool::new(true));
        let o = RigOptions { slots: 8, pause_on: Some(armed(&on, prefill_start())), ..Default::default() };
        let (r, log) = host_rig(&whole, windows, o);
        for (i, g) in start_together(&r, &on, &requests).into_iter().enumerate() {
            let ev = g.collect_blocking();
            assert_eq!(emitted_tokens(&ev), want[i], "request {i}, {windows:?}");
            // Three rows for each of the eight: the most a program may have.
            assert!(windows != ALL_RIGHT || token_events(&ev)[1..10] == [3; 9], "request {i}: {:?}", token_events(&ev));
            assert_eq!(r.pool.history(i as u32), whole[i][..whole[i].len() - 1], "request {i}, {windows:?}");
        }
        let s = r.engine.stats();
        assert_eq!(((s.host_drafted, s.host_accepted), r.engine.telemetry().batch_size.snapshot().max), (log.observed(), 8));
        let rounds = r.engine.telemetry().batch_size.snapshot().count;
        assert!(rounds * 6 < s.steps, "{rounds} programs for {} steps", s.steps);
    }
}

/// H-10: the prefix cache serves a request with host windows, and what host windows left in a slot
/// serves the next request: both emit what a fresh engine emits at K = 0.
#[test]
fn h10_host_windows_and_the_prefix_cache_compose() {
    let base = rig();
    let prompt = long_prompt(&base, 150);
    let truth = base.greedy(&prompt, 20);
    let next = [prompt.clone(), truth.clone(), long_prompt(&base, 30)].concat();
    let fresh = GenerateRequest { cache: CachePolicy::Bypass, ..GenerateRequest::greedy(next.clone(), 15) };
    let want = emitted_tokens(&rig().run(fresh));
    let whole = [[prompt.clone(), truth.clone()].concat(), [next.clone(), want.clone()].concat()];
    let (r, log) = host_rig(&whole, ALL_RIGHT, RigOptions { max_prefill_rows: 64, ..Default::default() });
    assert_eq!(r.greedy(&prompt, 20), truth);
    // The same prompt again resumes at its last token, and drafts from the second step on. So does the
    // next turn: the conversation so far, and more text.
    for (i, (prompt, want)) in [(prompt, truth), (next, want)].into_iter().enumerate() {
        let ev = r.run(GenerateRequest::greedy(prompt.clone(), want.len() as u32));
        assert!(matches!(ev[0], Event::Started { cached_tokens: 149, .. }), "{:?}", ev[0]);
        assert_eq!(emitted_tokens(&ev), want);
        assert_eq!(token_events(&ev)[..3], [1, 3, 3], "request {i}");
    }
    assert_eq!(refusals(&log), 0);
}

/// H-11: the engine builds one host drafter per request it can hold active, at start-up, and lends them
/// out: requests one after the other reuse them, each from its own prompt.
#[test]
fn h11_one_host_drafter_per_active_request() {
    let base = rig();
    let prompt = long_prompt(&base, 12);
    let want = base.greedy(&prompt, 12);
    let (host, log) = directed(&[[prompt.clone(), want.clone()].concat()], proposals(MIXED));
    let built = Arc::new(AtomicUsize::new(0));
    let b = built.clone();
    let counted: HostDrafterFactory = Arc::new(move || {
        b.fetch_add(1, Ordering::SeqCst);
        host()
    });
    let r = rig_with(RigOptions { slots: 3, host: Some(counted), ..Default::default() });
    assert_eq!(built.load(Ordering::SeqCst), 3, "built at start-up");
    for _ in 0..5 {
        assert_eq!(r.greedy(&prompt, 12), want);
    }
    assert_eq!((built.load(Ordering::SeqCst), log.of(0).iter().filter(|c| **c == Call::Begin).count()), (3, 5));
}

/// H-12: a request at K = 0 runs no host window and is measured as `lossless_k0`; a request that names a
/// K runs windows of at most that many host drafts.
#[test]
fn h12_the_request_bounds_its_host_windows() {
    let base = rig();
    let prompt = long_prompt(&base, 25);
    let want = base.greedy(&prompt, 30);
    let (r, log) = host_rig(&[[prompt.clone(), want.clone()].concat()], ALL_RIGHT, RigOptions::default());
    let ev = r.run(GenerateRequest { k: Some(0), ..GenerateRequest::greedy(prompt.clone(), 30) });
    assert_eq!(emitted_tokens(&ev), want);
    assert_eq!(mode_of(&ev), Mode::LosslessK0);
    assert_eq!((r.engine.stats().host_draft_steps, log.all()), (0, vec![]), "no drafter was lent");
    let ev = r.run(GenerateRequest { k: Some(1), ..GenerateRequest::greedy(prompt.clone(), 30) });
    assert_eq!(emitted_tokens(&ev), want);
    assert_eq!(token_events(&ev)[1..14], [2; 13]);
    assert_eq!(rooms(&log).iter().max(), Some(&1));
}

/// H-13: the state ring bounds the host's windows, which it can roll back by two drafts, whatever the
/// configuration allows; and a drafter that never proposes leaves every step at its first row.
#[test]
fn h13_the_architecture_bounds_the_host_windows() {
    let base = rig();
    let prompt = long_prompt(&base, 25);
    let want = emitted_tokens(&base.run(fixed(&prompt, 30)));
    let truth = [[prompt.clone(), want.clone()].concat()];
    let (r, log) = host_rig(&truth, ALL_RIGHT, RigOptions { host_drafts: HostDraftConfig { max_k: 7 }, ..Default::default() });
    assert_eq!(r.engine.info().max_host_k, 2);
    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 30))), want);
    assert_eq!(rooms(&log).iter().max(), Some(&2));
    let (r, log) = host_rig(&truth, &[(0, 0)], RigOptions::default());
    let ev = r.run(fixed(&prompt, 30));
    assert_eq!(emitted_tokens(&ev), want);
    assert_eq!(token_events(&ev), vec![1; 30]);
    assert_eq!(rooms(&log), [vec![2; 27], vec![1]].concat(), "asked before every step but the first with room for a draft: all but the last");
    assert_eq!((mode_of(&ev), log.observed()), (Mode::LosslessK0, (0, 0)), "no step ran a draft");
}

/// H-15 (ADR-003): a draft of the host's runs where it is right more often than its row costs, as one of
/// the MTP drafter's does, and what that is depends on the slots that share the program. The drafter
/// hears of the drafts that ran, and of every token.
#[test]
fn h15_host_drafts_run_where_they_pay() {
    let (requests, want, whole) = conversations(8, 64);
    // Nearly certain, a guess, and hopeless: the drafts each step of a lone slot and of eight has.
    for (sure, alone, together) in [(0.97, 2, 2), (0.2, 1, 0), (0.02, 0, 0)] {
        for (n, drafts) in [(1, alone), (8, together)] {
            let on = Arc::new(AtomicBool::new(true));
            let (host, log) = directed(&whole, HostPlan { sure: Some(sure), ..proposals(ALL_RIGHT) });
            let o = RigOptions {
                slots: 8,
                pause_on: Some(armed(&on, prefill_start())),
                k_policy: KPolicy::default(),
                default_k: 2,
                host: Some(host),
                ..Default::default()
            };
            let r = rig_with(o);
            for (i, g) in start_together(&r, &on, &requests[..n]).into_iter().enumerate() {
                let ev = g.collect_blocking();
                assert_eq!(emitted_tokens(&ev), want[i], "request {i} of {n}, {sure} sure");
                // The MTP drafter of this model is always wrong, and is taken for the better one until that shows. The
                // last steps have little left to draft.
                let steps = token_events(&ev);
                let settled = &steps[steps.len() - 14..steps.len() - 2];
                assert!(settled.iter().all(|&k| k == 1 + drafts), "request {i} of {n}, {sure} sure: {steps:?}");
                let told: Vec<TokenId> = log.of(i).into_iter().filter_map(|c| if let Call::Extend(t) = c { Some(t) } else { None }).flatten().collect();
                assert_eq!(told, want[i]);
            }
            let s = r.engine.stats();
            assert_eq!(((s.host_drafted, s.host_accepted), refusals(&log)), (log.observed(), 0), "{n} slots, {sure} sure");
        }
    }
}

/// C-5: text that a constraint is certain of is drafted, whether or not there is a drafter: the label of a
/// form takes one step, which brings the first token behind it along. A draft that the rules allow and the
/// model refuses leaves no trace: the text, within every budget, and the slot's rows, state and checkpoints
/// are those of K = 0.
#[test]
fn c5_certain_text_is_drafted_and_a_refused_draft_leaves_no_trace() {
    let rule = form(8, 5, THIRD);
    let (plain, pscript) = scripted_rig(0, RigOptions::default());
    let prompt = long_prompt(&plain, 90);
    let request = |rule: &Rule, k| GenerateRequest { k, ..under(rule, GenerateRequest::greedy(prompt.clone(), 80)).0 };
    let ev = plain.run(request(&rule, Some(0)));
    let want = emitted_tokens(&ev);
    assert_eq!((token_events(&ev), finish_reason(&ev), mode_of(&ev)), (vec![1; form_len(8, 5)], Some(FinishReason::Stop), Mode::LosslessK0));
    assert_eq!(plain.engine.stats().forced_drafted, 0, "K = 0 is a window of one row");
    let (state, grid) = (slot_state(&plain, &pscript), checkpoint_bytes(&plain, 128));
    let fields = |field: &[usize]| [&[1, 3, 1, 1, 1, 1], &field.repeat(7)[..], &[1]].concat();
    let (short, long) = (WindowLimits::V1, WindowLimits::for_k(7).unwrap());
    // The windows of a form whose labels are certain; `None` where the constraint only guesses.
    let certain = [
        (short, None, Some(fields(&[3, 1, 1, 1, 1, 1]))),
        (long, None, Some(fields(&[4, 1, 1, 1, 1]))),
        (long, Some(1), Some([&[1][..], &[2, 1, 1, 1, 1, 1], &[2, 2, 1, 1, 1, 1].repeat(7), &[1]].concat())),
    ];
    let guessed = [(short, None, None), (long, None, None), (long, Some(1), None), (long, Some(4), None)];
    for (window, k, steps) in certain.into_iter().chain(guessed) {
        for host in [None, Some(Copying::factory(want.clone()))] {
            let script = DraftScript::default();
            let at = format!("{window:?}, K = {k:?}, certain {}, a host drafter {}", steps.is_some(), host.is_some());
            let copies = host.is_some();
            let r = rig_with(RigOptions { window, host, after: Some(script.hook()), ..Default::default() });
            let rule = if steps.is_some() { rule.clone() } else { guessing(&rule, &want) };
            let ev = r.run(request(&rule, k));
            assert_eq!((emitted_tokens(&ev), finish_reason(&ev), mode_of(&ev)), (want.clone(), Some(FinishReason::Stop), Mode::Speculative), "{at}");
            let s = r.engine.stats();
            match &steps {
                // The drafter copies the whole text, but it cannot tell how sure it is: what the constraint guesses counts
                // for more.
                _ if copies => assert!(s.host_accepted > 5 && s.forced_accepted <= s.forced_drafted, "{at}: {s:?}"),
                Some(steps) => assert_eq!((&token_events(&ev), s.forced_accepted), (steps, s.forced_drafted), "{at}"),
                None => assert!(s.forced_accepted > 10 && s.forced_drafted > s.forced_accepted + 5, "{at}: {s:?}"),
            }
            // A step that ran certain text counts as the constraint's, whoever drafted what was before it.
            let [host, forced] = [DraftSource::Lookup, DraftSource::Forced].map(|source| drafts_by(&r, source));
            assert!(forced.0 >= s.forced_drafted && forced.1 >= s.forced_accepted && (host.1 > 0) == copies, "{at}: {host:?}, {forced:?}, {s:?}");
            let got = slot_state(&r, &script);
            assert_eq!((got.context_len, r.pool.history(0)), (state.context_len, plain.pool.history(0)), "{at}");
            assert!(got.trunk == state.trunk && got.gdp == state.gdp && checkpoint_bytes(&r, 128) == grid, "{at}");
        }
    }
    let r = rig_with(RigOptions { window: long, ..Default::default() });
    for budget in 1..=24 {
        let ev = r.run(GenerateRequest { max_new_tokens: budget, ..request(&rule, None) });
        assert_eq!((emitted_tokens(&ev), finish_reason(&ev)), (want[..budget as usize].to_vec(), Some(FinishReason::Length)), "budget {budget}");
    }
}

/// H-16: a request's prediction reaches the drafter it is lent, behind its prompt, and no other request's.
/// One that is right fills every window, that of the first token too; one that is not costs nothing but rows;
/// and the answer is that of K = 0 each time.
#[test]
fn h16_the_prediction_of_a_request_reaches_its_drafter() {
    let base = rig();
    let prompt = long_prompt(&base, 30);
    let want = emitted_tokens(&base.run(fixed(&prompt, 57)));
    let host: HostDrafterFactory = Arc::new(|| Box::new(Foretold::default()));
    let r = rig_with(RigOptions { window: WindowLimits::for_k(7).unwrap(), host: Some(host), ..Default::default() });
    let steps = |prediction: &[TokenId]| {
        let ev = r.run(GenerateRequest { prediction: prediction.to_vec(), ..fixed(&prompt, 57) });
        assert_eq!(emitted_tokens(&ev), want);
        token_events(&ev)
    };
    assert_eq!(steps(&[]), [1; 57]);
    assert_eq!(steps(&want), [8, 8, 8, 8, 8, 8, 8, 1]);
    assert_eq!(steps(&[]), [1; 57], "the next request says itself what it expects");
    let wrong: Vec<TokenId> = want.iter().map(|&t| (t + 1) % 512).collect();
    assert_eq!(steps(&[&want[..9], &wrong[9..]].concat()), [vec![8, 2], vec![1; 47]].concat());
    // What is predicted goes through the model as the prompt does.
    let outside = r.engine.submit(GenerateRequest { prediction: vec![5, 512], ..fixed(&prompt, 57) });
    assert!(matches!(outside, Err(Rejected::Invalid(why)) if why.contains("token id 512 outside the vocabulary")));
}

/// Drafts from the prediction alone, for as long as the answer is what it says.
#[derive(Default)]
struct Foretold {
    begun: bool,
    /// What is left of the prediction.
    rest: Vec<TokenId>,
}

impl HostDrafter for Foretold {
    fn begin(&mut self, _: &[TokenId]) {
        (self.begun, self.rest) = (true, vec![]);
    }
    fn predict(&mut self, prediction: &[TokenId]) {
        assert!(std::mem::take(&mut self.begun), "right behind the prompt, once");
        self.rest = prediction.to_vec();
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        self.begun = false;
        self.rest = self.rest.strip_prefix(emitted).unwrap_or_default().to_vec();
    }
    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        let n = out.len().min(self.rest.len());
        out[..n].copy_from_slice(&self.rest[..n]);
        n
    }
    fn observe(&mut self, _: usize, _: usize, _: bool) {}
}

/// H-17: the drafters of `sparkplug-spec` draft from a prediction, its first token first. One that is right
/// fills every window, one with another token now and then still most of them.
#[test]
fn h17_the_drafters_draft_from_a_prediction() {
    let base = rig();
    let prompt = long_prompt(&base, 30);
    let want = emitted_tokens(&base.run(fixed(&prompt, 57)));
    let lookup = LookupConfig { capacity: 1 << 12, ..Default::default() };
    let drafters = [sparkplug_spec::engine::factory(LookupDrafter::new(lookup, 7).unwrap()), sparkplug_spec::engine::factory(hybrid())];
    for (i, host) in drafters.into_iter().enumerate() {
        let r = rig_with(RigOptions { window: WindowLimits::for_k(7).unwrap(), host: Some(host), ..Default::default() });
        let steps = |prediction: &[TokenId]| {
            let ev = r.run(GenerateRequest { prediction: prediction.to_vec(), ..fixed(&prompt, 57) });
            assert_eq!(emitted_tokens(&ev), want, "drafter {i}");
            token_events(&ev)
        };
        let edited: Vec<TokenId> = want.iter().enumerate().map(|(at, &t)| if at % 12 == 11 { (t + 1) % 512 } else { t }).collect();
        assert_eq!(steps(&[]), [1; 57], "drafter {i}: this answer repeats nothing");
        assert_eq!(steps(&want), [8, 8, 8, 8, 8, 8, 8, 1], "drafter {i}");
        assert!(steps(&edited).len() <= 20, "drafter {i}");
        assert_eq!(steps(&[]), [1; 57], "drafter {i}: the next request says itself what it expects");
    }
}

//! X-1…X-24: speculation at seam S1 on the tiny fixture and the reference backend — windows of
//! `1 + K` rows, verification by equality, commit and rollback (ARCHITECTURE.md §9.3).
//!
//! The reference for every test is the same request at K = 0: speculation changes how many
//! tokens a step commits, never which tokens (the logic of gate G-X1). The tiny fixture's drafter
//! has random weights and seldom drafts the right token, so most tests script the drafts
//! ([`DraftScript`]): right ones make windows commit several rows, wrong ones make the trunk run
//! rows it then has to roll back.
mod common;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use common::Draft::{Natural, Right, Wrong};
use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::{KernelCall, SpkSlotView};
use sparkplug_core::engine::{emitted_tokens, finish_reason, CostLine, Event, FinishReason, GenerateRequest, KPolicy};
use sparkplug_core::ids::{Position, RecipeId, TokenId};
use sparkplug_core::state::KvPoolConfig;
use sparkplug_core::telemetry::{Mode, SpanKind, StepShapeWord};
use sparkplug_core::testing::CallFilter;
use sparkplug_core::{CachePolicy, SamplingParams, StatePool};

/// Every way two drafts can go, cycled over the steps of a request.
const MIXED: &[[Draft; 2]] = &[[Right, Right], [Right, Wrong], [Wrong, Right], [Right, Right], [Wrong, Wrong], [Right, Natural], [Natural, Natural]];
const ALL_RIGHT: &[[Draft; 2]] = &[[Right, Right]];
const ALL_WRONG: &[[Draft; 2]] = &[[Wrong, Wrong]];

fn k0() -> Rig {
    rig()
}

/// X-1 (the logic of G-X1): at temperature 0, K = 1 and K = 2 emit the tokens K = 0 emits, with
/// the drafter's own drafts, for both recipes and prompts on either side of the checkpoint grid.
#[test]
fn x1_k1_and_k2_emit_the_tokens_of_k0() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let base = rig_with(RigOptions { recipe, ..Default::default() });
        for len in [2, 17, 63, 64, 65, 130] {
            let prompt = long_prompt(&base, len);
            let want = base.greedy(&prompt, 40);
            for k in [1, 2] {
                let r = rig_with(RigOptions { recipe, default_k: k, ..Default::default() });
                let ev = r.run(GenerateRequest::greedy(prompt.clone(), 40));
                assert_eq!(emitted_tokens(&ev), want, "recipe {recipe:?}, prompt of {len}, K = {k}");
                assert_eq!(mode_of(&ev), Mode::Speculative);
                assert_eq!(r.pool.history(0).len(), len + emitted_tokens(&ev).len() - 1);
            }
        }
    }
}

/// X-2: whatever the drafts — all accepted, all rejected, or any mix — the tokens are those of
/// K = 0, and the steps commit what verification says; also when a second draft reuses the first
/// one's selection.
#[test]
fn x2_scripted_drafts_never_change_the_tokens() {
    let base = k0();
    for len in [9, 70] {
        let prompt = long_prompt(&base, len);
        let want = base.greedy(&prompt, 31);
        for (k, pattern, reuse_draft_selection) in [
            (2, ALL_RIGHT, false),
            (2, ALL_WRONG, false),
            (2, MIXED, false),
            (1, ALL_RIGHT, false),
            (1, MIXED, false),
            (2, ALL_RIGHT, true),
            (2, ALL_WRONG, true),
            (2, MIXED, true),
        ] {
            let (r, script) = scripted_rig(k, RigOptions { reuse_draft_selection, ..Default::default() });
            script.set(len, &want, pattern);
            let ev = r.run(GenerateRequest::greedy(prompt.clone(), 31));
            assert_eq!(emitted_tokens(&ev), want, "prompt of {len}, K = {k}, {pattern:?}");
            assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
            let steps = token_events(&ev);
            let tel = r.engine.telemetry();
            if pattern == ALL_RIGHT {
                // The first token alone, then windows that commit all their rows: 30 tokens in
                // 10 steps at K = 2, in 15 at K = 1.
                let per = 1 + k as usize;
                assert_eq!(steps[1..], vec![per; 30 / per], "{steps:?}");
                assert_eq!((tel.mtp_drafted(0), tel.mtp_accepted(0)), (30 / per as u64, 30 / per as u64));
                assert_eq!(tel.mean_accepted_tokens(), per as f64);
            }
            if pattern == ALL_WRONG {
                assert_eq!(steps, vec![1; 31]);
                assert_eq!(tel.mtp_accepted(0), 0);
                assert!(tel.mtp_drafted(0) >= 29, "every step but the last ones ran a window of {} rows", 1 + k);
            }
            let (right, wrong) = script.rewritten();
            assert!(right + wrong > 0, "the script rewrote drafts");
        }
    }
}

/// X-3 (I3 under speculation): after every step the slot's history is the prompt and the emitted
/// tokens that were fed back — a window commits the tokens of its kept rows, and only those.
#[test]
fn x3_slot_history_follows_every_commit() {
    let base = k0();
    let prompt = long_prompt(&base, 20);
    let want = base.greedy(&prompt, 26);
    let on = Arc::new(AtomicBool::new(true));
    let flag = on.clone();
    let mut start = decode_start();
    let pause: CallFilter = Box::new(move |c: &KernelCall<'_>| flag.load(Ordering::SeqCst) && start(c));
    let (r, script) = scripted_rig(2, RigOptions { pause_on: Some(pause), ..Default::default() });
    script.set(prompt.len(), &want, MIXED);
    let mut g = r.engine.submit(GenerateRequest::greedy(prompt.clone(), 26)).unwrap();
    let mut seen: Vec<TokenId> = vec![];
    let mut sizes = vec![];
    loop {
        r.gate.wait_paused();
        while let Ok(e) = g.events.try_recv() {
            if let Event::Tokens { ids, .. } = e {
                sizes.push(ids.len());
                seen.extend_from_slice(&ids);
            }
        }
        // Before a step: everything has been fed and committed but the last token, the prompt's own
        // before the first step.
        let mut history = [&prompt[..], &seen[..]].concat();
        history.pop();
        assert_eq!(r.pool.history(0), history, "before the step after {} tokens", seen.len());
        if seen.len() + 3 >= want.len() {
            on.store(false, Ordering::SeqCst);
            r.gate.release();
            break;
        }
        r.gate.release();
    }
    seen.extend(emitted_tokens(&g.collect_blocking()));
    assert_eq!(seen, want);
    assert!(sizes.contains(&3) && sizes.contains(&2) && sizes.contains(&1), "{sizes:?}");
}

/// X-4 (rollback, I6): after a run whose windows were rolled back again and again, the committed
/// KV rows, indexer keys and GDP state are byte for byte those of a run that never drafted a
/// wrong token — rows written past a commit row are rewritten before anything reads them. So are
/// the indexer keys that a pass with a reused selection does not write.
#[test]
fn x4_rolled_back_rows_leave_no_trace() {
    let base = k0();
    let prompt = long_prompt(&base, 50);
    let want = base.greedy(&prompt, 33);
    let state = |pattern: &[[Draft; 2]], reuse_draft_selection: bool| {
        let (r, script) = scripted_rig(2, RigOptions { reuse_draft_selection, ..Default::default() });
        script.set(prompt.len(), &want, pattern);
        assert_eq!(r.greedy(&prompt, 33), want);
        slot_state(&r, &script)
    };
    let right = state(ALL_RIGHT, false);
    assert_eq!(right.context_len, (prompt.len() + want.len() - 1) as Position);
    for other in &[state(ALL_WRONG, false), state(MIXED, false), state(ALL_RIGHT, true), state(ALL_WRONG, true), state(MIXED, true)] {
        assert_eq!(other.context_len, right.context_len);
        assert!(other.trunk == right.trunk, "trunk KV rows and indexer keys");
        assert!(other.gdp == right.gdp, "GDP state");
        assert!(other.drafter == right.drafter, "the drafter's KV rows and indexer keys");
    }
    assert!(right.trunk.0.iter().any(|&b| b != 0) && right.drafter.0.iter().any(|&b| b != 0) && right.gdp.iter().any(|&v| v != 0.0));
}

/// X-5: the drafter's KV rows are a function of the tokens alone. What prefill passes, the first
/// token and windows wrote for a conversation is what one prefill of that conversation writes:
/// the row at position q pairs the readout at q with the token at q + 1 in all three programs.
#[test]
fn x5_drafter_rows_of_decode_equal_those_of_a_prefill() {
    let base = k0();
    let prompt = long_prompt(&base, 90);
    let want = base.greedy(&prompt, 22);
    // Decode: prefill in three passes, the first token, then windows of every size.
    let (r, script) = scripted_rig(2, RigOptions { max_prefill_rows: 32, ..Default::default() });
    script.set(prompt.len(), &want, MIXED);
    assert_eq!(r.greedy(&prompt, 22), want);
    let decoded = slot_state(&r, &script);
    // Prefill: the same conversation as one prompt, in one pass, then its first token.
    let mut conversation = prompt.clone();
    conversation.extend_from_slice(&want);
    let (p, pscript) = scripted_rig(2, RigOptions::default());
    p.greedy(&conversation, 1);
    let view = p.slot_view(&pscript);
    let n = decoded.context_len;
    assert_eq!(n as usize, conversation.len() - 1);
    assert!(p.kv(&view, 1, n) == decoded.drafter, "the drafter's rows of positions [0, {n})");
    assert!(p.kv(&view, 0, n) == decoded.trunk, "the trunk's rows of positions [0, {n})");
}

/// X-6 (I7 under speculation): a window that crosses the checkpoint grid stores the state after
/// the row that ends at the grid position, whichever row of the window that is.
#[test]
fn x6_a_window_across_the_grid_stores_the_grid_state() {
    let base = k0();
    // With every draft accepted the windows start at L, L + 3, …: position 128 is the token after
    // row 0, 2 or 1 of the window that crosses it.
    for (len, row) in [(100, 0), (101, 2), (102, 1)] {
        let prompt = long_prompt(&base, len);
        let plain = k0();
        let want = plain.greedy(&prompt, 40);
        let (r, script) = scripted_rig(2, RigOptions::default());
        script.set(len, &want, ALL_RIGHT);
        let ev = r.run(GenerateRequest::greedy(prompt.clone(), 40));
        assert_eq!(emitted_tokens(&ev), want);
        // The window whose rows cover position 127 starts at 127 − row.
        let starts: Vec<usize> = token_events(&ev).iter().scan(len - 1, |p, n| Some(std::mem::replace(p, *p + n))).collect();
        assert!(starts.contains(&(127 - row)), "prompt of {len}: windows start at {starts:?}");
        assert!(checkpoint_bytes(&r, 128) == checkpoint_bytes(&plain, 128), "prompt of {len}");
    }
}

/// X-7: a stop token ends the request at the row that samples it — the rows after it are not
/// emitted even when their drafts were right — and the slot holds what K = 0 leaves.
#[test]
fn x7_a_stop_token_inside_a_window_ends_it_there() {
    let base = k0();
    let prompt = long_prompt(&base, 33);
    let truth = base.greedy(&prompt, 30);
    for at in [1, 2, 3, 4, 5, 6, 9] {
        let stop = truth[at];
        let first = truth.iter().position(|&t| t == stop).unwrap();
        let request = || GenerateRequest { stop_token_ids: [stop].into_iter().collect(), ..GenerateRequest::greedy(prompt.clone(), 30) };
        let plain = k0();
        let want = plain.run(request());
        assert_eq!(emitted_tokens(&want), truth[..=first]);
        assert_eq!(finish_reason(&want), Some(FinishReason::Stop));
        for pattern in [ALL_RIGHT, MIXED] {
            let (r, script) = scripted_rig(2, RigOptions::default());
            script.set(prompt.len(), &truth, pattern);
            let ev = r.run(request());
            assert_eq!(emitted_tokens(&ev), truth[..=first], "stop at token {at}, {pattern:?}");
            assert_eq!(finish_reason(&ev), Some(FinishReason::Stop));
            assert_eq!(r.pool.history(0), plain.pool.history(0), "the stop token is emitted, not fed");
        }
    }
}

/// X-8: a request never emits more than `max_new_tokens`, whatever its windows could commit.
#[test]
fn x8_the_token_budget_bounds_every_window() {
    let base = k0();
    let prompt = long_prompt(&base, 21);
    // Past the end of sequence, so that only the budget ends the request.
    let request = |n| GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt.clone(), n) };
    let truth = emitted_tokens(&base.run(request(12)));
    for n in 1..=9u32 {
        for k in [1, 2] {
            let (r, script) = scripted_rig(k, RigOptions::default());
            script.set(prompt.len(), &truth, ALL_RIGHT);
            let ev = r.run(request(n));
            assert_eq!(emitted_tokens(&ev), truth[..n as usize], "{n} tokens at K = {k}");
            assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
            assert_eq!(r.pool.history(0).len(), prompt.len() + n as usize - 1);
            // Windows are as large as the budget allows: after the first token, ⌈(n − 1) / (1 + K)⌉ steps.
            let steps = token_events(&ev).len() - 1;
            assert_eq!(steps, (n as usize - 1).div_ceil(1 + k as usize), "{n} tokens at K = {k}: {:?}", token_events(&ev));
        }
    }
}

/// X-9: at the end of the slot's capacity the windows shrink to one row and the request ends
/// where K = 0 ends, without a row or a draft written past the capacity.
#[test]
fn x9_speculation_stops_short_of_the_slots_capacity() {
    let small = |k: u8, after| rig_with(RigOptions { max_context: 128, default_k: k, after, ..Default::default() });
    let plain = small(0, None);
    for len in [100, 118, 124, 127] {
        let prompt = long_prompt(&plain, len);
        let want = plain.run(GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt.clone(), 500) });
        let truth = emitted_tokens(&want);
        assert_eq!(truth.len(), 128 - len + 1, "one token per position up to the capacity, and the one after");
        for pattern in [ALL_RIGHT, MIXED] {
            let script = DraftScript::default();
            let r = small(2, Some(script.hook()));
            script.set(len, &truth, pattern);
            let ev = r.run(GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt.clone(), 500) });
            assert_eq!(emitted_tokens(&ev), truth, "prompt of {len}, {pattern:?}");
            assert_eq!(finish_reason(&ev), Some(FinishReason::Length));
            assert_eq!(r.pool.history(0).len(), 128);
        }
    }
}

/// X-10 (I5 under speculation): a request cancelled between windows leaves its slot at its last
/// commit; the conversation continues from there exactly as an uninterrupted run.
#[test]
fn x10_cancel_between_windows_leaves_a_valid_slot() {
    let base = k0();
    let prompt = long_prompt(&base, 70);
    let truth = base.greedy(&prompt, 24);
    let on = Arc::new(AtomicBool::new(true));
    let flag = on.clone();
    let mut start = decode_start();
    let pause: CallFilter = Box::new(move |c: &KernelCall<'_>| flag.load(Ordering::SeqCst) && start(c));
    let (r, script) = scripted_rig(2, RigOptions { pause_on: Some(pause), ..Default::default() });
    script.set(prompt.len(), &truth, MIXED);
    let g = r.engine.submit(GenerateRequest::greedy(prompt.clone(), 24)).unwrap();
    for _ in 0..3 {
        r.gate.wait_paused();
        r.gate.release();
    }
    // Paused at the start of the fourth step: it runs to its commit, then the cancel is seen.
    r.gate.wait_paused();
    g.cancel();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let ev = g.collect_blocking();
    assert_eq!(finish_reason(&ev), Some(FinishReason::Cancelled));
    let out = emitted_tokens(&ev);
    // The first token, then MIXED's first three windows: 3, 2 and 1 tokens.
    assert_eq!(token_events(&ev), vec![1, 3, 2, 1]);
    assert_eq!(out, truth[..7]);
    let mut committed = prompt.clone();
    committed.extend_from_slice(&out[..6]);
    assert_eq!(r.pool.history(0), committed);
    // The next turn restores the slot's prefix and speculates on.
    script.set(committed.len(), &truth[6..], ALL_RIGHT);
    let ev = r.run(GenerateRequest::greedy(committed.clone(), 18));
    assert!(matches!(ev[0], Event::Started { cached_tokens: 69, .. }), "{:?}", ev[0]);
    assert_eq!(emitted_tokens(&ev), truth[6..]);
}

/// X-11: the prefix cache serves a speculating request, and what speculation left in a slot
/// serves the next request: both emit what a fresh K = 0 engine emits.
#[test]
fn x11_speculation_and_the_prefix_cache_compose() {
    let base = k0();
    let prompt = long_prompt(&base, 150);
    let truth = base.greedy(&prompt, 20);
    let (r, script) = scripted_rig(2, RigOptions { max_prefill_rows: 64, ..Default::default() });
    script.set(prompt.len(), &truth, MIXED);
    assert_eq!(r.greedy(&prompt, 20), truth);
    // The same prompt again: restored at its last token, speculating from the first one on.
    script.set(prompt.len(), &truth, ALL_RIGHT);
    let ev = r.run(GenerateRequest::greedy(prompt.clone(), 20));
    assert!(matches!(ev[0], Event::Started { cached_tokens: 149, .. }), "{:?}", ev[0]);
    assert_eq!(token_events(&ev), [vec![1], vec![3; 6], vec![1]].concat());
    assert_eq!(emitted_tokens(&ev), truth);
    // The next turn: the conversation so far and more text.
    let mut next = prompt.clone();
    next.extend_from_slice(&truth);
    next.extend(long_prompt(&base, 30));
    let mut fresh = GenerateRequest::greedy(next.clone(), 15);
    fresh.cache = CachePolicy::Bypass;
    let want = emitted_tokens(&k0().run(fresh));
    script.set(next.len(), &want, MIXED);
    let ev = r.run(GenerateRequest::greedy(next, 15));
    assert!(matches!(ev[0], Event::Started { cached_tokens: 149, .. }), "{:?}", ev[0]);
    assert_eq!(emitted_tokens(&ev), want);
}

/// X-12 (I8 under speculation, position-keyed randomness): with a seed, the token sampled at a
/// position does not depend on which row of which window computed it.
#[test]
fn x12_seeded_sampling_is_the_same_at_every_k() {
    let base = k0();
    let prompt = long_prompt(&base, 40);
    for (temperature, top_p, top_k) in [(0.7, 1.0, 0), (1.0, 0.9, 0), (1.3, 1.0, 20)] {
        let request = |seed| GenerateRequest {
            sampling: SamplingParams { temperature, top_p, top_k, seed, ..SamplingParams::greedy() },
            ..GenerateRequest::greedy(prompt.clone(), 25)
        };
        let truth = emitted_tokens(&k0().run(request(11)));
        assert_ne!(truth, emitted_tokens(&k0().run(request(12))), "the seed matters");
        for pattern in [ALL_RIGHT, MIXED, ALL_WRONG] {
            let (r, script) = scripted_rig(2, RigOptions::default());
            script.set(prompt.len(), &truth, pattern);
            assert_eq!(emitted_tokens(&r.run(request(11))), truth, "T = {temperature}, {pattern:?}");
        }
    }
}

fn timings(ev: &[Event]) -> sparkplug_core::engine::Timings {
    match ev.last() {
        Some(Event::Finished { timings, .. }) => *timings,
        other => panic!("{other:?}"),
    }
}

/// X-13: two requests speculate side by side in two slots, in one program; each emits what it
/// emits alone at K = 0, with its own drafts and windows.
#[test]
fn x13_two_slots_speculate_side_by_side() {
    let base = k0();
    let (pa, pb) = (long_prompt(&base, 90), base.prompt("a completely different second request about foxes"));
    let (ta, tb) = (emitted_tokens(&k0().run(fixed(&pa, 28))), emitted_tokens(&k0().run(fixed(&pb, 28))));
    let on = Arc::new(AtomicBool::new(true));
    let (r, script) = scripted_rig(2, RigOptions { slots: 2, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    script.set_slot(0, pa.len(), &ta, MIXED);
    script.set_slot(1, pb.len(), &tb, ALL_RIGHT);
    let ga = r.engine.submit(fixed(&pa, 28)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(fixed(&pb, 28)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (ea, eb) = (ga.collect_blocking(), gb.collect_blocking());
    assert_eq!(emitted_tokens(&ea), ta);
    assert_eq!(emitted_tokens(&eb), tb);
    for ev in [&ea, &eb] {
        assert_eq!((timings(ev).mode, timings(ev).max_batch), (Mode::Speculative, 2));
    }
    // The second request's drafts were all right: after its first token, nine windows of three.
    assert_eq!(token_events(&eb), [vec![1], vec![3; 9]].concat());
    let a = token_events(&ea);
    assert!(a.contains(&3) && a.contains(&2) && a.contains(&1), "{a:?}");
    assert_eq!((r.pool.history(0), r.pool.history(1)), ([pa, ta[..27].to_vec()].concat(), [pb, tb[..27].to_vec()].concat()));
}

/// X-14: K is the request's, whatever the number of decoding slots: three speculate as one
/// would, and the KV rows each leaves are those of a prefill of its conversation.
#[test]
fn x14_every_batch_size_speculates() {
    x14_three_slots(false);
    x14_three_slots(true);
}

fn x14_three_slots(reuse_draft_selection: bool) {
    let base = k0();
    let prompts = [long_prompt(&base, 70), base.prompt("a completely different second request about foxes"), long_prompt(&base, 33)];
    let budgets = [40u32, 40, 8];
    let truths: Vec<Vec<TokenId>> = (0..3).map(|i| emitted_tokens(&k0().run(fixed(&prompts[i], budgets[i])))).collect();
    let on = Arc::new(AtomicBool::new(true));
    let (r, script) = scripted_rig(2, RigOptions { slots: 3, reuse_draft_selection, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    for i in 0..3 {
        script.set_slot(i as u32, prompts[i].len(), &truths[i], ALL_RIGHT);
    }
    // The first request is held in its prefill until the other two are queued: it samples its
    // first token while they prefill, and from the third tick on three slots decode until the
    // third request ends.
    let ga = r.engine.submit(fixed(&prompts[0], budgets[0])).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(fixed(&prompts[1], budgets[1])).unwrap();
    let gc = r.engine.submit(fixed(&prompts[2], budgets[2])).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let evs = [ga.collect_blocking(), gb.collect_blocking(), gc.collect_blocking()];
    for i in 0..3 {
        assert_eq!(emitted_tokens(&evs[i]), truths[i], "request {i}");
        assert_eq!(timings(&evs[i]).max_batch, 3);
    }
    // Their drafts are all right: after the first token, windows of three up to the last token.
    for ev in &evs[..2] {
        assert_eq!(token_events(ev), [vec![1], vec![3; 13]].concat());
    }
    assert_eq!(token_events(&evs[2]), vec![1, 3, 3, 1], "its budget bounds the last window");
    // The drafter's rows of every slot are those one prefill of the conversation writes.
    for i in 0..3 {
        let conversation = [prompts[i].clone(), truths[i].clone()].concat();
        let n = (conversation.len() - 1) as Position;
        assert_eq!(r.pool.history(i as u32).len() as Position, n);
        let (p, pscript) = scripted_rig(2, RigOptions::default());
        p.run(fixed(&conversation, 1));
        let (got, want) = (script.view_of(i as u32), p.slot_view(&pscript));
        assert!(r.kv(&got, 1, n) == p.kv(&want, 1, n), "the drafter's rows of slot {i}");
        assert!(r.kv(&got, 0, n) == p.kv(&want, 0, n), "the trunk's rows of slot {i}");
    }
}

/// X-15 (gate G-X1 as written, on the tiny fixture): at temperature 0 with the full head, K = 2
/// and K = 0 emit identical tokens on 32 prompts × 256 tokens — with the drafter's own drafts,
/// and with drafts scripted so that windows of every outcome occur.
#[test]
fn x15_gx1_32_prompts_of_256_tokens() {
    let base = k0();
    let (mut steps, mut tokens) = (0usize, 0usize);
    for i in 0..32usize {
        let len = 2 + i * 23;
        let prompt = long_prompt(&base, len);
        let want = emitted_tokens(&k0().run(fixed(&prompt, 256)));
        assert_eq!(want.len(), 256);
        let natural = rig_with(RigOptions { default_k: 2, ..Default::default() });
        assert_eq!(emitted_tokens(&natural.run(fixed(&prompt, 256))), want, "prompt {i} of {len} tokens, the drafter's drafts");
        let (r, script) = scripted_rig(2, RigOptions::default());
        script.set(len, &want, MIXED);
        let ev = r.run(fixed(&prompt, 256));
        assert_eq!(emitted_tokens(&ev), want, "prompt {i} of {len} tokens, scripted drafts");
        steps += token_events(&ev).len();
        tokens += want.len();
    }
    assert!(steps * 3 < tokens * 2, "windows committed more than one token on average: {steps} steps for {tokens} tokens");
}

/// X-16: what the drafter adds to a program, in launcher calls — 21 for the first draft (its rows
/// of the window, attention, the two gathers of the commit row, the FFN and the draft head), 19
/// for each further one, 6 to keep its KV rows only — and K14 is launched twice, sampling before
/// the drafter's rows and verification after them, whenever a drafter runs. Without one a program
/// is launch for launch what it is at K = 0. In the dual-stream order (the default) a draft takes
/// one call more: the FFN's two reads are two K02 launches, one on each lane. A further draft that
/// reuses the selection takes two calls less: one K11 in place of two, and no K03 for the query.
#[test]
fn x16_the_drafter_adds_a_known_number_of_launches() {
    for reuse_draft_selection in [false, true] {
        x16_launches(false, reuse_draft_selection);
        x16_launches(true, reuse_draft_selection);
    }
}

fn x16_launches(dual_stream: bool, reuse_draft_selection: bool) {
    // Launcher calls per program: a program of the trunk starts with K01 into the wide residual.
    let counted = |k: u8| {
        let programs = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
        let p2 = programs.clone();
        let count: CallFilter = Box::new(move |c: &KernelCall<'_>| {
            let mut p = p2.lock().unwrap();
            if matches!(c, KernelCall::EmbedGather(a) if a.streams != 0) {
                p.push(0);
            }
            *p.last_mut().unwrap() += 1;
            false
        });
        let (r, script) = scripted_rig(k, RigOptions { pause_on: Some(count), dual_stream, reuse_draft_selection, ..Default::default() });
        (r, script, programs)
    };
    let (base, _, k0) = counted(0);
    let prompt = long_prompt(&base, 20);
    let want = emitted_tokens(&base.run(fixed(&prompt, 9)));
    let k0 = k0.lock().unwrap().clone();
    let (prefill, step) = (k0[0], k0[1]);
    assert_eq!(k0, [vec![prefill], vec![step; 9]].concat(), "the prefill pass, then one program per token at K = 0");

    // Every draft wrong: one token per program at K = 2 too, so the programs line up.
    let (r, script, k2) = counted(2);
    script.set(prompt.len(), &want, ALL_WRONG);
    assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 9))), want);
    let (draft0, draft, track, k14) = if dual_stream { (22, 20, 6, 1) } else { (21, 19, 6, 1) };
    let draft = if reuse_draft_selection { draft - 2 } else { draft };
    let want_calls = [
        // The prefill pass keeps the drafter's KV rows too.
        vec![prefill + track],
        // Two drafts from the first token on, while the step after next can still verify them.
        vec![step + k14 + draft0 + draft; 6],
        // Three tokens left: one draft. Then none: the drafter only keeps its KV rows.
        vec![step + k14 + draft0],
        vec![step + k14 + track; 2],
    ]
    .concat();
    assert_eq!(*k2.lock().unwrap(), want_calls, "dual stream {dual_stream}, reuse {reuse_draft_selection}");
}

/// X-17 (lever L1): with the draft screen on (the default) the drafter reads its head through a
/// Q2 copy gathered from the LM head's (`enable_draft_screen`): every draft-head call is the
/// tagged screen, and K = 2 still emits K = 0's tokens. On the tiny fixture its drafts are also
/// the full draft head's, draft for draft: a margin of 10 keeps the true argmax among the
/// candidates, and their exact logits are the full head's numbers.
#[test]
fn x17_the_draft_head_screen_drafts_what_the_full_draft_head_drafts() {
    use sparkplug_core::backend::{SPK_HEAD_ARGMAX, SPK_M2_HEAD_DRAFT};
    use sparkplug_core::engine::HeadConfig;
    use sparkplug_core::testing::AfterLaunch;
    use std::sync::Mutex;
    let base = k0();
    let prompt = long_prompt(&base, 70);
    let want = base.greedy(&prompt, 40);
    let run = |draft_screen: bool| -> (Vec<TokenId>, Vec<(bool, u32)>) {
        let drafts: Arc<Mutex<Vec<(bool, u32)>>> = Arc::default();
        let seen = drafts.clone();
        let after: AfterLaunch = Box::new(move |call: &KernelCall<'_>, backend: &mut dyn sparkplug_core::backend::Backend| {
            if let KernelCall::HeadScreen(a) = call {
                if a.ops & SPK_HEAD_ARGMAX != 0 && a.shortlist != 0 {
                    let mut id = [0u8; 4];
                    backend.read(a.argmax_out, &mut id).unwrap();
                    seen.lock().unwrap().push((a.reserved == SPK_M2_HEAD_DRAFT, u32::from_le_bytes(id)));
                }
            }
        });
        let head = HeadConfig { screen: false, draft_screen, ..Default::default() };
        let r = rig_with(RigOptions { default_k: 2, head, after: Some(after), ..Default::default() });
        let ev = r.run(GenerateRequest::greedy(prompt.clone(), 40));
        let d = drafts.lock().unwrap().clone();
        (emitted_tokens(&ev), d)
    };
    let (screened, with) = run(true);
    let (full, without) = run(false);
    assert_eq!(screened, want, "K = 2 with the draft screen emits K = 0's tokens");
    assert_eq!(full, want);
    assert!(!with.is_empty() && with.iter().all(|&(tagged, _)| tagged), "every draft-head call is the screen: {with:?}");
    assert!(without.iter().all(|&(tagged, _)| !tagged));
    let ids = |v: &[(bool, u32)]| v.iter().map(|&(_, id)| id).collect::<Vec<_>>();
    assert_eq!(ids(&with), ids(&without), "the screen drafts what the full draft head drafts");
}

/// X-18 (dual stream, ADR-013 §3): in the dual-stream order a step forks once per MoE block of the
/// trunk and puts exactly the block's routed half on the side lane — K05, `latent_down` (K03), the
/// experts (K06 or K08), `latent_up` (K03) — beside the mixer, the FFN read and the shared
/// expert, and joins before the K02 that adds the two outputs. The drafter forks once a draft: its side
/// lane runs the routed experts from their input norm — K02, K05, K03, K08 — beside the pass's
/// attention (none at draft 0), the FFN read and the shared expert's first matrix; `latent_up`
/// and the second matrix follow the join. Prefill never forks. On the reference, which runs the
/// calls in issue order, the order emits K = 0's tokens at K = 0 and 2.
#[test]
fn x18_the_dual_stream_order_forks_the_routed_experts_and_keeps_the_tokens() {
    use sparkplug_core::testing::{LaneEvent, LaneLog};
    use std::sync::Mutex;
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let base = rig_with(RigOptions { recipe, dual_stream: false, ..Default::default() });
        let prompt = long_prompt(&base, 70);
        let want = base.greedy(&prompt, 40);
        let expert = if recipe == RecipeId::MXFP4 { "K08" } else { "K06" };
        for k in [0u8, 2] {
            let log: LaneLog = Arc::new(Mutex::new(vec![]));
            let r = rig_with(RigOptions { recipe, default_k: k, dual_stream: true, lanes: Some(log.clone()), ..Default::default() });
            let ev = r.run(GenerateRequest::greedy(prompt.clone(), 40));
            assert_eq!(emitted_tokens(&ev), want, "recipe {recipe:?}, K = {k}");
            let log = log.lock().unwrap().clone();
            let (mut forks, mut drafter_forks, mut i) = (0, 0, 0);
            let k03 = LaneEvent::Launch { side: false, family: "K03" };
            while i < log.len() {
                if log[i] != LaneEvent::Fork {
                    assert!(matches!(log[i], LaneEvent::Launch { side: false, .. }), "{:?} outside a fork, at {i}", log[i]);
                    i += 1;
                    continue;
                }
                forks += 1;
                let end = i + log[i..].iter().position(|e| *e == LaneEvent::Join).expect("every fork is joined");
                let region = &log[i + 1..end];
                let side: Vec<&str> =
                    region.iter().filter_map(|e| if let LaneEvent::Launch { side: true, family } = e { Some(*family) } else { None }).collect();
                // The origin's share ends with the FFN read (K02) and the shared expert: both of
                // its matrices (K03) in the trunk, the first in the drafter.
                let origin: Vec<&str> =
                    region.iter().filter_map(|e| if let LaneEvent::Launch { side: false, family } = e { Some(*family) } else { None }).collect();
                if side.first() == Some(&"K02") {
                    // The drafter: `latent_up`, which adds the residual, and the second matrix
                    // follow the join.
                    drafter_forks += 1;
                    assert_eq!(side, ["K02", "K05", "K03", "K08"], "the side lane of fork {forks}");
                    assert!(origin.ends_with(&["K02", "K03"]), "the origin lane of fork {forks}: {origin:?}");
                    assert_eq!(log[end + 1..end + 3], [k03, k03], "latent_up and the shared expert's second matrix after the join");
                } else {
                    assert_eq!(side, ["K05", "K03", expert, "K03"], "the side lane of fork {forks}");
                    assert!(origin.len() >= 4 && origin.ends_with(&["K02", "K03", "K03"]), "the origin lane of fork {forks}: {origin:?}");
                    let k02 = LaneEvent::Launch { side: false, family: "K02" };
                    assert_eq!(log.get(end + 1), Some(&k02), "the write of both outputs after the join");
                }
                i = end + 1;
            }
            assert!(forks > drafter_forks, "recipe {recipe:?}, K = {k}: no trunk fork");
            assert_eq!(drafter_forks > 0, k > 0, "recipe {recipe:?}, K = {k}: {drafter_forks} drafter forks");
        }
    }
}

/// The drafts each request verified in each of its decode steps, by request id.
fn verified(r: &Rig) -> HashMap<u64, Vec<u8>> {
    let mut spans = vec![];
    assert_eq!(r.engine.telemetry().ring.read_from(&mut 0, &mut spans), 0, "the span ring is too small for this test");
    let mut out: HashMap<u64, Vec<u8>> = HashMap::new();
    for s in spans.iter().filter(|s| s.kind == SpanKind::DecodeStep) {
        out.entry(s.request).or_default().push(StepShapeWord::unpack(s.args[1]).k);
    }
    out
}

/// Runs `requests` side by side, each in the slot of its number, with drafts as `pattern` has them.
/// Checks that each emits what it emits alone at K = 0, and returns the drafts it verified, step by step.
fn picked_ks(requests: &[GenerateRequest], pattern: &[[Draft; 2]], o: RigOptions) -> (Rig, DraftScript, Vec<Vec<u8>>) {
    let on = Arc::new(AtomicBool::new(true));
    let (r, script) = scripted_rig(2, RigOptions { slots: requests.len() as u32, pause_on: Some(armed(&on, prefill_start())), ..o });
    let base = k0();
    let want: Vec<Vec<TokenId>> = requests.iter().map(|q| emitted_tokens(&base.run(q.clone()))).collect();
    for (i, q) in requests.iter().enumerate() {
        script.set_slot(i as u32, q.prompt.len(), &want[i], pattern);
    }
    let mut ids = vec![];
    for (i, g) in start_together(&r, &on, requests).into_iter().enumerate() {
        ids.push(g.id.0);
        assert_eq!(emitted_tokens(&g.collect_blocking()), want[i], "request {i}, {pattern:?}");
    }
    let mut ks = verified(&r);
    let ks = ids.iter().map(|id| ks.remove(id).unwrap_or_default()).collect();
    (r, script, ks)
}

fn conversations(n: usize, tokens: u32) -> Vec<GenerateRequest> {
    let r = k0();
    (0..n).map(|i| fixed(&r.prompt(&format!("{i}: conversation number {i}")), tokens)).collect()
}

/// The first drafts have identical acceptance history. Only automatic K prices their scores.
#[test]
fn confidence_changes_auto_depth_but_never_fixed_windows_or_tokens() {
    use sparkplug_core::backend::{SpkStepCtl, SPK_M2_HEAD_DRAFT};
    use sparkplug_core::testing::AfterLaunch;

    let request = conversations(1, 18).pop().unwrap();
    let want = emitted_tokens(&k0().run(request.clone()));
    let run = |k_policy, k: Option<u8>, score: f32| {
        let auto = k_policy != KPolicy::Fixed && k.is_none();
        let after: AfterLaunch = Box::new(move |call, backend| {
            let KernelCall::HeadScreen(a) = call else { return };
            if a.reserved != SPK_M2_HEAD_DRAFT {
                return;
            }
            let (addr, j) = a.draft_control().unwrap().unwrap();
            let mut bytes = [0; SpkStepCtl::BYTES];
            backend.read(addr, &mut bytes).unwrap();
            let mut ctl = SpkStepCtl::from_bytes(&bytes);
            assert_eq!(ctl.draft_confidence[j] > 0.0, auto);
            // Even a backend that writes scores unconditionally cannot change a fixed plan.
            ctl.draft_confidence[j] = score;
            backend.write(addr, &ctl.to_bytes()).unwrap();
        });
        let r = rig_with(RigOptions { default_k: 2, k_policy, after: Some(after), ..Default::default() });
        let events = r.run(GenerateRequest { k, ..request.clone() });
        assert_eq!(emitted_tokens(&events), want);
        verified(&r).into_values().next().unwrap()
    };
    let traces = |policy, k| [0.0, 0.01, 0.99].map(|p| run(policy, k, p));
    let [_, low, high] = traces(KPolicy::default(), None);
    assert_eq!((low[0], high[0]), (0, 2));
    for (policy, k) in [(KPolicy::Fixed, None), (KPolicy::default(), Some(2))] {
        let [baseline, low, high] = traces(policy, k);
        assert_eq!(baseline, low);
        assert_eq!(baseline, high);
    }
}

/// X-19 (ADR-003): a request that names no K has as many drafts as pay, up to `default_k`. Eight slots
/// start with one; where the drafter turns out to be always right they get two, and where it is
/// always wrong none, but for a probe's, of which it is not known yet that they never pay. The tokens are those of
/// K = 0 all the same.
#[test]
fn x19_the_engine_picks_the_k_that_pays() {
    let priced = || RigOptions { k_policy: KPolicy::default(), ..Default::default() };
    let requests = conversations(8, 64);
    for (pattern, start, end) in [(ALL_RIGHT, 1, 2), (ALL_WRONG, 1, 0)] {
        let (r, script, ks) = picked_ks(&requests, pattern, priced());
        for (i, ks) in ks.iter().enumerate() {
            // The first steps may run beside fewer slots, and the last ones have few tokens left.
            let ks = &ks[2..ks.len() - 2];
            let turn = ks.iter().position(|&k| k != start).expect("the engine never changed its mind");
            assert!((1..16).contains(&turn), "request {i}, {pattern:?}: {ks:?}");
            let others = ks[turn..].iter().filter(|&&k| k != end).count();
            assert!(others <= if pattern == ALL_WRONG { ks.len() / 17 } else { 0 }, "request {i}, {pattern:?}: {ks:?}");
        }
        if pattern == ALL_WRONG {
            // It goes on to look now and then: one program in 17 drafts, for its eight slots.
            let (programs, made) = (r.engine.telemetry().batch_size.snapshot().count, script.rewritten().1);
            assert!((8 * programs / 17..8 * 12 + 8 * programs / 17).contains(&made), "{made} drafts in {programs} programs");
        }
    }
    // A lone slot has two whatever they are like at first, and never more than `default_k`.
    let (_, _, ks) = picked_ks(&requests[..1], ALL_RIGHT, priced());
    assert_eq!(ks[0], [vec![2; 21]].concat());
    let (_, _, ks) = picked_ks(&[GenerateRequest { k: Some(1), ..requests[0].clone() }], ALL_RIGHT, priced());
    assert_eq!(ks[0][..31], [1; 31], "a K of its own");
}

/// X-20: where rows are too dear for any draft, every window has one row. The drafter keeps its KV rows
/// all the while: they are those of a prefill, so a later step can draft again. The steps are not tagged
/// as those of K = 0, because they carried the drafter.
#[test]
fn x20_a_request_whose_drafts_never_pay_keeps_the_drafters_rows() {
    let costs = CostLine { pass_ms: 0.0, row_ms: 1.0, batch_ms: 0.0, entry_ms: 0.0, draft_ms: 0.0, draft_entry_ms: 0.0 }.costs().unwrap();
    let requests = conversations(1, 60);
    let (r, script, ks) = picked_ks(&requests, ALL_RIGHT, RigOptions { k_policy: KPolicy::Priced(costs), ..Default::default() });
    assert_eq!(ks[0], vec![0; 59]);
    assert_eq!(script.rewritten(), (60 / 17, 0), "one program in 17 makes a draft, which nobody verifies");
    let conversation = [requests[0].prompt.clone(), emitted_tokens(&k0().run(requests[0].clone()))].concat();
    let n = conversation.len() as Position - 1;
    let (p, pscript) = scripted_rig(2, RigOptions::default());
    p.run(fixed(&conversation, 1));
    let (got, want) = (script.view_of(0), p.slot_view(&pscript));
    assert!(r.kv(&got, 1, n) == p.kv(&want, 1, n), "the drafter's rows");
    // An answer of two tokens has no step with room for a draft, and counts as one at K = 0.
    let short = r.run(GenerateRequest { max_new_tokens: 2, ..requests[0].clone() });
    let again = r.run(GenerateRequest { k: Some(0), ..requests[0].clone() });
    assert_eq!([&short, &again].map(|ev| mode_of(ev)), [Mode::LosslessK0; 2]);
    let t = r.engine.telemetry();
    assert_eq!([Mode::Speculative, Mode::LosslessK0].map(|m| t.requests_by_mode(m)), [1, 2]);
}

/// X-21: a request with a K of its own has it in every step, whoever is beside it. Where another pass over the
/// weights costs more than its rows, the others share its program: their windows are as long, and they use them;
/// once it has left, they go by what pays. Where the rows cost more they leave it alone, and none of its drafts
/// makes a row for them.
#[test]
fn x21_a_request_that_names_its_k_has_it_beside_others() {
    let mut requests = conversations(4, 48);
    requests[0] = GenerateRequest { k: Some(2), max_new_tokens: 24, ..requests[0].clone() };
    for (pass_ms, full_k_batch, own, beside) in [(1_000.0, 8, 2, 2), (1_000.0, 3, 1, 1), (10.0, 8, 2, 0), (10.0, 3, 2, 0)] {
        let at = format!("a pass of {pass_ms} ms, full_k_batch = {full_k_batch}");
        let costs = CostLine { pass_ms, row_ms: 100.0, ..Default::default() }.costs().unwrap();
        let o = RigOptions { k_policy: KPolicy::Priced(costs), full_k_batch, ..Default::default() };
        let (_, _, ks) = picked_ks(&requests, ALL_WRONG, o);
        let named = &ks[0];
        assert!(named[3..named.len() - 2].iter().all(|&k| k == own), "{at}: {named:?}");
        for ks in &ks[1..] {
            // One draft of a probe may run as long as nothing is known of them.
            let others = ks[4..16].iter().filter(|&&k| k != beside).count();
            assert!(others <= (beside == 0) as usize, "{at}, beside it: {ks:?}");
            assert!(ks[25..].iter().all(|&k| k == 0), "{at}, without it: {ks:?}");
        }
    }
}

/// X-22: where a conversation parts from a cached one exactly at a checkpoint, the drafter's KV row of
/// the position before is the other one's: it was made with the token that came next there. A request
/// that drafts resumes at the checkpoint before. At K = 0, and where the conversation goes on as the
/// cached one did, it resumes right there. In every case its slot holds what a fresh engine's holds.
#[test]
fn x22_a_resume_where_conversations_part_leaves_no_foreign_drafter_row() {
    let base = k0();
    let text = long_prompt(&base, 200);
    let own = base.prompt("goes its own way from here on, about something else altogether");
    // One conversation that goes on behind position 192, and one of 129 tokens, whose last was never fed.
    let (inside, ends) = (fixed(&text, 1), fixed(&text[..101], 28));
    let ended = [text[..101].to_vec(), emitted_tokens(&base.run(ends.clone()))].concat();
    assert!(own[0] != text[192] && own[0] != ended[128]);
    // Where a request resumes at K = 0, and where at K = 2.
    let cases = [
        ("parts inside it", &inside, [&text[..192], &own].concat(), [192, 128]),
        ("parts at its first checkpoint", &inside, [&text[..128], &own].concat(), [128, 0]),
        ("parts behind a checkpoint", &inside, [&text[..194], &own].concat(), [192, 192]),
        ("parts at its end", &ends, [&ended[..128], &own].concat(), [128, 100]),
        ("goes on where it ended", &ends, [&ended[..129], &own].concat(), [128, 128]),
    ];
    for (what, first, prompt, cached) in &cases {
        for (k, cached) in [0, 2].into_iter().zip(cached) {
            let request = fixed(prompt, 40);
            let (fresh, fscript) = scripted_rig(k, RigOptions::default());
            let want = emitted_tokens(&fresh.run(request.clone()));
            let state = slot_state(&fresh, &fscript);
            for slots in [1, 2] {
                let why = format!("{what}, K = {k}, {slots} slots");
                let (r, script) = scripted_rig(k, RigOptions { slots, ..Default::default() });
                r.run((*first).clone());
                let ev = r.run(request.clone());
                assert_eq!(cached_tokens(&ev), *cached, "{why}");
                assert_eq!(emitted_tokens(&ev), want, "{why}");
                let got = slot_state(&r, &script);
                assert_eq!(got.context_len, state.context_len, "{why}");
                assert!(got.trunk == state.trunk && got.gdp == state.gdp, "{why}: the trunk's state");
                // At K = 0 the drafter does not run, and its rows are nobody's.
                assert!(k == 0 || got.drafter == state.drafter, "{why}: the drafter's rows");
            }
        }
    }
}

fn cached_tokens(ev: &[Event]) -> u32 {
    match ev[0] {
        Event::Started { cached_tokens, .. } => cached_tokens,
        ref other => panic!("{other:?}"),
    }
}

/// X-23: so do requests that arrive together: they wait for what the first one reads up to the grid
/// position before the one where they part. One that comes later may have to go back far, where the pool
/// keeps no checkpoint close by. That happens once: the pool keeps the one it passes on its way, as at any
/// place where a prompt leaves a cached conversation.
#[test]
fn x23_a_document_that_ends_at_a_checkpoint_is_read_once_all_the_same() {
    let base = k0();
    let document = long_prompt(&base, 512);
    // Questions so long that the pool keeps the checkpoint at 512 of each, and none before it.
    let question = |i: usize| base.prompt(&format!("{i}, a question about it. ").repeat(20))[1..81].to_vec();
    let about = |i: usize| fixed(&[document.clone(), question(i)].concat(), 20);
    let requests: Vec<GenerateRequest> = std::iter::once(fixed(&base.prompt("something else first"), 3)).chain((1..=5).map(about)).collect();
    assert!(requests[1..].windows(2).all(|q| q[0].prompt[512] != q[1].prompt[512]));
    let fresh: Vec<_> = requests.iter().map(|q| scripted_after(2, q)).collect();
    let same = |r: &Rig, view: SpkSlotView, i: usize, ev: &[Event]| {
        let (f, want, tokens) = &fresh[i];
        assert_eq!(&emitted_tokens(ev), tokens, "request {i}");
        let n = requests[i].prompt.len() as Position + 19;
        assert!((0..2).all(|layer| r.kv(&view, layer, n) == f.kv(want, layer, n)), "request {i}: the rows of its slot");
    };
    // Together: read once, up to 448.
    let on = Arc::new(AtomicBool::new(true));
    let (r, script) = scripted_rig(2, RigOptions { slots: 6, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    for (i, g) in start_together(&r, &on, &requests).into_iter().enumerate().skip(1) {
        let ev = g.collect_blocking();
        assert_eq!(cached_tokens(&ev), if i == 1 { 0 } else { 448 }, "request {i}");
        same(&r, script.view_of(i as u32), i, &ev);
    }
    // One after the other: the document again, and then no more than 64 rows of it.
    for slots in [1, 2, 6] {
        let (r, script) = scripted_rig(2, RigOptions { slots, ..Default::default() });
        for (i, q) in requests.iter().enumerate().skip(1) {
            let ev = r.run(q.clone());
            assert_eq!(cached_tokens(&ev), if i <= 2 { 0 } else { 448 }, "request {i}, {slots} slots");
            same(&r, r.slot_view(&script), i, &ev);
        }
    }
    // At K = 0 they part at the checkpoint itself.
    let r = k0();
    let cached: Vec<u32> = requests[1..].iter().map(|q| cached_tokens(&r.run(q.clone()))).collect();
    assert_eq!(cached, [0, 512, 512, 512, 512]);
}

/// An engine of one slot that ran `q` at K = `k`, its slot record, and what it said.
fn scripted_after(k: u8, q: &GenerateRequest) -> (Rig, SpkSlotView, Vec<TokenId>) {
    let (r, script) = scripted_rig(k, RigOptions::default());
    let tokens = emitted_tokens(&r.run(q.clone()));
    let view = r.slot_view(&script);
    (r, view, tokens)
}

/// X-24: where the slots share a pool of KV pages, windows end short of the last page that a conversation can have, as X-9
/// says of the context. The answer does not: it goes on to the last row of that page.
#[test]
fn x24_an_answer_goes_on_to_the_last_row_it_has_a_page_for() {
    let rows = 2 * KvPoolConfig::PAGE as u32;
    let base = k0();
    let words = long_prompt(&base, 970);
    let prompts = [&words[..460], &words[500..]];
    // Two conversations fill the pool. Their last tokens have no row.
    let asks = prompts.map(|p| fixed(p, rows - p.len() as u32 + 1));
    let want = asks.each_ref().map(|q| emitted_tokens(&base.run(q.clone())));
    for (k, pattern) in [(1, ALL_RIGHT), (2, ALL_RIGHT), (2, MIXED), (2, ALL_WRONG)] {
        let on = Arc::new(AtomicBool::new(true));
        let pool = KvPoolConfig { quantum: 0, ..KvPoolConfig::of(2 * rows as u64) };
        let (r, script) = scripted_rig(k, RigOptions { slots: 2, kv_pool: Some(pool), pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
        for (slot, (prompt, want)) in prompts.iter().zip(&want).enumerate() {
            script.set_slot(slot as u32, prompt.len(), want, pattern);
        }
        for (g, want) in start_together(&r, &on, &asks).into_iter().zip(&want) {
            assert_eq!(emitted_tokens(&g.collect_blocking()), *want, "K = {k}, {pattern:?}");
        }
        let s = r.engine.stats();
        assert_eq!((s.waited_for_pages, s.ended_for_pages), (0, 0));
        assert!(r.engine.telemetry().mtp_drafted(0) > 0);
    }
}

/// X-25 (`reuse_draft_selection`): passes j ≥ 1 without an indexer draft what they draft with one
/// for as long as they see no more positions than the indexer selects, since both then attend to all
/// of them. Beyond that a draft may differ, and the tokens still do not.
#[test]
fn x25_a_reused_selection_changes_no_draft_within_top_k() {
    let topk = sparkplug_format::fixture::IDX_TOPK as u64;
    let base = k0();
    let prompt = long_prompt(&base, 3);
    let want = emitted_tokens(&base.run(fixed(&prompt, 60)));
    let mut differ = false;
    for k in [2u8, 5] {
        let run = |reuse_draft_selection: bool| {
            let (drafts, script) = (DraftLog::default(), DraftScript::default());
            script.set(prompt.len(), &want, &[[Wrong, Wrong], [Right, Natural], [Natural, Natural]]);
            let window = WindowLimits::for_k(k).unwrap();
            let r = rig_with(RigOptions { default_k: k, reuse_draft_selection, window, after: Some(drafts.hook(script.hook())), ..Default::default() });
            assert_eq!(emitted_tokens(&r.run(fixed(&prompt, 60))), want, "K = {k}, reuse {reuse_draft_selection}");
            drafts.of(0)
        };
        let (with, without) = (run(true), run(false));
        // Draft j's pass runs at position + j − 1 and sees the positions up to its own.
        let within = |d: &std::collections::BTreeMap<(Position, u64), TokenId>| {
            d.iter().filter(|(at, _)| at.0 + at.1 <= topk).map(|(&at, &t)| (at, t)).collect::<Vec<_>>()
        };
        assert_eq!(within(&with), within(&without), "K = {k}");
        assert!(within(&with).iter().filter(|(at, _)| at.1 > 0).count() >= 8, "{:?}", within(&with));
        differ |= with != without;
    }
    assert!(differ, "beyond top-k the reused selection is another one, and shows in some draft");
}

//! E-9 and E-10 (SPEC §6.2 seam S1, ROADMAP M3 item 4, gate G-K1): the prefix cache on the tiny
//! fixture, the reference backend and the host state pool.
//!
//! E-9: restore point, tail recompute, fork vs in place, retention (tail, turn, anchor), eviction
//! order and the budget. Checkpoints lie on the 64-token grid, and one per turn at the prompt's last
//! token (`L − 1`), where a repeat of the prompt starts with a decode step. E-10: a resumed generation is token-identical to an uninterrupted one —
//! checked for every request of every scenario here against a rig that only ever runs cold, and
//! for every retained checkpoint against the state a cold prefill leaves (I7).
mod common;

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use common::*;
use sparkplug_core::backend::KernelCall;
use sparkplug_core::engine::{emitted_tokens, finish_reason, Event, FinishReason, GenerateRequest};
use sparkplug_core::ids::{floor64, Position, SlotId, TokenId};
use sparkplug_core::state::CheckpointKind::{self, Anchor, Tail, Turn};
use sparkplug_core::testing::CallFilter;
use sparkplug_core::{CachePolicy, SamplingParams, StatePool};

const BOS: TokenId = 1;

/// `n` tokens of stream `id`: no special token (the fixture's are ids 0..16), and two streams
/// differ from their first token on.
fn stream(id: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| 16 + (id * 479 + i * 31 + (i * i) % 97 * 13) % 496).collect()
}

fn cat(parts: &[&[TokenId]]) -> Vec<TokenId> {
    parts.concat()
}

/// A prompt: BOS and the given parts.
fn prompt_of(parts: &[&[TokenId]]) -> Vec<TokenId> {
    cat(&[&[BOS], &parts.concat()])
}

fn request(prompt: &[TokenId], n: u32, cache: CachePolicy) -> GenerateRequest {
    GenerateRequest { cache, ignore_eos: true, ..GenerateRequest::greedy(prompt.to_vec(), n) }
}

struct Reply {
    tokens: Vec<TokenId>,
    cached: u64,
}

fn reply(ev: &[Event]) -> Reply {
    assert_eq!(finish_reason(ev), Some(FinishReason::Length), "{ev:?}");
    match ev[0] {
        Event::Started { cached_tokens, .. } => Reply { tokens: emitted_tokens(ev), cached: cached_tokens as u64 },
        ref e => panic!("{e:?}"),
    }
}

/// Counts the rows every prefill pass computes (K01 reading the prefill id buffer).
fn count_prefill_rows(rows: &Arc<AtomicU64>) -> CallFilter {
    let rows = rows.clone();
    Box::new(move |c: &KernelCall<'_>| {
        if let KernelCall::EmbedGather(a) = c {
            if a.ids != 0 {
                rows.fetch_add(a.rows as u64, Ordering::SeqCst);
            }
        }
        false
    })
}

/// A rig with the prefix cache, and one that only ever runs cold: what an uninterrupted, uncached
/// generation emits.
struct Pair {
    warm: Rig,
    cold: Rig,
    slots: u32,
    prefill_rows: Arc<AtomicU64>,
    /// The positions of the last tokens of the prompts run so far.
    prompt_ends: RefCell<Vec<Position>>,
}

impl Pair {
    fn new(o: RigOptions) -> Pair {
        let prefill_rows = Arc::new(AtomicU64::new(0));
        let slots = o.slots;
        let warm = rig_with(RigOptions { pause_on: Some(count_prefill_rows(&prefill_rows)), ..o });
        Pair { warm, cold: rig(), slots, prefill_rows, prompt_ends: RefCell::default() }
    }

    fn uncached(&self, req: GenerateRequest) -> Vec<TokenId> {
        let want = reply(&self.cold.run(GenerateRequest { cache: CachePolicy::Bypass, ..req }));
        assert_eq!(want.cached, 0);
        want.tokens
    }

    /// Runs a request on the cached rig: its tokens are those of an uncached run (E-10), and it
    /// prefilled exactly `[restore point, L − 1)` — the prompt's last token is the first step's.
    fn run(&self, req: GenerateRequest) -> Reply {
        let before = self.prefill_rows.load(Ordering::SeqCst);
        let got = reply(&self.warm.run(req.clone()));
        let l = req.prompt.len() as u64;
        self.prompt_ends.borrow_mut().push(l - 1);
        assert_eq!(self.prefill_rows.load(Ordering::SeqCst) - before, l - 1 - got.cached, "the tail recompute is [restore point, L − 1)");
        assert_eq!(got.tokens, self.uncached(req), "E-10: resumed at {} of {l} prompt tokens", got.cached);
        self.assert_pool_is_consistent();
        got
    }

    fn turn(&self, prompt: &[TokenId], n: u32) -> Reply {
        self.run(request(prompt, n, CachePolicy::UseAndStore))
    }

    fn at(&self, slot: SlotId) -> Vec<Position> {
        self.warm.pool.checkpoints(slot).iter().map(|c| c.0).collect()
    }

    fn kinds(&self, slot: SlotId) -> Vec<(Position, CheckpointKind)> {
        self.warm.pool.checkpoints(slot).iter().map(|c| (c.0, c.1)).collect()
    }

    fn len(&self, slot: SlotId) -> usize {
        self.warm.pool.history(slot).len()
    }

    /// The slot whose history is exactly `prompt` followed by the fed-back part of `response`.
    fn slot_of(&self, prompt: &[TokenId], response: &[TokenId]) -> SlotId {
        let want = cat(&[prompt, &response[..response.len() - 1]]);
        (0..self.slots).find(|&s| self.warm.pool.history(s) == want).unwrap_or_else(|| panic!("no slot holds this conversation"))
    }

    /// The largest checkpoint any slot offers a prompt: what `acquire` has to find.
    fn best_restore_point(&self, prompt: &[TokenId]) -> u64 {
        let mut best = 0;
        for slot in 0..self.slots {
            let history = self.warm.pool.history(slot);
            let shared = history.iter().zip(prompt).take_while(|(a, b)| a == b).count() as u64;
            let limit = shared.min(prompt.len() as u64 - 1);
            best = best.max(self.at(slot).into_iter().filter(|&p| p <= limit).max().unwrap_or(0));
        }
        best
    }

    /// Checkpoints lie on the grid or at a prompt's last token, within their slot's history and
    /// inside the budget.
    fn assert_pool_is_consistent(&self) {
        let st = self.warm.pool.stats();
        assert!(st.checkpoints <= st.checkpoint_capacity, "{st:?}");
        for slot in 0..self.slots {
            let len = self.len(slot) as u64;
            let ends = self.prompt_ends.borrow();
            assert!(self.at(slot).iter().all(|&p| p > 0 && (p % 64 == 0 || ends.contains(&p)) && p <= len), "slot {slot}: {:?} of {len} tokens", self.at(slot));
        }
    }

    /// I7 for every retained checkpoint of every slot: its bytes are the GDP state a cold prefill
    /// of exactly the tokens `[0, P)` of the slot's history leaves.
    fn assert_checkpoints_match_their_history(&self) {
        let mut checked = 0;
        for slot in 0..self.slots {
            let history = self.warm.pool.history(slot);
            for (at, _, dev) in self.warm.pool.checkpoints(slot) {
                // A cold prompt of `at + 1` tokens keeps a checkpoint at its last token: `at`.
                let mut prompt = history[..at as usize].to_vec();
                prompt.push(history.get(at as usize).copied().unwrap_or(BOS));
                let fresh = rig();
                fresh.run(request(&prompt, 1, CachePolicy::UseAndStore));
                let (_, _, want) = *fresh.pool.checkpoints(0).iter().find(|c| c.0 == at).unwrap();
                let n = self.warm.recurrent_bytes as usize;
                assert!(self.warm.backend.read_bytes(dev, n) == fresh.backend.read_bytes(want, n), "I7: slot {slot}, checkpoint {at}");
                checked += 1;
            }
        }
        assert!(checked > 0);
    }
}

/// The position the next turn of a conversation resumes at: the last grid position of what the
/// previous turn, of `prompt_len` prompt tokens, left — or that prompt's last token, if it is later.
fn resume_point(context_len: u64, prompt_len: usize) -> u64 {
    floor64(context_len).max(prompt_len as u64 - 1)
}

/// E-9 (restore point, tail recompute) and gate G-K1: every turn of a growing conversation resumes
/// at `floor64` of what the previous turn left or later, so it recomputes at most 63 tokens plus
/// the tokens added since.
#[test]
fn e9_a_growing_conversation_recomputes_at_most_63_tokens_plus_the_new_ones() {
    let p = Pair::new(RigOptions { max_prefill_rows: 48, ..Default::default() });
    let mut prompt = prompt_of(&[&stream(1, 90)]);
    let (mut context_len, mut resume) = (0u64, 0u64);
    for (turn, (n, added)) in [(40u32, 30usize), (7, 5), (90, 1), (1, 64), (33, 17), (60, 9)].into_iter().enumerate() {
        let got = p.turn(&prompt, n);
        let l = prompt.len() as u64;
        assert_eq!(got.cached, resume, "turn {turn}: the restore point");
        assert!(l - got.cached <= 63 + (l - context_len), "turn {turn}: recomputed {} tokens", l - got.cached);
        // I4: the history is the prompt and the fed-back tokens, with a checkpoint at floor64 of it.
        context_len = l + n as u64 - 1;
        assert_eq!(p.warm.pool.history(0), cat(&[&prompt, &got.tokens[..n as usize - 1]]));
        assert!(p.at(0).contains(&floor64(context_len)), "turn {turn}: {:?} for {context_len} tokens", p.at(0));
        resume = resume_point(context_len, prompt.len());
        prompt = cat(&[&prompt, &got.tokens, &stream(10 + turn as u32, added)]);
    }
    let st = p.warm.pool.stats();
    assert_eq!((st.cold, st.in_place, st.forks), (1, 5, 0));
    let es = p.warm.engine.stats();
    assert_eq!(es.cached_tokens, st.restored_tokens);
    p.assert_checkpoints_match_their_history();
}

/// E-9 (restore point): at least one prompt token is always recomputed, a prompt resumes only
/// inside what it shares with a slot, and fewer than 64 shared tokens are a miss.
#[test]
fn e9_the_restore_point_lies_within_the_shared_prefix_and_below_the_prompt_end() {
    let p = Pair::new(RigOptions::default());
    let prompt = prompt_of(&[&stream(1, 255)]);
    assert_eq!(prompt.len(), 256);
    let first = p.turn(&prompt, 80);
    assert_eq!(first.cached, 0);
    assert_eq!(p.kinds(0), vec![(192, Turn), (255, Turn), (256, Tail), (320, Tail)]);
    // The same prompt again: it ends on the grid, and cannot resume at its own end, but at its
    // last token.
    assert_eq!(p.turn(&prompt, 80).cached, 255);
    // A prompt that leaves the history at token 300 resumes at 256, not at the tail at 320.
    let conversation = cat(&[&prompt, &first.tokens]);
    let edited = cat(&[&conversation[..300], &stream(2, 20)]);
    assert_eq!(p.turn(&edited, 5).cached, 256);
    // 63 shared tokens: a miss.
    let other = cat(&[&prompt[..63], &stream(3, 40)]);
    assert_eq!(p.turn(&other, 5).cached, 0);
    p.assert_checkpoints_match_their_history();
}

/// E-9 (fork vs in place) and SPEC user story 35: conversations that share a system prompt each
/// keep their own slot — the shared prefix is forked — while turns of one conversation,
/// regenerations and edits reuse its slot in place. E-10 through every one of those paths.
#[test]
fn e9_shared_prefixes_fork_and_conversations_continue_in_place() {
    let p = Pair::new(RigOptions { slots: 3, ..Default::default() });
    let sys = stream(1, 199);
    // Conversation A starts cold.
    let a = prompt_of(&[&sys, &stream(2, 150)]);
    let ra = p.turn(&a, 30);
    assert_eq!((ra.cached, p.slot_of(&a, &ra.tokens)), (0, 0));
    // B shares the 200-token system prompt. A kept no checkpoint inside it, so B starts cold in a
    // free slot — and keeps one at 192, where it left A.
    let b = prompt_of(&[&sys, &stream(3, 100)]);
    let rb = p.turn(&b, 30);
    assert_eq!((rb.cached, p.slot_of(&b, &rb.tokens)), (0, 1));
    assert_eq!(p.kinds(1), vec![(192, Turn), (256, Tail), (299, Turn), (320, Tail)]);
    // C shares it too and resumes from that checkpoint: forked out of B's slot into the free one.
    let c = prompt_of(&[&sys, &stream(4, 60)]);
    let rc = p.turn(&c, 20);
    assert_eq!((rc.cached, p.slot_of(&c, &rc.tokens)), (192, 2));
    assert_eq!(p.warm.pool.stats().forks, 1);
    // Nothing of A or B was touched: each continues in its own slot, from the end of its last
    // prompt or its own tail.
    for (slot, prompt, response) in [(0, &a, &ra.tokens), (1, &b, &rb.tokens), (2, &c, &rc.tokens)] {
        let context_len = p.len(slot) as u64;
        let next = cat(&[prompt, response, &stream(10 + slot, 12)]);
        let got = p.turn(&next, 10);
        assert_eq!((got.cached, p.slot_of(&next, &got.tokens)), (resume_point(context_len, prompt.len()), slot), "conversation in slot {slot}");
    }
    assert_eq!((p.warm.pool.stats().forks, p.warm.pool.stats().in_place), (1, 3));
    // A's first turn is regenerated: the whole first prompt is shared — in place, from the turn
    // checkpoint at its last token, and the later checkpoints are dropped.
    let again = p.turn(&a, 30);
    assert_eq!((again.cached, p.slot_of(&a, &again.tokens)), (349, 0));
    assert_eq!(again.tokens, ra.tokens);
    assert_eq!(p.kinds(0), vec![(320, Turn), (349, Tail)], "the restore point is the slot's tail");
    // A fourth conversation: every slot holds one, so the least recently used (B's) is the one
    // given up — its prefix is not copied anywhere, the slot is rewound in place.
    let d = prompt_of(&[&sys, &stream(5, 80)]);
    let rd = p.turn(&d, 10);
    assert_eq!((rd.cached, p.slot_of(&d, &rd.tokens)), (192, 1));
    let st = p.warm.pool.stats();
    assert_eq!((st.cold, st.forks, st.in_place), (2, 1, 5));
    p.assert_checkpoints_match_their_history();
}

/// E-9 (fork vs in place): `fork_threshold` is the share of an idle slot's history a prompt has
/// to match to reuse the slot in place.
#[test]
fn e9_fork_threshold_separates_a_deep_rewind_from_a_continuation() {
    for (threshold, forks) in [(0.5f32, true), (0.2, false)] {
        let p = Pair::new(RigOptions { slots: 2, fork_threshold: threshold, ..Default::default() });
        let prompt = prompt_of(&[&stream(1, 140)]);
        let first = p.turn(&prompt, 200);
        assert_eq!(p.len(0), 340);
        // The first prompt again: 141 of 340 tokens are shared (41 %).
        let again = p.turn(&prompt, 20);
        assert_eq!(again.cached, 140);
        assert_eq!(again.tokens, first.tokens[..20]);
        if forks {
            // Below the threshold: a branch in the free slot; the long conversation stays whole.
            assert_eq!((p.warm.pool.stats().forks, p.len(0), p.len(1)), (1, 340, 160));
            assert_eq!(p.at(0), vec![128, 140, 256, 320]);
        } else {
            assert_eq!((p.warm.pool.stats().forks, p.len(0), p.len(1)), (0, 160, 0));
            assert_eq!(p.at(0), vec![128, 140]);
        }
        p.assert_checkpoints_match_their_history();
    }
}

/// E-9 (retention): the two most recent grid positions as tails, the turn checkpoints of the last
/// `turn_keep` turns, an anchor every `anchor_interval` tokens — and each kind restores what it is
/// for.
#[test]
fn e9_tail_turn_and_anchor_checkpoints_are_retained() {
    let p = Pair::new(RigOptions { anchor_interval: 256, turn_keep: 3, ..Default::default() });
    let mut prompt = prompt_of(&[&stream(1, 99)]);
    let first = p.turn(&prompt, 500);
    assert_eq!(p.len(0), 599);
    assert_eq!(p.kinds(0), vec![(64, Turn), (99, Turn), (256, Anchor), (512, Tail), (576, Tail)]);
    // Turn 2 resumes at the tail, which is floor64(prompt end): this turn's checkpoint as well.
    prompt = cat(&[&prompt, &first.tokens, &stream(2, 20)]);
    let second = p.turn(&prompt, 100);
    assert_eq!(second.cached, 576);
    let (one, two) = ([(64, Turn), (99, Turn)], [(576, Turn), (619, Turn)]);
    let (anchors, tails) = ([(256, Anchor), (512, Anchor)], [(640, Tail), (704, Tail)]);
    assert_eq!(p.kinds(0), [&one[..], &anchors, &two, &tails].concat());
    // Turn 3: three turns are kept, so turn 1's checkpoints are still there.
    prompt = cat(&[&prompt, &second.tokens, &stream(3, 20)]);
    let third = p.turn(&prompt, 10);
    assert_eq!(third.cached, 704);
    assert_eq!(p.kinds(0), [&one[..], &anchors, &two, &tails, &[(739, Turn)]].concat());
    // Regenerating turn 3 resumes from the checkpoint at its prompt's last token, a tail from now
    // on in the place of the one at 640. It is the slot's fourth turn: turn 1's checkpoints go.
    assert_eq!(p.turn(&prompt, 10).cached, 739);
    assert_eq!(p.kinds(0), [&anchors[..], &two, &[(704, Tail), (739, Tail)]].concat());
    // Editing turn 2's message resumes from turn 2's checkpoint on the grid; what came after it
    // is dropped.
    let edited = cat(&[&prompt[..610], &stream(4, 15)]);
    assert_eq!(p.turn(&edited, 4).cached, 576);
    assert_eq!(p.kinds(0), vec![(256, Anchor), (512, Anchor), (576, Tail), (624, Turn)]);
    // A deep rewind resumes from an anchor instead of from token 0.
    let rewound = cat(&[&prompt[..300], &stream(5, 30)]);
    assert_eq!(p.turn(&rewound, 4).cached, 256);
    assert_eq!(p.kinds(0), vec![(256, Tail), (320, Tail), (329, Turn)]);
    p.assert_checkpoints_match_their_history();
}

/// E-9 (retention): a pass never crosses more anchors than the staging records hold, so a long
/// prefill keeps every anchor; the plan still covers `[restore point, L − 1)` exactly.
#[test]
fn e9_a_long_prefill_keeps_every_anchor() {
    let p = Pair::new(RigOptions { anchor_interval: 64, max_prefill_rows: 600, ..Default::default() });
    let prompt = prompt_of(&[&stream(1, 899)]);
    let got = p.turn(&prompt, 3);
    assert_eq!(got.cached, 0);
    // Anchors every 64 tokens: passes of 600 rows are cut at every fourth one.
    assert_eq!(p.at(0), (1..=14).map(|i| i * 64).chain([899]).collect::<Vec<Position>>());
    assert_eq!(p.warm.engine.stats().prefill_passes, 4);
    assert_eq!(p.kinds(0)[12..], [(832, Tail), (896, Tail), (899, Turn)]);
    assert!(p.kinds(0)[..12].iter().all(|k| k.1 == Anchor));
    p.assert_checkpoints_match_their_history();
}

/// E-9 (eviction order, budget): the budget holds six checkpoints for three slots. It is never
/// exceeded, the least recently used conversations give up their checkpoints — turn checkpoints
/// first, whole idle slots last — the conversation that just ran always keeps its tail, and every
/// request still generates what an uncached run generates.
#[test]
fn e9_eviction_under_the_budget_never_costs_correctness_or_the_running_tail() {
    let recurrent_bytes = rig().recurrent_bytes;
    let p = Pair::new(RigOptions { slots: 3, checkpoint_budget: 6 * recurrent_bytes, anchor_interval: 128, turn_keep: 4, ..Default::default() });
    assert_eq!(p.warm.pool.stats().checkpoint_capacity, 6);
    let sys = stream(1, 149);
    let mut conversations: Vec<Vec<TokenId>> = (0..4u32).map(|c| prompt_of(&[&sys, &stream(10 + c, 20 + 25 * c as usize)])).collect();
    let mut rng: u64 = 11;
    let mut next = |n: u64| {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (rng >> 33) % n
    };
    for step in 0..18u32 {
        let c = next(4) as usize;
        let prompt = conversations[c].clone();
        let want = p.best_restore_point(&prompt);
        let n = 1 + next(120) as u32;
        let got = p.turn(&prompt, n);
        assert_eq!(got.cached, want, "step {step}: the largest checkpoint any slot offers");
        let slot = p.slot_of(&prompt, &got.tokens);
        let context_len = p.len(slot) as u64;
        assert!(context_len < 64 || p.at(slot).contains(&floor64(context_len)), "step {step}: slot {slot} keeps its tail: {:?}", p.at(slot));
        // The same conversation, immediately: it resumes from that tail or later, in its slot.
        let again = cat(&[&prompt, &got.tokens, &stream(100 + step, 1 + next(20) as usize)]);
        let want = p.best_restore_point(&again);
        assert!((floor64(context_len)..=resume_point(context_len, prompt.len())).contains(&want), "step {step}: {want}");
        let got = p.turn(&again, 1 + next(30) as u32);
        assert_eq!((got.cached, p.slot_of(&again, &got.tokens)), (want, slot), "step {step}");
        conversations[c] = cat(&[&again, &got.tokens, &stream(200 + step, 3)]);
        if conversations[c].len() > 700 {
            conversations[c] = prompt_of(&[&sys, &stream(300 + step, 30)]);
        }
    }
    let st = p.warm.pool.stats();
    assert!(st.checkpoints_evicted > 0 && st.slots_evicted > 0, "{st:?}");
    assert_eq!(p.warm.engine.stats().cached_tokens, st.restored_tokens);
    p.assert_checkpoints_match_their_history();
}

/// E-9 (shared across slots): a prefix one request is still decoding on is shared by forking it;
/// two requests then run side by side from the same cached prefix, each token-identical to its
/// uncached run (E-10 under concurrency).
#[test]
fn e9_the_cache_is_shared_across_slots_while_requests_run() {
    let on = Arc::new(AtomicBool::new(false));
    let flag = on.clone();
    let hold: CallFilter = Box::new(move |c: &KernelCall<'_>| flag.load(Ordering::SeqCst) && matches!(c, KernelCall::EmbedGather(a) if a.ids == 0));
    let r = rig_with(RigOptions { slots: 3, pause_on: Some(hold), ..Default::default() });
    let cold = rig();
    let base = prompt_of(&[&stream(1, 200)]);
    r.run(request(&base, 4, CachePolicy::UseAndStore));
    // A continues the conversation in place and is held in its first decode step …
    let pa = cat(&[&base, &stream(2, 30)]);
    on.store(true, Ordering::SeqCst);
    let ga = r.engine.submit(request(&pa, 70, CachePolicy::UseAndStore)).unwrap();
    r.gate.wait_paused();
    // … while B and C, which share the base with it, arrive.
    let pb = cat(&[&base, &stream(3, 50)]);
    let pc = cat(&[&pa, &stream(4, 10)]);
    let gb = r.engine.submit(request(&pb, 40, CachePolicy::UseAndStore)).unwrap();
    let gc = r.engine.submit(request(&pc, 25, CachePolicy::UseAndStore)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (ea, eb, ec) = (reply(&ga.collect_blocking()), reply(&gb.collect_blocking()), reply(&gc.collect_blocking()));
    // A resumed at the base's last token; B forked the same checkpoint out of A's busy slot; C
    // forked what A's prefill had committed by then (its prompt contains all of A's).
    assert_eq!((ea.cached, eb.cached, ec.cached), (200, 200, 230));
    assert_eq!(r.pool.stats().forks, 2);
    assert_eq!(r.engine.stats().max_active, 3);
    for (prompt, n, got) in [(&pa, 70, &ea), (&pb, 40, &eb), (&pc, 25, &ec)] {
        assert_eq!(got.tokens, reply(&cold.run(request(prompt, n, CachePolicy::Bypass))).tokens);
    }
    // Each of the three is now its own conversation, resumable from its own tail.
    for (prompt, got) in [(&pa, &ea), (&pb, &eb), (&pc, &ec)] {
        let next = cat(&[prompt, &got.tokens, &stream(9, 5)]);
        let context_len = (prompt.len() + got.tokens.len() - 1) as u64;
        let ev = reply(&r.run(request(&next, 6, CachePolicy::UseAndStore)));
        assert_eq!(ev.cached, resume_point(context_len, prompt.len()));
        assert_eq!(ev.tokens, reply(&cold.run(request(&next, 6, CachePolicy::Bypass))).tokens);
    }
}

/// E-10: a generation interrupted after `n` tokens and resumed from its own output emits, in the
/// two parts together, exactly the tokens of the uninterrupted generation — greedy and sampled
/// with a seed, wherever the interruption falls relative to the 64-token grid.
#[test]
fn e10_a_resumed_generation_is_token_identical_to_an_uninterrupted_one() {
    let sampled = SamplingParams { temperature: 0.8, top_p: 0.9, seed: 7, ..SamplingParams::greedy() };
    for sampling in [SamplingParams::greedy(), sampled] {
        let with = |prompt: &[TokenId], n: u32, cache| GenerateRequest { sampling: sampling.clone(), ..request(prompt, n, cache) };
        let prompt = prompt_of(&[&stream(1, 99)]);
        let total = 120u32;
        let uninterrupted = reply(&rig().run(with(&prompt, total, CachePolicy::Bypass))).tokens;
        assert_eq!(uninterrupted.len(), total as usize);
        for cut in [1u32, 28, 29, 30, 64, 93, 119] {
            let r = rig();
            let head = reply(&r.run(with(&prompt, cut, CachePolicy::UseAndStore)));
            assert_eq!(head.tokens, uninterrupted[..cut as usize]);
            let resumed = cat(&[&prompt, &head.tokens]);
            let tail = reply(&r.run(with(&resumed, total - cut, CachePolicy::UseAndStore)));
            // The slot held the prompt and all but the last emitted token.
            assert_eq!(tail.cached, resume_point(prompt.len() as u64 + cut as u64 - 1, prompt.len()), "cut after {cut} tokens");
            assert_eq!(tail.tokens, uninterrupted[cut as usize..], "cut after {cut} tokens");
        }
    }
}

/// E-10 for the cache policies: `use_only` resumes without leaving anything behind, `bypass`
/// neither reads nor writes the cache; both generate what the stored run generated.
#[test]
fn e10_use_only_and_bypass_generate_the_same_tokens() {
    let p = Pair::new(RigOptions { slots: 2, ..Default::default() });
    let prompt = prompt_of(&[&stream(1, 299)]);
    let first = p.turn(&prompt, 12);
    assert_eq!(p.at(0), vec![192, 256, 299]);
    let use_only = p.run(request(&prompt, 12, CachePolicy::UseOnly));
    assert_eq!((use_only.cached, &use_only.tokens), (299, &first.tokens));
    assert_eq!(p.at(0), vec![192, 256, 299], "use_only stored nothing");
    let bypass = p.run(request(&prompt, 12, CachePolicy::Bypass));
    assert_eq!((bypass.cached, &bypass.tokens), (0, &first.tokens));
    assert_eq!((p.len(1), p.at(1)), (311, vec![]), "bypass ran cold in the other slot and stored nothing");
    assert_eq!(p.at(0), vec![192, 256, 299]);
    // The cached conversation is still resumable.
    let next = cat(&[&prompt, &first.tokens, &stream(2, 9)]);
    assert_eq!(p.turn(&next, 5).cached, 299);
}

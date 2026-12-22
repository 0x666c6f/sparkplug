//! One prefix tree over all slots and the RAM tier under it (ADR-006), through the engine on the tiny
//! fixture (SPEC §6.2 seam S1): what a slot gave up is resumed by whichever slot takes the request, at
//! the deepest point anything has, with the tokens and the very state of a run that never stopped.
//!
//! The pool alone is held against an oracle in `sparkplug-core` (`state::oracle`), over many more
//! histories than an engine can run. Here the state is real: what the kernels wrote, and what they read
//! back.
mod common;

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use common::*;
use sparkplug_core::arch::StateGeometry;
use sparkplug_core::backend::KernelCall;
use sparkplug_core::engine::{emitted_tokens, finish_reason, Event, FinishReason, GenerateRequest, RouterConfig};
use sparkplug_core::ids::{floor64, Position, RecipeId, SlotId, TokenId};
use sparkplug_core::testing::CallFilter;
use sparkplug_core::{CachePolicy, HostStatePool, ModelArch, PoolConfig, SamplingParams, StatePool};
use sparkplug_format::MemStore;
use sparkplug_models::arch_from_store;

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

/// Greedy, to its token budget, with the drafter's two drafts a window.
fn request(prompt: &[TokenId], n: u32) -> GenerateRequest {
    GenerateRequest { k: Some(2), ..fixed(prompt, n) }
}

struct Reply {
    tokens: Vec<TokenId>,
    cached: Position,
}

fn reply(ev: &[Event]) -> Reply {
    assert_eq!(finish_reason(ev), Some(FinishReason::Length), "{ev:?}");
    match ev[0] {
        Event::Started { cached_tokens, .. } => Reply { tokens: emitted_tokens(ev), cached: cached_tokens as Position },
        ref e => panic!("{e:?}"),
    }
}

/// Where the next turn of a conversation resumes: the last grid position of what this one left, or its
/// prompt's last token, if that is later.
fn resume_point(prompt: &[TokenId], got: &Reply) -> Position {
    floor64((prompt.len() + got.tokens.len() - 1) as Position).max(prompt.len() as Position - 1)
}

/// The bytes of a RAM tier with room for this many KV strips and GDP states.
fn room(geom: &StateGeometry, strips: u64, states: u64) -> u64 {
    let strip = 64 * geom.kv_layers as u64 * (geom.kv_row_bytes + geom.index_key_bytes) as u64;
    (strips + states * geom.recurrent_bytes.div_ceil(strip)) * (strip + 256)
}

struct Setup {
    slots: u32,
    /// Room in the RAM tier: KV strips and GDP states. No tier without either.
    tier: (u64, u64),
    /// Checkpoints the slots hold together.
    checkpoints: u64,
    /// Where the backend stops at its gate.
    hold: Option<CallFilter>,
}

impl Default for Setup {
    fn default() -> Self {
        Setup { slots: 1, tier: (64, 32), checkpoints: 64, hold: None }
    }
}

/// Gives the pool of `rig`, which holds nothing yet, a RAM tier of `budget` bytes.
fn put_under(rig: &Rig, geom: &StateGeometry, budget: u64) {
    let (mut pool, mut backend) = (rig.pool.inner.lock().unwrap(), rig.backend.clone());
    let stand_in = PoolConfig { slots: 1, capacity_tokens: 64, checkpoint_budget: geom.recurrent_bytes, turn_keep: 1 };
    let slots = std::mem::replace(&mut *pool, HostStatePool::new(*geom, stand_in, &mut backend).unwrap());
    *pool = slots.with_ram_tier(budget, &mut backend).unwrap();
}

/// An engine whose pool has a RAM tier, and one that only ever runs cold.
struct Warm {
    rig: Rig,
    /// Sees the slot records of the programs that ran. It rewrites no draft.
    script: DraftScript,
    slots: u32,
    prefill_rows: Arc<AtomicU64>,
    cold: Rig,
}

impl Warm {
    fn new(s: Setup) -> Warm {
        let store = MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
        let geom = arch_from_store(&store, &RouterConfig::default()).unwrap().state_geometry();
        let (script, prefill_rows, mut hold) = (DraftScript::default(), Arc::new(AtomicU64::new(0)), s.hold);
        let rows = prefill_rows.clone();
        let seen: CallFilter = Box::new(move |c: &KernelCall<'_>| {
            if let KernelCall::EmbedGather(a) = c {
                // K01 over the prompt's ids, into the trunk: a prefill pass.
                if a.ids != 0 && a.streams != 0 {
                    rows.fetch_add(a.rows as u64, Ordering::SeqCst);
                }
            }
            hold.as_mut().is_some_and(|f| f(c))
        });
        let options = RigOptions {
            slots: s.slots,
            checkpoint_budget: s.checkpoints * geom.recurrent_bytes,
            pause_on: Some(seen),
            after: Some(script.hook()),
            ..Default::default()
        };
        let rig = rig_with(options);
        put_under(&rig, &geom, room(&geom, s.tier.0, s.tier.1));
        Warm { rig, script, slots: s.slots, prefill_rows, cold: rig_with(RigOptions::default()) }
    }

    /// What a cold run without drafts emits: the tokens the request has to emit here too.
    fn assert_as_cold(&self, req: &GenerateRequest, got: &Reply) {
        let want = reply(&self.cold.run(GenerateRequest { cache: CachePolicy::Bypass, k: Some(0), ..req.clone() }));
        assert_eq!(got.tokens, want.tokens, "resumed at {} of {} prompt tokens", got.cached, req.prompt.len());
    }

    /// Runs a request. It computes no prompt token before its restore point, and emits what a cold run
    /// emits.
    fn run(&self, req: GenerateRequest) -> Reply {
        let before = self.prefill_rows.load(Ordering::SeqCst);
        let got = reply(&self.rig.run(req.clone()));
        let computed = self.prefill_rows.load(Ordering::SeqCst) - before;
        assert_eq!(computed, req.prompt.len() as Position - 1 - got.cached, "resumed at {}", got.cached);
        self.assert_as_cold(&req, &got);
        got
    }

    fn turn(&self, prompt: &[TokenId], n: u32) -> Reply {
        self.run(request(prompt, n))
    }

    fn tier(&self) -> Vec<Vec<TokenId>> {
        self.rig.pool.inner.lock().unwrap().ram_tier_prefixes()
    }

    /// The deepest point at which this prompt can resume, by comparing its tokens with everything there
    /// is: in a slot, and in the tier.
    fn deepest(&self, prompt: &[TokenId]) -> (Position, Position) {
        let limit = prompt.len() as Position - 1;
        let in_slot = |slot: SlotId| {
            let shared = self.rig.pool.history(slot).iter().zip(prompt).take_while(|(a, b)| a == b).count() as Position;
            self.rig.pool.checkpoints(slot).into_iter().map(|c| c.0).filter(|&at| at <= shared.min(limit)).max().unwrap_or(0)
        };
        let in_tier = self.tier().iter().filter(|p| p.len() as Position <= limit && prompt.starts_with(p)).map(|p| p.len() as Position).max();
        ((0..self.slots).map(in_slot).max().unwrap(), in_tier.unwrap_or(0))
    }

    /// The KV rows and indexer keys of the trunk and of the drafter, and the GDP state, as the last
    /// request left them.
    fn state(&self) -> [Vec<u8>; 5] {
        let (ctl, view) = (self.rig.ctl(&self.script), self.rig.slot_view(&self.script));
        assert_eq!(view.kv_layers, 2, "the trunk's DSA mixer and the drafter's");
        let (trunk, drafter) = (self.rig.kv(&view, 0, ctl.context_len), self.rig.kv(&view, 1, ctl.context_len));
        let ring = self.rig.backend.read_bytes(view.ring + ctl.ring_base as u64 * self.rig.recurrent_bytes, self.rig.recurrent_bytes as usize);
        [trunk.0, trunk.1, drafter.0, drafter.1, ring]
    }
}

/// Two conversations take turns in one slot. Each goes on where it stopped, though the other had the
/// slot in between. Without the tier, every turn starts from nothing.
#[test]
fn a_conversation_that_lost_its_slot_goes_on_where_it_stopped() {
    for tier in [(64, 32), (0, 0)] {
        let w = Warm::new(Setup { tier, ..Default::default() });
        let mut conversations = [prompt_of(&[&stream(1, 90)]), prompt_of(&[&stream(2, 130)])];
        let mut resume = [0; 2];
        for turn in 0..4u32 {
            for (c, prompt) in conversations.iter_mut().enumerate() {
                let got = w.turn(prompt, 10 + 20 * turn + 9 * c as u32);
                assert_eq!(got.cached, if tier.0 > 0 { resume[c] } else { 0 }, "conversation {c}, turn {turn}");
                resume[c] = resume_point(prompt, &got);
                *prompt = cat(&[prompt, &got.tokens, &stream(10 + turn, 8)]);
            }
        }
        let st = w.rig.pool.stats();
        assert_eq!((st.tier.restores, st.cold, st.in_place, st.forks), if tier.0 > 0 { (6, 2, 0, 0) } else { (0, 8, 0, 0) });
        assert_eq!(st.tier.restored_tokens, st.restored_tokens, "no slot had any of it");
        assert_eq!(w.rig.engine.stats().cached_tokens, st.restored_tokens);
    }
}

/// Conversations under one system prompt take turns in a slot, and what they share ends exactly at a checkpoint.
/// A request that drafts does not start there, because the drafter's row before that place was made with the
/// other conversation's token. What the tier has of the request behind it is there all the same.
#[test]
fn where_conversations_part_a_slot_does_not_hide_what_the_tier_has() {
    for shared in [190, 192] {
        let w = Warm::new(Setup::default());
        let sys = stream(1, shared - 1);
        let mut conversations = [2, 3].map(|c| prompt_of(&[&sys, &stream(c, 300)]));
        let mut resume = [0; 2];
        for turn in 0..3u32 {
            for (c, prompt) in conversations.iter_mut().enumerate() {
                let got = w.turn(prompt, 10);
                println!("{shared} shared, turn {turn}, conversation {c}: resumed at {} of {}", got.cached, prompt.len());
                assert!(turn == 0 || got.cached == resume[c], "{shared} shared, conversation {c}, turn {turn}: {} for {}", got.cached, resume[c]);
                resume[c] = resume_point(prompt, &got);
                *prompt = cat(&[prompt, &got.tokens, &stream(10 + turn, 8)]);
            }
        }
    }
}

/// Two requests arrive together and begin alike. One is new and has to read that; the other's conversation is in
/// the tier, so it has nothing to wait for, and the new prompt is read in one pass instead of two.
#[test]
fn a_conversation_the_tier_has_does_not_wait_for_another_prompt_to_be_read() {
    let on = Arc::new(AtomicBool::new(false));
    let w = Warm::new(Setup { slots: 2, hold: Some(armed(&on, prefill_start())), ..Default::default() });
    let sys = stream(1, 500);
    let [known, new] = [2, 3].map(|c| prompt_of(&[&sys, &stream(c, 100)]));
    w.turn(&known, 4);
    for c in [4, 5] {
        w.turn(&prompt_of(&[&stream(c, 300)]), 2);
    }
    assert_eq!((w.deepest(&known), w.deepest(&new)), ((0, 600), (0, 0)), "no slot has any of it");
    let passes = w.rig.engine.stats().prefill_passes;
    // While the engine reads a third prompt, both get into the queue.
    on.store(true, Ordering::SeqCst);
    let requests = [request(&prompt_of(&[&stream(6, 20)]), 1), request(&new, 9), request(&known, 9)];
    let running = start_together(&w.rig, &on, &requests);
    let got: Vec<Reply> = running.into_iter().map(|g| reply(&g.collect_blocking())).collect();
    assert_eq!((got[1].cached, got[2].cached), (0, 600));
    assert_eq!(w.rig.engine.stats().prefill_passes - passes, 2, "the third prompt's and the new one's");
    for (req, got) in requests.iter().zip(&got) {
        w.assert_as_cold(req, got);
    }
}

/// A prompt that comes again after its slot went to another one computes nothing of it: it resumes at
/// its last token, which the first step takes.
#[test]
fn a_prompt_that_comes_again_is_not_computed_again() {
    let w = Warm::new(Setup::default());
    let prompt = prompt_of(&[&stream(1, 204)]);
    let first = w.turn(&prompt, 12);
    w.turn(&prompt_of(&[&stream(2, 40)]), 2);
    let passes = w.rig.engine.stats().prefill_passes;
    let again = w.turn(&prompt, 12);
    assert_eq!((again.cached, &again.tokens), (204, &first.tokens));
    assert_eq!(w.rig.engine.stats().prefill_passes, passes, "no prefill pass");
}

/// Conversations that begin alike share the strips of their beginning, whichever slot computed them, and
/// a new one that begins like them starts there.
#[test]
fn what_conversations_share_is_held_once() {
    let w = Warm::new(Setup::default());
    let sys = stream(1, 199);
    for c in 0..4 {
        w.turn(&prompt_of(&[&sys, &stream(10 + c, 70)]), 4);
    }
    // Another prompt takes the slot from the last of them, so the tier has all four.
    w.turn(&prompt_of(&[&stream(2, 20)]), 2);
    let held = w.tier();
    let whole = |p: &[TokenId]| (1..=p.len().div_ceil(64)).map(|i| p[..(64 * i).min(p.len())].to_vec()).collect::<Vec<_>>();
    let distinct: HashSet<Vec<TokenId>> = held.iter().flat_map(|p| whole(p)).collect();
    let strips = w.rig.pool.stats().tier.strips;
    assert_eq!(strips, distinct.len() as u64);
    // Three strips of 64 tokens lie within the 200 they share; each of the four has two of its own.
    let common = |p: &&Vec<TokenId>| p.len() <= 192 && prompt_of(&[&sys]).starts_with(p);
    assert_eq!((strips, distinct.iter().filter(common).count()), (3 + 4 * 2, 3));
    let fifth = w.turn(&prompt_of(&[&sys, &stream(20, 50)]), 4);
    assert_eq!(fifth.cached, 192);
}

/// What comes back is, byte for byte, the state of a run that never stopped: the KV rows and indexer
/// keys of the trunk and of the drafter, and the GDP state. The first conversation resumes at the end of
/// its prompt, between two grid positions, the second on the grid, inside its answer.
#[test]
fn what_comes_back_is_the_state_of_a_run_that_never_stopped() {
    for (answer, resumes_at) in [(5, 99), (70, 128)] {
        let w = Warm::new(Setup::default());
        let prompt = prompt_of(&[&stream(1, 99)]);
        let first = w.turn(&prompt, answer);
        // Longer than the first conversation, so that nothing of it is left in the slot.
        w.turn(&prompt_of(&[&stream(2, 400)]), 3);
        let next = cat(&[&prompt, &first.tokens, &stream(3, 40)]);
        let got = w.turn(&next, 30);
        assert_eq!((got.cached, w.rig.pool.stats().tier.restores), (resumes_at, 1));
        let never_stopped = Warm::new(Setup { tier: (0, 0), ..Default::default() });
        never_stopped.turn(&next, 30);
        let (got, want) = (w.state(), never_stopped.state());
        for (what, (got, want)) in ["the trunk's rows", "its keys", "the drafter's rows", "its keys", "the GDP state"].iter().zip(got.iter().zip(&want)) {
            assert!(got == want, "{what}, resumed at {resumes_at}");
            assert!(want.iter().any(|&b| b != 0), "{what}");
        }
    }
}

/// A conversation comes back from the tier while another request runs, and into another slot than it had.
/// Neither notices.
#[test]
fn a_conversation_comes_back_while_another_request_runs() {
    let on = Arc::new(AtomicBool::new(false));
    let w = Warm::new(Setup { slots: 2, hold: Some(armed(&on, decode_start())), ..Default::default() });
    let prompts = [1, 2, 3].map(|c| prompt_of(&[&stream(c, 80 + 40 * c as usize)]));
    let first = prompts.each_ref().map(|p| w.turn(p, 30));
    // The third took the slot of the first. It goes on and is held in its first step, while the first
    // comes back: into the slot of the second, the only one free.
    let next = [0, 2].map(|c| request(&cat(&[&prompts[c], &first[c].tokens, &stream(9, 6)]), 40));
    on.store(true, Ordering::SeqCst);
    let third = w.rig.engine.submit(next[1].clone()).unwrap();
    w.rig.gate.wait_paused();
    let back = w.rig.engine.submit(next[0].clone()).unwrap();
    on.store(false, Ordering::SeqCst);
    w.rig.gate.release();
    let got = [reply(&back.collect_blocking()), reply(&third.collect_blocking())];
    let st = w.rig.pool.stats();
    assert_eq!((st.tier.restores, st.in_place, w.rig.engine.stats().max_active), (1, 1, 2));
    for ((c, req), got) in [0, 2].into_iter().zip(&next).zip(&got) {
        assert_eq!(got.cached, resume_point(&prompts[c], &first[c]), "conversation {c}");
        w.assert_as_cold(req, got);
    }
    // Conversation 0 has the slot it came back to, and conversation 1 the tier.
    let history = cat(&[&next[0].prompt, &got[0].tokens[..39]]);
    assert_eq!(w.rig.pool.history(1), history);
    assert!(w.tier().iter().any(|p| prompts[1].starts_with(p)));
}

/// Random conversations that go on, repeat, go back and begin alike, over fewer slots than there are
/// conversations and with less room than they need. Every request resumes at the deepest point that
/// anything has, found here by comparing its tokens with all of it, and emits what a cold run emits:
/// greedy or sampled, with drafts or without.
#[test]
fn random_conversations_resume_at_the_deepest_point_there_is() {
    let (mut from_slot, mut from_tier, mut evicted) = (0, 0, 0);
    for (seed, slots, tier, checkpoints) in [(1u64, 1, (14, 6), 6), (2, 2, (10, 4), 5), (3, 3, (24, 9), 9)] {
        let w = Warm::new(Setup { slots, tier, checkpoints, hold: None });
        let mut state = seed;
        let mut next = |n: u64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % n
        };
        let sys = stream(1, 150);
        let mut conversations: Vec<Vec<TokenId>> = vec![];
        for step in 0..26u32 {
            let fresh = |n: u64| stream(100 + step, n as usize);
            let c = next(conversations.len().max(1) as u64) as usize;
            let mut prompt = match conversations.get(c) {
                Some(known) if conversations.len() >= 5 || next(3) > 0 => match next(6) {
                    // What it was asked before, or an edit of something in it.
                    0 => known.clone(),
                    1 => cat(&[&known[..1 + next(known.len() as u64) as usize], &fresh(1 + next(60))]),
                    _ => cat(&[known, &fresh(1 + next(30))]),
                },
                _ if next(3) > 0 => prompt_of(&[&sys[..100 + next(50) as usize], &fresh(1 + next(90))]),
                _ => prompt_of(&[&fresh(1 + next(200))]),
            };
            prompt.truncate(700);
            let policy = match next(12) {
                0 => CachePolicy::Bypass,
                1 => CachePolicy::UseOnly,
                _ => CachePolicy::UseAndStore,
            };
            let sampling = if next(3) == 0 {
                SamplingParams { temperature: 0.8, top_p: 0.9, seed: next(1 << 20), ..SamplingParams::greedy() }
            } else {
                SamplingParams::greedy()
            };
            let req = GenerateRequest { sampling, cache: policy, k: Some(next(3) as u8), ..request(&prompt, 1 + next(80) as u32) };
            let (slot, tier) = w.deepest(&prompt);
            let got = w.run(req);
            let want = if policy == CachePolicy::Bypass { 0 } else { slot.max(tier) };
            assert_eq!(got.cached, want, "seed {seed}, step {step}: a slot has {slot}, the tier {tier}");
            from_tier += (got.cached > slot) as u32;
            from_slot += (got.cached > 0 && got.cached == slot) as u32;
            let answered = cat(&[&prompt, &got.tokens]);
            match conversations.get_mut(c).filter(|k| prompt.starts_with(&k[..(k.len() / 2).max(1)])) {
                Some(known) => *known = answered,
                None => conversations.push(answered),
            }
            if conversations.len() > 6 {
                conversations.remove(0);
            }
        }
        // What the tier holds in the end resumes too. Without drafts: with them, a request does not start right
        // where the conversation in a slot parts from it.
        for prefix in w.tier() {
            if w.deepest(&cat(&[&prefix, &[17]])).1 == prefix.len() as Position {
                let got = w.run(GenerateRequest { k: Some(0), ..request(&cat(&[&prefix, &[17]]), 3) });
                assert!(got.cached >= prefix.len() as Position);
            }
        }
        evicted += w.rig.pool.stats().tier.evicted;
    }
    assert!(from_slot >= 15 && from_tier >= 12 && evicted >= 10, "{from_slot} from a slot, {from_tier} from the tier, {evicted} evicted");
}

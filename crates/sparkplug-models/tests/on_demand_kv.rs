//! `--on-demand-kv` under a real program at seam S1. API_AND_CLI.md promises that the tokens are the same either way, that
//! a request which finds no memory ends alone, and that idle slots give up their cached prefixes before it does. The
//! pool's own tests (`state/demand_tests.rs` of sparkplug-core) and those of the engine over its toy program write one
//! row a position into one arena; here the hybrid and its drafter write the rows and keys of two layers, in passes, in
//! windows, and ahead of what is committed.
//!
//! The reference backend has no such memory. [`DemandBackend`] lends it the bookkeeping: memory that has not come holds
//! `UNCOMMITTED` in every byte, so whoever reads it gets other numbers, and a wait for the device panics if anybody has
//! written there, as the write would have faulted. The device has chunks of 2 MiB; here one divides a row and a key
//! evenly, so a slot has memory for the positions that the engine asked for and not for a byte more. What a device
//! does about it is in sparkplug-cuda (`tests/vmm_device.rs`).
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use common::bits::*;
use common::Draft::{Natural, Right, Wrong};
use common::*;
use sparkplug_core::arch::{PrefillFp8, WindowLimits};
use sparkplug_core::engine::{Event, Health, HostDraftConfig};
use sparkplug_core::error::EngineError;
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::StatePool;
use sparkplug_format::fixture::wide;

/// The bytes of a chunk: a KV row has 72, an indexer key 20.
const CHUNK: u64 = 4;
/// More positions than any slot has.
const PLENTY: u64 = 1 << 20;

/// The positions that a request has memory for in its last step at the latest: its context, the longest window that the
/// engine makes behind it, and what the passes that draft the next one write.
fn need(prompt: usize, n: u32, longest: u8) -> u64 {
    prompt as u64 + n as u64 + 1 + 2 * longest as u64
}

/// The drafts of the longest window of an engine by default, whatever K a request has.
const LONGEST: u8 = 2;

/// Slots with room for the longest text here: the bookkeeping looks at all of their memory at every wait.
fn small() -> RigOptions {
    RigOptions { max_context: 320, ..Default::default() }
}

/// What a test wants of an engine besides its memory, which is to go through these conversations, and what its MTP
/// drafts come to.
type Setup<'a> = &'a dyn Fn(&[Vec<TokenId>]) -> (RigOptions, &'static [[Draft; 2]]);

/// Two turns of a conversation, with answers of `turn` tokens, over slots that are allocated whole, over plenty of memory
/// on demand, and over no more than the second turn needs in its last step: the same tokens and scores, and the same
/// rows, keys and states in the slot. In the last case a slot gets its memory in the smallest steps, each just before a
/// program writes there.
#[track_caller]
fn same_either_way(what: &str, turn: u32, setup: Setup<'_>) {
    let first = stream(1, 70);
    let k0 = Watched::open(RigOptions { default_k: 0, host: None, ..setup(&[]).0 });
    let said = k0.run(&first, turn).0;
    let next = [&first[..], &said.tokens, &stream(2, 13)].concat();
    let more = k0.run(&next, turn).0;
    let conversations = [[&first[..], &said.tokens].concat(), [&next[..], &more.tokens].concat()];

    let run = |on_demand| {
        let (o, drafts) = setup(&conversations);
        let m = Watched::open(RigOptions { on_demand, ..o });
        let run = |prompt: &[TokenId], truth: &Answer| {
            m.script.set(prompt.len(), &truth.tokens, drafts);
            m.run(prompt, turn)
        };
        let turns = [run(&first, &said), run(&next, &more)];
        assert_eq!(m.rig.engine.stats().out_of_memory, 0, "{what}");
        let info = m.rig.engine.info();
        (turns, m.state_of(0, next.len() - 1), info.max_k.max(info.max_host_k), m.rig.memory.as_ref().map(|m| m.stats()))
    };
    let (turns, state, longest, _) = run(None);
    assert_eq!([&turns[0].0.tokens, &turns[1].0.tokens], [&said.tokens, &more.tokens], "{what}: the text of K = 0");
    assert!(turns[1].1 >= 64, "{what}: the second turn goes on in the slot of the first");
    let enough = need(next.len(), turn, longest);
    for positions in [PLENTY, enough] {
        let at = format!("{what}, memory for {positions} positions");
        let (got, held, _, stats) = run(Some((CHUNK, positions)));
        assert_eq!(got, turns, "{at}");
        assert!(held == state, "{at}: what the slot holds");
        let stats = stats.unwrap();
        assert!(stats.chunks_committed > 0 && stats.chunks_released > 0, "{at}: {stats:?}");
        // There is none to spare: a slot that asks for more than its next step writes is refused, and asks for less.
        assert_eq!(stats.commits_refused > 0, positions == enough, "{at}: {stats:?}");
    }
}

#[test]
fn slots_on_demand_give_the_tokens_and_the_state_of_whole_ones() {
    const MIXED: &[[Draft; 2]] = &[[Right, Right], [Right, Right], [Right, Wrong], [Wrong, Right], [Natural, Natural]];
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let plain = |k: u8| RigOptions { recipe, default_k: k, ..small() };
        same_either_way(&format!("{recipe:?}, K = 0"), 50, &|_| (plain(0), &[]));
        same_either_way(&format!("{recipe:?}, K = 2"), 50, &|_| (plain(2), MIXED));
        // Passes that end anywhere, each with memory for its own rows.
        same_either_way(&format!("{recipe:?}, short passes"), 50, &|_| (RigOptions { max_prefill_rows: 13, ..plain(0) }, &[]));
    }
}

/// Host drafts reach the furthest: a window of eight rows.
#[test]
fn windows_of_host_drafts_find_memory_for_all_their_rows() {
    const WINDOWS: &[(usize, usize)] = &[(7, 7), (7, 7), (7, 3), (0, 0), (7, 0), (4, 4)];
    same_either_way("host drafts", 50, &|conversations| {
        let (host, _) = directed(conversations, proposals(WINDOWS));
        let window = WindowLimits::for_k(7).unwrap();
        (RigOptions { host: Some(host), host_drafts: HostDraftConfig { max_k: 7 }, window, ..small() }, &[])
    });
}

/// The two options that change how a prompt is read and where its rows lie, together.
#[test]
fn a_prompt_read_with_prefill_fp8_is_the_same_on_demand() {
    let model = wide::artifact(&wide::fp8_edge(), RecipeId::W25_INT4_MXFP8, 7).unwrap();
    same_either_way("--prefill-fp8", 6, &|_| (RigOptions { artifact: Some(model.clone()), prefill_fp8: PrefillFp8::all(), ..small() }, &[]));
}

/// Memory for one conversation and a little more, and a stream that decodes when a long prompt comes: that request is
/// told so and ends, and the stream goes on as if it were alone. When the stream has ended, its slot is a cache like
/// any other, and gives its memory to the prompt that found none before.
#[test]
fn a_request_that_finds_no_memory_leaves_the_others_as_they_are() {
    let (short, long) = (scored(&stream(3, 40), 60), scored(&stream(4, 150), 5));
    let alone = |r: &sparkplug_core::engine::GenerateRequest| Watched::open(small()).run(&r.prompt, r.max_new_tokens).0;
    let on = Arc::new(AtomicBool::new(true));
    let m = Watched::open(RigOptions { slots: 2, on_demand: Some((CHUNK, need(150, 5, LONGEST))), pause_on: Some(armed(&on, second_step())), ..small() });
    let mut stream = m.rig.engine.submit(short.clone()).unwrap();
    let mut heard = first_token(&mut stream);
    let starves = m.rig.engine.submit(long.clone()).unwrap();
    on.store(false, Ordering::SeqCst);
    m.rig.gate.release();
    let ev = starves.collect_blocking();
    assert!(matches!(ev.last(), Some(Event::Failed(EngineError::OutOfMemory(_)))), "{ev:?}");
    heard.extend(stream.collect_blocking());
    assert_eq!(answer(&heard), alone(&short), "the stream beside it");
    assert_eq!(m.rig.engine.stats().out_of_memory, 1);

    assert_eq!(m.run(&long.prompt, 5), (alone(&long), 0), "once there is memory");
    assert_eq!((m.rig.pool.stats().kv_slots_reclaimed, m.rig.engine.stats().out_of_memory), (1, 1));
}

/// Two conversations by turns over memory for one of them. Each turn takes the memory of the other's slot, and with it
/// what was cached there: without a RAM tier the text is read again, with one it comes back. The answers are the same
/// as those of an engine that has memory for both.
#[test]
fn a_conversation_that_lost_its_memory_goes_on_with_the_same_answers() {
    let turns = |ram_tier, on_demand| {
        let m = Watched::open(RigOptions { slots: 2, ram_tier, on_demand, ..small() });
        let mut texts = [stream(5, 80), stream(6, 90)];
        let mut answers = vec![];
        for turn in 0..3 {
            for (c, text) in texts.iter_mut().enumerate() {
                let (got, cached) = m.run(text, 20);
                text.extend(got.tokens.iter().copied().chain(stream(10 + turn * 2 + c as u32, 9)));
                answers.push((got, cached > 0));
            }
        }
        (answers, m.rig.pool.stats().kv_slots_reclaimed, m.rig.engine.stats().out_of_memory)
    };
    let positions = need(90 + 2 * 29, 20, LONGEST);
    let (want, _, _) = turns(0, None);
    assert_eq!(want.iter().map(|a| a.1).collect::<Vec<_>>(), [false, false, true, true, true, true]);
    for (tier, resumes) in [(0, false), (64 << 20, true)] {
        let (got, reclaimed, failed) = turns(tier, Some((CHUNK, positions)));
        assert_eq!((reclaimed, failed), (5, 0), "a RAM tier of {tier} bytes");
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(got.0, want.0, "a RAM tier of {tier} bytes, answer {i}");
            assert_eq!(got.1, resumes && i > 1, "a RAM tier of {tier} bytes, answer {i}: from the cache");
        }
    }
}

/// The device takes back none of what the refused growth of a request took: that is no lack of memory that a client could
/// wait for, and the engine stops, as it does if a slot cannot give its memory back when a request has ended.
#[test]
fn a_device_that_keeps_what_a_refused_growth_took_stops_the_engine() {
    let r = rig_with(RigOptions { on_demand: Some((CHUNK, 100)), ..small() });
    r.memory.as_ref().unwrap().refuse_releases(u64::MAX);
    let ev = r.run(scored(&stream(4, 150), 5));
    assert!(matches!(ev.last(), Some(Event::Failed(EngineError::Device(_)))), "{:?}", ev.last());
    assert_eq!((r.engine.stats().out_of_memory, r.engine.health()), (0, Health::Failed));
}

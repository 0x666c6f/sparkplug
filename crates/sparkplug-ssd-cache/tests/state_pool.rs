//! `SsdStatePool` in front of the host pool, on a simulated drive (ADR-008, "How the engine meets
//! it"): what is restored, what is written and when, and what happens when something fails. The
//! driver (`common`) checks every byte.
mod common;

use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use sparkplug_core::arch::{Fp8Class, GridBitmap, PrefillFp8, StateGeometry};
use sparkplug_core::backend::{Backend, Dev, DeviceCaps, SpkSlotView};
use sparkplug_core::engine::RouterConfig;
use sparkplug_core::error::{BackendError, StateError};
use sparkplug_core::ids::{ArchId, Position, RecipeId, SlotId, TokenId};
use sparkplug_core::state::{CachePolicy, CachePriority, CacheRetention, CheckpointKind, HostStatePool, Outcome, PoolStats, SlotLease, StatePool};
use sparkplug_core::telemetry::{LossReason, RestoreSource};

use sparkplug_ssd_cache::key::key_of;
use sparkplug_ssd_cache::pool::{namespace, this_build};
use sparkplug_ssd_cache::sim::{Fault, OpKind, SimFs};
use sparkplug_ssd_cache::{Entry, Key, Kind, Observer, SsdCacheConfig, SsdCacheError, SsdMonitor, SsdPoolStats, SsdPrefixCache, SsdStatePool, Stats};

use common::*;
use CachePolicy::{Bypass, UseAndStore, UseOnly};

// ---- restore -----------------------------------------------------------------------------------

#[test]
fn a_restarted_engine_resumes_the_prompt_and_the_next_turn_where_the_last_one_left_them() {
    let mut e = Engine::new();
    let (prompt, response) = (stream(1, 300), stream(2, 90));
    assert_eq!(e.request(&prompt, &response), 0);
    e.idle();
    // Where the prompt ended, on the grid and before its last token, and where the response did. Not
    // 320, a grid position on the way.
    assert_eq!(e.restore_points(), [256, 299, 384]);

    // The same prompt again: nothing is left to prefill.
    let mut e = e.restart();
    assert_eq!(e.request(&prompt, &response), 299);
    assert_eq!((e.ssd().restores, e.ssd().restored_tokens, e.pool.stats().restored_tokens), (1, 299, 299));
    // And again: from RAM now, although the response has gone on from there.
    let before = e.ssd().store.lookups;
    assert_eq!((e.request(&prompt, &response), e.ssd().store.lookups), (299, before));
    // The slot had it from the drive: there is nothing to write.
    e.idle();
    assert_eq!(e.ssd().store.spilled_checkpoints, 0);

    let mut e = e.restart();
    let next = cat(&[&prompt, &response, &stream(3, 50)]);
    assert_eq!(e.request(&next, &stream(4, 10)), 384);
    // The restored prefix is in the prefix cache in RAM now, like any other: the turn after, and a
    // branch that leaves the conversation right behind the restore point, do not consult the drive.
    let before = e.ssd().store.lookups;
    assert_eq!(e.request(&cat(&[&next[..400], &stream(5, 100)]), &stream(6, 5)), 384);
    assert_eq!(e.request(&cat(&[&next, &stream(4, 10), &stream(7, 20)]), &stream(8, 5)), 384 + 64);
    assert_eq!(e.ssd().store.lookups, before);
}

/// A slot without the drafter's KV rows is saved for the requests that need none. One that drafts does not find it,
/// and what it computes itself is there for all.
#[test]
fn a_request_that_drafts_does_not_restore_a_prefix_without_the_drafters_rows() {
    /// One request of an engine that has only the drive, which then has what the request leaves too.
    fn run(e: Engine, drafts: bool, prompt: &[TokenId], response: &[TokenId]) -> (Engine, Position) {
        let mut e = Engine { drafts, ..e.restart() };
        let resumed = e.request(prompt, response);
        assert_eq!(e.ssd().restores, (resumed > 0) as u64);
        e.idle();
        (e, resumed)
    }
    let (prompt, response) = (stream(1, 300), stream(2, 100));
    let next = cat(&[&prompt, &response, &stream(3, 100)]);
    let mut e = Engine::new();
    for (drafts, prompt, resumes_at) in [
        (false, &prompt, 0),
        (false, &prompt, 299),
        (true, &prompt, 0),
        (true, &prompt, 299),
        (false, &prompt, 299),
        // The next turn is computed without: with drafts it goes on from the turn before.
        (false, &next, 384),
        (false, &next, 499),
        (true, &next, 384),
        (true, &next, 499),
    ] {
        let (next, resumed) = run(e, drafts, prompt, &response);
        assert_eq!(resumed, resumes_at, "drafts: {drafts}, {} tokens", prompt.len());
        e = next;
    }
}

#[test]
fn a_restore_may_be_longer_than_a_prefill_pass() {
    let mut setup = Setup::default();
    setup.pool.capacity_tokens = 16_384;
    let mut e = Engine::with(setup);
    let prompt = stream(1, 9_000);
    e.request(&prompt, &[]);
    e.idle();
    assert_eq!(e.restore_points(), [4_096, 8_192, 8_960, 8_999], "two anchors and the end of the prompt");
    let mut e = e.restart();
    assert_eq!(e.request(&prompt, &stream(2, 3)), 8_999);
}

#[test]
fn a_restore_writes_only_the_rows_beyond_the_prefix_in_ram() {
    let mut e = Engine::new();
    let prompt = stream(1, 1_000);
    e.request(&prompt, &[]);
    e.idle();

    let mut e = e.restart();
    assert_eq!(e.request(&prompt[..130], &[]), 0, "no restore point that early");
    e.device.written.clear();
    // RAM resumes at 129, before the last token of the short prompt and off the grid.
    let r = e.acquire(&prompt, UseAndStore).unwrap();
    assert_eq!(r.restored, 999);
    assert_eq!(e.ssd().restored_tokens, 999 - 129);
    let (g, view) = (e.setup.geometry, e.pool.slot_view(&r.lease));
    for (base, bytes) in [(view.kv_rows[0], g.kv_row_bytes), (view.kv_rows[1], g.kv_row_bytes), (view.index_keys[0], g.index_key_bytes)] {
        let arena = base..base + e.setup.pool.capacity_tokens * bytes as u64;
        let first = e.device.written.iter().map(|w| w.0).filter(|at| arena.contains(at)).min();
        assert_eq!(first, Some(base + 129 * bytes as u64));
    }
    e.finish(r, &stream(2, 3), Outcome::Ok);
}

#[test]
fn a_gain_below_the_minimum_is_not_worth_a_look() {
    let mut e = Engine::new();
    let prompt = stream(1, 129);
    e.request(&prompt, &[]);
    e.idle();
    assert_eq!(e.restore_points(), [128]);
    // At most 127 tokens to gain, then 128: `min_gain`.
    let mut e = e.restart();
    assert_eq!((e.request(&prompt[..128], &[]), e.ssd().store.lookups), (0, 0));
    let mut e = e.restart();
    assert_eq!((e.request(&prompt, &[]), e.ssd().store.lookups), (128, 1));
}

/// The end of the very prompt is worth it, however short the prompt and however much of it is in RAM:
/// it saves the prefill pass.
#[test]
fn the_end_of_a_prompt_is_worth_a_restore_whatever_it_gains() {
    let mut e = Engine::new();
    let (short, long) = (stream(1, 40), stream(2, 300));
    e.request(&short, &[]);
    e.request(&long, &[]);
    e.idle();
    assert_eq!(e.restore_points(), [39, 256, 299]);
    let mut e = e.restart();
    assert_eq!(e.request(&short, &[]), 39);
    // RAM has all but the last 43 tokens of it.
    assert_eq!(e.request(&cat(&[&long[..257], &stream(3, 5)]), &[]), 256);
    let before = e.ssd();
    assert_eq!(e.request(&long, &[]), 299);
    assert_eq!((e.ssd().restores, e.ssd().restored_tokens), (before.restores + 1, before.restored_tokens + 43));
    // One token more or fewer, and it is another prompt, which gains too little.
    let mut e = e.restart();
    assert_eq!(e.request(&cat(&[&long[..257], &stream(3, 5)]), &[]), 256);
    let before = e.ssd().store.lookups;
    assert_eq!(e.request(&long[..299], &[]), 256);
    assert_eq!(e.request(&cat(&[&long, &stream(4, 1)]), &[]), 298);
    assert_eq!(e.ssd().store.lookups, before);
}

/// A slot that held a longer conversation has rows of that where the prompt ends. They are not part
/// of the prompt, and must not get on the drive under its name: the driver compares every byte.
#[test]
fn a_short_strip_holds_no_row_of_what_came_after_the_prompt() {
    let mut e = Engine::new();
    let (prompt, response) = (stream(1, 300), stream(2, 200));
    e.request(&prompt, &response);
    e.idle();
    let strip = e.cache().entries().into_iter().find(|r| (r.kind, r.position) == (Kind::Kv, 299)).unwrap();
    let payload = e.cache().read(Kind::Kv, &strip.key).unwrap();
    let g = e.setup.geometry;
    let (ids, state) = payload.split_at(4 * GRID as usize);
    assert!(ids[43 * 4..].iter().all(|&b| b == 0));
    let rows = GRID as usize * g.kv_row_bytes as usize;
    assert!(state[43 * g.kv_row_bytes as usize..rows].iter().all(|&b| b == 0) && state[..rows].iter().any(|&b| b != 0));
    // A restore of it leaves the slot's own rows past the end alone, and an answer grows over them.
    let mut e = e.restart();
    assert_eq!(e.request(&prompt, &stream(3, 100)), 299);
    e.idle();
}

/// The prompt has two restore points on the drive: at 960, and at 999, off the grid. What a damaged record
/// costs is what hangs from it.
#[test]
fn a_damaged_record_costs_what_hangs_from_it_and_nothing_else() {
    let cases = [
        (Kind::Kv, 64, None),
        (Kind::Kv, 512, None),
        (Kind::Kv, 960, None),
        (Kind::Checkpoint, 960, Some(999)),
        (Kind::Kv, 999, Some(960)),
        (Kind::Checkpoint, 999, Some(960)),
    ];
    for (kind, position, left) in cases {
        // From nothing, and on top of a prefix in RAM. Bytes that are wrong, and bytes that do not come.
        for (in_ram, harm) in [(0, Engine::damage as fn(&mut Engine, &Entry)), (129, Engine::damage), (0, Engine::spoil), (129, Engine::spoil)] {
            let mut e = Engine::new();
            let prompt = stream(1, 1_000);
            e.request(&prompt, &[]);
            e.idle();
            let mut e = e.restart();
            if in_ram > 0 {
                e.request(&prompt[..in_ram as usize + 1], &[]);
            }
            let record = e.cache().entries().into_iter().find(|r| (r.kind, r.position) == (kind, position)).unwrap();
            harm(&mut e, &record);
            let case = format!("{kind:?} at {position}, {in_ram} in RAM");
            // The strips of what RAM has are not read.
            let left = if position <= in_ram - in_ram % GRID { Some(999) } else { left };
            assert_eq!(e.request(&prompt, &stream(2, 3)), left.unwrap_or(in_ram), "{case}");
            let s = e.ssd();
            assert_eq!((s.failed_restores, s.restores), if left.is_none() { (1, 0) } else { (0, 1) }, "{case}");
            assert_eq!(s.store.shortened_restores, (left == Some(960)) as u64, "{case}");
            assert_eq!(s.restored_tokens, left.map_or(0, |at| at - in_ram), "{case}");
            if left == Some(999) {
                continue;
            }
            // What was lost is written again, and the next engine has it.
            e.idle();
            let mut e = e.restart();
            assert_eq!(e.request(&prompt, &[]), 999, "{case}");
        }
    }
}

/// A conversation of four turns whose restore points go bad one after the other, from the last to the first.
/// The strips that lead to a bad one are in the slot when it is found, past the end of what the lease holds
/// then. The request goes on from there and computes over them.
#[test]
fn a_conversation_resumes_from_the_last_turn_that_is_whole() {
    // Strips get into the slot one at a time or several, and with the drafter's rows or without.
    for (staging, drafts) in [(0, true), (64 << 10, true), (0, false)] {
        let mut e = Engine::with(Setup { ssd: SsdCacheConfig { staging_bytes: staging, ..Setup::default().ssd }, ..Setup::default() });
        e.drafts = drafts;
        let mut talk = vec![];
        for turn in 0..4 {
            talk.extend(stream(10 + turn, 200));
            e.request(&talk, &stream(20 + turn, 50));
            talk.extend(stream(20 + turn, 50));
            e.idle();
        }
        let next = cat(&[&talk, &stream(30, 100)]);
        // On the grid before the end of each prompt, that end itself, and the end of the answer if it got further.
        let mut whole = e.restore_points();
        assert_eq!(whole, [192, 199, 448, 449, 640, 699, 704, 896, 949, 960]);
        while let Some(at) = whole.pop() {
            e = e.restart();
            e.drafts = drafts;
            assert_eq!(e.request(&next, &stream(31, 80)), at, "{whole:?} are left");
            // The GDP checkpoint it started from is the next to go, before anything this request computed is saved.
            let name = if drafts { next[..at as usize].to_vec() } else { bare(&next[..at as usize]) };
            let key = key_of(e.cache().root(), &name, GRID as usize);
            let record = e.cache().entries().into_iter().find(|r| (r.kind, r.key) == (Kind::Checkpoint, key)).unwrap();
            e.damage(&record);
        }
        e = e.restart();
        e.drafts = drafts;
        assert_eq!((e.request(&next, &[]), e.ssd().failed_restores), (0, 1));
    }
}

#[test]
fn a_device_error_during_a_restore_leaves_the_lease_of_the_inner_pool() {
    let prompt = stream(1, 1_000);
    let mut e = Engine::new();
    e.request(&prompt, &[]);
    e.idle();
    let mut e = e.restart();
    let (mut failed_at, mut kept) = (0, 0);
    loop {
        e.device.fail_in = Some(failed_at);
        match e.acquire(&prompt, UseAndStore) {
            // The first transfer is the inner pool's: it clears the GDP state of a cold start.
            Err(err) => assert!(failed_at == 0 && matches!(err, StateError::Backend(_)), "transfer {failed_at}: {err}"),
            Ok(r) if e.device.fail_in.is_some() => {
                assert_eq!(r.restored, 999, "nothing failed");
                break;
            }
            Ok(r) => {
                // The last transfer is a copy of the GDP state for later requests. The slot has all it
                // needs by then.
                let last = r.restored > 0;
                assert_eq!((r.restored, e.ssd().failed_restores), if last { (999, 0) } else { (0, 1) }, "transfer {failed_at}");
                kept += last as u64;
                // Past the next grid position: there is something to write.
                e.finish(r, &stream(2, 30), Outcome::Ok);
                assert_eq!((e.unit(), e.ssd().unsaved_slots), (None, 1), "nothing is written after a device error");
            }
        }
        failed_at += 1;
        e = e.restart();
    }
    assert!(failed_at > 10, "{failed_at} transfers");
    assert_eq!(kept, 1);
}

/// The device has no memory for a copy of a prefix that a running request holds. The request that asked is refused, and
/// nothing else has happened: what the slots hold is as sound as before, and is saved.
#[test]
fn a_request_without_memory_does_not_stop_the_saving() {
    let prompt = stream(1, 1_000);
    let next = cat(&[&prompt, &stream(2, 20)]);
    // For 1,600 positions of the 4,096 that the two slots have.
    let g = geometry();
    let position = g.kv_layers as u64 * (g.kv_row_bytes + g.index_key_bytes) as u64;
    let mut e = Engine::with(Setup { memory: Some(1_600 * position), ..Setup::default() });
    let mut runs = e.acquire(&prompt, UseAndStore).unwrap();
    while e.pass(&mut runs).unwrap() {}
    let refused = e.acquire(&next, UseAndStore).err();
    assert!(matches!(refused, Some(StateError::Backend(BackendError::OutOfMemory(_)))), "{refused:?}");
    e.finish(runs, &[], Outcome::Ok);
    e.idle();
    assert_eq!((e.ssd().unsaved_slots, e.restore_points()), (0, vec![960, 999]));
    let mut e = e.restart();
    assert_eq!(e.request(&next, &[]), 999);
}

/// The same request on a device that has the memory and fails a call: the copy may have left anything in its slot, and
/// nothing that this engine holds gets on the drive any more.
#[test]
fn a_device_error_in_a_copy_stops_the_saving() {
    let prompt = stream(1, 1_000);
    let next = cat(&[&prompt, &stream(2, 20)]);
    let mut calls = 0;
    loop {
        let mut e = Engine::with(Setup { memory: Some(1 << 20), ..Setup::default() });
        let mut runs = e.acquire(&prompt, UseAndStore).unwrap();
        while e.pass(&mut runs).unwrap() {}
        e.device.fail_in = Some(calls);
        let failed = e.acquire(&next, UseAndStore).err();
        if failed.is_none() {
            break;
        }
        assert!(matches!(failed, Some(StateError::Backend(BackendError::Device(_)))), "call {calls}: {failed:?}");
        e.finish(runs, &[], Outcome::Ok);
        assert_eq!((e.unit(), e.ssd().unsaved_slots, e.restore_points()), (None, 1, vec![]), "call {calls}");
        calls += 1;
    }
    // Two parts of two layers, the GDP state, and the checkpoint that later requests resume from.
    assert_eq!(calls, 6);
}

#[test]
fn a_restore_goes_on_from_the_drive_while_another_request_holds_its_prefix() {
    // The prefix in RAM belongs to a leased slot: the inner pool forks it, the drive extends it.
    let mut e = Engine::new();
    let prompt = stream(1, 1_000);
    e.request(&prompt, &[]);
    e.idle();
    let mut e = e.restart();
    let mut held = e.acquire(&cat(&[&prompt[..200], &stream(2, 100)]), UseAndStore).unwrap();
    while e.pass(&mut held).unwrap() {}
    let r = e.acquire(&prompt, UseAndStore).unwrap();
    assert_ne!(r.lease.slot, held.lease.slot);
    assert_eq!(r.restored, 999);
    e.finish(r, &stream(3, 3), Outcome::Ok);
    e.finish(held, &stream(4, 70), Outcome::Ok);
    e.idle();
}

// ---- policies ----------------------------------------------------------------------------------

#[test]
fn bypass_neither_looks_up_nor_writes() {
    let mut e = Engine::new();
    let prompt = stream(1, 300);
    e.request(&prompt, &[]);
    e.idle();
    let mut e = e.restart();
    let ops = e.fs.ops();
    assert_eq!(e.run(&prompt, &stream(2, 100), Bypass), 0);
    assert_eq!(e.unit(), None);
    assert_eq!((e.ssd().store.lookups, e.ssd().unsaved_slots, e.fs.ops()), (0, 0, ops));
}

#[test]
fn use_only_restores_and_does_not_write() {
    let mut e = Engine::new();
    let prompt = stream(1, 300);
    e.request(&prompt, &[]);
    e.idle();
    let mut e = e.restart();
    let ops = e.fs.ops();
    assert_eq!(e.run(&prompt, &stream(2, 100), UseOnly), 299);
    assert_eq!(e.ssd().unsaved_slots, 0);
    assert_eq!((e.unit(), e.fs.ops()), (None, ops));
}

#[test]
fn a_faulted_slot_is_never_written() {
    let mut e = Engine::new();
    let prompt = stream(1, 300);
    let r = e.acquire(&prompt, UseAndStore).unwrap();
    e.finish(r, &stream(2, 100), Outcome::Faulted);
    assert_eq!(e.ssd().unsaved_slots, 0, "there is nothing in it to save");
    assert_eq!(e.unit(), None);
    // A cancelled one is: what it committed is state like any other.
    let mut r = e.acquire(&prompt, UseAndStore).unwrap();
    e.pass(&mut r).unwrap();
    e.release(r, Outcome::Cancelled);
    e.idle();
    assert_eq!(e.restore_points(), [256, 299]);
}

/// Nor is a slot that began with a copy of it, whether its request had ended by then or ends later, and well.
#[test]
fn what_was_copied_from_a_faulted_request_is_never_written() {
    let mut setup = Setup::default();
    setup.pool.slots = 4;
    let mut e = Engine::with(setup);
    let doc = stream(1, 300);
    let with = |id: u32| cat(&[&doc, &stream(id, 50)]);
    let mut bad = e.acquire(&with(2), UseAndStore).unwrap();
    while e.pass(&mut bad).unwrap() {}
    assert_eq!(e.request(&with(3), &stream(4, 70)), 256);
    let runs = e.acquire(&with(5), UseAndStore).unwrap();
    assert_eq!((runs.restored, e.ssd().unsaved_slots), (256, 1), "one waits to be written");
    e.finish(bad, &stream(6, 5), Outcome::Faulted);
    e.finish(runs, &stream(7, 70), Outcome::Ok);
    e.idle();
    assert_eq!((e.restore_points(), e.ssd().unsaved_slots), (vec![], 0));
    // Whoever reads the document again starts from the first token, and is written.
    assert_eq!(e.request(&with(3), &stream(4, 70)), 0);
    e.idle();
    assert_eq!(e.restore_points(), [320, 349, 384]);
}

#[test]
fn a_request_that_stores_nothing_does_not_cost_the_slot_its_spill() {
    for policy in [UseOnly, Bypass] {
        let mut setup = Setup::default();
        setup.pool.slots = 1;
        let mut e = Engine::with(setup);
        let (prompt, response) = (stream(1, 300), stream(2, 100));
        e.request(&prompt, &response);
        assert_eq!(e.ssd().unsaved_slots, 1);
        // It takes the slot before the engine is ever idle.
        e.run(&cat(&[&prompt, &response, &stream(3, 200)]), &stream(4, 5), policy);
        e.idle();
        // Bypass starts cold: there is nothing left to write.
        assert_eq!(e.restore_points(), if policy == UseOnly { vec![256, 299, 384] } else { vec![] });
        assert_eq!(e.ssd().unsaved_slots, 0);
    }
}

// ---- spill -------------------------------------------------------------------------------------

#[test]
fn a_spill_writes_only_what_the_drive_does_not_have() {
    let mut e = Engine::new();
    let system = stream(1, 640);
    let (a, b) = (cat(&[&system, &stream(2, 200)]), cat(&[&system, &stream(3, 200)]));
    e.request(&a, &[]);
    e.idle();
    let strips = e.ssd().store.spilled_strips;
    assert_eq!(strips, 832 / GRID + 1, "the last one holds the seven tokens before the prompt's last");
    // The second conversation shares ten KV strips, and leaves a restore point where it branched.
    e.request(&b, &[]);
    e.idle();
    assert_eq!(e.ssd().store.spilled_strips, strips + (832 - 640) / GRID + 1);
    assert_eq!(e.restore_points(), [640, 832, 832, 839, 839]);
    // The next turn brings its own strips, and a repeat brings nothing.
    let next = cat(&[&b, &stream(4, 100)]);
    e.request(&next, &[]);
    e.idle();
    let s = e.ssd().store;
    assert_eq!((s.spilled_strips, s.spilled_checkpoints), (832 / GRID + 1 + 3 + 1 + 1 + 1, 7));
    e.request(&next, &[]);
    e.idle();
    let again = e.ssd().store;
    assert_eq!((again.spilled_strips, again.spilled_checkpoints, again.duplicate_records), (s.spilled_strips, s.spilled_checkpoints, 0));
}

#[test]
fn a_request_for_the_slot_ends_its_spill() {
    let mut e = Engine::new();
    let (prompt, response) = (stream(1, 1_000), stream(2, 100));
    e.request(&prompt, &response);
    // Planned, and a batch of KV strips on its way.
    for _ in 0..3 {
        assert_eq!(e.unit(), Some(Duration::ZERO));
    }
    let next = cat(&[&prompt, &response, &stream(3, 100)]);
    assert_eq!(e.request(&next, &[]), 1_088);
    assert_eq!(e.ssd().aborted_spills, 1);
    assert!(e.cache().flush(WAIT));
    assert_eq!(e.cache().entries(), [], "half a spill is no spill");
    e.idle();
    assert_eq!(e.restore_points(), [960, 999, 1_088, 1_152, 1_199]);
    assert_eq!((e.ssd().aborted_spills, e.ssd().unsaved_slots), (1, 0));
}

#[test]
fn a_spill_goes_on_after_a_request_on_another_slot() {
    let mut e = Engine::new();
    let prompt = stream(1, 1_000);
    e.request(&prompt, &[]);
    for _ in 0..3 {
        assert_eq!(e.unit(), Some(Duration::ZERO));
    }
    e.request(&stream(2, 200), &[]);
    e.idle();
    assert_eq!((e.ssd().aborted_spills, e.ssd().store.txns_aborted), (0, 0));
    assert_eq!(e.restore_points(), [192, 199, 960, 999]);
}

#[test]
fn a_spill_whose_restore_points_were_evicted_meanwhile_starts_over_with_what_is_left() {
    // Eight records for the GDP checkpoints of two slots.
    let mut setup = Setup { anchor_interval: 128, ..Setup::default() };
    setup.pool.checkpoint_budget = 8 * setup.geometry.recurrent_bytes;
    let mut e = Engine::with(setup);
    e.request(&stream(1, 700), &[]);
    let held = |e: &Engine| -> Vec<Position> { e.pool.checkpoints(0).iter().map(|c| c.0).collect() };
    assert_eq!(held(&e), [128, 256, 384, 512, 576, 640, 699]);
    for _ in 0..2 {
        assert_eq!(e.unit(), Some(Duration::ZERO));
    }
    // The other slot needs four records and finds one: three anchors go that the next turn of the first can do without.
    e.request(&stream(2, 300), &[]);
    assert_eq!(held(&e), [512, 576, 640, 699]);
    e.idle();
    assert_eq!((e.ssd().aborted_spills, e.ssd().unsaved_slots), (1, 0));
    let mut at: Vec<Position> =
        e.cache().entries().iter().filter(|r| r.kind == Kind::Checkpoint && e.paths[&r.key].0[0] == 100_000).map(|r| r.position).collect();
    at.sort_unstable();
    assert_eq!(at, [512, 640, 699], "576 was only on the way");
}

#[test]
fn one_unit_of_idle_work_copies_a_batch_of_strips_or_one_checkpoint() {
    let mut setup = Setup { anchor_interval: 256, ..Setup::default() };
    let g = setup.geometry;
    let position = g.kv_layers as u64 * (g.kv_row_bytes + g.index_key_bytes) as u64;
    let strip = GRID * position;
    // Room for three strips and a half.
    setup.ssd.staging_bytes = strip * 7 / 2;
    let mut e = Engine::with(setup);
    e.request(&stream(1, 1_500), &[]);
    let (mut positions, mut checkpoints) = (0, 0);
    loop {
        e.device.read.clear();
        let wait = e.unit();
        let read = &e.device.read;
        match read.iter().map(|r| r.1).sum::<u64>() {
            0 => {}
            n if read.len() == 1 => {
                assert_eq!(n, g.recurrent_bytes);
                checkpoints += 1;
            }
            n => {
                assert!(read.len() == 2 * g.kv_layers as usize && n <= 3 * strip, "{read:?}");
                positions += n / position;
            }
        }
        match wait {
            Some(d) => std::thread::sleep(d),
            None => break,
        }
    }
    assert_eq!((positions, checkpoints), (1_499, 7), "every position once: five anchors and both ends of the prompt");
    e.idle();
}

#[test]
fn a_slot_is_not_written_until_the_engine_has_been_idle_for_a_while() {
    let mut setup = Setup::default();
    setup.ssd.idle_delay = Duration::from_secs(3_600);
    let mut e = Engine::with(setup);
    assert_eq!(e.unit(), None, "nothing to do");
    e.request(&stream(1, 300), &[]);
    e.device.read.clear();
    let wait = e.unit().unwrap();
    assert!(wait > Duration::from_secs(3_000) && wait <= Duration::from_secs(3_600), "{wait:?}");
    assert!(e.device.read.is_empty());

    let mut setup = Setup::default();
    setup.ssd.idle_delay = Duration::from_millis(5);
    let mut e = Engine::with(setup);
    let released = Instant::now();
    e.request(&stream(1, 300), &[]);
    e.idle();
    assert!(released.elapsed() >= Duration::from_millis(5));
    assert_eq!(e.restore_points(), [256, 299]);
}

#[test]
fn saving_keeps_to_its_rate_until_it_is_lifted() {
    let mut setup = Setup::default();
    setup.ssd.write_rate = 1;
    let mut e = Engine::with(setup);
    let monitor = e.pool.monitor().unwrap();
    assert_eq!(e.ssd().write_rate, 1);
    e.request(&stream(1, 300), &[]);
    e.device.read.clear();
    // The first unit goes out whole. At a byte a second the next one is hours away, but the engine looks again
    // soon: the rate may have been lifted.
    while e.device.read.is_empty() {
        assert_eq!(e.unit(), Some(Duration::ZERO));
    }
    e.device.read.clear();
    for _ in 0..3 {
        let wait = e.unit().unwrap();
        assert!(wait > Duration::ZERO && wait <= Duration::from_millis(100), "{wait:?}");
        std::thread::sleep(wait);
    }
    assert!(e.device.read.is_empty() && monitor.has_work());
    // Requests do not wait for it, and neither does what they leave.
    assert_eq!(e.request(&stream(2, 300), &[]), 0);
    assert_eq!((e.unit().is_some(), e.ssd().unsaved_slots), (true, 2));
    monitor.set_write_rate(0);
    e.idle();
    assert_eq!((e.ssd().unsaved_slots, e.ssd().write_rate, monitor.has_work()), (0, 0, false));
    assert_eq!(e.restore_points(), [256, 256, 299, 299]);
}

#[test]
fn a_rate_is_kept_over_many_units() {
    let mut setup = Setup { anchor_interval: 256, ..Setup::default() };
    let rate = 8 << 20;
    setup.ssd.write_rate = rate;
    let mut e = Engine::with(setup);
    e.request(&stream(1, 1_500), &[]);
    let started = Instant::now();
    e.idle();
    let took = started.elapsed();
    // All but the last unit have been waited for.
    let bytes = e.ssd().store.spilled_bytes;
    let unit = e.setup.ssd.chunk_bytes;
    assert!(bytes > 2 * unit, "{bytes}");
    assert!(took >= Duration::from_secs_f64((bytes - unit) as f64 / rate as f64), "{bytes} B in {took:?}");
}

/// Holds the writer thread at the end of a commit, for as long as it is closed. Not forever: an
/// engine waits for its writer when it is dropped, also by a test that fails.
#[derive(Default)]
struct Barrier {
    /// Whether it is closed, and whether the writer stands before it.
    state: Mutex<(bool, bool)>,
    changed: Condvar,
}

impl Barrier {
    fn on(setup: &mut Setup) -> Arc<Barrier> {
        let barrier = Arc::new(Barrier::default());
        setup.ssd.observer = Some(barrier.clone());
        barrier
    }

    fn close(&self) {
        self.state.lock().unwrap().0 = true;
    }

    fn open(&self) {
        self.state.lock().unwrap().0 = false;
        self.changed.notify_all();
    }

    /// Waits until the writer stands before it.
    fn reached(&self) {
        let state = self.state.lock().unwrap();
        let waited = self.changed.wait_timeout_while(state, WAIT, |(_, there)| !*there).unwrap();
        assert!(!waited.1.timed_out(), "the writer commits nothing");
    }
}

impl Observer for Barrier {
    fn committed(&self, _: &[(Kind, Key)]) {
        let mut state = self.state.lock().unwrap();
        state.1 = true;
        self.changed.notify_all();
        let (mut state, _) = self.changed.wait_timeout_while(state, Duration::from_secs(10), |(closed, _)| *closed).unwrap();
        state.1 = false;
    }
}

/// Idle work until only the writer has any left, which stands before the barrier: how much it has
/// done by then does not depend on how fast it is.
fn hand_over(e: &mut Engine, barrier: &Barrier) {
    while e.unit() == Some(Duration::ZERO) {}
    barrier.reached();
    // With the chunks it has given back on the way.
    while e.unit() == Some(Duration::ZERO) {}
    assert!(e.unit() > Some(Duration::ZERO));
}

#[test]
fn a_slot_is_unsaved_until_its_restore_points_are_durable() {
    let mut setup = Setup::default();
    let barrier = Barrier::on(&mut setup);
    let mut e = Engine::with(setup);
    barrier.close();
    e.request(&stream(1, 300), &[]);
    hand_over(&mut e, &barrier);
    let monitor = e.pool.monitor().unwrap();
    for _ in 0..5 {
        assert_eq!((e.unit(), e.ssd().unsaved_slots, monitor.has_work()), (Some(Duration::from_millis(1)), 1, true));
    }
    barrier.open();
    e.idle();
    assert_eq!((e.unit(), e.ssd().unsaved_slots, monitor.has_work()), (None, 0, false));
}

#[test]
fn a_spill_whose_path_was_evicted_before_it_got_there_is_planned_again() {
    let mut setup = Setup::default();
    setup.pool.slots = 3;
    // The next turn drops the restore point of this one from RAM, so its spill does not find it on
    // the drive again, which would have counted as a use.
    setup.pool.turn_keep = 1;
    setup.ssd.chunks = 4;
    // Two paths of a thousand tokens: sixteen KV strips of 12 KiB and two GDP checkpoints of 8 each.
    setup.ssd.budget_bytes = 400 << 10;
    let barrier = Barrier::on(&mut setup);
    let mut e = Engine::with(setup);
    let first = stream(1, 1_000);
    e.request(&first, &[]);
    e.idle();
    // The writer is held up. The next spill needs the room of the first path; the one after it
    // extends that path, which is still there when it is planned.
    barrier.close();
    e.request(&stream(2, 300), &[]);
    hand_over(&mut e, &barrier);
    e.request(&stream(3, 1_000), &[]);
    let next = cat(&[&first, &stream(4, 200)]);
    assert_eq!(e.request(&next, &[]), 999);
    hand_over(&mut e, &barrier);
    barrier.open();
    e.idle();
    // Both restore points of it: the end of the prompt hangs from the grid position before it. If the writer gives up
    // the first one soon enough, the other is not begun.
    let s = e.ssd();
    assert!((1..=2).contains(&s.store.txns_aborted), "{}", s.store.txns_aborted);
    assert_eq!((s.store.txns_refused, s.unsaved_slots), (0, 0));
    assert!(s.store.evicted_checkpoints > 0);
    let mut e = e.restart();
    assert_eq!(e.request(&next, &[]), 1_199);
}

#[test]
fn a_path_that_is_about_to_be_deleted_does_not_count_as_written() {
    let mut setup = Setup::default();
    let barrier = Barrier::on(&mut setup);
    let mut e = Engine::with(setup);
    let prompt = stream(1, 1_000);
    e.request(&prompt, &[]);
    e.idle();
    let mut e = e.restart();
    // The writer is held up while a restore finds the first strip of the path damaged.
    barrier.close();
    e.request(&stream(2, 300), &[]);
    hand_over(&mut e, &barrier);
    let first = e.cache().entries().into_iter().find(|r| (r.kind, r.position) == (Kind::Kv, 64) && e.paths[&r.key].0[0] == 100_000).unwrap();
    e.damage(&first);
    assert_eq!((e.request(&prompt, &[]), e.ssd().failed_restores), (0, 1));
    hand_over(&mut e, &barrier);
    barrier.open();
    e.idle();
    let mut e = e.restart();
    assert_eq!(e.request(&prompt, &[]), 999);
}

/// A prompt end that a restore found damaged serves nobody any more, whether the writer has deleted it
/// or not. The next best restore point does.
#[test]
fn a_damaged_prompt_end_is_passed_over_before_it_is_deleted() {
    let mut setup = Setup::default();
    let barrier = Barrier::on(&mut setup);
    let mut e = Engine::with(setup);
    let prompt = stream(1, 1_000);
    e.request(&prompt, &[]);
    e.idle();
    let mut e = e.restart();
    barrier.close();
    e.request(&stream(2, 300), &[]);
    hand_over(&mut e, &barrier);
    let end = e.cache().entries().into_iter().find(|r| (r.kind, r.position) == (Kind::Kv, 999)).unwrap();
    e.damage(&end);
    assert_eq!((e.request(&prompt, &[]), e.ssd().failed_restores), (960, 0));
    assert_eq!(e.cache().find(&prompt, 0, 999, 1).map(|found| found.position()), Some(960));
    assert!(e.restore_points().contains(&999), "the writer has not come to it");
    barrier.open();
    e.idle();
}

#[test]
fn a_spill_there_is_no_room_for_is_given_up_and_stays_counted() {
    let mut setup = Setup::default();
    setup.ssd.min_free_bytes = 1 << 20;
    let mut e = Engine::with(setup);
    e.fs.set_capacity(1 << 20);
    let prompt = stream(1, 1_000);
    e.request(&prompt, &[]);
    e.idle();
    let (s, monitor) = (e.ssd(), e.pool.monitor().unwrap());
    // Nobody need wait for it: idle time would not help.
    assert_eq!((s.store.txns_refused, s.unsaved_slots, s.store.writes_disabled, monitor.has_work()), (2, 1, false, false));
    // The next turn brings another chance, for all of it.
    e.fs.set_capacity(64 << 20);
    e.request(&cat(&[&prompt, &stream(2, 100)]), &[]);
    assert!(monitor.has_work());
    e.idle();
    assert_eq!((e.restore_points(), e.ssd().unsaved_slots), (vec![960, 999, 1_088, 1_099], 0));
}

/// As long as the drive is full, all that is unsaved is tried again and again. That must not cost a copy of it each time.
#[test]
fn what_the_writer_has_refused_is_not_copied_any_further() {
    // The writer sees that the drive is full when it gets the first chunk. That the budget has room for the conversation
    // and for nothing else, not even the manifest, it sees before that.
    let all_of_it = Engine::new().cache().layout().path_bytes(0, 8_960);
    for (free, budget) in [(1 << 20, 64 << 20), (64 << 20, all_of_it)] {
        let mut setup = Setup { anchor_interval: 1 << 20, ..Setup::default() };
        setup.pool.capacity_tokens = 16_384;
        (setup.ssd.min_free_bytes, setup.ssd.budget_bytes) = (1 << 20, budget);
        let chunk = setup.ssd.chunk_bytes;
        let mut e = Engine::with(setup);
        e.fs.set_capacity(free);
        e.request(&stream(1, 9_000), &[]);
        e.device.read.clear();
        while let Some(wait) = e.unit() {
            std::thread::sleep(wait);
            // A writer that keeps up.
            assert!(e.cache().flush(WAIT));
        }
        let s = e.ssd();
        assert_eq!((s.store.txns_refused, s.unsaved_slots, s.store.writes_disabled), (2, 1, false), "planned twice");
        let copied: u64 = e.device.read.iter().map(|r| r.1).sum();
        assert!(copied > 0 && copied <= 2 * 2 * chunk && all_of_it > 8 * chunk, "{copied} B in chunks of {chunk} B");
    }
}

/// Whoever serves for weeks sees a full drive come and go. What was refused meanwhile is saved without a
/// request to its slot: after a while, or at once if it is asked for because the process ends.
#[test]
fn what_found_no_room_is_tried_again() {
    let full = |retry: Duration| {
        let mut setup = Setup::default();
        setup.ssd.min_free_bytes = 1 << 20;
        let mut e = Engine::with(setup);
        e.fs.set_capacity(1 << 20);
        let monitor = e.pool.monitor().unwrap();
        monitor.retry_every(retry);
        for seed in 1..3 {
            e.request(&stream(seed, 1_000), &[]);
        }
        while e.unit().unwrap() < Duration::from_secs(1) {}
        assert_eq!((e.ssd().unsaved_slots, monitor.has_work()), (2, false));
        (e, monitor)
    };
    let until = |e: &mut Engine, done: &dyn Fn(&SsdPoolStats) -> bool| {
        let started = Instant::now();
        while !done(&e.ssd()) {
            e.unit();
            assert!(started.elapsed() < WAIT, "it is not tried again: {:?}", e.ssd());
        }
        started.elapsed()
    };
    let (mut e, _) = full(Duration::from_millis(50));
    let refused = e.ssd().store.txns_refused;
    let took = until(&mut e, &|s| s.store.txns_refused == refused + 4);
    assert!(took >= Duration::from_millis(50), "both slots twice in {took:?}");
    e.fs.set_capacity(64 << 20);
    until(&mut e, &|s| s.unsaved_slots == 0);
    assert_eq!((e.unit(), e.restore_points()), (None, vec![960, 960, 999, 999]));

    // At the end of the process, with room and without.
    for (capacity, unsaved) in [(64 << 20, 0), (1 << 20, 2)] {
        let (mut e, monitor) = full(Duration::from_secs(3_600));
        assert_eq!(e.unit(), Some(Duration::from_secs(1)), "somebody may ask for it at any time");
        e.fs.set_capacity(capacity);
        monitor.retry_now();
        assert!(monitor.has_work());
        e.idle();
        assert_eq!((e.ssd().unsaved_slots, monitor.has_work(), e.unit()), (unsaved, false, None), "it was the last time");
        monitor.retry_now();
        assert!(!monitor.has_work(), "nobody would come to it");
    }
    // A slot that its next request takes waits for nothing.
    let (mut e, _) = full(Duration::from_secs(3_600));
    e.fs.set_capacity(64 << 20);
    for seed in 1..3 {
        e.request(&stream(seed, 1_000), &[]);
    }
    e.idle();
    assert_eq!(e.ssd().unsaved_slots, 0);
}

#[test]
fn the_engine_never_waits_for_a_writer_that_falls_behind() {
    let mut setup = Setup { anchor_interval: 128, ..Setup::default() };
    let barrier = Barrier::on(&mut setup);
    barrier.close();
    // A chunk is one record: two are in the writer's queue before the first commit returns.
    setup.ssd.chunk_bytes = 0;
    setup.ssd.chunks = 2;
    let mut e = Engine::with(setup);
    e.request(&stream(1, 1_000), &[]);
    let mut waits = 0;
    let started = Instant::now();
    while waits < 20 {
        let unit = Instant::now();
        let wait = e.unit().expect("there is work left");
        assert!(unit.elapsed() < Duration::from_secs(5), "a unit waited for the writer");
        if wait > Duration::ZERO {
            assert!(wait <= Duration::from_millis(1));
            waits += 1;
            std::thread::sleep(wait);
        }
        assert!(started.elapsed() < WAIT);
    }
    // Requests go on meanwhile, on this slot and on the other one.
    e.request(&stream(2, 300), &[]);
    e.request(&cat(&[&stream(1, 1_000), &stream(3, 10)]), &[]);
    barrier.open();
    e.idle();
    assert_eq!(e.ssd().unsaved_slots, 0);
    let mut e = e.restart();
    assert_eq!(e.request(&stream(1, 1_000), &[]), 999);
    assert_eq!(e.request(&stream(2, 300), &[]), 299);
}

// ---- when something fails ----------------------------------------------------------------------

#[test]
fn a_drive_that_fails_a_write_ends_the_spills_and_nothing_else() {
    let mut e = Engine::new();
    let prompt = stream(1, 1_000);
    e.request(&prompt, &[]);
    e.idle();
    let mut e = e.restart();
    e.fs.inject(Fault { kind: OpKind::Write, path_contains: "seg".into(), nth: 0, error: std::io::ErrorKind::Other });
    e.request(&stream(2, 300), &[]);
    e.idle();
    assert!(e.ssd().store.writes_disabled);
    e.request(&stream(3, 300), &[]);
    assert_eq!((e.unit(), e.unit()), (None, None));
    assert_eq!(e.ssd().unsaved_slots, 2, "the one that was lost and the one that was not tried");
    // What is there still serves.
    assert_eq!(e.request(&prompt, &[]), 999);
}

#[test]
fn nothing_is_written_once_the_device_has_failed_a_call() {
    let prompt = stream(1, 600);
    // This one forks the prefix of the first into the other slot, over the KV rows of a third. That
    // one's history stands until the rows are copied: if a copy fails, its rows are not its state.
    let fork = cat(&[&prompt[..500], &stream(2, 500)]);
    let mut transfers = 0;
    for failed in 0.. {
        let mut e = Engine::with(Setup { anchor_interval: 128, ..Setup::default() });
        e.request(&stream(3, 700), &[]);
        e.request(&prompt, &[]);
        assert_eq!(e.ssd().unsaved_slots, 2);
        e.device.fail_in = Some(failed);
        let r = e.acquire(&fork, UseAndStore);
        if e.device.fail_in.take().is_some() {
            assert_eq!((r.unwrap().restored, e.pool.stats().forks), (384, 1));
            break;
        }
        assert!(matches!(r, Err(StateError::Backend(_))));
        assert_eq!((e.unit(), e.cache().entries().len()), (None, 0));
        assert_eq!(e.ssd().unsaved_slots, 2, "they are not on the drive, and the gauge says so");
        transfers += 1;
    }
    assert!(transfers > 4, "{transfers} transfers in a fork");

    // Nor after a failure of its own copies.
    let mut e = Engine::new();
    e.request(&prompt, &[]);
    e.request(&stream(3, 700), &[]);
    e.unit();
    e.device.fail_in = Some(1);
    assert_eq!(e.unit(), None);
    assert!(e.cache().flush(WAIT));
    assert_eq!((e.unit(), e.ssd().aborted_spills, e.ssd().unsaved_slots, e.cache().entries().len()), (None, 1, 2, 0));
}

// ---- opening, and what the operator sees -------------------------------------------------------

/// A device that computes wrong things reports no error. When it is found out, what it saved since it was
/// last known to be right goes, and what it still has in its slots is not saved.
#[test]
fn a_device_that_is_found_out_takes_back_what_it_saved() {
    let mut e = Engine::new();
    let monitor = e.pool.monitor().unwrap();
    let (before, after) = (stream(1, 300), stream(2, 300));
    let longer = cat(&[&before, &stream(3, 100)]);
    e.request(&before, &[]);
    e.idle();
    let mark = monitor.mark().unwrap();
    e.request(&longer, &[]);
    e.request(&after, &[]);
    e.idle();
    assert_eq!(e.restore_points(), [256, 256, 299, 299, 384, 399]);
    e.request(&stream(4, 300), &[]);
    // Three strips and three restore points of the one, five strips and two restore points of the other.
    let gone = monitor.distrust(mark, WAIT).unwrap();
    assert_eq!((gone, e.restore_points()), (3 + 2 + 5 + 2, vec![256, 299]));
    assert_eq!((e.unit(), e.ssd().unsaved_slots), (None, 1), "the slot that is not saved stays so");
    assert!(e.ssd().store.writes_disabled);

    let mut e = e.restart();
    assert_eq!((monitor.mark(), monitor.distrust(mark, WAIT).is_err()), (None, true), "that engine is gone");
    assert_eq!(e.request(&after, &[]), 0);
    assert_eq!(e.request(&longer, &[]), 299);
    e.idle();
    assert_eq!(e.restore_points().len(), 6, "the next process saves again");
}

#[test]
fn a_store_for_slots_of_another_geometry_is_refused() {
    let setup = Setup::default();
    let other = StateGeometry { kv_row_bytes: 80, ..setup.geometry };
    let mut device = Device::new();
    let (cache, _) = SsdPrefixCache::open_on(Arc::new(SimFs::new()), Path::new(DIR), &names(&other), setup.ssd.clone()).unwrap();
    let pool = HostStatePool::new(setup.geometry, setup.pool, &mut device).unwrap();
    assert!(matches!(SsdStatePool::new(pool, cache, &setup.ssd), Err(SsdCacheError::Config(_))));
}

/// What the pool `wrap` makes of `inner` restores of `prompt`, asked twice, and whether it is the pool alone:
/// it has no monitor and no store, and nothing to do while the engine is idle.
fn passes_through<P: StatePool>(g: StateGeometry, wrap: impl FnOnce(HostStatePool) -> SsdStatePool<P>, device: &mut Device) -> (Vec<Position>, bool) {
    let mut pool = wrap(HostStatePool::new(g, Setup::default().pool, device).unwrap());
    let prompt = stream(1, 300);
    let mut restored = vec![];
    for _ in 0..2 {
        let mut lease = pool.acquire(&prompt, UseAndStore, device).unwrap();
        let at = lease.restored_to;
        restored.push(at);
        pool.commit(&mut lease, &prompt[at as usize..], 300);
        pool.release(lease, Outcome::Ok);
        assert_eq!(pool.maintain(device), None);
    }
    (restored, pool.monitor().is_none() && pool.cache().is_none())
}

/// A restore writes its checkpoint into the ring entry after the slot's current one. A dense model that keeps
/// the K and V of its windowed layers in a ring has state, in a ring of one entry. Like an architecture without
/// state it goes on without the SSD prefix cache, and is not refused the start: neither where the pool opens
/// the directory, which it then leaves alone, nor where it is given a store that is open already.
#[test]
fn a_state_ring_of_one_entry_goes_on_without_the_ssd_prefix_cache() {
    let one_entry = StateGeometry { ring_entries: 1, ..geometry() };
    let stateless = StateGeometry { recurrent_bytes: 0, ..geometry() };
    for g in [one_entry, stateless] {
        let mut device = Device::new();
        let (alone, _) =
            passes_through(g, |inner| SsdStatePool::open(inner, Path::new("/nowhere"), &names(&geometry()), Setup::default().ssd).unwrap().0, &mut device);
        assert_eq!(alone[0], 0, "{g:?}");

        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("cache");
        let mut report = None;
        let open = |inner| {
            let (pool, r) = SsdStatePool::open(inner, &dir, &names(&g), Setup::default().ssd).unwrap();
            report = Some(r.is_none());
            pool
        };
        assert_eq!(passes_through(g, open, &mut device), (alone.clone(), true), "{g:?}");
        assert!(report == Some(true) && !dir.exists(), "{g:?}");

        let setup = Setup::default();
        let (cache, _) = SsdPrefixCache::open_on(Arc::new(SimFs::new()), Path::new(DIR), &names(&g), setup.ssd.clone()).unwrap();
        let given = |inner| SsdStatePool::new(inner, cache, &setup.ssd).unwrap();
        assert_eq!(passes_through(g, given, &mut device), (alone, true), "{g:?}");
    }
}

#[test]
fn an_architecture_without_gdp_state_leaves_the_directory_alone() {
    let g = StateGeometry { recurrent_bytes: 0, ..geometry() };
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("cache");
    let mut device = Device::new();
    let inner = HostStatePool::new(g, Setup::default().pool, &mut device).unwrap();
    let (mut pool, report) = SsdStatePool::open(inner, &dir, &names(&g), Setup::default().ssd).unwrap();
    let prompt = stream(1, 300);
    for restored in [0, 299] {
        let mut lease = pool.acquire(&prompt, UseAndStore, &mut device).unwrap();
        assert_eq!(lease.restored_to, restored);
        pool.commit(&mut lease, &prompt[restored as usize..], 300);
        pool.release(lease, Outcome::Ok);
        assert_eq!(pool.maintain(&mut device), None);
    }
    assert!(report.is_none() && pool.monitor().is_none() && pool.cache().is_none() && !dir.exists());
}

/// The pool behind the SSD prefix cache may keep work for idle time too. It is asked in every call,
/// and the engine waits no longer than either of the two allows.
#[test]
fn idle_work_of_the_inner_pool_is_not_forgotten() {
    const HOUR: Duration = Duration::from_secs(3_600);
    /// Has two units of idle work, and says how long the engine may wait after each.
    struct Busy(HostStatePool, Vec<Duration>);
    impl Busy {
        fn new(g: StateGeometry, device: &mut Device) -> Busy {
            Busy(HostStatePool::new(g, Setup::default().pool, device).unwrap(), vec![3 * HOUR, HOUR])
        }
    }
    impl StatePool for Busy {
        fn maintain(&mut self, _: &mut dyn Backend) -> Option<Duration> {
            self.1.pop()
        }
        // All else is up to the host pool.
        fn geometry(&self) -> &StateGeometry {
            self.0.geometry()
        }
        fn acquire_for(&mut self, prompt: &[TokenId], policy: CachePolicy, drafts: bool, sink: &mut dyn Backend) -> Result<SlotLease, StateError> {
            self.0.acquire_for(prompt, policy, drafts, sink)
        }
        fn commit(&mut self, lease: &mut SlotLease, tokens: &[TokenId], upto: Position) {
            self.0.commit(lease, tokens, upto)
        }
        fn prefill_pass_rows(&self, lease: &SlotLease, start: Position, max_rows: u32) -> u32 {
            self.0.prefill_pass_rows(lease, start, max_rows)
        }
        fn wanted_checkpoints(&self, lease: &SlotLease, start: Position, len: u32) -> GridBitmap {
            self.0.wanted_checkpoints(lease, start, len)
        }
        fn store_checkpoint(
            &mut self,
            lease: &mut SlotLease,
            at: Position,
            kind: CheckpointKind,
            ring_entry: u8,
            sink: &mut dyn Backend,
        ) -> Result<(), StateError> {
            self.0.store_checkpoint(lease, at, kind, ring_entry, sink)
        }
        fn checkpoint_staging(&self) -> Dev {
            self.0.checkpoint_staging()
        }
        fn absorb_checkpoints_at(&mut self, lease: &mut SlotLease, record: usize, positions: &[Position], sink: &mut dyn Backend) -> Result<(), StateError> {
            self.0.absorb_checkpoints_at(lease, record, positions, sink)
        }
        fn release(&mut self, lease: SlotLease, outcome: Outcome) {
            self.0.release(lease, outcome)
        }
        fn slot_view(&self, lease: &SlotLease) -> SpkSlotView {
            self.0.slot_view(lease)
        }
        fn stats(&self) -> PoolStats {
            self.0.stats()
        }
        fn history(&self, slot: SlotId) -> Vec<TokenId> {
            self.0.history(slot)
        }
        fn drafted(&self, slot: SlotId) -> Position {
            self.0.drafted(slot)
        }
        fn checkpoints(&self, slot: SlotId) -> Vec<(Position, CheckpointKind, Dev)> {
            self.0.checkpoints(slot)
        }
    }
    let mut device = Device::new();

    // An architecture without GDP state: there is no other work.
    let g = StateGeometry { recurrent_bytes: 0, ..geometry() };
    let inner = Busy::new(g, &mut device);
    let (mut pool, _) = SsdStatePool::open(inner, Path::new("/nowhere"), &names(&g), Setup::default().ssd).unwrap();
    assert_eq!([(); 3].map(|_| pool.maintain(&mut device)), [Some(HOUR), Some(3 * HOUR), None]);

    // Here there is, two hours from now: a slot to save.
    let mut setup = Setup::default();
    setup.ssd.idle_delay = 2 * HOUR;
    let (cache, _) = SsdPrefixCache::open_on(Arc::new(SimFs::new()), Path::new(DIR), &names(&geometry()), setup.ssd.clone()).unwrap();
    let mut pool = SsdStatePool::new(Busy::new(geometry(), &mut device), cache, &setup.ssd).unwrap();
    let prompt = stream(1, 300);
    let mut lease = pool.acquire(&prompt, UseAndStore, &mut device).unwrap();
    pool.commit(&mut lease, &prompt, 300);
    pool.release(lease, Outcome::Ok);
    let waits = [(); 3].map(|_| pool.maintain(&mut device).unwrap());
    assert_eq!(waits[0], HOUR);
    assert!(waits[1..].iter().all(|w| (HOUR..=2 * HOUR).contains(w)), "{waits:?}");
}

#[test]
fn a_directory_that_cannot_be_opened_is_an_error() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("notes.txt"), "mine").unwrap();
    let inner = HostStatePool::new(geometry(), Setup::default().pool, &mut Device::new()).unwrap();
    let opened = SsdStatePool::open(inner, tmp.path(), &names(&geometry()), Setup::default().ssd);
    assert!(matches!(opened, Err(SsdCacheError::NotACacheDir(_))));
    assert_eq!(std::fs::read_to_string(tmp.path().join("notes.txt")).unwrap(), "mine");
}

#[test]
fn a_build_is_named_by_the_bytes_of_its_executable() {
    let exe = std::fs::read(std::env::current_exe().unwrap()).unwrap();
    assert_eq!(this_build().unwrap(), blake3::hash(&exe).to_hex().to_string());
}

#[test]
fn everything_the_state_depends_on_names_the_namespace() {
    let g = geometry();
    let router = RouterConfig::default();
    let caps = Device::new().caps().clone();
    let of = |uuid, arch, recipe, g: &StateGeometry, caps: &DeviceCaps, build, router: &RouterConfig| {
        namespace(uuid, arch, recipe, g, caps, build, router, PrefillFp8::NONE).unwrap().key()
    };
    let (arch, recipe) = (ArchId::TINY_FIXTURE, RecipeId::W25_INT4_MXFP8);
    let base = of([7; 16], arch, recipe, &g, &caps, "0.1.0+abc", &router);
    assert_eq!(of([7; 16], arch, recipe, &g, &caps, "0.1.0+abc", &router), base);
    let other_caps = DeviceCaps { name: "another device".into(), ..caps.clone() };
    let others = [
        of([8; 16], arch, recipe, &g, &caps, "0.1.0+abc", &router),
        of([7; 16], ArchId::NEMOCHONK_NANO, recipe, &g, &caps, "0.1.0+abc", &router),
        of([7; 16], arch, RecipeId::MXFP4, &g, &caps, "0.1.0+abc", &router),
        of([7; 16], arch, recipe, &StateGeometry { kv_layers: 3, ..g }, &caps, "0.1.0+abc", &router),
        of([7; 16], arch, recipe, &g, &other_caps, "0.1.0+abc", &router),
        of([7; 16], arch, recipe, &g, &caps, "0.1.0+def", &router),
        of([7; 16], arch, recipe, &g, &caps, "0.1.0+abc", &RouterConfig { min_k: 5, ..router.clone() }),
        of([7; 16], arch, recipe, &g, &caps, "0.1.0+abc", &RouterConfig { cum_mass: 0.91, ..router.clone() }),
        of([7; 16], arch, recipe, &g, &caps, "0.1.0+abc", &RouterConfig { unpruned_blocks: vec![], ..router.clone() }),
        of([7; 16], arch, recipe, &g, &caps, "0.1.0+abc", &RouterConfig { pruning: false, ..router.clone() }),
    ];
    // `--prefill-fp8` computes the state of a prompt with another arithmetic, each set of classes its own.
    let fp8 = [PrefillFp8::all(), PrefillFp8::copy_free(), PrefillFp8::of(&[Fp8Class::GdpWqkvGate])]
        .map(|classes| namespace([7; 16], arch, recipe, &g, &caps, "0.1.0+abc", &router, classes).unwrap().key());
    let distinct: std::collections::HashSet<Key> = others.into_iter().chain(fp8).chain([base]).collect();
    assert_eq!(distinct.len(), 14);
}

#[test]
fn the_monitor_reads_a_running_pool_and_does_not_keep_the_store_open() {
    let mut e = Engine::new();
    let monitor: SsdMonitor = e.pool.monitor().unwrap();
    let read = |m: &SsdMonitor| {
        let m = m.clone();
        std::thread::spawn(move || m.stats()).join().unwrap()
    };
    e.request(&stream(1, 300), &[]);
    assert_eq!(read(&monitor).unwrap().unsaved_slots, 1);
    e.idle();
    let s = read(&monitor).unwrap();
    assert_eq!((s.unsaved_slots, s.restores, s.store.live_checkpoints, s.store.budget_bytes), (0, 0, 2, 64 << 20));
    // The next engine opens the same namespace, which one store at a time may hold.
    let e = e.restart();
    assert_eq!(read(&monitor), None);
    drop(e);
}

/// Dashboards and alerts depend on these names.
#[test]
fn every_counter_has_its_series() {
    let store = Stats {
        budget_bytes: 1,
        live_bytes: 2,
        live_strips: 3,
        live_checkpoints: 4,
        dead_bytes: 5,
        foreign_bytes: 6,
        segments: 7,
        manifest_bytes: 8,
        manifest_generation: 9,
        writes_disabled: true,
        lookups: 15,
        lookup_hits: 16,
        restores: 17,
        shortened_restores: 36,
        restore_failures: 18,
        restored_strips: 19,
        restored_bytes: 20,
        spilled_strips: 21,
        spilled_checkpoints: 22,
        spilled_bytes: 23,
        txns_committed: 24,
        txns_aborted: 25,
        txns_refused: 26,
        duplicate_records: 27,
        evicted_checkpoints: 28,
        evicted_strips: 29,
        evicted_bytes: 30,
        corrupt_records: 31,
        read_errors: 37,
        write_errors: 32,
        manifest_rewrites: 33,
        stale_namespaces_removed: 34,
    };
    let stats = SsdPoolStats { unsaved_slots: 10, restores: 11, restored_tokens: 12, failed_restores: 13, aborted_spills: 14, write_rate: 35, store };
    let mut page = String::new();
    stats.render_prometheus(&mut page);
    let gauges = [
        "budget_bytes 1",
        "live_bytes 2",
        "live_strips 3",
        "live_checkpoints 4",
        "dead_bytes 5",
        "foreign_bytes 6",
        "segments 7",
        "manifest_bytes 8",
        "manifest_generation 9",
        "unsaved_slots 10",
        "write_rate_limit_bytes 35",
        "writes_disabled 1",
    ];
    let counters = [
        "restores_total 11",
        "restored_tokens_total 12",
        "failed_restores_total 13",
        "aborted_spills_total 14",
        "lookups_total 15",
        "lookup_hits_total 16",
        "reads_total 17",
        "shortened_reads_total 36",
        "failed_reads_total 18",
        "restored_strips_total 19",
        "restored_bytes_total 20",
        "spilled_strips_total 21",
        "spilled_checkpoints_total 22",
        "spilled_bytes_total 23",
        "txns_committed_total 24",
        "txns_aborted_total 25",
        "txns_refused_total 26",
        "duplicate_records_total 27",
        "evicted_checkpoints_total 28",
        "evicted_strips_total 29",
        "evicted_bytes_total 30",
        "corrupt_records_total 31",
        "read_errors_total 37",
        "write_errors_total 32",
        "manifest_rewrites_total 33",
        "stale_namespaces_removed_total 34",
    ];
    let lines: Vec<&str> = page.lines().collect();
    assert_eq!(lines.len(), 3 * (gauges.len() + counters.len()));
    let samples = gauges.iter().map(|s| (s, "gauge")).chain(counters.iter().map(|s| (s, "counter")));
    for (l, (sample, kind)) in lines.chunks(3).zip(samples) {
        let name = sample.split(' ').next().unwrap();
        assert!(l[0].starts_with(&format!("# HELP sparkplug_ssd_prefix_cache_{name} ")) && l[0].ends_with('.'), "{}", l[0]);
        assert_eq!((l[1], l[2]), (&*format!("# TYPE sparkplug_ssd_prefix_cache_{name} {kind}"), &*format!("sparkplug_ssd_prefix_cache_{sample}")));
    }
}

// ---- why a prompt is read ----------------------------------------------------------------------

/// What the lease of a request says of the tokens it reads, by reason, and the first position nobody had.
fn why(e: &mut Engine, prompt: &[TokenId]) -> (u64, Vec<(&'static str, u32)>) {
    let r = e.acquire(prompt, UseAndStore).unwrap();
    let loss = r.lease.known.and_then(|k| k.loss(r.restored, r.prompt_len)).expect("something is read");
    e.finish(r, &[], Outcome::Ok);
    (loss.at, LossReason::ALL.into_iter().map(|r| (r.name(), loss.tokens[r as usize])).filter(|(_, n)| *n > 0).collect())
}

/// With nothing in RAM, all that is known of a prompt is what the drive has, in strips of 64 tokens.
#[test]
fn a_prompt_that_the_drive_has_in_part_says_so() {
    let mut e = Engine::new();
    let prompt = stream(1, 1_000);
    assert_eq!(why(&mut e, &prompt), (0, vec![("never_seen", 999)]));
    e.idle();
    assert_eq!(e.restore_points(), [960, 999]);

    // It resumes at the 999 and goes on: all the rest is new.
    let mut e = e.restart();
    assert_eq!(why(&mut e, &cat(&[&prompt, &stream(2, 201)])), (999, vec![("never_seen", 201)]));
    // Ten strips are the same, and 60 tokens of the next. No restore point is that early.
    let mut e = e.restart();
    assert_eq!(why(&mut e, &cat(&[&prompt[..700], &stream(3, 300)])), (640, vec![("no_checkpoint", 640), ("differs", 359)]));
    // The slot has all of that but its last token, which no step has taken in: the drive is not asked for ten more.
    assert_eq!(why(&mut e, &cat(&[&prompt[..700], &stream(3, 300), &stream(4, 10)])), (999, vec![("never_seen", 10)]));
}

/// The drive has room for one conversation, and the only slot for one too.
#[test]
fn a_prompt_that_the_drive_gave_up_says_so() {
    let mut setup = Setup::default();
    setup.pool.slots = 1;
    // Sixteen KV strips of 12 KiB and two GDP checkpoints of 8 each, and not twice that.
    setup.ssd.budget_bytes = 400 << 10;
    let mut e = Engine::with(setup);
    let [first, second] = [1, 2].map(|id| stream(id, 1_000));
    for prompt in [&first, &second] {
        assert_eq!(why(&mut e, prompt), (0, vec![("never_seen", 999)]));
        e.idle();
    }
    assert!(e.ssd().store.evicted_checkpoints > 0);
    // The slot had 999 tokens, 39 more than the whole strips of the drive, which had those for longer.
    let r = why(&mut e, &cat(&[&first, &stream(3, 101)]));
    assert_eq!(r, (0, vec![("evicted_slot", 39), ("evicted_ssd", 960), ("never_seen", 101)]));
}

/// The hints decide which slot goes, with a drive behind them too. Before anything is written there, the slot is the place
/// that gave the text up. After that nothing is lost: the drive has it.
#[test]
fn a_text_that_made_way_for_a_kept_one_was_lost_from_its_slot_or_not_at_all() {
    let mut e = Engine::new();
    let [main, a, b] = [1, 2, 3].map(|id| stream(id, 1_000));
    let r = e.acquire(&main, UseAndStore).unwrap();
    e.pool.retain(&r.lease, &CacheRetention { priority: CachePriority::High, ..CacheRetention::default() });
    e.finish(r, &[], Outcome::Ok);
    // Two slots: the second text goes for the third, although the first was used longer ago.
    for prompt in [&a, &b] {
        assert_eq!(why(&mut e, prompt), (0, vec![("never_seen", 999)]));
    }
    assert_eq!(why(&mut e, &a), (0, vec![("evicted_slot", 999)]));
    // Now the drive takes what the slots have, and the third text comes once more: it went before that.
    e.idle();
    assert_eq!(why(&mut e, &b), (0, vec![("evicted_slot", 999)]));
    let r = e.acquire(&a, UseAndStore).unwrap();
    assert_eq!((r.lease.from, r.restored, r.lease.known.and_then(|k| k.loss(r.restored, r.prompt_len))), (RestoreSource::Ssd, 999, None));
}

/// The slots of a shared pool have the same array bases, and only their page tables tell the rows apart (ADR-017). The
/// copies of this cache go by position alone. An architecture that it has no use for passes through, as ever.
#[test]
fn a_pool_of_shared_pages_is_refused_before_the_directory_is_opened() {
    use sparkplug_core::state::KvPoolConfig;
    let setup = Setup::default();
    let shared = |g| HostStatePool::shared(g, setup.pool, KvPoolConfig::of(16_384), &mut Device::new()).unwrap();
    let ns = names(&setup.geometry);
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("cache");
    let stateless = StateGeometry { recurrent_bytes: 0, ..setup.geometry };
    assert!(SsdStatePool::open(shared(stateless), &dir, &ns, setup.ssd.clone()).unwrap().0.cache().is_none());
    let opened = SsdStatePool::open(shared(setup.geometry), &dir, &ns, setup.ssd.clone());
    assert!(matches!(opened, Err(SsdCacheError::Config(_))));
    assert!(!dir.exists());
    let (cache, _) = SsdPrefixCache::open_on(Arc::new(SimFs::new()), Path::new(DIR), &ns, setup.ssd.clone()).unwrap();
    assert!(matches!(SsdStatePool::new(shared(setup.geometry), cache, &setup.ssd), Err(SsdCacheError::Config(_))));
}

/// A wrapper may have tables and no pages in its statistics. Nothing is read from its slots by position, nor written.
#[test]
fn rows_behind_a_page_table_are_neither_saved_nor_restored() {
    use sparkplug_core::testing::{PageOrder, PageTabledPool};
    let setup = Setup::default();
    let prompt = stream(1, 193);
    for restore in [true, false] {
        let fs = SimFs::new();
        if restore {
            let mut first = Engine::on(fs.clone(), setup.clone());
            first.request(&prompt, &[42]);
            first.idle();
            assert!(first.restore_points().contains(&192));
        }
        let mut d = Device::new();
        let (cache, _) = SsdPrefixCache::open_on(Arc::new(fs), Path::new(DIR), &names(&setup.geometry), setup.ssd.clone()).unwrap();
        let inner = HostStatePool::new(setup.geometry, setup.pool, &mut d).unwrap();
        let tabled = PageTabledPool::new(Box::new(inner), setup.pool.capacity_tokens, PageOrder::Shuffled(17), &mut d).unwrap();
        assert_eq!(tabled.stats().pages.total, 0);
        let mut pool = SsdStatePool::new(tabled, cache, &setup.ssd).unwrap();
        let mut lease = pool.acquire(&prompt, UseAndStore, &mut d).unwrap();
        let view = pool.slot_view(&lease);
        assert_ne!(view.page_table, 0);
        assert_eq!(lease.restored_to, 0);
        assert!(d.peek(view.kv_rows[0], 192 * 72).iter().all(|&b| b == 0));
        pool.commit(&mut lease, &prompt[..192], 192);
        pool.store_checkpoint(&mut lease, 192, CheckpointKind::Turn, 0, &mut d).unwrap();
        pool.release(lease, Outcome::Ok);
        while let Some(wait) = pool.maintain(&mut d) {
            std::thread::sleep(wait);
        }
        assert!(d.read.is_empty());
        if !restore {
            assert!(pool.cache().unwrap().entries().is_empty());
        }
    }
}

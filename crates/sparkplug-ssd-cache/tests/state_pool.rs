//! `SsdStatePool` in front of the host pool, on a simulated drive (ADR-008, "How the engine meets
//! it"): what is restored, what is written and when, and what happens when something fails. The
//! driver (`common`) checks every byte.
mod common;

use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use sparkplug_core::arch::StateGeometry;
use sparkplug_core::backend::{Backend, DeviceCaps};
use sparkplug_core::engine::RouterConfig;
use sparkplug_core::error::StateError;
use sparkplug_core::ids::{ArchId, Position, RecipeId};
use sparkplug_core::state::{CachePolicy, HostStatePool, Outcome, StatePool};

use sparkplug_ssd_cache::pool::{namespace, this_build};
use sparkplug_ssd_cache::sim::{Fault, OpKind, SimFs};
use sparkplug_ssd_cache::{Key, Kind, Observer, SsdCacheError, SsdMonitor, SsdPrefixCache, SsdStatePool};

use common::*;
use CachePolicy::{Bypass, UseAndStore, UseOnly};

// ---- restore -----------------------------------------------------------------------------------

#[test]
fn a_restarted_engine_resumes_the_prompt_and_the_next_turn_where_the_last_one_left_them() {
    let mut e = Engine::new();
    let (prompt, response) = (stream(1, 300), stream(2, 90));
    assert_eq!(e.request(&prompt, &response), 0);
    e.idle();
    // Where the prompt ended and where the response did. Not 320, a grid position on the way.
    assert_eq!(e.restore_points(), [256, 384]);

    let mut e = e.restart();
    assert_eq!(e.request(&prompt, &response), 256);
    assert_eq!((e.ssd().restores, e.ssd().restored_tokens, e.pool.stats().restored_tokens), (1, 256, 256));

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

#[test]
fn a_restore_may_be_longer_than_a_prefill_pass() {
    let mut setup = Setup::default();
    setup.pool.capacity_tokens = 16_384;
    let mut e = Engine::with(setup);
    let prompt = stream(1, 9_000);
    e.request(&prompt, &[]);
    e.idle();
    assert_eq!(e.restore_points(), [4_096, 8_192, 8_960], "two anchors and the end of the prompt");
    let mut e = e.restart();
    assert_eq!(e.request(&prompt, &stream(2, 3)), 8_960);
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
    assert_eq!(r.restored, 960);
    assert_eq!(e.ssd().restored_tokens, 960 - 129);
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

#[test]
fn a_damaged_record_costs_the_restore_and_nothing_else() {
    for (kind, position) in [(Kind::Kv, 64), (Kind::Kv, 512), (Kind::Kv, 960), (Kind::Checkpoint, 960)] {
        // From nothing, and on top of a prefix in RAM.
        for in_ram in [0, 129] {
            let mut e = Engine::new();
            let prompt = stream(1, 1_000);
            e.request(&prompt, &[]);
            e.idle();
            let mut e = e.restart();
            if in_ram > 0 {
                e.request(&prompt[..in_ram as usize + 1], &[]);
            }
            let record = e.cache().entries().into_iter().find(|r| (r.kind, r.position) == (kind, position)).unwrap();
            e.damage(&record);
            let from_ram = in_ram - in_ram % GRID;
            let read = position > from_ram;
            assert_eq!(e.request(&prompt, &stream(2, 3)), if read { in_ram } else { 960 }, "{kind:?} at {position}, {in_ram} in RAM");
            assert_eq!((e.ssd().failed_restores, e.ssd().restores), if read { (1, 0) } else { (0, 1) });
            if !read {
                continue;
            }
            // What was lost is written again, and the next engine has it.
            e.idle();
            let mut e = e.restart();
            assert_eq!(e.request(&prompt, &[]), 960);
        }
    }
}

#[test]
fn a_device_error_during_a_restore_leaves_the_lease_of_the_inner_pool() {
    let prompt = stream(1, 1_000);
    let mut e = Engine::new();
    e.request(&prompt, &[]);
    e.idle();
    let mut e = e.restart();
    let mut failed_at = 0;
    loop {
        e.device.fail_in = Some(failed_at);
        match e.acquire(&prompt, UseAndStore) {
            // The first transfer is the inner pool's: it clears the GDP state of a cold start.
            Err(err) => assert!(failed_at == 0 && matches!(err, StateError::Backend(_)), "transfer {failed_at}: {err}"),
            Ok(r) if e.device.fail_in.is_some() => {
                assert_eq!(r.restored, 960, "nothing failed");
                break;
            }
            Ok(r) => {
                assert_eq!((r.restored, e.ssd().failed_restores), (0, 1), "transfer {failed_at}");
                e.finish(r, &stream(2, 3), Outcome::Ok);
                assert_eq!(e.unit(), None, "nothing is written after a device error");
            }
        }
        failed_at += 1;
        e = e.restart();
    }
    assert!(failed_at > 10, "{failed_at} transfers");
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
    assert_eq!(r.restored, 960);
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
    assert_eq!(e.run(&prompt, &stream(2, 100), UseOnly), 256);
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
    assert_eq!(e.restore_points(), [256]);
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
        assert_eq!(e.restore_points(), if policy == UseOnly { vec![256, 384] } else { vec![] });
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
    assert_eq!(strips, 832 / GRID);
    // The second conversation shares ten KV strips, and leaves a restore point where it branched.
    e.request(&b, &[]);
    e.idle();
    assert_eq!(e.ssd().store.spilled_strips, strips + (832 - 640) / GRID);
    assert_eq!(e.restore_points(), [640, 832, 832]);
    // The next turn brings its own strips, and a repeat brings nothing.
    let next = cat(&[&b, &stream(4, 100)]);
    e.request(&next, &[]);
    e.idle();
    let s = e.ssd().store;
    assert_eq!((s.spilled_strips, s.spilled_checkpoints), (832 / GRID + 3 + 1, 4));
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
    assert_eq!(e.restore_points(), [960, 1_088, 1_152]);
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
    assert_eq!(e.restore_points(), [192, 960]);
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
    // The other slot needs four records: the first one's anchors go, the finest spacing first.
    e.request(&stream(2, 300), &[]);
    assert_eq!(held(&e), [256, 512, 576, 640]);
    e.idle();
    assert_eq!((e.ssd().aborted_spills, e.ssd().unsaved_slots), (1, 0));
    let mut at: Vec<Position> =
        e.cache().entries().iter().filter(|r| r.kind == Kind::Checkpoint && e.paths[&r.key].0[0] == 100_000).map(|r| r.position).collect();
    at.sort_unstable();
    assert_eq!(at, [256, 512, 640], "576 was only on the way");
}

#[test]
fn one_unit_of_idle_work_copies_a_batch_of_strips_or_one_checkpoint() {
    let mut setup = Setup { anchor_interval: 256, ..Setup::default() };
    let g = setup.geometry;
    let strip = GRID * g.kv_layers as u64 * (g.kv_row_bytes + g.index_key_bytes) as u64;
    // Room for three strips and a half.
    setup.ssd.staging_bytes = strip * 7 / 2;
    let mut e = Engine::with(setup);
    e.request(&stream(1, 1_500), &[]);
    let (mut strips, mut checkpoints) = (0, 0);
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
                assert!(read.len() == 2 * g.kv_layers as usize && n % strip == 0 && n <= 3 * strip, "{read:?}");
                strips += n / strip;
            }
        }
        match wait {
            Some(d) => std::thread::sleep(d),
            None => break,
        }
    }
    assert_eq!((strips, checkpoints), (1_472 / GRID, 6), "every strip once: five anchors and the end of the prompt");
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
    assert_eq!(e.restore_points(), [256]);
}

/// Holds the writer thread at the end of a commit, for as long as it is closed. Not forever: an
/// engine waits for its writer when it is dropped, also by a test that fails.
#[derive(Default)]
struct Barrier {
    closed: Mutex<bool>,
    opened: Condvar,
}

impl Barrier {
    fn on(setup: &mut Setup) -> Arc<Barrier> {
        let barrier = Arc::new(Barrier::default());
        setup.ssd.observer = Some(barrier.clone());
        barrier
    }

    fn close(&self) {
        *self.closed.lock().unwrap() = true;
    }

    fn open(&self) {
        *self.closed.lock().unwrap() = false;
        self.opened.notify_all();
    }
}

impl Observer for Barrier {
    fn committed(&self, _: &[(Kind, Key)]) {
        let closed = self.closed.lock().unwrap();
        drop(self.opened.wait_timeout_while(closed, Duration::from_secs(10), |closed| *closed).unwrap());
    }
}

/// Idle work until only the writer has any left.
fn hand_over(e: &mut Engine) {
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
    hand_over(&mut e);
    for _ in 0..5 {
        assert_eq!((e.unit(), e.ssd().unsaved_slots), (Some(Duration::from_millis(1)), 1));
    }
    barrier.open();
    e.idle();
    assert_eq!((e.unit(), e.ssd().unsaved_slots), (None, 0));
}

#[test]
fn a_spill_whose_path_was_evicted_before_it_got_there_is_planned_again() {
    let mut setup = Setup::default();
    setup.pool.slots = 3;
    // The next turn drops the restore point of this one from RAM, so its spill does not find it on
    // the drive again, which would have counted as a use.
    setup.pool.turn_keep = 1;
    setup.ssd.chunks = 4;
    // Two paths of a thousand tokens: fifteen KV strips of 12 KiB and a GDP checkpoint of 8 each.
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
    hand_over(&mut e);
    e.request(&stream(3, 1_000), &[]);
    let next = cat(&[&first, &stream(4, 200)]);
    assert_eq!(e.request(&next, &[]), 999);
    hand_over(&mut e);
    barrier.open();
    e.idle();
    let s = e.ssd();
    assert_eq!((s.store.txns_aborted, s.store.txns_refused, s.unsaved_slots), (1, 0, 0));
    assert!(s.store.evicted_checkpoints > 0);
    let mut e = e.restart();
    assert_eq!(e.request(&next, &[]), 1_152);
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
    hand_over(&mut e);
    let first = e.cache().entries().into_iter().find(|r| (r.kind, r.position) == (Kind::Kv, 64) && e.paths[&r.key].0[0] == 100_000).unwrap();
    e.damage(&first);
    assert_eq!((e.request(&prompt, &[]), e.ssd().failed_restores), (0, 1));
    hand_over(&mut e);
    barrier.open();
    e.idle();
    let mut e = e.restart();
    assert_eq!(e.request(&prompt, &[]), 960);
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
    let s = e.ssd();
    assert_eq!((s.store.txns_refused, s.unsaved_slots, s.store.writes_disabled), (2, 1, false));
    // The next turn brings another chance, for all of it.
    e.fs.set_capacity(64 << 20);
    e.request(&cat(&[&prompt, &stream(2, 100)]), &[]);
    e.idle();
    assert_eq!((e.restore_points(), e.ssd().unsaved_slots), (vec![960, 1_088], 0));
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
    assert_eq!(e.request(&stream(1, 1_000), &[]), 960);
    assert_eq!(e.request(&stream(2, 300), &[]), 256);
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
    assert_eq!(e.request(&prompt, &[]), 960);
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

#[test]
fn a_store_for_slots_of_another_geometry_is_refused() {
    let setup = Setup::default();
    let other = StateGeometry { kv_row_bytes: 80, ..setup.geometry };
    let mut device = Device::new();
    let (cache, _) = SsdPrefixCache::open_on(Arc::new(SimFs::new()), Path::new(DIR), &names(&other), setup.ssd.clone()).unwrap();
    let pool = HostStatePool::new(setup.geometry, setup.pool, &mut device).unwrap();
    assert!(matches!(SsdStatePool::new(pool, cache, &setup.ssd), Err(SsdCacheError::Config(_))));
}

#[test]
fn a_restore_needs_a_second_ring_entry() {
    let mut setup = Setup::default();
    setup.geometry.ring_entries = 1;
    assert!(matches!(Engine::try_on(SimFs::new(), setup), Err(SsdCacheError::Config(_))));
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
        namespace(uuid, arch, recipe, g, caps, build, router).unwrap().key()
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
    let distinct: std::collections::HashSet<Key> = others.into_iter().chain([base]).collect();
    assert_eq!(distinct.len(), 11);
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
    assert_eq!((s.unsaved_slots, s.restores, s.store.live_checkpoints, s.store.budget_bytes), (0, 0, 1, 64 << 20));
    // The next engine opens the same namespace, which one store at a time may hold.
    let e = e.restart();
    assert_eq!(read(&monitor), None);
    drop(e);
}

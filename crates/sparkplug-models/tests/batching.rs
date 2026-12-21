//! B-1…B-6: multi-slot continuous batching at seam S1 (ADR-003 revised): up to
//! `min(max_concurrency, slots)` requests between `Admitted` and `Finalizing`, each in its own
//! slot with its own GDP ring, interleaved step by step, with outputs identical to isolated runs.
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::*;
use sparkplug_core::backend::{KernelCall, SpkStepCtl};
use sparkplug_core::engine::{emitted_tokens, finish_reason, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, RequestState as S};
use sparkplug_core::telemetry::Mode;
use sparkplug_core::testing::CallFilter;
use sparkplug_core::{CachePolicy, Engine, StatePool};

fn armed(flag: &Arc<AtomicBool>, mut f: CallFilter) -> CallFilter {
    let flag = flag.clone();
    Box::new(move |c: &KernelCall<'_>| flag.load(Ordering::SeqCst) && f(c))
}

fn cached(ev: &[Event]) -> u32 {
    match ev[0] {
        Event::Started { cached_tokens, .. } => cached_tokens,
        ref e => panic!("{e:?}"),
    }
}

/// B-1: two requests decode at the same time in two slots; each emits exactly what it emits alone.
#[test]
fn b1_two_requests_interleave_and_match_isolated_runs() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    let pa = long_prompt(&r, 90);
    let pb = r.prompt("a completely different second request about foxes");
    let ga = r.engine.submit(GenerateRequest::greedy(pa.clone(), 24)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(GenerateRequest::greedy(pb.clone(), 24)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (ea, eb) = (ga.collect_blocking(), gb.collect_blocking());
    let fresh = rig();
    assert_eq!(emitted_tokens(&ea), fresh.greedy(&pa, 24));
    assert_eq!(emitted_tokens(&eb), fresh.greedy(&pb, 24));
    let st = r.engine.stats();
    assert_eq!((st.max_active, st.completed), (2, 2));
    // Both slots hold their own conversation.
    let h: Vec<Vec<u32>> = (0..2).map(|s| r.pool.history(s)).collect();
    assert!(h.iter().any(|x| x.starts_with(&pa)) && h.iter().any(|x| x.starts_with(&pb)), "{h:?}");
}

/// B-2: admission is bounded by the free slots; the excess waits in the FIFO queue.
#[test]
fn b2_requests_beyond_the_slots_wait_queued() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let ga = r.engine.submit(GenerateRequest::greedy(r.prompt("first"), 30)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(GenerateRequest::greedy(r.prompt("second"), 30)).unwrap();
    let gc = r.engine.submit(GenerateRequest::greedy(r.prompt("third"), 30)).unwrap();
    // Let a few steps run so the engine has admitted everything it can.
    for _ in 0..6 {
        r.gate.release();
        r.gate.wait_paused();
    }
    assert_eq!(r.engine.request_log(gb.id).last(), Some(&S::Decoding));
    assert_eq!(r.engine.request_log(gc.id), vec![S::Queued]);
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    for g in [ga, gb, gc] {
        assert_eq!(finish_reason(&g.collect_blocking()), Some(FinishReason::Length));
    }
    assert_eq!(r.engine.stats().max_active, 2);
}

/// B-3: `max_concurrency = 1` is the strict FIFO of the original ADR-003, whatever the slot count.
#[test]
fn b3_max_concurrency_one_runs_one_request_at_a_time() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 4, max_concurrency: Some(1), pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let ga = r.engine.submit(GenerateRequest::greedy(r.prompt("first"), 8)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(GenerateRequest::greedy(r.prompt("second"), 8)).unwrap();
    r.gate.release();
    r.gate.wait_paused();
    assert_eq!(r.engine.request_log(gb.id), vec![S::Queued]);
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let _ = (ga.collect_blocking(), gb.collect_blocking());
    assert_eq!(r.engine.stats().max_active, 1);
}

/// B-4: a checkpointed prefix held by a slot that is busy is shared by forking it into a free slot
/// (KV rows copied, GDP checkpoint restored), and the fork generates what an uncached run generates.
#[test]
fn b4_a_busy_slots_prefix_is_shared_by_fork() {
    let on = Arc::new(AtomicBool::new(false));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let base = long_prompt(&r, 140);
    r.greedy(&base, 4);
    // B continues the cached conversation in place and is held in decode.
    let mut pb = base.clone();
    pb.extend(r.prompt("continuation for b"));
    on.store(true, Ordering::SeqCst);
    let gb = r.engine.submit(GenerateRequest::greedy(pb.clone(), 20)).unwrap();
    r.gate.wait_paused();
    // C shares the same prefix while B's slot is leased: it must fork.
    let mut pc = base.clone();
    pc.extend(r.prompt("and a different one for c"));
    let gc = r.engine.submit(GenerateRequest::greedy(pc.clone(), 6)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (eb, ec) = (gb.collect_blocking(), gc.collect_blocking());
    assert_eq!(cached(&eb), 139);
    assert_eq!(cached(&ec), 139, "the fork restores the shared prefix from the checkpoint at the first prompt's end");
    let fresh = rig();
    assert_eq!(emitted_tokens(&eb), fresh.greedy(&pb, 20));
    assert_eq!(emitted_tokens(&ec), fresh.greedy(&pc, 6));
    assert_eq!(r.pool.stats().forks, 1);
}

/// B-5: the step control block names the slot it drives (`slot_id`, `slot_of_row`): never an implicit 0.
#[test]
fn b5_the_control_block_carries_the_slot_id() {
    let ctl_at = Arc::new(Mutex::new(0u64));
    let c2 = ctl_at.clone();
    let watch = Box::new(move |c: &KernelCall<'_>| {
        if let KernelCall::SampleVerify(a) = c {
            *c2.lock().unwrap() = a.ctl;
        }
        false
    });
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(watch), ..Default::default() });
    r.greedy(&r.prompt("one conversation"), 3);
    let mut req = GenerateRequest::greedy(r.prompt("another conversation entirely"), 3);
    req.cache = CachePolicy::Bypass;
    r.run(req);
    let ctl = SpkStepCtl::from_bytes(&r.backend.read_bytes(*ctl_at.lock().unwrap(), SpkStepCtl::BYTES));
    assert_eq!(ctl.slot_id, 1);
    assert_eq!(ctl.slot_of_row[0], 1);
    assert_eq!(ctl.batch, 0, "a single decoding slot runs the B = 1 fast path");
}

/// B-6: telemetry records the batch size of every step and keeps M0's K = 0 steps tagged lossless.
#[test]
fn b6_batch_sizes_and_the_mode_are_recorded() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    let ga = r.engine.submit(GenerateRequest::greedy(r.prompt("first request"), 12)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(GenerateRequest::greedy(r.prompt("second request"), 12)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    for g in [ga, gb] {
        let ev = g.collect_blocking();
        match ev.last() {
            Some(Event::Finished { timings, .. }) => {
                assert_eq!(timings.mode, Mode::LosslessK0);
                assert_eq!(timings.max_batch, 2);
            }
            e => panic!("{e:?}"),
        }
    }
    let t = r.engine.telemetry();
    let b = t.batch_size.snapshot();
    assert!(b.count > 0 && b.max == 2, "{b:?}");
    assert_eq!(t.requests_by_mode(Mode::LosslessK0), 2);
}

/// `max_concurrency` outside 1..=16 is a configuration error.
#[test]
fn max_concurrency_is_validated() {
    let r = rig();
    for bad in [0, 17] {
        let store = Arc::new(sparkplug_format::MemStore::from_bytes(artifact(sparkplug_core::ids::RecipeId::W25_INT4_MXFP8)).unwrap());
        let arch = sparkplug_models::arch_from_store(store.as_ref(), &Default::default()).unwrap();
        let mut b = sparkplug_core::reference::ReferenceBackend::new();
        let pool = sparkplug_core::HostStatePool::new(
            sparkplug_core::ModelArch::state_geometry(arch.as_ref()),
            sparkplug_core::PoolConfig { slots: 1, capacity_tokens: 1024, checkpoint_budget: 1 << 20, turn_keep: 2 },
            &mut b,
        )
        .unwrap();
        let cfg = EngineConfig { max_context: 1024, max_concurrency: bad, ..Default::default() };
        let e = Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(b), pool: Box::new(pool) });
        assert!(e.is_err(), "max_concurrency {bad} accepted");
    }
    assert_eq!(EngineConfig::default().max_concurrency, 8);
    drop(r);
}

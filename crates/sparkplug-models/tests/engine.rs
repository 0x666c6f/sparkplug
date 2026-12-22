//! E-1…E-8: the request-state-machine invariants I1–I8 (ARCHITECTURE.md §7.2, SPEC §6.2 S1) on
//! the tiny fixture, the reference backend and the host state pool, including cancellation in
//! every state that runs work and an injected device fault; then the pool's idle work.
mod common;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::*;
use sparkplug_core::backend::{Backend, KernelCall, SpkSlotView, SPK_DSA_APPEND};
use sparkplug_core::engine::{emitted_tokens, finish_reason, DoneReason, Event, FinishReason, GenerateRequest, Generation, RequestState as S};
use sparkplug_core::geometry::kv_row_bytes;
use sparkplug_core::ids::{Position, TokenId};
use sparkplug_core::testing::CallFilter;
use sparkplug_core::{CachePolicy, Health, HostStatePool, SamplingParams, StatePool};

/// Pauses on `f` while `armed` is set, so a test can always let the engine run to completion.
fn armed(flag: &Arc<AtomicBool>, mut f: CallFilter) -> CallFilter {
    let flag = flag.clone();
    Box::new(move |c: &KernelCall<'_>| flag.load(Ordering::SeqCst) && f(c))
}

fn tokens_so_far(g: &mut Generation) -> Vec<TokenId> {
    let mut out = vec![];
    while let Ok(e) = g.events.try_recv() {
        if let Event::Tokens { ids, .. } = e {
            out.extend_from_slice(&ids);
        }
    }
    out
}

fn checkpoint_positions(r: &Rig) -> Vec<Position> {
    let mut v: Vec<Position> = r.pool.checkpoints(0).iter().map(|c| c.0).collect();
    v.sort_unstable();
    v
}

fn checkpoint_bytes(r: &Rig, at: Position) -> Vec<u8> {
    let (_, _, dev) = *r.pool.checkpoints(0).iter().find(|c| c.0 == at).unwrap_or_else(|| panic!("no checkpoint at {at}"));
    r.backend.read_bytes(dev, r.recurrent_bytes as usize)
}

/// E-1 (I1) and E-2 (I2): one request between Admitted and Finalizing at a time, admitted in
/// arrival order; a request cancelled while queued never runs.
#[test]
fn e1_e2_one_active_request_admitted_in_arrival_order() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    let p = |s: &str| r.prompt(s);
    let ga = r.engine.submit(GenerateRequest::greedy(p("first request"), 3)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(GenerateRequest::greedy(p("second request"), 3)).unwrap();
    let gx = r.engine.submit(GenerateRequest::greedy(p("cancelled while queued"), 3)).unwrap();
    let gc = r.engine.submit(GenerateRequest::greedy(p("third request"), 3)).unwrap();
    gx.cancel();
    let log = |g: &Generation| r.engine.request_log(g.id);
    assert_eq!(log(&ga), vec![S::Queued, S::Admitted, S::Restoring, S::Prefilling]);
    assert_eq!(log(&gb), vec![S::Queued]);
    assert_eq!(log(&gc), vec![S::Queued]);

    r.gate.release();
    r.gate.wait_paused();
    assert_eq!(log(&ga).last(), Some(&S::Done(DoneReason::Length)));
    assert_eq!(log(&gb).last(), Some(&S::Prefilling));
    assert_eq!(log(&gc), vec![S::Queued]);

    r.gate.release();
    r.gate.wait_paused();
    assert_eq!(log(&gb).last(), Some(&S::Done(DoneReason::Length)));
    assert_eq!(log(&gx), vec![S::Queued, S::Done(DoneReason::Cancelled)]);
    assert_eq!(log(&gc).last(), Some(&S::Prefilling));

    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (idx, idc) = (gx.id, gc.id);
    for g in [ga, gb, gc] {
        assert_eq!(finish_reason(&g.collect_blocking()), Some(FinishReason::Length));
    }
    assert_eq!(finish_reason(&gx.collect_blocking()), Some(FinishReason::Cancelled));
    assert_eq!(r.engine.request_log(idx), vec![S::Queued, S::Done(DoneReason::Cancelled)]);
    assert_eq!(r.engine.request_log(idc), vec![S::Queued, S::Admitted, S::Restoring, S::Prefilling, S::Decoding, S::Finalizing, S::Done(DoneReason::Length)]);
    let st = r.engine.stats();
    assert_eq!((st.max_active, st.completed, st.cancelled), (1, 3, 1));
}

/// E-3 (I3): after every step the slot's committed history is exactly the prompt and the
/// emitted tokens that have been fed back.
#[test]
fn e3_slot_history_tracks_every_step() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let prompt = long_prompt(&r, 20);
    let n = 6;
    let mut g = r.engine.submit(GenerateRequest::greedy(prompt.clone(), n)).unwrap();
    let mut seen = vec![];
    // Step 0 is fed the prompt's last token, and samples the first one.
    for step in 0..n as usize {
        r.gate.wait_paused();
        seen.extend(tokens_so_far(&mut g));
        assert_eq!(seen.len(), step, "tokens before decode step {step}");
        let mut want = prompt.clone();
        want.extend_from_slice(&seen);
        want.pop();
        assert_eq!(r.pool.history(0), want, "history before decode step {step}");
        if step + 1 == n as usize {
            on.store(false, Ordering::SeqCst);
        }
        r.gate.release();
    }
    seen.extend(emitted_tokens(&g.collect_blocking()));
    assert_eq!(seen.len(), n as usize);
    let mut want = prompt.clone();
    want.extend_from_slice(&seen[..n as usize - 1]);
    assert_eq!(r.pool.history(0), want);
}

/// E-4 (I4): after Finalizing the history has `context_len` tokens and a GDP checkpoint exists
/// at floor64(context_len).
#[test]
fn e4_finalized_slot_has_its_grid_checkpoint() {
    let r = rig();
    let prompt = long_prompt(&r, 100);
    let out = r.greedy(&prompt, 40);
    let context_len = prompt.len() + out.len() - 1;
    assert_eq!(context_len, 139);
    assert_eq!(r.pool.history(0).len(), context_len);
    assert!(checkpoint_positions(&r).contains(&128), "{:?}", checkpoint_positions(&r));
}

/// E-5 (I5): a request cancelled during prefill or decode leaves its slot valid at its last
/// commit: a later request restores from it and generates what an uncached run generates.
#[test]
fn e5_cancel_during_prefill_leaves_a_valid_slot() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { max_prefill_rows: 64, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    let prompt = long_prompt(&r, 200);
    let g = r.engine.submit(GenerateRequest::greedy(prompt.clone(), 8)).unwrap();
    r.gate.wait_paused();
    g.cancel();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let id = g.id;
    let ev = g.collect_blocking();
    assert_eq!(finish_reason(&ev), Some(FinishReason::Cancelled));
    assert!(emitted_tokens(&ev).is_empty());
    assert_eq!(r.engine.request_log(id).last(), Some(&S::Done(DoneReason::Cancelled)));
    assert_eq!(r.pool.history(0), prompt[..64].to_vec());
    assert_eq!(checkpoint_positions(&r), vec![64]);

    let ev = r.run(GenerateRequest::greedy(prompt.clone(), 8));
    assert!(matches!(ev[0], Event::Started { cached_tokens: 64, .. }), "{:?}", ev[0]);
    let fresh = rig();
    assert_eq!(emitted_tokens(&ev), fresh.greedy(&prompt, 8));
}

#[test]
fn e5_cancel_during_decode_leaves_a_valid_slot() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let prompt = long_prompt(&r, 70);
    let g = r.engine.submit(GenerateRequest::greedy(prompt.clone(), 30)).unwrap();
    for _ in 0..3 {
        r.gate.wait_paused();
        r.gate.release();
    }
    r.gate.wait_paused();
    g.cancel();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let ev = g.collect_blocking();
    assert_eq!(finish_reason(&ev), Some(FinishReason::Cancelled));
    let out = emitted_tokens(&ev);
    assert_eq!(out.len(), 4, "one token per step");
    let mut committed = prompt.clone();
    committed.extend_from_slice(&out[..3]);
    assert_eq!(r.pool.history(0), committed);

    // Continue from the cancelled slot: same tokens as an uninterrupted run (4 + 4 more).
    let more = r.greedy(&committed, 5);
    let fresh = rig().greedy(&prompt, 8);
    assert_eq!(out[3], more[0]);
    assert_eq!(&fresh[..4], &out[..]);
    assert_eq!(&fresh[4..], &more[1..]);
}

#[test]
fn e5_dropped_handle_cancels_and_the_engine_keeps_serving() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let prompt = long_prompt(&r, 30);
    let g = r.engine.submit(GenerateRequest::greedy(prompt.clone(), 50)).unwrap();
    r.gate.wait_paused();
    drop(g);
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let out = r.greedy(&prompt, 4);
    assert_eq!(out, rig().greedy(&prompt, 4));
    let st = r.engine.stats();
    assert_eq!((st.cancelled, st.completed, st.max_active), (1, 1, 1));
}

/// A device fault fails the request, invalidates its slot, and fails the engine.
#[test]
fn e5_device_fault_fails_the_request_and_the_engine() {
    let fail = Box::new(|c: &KernelCall<'_>| matches!(c, KernelCall::SmqaAttend(_)));
    let r = rig_with(RigOptions { fail_on: Some(fail), ..Default::default() });
    let prompt = long_prompt(&r, 30);
    let ev = r.run(GenerateRequest::greedy(prompt.clone(), 4));
    assert!(matches!(ev.last(), Some(Event::Failed(_))), "{ev:?}");
    assert_eq!(r.engine.health(), Health::Failed);
    assert!(r.engine.submit(GenerateRequest::greedy(prompt, 4)).is_err());
    assert!(r.pool.history(0).is_empty());
}

/// `EngineConfig::engine_cpus`: in a server the thread that opens the engine has the CPUs of everybody else, and
/// the engine thread would keep them.
#[cfg(target_os = "linux")]
#[test]
fn the_engine_thread_runs_on_its_own_cpus_and_not_on_those_of_the_thread_that_opens_it() {
    use sparkplug_core::cpu_affinity::{allowed, pin_current_thread, CpuSet};
    let ours = allowed().unwrap();
    let of = |cpu: Option<u32>| cpu.unwrap().to_string().parse::<CpuSet>().unwrap();
    let (openers, engines) = (of(ours.iter().next()), of(ours.iter().last()));
    let mut answers = vec![];
    for (engine_cpus, runs_on) in [(None, &openers), (Some(engines.clone()), &engines)] {
        let given = engine_cpus.is_some();
        // The thread that launches the kernels says itself where it may run, at every launch.
        let seen = Arc::new(Mutex::new(vec![]));
        let log = seen.clone();
        let look: CallFilter = Box::new(move |_: &KernelCall<'_>| {
            log.lock().unwrap().push(allowed().unwrap());
            false
        });
        let run = || {
            pin_current_thread(&openers).unwrap();
            let r = rig_with(RigOptions { fail_on: Some(look), engine_cpus, ..Default::default() });
            assert_eq!(r.engine.pinned().map(|p| p.is_ok()), given.then_some(true));
            r.greedy(&long_prompt(&r, 30), 4)
        };
        answers.push(std::thread::scope(|s| s.spawn(run).join().unwrap()));
        let seen = seen.lock().unwrap();
        assert!(!seen.is_empty() && seen.iter().all(|cpus| cpus == runs_on), "{runs_on} of {seen:?}");
    }
    assert_eq!(answers[0], answers[1], "the same tokens wherever they are made");
}

/// E-6 (I6): KV rows at positions below a restored slot's context are never rewritten.
#[test]
fn e6_kv_rows_below_the_context_are_never_rewritten() {
    let slot_rec = Arc::new(Mutex::new(0u64));
    let appends: Arc<Mutex<Vec<Position>>> = Arc::default();
    let (s2, a2) = (slot_rec.clone(), appends.clone());
    let watch = Box::new(move |c: &KernelCall<'_>| {
        if let KernelCall::DsaIndex(a) = c {
            *s2.lock().unwrap() = a.slot;
            if a.ops & SPK_DSA_APPEND != 0 && a.from_ctl == 0 {
                a2.lock().unwrap().push(a.start_position);
            }
        }
        false
    });
    let r = rig_with(RigOptions { pause_on: Some(watch), ..Default::default() });
    let prompt = long_prompt(&r, 100);
    let out = r.greedy(&prompt, 20);
    let view = SpkSlotView::from_bytes(&r.backend.read_bytes(*slot_rec.lock().unwrap(), SpkSlotView::BYTES));
    let row = kv_row_bytes(32) as usize;
    let before = r.backend.read_bytes(view.kv_rows[0], 119 * row);

    appends.lock().unwrap().clear();
    let mut next = prompt.clone();
    next.extend_from_slice(&out[..19]);
    next.extend(long_prompt(&r, 10));
    let ev = r.run(GenerateRequest::greedy(next, 5));
    let cached = match ev[0] {
        Event::Started { cached_tokens, .. } => cached_tokens as usize,
        ref e => panic!("{e:?}"),
    };
    assert_eq!(cached, 99, "the end of the first prompt, but for its last token");
    assert!(appends.lock().unwrap().iter().all(|&p| p >= cached as Position), "{:?}", appends.lock().unwrap());
    let after = r.backend.read_bytes(view.kv_rows[0], 119 * row);
    assert_eq!(after[..cached * row], before[..cached * row]);
}

/// E-7 (I7): the checkpoint a decode step stores at grid position P is the state a prefill of
/// exactly the tokens [0, P) produces.
#[test]
fn e7_decode_checkpoint_equals_the_prefill_state() {
    let r = rig();
    let prompt = long_prompt(&r, 100);
    r.greedy(&prompt, 40);
    let history = r.pool.history(0);
    let from_decode = checkpoint_bytes(&r, 128);

    let fresh = rig();
    let mut req = GenerateRequest::greedy(history[..130].to_vec(), 1);
    req.cache = CachePolicy::UseAndStore;
    fresh.run(req);
    assert!(checkpoint_positions(&fresh).contains(&128));
    assert_eq!(checkpoint_bytes(&fresh, 128), from_decode);
    assert_ne!(checkpoint_bytes(&fresh, 64), from_decode);
}

/// E-8 (I8): the emitted tokens depend only on the prompt, the sampling parameters and the seed —
/// not on earlier requests, the prefix cache, or the engine instance.
#[test]
fn e8_tokens_depend_only_on_prompt_params_and_seed() {
    let sampled = |seed| {
        let s = SamplingParams { temperature: 0.9, top_p: 0.95, seed, ..SamplingParams::greedy() };
        move |prompt: Vec<TokenId>| GenerateRequest { sampling: s.clone(), ..GenerateRequest::greedy(prompt, 16) }
    };
    let a = rig();
    let prompt = long_prompt(&a, 80);
    a.greedy(&a.prompt("an unrelated request first"), 5);
    let first = emitted_tokens(&a.run(sampled(42)(prompt.clone())));
    let again = a.run(sampled(42)(prompt.clone()));
    assert!(matches!(again[0], Event::Started { cached_tokens: 79, .. }), "the repeat restores from the cache");
    assert_eq!(emitted_tokens(&again), first);
    assert_eq!(emitted_tokens(&rig().run(sampled(42)(prompt.clone()))), first);
    assert_ne!(emitted_tokens(&a.run(sampled(43)(prompt.clone()))), first);
}

/// Idle work of `units` units, each followed by a wait of `pause`; counts what is left.
fn idle_work(units: u64, pause: Duration) -> (Arc<AtomicU64>, RigOptions) {
    let left = Arc::new(AtomicU64::new(units));
    let counter = left.clone();
    let work = move |pool: &mut HostStatePool, _: &mut dyn Backend| {
        assert_eq!(pool.stats().slots_leased, 0, "a request is active");
        let n = counter.load(Ordering::SeqCst);
        counter.store(n.saturating_sub(1), Ordering::SeqCst);
        (n > 0).then_some(pause)
    };
    (left, RigOptions { on_idle: Some(Box::new(work)), ..Default::default() })
}

/// More of it than any of these tests waits for: a minute.
const A_MINUTE: [(u64, Duration); 2] = [(60_000, Duration::from_millis(1)), (10, Duration::from_secs(60))];

/// The engine does the pool's idle work while it has no request, and leaves it for the next one,
/// however much is left of it.
#[test]
fn a_request_goes_before_idle_work() {
    let plain = rig();
    for (units, pause) in A_MINUTE {
        let started = Instant::now();
        let at_once = || assert!(started.elapsed() < Duration::from_secs(30), "it waited for idle work ({pause:?} between units)");
        let (left, options) = idle_work(units, pause);
        let r = rig_with(options);
        for text in ["the first request", "the second request"] {
            let before = left.load(Ordering::SeqCst);
            let prompt = r.prompt(text);
            assert_eq!(r.greedy(&prompt, 6), plain.greedy(&prompt, 6));
            at_once();
            while left.load(Ordering::SeqCst) == before {
                assert!(started.elapsed() < Duration::from_secs(60), "the engine is idle and does nothing");
                std::thread::yield_now();
            }
        }
        drop(r);
        at_once();
    }
}

/// A shutdown finishes the idle work, for as long as its deadline allows.
#[test]
fn a_shutdown_finishes_idle_work_until_its_deadline() {
    let (left, options) = idle_work(20, Duration::from_millis(5));
    rig_with(options).engine.shutdown(Duration::from_secs(60)).unwrap();
    assert_eq!(left.load(Ordering::SeqCst), 0);

    for (units, pause) in A_MINUTE {
        for deadline in [Duration::ZERO, Duration::from_millis(50)] {
            let (left, options) = idle_work(units, pause);
            let r = rig_with(options);
            let started = Instant::now();
            r.engine.shutdown(deadline).unwrap();
            assert!(started.elapsed() >= deadline && started.elapsed() < Duration::from_secs(30), "{deadline:?}: {:?}", started.elapsed());
            assert!(left.load(Ordering::SeqCst) > 0);
        }
    }
}

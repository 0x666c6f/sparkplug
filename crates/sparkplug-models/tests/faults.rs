//! What a fault does to the engine (ARCHITECTURE.md §7.1, §9.4): a device error and a panic on the
//! engine thread both leave it `Failed` for good, and no request — running, waiting or still being
//! admitted — is left without its last event.
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use sparkplug_core::backend::KernelCall;
use sparkplug_core::engine::{DoneReason, Event, Generation, HostDrafter, RequestState};
use sparkplug_core::ids::TokenId;
use sparkplug_core::testing::CallFilter;
use sparkplug_core::{EngineError, Health, Rejected, StatePool};

/// Every event of `g`. A request nobody answers fails its test here instead of hanging it.
fn events_of(mut g: Generation) -> Vec<Event> {
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut out = vec![];
    loop {
        // Read before the channel is drained: nothing can follow once it says closed.
        let closed = g.events.is_closed();
        while let Ok(e) = g.events.try_recv() {
            out.push(e);
        }
        if closed {
            return out;
        }
        assert!(Instant::now() < deadline, "no last event after {out:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// `f` while `flag` is set, as a panic: a bug on the engine thread at the launch `f` names.
fn panic_at(flag: &Arc<AtomicBool>, f: CallFilter) -> CallFilter {
    let mut f = armed(flag, f);
    Box::new(move |c: &KernelCall<'_>| {
        assert!(!f(c), "injected");
        false
    })
}

/// The last event of a request that a panic of the engine thread ended.
fn ended_by_the_panic(ev: &[Event]) -> bool {
    matches!(ev.last(), Some(Event::Failed(EngineError::Device(m))) if m.contains("panicked"))
}

/// The engine after a fault: `Failed`, taking no request, and `Failed` still once it was drained,
/// which is where the caller learns why.
fn assert_failed_for_good(r: &Rig, requests: u64) {
    assert_eq!(r.engine.health(), Health::Failed);
    assert_eq!(r.engine.submit(fixed(&long_prompt(r, 10), 1)).err(), Some(Rejected::NotAccepting));
    let st = r.engine.stats();
    assert_eq!((st.failed, st.active, st.queued), (requests, 0, 0), "{st:?}");
    for _ in 0..2 {
        assert!(matches!(r.engine.drain(Duration::from_secs(5)), Err(EngineError::Device(_))), "a failed engine did not drain cleanly");
        assert_eq!(r.engine.health(), Health::Failed, "a drain does not make a failed engine a stopped one");
    }
}

/// One request decoding, one admitted and one waiting for a slot when the engine thread panics: in
/// the prefill of the second one, or in the next decode step of the first.
#[test]
fn a_panic_on_the_engine_thread_fails_every_request_and_the_engine() {
    for at in [prefill_start as fn() -> CallFilter, decode_start] {
        let (hold, bang) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(false)));
        let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&hold, decode_start())), fail_on: Some(panic_at(&bang, at())), ..Default::default() });
        let decoding = r.engine.submit(fixed(&long_prompt(&r, 20), 30)).unwrap();
        r.gate.wait_paused();
        let admitted = r.engine.submit(fixed(&long_prompt(&r, 30), 30)).unwrap();
        let waiting = r.engine.submit(fixed(&long_prompt(&r, 40), 30)).unwrap();
        let ids = [decoding.id, admitted.id, waiting.id];
        hold.store(false, Ordering::SeqCst);
        bang.store(true, Ordering::SeqCst);
        r.gate.release();
        for g in [decoding, admitted, waiting] {
            let ev = events_of(g);
            assert!(ended_by_the_panic(&ev), "{ev:?}");
        }
        for id in ids {
            let log = r.engine.request_log(id);
            assert_eq!(log.last(), Some(&RequestState::Done(DoneReason::Failed)), "{log:?}");
        }
        assert_eq!(r.engine.stats().admitted, 2);
        assert_failed_for_good(&r, 3);
    }
}

/// Panics over the first prompt it is given.
struct BrokenDrafter;

impl HostDrafter for BrokenDrafter {
    fn begin(&mut self, _prompt: &[TokenId]) {
        panic!("injected");
    }
    fn extend(&mut self, _emitted: &[TokenId]) {}
    fn propose(&mut self, _out: &mut [TokenId]) -> usize {
        0
    }
    fn observe(&mut self, _drafted: usize, _accepted: usize, _refused: bool) {}
}

/// Nor is the request that was being admitted, neither queued any more nor running yet.
#[test]
fn a_panic_while_a_request_is_admitted_fails_that_request_too() {
    let r = rig_with(RigOptions { host: Some(Arc::new(|| Box::new(BrokenDrafter) as Box<dyn HostDrafter>)), ..Default::default() });
    let ev = events_of(r.engine.submit(fixed(&long_prompt(&r, 20), 4)).unwrap());
    assert!(ended_by_the_panic(&ev), "{ev:?}");
    assert_failed_for_good(&r, 1);
}

/// The engine's own state may be what broke: here every later call into the state pool panics too,
/// the release of the leases included. The requests have their last event all the same.
#[test]
fn a_pool_that_keeps_panicking_leaves_no_request_behind() {
    let hold = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { pause_on: Some(armed(&hold, decode_start())), ..Default::default() });
    let decoding = r.engine.submit(fixed(&long_prompt(&r, 20), 30)).unwrap();
    r.gate.wait_paused();
    let waiting = r.engine.submit(fixed(&long_prompt(&r, 30), 30)).unwrap();
    let pool = r.pool.inner.clone();
    let poisoned = std::thread::spawn(move || {
        let _held = pool.lock().unwrap();
        panic!("injected");
    });
    assert!(poisoned.join().is_err());
    hold.store(false, Ordering::SeqCst);
    r.gate.release();
    for g in [decoding, waiting] {
        let ev = events_of(g);
        assert!(ended_by_the_panic(&ev), "{ev:?}");
    }
    assert_failed_for_good(&r, 2);
}

/// A device error: every request fails with the error itself, their slots hold nothing a later
/// request could restore, and draining the engine afterwards neither hides the failure nor hangs.
#[test]
fn a_device_fault_fails_every_request_and_stays() {
    let (hold, bang) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(false)));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&hold, decode_start())), fail_on: Some(armed(&bang, decode_start())), ..Default::default() });
    let decoding = r.engine.submit(fixed(&long_prompt(&r, 20), 30)).unwrap();
    r.gate.wait_paused();
    let admitted = r.engine.submit(fixed(&long_prompt(&r, 30), 30)).unwrap();
    let waiting = r.engine.submit(fixed(&long_prompt(&r, 40), 30)).unwrap();
    hold.store(false, Ordering::SeqCst);
    bang.store(true, Ordering::SeqCst);
    r.gate.release();
    for g in [decoding, admitted, waiting] {
        let ev = events_of(g);
        assert!(matches!(ev.last(), Some(Event::Failed(EngineError::Device(m))) if m.contains("injected fault")), "{ev:?}");
    }
    assert_failed_for_good(&r, 3);
    assert!(r.pool.history(0).is_empty() && r.pool.history(1).is_empty());
}

/// Whoever waits for a document that another request reads has no slot yet. The fault that ends the
/// reading is told to them too.
#[test]
fn a_fault_while_a_document_is_read_fails_those_who_wait_for_it() {
    let (hold, bang) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(false)));
    let r = rig_with(RigOptions { slots: 4, pause_on: Some(armed(&hold, decode_start())), fail_on: Some(armed(&bang, prefill_start())), ..Default::default() });
    let decoding = r.engine.submit(fixed(&long_prompt(&r, 20), 30)).unwrap();
    r.gate.wait_paused();
    let gs = [400, 500, 600].map(|n| r.engine.submit(fixed(&long_prompt(&r, n), 30)).unwrap());
    hold.store(false, Ordering::SeqCst);
    bang.store(true, Ordering::SeqCst);
    r.gate.release();
    let logs = gs.each_ref().map(|g| g.id);
    for g in std::iter::once(decoding).chain(gs) {
        let ev = events_of(g);
        assert!(matches!(ev.last(), Some(Event::Failed(EngineError::Device(m))) if m.contains("injected fault")), "{ev:?}");
    }
    let had_a_slot = logs.map(|id| r.engine.request_log(id).contains(&RequestState::Prefilling));
    assert_eq!((had_a_slot, r.engine.stats().admitted), ([true, false, false], 4));
    assert_failed_for_good(&r, 4);
}

/// §9.4: a non-finite logit is a fault wherever it appears, in the step that samples the first token as
/// in any later one. No client is handed the token sampled from it — a request for one token, which is
/// what the warm-up step of `serve` runs, would report nothing else.
#[test]
fn non_finite_logits_are_a_fault_before_the_first_token() {
    for default_k in [0, 2] {
        for temperature in [0.0, 0.7] {
            let r = rig_with(RigOptions { default_k, nan_norm: true, ..Default::default() });
            let mut req = fixed(&long_prompt(&r, 20), 1);
            (req.sampling.temperature, req.sampling.min_p) = (temperature, 0.05);
            let ev = events_of(r.engine.submit(req).unwrap());
            assert!(matches!(&ev[..], [Event::Failed(EngineError::Device(m))] if m == "non-finite logits"), "K = {default_k}, T = {temperature}: {ev:?}");
            assert_eq!(r.engine.health(), Health::Failed);
        }
    }
}

/// What the counters say when a request's last event arrives is final: whoever reads them because
/// the request ended — `/metrics` after a response — finds it counted.
#[test]
fn a_request_is_counted_before_its_last_event() {
    let r = rig();
    let prompt = long_prompt(&r, 5);
    for n in 1..=300 {
        let mut g = r.engine.submit(fixed(&prompt, 1)).unwrap();
        while !matches!(g.next_blocking(), Some(Event::Finished { .. })) {}
        let (st, log) = (r.engine.stats(), r.engine.request_log(g.id));
        assert_eq!((st.completed, st.active, st.generated_tokens), (n, 0, n), "{st:?}");
        assert_eq!(log.last(), Some(&RequestState::Done(DoneReason::Length)), "request {n}: {log:?}");
    }
    let fail = Box::new(|c: &KernelCall<'_>| matches!(c, KernelCall::SmqaAttend(_)));
    let r = rig_with(RigOptions { fail_on: Some(fail), ..Default::default() });
    let mut g = r.engine.submit(fixed(&prompt, 1)).unwrap();
    while !matches!(g.next_blocking(), Some(Event::Failed(_))) {}
    let st = r.engine.stats();
    assert_eq!((st.failed, st.active, r.engine.health()), (1, 0, Health::Failed), "{st:?}");
}

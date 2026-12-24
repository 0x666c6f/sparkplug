//! What a fault does to the engine (ARCHITECTURE.md §7.1, §9.4): a device error and a panic on the
//! engine thread both leave it `Failed` for good, and no request — running, waiting or still being
//! admitted — is left without its last event. A fault of a request's own ends that request alone: a text
//! that cannot go on (C-7), and logits that are not numbers, unless those keep coming.
mod common;

use std::slice::from_ref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::Draft::{Natural, Right, Wrong};
use common::*;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::{Backend, KernelCall, SpkStepCtl, CTL_NUMERIC_FAULT, SPK_HEAD_FULL, SPK_MAX_ENTRIES, SPK_STEP_ROWS};
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, Constraint, DoneReason, Event, GenerateRequest, Generation, HeadConfig, HostDrafter, RequestState,
};
use sparkplug_core::ids::{Position, SlotId, TokenId};
use sparkplug_core::telemetry::PanicSite;
use sparkplug_core::testing::{AfterLaunch, CallFilter};
use sparkplug_core::{EngineError, Health, Rejected, SamplingParams, StatePool};
use sparkplug_format::fixture::dense::Variant;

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

/// What the engine is once the round it is in is over. A request that ends by itself, with all of its text or with a
/// fault of its own, has its last event before that: whoever looks because of the event can find the engine `Busy` still.
fn after_the_round(r: &Rig) -> Health {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let now = r.engine.health();
        if now != Health::Busy {
            return now;
        }
        assert!(Instant::now() < deadline, "the round does not end");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The engine after a fault: `Failed`, taking no request, and `Failed` still once it was drained,
/// which is where the caller learns why. This does not wait: the engine is `Failed` before anybody hears of its fault.
/// Only the request whose own fault was one too many hears of that one alone, and earlier ([`after_the_round`]).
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
        assert_eq!((r.engine.stats().admitted, r.engine.telemetry().panics(PanicSite::Engine)), (2, 1));
        assert_failed_for_good(&r, 3);
    }
}

/// Allows every token, until it has seen so many.
#[derive(Debug, Clone)]
struct Breaks(usize);

impl Constraint for Breaks {
    fn masks(&mut self, _: &[TokenId], masks: &mut [u64]) {
        masks.fill(u64::MAX);
    }
    fn draft(&mut self, _: &mut [TokenId], len: usize) -> usize {
        assert!(self.0 > 0, "injected");
        len
    }
    fn commit(&mut self, emitted: &[TokenId]) {
        self.0 -= emitted.len();
    }
    fn boxed(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
}

/// A panic while the tokens of a step are drawn, which several threads do at the same time, is one of the engine: it
/// is counted once, and every request has its last event behind the tokens it got before.
#[test]
fn a_panic_while_tokens_are_drawn_fails_every_request_and_the_engine() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 4, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    let mut requests: Vec<GenerateRequest> = (0..4).map(|i| GenerateRequest { logprobs: Some(1), ..fixed(&long_prompt(&r, 10 + i), 30) }).collect();
    requests[2] = GenerateRequest { constraint: Some(Box::new(Breaks(6))), ignore_eos: false, stop_token_ids: Default::default(), ..requests[2].clone() };
    let events: Vec<Vec<Event>> = start_together(&r, &on, &requests).into_iter().map(events_of).collect();
    for ev in &events {
        assert!(ended_by_the_panic(ev), "{ev:?}");
    }
    assert_eq!(emitted_tokens(&events[2]).len(), 6);
    assert_eq!(r.engine.stats().generated_tokens, events.iter().map(|ev| emitted_tokens(ev).len() as u64).sum::<u64>());
    assert_eq!(r.engine.telemetry().panics(PanicSite::Engine), 1);
    assert_failed_for_good(&r, 4);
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
    assert_eq!(r.engine.telemetry().panics(PanicSite::Engine), 0, "an error is no panic");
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

/// Holds an engine that has nothing to do while a test submits its requests: they are admitted together, in order, and
/// nothing looks at the launches, so the steps can run as graphs.
struct Hold {
    wanted: Arc<AtomicBool>,
    here: Receiver<()>,
    go: Sender<()>,
}

/// The hold goes before the rig, whose engine might wait for it.
fn held(o: RigOptions) -> (Rig, Hold) {
    let ((is_here, here), (go, wait), wanted) = (channel(), channel(), Arc::new(AtomicBool::new(false)));
    let asked = wanted.clone();
    let on_idle = move |_: &mut _, _: &mut dyn Backend| {
        // The pool is locked for as long as this takes: a test that looks at it must not be waited for.
        if asked.load(Ordering::SeqCst) && is_here.send(()).is_ok() {
            let _ = wait.recv();
        }
        Some(Duration::from_millis(1))
    };
    (rig_with(RigOptions { on_idle: Some(Box::new(on_idle)), ..o }), Hold { wanted, here, go })
}

impl Hold {
    /// Every event of these requests, which run side by side as far as there are slots.
    fn together(&self, r: &Rig, requests: &[GenerateRequest]) -> Vec<Vec<Event>> {
        self.wanted.store(true, Ordering::SeqCst);
        self.here.recv_timeout(Duration::from_secs(20)).expect("an engine with nothing to do");
        self.wanted.store(false, Ordering::SeqCst);
        let running: Vec<_> = requests.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
        self.go.send(()).unwrap();
        running.into_iter().map(events_of).collect()
    }
}

/// Raises NUMERIC_FAULT as K13 does: in the control block of one entry, whatever its logits were. Once each time it is
/// told to.
#[derive(Clone, Default)]
struct Flags(Arc<Mutex<Raised>>);

#[derive(Default)]
struct Raised {
    /// The slots to flag, each at the first window that starts at this position or behind it.
    due: Vec<(SlotId, Position)>,
    /// Which entry of its program it was each time, and of how many.
    entries: Vec<(usize, usize)>,
}

impl Flags {
    fn set(&self, slot: SlotId, from: Position) {
        self.0.lock().unwrap().due.push((slot, from));
    }

    fn entries(&self) -> Vec<(usize, usize)> {
        self.0.lock().unwrap().entries.clone()
    }

    fn hook(&self) -> AfterLaunch {
        let raised = self.0.clone();
        Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| {
            // The draft head has no control block.
            let KernelCall::HeadScreen(a) = call else { return };
            let entries = if a.ctl == 0 { 0 } else { a.rows.checked_div(a.entry_rows).unwrap_or(1) as usize };
            let mut raised = raised.lock().unwrap();
            for e in 0..entries {
                let (at, mut bytes) = (a.ctl + (e * SpkStepCtl::BYTES) as u64, [0; SpkStepCtl::BYTES]);
                backend.read(at, &mut bytes).unwrap();
                let mut ctl = SpkStepCtl::from_bytes(&bytes);
                let Some(i) = raised.due.iter().position(|&(slot, from)| slot == ctl.slot_id && ctl.position >= from) else { continue };
                raised.due.remove(i);
                raised.entries.push((e, entries));
                ctl.flags_out |= CTL_NUMERIC_FAULT;
                backend.write(at, &ctl.to_bytes()).unwrap();
            }
        })
    }
}

/// Puts something that is no number among the logits which the full head makes for `slot`, from this position on. The
/// device does not notice: its head has looked at them before.
fn spoiled(slot: SlotId, from: Position) -> AfterLaunch {
    Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| {
        let KernelCall::HeadScreen(a) = call else { return };
        if a.ctl == 0 || a.ops & SPK_HEAD_FULL == 0 {
            return;
        }
        let window = if a.entry_rows == 0 { a.rows } else { a.entry_rows };
        for e in 0..a.rows / window {
            let mut bytes = [0; SpkStepCtl::BYTES];
            backend.read(a.ctl + e as u64 * SpkStepCtl::BYTES as u64, &mut bytes).unwrap();
            let ctl = SpkStepCtl::from_bytes(&bytes);
            if ctl.slot_id == slot && ctl.position >= from {
                backend.write(a.logits + (e * window * a.head.n + 7) as u64 * 4, &f32::NAN.to_le_bytes()).unwrap();
            }
        }
    })
}

/// Whether a request ended because its logits were not numbers.
fn no_numbers(ev: &[Event]) -> bool {
    matches!(ev.last(), Some(Event::Failed(EngineError::Numeric(m))) if m == "non-finite logits")
}

/// Whether it ended with its engine, for which there was too much of that.
fn too_many(ev: &[Event]) -> bool {
    matches!(ev.last(), Some(Event::Failed(EngineError::Device(m))) if m.starts_with("non-finite logits, again and again"))
}

fn cached(ev: &[Event]) -> u32 {
    let Event::Started { cached_tokens, .. } = ev[0] else { panic!("{ev:?}") };
    cached_tokens
}

/// Whether nothing is left in `slot` that a request could resume from.
fn is_empty(r: &Rig, slot: SlotId) -> bool {
    r.pool.history(slot).is_empty() && r.pool.checkpoints(slot).is_empty()
}

/// What each request says alone: at K = 0, from the full head, in an engine where nothing is wrong.
fn alone(dense: Option<Variant>, requests: &[GenerateRequest]) -> Vec<Vec<TokenId>> {
    let r = rig_with(RigOptions { dense, ..Default::default() });
    requests.iter().map(|q| emitted_tokens(&r.run(q.clone()))).collect()
}

/// Four requests of different lengths, none of which begins as another one does, not even with `<s>`: without recurrent
/// state a request resumes from as little as that.
fn four(r: &Rig, budgets: [u32; 4]) -> [GenerateRequest; 4] {
    let (text, second) = (long_prompt(r, 400), r.prompt("a completely different second request about foxes"));
    let prompts = [&text[1..61], &second[1..], &text[105..138], &text[210..300]];
    assert!((0..4).all(|i| (0..i).all(|j| prompts[i][0] != prompts[j][0])), "{prompts:?}");
    std::array::from_fn(|i| fixed(prompts[i], budgets[i]))
}

/// Of requests side by side the one in slot `bad` ends in a numeric fault, and nothing else happens: it has said what was
/// right, and nothing of it is left; the others say all of `whole`. Returns how much it said.
fn assert_one_ends_alone(what: &str, r: &Rig, ev: &[Vec<Event>], whole: &[Vec<TokenId>], bad: usize) -> usize {
    let said = emitted_tokens(&ev[bad]);
    assert!(no_numbers(&ev[bad]) && whole[bad].starts_with(&said), "{what}: {:?}", ev[bad]);
    assert_eq!(ev[bad].iter().filter(|e| matches!(e, Event::Started { .. })).count(), !said.is_empty() as usize, "{what}");
    for i in (0..ev.len()).filter(|&i| i != bad) {
        assert_eq!(emitted_tokens(&ev[i]), whole[i], "{what}: request {i}");
        assert!(finish_reason(&ev[i]).is_some(), "{what}: request {i} ended with {:?}", ev[i].last());
        assert!(!is_empty(r, i as SlotId), "{what}: slot {i} had no part in it");
    }
    assert!(is_empty(r, bad as SlotId), "{what}");
    let (s, tokens) = (r.engine.stats(), ev.iter().map(|e| emitted_tokens(e).len() as u64).sum());
    assert_eq!((s.failed, s.numeric_faults, s.completed, s.active, s.generated_tokens), (1, 1, ev.len() as u64 - 1, 0, tokens), "{what}: {s:?}");
    assert_ne!(r.engine.health(), Health::Failed, "{what}");
    said.len()
}

/// §9.4: the head says that the logits of entry 1 of 4 are not numbers, in its first step or in a later one, whatever the
/// head, whoever samples and whoever drafts. That request ends, and the engine goes on: the same prompt then takes the
/// slot, begins at its first token, and says what it always says.
#[test]
fn the_logits_of_one_entry_are_the_fault_of_its_request() {
    let base = rig();
    let head = |margin, cap, audit_every| HeadConfig { screen: true, margin, cap, audit_every, ..Default::default() };
    let full = HeadConfig { screen: false, ..Default::default() };
    type Ask = fn(usize, GenerateRequest) -> GenerateRequest;
    let plain: Ask = |_, q| q;
    let host: Ask = |_, q| GenerateRequest { logprobs: Some(1), ..q };
    let warm: Ask = |i, q| GenerateRequest { sampling: SamplingParams { temperature: 0.8, min_p: 0.05, seed: i as u64, ..SamplingParams::greedy() }, ..q };
    let labels: Ask = |_, q| under(&form(5, 4, THIRD), q).0;
    // One that the host has to sample takes those of K14 into its program: here the one that ends is K14's, or it is that one.
    let beside: Ask = |i, q| GenerateRequest { logprobs: (i == 2).then_some(1), ..q };
    let taken: Ask = |i, q| GenerateRequest { logprobs: (i == 1).then_some(1), ..q };
    let screen = HeadConfig::default();
    let ways: [(&str, Ask, u8, HeadConfig, Option<Variant>); 16] = [
        ("full head", plain, 0, full.clone(), None),
        ("full head, drafts", plain, 2, full.clone(), None),
        ("screen", plain, 0, screen.clone(), None),
        ("screen, drafts", plain, 2, screen.clone(), None),
        ("audited screen", plain, 0, head(2.0, 512, 1), None),
        ("audited screen, drafts", plain, 2, head(2.0, 512, 1), None),
        // The others' windows are run again from the full head, now and then.
        ("screen that overflows", plain, 0, head(2.0, 90, 0), None),
        ("screen that overflows, drafts", plain, 2, head(2.0, 90, 0), None),
        ("host sampler", host, 0, full.clone(), None),
        ("host sampler, drafts", host, 2, full.clone(), None),
        ("K14's beside one of the host's", beside, 0, screen.clone(), None),
        ("the host's beside those of K14, drafts", taken, 2, screen.clone(), None),
        ("temperature", warm, 2, screen.clone(), None),
        ("constraint", labels, 0, full.clone(), None),
        ("constraint, drafts", labels, 2, screen, None),
        ("no recurrent state", plain, 0, full, Some(Variant::NATIVE)),
    ];
    let mut inside = 0;
    for (what, ask, k, head, dense) in ways {
        let requests: Vec<_> = four(&base, [40, 44, 47, 38]).into_iter().enumerate().map(|(i, q)| ask(i, q)).collect();
        let whole = alone(dense, &requests);
        for at in [0, 1, 6, 21] {
            let what = format!("{what}, at token {at}");
            let (flags, script) = (Flags::default(), DraftScript::default());
            let len = requests[1].prompt.len();
            flags.set(1, (len - 1 + at) as Position);
            let patterns = [vec![[Right, Wrong], [Natural, Natural]], vec![[Right, Right]], vec![[Wrong, Wrong], [Right, Right]], vec![[Natural, Natural]]];
            for (slot, pattern) in patterns.iter().enumerate() {
                script.set_slot(slot as SlotId, requests[slot].prompt.len(), &whole[slot], pattern);
            }
            let (mut drafts, mut fault) = (script.hook(), flags.hook());
            let after: AfterLaunch = Box::new(move |c: &KernelCall<'_>, b: &mut dyn Backend| {
                drafts(c, b);
                fault(c, b);
            });
            let (r, hold) = held(RigOptions { slots: 4, default_k: k, head: head.clone(), dense, after: Some(after), ..Default::default() });
            let ev = hold.together(&r, &requests);
            let said = assert_one_ends_alone(&what, &r, &ev, &whole, 1);
            assert!((at..=at + k as usize).contains(&said), "{what}: {said} tokens");
            // By then all four decode, and nobody's window is of another kind. The dense model has a program for each.
            let (entry, second) = (flags.entries(), if dense.is_some() { (0, 1) } else { (1, 4) });
            assert!(entry.len() == 1 && (at < 6 || entry[0] == second), "{what}: {entry:?}");
            inside += (k > 0 && said > at) as u32;

            let again = hold.together(&r, &[requests[1].clone(), requests[3].clone()]);
            assert_eq!([&again[0], &again[1]].map(|ev| emitted_tokens(ev)), [&whole[1], &whole[3]].map(Vec::clone), "{what}");
            assert_eq!([&again[0], &again[1]].map(|ev| cached(ev)), [0, requests[3].prompt.len() as u32 - 1], "{what}: nothing of the one, all of the other");
        }
    }
    assert!(inside > 0, "no window began behind the token it was to be flagged at");
}

/// The same in the widest program there is, 16 requests with two rows each: whichever entry it is, one of the first eight or
/// one behind them, and whoever samples or finds the fault, the other fifteen say what they say alone.
#[test]
fn an_entry_of_the_widest_program_ends_alone() {
    const AT: usize = 12;
    // No two of them begin with the same token.
    let plain: Vec<_> = (0..SPK_MAX_ENTRIES).map(|i| fixed(&[100 + i, 200 + i, 300 + i], 32)).collect();
    let whole = alone(None, &plain);
    for (what, logprobs, host_only) in [("screen", None, false), ("host sampler", Some(1), false), ("only the host", Some(1), true)] {
        let requests: Vec<_> = plain.iter().map(|q| GenerateRequest { logprobs, ..q.clone() }).collect();
        for bad in [0, 7, 8, 15] {
            let what = format!("{what}, entry {bad}");
            let (flags, slot, from) = (Flags::default(), bad as SlotId, (requests[bad].prompt.len() - 1 + AT) as Position);
            flags.set(slot, from);
            let (r, hold) = held(RigOptions {
                slots: SPK_MAX_ENTRIES,
                max_concurrency: Some(SPK_MAX_ENTRIES),
                queue_capacity: requests.len(),
                default_k: 1,
                program_rows: Some(SPK_STEP_ROWS),
                head: HeadConfig { screen: true, ..Default::default() },
                after: Some(if host_only { spoiled(slot, from) } else { flags.hook() }),
                ..Default::default()
            });
            let ev = hold.together(&r, &requests);
            let said = assert_one_ends_alone(&what, &r, &ev, &whole, bad);
            assert!((AT..=AT + 1).contains(&said), "{what}: {said} tokens");
            if !host_only {
                assert_eq!(flags.entries(), [(bad, requests.len())], "{what}");
                // A flag is raised once: the same prompt takes the slot, begins at its first token, and says all of it.
                let again = hold.together(&r, &requests[bad..=bad]);
                assert_eq!((cached(&again[0]), emitted_tokens(&again[0])), (0, whole[bad].clone()), "{what}");
            }
        }
    }
}

/// The same where the windows are copies and the MTP drafts are made behind the step: the second program over the windows
/// finds a fault that the first one raised.
#[test]
fn a_fault_outlasts_the_drafts_made_behind_its_step() {
    let base = rig();
    for logprobs in [None, Some(1)] {
        let requests = four(&base, [40, 44, 47, 38]).map(|q| GenerateRequest { logprobs, ..q });
        let whole = alone(None, &requests);
        let conversations: Vec<_> = requests.iter().zip(&whole).map(|(q, w)| [&q.prompt[..], w].concat()).collect();
        for at in [1, 2, 3, 4, 9, 20] {
            let what = format!("logprobs {logprobs:?}, at token {at}");
            let (flags, script) = (Flags::default(), DraftScript::default());
            flags.set(1, (requests[1].prompt.len() - 1 + at) as Position);
            let (host, _) = directed(&conversations, proposals(&[(0, 0), (2, 2), (0, 0), (2, 1)]));
            let (mut drafts, mut fault) = (script.hook(), flags.hook());
            let after: AfterLaunch = Box::new(move |c: &KernelCall<'_>, b: &mut dyn Backend| {
                drafts(c, b);
                fault(c, b);
            });
            let (r, hold) = held(RigOptions { slots: 4, default_k: 2, host: Some(host), after: Some(after), ..Default::default() });
            let ev = hold.together(&r, &requests);
            assert_one_ends_alone(&what, &r, &ev, &whole, 1);
            assert!(!script.on_demand().is_empty(), "{what}: no drafts were made behind a step");
            let again = hold.together(&r, &requests[1..2]);
            assert_eq!((cached(&again[0]), emitted_tokens(&again[0])), (0, whole[1].clone()), "{what}");
        }
    }
}

/// The host looks at the logits it has in its hands: those it samples from, those it audits the screen with, and those
/// that make up for a screen which overflowed.
#[test]
fn logits_that_only_the_host_finds_wrong_end_their_request_alone() {
    let base = rig();
    let head = |margin, cap, audit_every| HeadConfig { screen: true, margin, cap, audit_every, ..Default::default() };
    for (what, logprobs, head) in [
        ("host sampler", Some(1), HeadConfig { screen: false, ..Default::default() }),
        ("audit", None, head(2.0, 512, 1)),
        ("overflow", None, head(2.0, 90, 0)),
    ] {
        let requests = four(&base, [40, 44, 47, 38]).map(|q| GenerateRequest { logprobs, ..q });
        let whole = alone(None, &requests);
        for (k, at) in [(0, 0), (0, 1), (0, 9), (2, 0), (2, 1), (2, 9)] {
            let what = format!("{what}, K = {k}, from token {at}");
            let from = (requests[1].prompt.len() - 1 + at) as Position;
            let (r, hold) = held(RigOptions { slots: 4, default_k: k, head: head.clone(), after: Some(spoiled(1, from)), ..Default::default() });
            let ev = hold.together(&r, &requests);
            let said = assert_one_ends_alone(&what, &r, &ev, &whole, 1);
            assert!(said >= at && (head.cap == 90 || said <= at + k as usize), "{what}: {said} tokens");
        }
    }
}

/// The same with nothing in the way: one token has no numbers in the artifact, and the steps run as graphs. Where it stands
/// in a prompt, prefill makes the rows that are none, and the first step finds out; the last token of a prompt is the
/// first step's own. Where the model says it, the step that is fed it does.
#[test]
fn a_text_that_gives_no_numbers_ends_its_request_alone() {
    let base = rig();
    let (full, audited) = (HeadConfig { screen: false, ..Default::default() }, HeadConfig { audit_every: 1, ..Default::default() });
    for (k, head, logprobs, dense) in [
        (0, full.clone(), None, None),
        (2, full.clone(), None, None),
        (0, HeadConfig::default(), None, None),
        (2, HeadConfig::default(), None, None),
        (2, audited, None, None),
        (0, full.clone(), Some(1), None),
        (2, full.clone(), Some(1), None),
        (0, full, None, Some(Variant::NATIVE)),
    ] {
        let requests = four(&base, [40, 44, 47, 38]).map(|q| GenerateRequest { logprobs, ..q });
        let whole = alone(dense, &requests);
        let others = [0, 2, 3];
        let o = |nan_token| RigOptions { slots: 4, default_k: k, head: head.clone(), dense, nan_token, ..Default::default() };
        // One that the second request says, for the first time, and that none of the others is ever fed, not as a draft
        // either: they say the same without it.
        let untouched = |t: TokenId| {
            let r = rig_with(o(Some(t)));
            others.iter().all(|&i| emitted_tokens(&r.run(requests[i].clone())) == whole[i])
        };
        let read = |i: usize, t: TokenId| requests[i].prompt.contains(&t) || whole[i].contains(&t);
        let first = |j: usize| !requests[1].prompt.contains(&whole[1][j]) && !whole[1][..j].contains(&whole[1][j]);
        let (j, bad) = (4..30).map(|j| (j, whole[1][j])).find(|&(j, t)| first(j) && !others.iter().any(|&i| read(i, t)) && untouched(t)).unwrap();
        let (mut inside, mut last) = (requests.clone(), requests.clone());
        inside[1].prompt[5] = bad;
        *last[1].prompt.last_mut().unwrap() = bad;
        for (place, asked, least) in [("in the prompt", &inside, None), ("at its end", &last, None), ("in the text", &requests, Some(j + 1 - k as usize))] {
            let what = format!("K = {k}, {head:?}, logprobs {logprobs:?}, dense {dense:?}: token {bad} {place}");
            let (r, hold) = held(o(Some(bad)));
            let ev = hold.together(&r, asked);
            let said = assert_one_ends_alone(&what, &r, &ev, &whole, 1);
            assert_eq!(r.engine.stats().prefill_passes, 1, "{what}: the four prompts are read in one pass");
            match least {
                None => assert_eq!(said, 0, "{what}"),
                Some(least) => assert!((least..=j + 1).contains(&said), "{what}: {said} tokens, and it is token {j}"),
            }
            assert!(r.engine.stats().graph_programs > 0, "{what}: launched one by one");
            assert_eq!(r.engine.telemetry().batch_size.snapshot().max, 4, "{what}");
            // Again, and nothing was kept for it. The next one has a slot like any other.
            let before = r.engine.stats().cached_tokens;
            let again = hold.together(&r, &asked[1..2]);
            assert!(no_numbers(&again[0]) && is_empty(&r, 1), "{what}: {:?}", again[0]);
            assert_eq!(r.engine.stats().cached_tokens, before, "{what}");
            assert_eq!(emitted_tokens(&hold.together(&r, &asked[2..3])[0]), whole[2], "{what}");
        }
    }
}

/// A document that several requests ask about is read once, and its rows are copied. If the one that read it faults
/// behind it, the others have what they need, but what they leave is not offered to anybody: nobody can say where that
/// one went wrong.
#[test]
fn copies_of_what_a_faulted_request_has_read_go_when_their_requests_end() {
    let base = rig();
    let (doc, other) = (long_prompt(&base, 500), base.prompt("a completely different second request about foxes"));
    let about = |tail: &[TokenId]| fixed(&[&doc, tail].concat(), 24);
    // In the order in which they get their slots: who waits for the document comes last.
    let mut requests = vec![about(&[300, 301, 302, 303]), fixed(&other, 30), about(&[310, 311]), about(&[320, 321, 322])];
    let whole = alone(None, &requests);
    let next = about(&[330, 331]);
    let of_next = alone(None, from_ref(&next));
    let bad = (16..512)
        .find(|t| ![&requests[..], from_ref(&next)].concat().iter().any(|q| q.prompt.contains(t)) && ![&whole[..], &of_next].concat().concat().contains(t));
    requests[0].prompt[502] = bad.unwrap();
    for k in [0, 2] {
        let script = DraftScript::default();
        // Nobody drafts the token but by chance: only right drafts are fed.
        for (slot, w) in whole.iter().enumerate() {
            script.set_slot(slot as SlotId, requests[slot].prompt.len(), w, &[[Right, Right]]);
        }
        let after = (k > 0).then(|| script.hook());
        let (r, hold) = held(RigOptions { slots: 4, default_k: k, nan_token: bad, after, ..Default::default() });
        let ev = hold.together(&r, &requests);
        assert!(no_numbers(&ev[0]) && ev[0].len() == 1, "{:?}", ev[0]);
        for i in 1..4 {
            assert_eq!(emitted_tokens(&ev[i]), whole[i], "K = {k}, request {i}");
        }
        assert_eq!([1, 2, 3].map(|i| cached(&ev[i])), [0, 448, 448], "K = {k}: two of them began with a copy");
        assert_eq!([0, 1, 2, 3].map(|slot| is_empty(&r, slot)), [true, false, true, true], "K = {k}");
        // The next one reads the document itself, and leaves it for the one behind it.
        script.set_slot(0, next.prompt.len(), &of_next[0], &[[Right, Right]]);
        let first = hold.together(&r, from_ref(&next));
        assert_eq!((cached(&first[0]), emitted_tokens(&first[0])), (0, of_next[0].clone()), "K = {k}");
        assert!(cached(&hold.together(&r, &requests[2..3])[0]) >= 448, "K = {k}");
        assert_eq!((r.engine.stats().numeric_faults, r.engine.stats().failed), (1, 1), "K = {k}");
    }
}

/// What everybody has read is what is wrong: each of them faults, and that is one fault more for the engine, not one for
/// every request. Whoever has nothing to do with the document goes on.
#[test]
fn a_fault_that_many_requests_share_counts_once() {
    let base = rig();
    let (doc, other) = (long_prompt(&base, 500), fixed(&base.prompt("a completely different second request about foxes"), 60));
    let whole = alone(None, from_ref(&other));
    let bad = (16..512).find(|t| !doc.contains(t) && !other.prompt.contains(t) && !whole[0].contains(t)).unwrap();
    let mut read = doc.clone();
    read[200] = bad;
    let about = |tail: &[TokenId]| fixed(&[&read, tail].concat(), 24);
    let requests = [other.clone(), about(&[300, 301]), about(&[310, 311, 312]), about(&[320]), about(&[330, 331])];
    let (r, hold) = held(RigOptions { slots: 5, nan_token: Some(bad), ..Default::default() });
    for round in 1..=3 {
        let ev = hold.together(&r, &requests);
        assert_eq!(emitted_tokens(&ev[0]), whole[0], "round {round}");
        assert!(ev[1..].iter().all(|ev| no_numbers(ev) && ev.len() == 1), "round {round}: {:?}", &ev[1..]);
        let s = r.engine.stats();
        assert_eq!((s.numeric_faults, s.completed, r.engine.health() == Health::Failed), (4 * round, round, false));
        assert_eq!((0..5).filter(|&slot| !is_empty(&r, slot)).count(), 1, "round {round}");
    }
    // The fourth time it is the engine's.
    let ev = hold.together(&r, &requests);
    assert!(too_many(&ev[0]) && whole[0].starts_with(&emitted_tokens(&ev[0])), "{:?}", ev[0].last());
    assert_failed_for_good(&r, 17);
}

/// One request after another that gives no numbers, beside one that does: three within a few minutes are their own fault,
/// and with the fourth the engine gives up. Then nobody is left without a last event, and a new process begins.
#[test]
fn numeric_faults_that_keep_coming_are_the_engines() {
    let base = rig();
    let other = fixed(&long_prompt(&base, 60), 80);
    let whole = alone(None, from_ref(&other));
    let bad = (16..512).find(|t| !other.prompt.contains(t) && !whole[0].contains(t)).unwrap();
    let faults = |n: u32| (0..n).map(|i| fixed(&[&base.prompt("no numbers")[..], &[300 + i, bad, 7]].concat(), 9));
    for (n, ends) in [(3, false), (4, true), (6, true)] {
        // One slot for the one that goes on: the others take the second one in turn.
        let (r, hold) = held(RigOptions { slots: 2, nan_token: Some(bad), ..Default::default() });
        let ev = hold.together(&r, &std::iter::once(other.clone()).chain(faults(n)).collect::<Vec<_>>());
        for (i, ev) in ev[1..].iter().enumerate() {
            assert!(ev.len() == 1 && if i < 4 { no_numbers(ev) } else { too_many(ev) }, "{n} faults, the one at {i}: {ev:?}");
        }
        if ends {
            assert!(too_many(&ev[0]) && whole[0].starts_with(&emitted_tokens(&ev[0])), "{:?}", ev[0].last());
            assert_eq!(r.engine.stats().numeric_faults, 4);
            assert_failed_for_good(&r, 1 + n as u64);
        } else {
            assert_eq!(emitted_tokens(&ev[0]), whole[0]);
            assert_eq!((after_the_round(&r), r.engine.stats().numeric_faults), (Health::Ready, 3));
        }
    }
}

/// The engine gives up in the middle of a step that others were part of: whose text is complete with it has it, and hears
/// of no fault.
#[test]
fn whose_text_ends_with_the_last_step_of_an_engine_is_not_told_of_its_end() {
    let base = rig();
    let (prompt, bad) = (long_prompt(&base, 20), base.prompt("a completely different second request about foxes"));
    let whole = alone(None, &[fixed(&prompt, 20)]);
    let flags = Flags::default();
    let (r, hold) = held(RigOptions { slots: 8, after: Some(flags.hook()), ..Default::default() });
    for _ in 0..3 {
        (0..8).for_each(|slot| flags.set(slot, 0));
        assert!(no_numbers(&hold.together(&r, &[fixed(&bad, 5)])[0]));
        flags.0.lock().unwrap().due.clear();
    }
    // The one with the fault is the first entry of the step: the engine knows before it comes to the others.
    flags.set(0, bad.len() as Position + 7);
    // One token more for each: some step is the last one of one of them and leaves the next one short of one.
    let budgets: Vec<u32> = (6..13).collect();
    let requests: Vec<_> = std::iter::once(fixed(&bad, 20)).chain(budgets.iter().map(|&n| fixed(&prompt, n))).collect();
    let ev = hold.together(&r, &requests);
    assert!(no_numbers(&ev[0]), "{:?}", ev[0].last());
    assert!(matches!(flags.entries()[..], [.., (0, 2..)]), "{:?}", flags.entries());
    let mut ended = vec![];
    for (ev, &n) in ev[1..].iter().zip(&budgets) {
        let said = emitted_tokens(ev);
        assert!(whole[0].starts_with(&said));
        assert_eq!(finish_reason(ev).is_some(), said.len() == n as usize, "{} of {n} tokens: {:?}", said.len(), ev.last());
        assert!(finish_reason(ev).is_some() || too_many(ev), "{:?}", ev.last());
        ended.push(finish_reason(ev).is_some());
    }
    assert!(ended[0] && !ended[6] && ended.is_sorted_by(|a, b| a >= b), "{ended:?}");
    assert_eq!(r.engine.health(), Health::Failed);
}

/// §9.4: a non-finite logit is a fault from the first step on. No client is handed the token sampled
/// from it — a request for one token, which is what the warm-up step of `serve` runs, would report
/// nothing else — and the error says what it was also when the step went on to draft from it. An artifact with
/// which no request gets any further is found out by the fourth.
#[test]
fn non_finite_logits_are_a_fault_before_the_first_token() {
    for (dense, default_k) in [(None, 0), (None, 2), (Some(Variant::NATIVE), 0)] {
        let r = rig_with(RigOptions { dense, default_k, nan_norm: true, ..Default::default() });
        for (i, (temperature, budget)) in [(0.0, 1), (0.7, 1), (0.0, 9), (0.7, 9)].into_iter().enumerate() {
            let what = format!("K = {default_k}, T = {temperature}, {budget} tokens");
            assert_ne!(r.engine.health(), Health::Failed, "{what}");
            let mut req = fixed(&long_prompt(&r, 20), budget);
            (req.sampling.temperature, req.sampling.min_p) = (temperature, 0.05);
            let ev = events_of(r.engine.submit(req).unwrap());
            assert!(ev.len() == 1 && no_numbers(&ev), "{what}: {ev:?}");
            assert!(is_empty(&r, 0), "{what}");
            assert_eq!(r.engine.stats().numeric_faults, i as u64 + 1, "{what}");
        }
        // The engine gives up at the end of the fourth one's round, and there is nobody else to tell.
        assert_eq!(after_the_round(&r), Health::Failed);
        assert_failed_for_good(&r, 4);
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

/// C-7: a constraint that allows no token where the text stands, and has not ended it, fails its request:
/// after the tokens up to there, which are those of K = 0 wherever in a window the place is and whoever
/// samples. The engine, its other request and what both were lent are none the worse: the next request
/// takes the slot and the drafter, and finds the text in the prefix cache.
#[test]
fn c7_a_text_that_cannot_go_on_fails_its_request_alone() {
    let base = rig();
    let (prompt, other) = (long_prompt(&base, 60), base.prompt("a completely different second request about foxes"));
    let beside = emitted_tokens(&base.run(fixed(&other, 40)));
    // Free text of which the labels are certain, and nothing after so many tokens.
    let ends = |rule: Rule, at: usize| -> Rule { Arc::new(move |text| if text.len() == at { Next::of(|_| false) } else { rule(text) }) };
    let rule = form(5, 4, THIRD);
    let request = |rule: &Rule, logprobs| GenerateRequest { logprobs, ..under(rule, GenerateRequest::greedy(prompt.clone(), 80)).0 };
    let whole = emitted_tokens(&base.run(GenerateRequest { k: Some(0), ..request(&rule, None) }));
    let conversations = [[prompt.clone(), whole.clone()].concat(), [other.clone(), beside.clone()].concat()];
    let mut inside = 0;
    for at in [0, 1, 2, 3, 6, 9, 20, 33] {
        for (k, window, logprobs) in
            [(0, WindowLimits::V1, None), (2, WindowLimits::V1, Some(1)), (7, WindowLimits::for_k(7).unwrap(), None), (2, WindowLimits::V1, None)]
        {
            let why = format!("nothing after {at} tokens, K = {k}, logprobs {logprobs:?}");
            let on = Arc::new(AtomicBool::new(true));
            let (host, log) = directed(&conversations, proposals(&[(0, 0), (0, 0), (2, 2)]));
            let script = DraftScript::default();
            script.set(prompt.len(), &whole, &[[Right, Right]]);
            let o = RigOptions {
                slots: 2,
                default_k: k,
                window,
                head: HeadConfig { screen: at % 2 == 0, ..Default::default() },
                host: Some(host),
                pause_on: Some(armed(&on, prefill_start())),
                after: Some(script.hook()),
                ..Default::default()
            };
            let r = rig_with(o);
            let requests = [request(&ends(rule.clone(), at), logprobs), fixed(&other, 40)];
            let mut running = start_together(&r, &on, &requests).into_iter();
            let (failing, going) = (running.next().unwrap(), running.next().unwrap());
            let id = failing.id;
            let ev = events_of(failing);
            assert_eq!(emitted_tokens(&ev), whole[..at], "{why}");
            assert!(matches!(ev.last(), Some(Event::Failed(EngineError::Config(m))) if m.contains("allows no token")), "{why}: {ev:?}");
            let started = ev.iter().filter(|e| matches!(e, Event::Started { .. })).count();
            assert_eq!(started, (at > 0) as usize, "{why}");
            let last =
                ev.iter().rev().find_map(|e| if let Event::Tokens { ids, logprobs } = e { Some((ids.len(), logprobs.as_ref().map(Vec::len))) } else { None });
            assert!(last.is_none_or(|(n, l)| logprobs.is_none() == l.is_none() && l.is_none_or(|l| l == n)), "{why}: {last:?}");
            inside += last.is_some_and(|(n, _)| n > 1) as u32;
            assert_eq!(emitted_tokens(&events_of(going)), beside, "{why}");
            assert_eq!(r.engine.request_log(id).last(), Some(&RequestState::Done(DoneReason::Rejected)));
            let s = r.engine.stats();
            assert_eq!((s.failed, s.completed, s.active, s.generated_tokens), (1, 1, 0, 40 + at as u64), "{why}");
            assert_ne!(r.engine.health(), Health::Failed);
            // The same without the dead end, and once more beside it: two slots and two drafters.
            let again = [request(&rule, None), fixed(&other, 40)].map(|q| r.engine.submit(q).unwrap()).map(events_of);
            assert_eq!((emitted_tokens(&again[0]), emitted_tokens(&again[1])), (whole.clone(), beside.clone()), "{why}");
            let resumed = |ev: &[Event]| if let Event::Started { cached_tokens, .. } = ev[0] { cached_tokens } else { 0 };
            assert_eq!([resumed(&again[0]), resumed(&again[1])], [&prompt, &other].map(|p| p.len() as u32 - 1), "{why}");
            let begun = |i| log.of(i).iter().filter(|c| **c == Call::Begin).count();
            assert_eq!([begun(0), begun(1)], [2, 2], "{why}: the drafters");
        }
    }
    assert!(inside > 10, "{inside} texts ended inside a window");
}

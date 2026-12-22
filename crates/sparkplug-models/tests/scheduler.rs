//! S-1…S-9: what the engine's rounds and the queue promise to several requests at once
//! (ARCHITECTURE.md §7.3, ADR-003), at c4, c8 and c16 on the reference backend. The order of the
//! work is read from the spans the engine recorded, so nothing here depends on how long it took.
mod common;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::*;
use sparkplug_core::engine::{emitted_tokens, finish_reason, DoneReason, Event, FinishReason, GenerateRequest, Generation, RequestState as S};
use sparkplug_core::error::Rejected;
use sparkplug_core::ids::{RequestId, TokenId};
use sparkplug_core::sampler::SamplingParams;
use sparkplug_core::telemetry::SpanKind;
use sparkplug_core::StatePool;

/// What the engine ran from the end of one round of steps to the end of the next.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct Round {
    passes: Vec<Pass>,
    /// The requests of each step program, in the order the programs ran.
    programs: Vec<Vec<u64>>,
}

/// One prefill pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pass {
    request: u64,
    start: u64,
    rows: u64,
}

impl Round {
    fn streams(&self) -> Vec<u64> {
        self.programs.concat()
    }
}

/// Every round so far, in order. Passes that ran while nothing decoded count to the round of the next
/// step.
fn rounds(r: &Rig) -> Vec<Round> {
    let (mut cursor, mut spans) = (0, vec![]);
    let lost = r.engine.telemetry().ring.read_from(&mut cursor, &mut spans);
    assert_eq!(lost, 0, "the span ring is too small for this test");
    let (mut out, mut now, mut program) = (vec![], Round::default(), None);
    for s in &spans {
        match s.kind {
            SpanKind::PrefillChunk => now.passes.push(Pass { request: s.request, start: s.args[0], rows: s.args[1] }),
            SpanKind::FirstToken | SpanKind::DecodeStep => {
                // The entries of a program began and ended together.
                if program.replace((s.start_us, s.dur_us)) != Some((s.start_us, s.dur_us)) {
                    now.programs.push(vec![]);
                }
                now.programs.last_mut().unwrap().push(s.request);
            }
            SpanKind::BatchStep => {
                out.push(std::mem::take(&mut now));
                program = None;
            }
            _ => {}
        }
    }
    if now != Round::default() {
        out.push(now);
    }
    out
}

/// `(request, rows)` of every prefill pass.
fn passes(rounds: &[Round]) -> Vec<(u64, u64)> {
    rounds.iter().flat_map(|r| &r.passes).map(|p| (p.request, p.rows)).collect()
}

/// What a prefill pass costs whatever its length, in rows (ARCHITECTURE.md §7.3).
const PASS: u64 = 192;

/// What a stream is promised: a step in every round from its first to its last. Between two of them the
/// engine runs one prefill pass of at most `limit` rows, or several short ones that together are worth no
/// more, and no more step programs than there are for the others.
fn assert_fair(rounds: &[Round], limit: u64) {
    let everyone: BTreeSet<u64> = rounds.iter().flat_map(Round::streams).collect();
    for id in everyone {
        let steps: Vec<usize> = rounds.iter().map(|r| r.streams().iter().filter(|&&x| x == id).count()).collect();
        let (first, last) = (steps.iter().position(|&n| n > 0).unwrap(), steps.iter().rposition(|&n| n > 0).unwrap());
        assert!(steps[first..=last].iter().all(|&n| n == 1), "request {id} has other turns than the rest: {steps:?}");
    }
    for w in rounds.windows(2) {
        let at = |r: &Round, id: u64| r.programs.iter().position(|p| p.contains(&id));
        let waited = w[0].streams().into_iter().filter_map(|id| Some((id, at(&w[0], id)?, at(&w[1], id)?)));
        for (id, before, after) in waited {
            let (programs, others) = (w[0].programs.len() - 1 - before + after, w[0].programs.len().max(w[1].programs.len()) - 1);
            assert!(programs <= others, "request {id} waited for {programs} programs, and there are {others} others: {w:?}");
            let passes = &w[1].passes;
            assert!(passes.iter().all(|p| p.rows <= limit), "request {id} waited for a pass of more than {limit} rows: {passes:?}");
            let worth: u64 = passes.iter().map(|p| p.rows + PASS).sum();
            assert!(passes.len() <= 1 || worth <= limit, "request {id} waited for {} prefill passes: {passes:?}", passes.len());
        }
    }
}

/// A prompt of exactly `n` tokens that shares no cached prefix with that of another `i`.
fn distinct(r: &Rig, i: usize, n: usize) -> Vec<TokenId> {
    let mut p = r.prompt(&format!("{i}: conversation number {i}. "));
    p.extend_from_slice(&long_prompt(r, n)[1..]);
    p.truncate(n);
    p
}

/// `q` with tokens drawn by the host.
fn sampled(q: GenerateRequest, seed: u64) -> GenerateRequest {
    GenerateRequest { sampling: SamplingParams { temperature: 0.8, top_p: 0.9, seed, ..Default::default() }, ..q }
}

/// What each request emits when nothing runs beside it, at K = 0.
fn alone(requests: &[GenerateRequest]) -> Vec<Vec<TokenId>> {
    let r = rig();
    requests.iter().map(|q| emitted_tokens(&r.run(q.clone()))).collect()
}

/// Submits `requests` and lets the engine go, then checks that each gets the answer it gets alone.
fn answers(r: &Rig, go: impl FnOnce(&Rig), requests: &[GenerateRequest]) {
    let gs: Vec<_> = requests.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
    go(r);
    for (i, (g, want)) in gs.into_iter().zip(alone(requests)).enumerate() {
        assert_eq!(emitted_tokens(&g.collect_blocking()), want, "request {i}");
    }
}

/// A stream held in its first step, so that what is submitted next arrives while it decodes; `go` lets
/// the engine run on.
fn held_stream(o: RigOptions, budget: u32) -> (Rig, Generation, impl FnOnce(&Rig)) {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { pause_on: Some(armed(&on, decode_start())), ..o });
    let g = r.engine.submit(fixed(&r.prompt("the stream that was here first"), budget)).unwrap();
    r.gate.wait_paused();
    let go = move |r: &Rig| {
        on.store(false, Ordering::SeqCst);
        r.gate.release();
    };
    (r, g, go)
}

/// S-1 (P1-4): a stream goes on while seven long prompts are read. Between two of its tokens there
/// is one short pass at most, whoever it is for, and every answer is the one its request gets alone.
#[test]
fn s1_a_stream_waits_for_one_short_pass_between_two_tokens() {
    for k in [0, 2] {
        let (r, stream, go) = held_stream(RigOptions { slots: 8, default_k: k, interleaved_prefill_rows: Some(48), ..Default::default() }, 90);
        let requests: Vec<_> = (0..7).map(|i| fixed(&distinct(&r, i, 100 + 30 * i), 40)).collect();
        answers(&r, go, &requests);
        assert_eq!(emitted_tokens(&stream.collect_blocking()), alone(&[fixed(&r.prompt("the stream that was here first"), 90)])[0]);
        let rounds = rounds(&r);
        assert_fair(&rounds, 48);
        // 1 pass for the stream; the prompts of 100 … 280 tokens take 3, 3, 4, 4, 5, 6 and 6.
        assert_eq!(passes(&rounds).len(), 1 + 31);
        assert!(rounds.iter().any(|r| r.programs.len() == 1 && r.programs[0].len() == 8), "the eight never decoded together");
    }
}

/// S-2: a prompt that keeps nobody waiting is read in full passes — a lone request's, and the rest of
/// one once the last stream beside it has ended.
#[test]
fn s2_a_prompt_that_keeps_nobody_waiting_is_read_in_full_passes() {
    let o = || RigOptions { slots: 2, max_prefill_rows: 256, interleaved_prefill_rows: Some(32), ..Default::default() };
    let r = rig_with(o());
    // All but the last token, which is the first step's.
    r.run(fixed(&distinct(&r, 0, 600), 4));
    assert_eq!(passes(&rounds(&r)), [(1, 256), (1, 256), (1, 87)]);

    // The stream has one more step to go when the second request is admitted.
    let (r, stream, go) = held_stream(o(), 2);
    let second = r.engine.submit(fixed(&distinct(&r, 0, 600), 2)).unwrap();
    go(&r);
    stream.collect_blocking();
    second.collect_blocking();
    let of_second: Vec<_> = passes(&rounds(&r)).into_iter().filter(|p| p.0 == 2).map(|p| p.1).collect();
    assert_eq!(of_second, [32, 256, 256, 55]);
    // Never more than what a pass may hold, whatever the shorter limit says.
    let (r, stream, go) = held_stream(RigOptions { max_prefill_rows: 64, interleaved_prefill_rows: Some(512), slots: 2, ..Default::default() }, 30);
    let second = r.engine.submit(fixed(&distinct(&r, 0, 150), 2)).unwrap();
    go(&r);
    stream.collect_blocking();
    second.collect_blocking();
    assert_eq!(passes(&rounds(&r))[1..], [(2, 64), (2, 64), (2, 21)]);

    // And one pass at a time, though three of these would fit: whoever gets a first token is a stream
    // from then on, and waits like one.
    let on = Arc::new(AtomicBool::new(true));
    let pause_on = Some(armed(&on, prefill_start()));
    let r = rig_with(RigOptions { slots: 8, max_prefill_rows: 640, interleaved_prefill_rows: Some(400), pause_on, ..Default::default() });
    let mut gs = vec![r.engine.submit(fixed(&distinct(&r, 0, 1_000), 2)).unwrap()];
    r.gate.wait_paused();
    gs.extend((1..8).map(|i| r.engine.submit(fixed(&distinct(&r, i, 13), 2)).unwrap()));
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    gs.into_iter().for_each(|g| drop(g.collect_blocking()));
    let rounds = rounds(&r);
    assert_fair(&rounds, 400);
    assert_eq!(passes(&rounds)[..3], [(1, 640), (2, 12), (1, 359)]);
}

/// S-3: a short prompt does not wait for the whole of a long one ahead of it, and the short ones
/// that keep coming do not stop the long one.
#[test]
fn s3_a_short_prompt_passes_a_long_one_without_stopping_it() {
    let (r, stream, go) = held_stream(RigOptions { slots: 8, interleaved_prefill_rows: Some(32), ..Default::default() }, 120);
    let long = r.engine.submit(fixed(&distinct(&r, 0, 640), 2)).unwrap();
    let short: Vec<_> = (1..7).map(|i| r.engine.submit(fixed(&distinct(&r, i, 30), 2)).unwrap()).collect();
    let (long_id, short_ids) = (long.id.0, short.iter().map(|g| g.id.0).collect::<Vec<_>>());
    go(&r);
    long.collect_blocking();
    short.into_iter().for_each(|g| drop(g.collect_blocking()));
    stream.collect_blocking();
    let order: Vec<u64> = passes(&rounds(&r)).iter().map(|p| p.0).skip(1).collect();
    for (n, id) in short_ids.iter().enumerate() {
        let at = order.iter().position(|x| x == id).unwrap();
        let before = order[..at].iter().filter(|&&x| x == long_id).count();
        assert!(before <= n + 1, "short prompt {n} waited for {before} passes of the long one: {order:?}");
    }
    let until = order.iter().rposition(|&x| x == long_id).unwrap();
    assert!(order[..until].windows(2).all(|w| w.contains(&long_id)), "the long prompt lost two turns in a row: {order:?}");
}

/// S-4: prompts of one length that arrive together get their first tokens one after the other in
/// the order they came, not all of them at the end.
#[test]
fn s4_equal_prompts_are_read_one_after_the_other() {
    let (r, stream, go) = held_stream(RigOptions { slots: 5, interleaved_prefill_rows: Some(32), ..Default::default() }, 60);
    let gs: Vec<_> = (0..4).map(|i| r.engine.submit(fixed(&distinct(&r, i, 200), 2)).unwrap()).collect();
    let ids: Vec<u64> = gs.iter().map(|g| g.id.0).collect();
    go(&r);
    gs.into_iter().for_each(|g| drop(g.collect_blocking()));
    stream.collect_blocking();
    let mut order: Vec<u64> = passes(&rounds(&r)).iter().map(|p| p.0).skip(1).collect();
    assert_eq!(order.len(), 4 * 7);
    order.dedup();
    assert_eq!(order, ids);
}

/// A stream that decodes round by round as the test says, so that what others do meanwhile can be
/// looked at.
struct Ticks {
    r: Rig,
    stream: Generation,
    on: Arc<AtomicBool>,
}

impl Ticks {
    /// The engine stands in the first step of the stream.
    fn new(o: RigOptions) -> Ticks {
        let on = Arc::new(AtomicBool::new(true));
        let r = rig_with(RigOptions { pause_on: Some(armed(&on, decode_start())), ..o });
        let stream = r.engine.submit(fixed(&r.prompt("the stream that was here first"), 60)).unwrap();
        r.gate.wait_paused();
        Ticks { r, stream, on }
    }

    fn submit(&self, q: GenerateRequest) -> Generation {
        self.r.engine.submit(q).unwrap()
    }

    /// One step of the stream, and what the engine does until the next one.
    fn tick(&self) {
        self.r.gate.release();
        self.r.gate.wait_paused();
    }

    fn state(&self, id: RequestId) -> S {
        self.r.engine.request_log(id).last().copied().unwrap()
    }

    /// Lets the engine run on, and the stream to its end.
    fn go(self) -> Rig {
        self.on.store(false, Ordering::SeqCst);
        self.r.gate.release();
        assert_eq!(finish_reason(&self.stream.collect_blocking()), Some(FinishReason::Length));
        self.r
    }
}

/// S-5: a request whose client leaves while others have the prefill passes ends in the next round, and
/// its slot goes to the next in line: it need not get a turn first.
#[test]
fn s5_a_cancelled_request_leaves_without_a_prefill_turn() {
    let t = Ticks::new(RigOptions { slots: 3, interleaved_prefill_rows: Some(32), ..Default::default() });
    let first = t.submit(fixed(&distinct(&t.r, 1, 600), 2));
    let waits = t.submit(fixed(&distinct(&t.r, 2, 600), 2));
    let next = t.submit(fixed(&distinct(&t.r, 3, 30), 2));
    t.tick();
    t.tick();
    assert_eq!((t.state(first.id), t.state(waits.id), t.state(next.id)), (S::Prefilling, S::Prefilling, S::Queued));
    waits.cancel();
    t.tick();
    t.tick();
    assert_eq!(t.state(waits.id), S::Done(DoneReason::Cancelled));
    assert_eq!(t.state(first.id), S::Prefilling, "the first is still at its prompt");
    assert_ne!(t.state(next.id), S::Queued, "the slot did not go to the next in line");
    assert!(!passes(&rounds(&t.r)).iter().any(|p| p.0 == waits.id.0), "it had no turn");
    let _r = t.go();
    assert_eq!(finish_reason(&waits.collect_blocking()), Some(FinishReason::Cancelled));
    for g in [first, next] {
        assert_eq!(finish_reason(&g.collect_blocking()), Some(FinishReason::Length));
    }
}

/// S-6 (P1-5): requests that arrive together are taken as long as the free slots and the queue hold
/// them, however long the engine is busy with the first one; only one more is refused.
#[test]
fn s6_a_burst_fills_the_slots_and_the_queue_before_anyone_is_refused() {
    const CAPACITY: usize = 8;
    for (slots, max_concurrency) in [(4, 4), (8, 8), (16, 16), (4, 2), (2, 8)] {
        let on = Arc::new(AtomicBool::new(true));
        let r = rig_with(RigOptions {
            slots,
            max_concurrency: Some(max_concurrency),
            queue_capacity: CAPACITY,
            pause_on: Some(armed(&on, prefill_start())),
            ..Default::default()
        });
        let at_once = slots.min(max_concurrency) as usize;
        let q = fixed(&r.prompt("one of many that arrive together"), 3);
        let mut gs = vec![r.engine.submit(q.clone()).unwrap()];
        // The engine is in its first prefill pass: it takes nothing from the queue until that ends.
        r.gate.wait_paused();
        for i in 1..at_once + CAPACITY {
            gs.push(r.engine.submit(q.clone()).unwrap_or_else(|e| panic!("request {i} of a burst on {at_once} slots: {e}")));
        }
        assert!(matches!(r.engine.submit(q.clone()), Err(Rejected::QueueFull)));
        let st = r.engine.stats();
        assert_eq!((st.active, st.queued as usize, st.rejected_queue_full), (1, at_once + CAPACITY - 1, 1));
        on.store(false, Ordering::SeqCst);
        r.gate.release();
        for g in gs {
            assert_eq!(finish_reason(&g.collect_blocking()), Some(FinishReason::Length));
        }
        let st = r.engine.stats();
        assert_eq!((st.max_active as usize, st.active, st.queued), (at_once, 0, 0));
    }
}

/// S-7 (P1-5): as many clients as there are slots and places in the queue, each with one request at a
/// time, are never refused: also not when they come back the moment their last answer ended.
#[test]
fn s7_a_closed_loop_of_slots_plus_queue_is_never_refused() {
    const CAPACITY: usize = 3;
    for slots in [4u32, 8, 16] {
        let r = rig_with(RigOptions { slots, max_concurrency: Some(slots), queue_capacity: CAPACITY, ..Default::default() });
        let q = fixed(&r.prompt("again"), 2);
        std::thread::scope(|sc| {
            for client in 0..slots as usize + CAPACITY {
                let (engine, q) = (&r.engine, &q);
                sc.spawn(move || {
                    for i in 0..40 {
                        let mut g = engine.submit(q.clone()).unwrap_or_else(|e| panic!("request {i} of client {client} on {slots} slots: {e}"));
                        // Not a moment later than the last event.
                        while !matches!(g.next_blocking(), Some(Event::Finished { .. })) {}
                    }
                });
            }
        });
        assert_eq!(r.engine.stats().rejected_queue_full, 0);
    }
}

/// S-8: a closed loop of slots + queue clients with mixed traffic at c4, c8 and c16, with and without
/// drafts: short and long prompts, a document many ask about, sampled answers, and clients that
/// disconnect, cancel at once or cancel in mid-answer. Every answer is the one its request gets alone,
/// or its beginning; every stream has its turns, nobody is refused, and nothing is left behind.
#[test]
fn s8_mixed_traffic_at_c4_c8_and_c16() {
    std::thread::scope(|sc| {
        for (slots, k) in [(4, 0), (4, 2), (8, 0), (8, 2), (16, 0), (16, 2)] {
            sc.spawn(move || mixed_traffic(slots, k));
        }
    });
}

fn mixed_traffic(slots: u32, k: u8) {
    const CAPACITY: usize = 4;
    const LIMIT: u32 = 32;
    const ROUNDS: usize = 10;
    let r = rig_with(RigOptions {
        slots,
        max_concurrency: Some(slots),
        queue_capacity: CAPACITY,
        default_k: k,
        interleaved_prefill_rows: Some(LIMIT),
        ..Default::default()
    });
    let document = distinct(&r, 99, 260);
    let about = |i: usize| [document.clone(), r.prompt(&format!("question {i}"))[1..].to_vec()].concat();
    let traffic: Vec<GenerateRequest> = vec![
        fixed(&distinct(&r, 0, 24), 24),
        fixed(&distinct(&r, 1, 330), 5),
        fixed(&about(0), 9),
        sampled(fixed(&distinct(&r, 2, 40), 14), 72),
        fixed(&distinct(&r, 3, 70), 17),
        fixed(&about(1), 12),
        fixed(&distinct(&r, 4, 500), 3),
        sampled(fixed(&distinct(&r, 5, 150), 14), 75),
        fixed(&distinct(&r, 6, 33), 1),
    ];
    let truth = alone(&traffic);
    let clients = slots as usize + CAPACITY;
    let all = (clients * ROUNDS) as u64;
    std::thread::scope(|sc| {
        for client in 0..clients {
            let (engine, traffic, truth) = (&r.engine, &traffic, &truth);
            sc.spawn(move || {
                for round in 0..ROUNDS {
                    let i = (client * 4 + round) % traffic.len();
                    let what = format!("client {client}, round {round}, request {i} at c{slots}, K = {k}");
                    let mut g = engine.submit(traffic[i].clone()).unwrap_or_else(|e| panic!("{what}: {e}"));
                    let mut events = vec![];
                    // Three times in ten the client does not stay to the end.
                    let leaves = match (client + round) % 10 {
                        3 => {
                            // Disconnected. Its place is taken until the engine has noticed.
                            let id = g.id;
                            drop(g);
                            while !matches!(engine.request_log(id).last(), Some(S::Done(_))) {
                                std::thread::sleep(Duration::from_micros(200));
                            }
                            continue;
                        }
                        6 => true,
                        8 => {
                            events.extend(g.next_blocking());
                            events.extend(g.next_blocking());
                            true
                        }
                        _ => false,
                    };
                    if leaves {
                        g.cancel();
                    }
                    events.extend(std::iter::from_fn(|| g.next_blocking()));
                    let got = emitted_tokens(&events);
                    match finish_reason(&events) {
                        Some(FinishReason::Length) => assert_eq!(got, truth[i], "{what}"),
                        Some(FinishReason::Cancelled) if leaves => assert!(truth[i].starts_with(&got), "{what}: {got:?}"),
                        other => panic!("{what}: {other:?}"),
                    }
                }
            });
        }
    });
    assert_fair(&rounds(&r), LIMIT as u64);
    let st = r.engine.stats();
    assert_eq!((st.submitted, st.completed + st.cancelled, st.failed, st.rejected_queue_full), (all, all, 0, 0), "{st:?}");
    assert!(st.cancelled <= all * 3 / 10 + 3, "{st:?}");
    assert!((slots / 2 + 1..=slots).contains(&st.max_active), "hardly concurrent, or more than there are slots: {st:?}");
    assert_eq!((st.active, st.queued, r.pool.stats().slots_leased), (0, 0, 0));
}

/// S-9: short prompts that arrive together — follow-up turns whose history is cached — share a round, as
/// many as are worth one long pass. At one a round, the last of them would wait for a step of every
/// stream once for each prompt ahead of it.
#[test]
fn s9_short_prompts_that_arrive_together_share_a_round() {
    for (slots, shares) in [(4, vec![3]), (8, vec![5, 2]), (16, vec![5, 5, 5])] {
        let (r, stream, go) = held_stream(RigOptions { slots, max_concurrency: Some(slots), default_k: 2, ..Default::default() }, 60);
        // Five passes of 11 rows are worth 1,015 of the 1,024.
        let requests: Vec<_> = (1..slots as usize).map(|i| fixed(&distinct(&r, i, 12), 20)).collect();
        answers(&r, go, &requests);
        stream.collect_blocking();
        let rounds = rounds(&r);
        assert_fair(&rounds, 1_024);
        // Without the first round, which read the stream's own prompt.
        let shared: Vec<usize> = rounds[1..].iter().map(|r| r.passes.len()).filter(|&n| n > 0).collect();
        assert_eq!(shared, shares, "at c{slots}");
    }
}

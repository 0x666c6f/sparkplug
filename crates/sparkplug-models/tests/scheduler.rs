//! S-1…S-17: what the engine's rounds and the queue promise to several requests at once
//! (ARCHITECTURE.md §7.3, ADR-003), at c4, c8 and c16 on the reference backend. The order of the
//! work is read from the spans the engine recorded, so nothing here depends on how long it took.
mod common;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use sparkplug_core::backend::SPK_STEP_ROWS;
use sparkplug_core::engine::{emitted_tokens, finish_reason, DoneReason, Event, FinishReason, GenerateRequest, Generation, RequestState as S, Usage};
use sparkplug_core::error::Rejected;
use sparkplug_core::ids::{RecipeId, RequestId, TokenId};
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

/// One prompt segment in a prefill pass.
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

/// `(request, rows)` of every prefill segment.
fn passes(rounds: &[Round]) -> Vec<(u64, u64)> {
    rounds.iter().flat_map(|r| &r.passes).map(|p| (p.request, p.rows)).collect()
}

/// Every stream gets a step per round, with at most one shared budget of prefill
/// rows between steps and no more step programs than the others need.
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
            let rows: u64 = passes.iter().map(|p| p.rows).sum();
            assert!(rows <= limit, "request {id} waited for {rows} rows with a limit of {limit}: {passes:?}");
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

fn usage(events: &[Event]) -> Usage {
    events.iter().find_map(|e| if let Event::Finished { usage, .. } = e { Some(*usage) } else { None }).expect("a finished request")
}

/// Submits `requests` and lets the engine go, then checks that each gets the answer it gets alone.
/// Returns what the engine says of each.
fn answers(r: &Rig, go: impl FnOnce(&Rig), requests: &[GenerateRequest]) -> Vec<(u64, Usage)> {
    let gs: Vec<_> = requests.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
    go(r);
    let truth = alone(requests);
    let check = |((i, g), want): ((usize, Generation), Vec<TokenId>)| {
        let (id, events) = (g.id.0, g.collect_blocking());
        assert_eq!(emitted_tokens(&events), want, "request {i}");
        (id, usage(&events))
    };
    gs.into_iter().enumerate().zip(truth).map(check).collect()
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
        // The stream's pass, then 1,323 prompt rows in passes of 48.
        assert_eq!(r.engine.stats().prefill_passes, 1 + 1_323u64.div_ceil(48));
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

    // Without a stream, the short prompts and the long one's remainder fit one full pass.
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
    let mut expected = vec![(1, 640)];
    expected.extend((2..=8).map(|id| (id, 12)));
    expected.push((1, 359));
    assert_eq!(passes(&rounds), expected);
    assert_eq!(r.engine.stats().prefill_passes, 2);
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
    let rounds = rounds(&r);
    let reads_long = |r: &Round| r.passes.iter().any(|p| p.request == long_id);
    let until = rounds.iter().rposition(reads_long).unwrap();
    assert!(rounds[1..=until].windows(2).all(|w| w.iter().any(reads_long)), "the long prompt lost two rounds in a row: {order:?}");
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
    assert_eq!(r.engine.stats().prefill_passes, 1 + (4 * 199u64).div_ceil(32));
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
/// them, however long the engine is busy with the first one; only one more is refused. The counters
/// never show more active ones than slots, nor more waiting ones than the queue holds.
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
            sc.spawn(move || mixed_traffic(slots, k, 0));
        }
    });
}

/// `layered`: the rows of a pass that is cut between the blocks, over a model that has six; 0: none is.
fn mixed_traffic(slots: u32, k: u8, layered: u32) {
    const CAPACITY: usize = 4;
    const LIMIT: u32 = 32;
    const ROUNDS: usize = 10;
    let r = rig_with(RigOptions {
        slots,
        max_concurrency: Some(slots),
        queue_capacity: CAPACITY,
        default_k: k,
        interleaved_prefill_rows: Some(LIMIT),
        layered_prefill_rows: layered,
        artifact: (layered > 0).then(|| six_blocks(RecipeId::W25_INT4_MXFP8)),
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
    let truth = if layered > 0 { whole(&traffic) } else { alone(&traffic) };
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
    let rounds = rounds(&r);
    assert_fair(&rounds, LIMIT.max(layered) as u64);
    let cut = rounds.iter().any(|r| r.passes.iter().any(|p| p.rows == 0));
    assert_eq!(cut, layered > 0, "whether a pass came in parts");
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
    for slots in [4, 8, 16] {
        let (r, stream, go) = held_stream(RigOptions { slots, max_concurrency: Some(slots), default_k: 2, ..Default::default() }, 60);
        // All the short prompts together fit in one pass, even beyond the decode entry limit.
        let requests: Vec<_> = (1..slots as usize).map(|i| fixed(&distinct(&r, i, 12), 20)).collect();
        answers(&r, go, &requests);
        stream.collect_blocking();
        let rounds = rounds(&r);
        assert_fair(&rounds, 1_024);
        // Without the first round, which read the stream's own prompt.
        let shared: Vec<usize> = rounds[1..].iter().map(|r| r.passes.len()).filter(|&n| n > 0).collect();
        assert_eq!(shared, [slots as usize - 1], "at c{slots}");
        assert_eq!(r.engine.stats().prefill_passes, 2);
    }
}

/// S-10: sixteen streams take their steps together, while some end and others come
/// from the queue: nobody has two steps to another's one, and nobody waits for more programs than the
/// others need for one step each. Those that the host samples take no program more: they share them with the
/// rest. Some that run without the drafter need programs of their own.
#[test]
fn s10_sixteen_streams_advance_together() {
    type Other = fn(GenerateRequest, u64) -> GenerateRequest;
    let (host, plain): (Other, Other) = (sampled, |q, _| GenerateRequest { k: Some(0), ..q });
    for (k, other, step_batch, most) in [
        (0, None, 16, 1),
        (2, None, 16, 1),
        (0, Some(host), 16, 1),
        (2, Some(host), 16, 1),
        (2, Some(plain), 16, 2),
        (2, None, 8, 2),
        (2, Some(host), 8, 2),
        (2, Some(plain), 8, 3),
    ] {
        // As many rows as on the device. With more, one program is not always the cheaper way: in the round in which one
        // prefill pass has brought in the others, only the stream has drafts, and all would get windows as long as its own.
        let program_rows = Some(SPK_STEP_ROWS);
        let o = RigOptions { slots: 16, max_concurrency: Some(16), queue_capacity: 8, default_k: k, step_batch, program_rows, ..Default::default() };
        let (r, stream, go) = held_stream(o, 30);
        let request = |i: usize| {
            let q = fixed(&distinct(&r, i, 12 + 5 * i), 20 + 3 * (i as u32 * 7 % 11));
            match other {
                Some(other) if i % 5 > 1 => other(q, i as u64),
                _ => q,
            }
        };
        answers(&r, go, &(1..24).map(request).collect::<Vec<_>>());
        stream.collect_blocking();
        let rounds = rounds(&r);
        assert_fair(&rounds, 1_024);
        let sizes = |r: &Round| r.programs.iter().map(Vec::len).collect::<Vec<_>>();
        let full = rounds.iter().filter(|r| r.streams().len() == 16).count();
        assert!(full > 10, "K = {k}: sixteen decoded together in {full} rounds");
        let (programs, fewest) = (|r: &Round| r.programs.len(), |n: usize| n.div_ceil(step_batch as usize));
        assert_eq!(rounds.iter().map(programs).max(), Some(most), "K = {k}, batch {step_batch}: the most programs of a round");
        assert!(rounds.iter().any(|r| programs(r) == most && r.streams().len() == 16), "K = {k}, batch {step_batch}: with all sixteen");
        if most == fewest(16) {
            assert!(rounds.iter().all(|r| programs(r) == fewest(r.streams().len())), "K = {k}, batch {step_batch}: more programs than have to be");
        }
        if other.is_none() {
            // Full ones first.
            let want = |n: usize| (0..n).step_by(step_batch as usize).map(|i| (n - i).min(step_batch as usize)).collect::<Vec<_>>();
            assert!(rounds.iter().all(|r| sizes(r) == want(r.streams().len())), "K = {k}: {:?}", rounds.iter().map(sizes).collect::<Vec<_>>());
        }
    }
}

/// S-11: requests that arrive together with one document read it once. The first one reads it and the
/// others wait for that; each then reads its own question. Prompts that are the same altogether take one
/// reading and no more, and a longer conversation goes on from where a shorter one ends.
#[test]
fn s11_a_document_many_ask_about_is_read_once() {
    for (n, k, busy) in [(4, 0, false), (4, 2, true), (8, 2, false), (16, 0, true), (16, 2, false)] {
        // Beside a stream that decodes on, and once the engine has nothing else to do.
        let slots = n as u32 + busy as u32;
        let o = RigOptions { slots: slots.min(16), max_concurrency: Some(16), queue_capacity: 16, default_k: k, ..Default::default() };
        let (r, stream, go) = held_stream(o, if busy { 60 } else { 1 });
        let document = distinct(&r, 0, 600);
        let about = |i: usize| [document.clone(), distinct(&r, i + 1, 9 + i)[1..].to_vec()].concat();
        let requests: Vec<_> = (0..n).map(|i| fixed(&about(i), 6 + i as u32 % 5)).collect();
        let done = answers(&r, go, &requests);
        stream.collect_blocking();
        let what = format!("{n} requests, K = {k}, busy: {busy}");
        // The grid position before the first token they do not share.
        let at = 576;
        assert_eq!(done.iter().map(|d| d.1.cached_tokens).collect::<Vec<_>>(), [vec![0], vec![at as u32; n - 1]].concat(), "{what}");
        let rounds = rounds(&r);
        assert_fair(&rounds, 1_024);
        let of = |id: u64| rounds.iter().flat_map(|r| &r.passes).filter(|p| p.request == id).map(|p| (p.start, p.rows)).collect::<Vec<_>>();
        for (i, ((id, _), q)) in done.iter().zip(&requests).enumerate() {
            let own = (at, q.prompt.len() as u64 - 1 - at);
            assert_eq!(of(*id), if i == 0 { vec![(0, at), own] } else { vec![own] }, "{what}: request {i}");
        }
    }
}

#[test]
fn s11_prompts_that_hold_one_another_are_read_once() {
    for k in [0, 2] {
        let (r, stream, go) = held_stream(RigOptions { slots: 8, default_k: k, ..Default::default() }, 1);
        let whole = distinct(&r, 0, 900);
        // The same prompt three times, two that go on from it, one inside it, and one that shares less than
        // is worth waiting for.
        let requests: Vec<_> = [500, 500, 500, 700, 900, 300, 150].iter().map(|&n| fixed(&whole[..n], 5)).collect();
        let done = answers(&r, go, &requests);
        stream.collect_blocking();
        // A repeat starts with its first step, at the checkpoint before the prompt's last token, and so does
        // what goes on from there; the one inside starts on the grid; the last one reads its own.
        assert_eq!(done.iter().map(|d| d.1.cached_tokens).collect::<Vec<_>>(), [0, 499, 499, 499, 699, 256, 0], "K = {k}");
        let read: u64 = passes(&rounds(&r)).iter().filter(|p| p.0 != 1).map(|p| p.1).sum();
        assert_eq!(read, 499 + 200 + 200 + 43 + 149, "K = {k}");
    }
}

/// S-12: whoever waits for a document does not depend on the client whose request reads it. When that
/// one leaves, the next in line reads on from where it was; one that leaves while it waits is gone at
/// once.
#[test]
fn s12_when_a_reader_leaves_the_next_one_reads_on() {
    for k in [0, 2] {
        let t = Ticks::new(RigOptions { slots: 6, interleaved_prefill_rows: Some(64), default_k: k, ..Default::default() });
        let document = distinct(&t.r, 0, 600);
        let about = |i: usize| fixed(&[document.clone(), distinct(&t.r, i, 20)[1..].to_vec()].concat(), 8);
        let truth = alone(&[about(2), about(4)]);
        let gs: Vec<_> = (1..=4).map(|i| t.submit(about(i))).collect();
        // Admitted in the first round, and three passes since.
        (0..3).for_each(|_| t.tick());
        let states = || gs.iter().map(|g| t.state(g.id)).collect::<Vec<_>>();
        assert_eq!(states(), [S::Prefilling, S::Admitted, S::Admitted, S::Admitted]);
        assert_eq!(t.r.pool.stats().slots_leased, 2, "who waits has no slot yet");
        gs[2].cancel();
        t.tick();
        assert_eq!(states(), [S::Prefilling, S::Admitted, S::Done(DoneReason::Cancelled), S::Admitted]);
        gs[0].cancel();
        t.tick();
        assert_eq!(states(), [S::Done(DoneReason::Cancelled), S::Prefilling, S::Done(DoneReason::Cancelled), S::Admitted]);
        let r = t.go();
        let events: Vec<_> = gs.into_iter().map(|g| g.collect_blocking()).collect();
        assert_eq!([emitted_tokens(&events[1]), emitted_tokens(&events[3])], truth[..], "K = {k}");
        // The first had read four passes; the second goes on there, and the fourth has all of it.
        assert_eq!([usage(&events[1]), usage(&events[3])].map(|u| u.cached_tokens), [256, 576], "K = {k}");
        assert_fair(&rounds(&r), 64);
        assert_eq!(r.pool.stats().slots_leased, 0);
    }
}

/// S-13: a client that stops reading its stream holds up nobody. Its request takes no more steps once
/// the stream is full, and goes on where it was when the client reads again.
#[test]
fn s13_a_client_that_does_not_read_holds_up_nobody() {
    // What a stream holds before its request stops: all but two of its 4,096 places.
    const FULL: usize = 4_094;
    let o = || RigOptions { slots: 2, max_context: 4_096, ..Default::default() };
    let r = rig_with(o());
    let (deaf, other) = (fixed(&r.prompt(""), 4_096), fixed(&distinct(&r, 1, 40), 20));
    let mut g = r.engine.submit(deaf.clone()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    while g.events.len() < FULL {
        assert!(Instant::now() < deadline, "{} events", g.events.len());
        std::thread::sleep(Duration::from_millis(5));
    }
    let before = r.engine.stats().steps;
    let answer = r.run(other.clone());
    assert_eq!(finish_reason(&answer), Some(FinishReason::Length));
    assert_eq!((r.engine.stats().steps - before, g.events.len()), (19, FULL), "only the other stream took steps");
    let events: Vec<_> = std::iter::from_fn(|| g.next_blocking()).collect();
    assert_eq!((emitted_tokens(&events).len(), finish_reason(&events)), (4_096, Some(FinishReason::Length)));
    // What a client that reads gets.
    let r = rig_with(o());
    let listens = r.engine.submit(deaf).unwrap();
    assert_eq!(emitted_tokens(&r.run(other)), emitted_tokens(&answer));
    assert_eq!(emitted_tokens(&listens.collect_blocking()), emitted_tokens(&events));
}

/// What each request emits over the model of `six_blocks` when nothing runs beside it and no pass is cut.
fn whole(requests: &[GenerateRequest]) -> Vec<Vec<TokenId>> {
    let r = rig_with(RigOptions { artifact: Some(six_blocks(RecipeId::W25_INT4_MXFP8)), ..Default::default() });
    requests.iter().map(|q| emitted_tokens(&r.run(q.clone()))).collect()
}

/// Passes of up to 512 rows in parts, each worth `part` rows, over a model that can be cut in six.
fn layered(part: u32) -> RigOptions {
    let artifact = Some(six_blocks(RecipeId::W25_INT4_MXFP8));
    RigOptions { slots: 4, interleaved_prefill_rows: Some(part), layered_prefill_rows: 512, artifact, ..Default::default() }
}

/// `(request, rows)` of the prefill segments of each round that has any, by request.
fn by_round(rounds: &[Round]) -> Vec<Vec<(u64, u64)>> {
    let of = |r: &Round| {
        let mut segments: Vec<_> = r.passes.iter().map(|p| (p.request, p.rows)).collect();
        segments.sort_unstable();
        segments
    };
    rounds.iter().map(of).filter(|p| !p.is_empty()).collect()
}

/// S-14: with `layered_prefill_rows`, one pass reads what would have taken several, in as many parts, and the streams
/// have a step after each. Its rows count when it has ended.
#[test]
fn s14_the_streams_have_a_step_after_each_part_of_a_pass() {
    for k in [0, 2] {
        // 258 rows: six passes of 48, or six parts.
        let (r, stream, go) = held_stream(RigOptions { default_k: k, ..layered(48) }, 60);
        let requests = [fixed(&distinct(&r, 0, 200), 6), fixed(&distinct(&r, 1, 60), 6)];
        let gs = requests.each_ref().map(|q| r.engine.submit(q.clone()).unwrap());
        go(&r);
        let got = gs.map(|g| emitted_tokens(&g.collect_blocking()));
        assert_eq!(got[..], whole(&requests)[..], "K = {k}");
        assert_eq!(emitted_tokens(&stream.collect_blocking()), whole(&[fixed(&r.prompt("the stream that was here first"), 60)])[0]);
        let rounds = rounds(&r);
        let parts = by_round(&rounds);
        assert_eq!(parts[1..6], vec![vec![(2, 0), (3, 0)]; 5], "K = {k}");
        assert_eq!(parts[6..], [vec![(2, 199), (3, 59)]], "K = {k}");
        assert_fair(&rounds, 258);
        let with_parts = rounds.iter().filter(|r| !r.passes.is_empty()).skip(1);
        assert!(with_parts.into_iter().all(|r| r.streams().contains(&1)), "the stream had no step after a part");
        assert_eq!(r.engine.stats().prefill_passes, 2);
    }
}

/// S-15: what is left of a pass that was cut runs at once when the last stream has ended. A prompt that keeps nobody
/// waiting is not cut, nor is one that fits a pass between two tokens, nor any if the setting is no more than such a pass.
#[test]
fn s15_only_a_pass_that_streams_wait_for_is_cut() {
    // The stream has two more steps to go when the second request is admitted.
    let (r, stream, go) = held_stream(layered(40), 3);
    let q = fixed(&distinct(&r, 0, 200), 4);
    let second = r.engine.submit(q.clone()).unwrap();
    go(&r);
    stream.collect_blocking();
    assert_eq!(emitted_tokens(&second.collect_blocking()), whole(&[q])[0]);
    assert_eq!(by_round(&rounds(&r))[1..], [vec![(2, 0)], vec![(2, 0)], vec![(2, 199)]]);

    let r = rig_with(layered(40));
    r.run(fixed(&distinct(&r, 0, 600), 2));
    assert_eq!(passes(&rounds(&r)), [(1, 599)]);

    let off = RigOptions { layered_prefill_rows: 0, ..layered(200) };
    for (o, second) in [(layered(200), vec![(2, 199)]), (off, vec![(2, 199)]), (layered(512), vec![(2, 199)])] {
        let (r, stream, go) = held_stream(o, 30);
        let g = r.engine.submit(fixed(&distinct(&r, 0, 200), 2)).unwrap();
        go(&r);
        g.collect_blocking();
        stream.collect_blocking();
        assert_eq!(passes(&rounds(&r))[1..], second);
    }
    // No more than a pass may hold.
    let (r, stream, go) = held_stream(RigOptions { max_prefill_rows: 256, ..layered(128) }, 30);
    let g = r.engine.submit(fixed(&distinct(&r, 0, 400), 2)).unwrap();
    go(&r);
    g.collect_blocking();
    stream.collect_blocking();
    assert_eq!(passes(&rounds(&r)).iter().map(|p| p.1).filter(|&n| n > 0).skip(1).max(), Some(256));
}

/// S-16: a request whose client leaves while a pass over its prompt is under way stays until the pass has ended,
/// because the rest of it writes to its slot. The prompt beside it gets the answer it gets alone, and so does the
/// request that has the slot next.
#[test]
fn s16_who_leaves_a_pass_that_is_cut_keeps_the_slot_to_its_end() {
    for whoever in [0, 1] {
        let t = Ticks::new(RigOptions { slots: 3, ..layered(100) });
        let requests = [1, 2, 3].map(|i| fixed(&distinct(&t.r, i, 200), 5));
        let gs = requests.each_ref().map(|q| t.submit(q.clone()));
        // The first of the four parts.
        t.tick();
        gs[whoever].cancel();
        for _ in 1..3 {
            t.tick();
            assert_eq!((t.state(gs[whoever].id), t.state(gs[2].id)), (S::Prefilling, S::Queued));
        }
        // The last part, and the round after it.
        t.tick();
        assert_eq!(t.state(gs[2].id), S::Queued);
        t.tick();
        assert_eq!(t.state(gs[whoever].id), S::Done(DoneReason::Cancelled));
        t.tick();
        assert_ne!(t.state(gs[2].id), S::Queued, "the slot did not go to the next in line");
        let r = t.go();
        let truth = whole(&requests);
        for (i, g) in gs.into_iter().enumerate() {
            let events = g.collect_blocking();
            if i == whoever {
                assert_eq!(finish_reason(&events), Some(FinishReason::Cancelled));
            } else {
                assert_eq!(emitted_tokens(&events), truth[i], "request {i}, when {whoever} left");
            }
        }
        assert_eq!(r.pool.stats().slots_leased, 0);
    }
}

/// S-17: S-8 with passes that are cut.
#[test]
fn s17_mixed_traffic_beside_passes_that_are_cut() {
    std::thread::scope(|sc| {
        for (slots, k) in [(4, 0), (4, 2), (8, 2), (16, 2)] {
            sc.spawn(move || mixed_traffic(slots, k, 256));
        }
    });
}

/// S-11: a short extension crosses a page boundary. Its sibling has already
/// asked for a lease and can inherit that page from the prompt-end checkpoint.
#[test]
fn shared_page_at_prompt_end() {
    use sparkplug_core::state::KvPoolConfig;
    for (pages, warm, join) in [(31, 65, true), (30, 193, false), (31, 193, true)] {
        let r = rig_with(RigOptions {
            slots: 2,
            max_context: 4096,
            kv_pool: Some(KvPoolConfig::of(pages * KvPoolConfig::PAGE)),
            retry_shared_pages: true,
            pause_on: Some(decode_start()),
            ..Default::default()
        });
        let prompt = distinct(&r, 0, 257);
        let first = r.engine.submit(fixed(&prompt[..warm], 1)).unwrap();
        r.gate.wait_paused();
        let a = r.engine.submit(fixed(&prompt, 8)).unwrap();
        let b = r.engine.submit(fixed(&prompt, 8)).unwrap();
        r.gate.open();
        first.collect_blocking();
        let [a, b] = [a, b].map(|g| g.collect_blocking());
        assert_eq!(emitted_tokens(&a), emitted_tokens(&b));
        assert_eq!(usage_of(&a).cached_tokens, warm as u32 - 1);
        assert_eq!(usage_of(&b).cached_tokens, 256);
        let s = r.engine.stats();
        assert_eq!((s.waited_for_pages, s.ended_for_pages), (u64::from(warm == 193), 0));
        assert_eq!(rounds(&r)[1].streams().len(), if join { 2 } else { 1 });
    }
}

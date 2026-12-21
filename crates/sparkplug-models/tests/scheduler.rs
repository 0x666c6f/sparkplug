//! S-1…S-9: what the engine tick and the queue promise to several requests at once
//! (ARCHITECTURE.md §7.3, ADR-003), at c4, c8 and c16 on the reference backend. The order of the
//! work is read from the spans the engine recorded, so nothing here depends on how long it took.
mod common;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::*;
use sparkplug_core::engine::{emitted_tokens, finish_reason, DoneReason, Event, FinishReason, GenerateRequest, Generation, RequestState as S};
use sparkplug_core::error::Rejected;
use sparkplug_core::ids::{RequestId, TokenId};
use sparkplug_core::sampler::SamplingParams;
use sparkplug_core::telemetry::{SpanKind, StepShapeWord};
use sparkplug_core::StatePool;

/// One unit of the engine's work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unit {
    Pass { request: u64, start: u64, rows: u64 },
    Step { request: u64, batch: u8 },
}

impl Unit {
    fn request(self) -> u64 {
        match self {
            Unit::Pass { request, .. } | Unit::Step { request, .. } => request,
        }
    }
}

/// Every prefill pass and decode step so far, in the order the engine ran them.
fn schedule(r: &Rig) -> Vec<Unit> {
    let (mut cursor, mut spans) = (0, vec![]);
    let lost = r.engine.telemetry().ring.read_from(&mut cursor, &mut spans);
    assert_eq!(lost, 0, "the span ring is too small for this test");
    let unit = |s: &sparkplug_core::telemetry::Span| match s.kind {
        SpanKind::PrefillChunk => Some(Unit::Pass { request: s.request, start: s.args[0], rows: s.args[1] }),
        SpanKind::DecodeStep => Some(Unit::Step { request: s.request, batch: StepShapeWord::unpack(s.args[1]).batch }),
        _ => None,
    };
    spans.iter().filter_map(unit).collect()
}

/// `(request, rows)` of every prefill pass.
fn passes(schedule: &[Unit]) -> Vec<(u64, u64)> {
    let pass = |u: &Unit| match *u {
        Unit::Pass { request, rows, .. } => Some((request, rows)),
        Unit::Step { .. } => None,
    };
    schedule.iter().filter_map(pass).collect()
}

/// What a prefill pass costs whatever its length, in rows (ARCHITECTURE.md §7.3).
const PASS: u64 = 192;

/// What a stream is promised: from one of its token events to the next, the engine runs one step of
/// each other stream at most, and one prefill pass of at most `limit` rows — or several short ones
/// that together are worth no more than `limit`.
fn assert_no_stream_is_stalled(schedule: &[Unit], limit: u64) {
    let mut last_pass: HashMap<u64, usize> = HashMap::new();
    for (i, u) in schedule.iter().enumerate() {
        if let Unit::Pass { request, .. } = u {
            last_pass.insert(*request, i);
        }
    }
    // Where each stream last sent something: its last prefill pass (the first token), then every step.
    let mut sent: HashMap<u64, usize> = HashMap::new();
    for (i, u) in schedule.iter().enumerate() {
        let id = u.request();
        if matches!(u, Unit::Pass { .. }) {
            if last_pass[&id] == i {
                sent.insert(id, i);
            }
            continue;
        }
        let from = sent.insert(id, i).expect("a request decodes after its prompt");
        let between = &schedule[from + 1..i];
        let passes = passes(between);
        assert!(passes.iter().all(|p| p.1 <= limit), "request {id} waited for a pass of more than {limit} rows: {passes:?}");
        let worth: u64 = passes.iter().map(|p| p.1 + PASS).sum();
        assert!(passes.len() <= 1 || worth <= limit, "request {id} waited for {} prefill passes: {between:?}", passes.len());
        let mut steps: Vec<u64> = between.iter().filter(|u| matches!(u, Unit::Step { .. })).map(|u| u.request()).collect();
        let n = steps.len();
        steps.sort_unstable();
        steps.dedup();
        assert!(steps.len() == n && !steps.contains(&id), "a stream had two steps to one of request {id}: {between:?}");
    }
}

/// A prompt of exactly `n` tokens that shares no cached prefix with that of another `i`.
fn distinct(r: &Rig, i: usize, n: usize) -> Vec<TokenId> {
    let mut p = r.prompt(&format!("{i}: conversation number {i}. "));
    p.extend_from_slice(&long_prompt(r, n)[1..]);
    p.truncate(n);
    p
}

/// What each request emits when nothing runs beside it, at K = 0.
fn alone(requests: &[GenerateRequest]) -> Vec<Vec<TokenId>> {
    let r = rig();
    requests.iter().map(|q| emitted_tokens(&r.run(q.clone()))).collect()
}

/// A stream held in its first decode step, so that what is submitted next arrives while it decodes;
/// `go` lets the engine run on.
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
        let gs: Vec<_> = requests.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
        go(&r);
        for (g, want) in gs.into_iter().zip(alone(&requests)) {
            assert_eq!(emitted_tokens(&g.collect_blocking()), want);
        }
        assert_eq!(emitted_tokens(&stream.collect_blocking()), alone(&[fixed(&r.prompt("the stream that was here first"), 90)])[0]);
        let schedule = schedule(&r);
        assert_no_stream_is_stalled(&schedule, 48);
        // 1 pass for the stream; the prompts of 100 … 280 tokens take 3, 3, 4, 4, 5, 6 and 6.
        assert_eq!(passes(&schedule).len(), 1 + 31);
        assert!(schedule.iter().any(|u| matches!(u, Unit::Step { batch: 8, .. })), "the eight never decoded together");
    }
}

/// S-2: a prompt that keeps nobody waiting is read in full passes — a lone request's, and the rest of
/// one once the last stream beside it has ended.
#[test]
fn s2_a_prompt_that_keeps_nobody_waiting_is_read_in_full_passes() {
    let o = || RigOptions { slots: 2, max_prefill_rows: 256, interleaved_prefill_rows: Some(32), ..Default::default() };
    let r = rig_with(o());
    r.run(fixed(&distinct(&r, 0, 600), 4));
    assert_eq!(passes(&schedule(&r)), [(1, 256), (1, 256), (1, 88)]);

    // The stream has three steps to go. The second request is admitted after the first of them.
    let (r, stream, go) = held_stream(o(), 4);
    let second = r.engine.submit(fixed(&distinct(&r, 0, 600), 2)).unwrap();
    go(&r);
    stream.collect_blocking();
    second.collect_blocking();
    let schedule = schedule(&r);
    let of_second: Vec<_> = passes(&schedule).into_iter().filter(|p| p.0 == 2).map(|p| p.1).collect();
    assert_eq!(of_second, [32, 256, 256, 56]);
    // Never more than what a pass may hold, whatever the shorter limit says.
    let (r, stream, go) = held_stream(RigOptions { max_prefill_rows: 64, interleaved_prefill_rows: Some(512), slots: 2, ..Default::default() }, 30);
    let second = r.engine.submit(fixed(&distinct(&r, 0, 150), 2)).unwrap();
    go(&r);
    stream.collect_blocking();
    second.collect_blocking();
    assert_eq!(passes(&self::schedule(&r))[1..], [(2, 64), (2, 64), (2, 22)]);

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
    let schedule = self::schedule(&r);
    assert_no_stream_is_stalled(&schedule, 400);
    assert_eq!(passes(&schedule)[..3], [(1, 640), (2, 13), (1, 360)]);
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
    let order: Vec<u64> = passes(&schedule(&r)).iter().map(|p| p.0).skip(1).collect();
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
    let mut order: Vec<u64> = passes(&schedule(&r)).iter().map(|p| p.0).skip(1).collect();
    assert_eq!(order.len(), 4 * 7);
    order.dedup();
    assert_eq!(order, ids);
}

/// S-5: a request whose client leaves while others have the prefill passes ends at the next tick, and
/// its slot goes to the next in line: it need not get a turn first.
#[test]
fn s5_a_cancelled_request_leaves_without_a_prefill_turn() {
    let on = Arc::new(AtomicBool::new(true));
    let o = RigOptions { slots: 3, interleaved_prefill_rows: Some(32), pause_on: Some(armed(&on, decode_start())), ..Default::default() };
    let r = rig_with(o);
    let last = |id: RequestId| r.engine.request_log(id).last().copied();
    // One step of the stream, and what the rest of its tick does.
    let tick = || {
        r.gate.release();
        r.gate.wait_paused();
    };
    let stream = r.engine.submit(fixed(&r.prompt("the stream that was here first"), 40)).unwrap();
    r.gate.wait_paused();
    let first = r.engine.submit(fixed(&distinct(&r, 1, 600), 2)).unwrap();
    let waits = r.engine.submit(fixed(&distinct(&r, 2, 600), 2)).unwrap();
    let next = r.engine.submit(fixed(&distinct(&r, 3, 30), 2)).unwrap();
    tick();
    tick();
    assert_eq!((last(first.id), last(waits.id), last(next.id)), (Some(S::Prefilling), Some(S::Prefilling), Some(S::Queued)));
    waits.cancel();
    tick();
    tick();
    assert_eq!(last(waits.id), Some(S::Done(DoneReason::Cancelled)));
    assert_eq!(last(first.id), Some(S::Prefilling), "the first is still at its prompt");
    assert!(!matches!(last(next.id), Some(S::Queued)), "the slot did not go to the next in line");
    assert!(!schedule(&r).iter().any(|u| u.request() == waits.id.0), "it had no turn");
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    assert_eq!(finish_reason(&waits.collect_blocking()), Some(FinishReason::Cancelled));
    for g in [stream, first, next] {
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
/// or its beginning; no stream is stalled, nobody is refused, and nothing is left behind.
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
    let sampled = |i: usize, n: usize| GenerateRequest {
        sampling: SamplingParams { temperature: 0.8, top_p: 0.9, seed: 70 + i as u64, ..Default::default() },
        ..fixed(&distinct(&r, i, n), 14)
    };
    let traffic: Vec<GenerateRequest> = vec![
        fixed(&distinct(&r, 0, 24), 24),
        fixed(&distinct(&r, 1, 330), 5),
        fixed(&about(0), 9),
        sampled(2, 40),
        fixed(&distinct(&r, 3, 70), 17),
        fixed(&about(1), 12),
        fixed(&distinct(&r, 4, 500), 3),
        sampled(5, 150),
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
    assert_no_stream_is_stalled(&schedule(&r), LIMIT as u64);
    let st = r.engine.stats();
    assert_eq!((st.submitted, st.completed + st.cancelled, st.failed, st.rejected_queue_full), (all, all, 0, 0), "{st:?}");
    assert!(st.cancelled <= all * 3 / 10 + 3, "{st:?}");
    assert!((slots / 2 + 1..=slots).contains(&st.max_active), "hardly concurrent, or more than there are slots: {st:?}");
    assert_eq!((st.active, st.queued, r.pool.stats().slots_leased), (0, 0, 0));
}

/// S-9: short prompts that arrive together — follow-up turns whose history is cached — share a tick, as
/// many as are worth one long pass. At one a tick, the last of them would wait for a step of every
/// stream once for each prompt ahead of it. They know what they will decode in: a batch of more than
/// two, for which nobody drafts.
#[test]
fn s9_short_prompts_that_arrive_together_share_a_tick() {
    for (slots, shares) in [(4, vec![3]), (8, vec![5, 2]), (16, vec![5, 5, 5])] {
        let script = DraftScript::default();
        (0..slots).for_each(|slot| script.set_slot(slot, 0, &[], &[]));
        let o = RigOptions { slots, max_concurrency: Some(slots), default_k: 2, after: Some(script.hook()), ..Default::default() };
        let (r, stream, go) = held_stream(o, 60);
        // Five passes of 12 rows are worth 1,020 of the 1,024.
        let requests: Vec<_> = (1..slots as usize).map(|i| fixed(&distinct(&r, i, 12), 20)).collect();
        let gs: Vec<_> = requests.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
        go(&r);
        for (g, want) in gs.into_iter().zip(alone(&requests)) {
            assert_eq!(emitted_tokens(&g.collect_blocking()), want);
        }
        stream.collect_blocking();
        let schedule = schedule(&r);
        assert_no_stream_is_stalled(&schedule, 1_024);
        // The passes between one step of the stream and its next, where there were any.
        let between = schedule.split(|u| matches!(u, Unit::Step { request: 1, .. })).skip(1);
        let shared: Vec<usize> = between.map(|units| passes(units).len()).filter(|&n| n > 0).collect();
        assert_eq!(shared, shares, "at c{slots}");
        let drafted: Vec<u32> = (0..slots).filter(|&slot| script.programs(slot) > 0).collect();
        assert_eq!(drafted, [0], "the slots drafted for at c{slots}: only the stream decodes alone");
    }
}

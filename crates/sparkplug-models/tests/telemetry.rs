//! T-1…T-11: default-on telemetry at seam S1 (ADR-007): exact per-request records, cache outcome
//! classes, sub-millisecond histograms, the JSONL flight recorder, step time and acceptance by the
//! shape of the step, the life of every request, and the totals that move while requests run.
mod common;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::Draft::{Right, Wrong};
use common::*;
use serde_json::Value;
use sparkplug_core::engine::{emitted_tokens, Event, GenerateRequest, Precapture};
use sparkplug_core::ids::RecipeId;
use sparkplug_core::telemetry::{
    CacheOutcome, DraftSource, Ending, FlightRecorder, LossReason, Mode, Pause, PauseCause, Pauses, RestoreNote, RestoreSource, Span, SpanKind, StepNote,
    Telemetry, MTP_POSITIONS, SUBMITTED_CONSTRAINED, SUBMITTED_IGNORE_EOS, SUBMITTED_LOGPROBS, SUBMITTED_STREAM,
};
use sparkplug_core::testing::CallFilter;
use sparkplug_core::weights::{TensorRole, WeightStore};
use sparkplug_core::{Health, Rejected};
use sparkplug_format::MemStore;

fn finished(ev: &[Event]) -> sparkplug_core::engine::Timings {
    match ev.last() {
        Some(Event::Finished { timings, .. }) => *timings,
        e => panic!("{e:?}"),
    }
}

/// T-1: telemetry is on by default and every request carries its mode, `mean_a` and ITL quantiles.
#[test]
fn t1_requests_report_mode_mean_a_and_itl() {
    let r = rig();
    assert!(r.engine.telemetry().enabled());
    let ev = r.run(GenerateRequest::greedy(r.prompt("hello telemetry"), 10));
    let t = finished(&ev);
    assert_eq!(t.mode, Mode::LosslessK0);
    assert_eq!(t.mean_a, 1.0, "K = 0: every decode step commits exactly one token");
    assert_eq!(t.itl.count, 9, "ten tokens, nine gaps");
    assert!(t.itl.p50 <= t.itl.p95 && t.itl.p95 <= t.itl.p99 && t.itl.p99 <= t.itl.max);
    assert_eq!(t.cache, CacheOutcome::Miss);
    let tel = r.engine.telemetry();
    assert_eq!(tel.itl.snapshot().count, 9);
    assert_eq!(tel.decode_step.snapshot().count, 9);
    assert_eq!(tel.requests_by_mode(Mode::LosslessK0), 1);
    assert_eq!(tel.mtp_drafted(0), 0);
}

/// T-2: the prefix cache is classified per request — miss, repeat (same prompt again) and
/// continuation (the prompt extends the cached conversation) — with exact cached tokens and a
/// TTFT histogram per class.
#[test]
fn t2_cache_outcomes_split_ttft() {
    let r = rig();
    let p = long_prompt(&r, 150);
    let first = finished(&r.run(GenerateRequest::greedy(p.clone(), 4)));
    let repeat = finished(&r.run(GenerateRequest::greedy(p.clone(), 4)));
    let mut cont = p.clone();
    cont.extend(r.prompt("and then the next user turn"));
    let continuation = r.run(GenerateRequest::greedy(cont, 4));
    assert_eq!((first.cache, repeat.cache, finished(&continuation).cache), (CacheOutcome::Miss, CacheOutcome::Repeat, CacheOutcome::Continuation));
    let tel = r.engine.telemetry();
    for o in [CacheOutcome::Miss, CacheOutcome::Repeat, CacheOutcome::Continuation] {
        assert_eq!(tel.ttft(o).snapshot().count, 1, "{o:?}");
        assert_eq!(tel.lookups(o), 1, "{o:?}");
    }
    assert_eq!(tel.cached_tokens_total(), 149 + 149, "both resume at the first prompt's last token");
    assert!((tel.lookup_hit_ratio() - 2.0 / 3.0).abs() < 1e-9);
}

/// T-3: the flight recorder writes one JSON object per line: spans for queue wait, restore, every
/// prefill chunk and every decode step, then the request record.
#[test]
fn t3_flight_recorder_writes_jsonl() {
    let r = rig_with(RigOptions { max_prefill_rows: 64, ..Default::default() });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("trace.jsonl");
    let rec = FlightRecorder::start(r.engine.telemetry().clone(), &path).unwrap();
    let p = long_prompt(&r, 150);
    r.run(GenerateRequest::greedy(p, 5));
    let lines = rec.finish().unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let v: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{e}: {l}"))).collect();
    assert_eq!(v.len() as u64, lines);
    assert_eq!(v[0]["type"], "meta");
    assert_eq!(v[0]["clock"], "us");
    let kinds = |k: &str| v.iter().filter(|x| x["type"] == "span" && x["kind"] == k).count();
    assert_eq!(kinds("queue_wait"), 1);
    assert_eq!(kinds("restore"), 1);
    assert_eq!(kinds("prefill_chunk"), 3, "the 149 rows before the last token in passes of 64");
    assert_eq!(kinds("first_token"), 1);
    assert_eq!(kinds("decode_step"), 4);
    let req: Vec<&Value> = v.iter().filter(|x| x["type"] == "request").collect();
    assert_eq!(req.len(), 1);
    let q = req[0];
    assert_eq!(q["mode"], "lossless_k0");
    assert_eq!(q["mean_a"], 1.0);
    assert_eq!(q["prompt_tokens"], 150);
    assert_eq!(q["cached_tokens"], 0);
    assert_eq!(q["cache"], "miss");
    assert_eq!(q["completion_tokens"], 5);
    assert_eq!(q["prefill_chunks"].as_array().unwrap().len(), 3);
    assert_eq!(q["prefill_chunks"][2]["rows"], 21);
    assert_eq!(q["mtp"]["drafted"], serde_json::json!(vec![0; 7]), "one count per draft position");
    for k in ["p50", "p95", "p99", "max"] {
        assert!(q["itl_us"][k].is_u64(), "{k}: {q}");
    }
    assert!(q["ttft_us"].as_u64().unwrap() >= q["queue_wait_us"].as_u64().unwrap());
    let step = v.iter().find(|x| x["kind"] == "decode_step").unwrap();
    assert_eq!(step["batch"], 1);
    assert_eq!(step["k"], 0);
    assert_eq!(step["mode"], "lossless_k0");
    assert_eq!(step["source"], "none");
}

/// T-4: Prometheus text with fine sub-millisecond buckets for the step and ITL histograms.
#[test]
fn t4_prometheus_text_has_sub_ms_buckets() {
    let r = rig();
    r.greedy(&r.prompt("metrics please"), 6);
    let mut out = String::new();
    r.engine.telemetry().render_prometheus(&mut out);
    for needle in [
        "# TYPE sparkplug_itl_seconds histogram",
        "sparkplug_itl_seconds_bucket{le=\"0.0001\"}",
        "sparkplug_itl_seconds_bucket{le=\"0.0005\"}",
        "sparkplug_itl_seconds_bucket{le=\"+Inf\"} 5",
        "sparkplug_itl_seconds_count 5",
        "sparkplug_decode_step_seconds_bucket{le=\"0.0095\"}",
        "sparkplug_ttft_seconds_count{cache=\"miss\"} 1",
        "sparkplug_requests_by_mode_total{mode=\"lossless_k0\"} 1",
        "sparkplug_mtp_accepted_total{position=\"1\"} 0",
        "sparkplug_mean_accepted_tokens 1",
        "sparkplug_telemetry_enabled 1",
        "sparkplug_state_bytes{kind=\"kv_used\"}",
    ] {
        assert!(out.contains(needle), "missing {needle:?} in\n{out}");
    }
}

/// T-5: telemetry can be switched off; the engine then records nothing.
#[test]
fn t5_telemetry_can_be_disabled() {
    let r = rig_with(RigOptions { telemetry: false, ..Default::default() });
    r.greedy(&r.prompt("quiet"), 4);
    let t = r.engine.telemetry();
    assert!(!t.enabled());
    assert_eq!(t.itl.snapshot().count, 0);
    assert_eq!(t.ring.written(), 0);
    let l = &t.live;
    assert_eq!([&l.decode_tokens, &l.prefill_rows, &l.routes, &l.routed_rows, &l.kv_positions].map(|c| c.load(Ordering::Relaxed)), [0; 5]);
}

/// The steps of every shape add up to the series without labels: the same steps, the same time in
/// the same buckets, the same drafts of the MTP drafter.
fn shapes_add_up(t: &Telemetry) {
    let (by, all) = (t.steps_by_shape(), t.decode_step.snapshot());
    assert_eq!((by.iter().map(|s| s.time.count).sum::<u64>(), by.iter().map(|s| s.time.sum).sum::<u64>()), (all.count, all.sum));
    for (i, n) in all.counts.iter().enumerate() {
        assert_eq!(by.iter().map(|s| s.time.counts[i]).sum::<u64>(), *n, "bucket {i}");
    }
    let mtp = || by.iter().filter(|s| s.source == DraftSource::Mtp);
    for p in 0..MTP_POSITIONS {
        assert_eq!(
            (mtp().map(|s| s.drafted[p]).sum::<u64>(), mtp().map(|s| s.accepted[p]).sum::<u64>()),
            (t.mtp_drafted(p), t.mtp_accepted(p)),
            "position {p}"
        );
    }
}

/// T-6: a request's steps are counted under the K of their window and the source of its drafts,
/// with what verification made of them at each position.
#[test]
fn t6_steps_are_split_by_k_and_draft_source() {
    let prompt = long_prompt(&rig(), 20);
    let want = rig().greedy(&prompt, 31);
    let (r, script) = scripted_rig(2, RigOptions::default());
    script.set(prompt.len(), &want, &[[Right, Wrong]]);
    let ev = r.run(GenerateRequest::greedy(prompt.clone(), 31));
    assert_eq!(emitted_tokens(&ev), want);
    let t = r.engine.telemetry();
    let by = t.steps_by_shape();
    // Thirty tokens after the first, two per step: the last step's window has no room for a draft
    // the request could still emit, or one of two.
    let k2 = by.iter().find(|s| (s.streams, s.k, s.source) == (1, 2, DraftSource::Mtp)).unwrap();
    assert_eq!(k2.drafted[..3], [k2.time.count, k2.time.count, 0], "{by:?}");
    assert_eq!(k2.accepted[..3], [k2.time.count, 0, 0], "the first draft always right, the second always wrong");
    assert!(k2.time.count >= 14, "{by:?}");
    assert!(by.iter().all(|s| s.streams == 1));

    // The same request without drafts.
    let before = by.iter().find(|s| s.source == DraftSource::None).map_or(0, |s| s.time.count);
    assert_eq!(emitted_tokens(&r.run(GenerateRequest { k: Some(0), ..GenerateRequest::greedy(prompt, 31) })), want);
    let by = t.steps_by_shape();
    let k0 = by.iter().find(|s| (s.streams, s.k, s.source) == (1, 0, DraftSource::None)).unwrap();
    assert_eq!((k0.time.count - before, k0.drafted), (30, [0; MTP_POSITIONS]), "one step per token");
    shapes_add_up(t);
}

/// T-7: a step is counted under the slots that decoded in its tick, so the times at one stream and
/// at two are not mixed.
#[test]
fn t7_steps_are_split_by_streams() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, decode_start())), ..Default::default() });
    let ga = r.engine.submit(fixed(&r.prompt("the first of two"), 30)).unwrap();
    r.gate.wait_paused();
    let gb = r.engine.submit(fixed(&r.prompt("the second"), 10)).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (ea, eb) = (ga.collect_blocking(), gb.collect_blocking());
    assert_eq!((emitted_tokens(&ea).len(), emitted_tokens(&eb).len()), (30, 10));
    let t = r.engine.telemetry();
    let by = t.steps_by_shape();
    let count = |streams| by.iter().filter(|s| s.streams == streams).map(|s| s.time.count).sum::<u64>();
    assert_eq!(count(1) + count(2), 29 + 9, "{by:?}");
    // Each of the shorter request's nine steps ran beside one of the longer request's. Whether the
    // tick of its first token has two decoding slots as well is the scheduler's affair.
    let two = count(2);
    assert!((18..=19).contains(&two), "both slots, while the shorter request ran: {by:?}");
    shapes_add_up(t);
    let mut page = String::new();
    t.render_prometheus(&mut page);
    let line = format!("sparkplug_decode_step_by_shape_seconds_count{{streams=\"2\",k=\"0\",source=\"none\"}} {two}\n");
    assert!(page.contains(&line), "{page}");
}

/// The spans of every request in the ring, in order. Each begins with `submitted` and ends with `finished`,
/// has one of either, and counts its time from the same moment in both.
fn lives(t: &Telemetry) -> BTreeMap<u64, Vec<Span>> {
    let (mut spans, mut of) = (vec![], BTreeMap::<u64, Vec<Span>>::new());
    assert_eq!(t.ring.read_from(&mut 0, &mut spans), 0, "the ring holds them all");
    spans.into_iter().filter(|s| s.kind != SpanKind::BatchStep).for_each(|s| of.entry(s.request).or_default().push(s));
    for (id, life) in &of {
        let at = |kind| life.iter().enumerate().filter(|(_, s)| s.kind == kind).map(|(i, _)| i).collect::<Vec<_>>();
        assert_eq!((at(SpanKind::Submitted), at(SpanKind::Finished)), (vec![0], vec![life.len() - 1]), "request {id}: {life:?}");
        assert_eq!(life[0].start_us, life[life.len() - 1].start_us, "request {id}");
    }
    of
}

/// How a request ended, by its spans.
fn ending(life: &[Span]) -> Ending {
    Ending::from_code(life[life.len() - 1].args[0])
}

/// T-8: a request's first span says what it asks for and its last one how it ended, with the numbers of its
/// record; whoever has the record finds them all in the ring.
#[test]
fn t8_a_request_begins_with_submitted_and_ends_with_finished() {
    let r = rig();
    let t = r.engine.telemetry();
    let records = t.attach_exporter(16).unwrap();
    let prompt = r.prompt("hello telemetry");
    let ask = |n| GenerateRequest::greedy(prompt.clone(), n);
    let requests = [
        (GenerateRequest { stream: true, ..ask(6) }, 0, SUBMITTED_STREAM),
        (GenerateRequest { k: Some(9), ..ask(7) }, r.engine.info().max_k, 0),
        (GenerateRequest { logprobs: Some(1), ignore_eos: true, ..ask(8) }, 0, SUBMITTED_LOGPROBS | SUBMITTED_IGNORE_EOS),
        (GenerateRequest { stream: true, ..under(&form(1, 2, HALF), ask(20)).0 }, 0, SUBMITTED_STREAM | SUBMITTED_CONSTRAINED),
    ];
    for (request, k, flags) in requests {
        let asked = [prompt.len() as u64, request.max_new_tokens as u64, k as u64, flags];
        r.run(request);
        let record = records.recv_timeout(Duration::from_secs(20)).unwrap();
        let life = &lives(t)[&record.request];
        let (first, last) = (life[0], life[life.len() - 1]);
        assert_eq!((first.args, first.dur_us), (asked, 0));
        assert_eq!(last.args[1..], [record.completion_tokens as u64, record.cached_tokens as u64, record.kv_bytes], "{record:?}");
        assert_eq!((ending(life).name(), last.slot, Mode::from_code(last.mode)), (record.finish, record.slot, record.mode));
        assert!(last.dur_us >= record.ttft_us && record.ttft_us > 0, "from submit to end: {last:?}, {record:?}");
        assert_eq!((life[1].kind, life[1].start_us), (SpanKind::QueueWait, first.start_us));
    }
    assert_eq!(ending(&lives(t)[&4]), Ending::Stop, "the form has an end");
}

/// T-9: requests that never ran have both spans too: refused by a full queue, cancelled in it, there when the
/// engine stops and there when it fails.
#[test]
fn t9_a_request_that_never_ran_has_a_beginning_and_an_end() {
    let paused = |bang: &Arc<AtomicBool>| {
        let hold = Arc::new(AtomicBool::new(true));
        let r = rig_with(RigOptions {
            queue_capacity: 2,
            pause_on: Some(armed(&hold, decode_start())),
            fail_on: Some(armed(bang, decode_start())),
            ..Default::default()
        });
        let running = r.engine.submit(fixed(&long_prompt(&r, 20), 5)).unwrap();
        r.gate.wait_paused();
        hold.store(false, Ordering::SeqCst);
        (r, running)
    };
    let bang = Arc::new(AtomicBool::new(false));
    let endings = |r: &Rig| lives(r.engine.telemetry()).values().map(|life| (ending(life), life.len() == 2)).collect::<Vec<_>>();
    let ask = |r: &Rig, n| r.engine.submit(fixed(&long_prompt(r, n), 5));

    let (r, running) = paused(&bang);
    let (left, stays) = (ask(&r, 30).unwrap(), ask(&r, 40).unwrap());
    assert_eq!(ask(&r, 50).err(), Some(Rejected::QueueFull));
    left.cancel();
    r.gate.release();
    for g in [running, left, stays] {
        g.collect_blocking();
    }
    assert_eq!(endings(&r), [(Ending::Length, false), (Ending::Cancelled, true), (Ending::Length, false), (Ending::Rejected, true)]);
    let rejected = &lives(r.engine.telemetry())[&4];
    assert_eq!((rejected[0].args, rejected[1].args), ([50, 5, 0, SUBMITTED_IGNORE_EOS], [Ending::Rejected as u64, 0, 0, 0]));

    let (r, running) = paused(&bang);
    let waiting = ask(&r, 30).unwrap();
    std::thread::scope(|s| {
        let stopped = s.spawn(|| r.engine.drain(Duration::from_secs(20)));
        waiting.collect_blocking();
        r.gate.release();
        stopped.join().unwrap().unwrap();
    });
    running.collect_blocking();
    assert_eq!(endings(&r), [(Ending::Length, false), (Ending::Cancelled, true)]);

    let (r, running) = paused(&bang);
    let waiting = ask(&r, 30).unwrap();
    bang.store(true, Ordering::SeqCst);
    r.gate.release();
    for g in [running, waiting] {
        g.collect_blocking();
    }
    assert_eq!((endings(&r), r.engine.health()), (vec![(Ending::Failed, false), (Ending::Failed, true)], Health::Failed));
    assert_eq!(r.engine.telemetry().live.kv_positions.load(Ordering::Relaxed), 0, "nobody holds anything any more");
}

/// T-11: the positions held follow the requests that run: the prompt but for its last token, and one more
/// with every token.
#[test]
fn t11_the_positions_held_follow_the_requests() {
    let (mut step, mut steps) = (decode_start(), 0);
    let fifth: CallFilter = Box::new(move |c| {
        steps += step(c) as u32;
        step(c) && steps == 5
    });
    let r = rig_with(RigOptions { pause_on: Some(fifth), precapture: Precapture::None, ..Default::default() });
    let held = &r.engine.telemetry().live.kv_positions;
    let g = r.engine.submit(fixed(&long_prompt(&r, 20), 9)).unwrap();
    r.gate.wait_paused();
    assert_eq!(held.load(Ordering::Relaxed), 19 + 4);
    r.gate.release();
    g.collect_blocking();
}

/// T-10: the totals that move with every step are those of the records once nothing runs, whatever the
/// requests did: stopped, cancelled half way, ended where their constraint allows nothing.
#[test]
fn t10_the_live_totals_are_those_of_the_records() {
    for default_k in [0, 2] {
        let r = rig_with(RigOptions { slots: 3, default_k, max_prefill_rows: 64, queue_capacity: 32, ..Default::default() });
        let (t, live) = (r.engine.telemetry(), &r.engine.telemetry().live);
        let records = t.attach_exporter(64).unwrap();
        // Nothing may follow the fifth token.
        let dead_end: Rule = Arc::new(|text| Next::of(|t| text.len() < 5 && t >= 16));
        let mut running = vec![];
        for i in 0..4 {
            running.push(r.engine.submit(fixed(&long_prompt(&r, 20 + 70 * i), 30)).unwrap());
            running.push(r.engine.submit(under(&dead_end, GenerateRequest::greedy(long_prompt(&r, 33 + i), 30)).0).unwrap());
            let mut leaves = r.engine.submit(fixed(&long_prompt(&r, 90 + i), 500)).unwrap();
            running.push(r.engine.submit(GenerateRequest { logprobs: Some(1), ..fixed(&long_prompt(&r, 45 + i), 9) }).unwrap());
            while !matches!(leaves.next_blocking(), Some(Event::Tokens { .. })) {}
            leaves.cancel();
            running.push(leaves);
        }
        let n = running.len();
        running.into_iter().for_each(|g| drop(g.collect_blocking()));
        let records: Vec<_> = (0..n).map(|_| records.recv_timeout(Duration::from_secs(20)).unwrap()).collect();
        assert_eq!(records.iter().filter(|r| r.finish == "rejected" && r.completion_tokens == 5).count(), 4, "{records:?}");
        assert_eq!(records.iter().filter(|r| r.finish == "cancelled" && r.completion_tokens > 0).count(), 4);
        let of = |c: &std::sync::atomic::AtomicU64| c.load(Ordering::Relaxed);
        let tokens = records.iter().map(|r| r.completion_tokens as u64).sum::<u64>();
        assert_eq!((of(&live.decode_tokens), r.engine.stats().generated_tokens), (tokens, tokens), "K = {default_k}");
        assert_eq!(of(&live.prefill_rows), records.iter().flat_map(|r| &r.prefill_chunks).map(|c| c.rows as u64).sum::<u64>());
        // The last round may still be writing down that nobody holds a slot.
        let t0 = std::time::Instant::now();
        while of(&live.kv_positions) > 0 {
            assert!(t0.elapsed() < Duration::from_secs(20), "{} positions held by nobody", of(&live.kv_positions));
            std::thread::yield_now();
        }
        // Every row of a step goes through each router of the trunk, and the fixture's prune nothing.
        let store = MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
        let drafter = store.tensors().iter().find(|d| d.role() == Some(TensorRole::MtpDraftHead)).unwrap().layer;
        let blocks = store.tensors().iter().filter(|d| d.role() == Some(TensorRole::MoeGate) && d.layer != drafter).count() as u64;
        let rows = of(&live.routed_rows);
        // At K = 0 a row for each token, and one for each text that could not go on.
        let least = (tokens + 4) * blocks;
        assert!(if default_k == 0 { rows == least } else { rows > least && rows % blocks == 0 }, "{rows} rows for {tokens} tokens, {blocks} blocks");
        assert_eq!(of(&live.routes), rows * sparkplug_format::fixture::TOP_K as u64);
        let mut page = String::new();
        t.render_prometheus(&mut page);
        for (name, c) in [
            ("decode_tokens_total", &live.decode_tokens),
            ("prefill_rows_total", &live.prefill_rows),
            ("router_routes_total", &live.routes),
            ("router_rows_total", &live.routed_rows),
        ] {
            assert!(page.contains(&format!("\nsparkplug_{name} {}\n", of(c))), "{name} in\n{page}");
        }
    }
}

/// The long pauses of the ring's spans.
fn pauses(t: &Telemetry) -> Vec<Pause> {
    let (mut spans, mut of) = (vec![], Pauses::default());
    assert_eq!(t.ring.read_from(&mut 0, &mut spans), 0, "the ring holds them all");
    spans.iter().filter_map(|s| of.apply(s)).filter(Pause::is_long).collect()
}

/// T-12: a prompt of 150 tokens comes while a stream writes, and its one pass takes at least 200 ms. The stream's
/// pause has that prompt as its cause, with its 149 rows, and `/metrics` says so too.
#[test]
fn t12_a_prompt_that_is_read_between_two_tokens_is_the_cause_of_the_pause() {
    let on = Arc::new(AtomicBool::new(false));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, prefill_start())), ..Default::default() });
    let mut writes = r.engine.submit(fixed(&long_prompt(&r, 20), 900)).unwrap();
    while !matches!(writes.next_blocking(), Some(Event::Tokens { .. })) {}
    on.store(true, Ordering::SeqCst);
    let reads = r.engine.submit(fixed(&distinct_prompt(&r, 150), 1)).unwrap();
    r.gate.wait_paused();
    std::thread::sleep(Duration::from_millis(200));
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    reads.collect_blocking();
    writes.cancel();
    let id = writes.id.0;
    writes.collect_blocking();
    let t = r.engine.telemetry();
    let all = pauses(t);
    let p = all.iter().find(|p| p.request == id && p.cause() == PauseCause::Prompt).unwrap_or_else(|| panic!("{all:?}"));
    let read = p.by[PauseCause::Prompt as usize];
    assert_eq!(p.rows, 149, "{p:?}");
    assert!((200_000..=p.gap_us).contains(&read) && p.gap_us - read < read, "{p:?}");
    let totals = t.pauses();
    assert!(totals.pauses[PauseCause::Prompt as usize] == 1 && totals.lost_us[PauseCause::Prompt as usize] >= 200_000, "{totals:?}");
}

/// No prefix in common with [`long_prompt`]'s but the first token.
fn distinct_prompt(r: &Rig, n: usize) -> Vec<sparkplug_core::ids::TokenId> {
    let mut p = r.prompt(&"Another text, which begins in another way and is long enough. ".repeat(20));
    p.truncate(n);
    p
}

/// T-13: what no other span says is on the spans of the steps and the restore: graphs that were captured, a client
/// that did not read, the slot that the tokens came from.
#[test]
fn t13_graphs_clients_and_the_source_of_a_restore_are_on_the_spans() {
    let r = rig_with(RigOptions { slots: 2, max_context: 4_352, ..Default::default() });
    let t = r.engine.telemetry();
    let p = long_prompt(&r, 150);
    r.greedy(&p, 4);
    r.greedy(&p, 4);
    let spans = || {
        let mut spans = vec![];
        t.ring.read_from(&mut 0, &mut spans);
        spans
    };
    let from = |s: &Span| (s.kind == SpanKind::Restore).then(|| RestoreNote::unpack(s.args[3]));
    let (miss, repeat) = (RestoreNote::default(), RestoreNote { cache: CacheOutcome::Repeat, from: RestoreSource::Slot, loss: None });
    assert_eq!(spans().iter().filter_map(from).collect::<Vec<_>>(), [miss, repeat], "nothing is lost: the second reads its last token");
    let graphs = |s: &Span| matches!(s.kind, SpanKind::FirstToken | SpanKind::DecodeStep).then(|| StepNote::unpack(s.args[3]).graph_us);
    let stats = r.engine.stats();
    assert!(stats.step_graphs > 0);
    assert_eq!(spans().iter().filter_map(graphs).sum::<u64>(), stats.graph_capture_us, "one stream: a span for each program");

    // The stream has 4,096 places, and its request stops when two are left.
    let mut deaf = r.engine.submit(fixed(&r.prompt(""), 4_100)).unwrap();
    let t0 = std::time::Instant::now();
    while deaf.events.len() < 4_094 {
        assert!(t0.elapsed() < Duration::from_secs(100), "{} events", deaf.events.len());
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(250));
    while deaf.next_blocking().is_some() {}
    let waited = |s: &&Span| s.kind == SpanKind::DecodeStep && StepNote::unpack(s.args[3]).waited;
    let all = spans();
    let waited: Vec<_> = all.iter().filter(waited).collect();
    assert_eq!(waited.first().map(|s| s.request), Some(deaf.id.0));
    let all = pauses(t);
    let p = all.iter().max_by_key(|p| p.gap_us).unwrap();
    assert_eq!((p.request, p.cause(), p.by[PauseCause::Client as usize]), (deaf.id.0, PauseCause::Client, p.lost_us()), "{p:?}");
    assert!(p.gap_us >= 200_000, "{p:?}");
}

/// T-14: why a prompt was read, in the record, on the span and in the totals. One slot, and prompts whose split can be
/// done by hand.
#[test]
fn t14_what_was_read_of_a_prompt_says_why() {
    let r = rig_with(RigOptions { slots: 1, ..Default::default() });
    let t = r.engine.telemetry();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("trace.jsonl");
    let rec = FlightRecorder::start(t.clone(), &path).unwrap();
    let a = long_prompt(&r, 300);
    let edited: Vec<_> = a.iter().take(200).copied().chain(distinct_prompt(&r, 100).into_iter().rev()).collect();
    assert_ne!(edited[200], a[200]);
    // New; the same with a token of its own at 200; another text, for which the slot gives that up; and that once more.
    let other = distinct_prompt(&r, 150);
    for p in [&a, &edited, &other, &edited] {
        r.greedy(p, 1);
    }
    rec.finish().unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let lines = || text.lines().map(|l| serde_json::from_str::<Value>(l).unwrap());
    let records: Vec<Value> = lines().filter(|v| v["type"] == "request").collect();
    let of = |i: usize| (records[i]["cached_tokens"].as_u64().unwrap(), &records[i]["cache_loss"]);
    // The prompts all begin with the same token, which is no text to speak of.
    let shared = common(&edited, &other);
    assert!(shared < 64, "{shared}");
    assert_eq!(of(0), (0, &serde_json::json!({"reason": "never_seen", "at": 0, "tokens": {"never_seen": 299}})));
    // A prompt of 300 tokens leaves checkpoints at 192 and 256: of the 200 that are the same, 8 are read again.
    assert_eq!(of(1), (192, &serde_json::json!({"reason": "differs", "at": 200, "tokens": {"no_checkpoint": 8, "differs": 99}})));
    assert_eq!(of(2), (0, &serde_json::json!({"reason": "never_seen", "at": shared, "tokens": {"never_seen": 149}})));
    assert_eq!(of(3), (0, &serde_json::json!({"reason": "evicted_slot", "at": shared, "tokens": {"evicted_slot": 299}})));
    let restores: Vec<Value> = lines().filter(|v| v["kind"] == "restore").collect();
    assert_eq!((&restores[0]["loss"], &restores[3]["loss"], &restores[3]["loss_tokens"]), (&Value::Null, &"evicted_slot".into(), &299.into()));

    let read = |r: LossReason| t.read_tokens(r) as usize;
    let want = [8, 299, 0, 0, 99, 0, 299 + 149];
    assert_eq!(LossReason::ALL.map(read), want);
    assert_eq!(want.iter().sum::<usize>(), 299 + 107 + 149 + 299, "every token but the last of each and those of the restore");
    assert_eq!(LossReason::LOST.map(|r| t.losses(r)), [0, 1, 0, 0, 1, 0]);
    let mut page = String::new();
    t.render_prometheus(&mut page);
    let line = "sparkplug_prefix_cache_read_tokens_total{reason=\"evicted_slot\"} 299\n";
    assert!(page.contains(line) && page.contains("sparkplug_prefix_cache_losses_total{reason=\"differs\"} 1\n"), "{page}");
    assert!(!page.contains("losses_total{reason=\"never_seen\"}"), "new text is no loss");
}

/// T-14: a request that is refused while it runs, because its constraint allows no token after the fifth, counts neither
/// as one that lost what was cached nor as a stream that stood still at its end.
#[test]
fn t14_a_request_that_is_refused_is_no_loss_and_no_pause() {
    let r = rig_with(RigOptions { slots: 1, ..Default::default() });
    let t = r.engine.telemetry();
    let records = t.attach_exporter(16).unwrap();
    let (a, other) = (long_prompt(&r, 300), distinct_prompt(&r, 150));
    for p in [&a, &other] {
        r.greedy(p, 1);
    }
    let counted = || (LossReason::ALL.map(|why| t.read_tokens(why)), LossReason::LOST.map(|why| t.losses(why)));
    let new = [0, 0, 0, 0, 0, 0, 299 + 149];
    assert_eq!(counted(), (new, [0; 6]));

    // The slot gave `a` up for the other text, so all of it is read again.
    let dead_end: Rule = Arc::new(|text| Next::of(|t| text.len() < 5 && t >= 16));
    let ev = r.engine.submit(under(&dead_end, GenerateRequest::greedy(a.clone(), 30)).0).unwrap().collect_blocking();
    assert!(matches!(ev.last(), Some(Event::Failed(_))), "{ev:?}");
    assert_eq!(counted(), (new, [0; 6]), "nothing is counted for it");
    let refused = records.try_iter().last().unwrap();
    assert_eq!((refused.finish, refused.completion_tokens, refused.cached_tokens, refused.loss), ("rejected", 5, 0, None));
    // The gaps are those between its tokens. None runs from the last of them to its end.
    let mut page = String::new();
    t.render_prometheus(&mut page);
    let gaps = page.lines().filter_map(|l| l.strip_prefix("sparkplug_stream_gap_seconds_count{")?.split_once("} ")?.1.parse::<u32>().ok());
    assert_eq!(gaps.sum::<u32>(), refused.decode_steps, "{page}");

    // What it read stays cached, up to the last token: the same prompt has nothing to read. The text that had to make way
    // for the refused one has, and counts.
    r.greedy(&a, 1);
    assert_eq!(counted(), (new, [0; 6]));
    r.greedy(&other, 1);
    assert_eq!(counted(), ([0, 149, 0, 0, 0, 0, 299 + 149], [0, 1, 0, 0, 0, 0]));
}

/// Tokens that two prompts begin with alike.
fn common(a: &[sparkplug_core::ids::TokenId], b: &[sparkplug_core::ids::TokenId]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

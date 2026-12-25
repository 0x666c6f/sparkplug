//! The exporter against a collector that accepts, refuses, stalls, comes back or is not there.
//! The requests are recorded by hand, as the engine records its own.
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use sparkplug_core::telemetry::{ChunkRecord, DraftSource, Ending, Mode, Quantiles, RequestRecord, SpanKind, StepShapeWord, Telemetry, TraceContext};
use sparkplug_otlp::{Exporter, ExporterConfig};

const CALLER: TraceContext = TraceContext { trace_id: 0x4bf9_2f35_77b3_4da6_a3ce_929d_0e0e_4736, span_id: 0x00f0_67aa_0ba9_02b7, sampled: true };
const GRACE: Duration = Duration::from_secs(10);

fn quick(address: &str) -> ExporterConfig {
    ExporterConfig { interval: Duration::from_millis(1), timeout: Duration::from_secs(5), ..ExporterConfig::new(address.parse().unwrap()) }
}

/// A request of `steps` decode steps, step `i` taking `10 + i % 7` ms, the way the engine records
/// one: its spans, then its record.
fn serve(t: &Telemetry, request: u64, steps: u32, caller: Option<TraceContext>) {
    let ms = Duration::from_millis;
    if let Some(c) = caller {
        t.trace_parent(request, c);
    }
    let mut at = Instant::now();
    let mut next = |d: Duration| {
        let start = at;
        at += d;
        (start, d)
    };
    let mode = Mode::Speculative;
    let (s, d) = next(ms(2));
    t.span(SpanKind::QueueWait, mode, request, 0, s, d, [200, 0, 0, 0]);
    let (s, d) = next(ms(1));
    t.span(SpanKind::Restore, mode, request, 3, s, d, [64, 70, 200, 2]);
    for i in 0..2 {
        let (s, d) = next(ms(30));
        t.span(SpanKind::PrefillChunk, mode, request, 3, s, d, [64 + 68 * i, 68, i, 0]);
    }
    let (s, d) = next(ms(12));
    t.span(SpanKind::FirstToken, mode, request, 3, s, d, [199, 0, 0, 0]);
    let shape = StepShapeWord { batch: 1, graph_batch: 1, k: 2, rows: 3, n_emit: 2, n_acc: 1 };
    let mut samples = vec![];
    for i in 0..steps as u64 {
        let (s, d) = next(ms(10 + i % 7));
        t.step_from(DraftSource::Mtp, mode, request, 3, s, d, 200 + 2 * i, shape, 9);
        samples.push(d.as_micros() as u64);
    }
    t.finish_request(RequestRecord {
        request,
        slot: 3,
        mode,
        k_requested: 2,
        k_effective_max: 2,
        max_batch: 1,
        prompt_tokens: 200,
        cached_tokens: 64,
        prefill_chunks: vec![ChunkRecord { start: 64, rows: 68, dur_us: 30_000 }, ChunkRecord { start: 132, rows: 68, dur_us: 30_000 }],
        ttft_us: 75_000,
        completion_tokens: 1 + 2 * steps,
        decode_steps: steps,
        step_us: Quantiles::of(&samples),
        itl_us: Quantiles::of(&samples),
        mtp_drafted: [steps, steps, 0, 0, 0, 0, 0],
        mtp_accepted: [steps, 0, 0, 0, 0, 0, 0],
        mean_a: 2.0,
        finish: "stop",
        ..Default::default()
    });
}

/// Accepted, rejected and dropped spans, and failed attempts.
fn counts(t: &Telemetry) -> (u64, u64, u64, u64) {
    let x = &t.trace_export;
    (x.accepted(), x.rejected(), x.dropped(), x.failures())
}

/// Spans of a request `serve` recorded, all its steps exported.
const fn spans_of(steps: u64) -> u64 {
    // generate, queue_wait, restore, two passes, first_token, decode
    7 + steps
}

#[test]
fn a_finished_request_becomes_one_trace() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let mut cfg = quick(&c.address);
    cfg.resource.push(("host.name".into(), "a \"quoted\\\" name\n".into()));
    // A name counts once, with what it was given last, and an empty one is none.
    cfg.resource.extend([("service.name".into(), "mine".into()), (String::new(), "nameless".into())]);
    let x = Exporter::start(t.clone(), cfg).unwrap();
    serve(&t, 7, 5, None);
    x.finish(GRACE);

    let post = &c.posts()[0];
    let head: Vec<&str> = post.head.lines().collect();
    assert_eq!(head[0], "POST /v1/traces HTTP/1.1");
    assert!(head.contains(&format!("Host: {}", c.address).as_str()) && head.contains(&"Content-Type: application/json"), "{head:?}");
    let body: serde_json::Value = serde_json::from_str(&post.body).unwrap();
    let resource = body["resourceSpans"][0]["resource"]["attributes"].as_array().unwrap();
    let value = |k: &str| resource.iter().find(|a| a["key"] == k).unwrap()["value"]["stringValue"].as_str().unwrap();
    assert_eq!((value("service.name"), value("host.name")), ("mine", "a \"quoted\\\" name\n"));
    assert_eq!(resource.len(), 4, "{resource:?}");
    let id = value("service.instance.id");
    assert!(id.len() == 36 && &id[14..15] == "4" && "89ab".contains(&id[19..20]), "a random UUID: {id}");

    let s = c.spans();
    let names: Vec<_> = s.iter().map(|s| s["name"].as_str().unwrap()).collect();
    let mut want = vec!["generate", "queue_wait", "restore", "prefill_chunk", "prefill_chunk", "first_token", "decode"];
    want.extend(["decode_step"; 5]);
    assert_eq!(names, want);
    assert!(s.iter().all(|x| x["traceId"] == s[0]["traceId"]), "one trace");
    let parent = |i: usize| s[i]["parentSpanId"].clone();
    assert!(parent(0).is_null(), "nobody sent a trace context");
    assert!((1..7).all(|i| parent(i) == s[0]["spanId"]) && (7..12).all(|i| parent(i) == s[6]["spanId"]), "phases under the request, steps under decode");
    assert!(s.iter().all(|x| x["flags"] == 0x101), "sampled; the parent is not remote");
    assert_eq!((attr(&s[0], "request"), attr(&s[0], "cache"), attr(&s[0], "finish")), (7.into(), "miss".into(), "stop".into()));
    assert_eq!((attr(&s[0], "prompt_tokens"), attr(&s[0], "completion_tokens"), attr(&s[0], "mean_a")), (200.into(), 11.into(), 2.into()));
    assert_eq!((attr(&s[2], "cached_tokens"), attr(&s[2], "cache")), (64.into(), "continuation".into()));
    assert_eq!((attr(&s[4], "start"), attr(&s[4], "rows"), attr(&s[4], "index")), (132.into(), 68.into(), 1.into()));
    assert_eq!((attr(&s[6], "decode_steps"), attr(&s[6], "decode_steps_exported")), (5.into(), 5.into()));
    assert_eq!(attr(&s[6], "mtp.accepted"), serde_json::json!([5, 0, 0, 0, 0, 0, 0]));
    assert_eq!((attr(&s[7], "k"), attr(&s[7], "n_acc"), attr(&s[7], "source")), (2.into(), 1.into(), "mtp".into()));
    // 2 + 1 + 30 + 30 + 12 ms, then steps of 10 to 14 ms.
    let ns = |i: usize, k: &str| s[i][k].as_str().unwrap().parse::<u64>().unwrap();
    let took = |i: usize| ns(i, "endTimeUnixNano") - ns(i, "startTimeUnixNano");
    assert_eq!((took(0) / 1_000_000, took(6) / 1_000_000, took(7) / 1_000_000), (135, 60, 10));
    assert_eq!(counts(&t), (spans_of(5), 0, 0, 0));
}

/// The head of a request to the letter: what the protocol needs, and what this collector asks for.
#[test]
fn a_request_has_the_fields_it_needs_and_those_it_is_given() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let headers = "authorization=Bearer%20a%2Cb, x-scope-orgid=tenant".parse().unwrap();
    let x = Exporter::start(t.clone(), ExporterConfig { headers, ..quick(&format!("http://{}/otel/", c.address)) }).unwrap();
    serve(&t, 1, 1, None);
    x.finish(GRACE);
    let (version, posts) = (env!("CARGO_PKG_VERSION"), c.posts());
    let own =
        format!("Host: {}\r\nUser-Agent: sparkplug-otlp/{version}\r\nContent-Type: application/json\r\nContent-Length: {}", c.address, posts[0].body.len());
    let given = "authorization: Bearer a,b\r\nx-scope-orgid: tenant";
    assert_eq!(posts[0].head, format!("POST /otel/v1/traces HTTP/1.1\r\n{own}\r\nConnection: close\r\n{given}\r\n\r\n"));
    assert_eq!((posts.len(), counts(&t)), (1, (spans_of(1), 0, 0, 0)));
}

#[test]
fn a_trace_continues_the_callers_and_an_unsampled_one_is_left_alone() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    serve(&t, 1, 1, Some(CALLER));
    serve(&t, 2, 1, Some(TraceContext { sampled: false, ..CALLER }));
    serve(&t, 3, 1, None);
    x.finish(GRACE);
    let s = c.spans();
    let root = |request: i64| s.iter().find(|s| s["name"] == "generate" && attr(s, "request") == request);
    let first = root(1).unwrap();
    assert_eq!((&first["traceId"], &first["parentSpanId"]), (&"4bf92f3577b34da6a3ce929d0e0e4736".into(), &"00f067aa0ba902b7".into()));
    assert_eq!(first["flags"], 0x301, "sampled; the parent is known, and on the other side of the network");
    assert_eq!(s.iter().filter(|s| s["traceId"] == first["traceId"]).count() as u64, spans_of(1));
    assert!(root(2).is_none(), "the caller decided against it");
    assert!(root(3).unwrap()["traceId"] != first["traceId"] && root(3).unwrap()["parentSpanId"].is_null());
    assert_eq!(counts(&t), (2 * spans_of(1), 0, 0, 0));
}

/// The trace of a request ends when the request does, which may be long after its last span. A request that
/// never ran has none.
#[test]
fn a_trace_ends_with_its_request() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    let (t0, ms) = (Instant::now(), Duration::from_millis);
    let span = |kind, request, start, took, args| t.span(kind, Mode::LosslessK0, request, 0, t0 + ms(start), ms(took), args);
    for request in [1, 2] {
        t.trace_parent(request, CALLER);
        span(SpanKind::Submitted, request, 0, 0, [200, 100, 0, 1]);
    }
    span(SpanKind::Finished, 1, 0, 5, [Ending::Cancelled as u64, 0, 0, 0]);
    span(SpanKind::QueueWait, 2, 0, 2, [200, 0, 0, 0]);
    span(SpanKind::PrefillChunk, 2, 2, 30, [0, 199, 0, 0]);
    span(SpanKind::Finished, 2, 0, 400, [Ending::Cancelled as u64, 0, 0, 0]);
    t.finish_request(RequestRecord { request: 2, finish: "cancelled", ..Default::default() });
    x.finish(GRACE);
    let s = c.spans();
    assert_eq!(s.iter().map(|s| s["name"].as_str().unwrap()).collect::<Vec<_>>(), ["generate", "queue_wait", "prefill_chunk"]);
    let ns = |k: &str| s[0][k].as_str().unwrap().parse::<u64>().unwrap();
    assert_eq!(((ns("endTimeUnixNano") - ns("startTimeUnixNano")) / 1_000_000, attr(&s[0], "request")), (400, 2.into()));
    assert_eq!(counts(&t), (3, 0, 0, 0));
}

/// A long answer keeps the steps that explain its time, and says how many it left out.
#[test]
fn a_long_answer_exports_its_slowest_steps() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), ExporterConfig { max_steps: 20, ..quick(&c.address) }).unwrap();
    serve(&t, 1, 700, None);
    x.finish(GRACE);
    let s = c.spans();
    let steps: Vec<u64> = s
        .iter()
        .filter(|s| s["name"] == "decode_step")
        .map(|s| {
            (s["endTimeUnixNano"].as_str().unwrap().parse::<u64>().unwrap() - s["startTimeUnixNano"].as_str().unwrap().parse::<u64>().unwrap()) / 1_000_000
        })
        .collect();
    assert_eq!(steps, [16; 20], "a hundred steps took 16 ms, the most");
    let positions: Vec<i64> = s.iter().filter(|s| s["name"] == "decode_step").map(|s| attr(s, "position").as_i64().unwrap()).collect();
    assert!(positions.windows(2).all(|w| w[0] < w[1]), "in order: {positions:?}");
    let decode = s.iter().find(|s| s["name"] == "decode").unwrap();
    assert_eq!((attr(decode, "decode_steps"), attr(decode, "decode_steps_exported")), (700.into(), 20.into()));
    // The span of the whole phase is as long as all 700 steps.
    let ns = |k: &str| decode[k].as_str().unwrap().parse::<u64>().unwrap();
    assert_eq!((ns("endTimeUnixNano") - ns("startTimeUnixNano")) / 1_000_000, 700 * 13);
}

#[test]
fn a_failure_that_may_pass_is_tried_again_with_the_same_request() {
    // Two failures of different kinds, the first with a time to come back at; then it works.
    let c = Collector::start(|n| match n {
        0 => answer("503 Service Unavailable", "Retry-After: 0\r\n", "{\"message\":\"busy\"}"),
        1 => Do::Close,
        _ => ok(),
    });
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    serve(&t, 1, 3, None);
    wait_for("the traces to arrive", || counts(&t).0 > 0);
    let p = c.posts();
    assert_eq!(p.len(), 3);
    assert!(p[0].body == p[1].body && p[1].body == p[2].body, "the same bytes, ids included");
    assert!(p[2].at - p[1].at >= Duration::from_millis(500), "without a Retry-After the exporter waits by itself");
    assert_eq!(counts(&t), (spans_of(3), 0, 0, 2));
    x.finish(GRACE);
    assert_eq!(c.posts().len(), 3, "nothing twice");
}

#[test]
fn a_refused_request_is_not_sent_again() {
    let c = Collector::start(|n| if n == 0 { answer("400 Bad Request", "", "{\"message\":\"no\"}") } else { ok() });
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    serve(&t, 1, 3, None);
    wait_for("the refusal", || counts(&t).1 > 0);
    serve(&t, 2, 4, None);
    x.finish(GRACE);
    assert_eq!((c.posts().len(), counts(&t)), (2, (spans_of(4), spans_of(3), 0, 0)));
}

#[test]
fn a_partial_success_counts_what_was_rejected_and_ends_there() {
    for (body, rejected) in [
        (r#"{"partialSuccess":{"rejectedSpans":"4","errorMessage":"too old"}}"#, 4),
        (r#"{"partialSuccess":{"errorMessage":"rejectedSpans","rejectedSpans":"4"}}"#, 4),
        (r#"{"extension":{"rejectedSpans":"9"},"partialSuccess":{"rejectedSpans":4}}"#, 4),
        (r#"{"partialSuccess":{"rejectedSpans":"\u0034"}}"#, 4),
        (r#"{"partialSuccess":{"errorMessage":"warning"}}"#, 0),
        (r#"{"extension":{"rejectedSpans":"9"}}"#, 0),
    ] {
        let c = Collector::start(move |_| answer("200 OK", "", body));
        let t = Arc::new(Telemetry::default());
        let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
        serve(&t, 1, 3, None);
        x.finish(GRACE);
        assert_eq!((c.posts().len(), counts(&t)), (1, (spans_of(3) - rejected, rejected, 0, 0)), "{body}");
    }
}

/// With nobody listening, traces wait in a queue of bounded size: the newest stay.
#[test]
fn without_a_collector_the_oldest_traces_are_dropped() {
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), ExporterConfig { queue_bytes: 40_000, ..quick(&nobody()) }).unwrap();
    for request in 0..40 {
        serve(&t, request, 10, None);
        std::thread::sleep(Duration::from_millis(60)); // a batch each
    }
    wait_for("the queue to overflow", || counts(&t).2 > 0);
    let (accepted, rejected, dropped, failures) = counts(&t);
    assert_eq!((accepted, rejected), (0, 0));
    assert!(failures >= 1 && dropped % spans_of(10) == 0, "{failures} failures, {dropped} dropped");
    let t0 = Instant::now();
    x.finish(GRACE);
    assert!(t0.elapsed() < Duration::from_secs(5), "a refused connection is not waited for: {:?}", t0.elapsed());
    let (accepted, rejected, dropped, _) = counts(&t);
    assert_eq!((accepted, rejected, dropped), (0, 0, 40 * spans_of(10)), "every span is accounted for");
}

#[test]
fn traces_are_given_up_after_a_while() {
    let c = Collector::start(|_| answer("503 Service Unavailable", "Retry-After: 0\r\n", ""));
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), ExporterConfig { give_up: Duration::from_millis(300), ..quick(&c.address) }).unwrap();
    serve(&t, 1, 3, None);
    wait_for("the traces to be given up", || counts(&t).2 > 0);
    let (accepted, rejected, dropped, failures) = counts(&t);
    assert_eq!((accepted, rejected, dropped), (0, 0, spans_of(3)));
    assert!(failures >= 2, "{failures}");
    x.finish(GRACE);
}

/// `finish` ends at its grace, whether the collector reads nothing or never answers.
#[test]
fn stopping_does_not_wait_for_a_collector_that_hangs() {
    for what in [Do::Hang, Do::Ignore] {
        let w = what.clone();
        let c = Collector::start(move |_| w.clone());
        let t = Arc::new(Telemetry::default());
        let x = Exporter::start(t.clone(), ExporterConfig { timeout: Duration::from_secs(60), ..quick(&c.address) }).unwrap();
        serve(&t, 1, 3, None);
        wait_for("the request to hang", || c.hanging() == 1);
        let t0 = Instant::now();
        x.finish(Duration::from_millis(300));
        assert!(t0.elapsed() < Duration::from_secs(3), "{what:?}: {:?}", t0.elapsed());
    }
}

/// What is left at the end goes out within the grace, in as many requests as it takes.
#[test]
fn finishing_sends_what_is_left() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), ExporterConfig { interval: Duration::from_secs(3_600), ..quick(&c.address) }).unwrap();
    (0..30).for_each(|request| serve(&t, request, 128, None));
    x.finish(GRACE);
    assert_eq!(counts(&t), (30 * spans_of(128), 0, 0, 0));
    assert_eq!(c.spans().iter().filter(|s| s["name"] == "generate").count(), 30);
    let sizes: Vec<usize> = c.posts().iter().map(|p| p.body.len()).collect();
    assert!(sizes.len() > 1 && sizes.iter().all(|&n| n <= 1 << 20), "what a proxy takes by default: {sizes:?}");
}

/// A collector may take longer for a request than the traces for the next ones take to come. With a request for
/// each batch it would fall behind for good, however short they are, and the last ones would be lost.
#[test]
fn a_slow_collector_gets_every_trace() {
    let c = Collector::start(|_| {
        std::thread::sleep(Duration::from_millis(500));
        ok()
    });
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    for request in 0..40 {
        serve(&t, request, 3, None);
        std::thread::sleep(Duration::from_millis(60)); // a batch for every other one
    }
    x.finish(GRACE / 2);
    assert_eq!(counts(&t), (40 * spans_of(3), 0, 0, 0));
    assert_eq!(c.spans().len() as u64, 40 * spans_of(3));
}

/// A trace that is longer than a request is meant to be goes alone, and whole.
#[test]
fn a_trace_longer_than_a_request_has_one_to_itself() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), ExporterConfig { interval: Duration::from_secs(3_600), max_steps: usize::MAX, ..quick(&c.address) }).unwrap();
    for (request, steps) in [(1, 5), (2, 4_000), (3, 5)] {
        serve(&t, request, steps, None);
    }
    x.finish(GRACE);
    assert_eq!(c.posts().iter().map(|p| p.body.len() > 1 << 20).collect::<Vec<_>>(), [false, true, false]);
    let sent = 2 * spans_of(5) + spans_of(4_000);
    assert_eq!((c.spans().len() as u64, counts(&t)), (sent, (sent, 0, 0, 0)));
}

/// "For ever" is a time like any other.
#[test]
fn no_duration_is_too_long() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let long = Duration::MAX;
    let x = Exporter::start(t.clone(), ExporterConfig { interval: long, timeout: long, give_up: long, ..quick(&c.address) }).unwrap();
    serve(&t, 1, 1, None);
    x.finish(long);
    assert_eq!(counts(&t), (spans_of(1), 0, 0, 0));
}

#[test]
fn an_exporter_needs_telemetry_and_an_engine_of_its_own() {
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&nobody())).unwrap();
    let again = Exporter::start(t.clone(), quick(&nobody())).err().unwrap();
    assert!(again.to_string().contains("already"), "{again}");
    drop(x);
    let off = Arc::new(Telemetry::new(sparkplug_core::telemetry::TelemetryConfig { enabled: false, ..Default::default() }));
    assert!(Exporter::start(off, quick(&nobody())).err().unwrap().to_string().contains("off"));
}

/// Every span this exporter was given, whatever became of it.
fn dealt_with(t: &Telemetry) -> u64 {
    let (accepted, rejected, dropped, _) = counts(t);
    accepted + rejected + dropped
}

/// "Come back in 0 seconds" is taken at its word but for a moment: a megabyte again and again, as fast
/// as it goes, would cost the machine that serves.
#[test]
fn a_collector_that_says_at_once_is_not_asked_without_a_pause() {
    let c = Collector::start(|_| answer("503 Service Unavailable", "Retry-After: 0\r\n", ""));
    let t = Arc::new(Telemetry::default());
    let t0 = Instant::now();
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    serve(&t, 1, 3, None);
    wait_for("the first attempts", || counts(&t).3 >= 3);
    std::thread::sleep(Duration::from_millis(400));
    let (attempts, took) = (counts(&t).3, t0.elapsed());
    assert!(attempts as u128 <= 1 + took.as_millis() / 100, "{attempts} attempts in {took:?}");
    drop(x);
}

/// In an outage longer than `give_up` the traces that are given up make way for the next ones, which wait
/// as they would have.
#[test]
fn the_wait_after_a_failure_is_the_collectors_and_not_the_batchs() {
    let c = Collector::start(|_| Do::Close);
    let t = Arc::new(Telemetry::default());
    let t0 = Instant::now();
    let x = Exporter::start(t.clone(), ExporterConfig { give_up: Duration::from_millis(50), ..quick(&c.address) }).unwrap();
    for request in 0..20 {
        serve(&t, request, 3, None);
        std::thread::sleep(Duration::from_millis(60)); // a batch each
    }
    let (attempts, took) = (counts(&t).3, t0.elapsed());
    assert!(attempts as u128 <= 1 + took.as_millis() / 500, "the shortest wait is half a second: {attempts} attempts in {took:?}");
    x.finish(GRACE);
    assert_eq!((counts(&t).2, dealt_with(&t)), (20 * spans_of(3), 20 * spans_of(3)));
}

/// A collector that answers "not now" to the last traces gets the moment it asks for, if the grace has
/// it.
#[test]
fn stopping_waits_for_a_collector_that_asks_for_a_moment() {
    let later = |seconds: u32| answer("503 Service Unavailable", &format!("Retry-After: {seconds}\r\n"), "");
    let c = Collector::start(move |n| if n < 2 { later(0) } else { ok() });
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), ExporterConfig { interval: Duration::from_secs(3_600), ..quick(&c.address) }).unwrap();
    serve(&t, 1, 3, None);
    x.finish(GRACE);
    assert_eq!(counts(&t), (spans_of(3), 0, 0, 2));

    // One that asks for more than there is does not hold up the end.
    let c = Collector::start(move |_| later(3_600));
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), ExporterConfig { interval: Duration::from_secs(3_600), ..quick(&c.address) }).unwrap();
    (0..3).for_each(|request| serve(&t, request, 3, None));
    let t0 = Instant::now();
    x.finish(GRACE);
    assert!(t0.elapsed() < GRACE / 2, "{:?}", t0.elapsed());
    assert_eq!(counts(&t), (0, 0, 3 * spans_of(3), 1));
}

/// Neither a collector that hangs nor an exporter that is dropped leaves a thread behind, or spans that
/// nobody has counted.
#[test]
fn an_attempt_ends_when_the_exporter_does() {
    for (what, grace) in [(Do::Hang, Some(500)), (Do::Ignore, Some(500)), (Do::Hang, None)] {
        let w = what.clone();
        let c = Collector::start(move |_| w.clone());
        let t = Arc::new(Telemetry::default());
        let x = Exporter::start(t.clone(), ExporterConfig { timeout: Duration::from_secs(60), ..quick(&c.address) }).unwrap();
        serve(&t, 1, 3, None);
        wait_for("the request to hang", || c.hanging() == 1);
        serve(&t, 2, 3, None);
        match grace {
            Some(ms) => x.finish(Duration::from_millis(ms)),
            None => drop(x),
        }
        // Both threads hold the telemetry until they end.
        wait_for("the exporter's threads to end", || Arc::strong_count(&t) == 1);
        assert_eq!((counts(&t).2, dealt_with(&t)), (2 * spans_of(3), 2 * spans_of(3)), "{what:?}, {grace:?}");
    }
}

/// One number that JSON or OTLP has no room for would cost every trace in the request.
#[test]
fn no_number_breaks_the_payload() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    for (request, mean_a) in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300, 5e-324, -0.0].into_iter().enumerate() {
        let request = request as u64;
        t.span(SpanKind::QueueWait, Mode::LosslessK0, request, 0, Instant::now(), Duration::ZERO, [u64::MAX, 0, 0, 0]);
        t.finish_request(RequestRecord { request, mean_a, ttft_us: u64::MAX, finish: "stop", ..Default::default() });
    }
    x.finish(GRACE);
    let s = c.spans();
    let roots: Vec<_> = s.iter().filter(|s| s["name"] == "generate").collect();
    let means: Vec<_> = roots.iter().map(|s| attr(s, "mean_a")).collect();
    assert_eq!(means[..3], ["NaN", "Infinity", "-Infinity"], "as ProtoJSON writes them");
    assert_eq!((means[3].as_f64(), means[4].as_f64(), means[5].as_f64()), (Some(1e300), Some(5e-324), Some(0.0)));
    assert!(roots.iter().all(|s| attr(s, "ttft_us") == i64::MAX), "an integer of OTLP has a sign");
}

/// An id of zeros is no id: a span that has one is thrown away by whoever receives it.
#[test]
fn a_caller_without_a_valid_id_is_none() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    serve(&t, 1, 1, Some(TraceContext { trace_id: 0, ..CALLER }));
    serve(&t, 2, 1, Some(TraceContext { span_id: 0, ..CALLER }));
    x.finish(GRACE);
    let s = c.spans();
    assert_eq!(s.iter().filter(|s| s["name"] == "generate" && s["parentSpanId"].is_null()).count(), 2, "{s:?}");
    assert_eq!(counts(&t), (2 * spans_of(1), 0, 0, 0));
}

/// The engine drops the record of a request when 1,024 are unread. Its spans are not kept for ever, and
/// count as lost, at the end if not before. A long answer that is still running is none of those, however
/// old it is.
#[test]
fn spans_without_a_record_are_counted_as_lost() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    let span = |kind, request, args| t.span(kind, Mode::LosslessK0, request, 0, Instant::now(), Duration::ZERO, args);
    t.trace_parent(0, CALLER);
    span(SpanKind::QueueWait, 0, [3, 0, 0, 0]);
    for request in 1..=300 {
        if request <= 10 {
            t.trace_parent(request, TraceContext { sampled: false, ..CALLER }); // nobody wanted these
        }
        span(SpanKind::QueueWait, request, [3, 0, 0, 0]);
        span(SpanKind::Finished, request, [Ending::Cancelled as u64, 0, 0, 0]);
    }
    // 256 may be open: the 45 oldest that have ended go, each with a span and the one around it.
    wait_for("the spans to be counted", || dealt_with(&t) >= 35 * 2);
    span(SpanKind::FirstToken, 0, [2, 0, 0, 0]);
    t.finish_request(RequestRecord { request: 0, finish: "stop", ..Default::default() });
    x.finish(GRACE);
    assert_eq!(counts(&t), (3, 0, 290 * 2, 0), "at the end all of them");
    let s = c.spans();
    assert_eq!(s.iter().map(|s| s["name"].as_str().unwrap()).collect::<Vec<_>>(), ["generate", "queue_wait", "first_token"]);
    assert_eq!(s[0]["traceId"], "4bf92f3577b34da6a3ce929d0e0e4736", "it is still the caller's");
}

/// More requests may end between two looks at the ring than run at any one time, above all when the
/// exporter's thread had to wait for a processor. Their records are there, so none of them is lost.
#[test]
fn a_burst_of_requests_loses_none() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    for request in 0..1_000 {
        t.span(SpanKind::QueueWait, Mode::LosslessK0, request, 0, Instant::now(), Duration::ZERO, [3, 0, 0, 0]);
        t.finish_request(RequestRecord { request, finish: "cancelled", ..Default::default() });
    }
    x.finish(GRACE);
    assert_eq!(counts(&t), (1_000 * 2, 0, 0, 0));
    assert_eq!(c.spans().len(), 1_000 * 2);
}

/// Requests that end on many threads at once: every span arrives once, in the trace of its request.
#[test]
fn requests_from_many_threads_keep_their_spans_apart() {
    let c = Collector::start(|_| ok());
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    std::thread::scope(|s| {
        for thread in 0..8 {
            let t = &t;
            s.spawn(move || (0..20).for_each(|i| serve(t, 100 * thread + i, (i % 5) as u32 * 4, None)));
        }
    });
    x.finish(GRACE);
    let s = c.spans();
    let mut traces: std::collections::HashMap<&str, Vec<&serde_json::Value>> = Default::default();
    for span in &s {
        traces.entry(span["traceId"].as_str().unwrap()).or_default().push(span);
    }
    assert_eq!(traces.len(), 160);
    for spans in traces.values() {
        let root = spans.iter().find(|s| s["name"] == "generate").unwrap();
        let steps = attr(root, "request").as_u64().unwrap() % 100 % 5 * 4;
        // Without a step there is no `decode` either.
        assert_eq!(spans.len() as u64, if steps == 0 { spans_of(0) - 1 } else { spans_of(steps) });
    }
    assert_eq!(counts(&t), (s.len() as u64, 0, 0, 0));
}

/// Without a trace there is nothing to say: neither from an exporter that had none, nor from one whose
/// callers did not want theirs.
#[test]
fn nothing_is_sent_without_a_trace() {
    let connections = Arc::new(AtomicUsize::new(0));
    let n = connections.clone();
    let c = Collector::start(move |_| {
        n.fetch_add(1, Ordering::SeqCst);
        ok()
    });
    for requests in [0, 3] {
        let t = Arc::new(Telemetry::default());
        let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
        (0..requests).for_each(|request| serve(&t, request, 3, Some(TraceContext { sampled: false, ..CALLER })));
        x.finish(GRACE);
        assert_eq!((connections.load(Ordering::SeqCst), counts(&t)), (0, (0, 0, 0, 0)));
    }
}

/// One exporter with settings, requests, a collector and an end that `seed` chooses.
fn anything(seed: u64) {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut any = move |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 32) as usize % n
    };
    let ms = Duration::from_millis;
    let moods: Vec<usize> = (0..50).map(|_| any(12)).collect();
    let c = Collector::start(move |n| match moods[n % moods.len()] {
        0 => answer("503 Service Unavailable", "Retry-After: 0\r\n", ""),
        1 => answer("400 Bad Request", "", ""),
        2 => answer("200 OK", "", "{\"partialSuccess\":{\"rejectedSpans\":\"1\"}}"),
        3 => Do::Early("HTTP/1.1 413 X\r\nContent-Length: 0\r\n\r\n".into()),
        4 => Do::Answer("HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n{".into()),
        5 => Do::Close,
        6 => Do::Hang,
        _ => ok(),
    });
    let max_steps = [0, 3, 128][any(3)];
    let cfg = ExporterConfig {
        interval: ms([1, 20, 100_000][any(3)]),
        timeout: ms([60, 5_000][any(2)]),
        give_up: ms([0, 200, 300_000][any(3)]),
        queue_bytes: [0, 20_000, 16 << 20][any(3)],
        max_steps,
        ..ExporterConfig::new(c.address.parse().unwrap())
    };
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), cfg).unwrap();
    let mut spans = 0;
    for request in 0..any(40) {
        let (sampled, steps, id, now) = (any(8) > 0, any(6), request as u64, Instant::now());
        if !sampled || any(3) == 0 {
            t.trace_parent(id, TraceContext { trace_id: 1 + request as u128, sampled, ..CALLER });
        }
        t.span(SpanKind::QueueWait, Mode::LosslessK0, id, 0, now, ms(1), [1, 0, 0, 0]);
        (1..=steps as u32).for_each(|i| t.step(Mode::LosslessK0, id, 0, now + ms(1) * i, ms(1), 0, StepShapeWord::default(), 0));
        t.span(SpanKind::Finished, Mode::LosslessK0, id, 0, now, ms(9), [Ending::Stop as u64, 0, 0, 0]);
        // One in five without a record, as when the engine had no room for it.
        if any(5) > 0 {
            t.finish_request(RequestRecord { request: id, finish: "stop", ..Default::default() });
        }
        if sampled {
            spans += 2 + if steps > 0 { 1 + steps.min(max_steps) } else { 0 };
        }
        if any(4) == 0 {
            std::thread::sleep(ms(any(20) as u64));
        }
    }
    match any(4) {
        0 => drop(x),
        n => x.finish(ms([0, 50, 500][n - 1])),
    }
    wait_for("the exporter's threads to end", || Arc::strong_count(&t) == 1);
    assert_eq!(dealt_with(&t), spans as u64, "seed {seed}: {:?}", counts(&t));
    let got = c.spans();
    let got: std::collections::HashSet<_> = got.iter().map(|s| (s["traceId"].as_str(), s["spanId"].as_str())).collect();
    assert!(counts(&t).0 <= got.len() as u64, "seed {seed}: {:?}, and {} arrived", counts(&t), got.len());
}

/// Whichever way settings, collectors, lost records and ends come together: once the exporter is gone each
/// span is in one of the three counters.
#[test]
fn every_span_is_accounted_for_however_it_ends() {
    std::thread::scope(|s| {
        for thread in 0..8 {
            s.spawn(move || (0..6).for_each(|i| anything(8 * i + thread)));
        }
    });
}

/// Whatever a collector does, each span ends up in one of the three counters, and the counters say what
/// it did.
#[test]
fn every_span_is_accounted_for_whatever_the_collector_does() {
    // By attempt: what the collector does, and whether the specification says to try the same request again.
    let react = |n: usize| match n {
        1 => (answer("503 Service Unavailable", "Retry-After: 0\r\n", "busy"), true),
        3 => (answer("400 Bad Request", "", "{}"), false),
        4 => (Do::Drip("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n".into()), false),
        5 => (answer("200 OK", "", "{\"partialSuccess\":{\"rejectedSpans\":\"2\",\"errorMessage\":\"too old\"}}"), false),
        6 => (Do::Answer("SSH-2.0-OpenSSH_9.6\r\n\r\n".into()), true),
        8 => (Do::Drip("HTTP/1.1 429 X\r\nRetry-After: 0\r\nContent-Length: 5\r\n\r\nslow!".into()), true),
        10 => (Do::Early("HTTP/1.1 413 X\r\nContent-Length: 0\r\n\r\n".into()), false),
        _ => (ok(), false),
    };
    let c = Collector::start(move |n| react(n).0);
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    let (mut attempt, mut want) = (0, (0, 0, 0, 0));
    for request in 0..12 {
        let steps = request % 4 + 1;
        serve(&t, request, steps as u32, None);
        while react(attempt).1 {
            (attempt, want.3) = (attempt + 1, want.3 + 1);
        }
        let refused = match attempt {
            3 | 10 => spans_of(steps),
            5 => 2,
            _ => 0,
        };
        attempt += 1;
        (want.0, want.1) = (want.0 + spans_of(steps) - refused, want.1 + refused);
        // Dealt with before the next one, so that each request is a batch.
        wait_for("the request to be dealt with", || dealt_with(&t) == want.0 + want.1);
        assert_eq!(counts(&t), want, "request {request}");
    }
    assert!(attempt > 10 && want.3 == 3, "it did all of it: {attempt} attempts, {want:?}");
    x.finish(GRACE);
    assert_eq!(counts(&t), want);
}

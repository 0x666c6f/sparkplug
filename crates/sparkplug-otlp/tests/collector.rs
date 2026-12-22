//! The exporter against a collector that accepts, refuses, stalls, comes back or is not there.
//! The requests are recorded by hand, as the engine records its own.
mod common;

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
    assert_eq!((value("service.name"), value("host.name")), ("sparkplug", "a \"quoted\\\" name\n"));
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
    let c = Collector::start(|_| answer("200 OK", "", "{\"partialSuccess\":{\"rejectedSpans\":\"4\",\"errorMessage\":\"too old\"}}"));
    let t = Arc::new(Telemetry::default());
    let x = Exporter::start(t.clone(), quick(&c.address)).unwrap();
    serve(&t, 1, 3, None);
    x.finish(GRACE);
    assert_eq!((c.posts().len(), counts(&t)), (1, (spans_of(3) - 4, 4, 0, 0)));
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
    assert_eq!(counts(&t).2, 40 * spans_of(10), "every span is accounted for");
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
    assert!(c.posts().iter().all(|p| p.body.len() < 2 << 20), "{:?}", c.posts().iter().map(|p| p.body.len()).collect::<Vec<_>>());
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

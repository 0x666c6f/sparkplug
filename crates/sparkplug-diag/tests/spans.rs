//! The parts that come from the ring of the last spans.
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use sparkplug_core::telemetry::{span_json, FlightRecorder, Mode, RequestRecord, SpanKind, StepShapeWord, Telemetry, TelemetryConfig};
use sparkplug_diag::{fault, trace};

/// What an engine tells of one request and its steps.
fn a_request(tel: &Telemetry, id: u64, steps: u64) {
    let (t, ms) = (Instant::now(), Duration::from_millis);
    let slot = (id % 2) as u32;
    let mode = [Mode::LosslessK0, Mode::Speculative, Mode::Lossy][id as usize % 3];
    tel.span(SpanKind::QueueWait, mode, id, slot, t, ms(1), [500 + id, 0, 0, 0]);
    tel.span(SpanKind::Restore, mode, id, slot, t, ms(3), [256, 300, 500 + id, id % 3]);
    tel.span(SpanKind::PrefillChunk, mode, id, slot, t, ms(70), [256, 244 + id, 0, 0]);
    tel.span(SpanKind::FirstToken, mode, id, slot, t, ms(2), [500 + id, 0, 0, 0]);
    for i in 0..steps {
        let shape = StepShapeWord { batch: 2, graph_batch: 2, k: 2, rows: 3, n_emit: 2, n_acc: 1 };
        tel.step(mode, id, slot, t + ms(18 * i), ms(18), 501 + id + 2 * i, shape, 1000 + i);
        tel.batch(t + ms(18 * i), ms(18), 2, 2, 2);
    }
    tel.finish_request(RequestRecord { request: id, finish: "stop", ..Default::default() });
}

/// The file of `--trace-out` for the same spans, without the records of the requests.
fn recorded(tel: &Arc<Telemetry>, while_it_runs: impl FnOnce()) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("trace.jsonl");
    let recorder = FlightRecorder::start(tel.clone(), &path).unwrap();
    while_it_runs();
    recorder.finish().unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    text.lines().filter(|l| !l.starts_with("{\"type\":\"request\"")).map(str::to_string).collect()
}

fn bundled(tel: &Telemetry) -> Vec<String> {
    let part = trace(tel, &[]);
    assert_eq!(part.path, "trace.jsonl");
    let text = String::from_utf8(part.bytes).unwrap();
    assert!(text.ends_with("}\n"));
    text.lines().map(str::to_string).collect()
}

#[test]
fn the_trace_is_what_the_flight_recorder_writes() {
    let tel = Arc::new(Telemetry::default());
    a_request(&tel, 1, 3);
    let recorder = recorded(&tel, || (2..9).for_each(|id| a_request(&tel, id, 40 * id)));
    let bundle = bundled(&tel);
    assert_eq!(recorder.len(), 2 + 8 * 4 + 2 * (3 + 40 * (2..9).sum::<usize>()));
    for (i, (b, r)) in bundle.iter().zip(&recorder).enumerate() {
        assert_eq!(b, r, "line {i}");
    }
    assert_eq!(bundle.len(), recorder.len());
    assert!(bundle[0].starts_with("{\"type\":\"meta\",\"version\":1,") && bundle.last().unwrap().starts_with("{\"type\":\"end\","));
}

#[test]
fn also_when_the_ring_has_lost_the_first_ones_or_has_none() {
    let tel = Arc::new(Telemetry::new(TelemetryConfig { ring_capacity: 64, ..Default::default() }));
    a_request(&tel, 1, 100);
    let bundle = bundled(&tel);
    assert_eq!(bundle, recorded(&tel, || ()));
    assert_eq!((bundle.len(), bundle.last().unwrap().as_str()), (66, "{\"type\":\"end\",\"spans\":204,\"lost\":140,\"records_dropped\":0}"));

    let none = Arc::new(Telemetry::default());
    assert_eq!(bundled(&none), recorded(&none, || ()));
    let off = Arc::new(Telemetry::new(TelemetryConfig { enabled: false, ..Default::default() }));
    a_request(&off, 1, 100);
    assert_eq!((bundled(&off), bundled(&off).len()), (recorded(&off, || ()), 2));
}

#[test]
fn labels_stand_at_the_end_of_the_first_line() {
    let part = trace(&Telemetry::default(), &[("runtime_profile", "balanced"), ("runtime_profile_requested", "au\"to")]);
    let text = String::from_utf8(part.bytes).unwrap();
    let first = text.lines().next().unwrap();
    assert!(first.ends_with(",\"telemetry_enabled\":true,\"runtime_profile\":\"balanced\",\"runtime_profile_requested\":\"au\\\"to\"}"), "{first}");
    assert_eq!(serde_json::from_str::<serde_json::Value>(first).unwrap()["runtime_profile_requested"], "au\"to");
}

#[test]
fn a_fault_has_the_last_64_spans() {
    let tel = common::full_ring();
    let part = fault("K05: \"the device\" does not answer", &tel);
    let v: serde_json::Value = serde_json::from_slice(&part.bytes).unwrap();
    assert_eq!((part.path, v["error"].as_str()), ("fault.json", Some("K05: \"the device\" does not answer")));
    let mut last = vec![];
    tel.ring.read_from(&mut (20_000 - 64), &mut last);
    let last: Vec<serde_json::Value> = last.iter().map(|s| serde_json::from_str(&span_json(s)).unwrap()).collect();
    assert_eq!((last.len(), v["spans"].as_array()), (64, Some(&last)));
    assert_eq!(v["panics"], serde_json::json!({"engine": 0, "http": 0, "background": 0, "last": []}));

    let v: serde_json::Value = serde_json::from_slice(&fault("", &Telemetry::default()).bytes).unwrap();
    assert_eq!(v["spans"], serde_json::json!([]));
}

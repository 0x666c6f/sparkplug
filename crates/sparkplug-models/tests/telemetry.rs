//! T-1…T-5: default-on telemetry at seam S1 (ADR-007): exact per-request records, cache outcome
//! classes, sub-millisecond histograms and the JSONL flight recorder.
mod common;

use common::*;
use serde_json::Value;
use sparkplug_core::engine::{Event, GenerateRequest};
use sparkplug_core::telemetry::{CacheOutcome, FlightRecorder, Mode};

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
    assert_eq!(q["mtp"]["drafted"], serde_json::json!([0, 0]));
    for k in ["p50", "p95", "p99", "max"] {
        assert!(q["itl_us"][k].is_u64(), "{k}: {q}");
    }
    assert!(q["ttft_us"].as_u64().unwrap() >= q["queue_wait_us"].as_u64().unwrap());
    let step = v.iter().find(|x| x["kind"] == "decode_step").unwrap();
    assert_eq!(step["batch"], 1);
    assert_eq!(step["k"], 0);
    assert_eq!(step["mode"], "lossless_k0");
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
}

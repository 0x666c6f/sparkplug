//! The exporter on a running engine (the tiny fixture on the reference backend): whatever the
//! collector does the engine takes no longer, and a trace says what the flight record says.
mod common;

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use common::*;
use serde_json::Value;
use sparkplug_core::engine::{emitted_tokens, Engine, EngineConfig, EngineParts, GenerateRequest, HeadConfig, RouterConfig};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::telemetry::FlightRecorder;
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig};
use sparkplug_format::MemStore;
use sparkplug_otlp::{Exporter, ExporterConfig};

fn engine() -> Engine {
    static ARTIFACT: OnceLock<Vec<u8>> = OnceLock::new();
    let artifact = ARTIFACT.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (_, r) = sparkplug_format::fixture::build_artifact(dir.path(), 7, RecipeId::W25_INT4_MXFP8).unwrap();
        std::fs::read(r.output).unwrap()
    });
    let store = Arc::new(MemStore::from_bytes(artifact).unwrap());
    let arch = sparkplug_models::arch_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    let mut backend = ReferenceBackend::new();
    let pool = PoolConfig { slots: 4, capacity_tokens: 1024, checkpoint_budget: 8 << 20, turn_keep: 4 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, &mut backend).unwrap();
    let head = HeadConfig { screen: false, ..Default::default() };
    let cfg = EngineConfig { max_context: 1024, max_concurrency: 4, max_prefill_rows: 64, default_k: 2, queue_capacity: 32, head, ..Default::default() };
    Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(backend), pool: Box::new(pool) }).unwrap()
}

fn request(i: u32, tokens: u32) -> GenerateRequest {
    let prompt: Vec<TokenId> = std::iter::once(1).chain((0..90 + i).map(|t| 3 + (t * 7 + i * 13) % 500)).collect();
    GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt, tokens) }
}

/// Twelve requests, four at a time: what they said and how long the engine took.
fn work(e: &Engine) -> (Vec<Vec<TokenId>>, Duration) {
    let t = Instant::now();
    let running: Vec<_> = (0..12).map(|i| e.submit(request(i, 40)).unwrap()).collect();
    let said = running.into_iter().map(|g| emitted_tokens(&g.collect_blocking())).collect();
    (said, t.elapsed())
}

#[test]
fn a_slow_or_dead_collector_never_delays_the_engine() {
    let (want, alone) = work(&engine());
    println!("no exporter: {alone:?}");
    // One attempt may take a minute. An engine that waited for the collector once would, too.
    let minute = Duration::from_secs(60);
    for what in [Some(Do::Hang), Some(Do::Ignore), None] {
        let name = format!("{what:?}");
        let c = Collector::start(move |_| what.clone().unwrap_or(Do::Close));
        let to = if name == "None" { nobody() } else { c.address.clone() };
        let e = engine();
        let t = e.telemetry();
        let cfg = ExporterConfig { interval: Duration::from_millis(1), timeout: minute, queue_bytes: 100_000, ..ExporterConfig::new(to.parse().unwrap()) };
        let x = Exporter::start(t.clone(), cfg).unwrap();
        // The first trace runs into the collector and stays there.
        e.submit(request(99, 3)).unwrap().collect_blocking();
        wait_for("the exporter to be stuck", || c.hanging() == 1 || t.trace_export.failures() > 0);
        let (said, took) = work(&e);
        println!("{name}: {took:?}");
        assert_eq!(said, want, "{name}");
        assert!(took < minute / 3, "{name}: the engine took {took:?}, {alone:?} without an exporter");
        assert_eq!((t.trace_export.accepted(), t.records_dropped()), (0, 0), "{name}: nothing was delivered, and the exporter kept up with the engine");
        let t0 = Instant::now();
        x.finish(Duration::from_millis(200));
        assert!(t0.elapsed() < minute / 3, "{name}");
    }
}

/// The flight record and the traces of the same engine: the same spans with the same fields, the
/// same numbers per request under the same names, at the time of day they happened.
#[test]
fn a_trace_says_what_the_flight_record_says() {
    let c = Collector::start(|_| ok());
    let e = engine();
    let t = e.telemetry();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("trace.jsonl");
    let recorder = FlightRecorder::start(t.clone(), &path).unwrap();
    let x = Exporter::start(t.clone(), ExporterConfig::new(c.address.parse().unwrap())).unwrap();
    let now = || SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_micros() as u64;
    let before = now();
    work(&e);
    let after = now();
    x.finish(Duration::from_secs(10));
    recorder.finish().unwrap();
    let lines: Vec<Value> = std::fs::read_to_string(&path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let spans = c.spans();
    let us = |s: &Value, k: &str| s[k].as_str().unwrap().parse::<u64>().unwrap() / 1_000;

    let mut traces: BTreeMap<i64, Vec<&Value>> = BTreeMap::new();
    let mut request_of = BTreeMap::new();
    for s in spans.iter().filter(|s| s["name"] == "generate") {
        request_of.insert(s["traceId"].as_str().unwrap(), attr(s, "request").as_i64().unwrap());
    }
    for s in &spans {
        traces.entry(request_of[s["traceId"].as_str().unwrap()]).or_default().push(s);
    }
    let records: Vec<&Value> = lines.iter().filter(|l| l["type"] == "request").collect();
    assert_eq!((records.len(), traces.len()), (12, 12));
    for r in records {
        let trace = &traces[&r["request"].as_i64().unwrap()];
        let (root, decode) = (trace.iter().find(|s| s["name"] == "generate").unwrap(), trace.iter().find(|s| s["name"] == "decode").unwrap());
        for s in [root, decode] {
            for a in s["attributes"].as_array().unwrap() {
                let name = a["key"].as_str().unwrap().strip_prefix("sparkplug.").unwrap();
                if name == "decode_steps_exported" {
                    continue; // of the trace, not of the request
                }
                let recorded = name.split('.').fold(r, |v, k| &v[k]);
                assert_eq!(attr(s, name).as_f64().map_or(attr(s, name), Value::from), recorded.as_f64().map_or(recorded.clone(), Value::from), "{name}");
            }
        }
        // The spans, by name and in order: the same number, times and fields. The first and the last one
        // are the root's: when the request came and when it ended.
        let mut recorded: Vec<&Value> = lines.iter().filter(|l| l["type"] == "span" && l["request"] == r["request"]).collect();
        let (first, last) = (recorded.remove(0), recorded.pop().unwrap());
        assert_eq!((&first["kind"], &last["kind"]), (&"submitted".into(), &"finished".into()));
        assert_eq!((&first["t_us"], &last["t_us"]), (&submitted(&lines, r).into(), &submitted(&lines, r).into()));
        assert_eq!(us(root, "endTimeUnixNano") - us(root, "startTimeUnixNano"), last["dur_us"].as_u64().unwrap());
        let exported: Vec<&&Value> = trace.iter().filter(|s| s["name"] != "generate" && s["name"] != "decode").collect();
        assert_eq!(exported.len(), recorded.len());
        for (x, l) in exported.iter().zip(recorded) {
            assert_eq!(x["name"], l["kind"]);
            assert_eq!(us(x, "endTimeUnixNano") - us(x, "startTimeUnixNano"), l["dur_us"].as_u64().unwrap());
            assert_eq!(us(x, "startTimeUnixNano") - us(root, "startTimeUnixNano"), l["t_us"].as_u64().unwrap() - submitted(&lines, r));
            let fields = l.as_object().unwrap().iter().filter(|(k, _)| !["type", "kind", "t_us", "dur_us", "request", "slot", "mode"].contains(&k.as_str()));
            let fields: BTreeMap<_, _> = fields.map(|(k, v)| (k.clone(), v.clone())).collect();
            let attributes = x["attributes"].as_array().unwrap().iter().map(|a| a["key"].as_str().unwrap().strip_prefix("sparkplug.").unwrap());
            assert_eq!(attributes.map(|k| (k.to_string(), attr(x, k))).collect::<BTreeMap<_, _>>(), fields);
        }
        // 5 ms for the clocks: one is read when a request finishes, the other here.
        assert!(us(root, "startTimeUnixNano") + 5_000 >= before && us(root, "endTimeUnixNano") <= after + 5_000, "at the time of day it ran");
    }
}

/// When request `r` was submitted, on the flight record's clock.
fn submitted(lines: &[Value], r: &Value) -> u64 {
    lines.iter().find(|l| l["kind"] == "queue_wait" && l["request"] == r["request"]).unwrap()["t_us"].as_u64().unwrap()
}

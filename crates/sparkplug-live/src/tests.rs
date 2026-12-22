//! The whole of it on the reference backend: the thread, its viewers, and every page.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{OnceLock, Weak};
use std::time::Instant;

use serde_json::Value;

use super::*;
use crate::schema::{Frame, Phase, Snapshot};
use crate::testing::{engine, request, sources};

fn quick() -> LiveConfig {
    LiveConfig { frame_every: Duration::from_millis(20), idle_every: Duration::from_millis(50), ..Default::default() }
}

/// Waits for `what` for at most twenty seconds.
fn until<T>(what: &str, mut look: impl FnMut() -> Option<T>) -> T {
    let t = Instant::now();
    loop {
        if let Some(found) = look() {
            return found;
        }
        assert!(t.elapsed() < Duration::from_secs(20), "{what}");
        std::thread::sleep(Duration::from_millis(3));
    }
}

fn next_frame(v: &mut Viewer) -> Frame {
    until("a frame", || v.frames.has_changed().unwrap().then_some(()));
    serde_json::from_str(&v.frames.borrow_and_update()).unwrap()
}

/// The first event of that name that fits, among those that have come and those that will.
fn hear<T: serde::de::DeserializeOwned>(v: &mut Viewer, heard: &mut Vec<Event>, name: &str, fits: impl Fn(&T) -> bool) -> T {
    until(name, || {
        heard.extend(std::iter::from_fn(|| v.events.try_recv().ok()));
        heard.iter().filter(|e| e.name == name).map(|e| serde_json::from_str(&e.data).unwrap()).find(&fits)
    })
}

/// As the server wires it: `/metrics` has the series of the engine, and then those from here.
fn wired(engine: &Arc<Engine>, cfg: LiveConfig, turns: Option<u64>) -> Arc<Live> {
    let mut src = sources(engine);
    let (theirs, live) = (src.exposition, Arc::new(OnceLock::<Weak<Live>>::new()));
    let ours = live.clone();
    src.exposition = Box::new(move |out| {
        theirs(out);
        if let Some(live) = ours.get().and_then(Weak::upgrade) {
            live.metrics(out);
        }
    });
    let started = Arc::new(Live::with(cfg, src, None, turns).unwrap());
    live.set(Arc::downgrade(&started)).unwrap();
    started
}

#[test]
fn a_viewer_sees_the_requests_come_and_go_until_the_server_says_goodbye() {
    let engine = Arc::new(engine());
    let live = wired(&engine, quick(), None);
    let mut viewer = live.subscribe();
    let first = next_frame(&mut viewer);
    assert_eq!((first.state, first.requests.len()), (EngineState::Ready, 0));

    let mut running = engine.submit(request(1, 120, 300)).unwrap();
    running.next_blocking();
    let seen = until("the request in a frame", || next_frame(&mut viewer).requests.into_iter().find(|r| r.state == Phase::Decoding));
    assert_eq!((seen.id, seen.prompt_tokens, seen.cached_tokens, seen.cache.as_deref()), (running.id.0, 120, 0, Some("miss")));
    let id = running.id.0;
    running.collect_blocking();

    let mut heard = vec![];
    let done: Request = hear(&mut viewer, &mut heard, "done", |r: &Request| r.id == id);
    assert_eq!((done.state, done.output_tokens, done.finish.as_deref()), (Phase::Done, 300, Some("length")));

    let detail: RequestDetail = serde_json::from_str(&live.request(id).unwrap()).unwrap();
    let kinds: BTreeSet<_> = detail.spans.iter().map(|s| s.kind.as_str()).collect();
    assert!(["restore", "prefill_chunk", "first_token", "decode_step"].iter().all(|k| kinds.contains(k)), "{kinds:?}");
    assert_eq!(detail.spans.iter().filter(|s| s.kind != "finished").map(|s| s.tokens).sum::<u32>(), 300);
    assert_eq!(detail.spans.iter().map(|s| s.rows).filter(|r| *r > 8).sum::<u32>(), 119, "the last token of the prompt is read by the first step");
    assert!(detail.spans.windows(2).all(|w| w[0].at_ms <= w[1].at_ms + w[1].ms) && live.request(id + 1000).is_none());

    // Every two seconds the samples that have changed.
    hear(&mut viewer, &mut heard, "series", |s: &BTreeMap<String, f64>| s.contains_key("sparkplug_decode_step_seconds_count"));
    until("our own series on the page", || {
        let s: Snapshot = serde_json::from_str(&live.snapshot()).unwrap();
        let has = |k: &str| s.series.keys().any(|key| key.starts_with(k));
        (has("sparkplug_memory_bytes{component=\"kv\"") && has("sparkplug_anomaly_active{") && has("sparkplug_weights_component_bytes{")).then_some(())
    });

    assert!(live.not_ready().is_empty());
    engine.drain(Duration::from_secs(5)).unwrap();
    let bye = until("the goodbye", || viewer.events.try_recv().ok().filter(|e| e.name == "bye"));
    assert!(["{\"reason\":\"draining\"}", "{\"reason\":\"stopped\"}"].contains(&&*bye.data), "{}", bye.data);
    assert_eq!(live.not_ready().len(), 1);
    // Whoever comes only now hears of it as well.
    let mut late = live.subscribe();
    until("the goodbye again", || late.events.try_recv().ok().filter(|e| e.name == "bye"));
}

#[test]
fn every_page_can_be_read_while_nobody_looks() {
    let engine = Arc::new(engine());
    let cfg = LiveConfig { profile_mem: true, ..quick() };
    let live = wired(&engine, cfg, None);
    let ids: Vec<u64> = (0..5).map(|i| engine.submit(request(i, 60, 30)).unwrap()).map(|g| (g.id.0, g.collect_blocking()).0).collect();
    let s: Snapshot = until("five finished requests", || {
        let s: Snapshot = serde_json::from_str(&live.snapshot()).unwrap();
        (s.recent.len() == 5 && s.frame.latency.itl_us.is_some()).then_some(s)
    });
    assert_eq!(s.recent.iter().map(|r| r.id).collect::<Vec<_>>(), ids.iter().rev().copied().collect::<Vec<_>>());
    assert_eq!((s.schema, s.engine.slots, s.engine.arch.as_str(), s.frame.decode.tokens_total), (1, 4, "tiny_fixture", 150));
    assert_eq!((s.frame.requests.len(), s.frame.memory.slots.len(), s.build.version.is_empty()), (0, 4, false));
    assert!(s.series.len() > 200 && s.anomalies.is_empty(), "{:?}", s.anomalies);
    assert!(s.frame.latency.ttft_us["all"].n == 5 && s.frame.latency.steps.iter().all(|x| x.streams == 1));
    assert_eq!(s.weights.parts.iter().map(|p| p.bytes).sum::<u64>(), s.weights.bytes);

    let page = |text: &str| serde_json::from_str::<Value>(text).unwrap();
    let requests = page(&live.requests());
    assert_eq!((requests["open"].as_array().unwrap().len(), requests["recent"].as_array().unwrap().len()), (0, 5));
    let ledger = page(&live.ledger());
    assert!(ledger["memory"]["rows"].as_array().unwrap().len() >= 8 && ledger["mappings"]["Rss"].as_u64().unwrap() > 0, "{ledger}");
    assert_eq!(page(&live.rules())["rules"].as_array().unwrap().len(), 17);
    let history =
        until("a second of history", || Some(page(&live.history(Resolution::Second))).filter(|h| h["columns"]["active"].as_array().unwrap().len() > 1));
    assert_eq!((&history["res_s"], history["columns"].as_object().unwrap().len()), (&1.into(), 24));
    assert_eq!(page(&live.history(Resolution::Minute))["res_s"], 60);
    assert!(live.experts(false, Some(60)).is_none());
}

/// Whoever drops it gets the engine back, and a viewer that is still there hears that it is over.
#[test]
fn a_dropped_live_ends_its_thread_and_its_streams() {
    let engine = Arc::new(engine());
    let live = Live::with(quick(), sources(&engine), None, None).unwrap();
    let mut viewer = live.subscribe();
    next_frame(&mut viewer);
    drop(live);
    assert_eq!(Arc::strong_count(&engine), 1);
    assert!(viewer.frames.has_changed().is_err(), "whoever could send is gone");
    until("the end of the events", || matches!(viewer.events.try_recv(), Err(broadcast::error::TryRecvError::Closed)).then_some(()));
}

#[test]
fn frames_are_made_only_while_somebody_looks() {
    let engine = Arc::new(engine());
    let live = Live::with(quick(), sources(&engine), None, None).unwrap();
    let (mut a, b) = (live.subscribe(), live.subscribe());
    next_frame(&mut a);
    drop(b);
    next_frame(&mut a);
    let Viewer { mut frames, guard, .. } = a;
    drop(guard);
    std::thread::sleep(Duration::from_millis(80)); // one may be under way
    frames.borrow_and_update();
    std::thread::sleep(Duration::from_millis(300));
    assert!(!frames.has_changed().unwrap());
    let seq = |s: &str| serde_json::from_str::<Snapshot>(s).unwrap().frame.seq;
    let before = seq(&live.snapshot());
    std::thread::sleep(Duration::from_millis(200));
    let ticks = seq(&live.snapshot()) - before;
    assert!((1..=5).contains(&ticks), "{ticks} ticks in 0.2 s, at one every 50 ms");
}

/// `SPARKPLUG_LIVE_AB=1`: asleep, idle, watched, a second each, whether somebody looks or not.
#[test]
fn the_measuring_mode_goes_by_the_clock() {
    let engine = Arc::new(engine());
    let live = Live::with(quick(), sources(&engine), None, Some(1)).unwrap();
    let mut frames = live.shared.frames.subscribe();
    let mut seen = [0; 3];
    let t = Instant::now();
    while t.elapsed() < Duration::from_millis(3_200) {
        if frames.has_changed().unwrap() {
            let f: Frame = serde_json::from_str(&frames.borrow_and_update()).unwrap();
            seen[(f.unix_ms / 1000 % 3) as usize] += 1;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    // One may have begun just before the second was over.
    assert!(seen[2] >= 10 && seen[0] + seen[1] <= 1, "{seen:?}");
}

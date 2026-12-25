//! The whole of it on the reference backend: the thread, its viewers, and every page.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc::channel;
use std::sync::{OnceLock, Weak};
use std::time::Instant;

use serde_json::Value;
use sparkplug_core::telemetry::{Mode, SpanKind, StepShapeWord};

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

/// The page of `/metrics` as the engine's telemetry makes it: one source after the other, all of them locked meanwhile.
type Served = Arc<Mutex<Vec<Box<dyn Fn(&mut String) + Send>>>>;

fn read(page: &Served) -> String {
    let mut out = String::new();
    lock(page).iter().for_each(|source| source(&mut out));
    out
}

/// As the server wires it: the series from here are a source of the page that the thread reads.
fn wired(engine: &Arc<Engine>, cfg: LiveConfig) -> (Live, Served) {
    let mut src = sources(engine);
    let page: Served = Arc::new(Mutex::new(vec![src.exposition]));
    let same = page.clone();
    src.exposition = Box::new(move |out| out.push_str(&read(&same)));
    let live = Live::with(cfg, src, None, None).unwrap();
    lock(&page).push(Box::new(live.series()));
    (live, page)
}

#[test]
fn a_viewer_sees_the_requests_come_and_go_until_the_server_says_goodbye() {
    let engine = Arc::new(engine());
    let (live, _page) = wired(&engine, quick());
    let mut viewer = live.subscribe();
    let first = next_frame(&mut viewer);
    assert_eq!((first.state, first.requests.len()), (EngineState::Ready, 0));

    // Another one if the first was over before a frame could show it.
    let mut i = 0;
    let (running, seen) = until("the request in a frame", || {
        i += 1;
        let mut running = engine.submit(request(i, 120, 300)).unwrap();
        running.next_blocking();
        while engine.stats().active > 0 {
            let decodes = |r: &Request| r.id == running.id.0 && r.state == Phase::Decoding;
            if let Some(seen) = next_frame(&mut viewer).requests.into_iter().find(decodes) {
                return Some((running, seen));
            }
        }
        None
    });
    assert_eq!((seen.prompt_tokens, seen.cached_tokens, seen.cache.as_deref()), (120, 0, Some("miss")));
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

/// A server that stops does not wait for the time of the next frame, but has it made.
#[test]
fn a_frame_is_made_when_it_is_asked_for() {
    let engine = Arc::new(engine());
    // By the clock the next one is due with the next hour.
    let hourly = LiveConfig { frame_every: Duration::from_secs(3600), idle_every: Duration::from_secs(3600), ..Default::default() };
    let live = Live::with(hourly, sources(&engine), None, None).unwrap();
    let mut viewer = live.subscribe();
    assert_eq!(next_frame(&mut viewer).state, EngineState::Ready);
    engine.drain(Duration::from_secs(5)).unwrap();
    viewer.frames.mark_unchanged();
    live.look_now();
    assert_eq!(next_frame(&mut viewer).state, EngineState::Stopped);
    until("the goodbye", || viewer.events.try_recv().ok().filter(|e| e.name == "bye"));
}

/// An engine that gives wrong answers runs on, and says that it is ready. Its server does not.
#[test]
fn viewers_hear_that_a_server_has_given_up_a_running_engine() {
    let engine = Arc::new(engine());
    let live = Live::with(quick(), sources(&engine), None, None).unwrap();
    let mut viewer = live.subscribe();
    assert_eq!(next_frame(&mut viewer).state, EngineState::Ready);
    live.give_up();
    let mut late = live.subscribe();
    for viewer in [&mut viewer, &mut late] {
        let bye = until("the goodbye", || viewer.events.try_recv().ok().filter(|e| e.name == "bye"));
        assert_eq!(&*bye.data, "{\"reason\":\"failed\"}");
    }
    assert_eq!(engine.health(), Health::Ready);
    let snapshot: Snapshot = serde_json::from_str(&live.snapshot()).unwrap();
    assert_eq!((snapshot.frame.state, live.not_ready().len()), (EngineState::Failed, 1));
}

#[test]
fn every_page_can_be_read_while_nobody_looks() {
    let engine = Arc::new(engine());
    let cfg = LiveConfig { profile_mem: true, ..quick() };
    let live = Live::with(cfg, sources(&engine), None, None).unwrap();
    let ids: Vec<u64> = (0..5).map(|i| engine.submit(request(i, 60, 30)).unwrap()).map(|g| (g.id.0, g.collect_blocking()).0).collect();
    // Percentiles come once a second, and the tokens of a program a moment after its end.
    let s: Snapshot = until("five finished requests and all about them", || {
        let s: Snapshot = serde_json::from_str(&live.snapshot()).unwrap();
        let measured = s.frame.latency.ttft_us.get("all").is_some_and(|d| d.n == 5) && s.frame.decode.tokens_total >= 150;
        (s.recent.len() == 5 && measured).then_some(s)
    });
    assert_eq!(s.recent.iter().map(|r| r.id).collect::<Vec<_>>(), ids.iter().rev().copied().collect::<Vec<_>>());
    assert_eq!((s.schema, s.engine.slots, s.engine.arch.as_str(), s.frame.decode.tokens_total), (1, 4, "tiny_fixture", 150));
    assert_eq!((s.frame.requests.len(), s.frame.memory.slots.len(), s.build.version.is_empty()), (0, 4, false));
    // The machine may have other work, or little memory left. Nothing else can be wrong.
    assert!(s.anomalies.iter().all(|a| a.kind.starts_with("step_") || a.kind == "memory_low"), "{:?}", s.anomalies);
    assert!(s.series.len() > 200, "{}", s.series.len());
    assert!(s.series.keys().any(|k| k.starts_with("sparkplug_weights_component_bytes{")), "the page did not have it, so the thread added it");
    assert!(s.frame.latency.itl_us.is_some() && s.frame.latency.steps.iter().all(|x| x.streams == 1));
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

/// The server goes on with its page while the live numbers end. They leave it, and neither side waits for the other.
#[test]
fn the_series_end_with_the_thread_and_the_page_goes_on() {
    let engine = Arc::new(engine());
    let (live, page) = wired(&engine, quick());
    let count = |text: &str, name: &str| text.matches(&format!("# TYPE {name} ")).count();
    let ours = ["sparkplug_weights_component_bytes", "sparkplug_memory_headroom_bytes", "sparkplug_anomaly_active"];
    until("the first second", || (ours.map(|name| count(&read(&page), name)) == [1; 3]).then_some(()));
    let (over, served) = (Arc::new(AtomicUsize::new(0)), page.clone());
    let stop = over.clone();
    let server = std::thread::spawn(move || {
        while stop.load(SeqCst) == 0 {
            read(&served);
        }
    });
    drop(live);
    over.store(1, SeqCst);
    server.join().unwrap();
    assert_eq!(Arc::strong_count(&engine), 1, "the page holds no engine");
    assert_eq!(ours.map(|name| count(&read(&page), name)), [1, 0, 0], "what stands still is gone, the weights are what they were");
}

#[test]
fn a_page_gets_the_series_from_here_once() {
    let weights = export::weights(&crate::model::tests::weights());
    let series = Series { weights, text: Mutex::new("# TYPE sparkplug_memory_pressure_ratio gauge\nsparkplug_memory_pressure_ratio 0\n".into()) };
    let mut page = "sparkplug_active_requests 1\n".to_string();
    series.complete(&mut page);
    let once = page.clone();
    series.complete(&mut page);
    assert_eq!(page, once);
    assert!(once.starts_with("sparkplug_active_requests 1\n# HELP ") && once.ends_with("\nsparkplug_memory_pressure_ratio 0\n"), "{once}");
}

/// A model whose weights nobody has listed has no series for them, and the others are still there once. And whatever the page ends with,
/// its last sample stays what it was.
#[test]
fn a_page_gets_them_once_without_weights_and_after_an_unfinished_line() {
    let ours = "# TYPE sparkplug_memory_pressure_ratio gauge\nsparkplug_memory_pressure_ratio 0\n";
    let series = Series { weights: String::new(), text: Mutex::new(ours.into()) };
    let mut page = "sparkplug_active_requests 1".to_string();
    series.complete(&mut page);
    series.complete(&mut page);
    assert_eq!(page, format!("sparkplug_active_requests 1\n{ours}"));
    // Nothing else is on it.
    let mut page = String::new();
    series.complete(&mut page);
    series.complete(&mut page);
    assert_eq!(page, ours);
}

/// Some source of `/metrics` panics whenever it is asked. Whoever watches sees the engine all the same.
#[test]
fn a_page_that_panics_does_not_end_the_live_numbers() {
    let engine = Arc::new(engine());
    let mut src = sources(&engine);
    let (tell, asked) = channel();
    src.exposition = Box::new(move |out| {
        out.push_str("sparkplug_half_a_page 1\n");
        let _ = tell.send(());
        std::panic::resume_unwind(Box::new("a source of the page")); // as a panic does, without its message
    });
    let live = Live::with(quick(), src, None, None).unwrap();
    asked.recv_timeout(Duration::from_secs(20)).unwrap();
    let mut viewer = live.subscribe();
    let first = next_frame(&mut viewer).seq;
    engine.submit(request(1, 40, 8)).unwrap().collect_blocking();
    let frame = until("the request in a frame", || Some(next_frame(&mut viewer)).filter(|f| f.decode.tokens_total == 8));
    assert!(frame.seq > first);
    let mut page = String::new();
    live.metrics(&mut page);
    assert!(page.contains("# TYPE sparkplug_anomaly_active ") && serde_json::from_str::<Snapshot>(&live.snapshot()).unwrap().series.is_empty());
}

/// Viewers that come and go, streams that are watched, and every page, from several threads at once while requests run.
#[test]
fn whoever_asks_disturbs_nobody_else() {
    let engine = Arc::new(engine());
    let (live, served) = wired(&engine, quick());
    std::thread::scope(|threads| {
        for t in 0..4 {
            let (live, served, engine) = (&live, &served, &engine);
            threads.spawn(move || {
                for i in 0..12 {
                    let viewer = live.subscribe();
                    let mut watch = live.token_watch(t);
                    watch.tokens(&[i; 200]);
                    engine.submit(request(100 * t as u32 + i, 30, 4)).unwrap().collect_blocking();
                    let s: Snapshot = serde_json::from_str(&live.snapshot()).unwrap();
                    assert!(s.recent.len() <= 48 && live.shared.viewers.load(SeqCst) >= 1);
                    for page in [live.requests(), live.ledger(), live.rules(), live.history(Resolution::Second).to_string()] {
                        serde_json::from_str::<Value>(&page).unwrap();
                    }
                    assert!(read(served).contains("# TYPE sparkplug_weights_component_bytes "));
                    drop(viewer);
                }
            });
        }
    });
    until("all of them in the table", || (live.shared.sampler().requests().1.len() == 48).then_some(()));
    let mut watched = vec![(0, 0)];
    live.shared.verdicts.of_now(&mut watched);
    assert_eq!((live.shared.viewers.load(SeqCst), watched), (0, vec![]));
    drop(live);
    assert_eq!(Arc::strong_count(&engine), 1);
}

/// A viewer that reads nothing holds up neither the thread nor the others. It hears that it has missed something, and then the last 256.
#[test]
fn a_viewer_that_does_not_read_holds_up_nobody() {
    let engine = Arc::new(engine());
    let live = Live::with(quick(), sources(&engine), None, None).unwrap();
    let (mut slow, mut quick) = (live.subscribe(), live.subscribe());
    let first = next_frame(&mut quick).seq;
    (0..300).for_each(|i| live.shared.tell("test", &i));
    until("ten more frames", || (next_frame(&mut quick).seq >= first + 10).then_some(()));
    assert!(matches!(slow.events.try_recv(), Err(broadcast::error::TryRecvError::Lagged(n)) if n >= 44));
    let heard: Vec<Event> = std::iter::from_fn(|| slow.events.try_recv().ok()).collect();
    assert_eq!(heard.iter().rfind(|e| e.name == "test").map(|e| &*e.data), Some("299"));
    assert!(heard.len() <= 256 && next_frame(&mut slow).seq >= first + 10, "of the frames it gets the newest");
}

/// Whoever reads `/metrics` may hold a [`Live`] for that time. If it is the last one, the thread drops it, and must not wait for itself.
#[test]
fn the_thread_ends_when_it_holds_the_last_live_itself() {
    let engine = Arc::new(engine());
    let mut src = sources(&engine);
    let live = Arc::new(OnceLock::<Weak<Live>>::new());
    let (ours, ((has, had), (goes, gone), (is, over))) = (live.clone(), (channel(), channel::<()>(), channel()));
    src.exposition = Box::new(move |_| {
        if let Some(live) = ours.get().and_then(Weak::upgrade) {
            let _ = has.send(());
            let _ = gone.recv(); // now it is the last one
            drop(live);
            let _ = is.send(());
        }
    });
    let started = Arc::new(Live::with(quick(), src, None, None).unwrap());
    let viewer = started.subscribe(); // the page is then read every two seconds
    live.set(Arc::downgrade(&started)).unwrap();
    let patience = Duration::from_secs(20);
    had.recv_timeout(patience).unwrap();
    drop(started);
    goes.send(()).unwrap();
    over.recv_timeout(patience).expect("it goes on after the drop");
    until("the end of the thread", || (Arc::strong_count(&engine) == 1).then_some(()));
    drop(viewer);
}

fn shared(engine: &Arc<Engine>) -> Shared {
    let Sources { facts, weights, plan, .. } = sources(engine);
    Shared::new(engine.clone(), facts, weights, plan)
}

/// As a panic does it, without the message.
fn panics() {
    std::panic::resume_unwind(Box::new("a tick"));
}

/// Whatever is wrong with one tick, the next one may be fine. In between there are no series: what stands still would say that all is
/// well.
#[test]
fn a_tick_that_panics_is_not_the_last_one() {
    let shared = shared(&Arc::new(engine()));
    let text = || lock(&shared.series.text).clone();
    lock(&shared.series.text).push_str("before 1\n");
    let mut seen = vec![];
    shared.ticks(&quick(), None, |_| {
        seen.push(text());
        let _numbers = shared.sampler(); // nobody else could lock them now
        match seen.len() {
            1 => panics(),
            2 => lock(&shared.series.text).push_str("after 1\n"),
            _ => shared.wake(|a| a.stop = true),
        }
    });
    assert_eq!((seen, text()), (vec!["before 1\n".to_string(), String::new(), "after 1\n".to_string()], String::new()));
    assert_eq!(shared.sampler().frame().seq, 0, "whoever asks for the numbers gets those there are");
}

/// A server that stops waits for its viewers, and they for the goodbye. It comes though not one tick goes well.
#[test]
fn the_goodbye_comes_without_the_numbers() {
    let engine = Arc::new(engine());
    let (shared, mut ticks) = (shared(&engine), 0);
    let mut events = shared.events.subscribe();
    let mut some = |watched: usize| {
        shared.viewers.store(watched, SeqCst);
        ticks = 0;
        lock(&shared.alarm).stop = false;
        shared.ticks(&quick(), None, |_| {
            ticks += 1;
            if ticks == 3 {
                shared.wake(|a| a.stop = true);
            }
            panics();
        });
        std::iter::from_fn(|| events.try_recv().ok()).map(|e| (e.name, e.data.to_string())).collect::<Vec<_>>()
    };
    assert_eq!(some(1), [], "it goes on");
    engine.drain(Duration::from_secs(5)).unwrap();
    assert_eq!(some(1), vec![("bye", "{\"reason\":\"stopped\"}".to_string()); 3]);
    assert_eq!(some(0), [], "nobody is there to hear it");
}

#[test]
fn a_tick_comes_with_every_multiple_of_its_time() {
    let ms = Duration::from_millis;
    assert_eq!([0, 1, 249, 250, 1_797_926_400_100].map(|now| until_next(ms(250), now)), [250, 249, 1, 250, 150].map(ms));
    assert_eq!([Duration::ZERO, Duration::from_micros(999)].map(|every| until_next(every, 77)), [ms(1); 2]);
    // The longest time there is, one that is a multiple of 2^64 ms, and a clock that says anything.
    for every in [Duration::MAX, Duration::from_secs(1 << 61), Duration::from_secs(1 << 40)] {
        assert!([0, 1_797_926_400_000].iter().all(|now| until_next(every, *now) > Duration::from_secs(1 << 39)), "{every:?}");
        assert!(until_next(every, u64::MAX) > Duration::ZERO);
    }
}

/// Nobody has to look at an engine that nobody watches: a time between two ticks may be as long as a time can be.
#[test]
fn a_time_beyond_all_measure_is_a_long_one() {
    // 2^64 thousandths of a second, 125 times.
    let forever = Duration::from_secs(1 << 61);
    let engine = Arc::new(engine());
    let live = Live::with(LiveConfig { idle_every: forever, ..quick() }, sources(&engine), None, None).unwrap();
    until("the first tick", || (serde_json::from_str::<Snapshot>(&live.snapshot()).unwrap().frame.seq > 0).then_some(()));
    // Whoever comes wakes the thread all the same.
    let mut viewer = live.subscribe();
    next_frame(&mut viewer);
    next_frame(&mut viewer);
}

/// What is on record has been. A record that ends in the year 584,942 is wrong, and neither the frames nor the rates wait for it.
#[test]
fn a_record_of_an_impossible_time_holds_up_nothing() {
    let engine = Arc::new(engine());
    let live = Live::with(quick(), sources(&engine), None, None).unwrap();
    let mut viewer = live.subscribe();
    next_frame(&mut viewer);
    let shape = StepShapeWord { batch: 1, graph_batch: 1, k: 0, rows: 1, n_emit: 1, n_acc: 0 }.pack();
    engine.telemetry().span(SpanKind::DecodeStep, Mode::default(), 1_000_000, 0, Instant::now(), Duration::from_micros(u64::MAX), [5, shape, 0, 0]);
    engine.submit(request(1, 40, 8)).unwrap().collect_blocking();
    until("the tokens of both", || Some(next_frame(&mut viewer)).filter(|f| f.decode.tokens_total == 9));
    assert!(live.request(1_000_000).is_some());
    drop(live);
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
    let seq = || serde_json::from_str::<Snapshot>(&live.snapshot()).unwrap().frame.seq;
    let ticks = |n: u64| {
        let from = seq();
        until("ticks", || (seq() >= from + n).then_some(()));
    };
    ticks(2); // the first may have been under way
    frames.borrow_and_update();
    let t = Instant::now();
    ticks(5);
    assert!(t.elapsed() >= Duration::from_millis(150), "one every 50 ms, as nobody looks");
    assert!(!frames.has_changed().unwrap());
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
    // One may have begun just before its second was over, and that second may have been there twice.
    assert!(seen[2] >= 5 && seen[0] + seen[1] <= 2, "{seen:?}");
}

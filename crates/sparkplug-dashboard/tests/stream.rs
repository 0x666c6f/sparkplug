//! `/v1/telemetry/stream`. Where time matters, the connection is in memory and the clock moves only while nothing
//! else does, so a limit is what it says however busy the machine is. What the kernel has a part in is shown over
//! real sockets as well.
mod common;

use std::sync::atomic::Ordering::SeqCst;
use std::time::{Duration, Instant};

use common::*;
use sparkplug_dashboard::Access;

const URI: &str = "/v1/telemetry/stream";
/// Room for two frames in a connection.
const ROOM: usize = 16 << 10;

fn access(viewers: usize) -> Access {
    Access { viewers, ..Access::default() }
}

#[tokio::test(start_paused = true)]
async fn a_viewer_gets_all_there_is_and_then_what_changes() {
    let script = Script::new();
    script.publish();
    let server = InMemory::serve(&script, access(8), ROOM);
    let mut v = server.view(URI).await;
    assert_eq!(v.status(), 200);
    for line in ["content-type: text/event-stream", "cache-control: no-store", "connection: close", "x-accel-buffering: no"] {
        assert!(v.head.contains(line), "{line} is missing in {}", v.head);
    }
    let hello = v.expect("hello", Some(1)).await;
    assert!(hello.data.starts_with(r#"{"schema":1,"#));
    script.say("series", r#"{"sparkplug_queue_depth":3}"#);
    assert_eq!(v.expect("series", None).await.data, r#"{"sparkplug_queue_depth":3}"#);
    for seq in 2..=9 {
        tokio::time::sleep(250 * MS).await;
        assert_eq!(script.publish(), seq);
        assert_eq!(v.expect("frame", Some(seq)).await.data, frame(seq, "busy"));
    }
    // In the order they were said.
    script.say("done", r#"{"id":812}"#);
    script.say("anomaly", r#"{"kind":"memory_low"}"#);
    assert_eq!(v.expect("done", None).await.data, r#"{"id":812}"#);
    v.expect("anomaly", None).await;
}

#[tokio::test(start_paused = true)]
async fn a_viewer_can_ask_for_fewer_frames() {
    for hz in 1..=4u64 {
        let script = Script::new();
        let server = InMemory::serve(&script, access(8), 1 << 20);
        let mut v = server.view(&format!("{URI}?hz={hz}")).await;
        v.expect("hello", Some(0)).await;
        for _ in 0..40 {
            tokio::time::sleep(250 * MS).await;
            script.publish();
        }
        script.say("bye", "{}");
        let mut n = 0;
        while v.next().await.is_some_and(|e| e.name == "frame") {
            n += 1;
        }
        assert!((10 * hz - 1..=10 * hz).contains(&n), "{n} frames in ten seconds at {hz} Hz");
    }
}

#[tokio::test(start_paused = true)]
async fn a_viewer_that_reads_nothing_holds_up_nobody_and_then_gets_the_newest_frame() {
    let script = Script::new();
    let server = InMemory::serve(&script, access(8), ROOM);
    let (mut asleep, mut awake) = (server.view(URI).await, server.view(URI).await);
    asleep.expect("hello", Some(0)).await;
    awake.expect("hello", Some(0)).await;
    for seq in 1..=40 {
        tokio::time::sleep(250 * MS).await;
        script.publish();
        // The other one has each frame before the next is made.
        awake.expect("frame", Some(seq)).await;
    }
    // It finds what its connection had taken for it, and after that the newest.
    let mut seen = vec![];
    while seen.last() != Some(&40) {
        let got = asleep.next().await.unwrap();
        assert_eq!(got.name, "frame");
        seen.extend(got.id);
    }
    assert!(seen.len() <= 24, "a backlog: {seen:?}");
    assert!(seen.windows(2).all(|w| w[0] < w[1]), "{seen:?}");
    assert_eq!((server.counters.viewers(), server.counters.frames_skipped()), (2, 40 - seen.len() as u64), "{seen:?}");
    // From here on it is as good as the other.
    tokio::time::sleep(250 * MS).await;
    script.publish();
    asleep.expect("frame", Some(41)).await;
}

/// The same for ten seconds of real time over a real connection.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn over_a_real_connection_too() {
    let script = Script::new();
    let addr = serve(&script, access(8)).await;
    let mut asleep = Viewer::open(connect(addr).await, URI).await;
    asleep.expect("hello", Some(0)).await;
    let mut awake = Viewer::open(connect(addr).await, URI).await;
    awake.expect("hello", Some(0)).await;
    let reading = tokio::spawn(async move {
        let mut seen = vec![];
        while seen.last() != Some(&40) {
            seen.extend(awake.next().await.unwrap().id);
        }
        seen
    });
    let (since, mut publishing) = (Instant::now(), vec![]);
    for _ in 0..40 {
        tokio::time::sleep(250 * MS).await;
        let t = Instant::now();
        script.publish();
        publishing.push(t.elapsed());
    }
    assert!(since.elapsed() >= Duration::from_secs(10));
    publishing.sort();
    // The median: a busy machine may stop this thread at any point.
    assert!(publishing[20] < MS, "publishing takes {:?}", publishing[20]);
    let awake = tokio::time::timeout(STUCK, reading).await.unwrap().unwrap();
    assert!(awake.len() >= 36, "the viewer that reads has missed frames: {awake:?}");
    let mut seen = vec![];
    while seen.last() != Some(&40) {
        seen.extend(asleep.next().await.unwrap().id);
    }
    assert!(seen.len() < 36, "a backlog: {seen:?}");
}

/// Two minutes with four frames and one event a second, for a viewer that takes one of them every `ms`.
#[tokio::test(start_paused = true)]
async fn on_a_slow_line_frames_are_left_out_and_events_are_not_held_up() {
    for ms in [300, 400, 700] {
        let script = Script::new();
        let server = InMemory::serve(&script, access(8), ROOM);
        let mut v = server.view(URI).await;
        v.expect("hello", Some(0)).await;
        let source = script.clone();
        tokio::spawn(async move {
            for second in 1..=120 {
                for _ in 0..4 {
                    tokio::time::sleep(250 * MS).await;
                    source.publish();
                }
                source.say("done", &second.to_string());
            }
        });
        let since = tokio::time::Instant::now();
        let (mut frames, mut events) = (vec![], 0);
        while since.elapsed() < Duration::from_secs(110) {
            tokio::time::sleep(ms * MS).await;
            let got = v.next().await.unwrap();
            let Some(seq) = got.id else {
                events += 1;
                assert_eq!(got.data, events.to_string(), "in order, and none is left out");
                // The frame before the event has the number 4 * events: a newer one has not been let past.
                assert!(frames.last() <= Some(&(4 * events)), "one every {ms} ms: event {events} came after frame {:?}", frames.last());
                continue;
            };
            frames.push(seq);
        }
        assert!(events > 80 && frames.len() > 40, "one every {ms} ms: {events} events and {} frames", frames.len());
        assert!(frames.windows(2).all(|w| w[0] < w[1]), "{frames:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn whoever_has_missed_events_begins_again() {
    let script = Script::new();
    let server = InMemory::serve(&script, access(8), ROOM);
    let mut v = server.view(URI).await;
    v.expect("hello", Some(0)).await;
    script.publish();
    for i in 0..1_000 {
        script.say("done", &format!(r#"{{"id":{i}}}"#));
    }
    // A new beginning, and nothing from before it.
    let again = v.expect("hello", Some(1)).await;
    assert!(again.data.contains(r#""seq":1"#));
    script.say("done", r#"{"id":1000}"#);
    assert_eq!(v.expect("done", None).await.data, r#"{"id":1000}"#);
}

#[tokio::test(start_paused = true)]
async fn events_of_a_type_of_the_source_s_own_are_passed_on() {
    let script = Script::new();
    script.abroad.store(true, SeqCst);
    let server = InMemory::serve(&script, access(8), 1 << 20);
    let mut v = server.view(URI).await;
    v.expect("hello", Some(0)).await;
    for i in 0..100 {
        script.say("done", &i.to_string());
    }
    for i in 0..100 {
        assert_eq!(v.expect("done", None).await.data, i.to_string());
    }
    // More than the ring holds, before anybody can pass them on: a new beginning, and nothing from before it.
    script.publish();
    for i in 0..1_000 {
        script.say("done", &i.to_string());
    }
    while let Some(got) = v.next().await.filter(|got| got.name != "hello") {
        assert_eq!((got.name.as_str(), got.id), ("frame", Some(1)));
    }
    script.say("anomaly", "{}");
    v.expect("anomaly", None).await;
    // The task ends with the viewer, and the stream with the source.
    let mut other = server.view(URI).await;
    other.expect("hello", Some(1)).await;
    assert_eq!((script.viewers(), script.listeners()), (2, 2));
    drop(v);
    until("one of them has gone", || (script.viewers(), script.listeners()) == (1, 1)).await;
    script.say("bye", r#"{"reason":"draining"}"#);
    assert_eq!(other.expect("bye", None).await.data, r#"{"reason":"draining"}"#);
    other.closed().await;
    until("nobody is left", || (script.viewers(), script.listeners()) == (0, 0)).await;
    let mut last = server.view(URI).await;
    last.expect("hello", Some(1)).await;
    script.vanish();
    last.expect("bye", None).await;
    last.closed().await;
}

#[tokio::test(start_paused = true)]
async fn the_ninth_viewer_is_told_to_come_back() {
    let script = Script::new();
    let server = InMemory::serve(&script, Access::default(), ROOM);
    let mut viewers = vec![];
    for _ in 0..8 {
        let mut v = server.view(URI).await;
        v.expect("hello", Some(0)).await;
        viewers.push(v);
    }
    let ninth = server.view(URI).await;
    assert_eq!(ninth.status(), 503);
    assert!(ninth.head.contains("retry-after: 5"), "{}", ninth.head);
    assert_eq!(script.viewers(), 8, "it was not even subscribed");
    assert_eq!(server.counters.viewers(), 8);
    // One leaves, and there is room again.
    viewers.pop();
    until("the place is free", || script.viewers() == 7).await;
    assert_eq!((server.counters.viewers(), server.counters.frames_skipped()), (7, 0));
    assert_eq!(server.view(URI).await.status(), 200);
}

#[tokio::test(start_paused = true)]
async fn after_bye_nothing_comes() {
    let script = Script::new();
    let server = InMemory::serve(&script, access(8), ROOM);
    let mut v = server.view(URI).await;
    v.expect("hello", Some(0)).await;
    script.say("done", r#"{"id":1}"#);
    script.say("bye", r#"{"reason":"draining"}"#);
    script.say("done", r#"{"id":2}"#);
    script.publish();
    let since = tokio::time::Instant::now();
    let mut last = v.next().await.unwrap();
    while last.name != "bye" {
        assert_ne!(last.data, r#"{"id":2}"#);
        last = v.next().await.unwrap();
    }
    assert_eq!(last.data, r#"{"reason":"draining"}"#);
    v.closed().await;
    assert!(since.elapsed() < 100 * MS, "{:?}", since.elapsed());
    until("the guard is dropped", || script.viewers() == 0).await;
}

/// Over a real connection, from the event to its end. The fastest of five: a busy machine may hold up any one of
/// them, and a server that waits for something holds up all.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_connection_is_closed_within_100_ms_of_bye() {
    let mut fastest = STUCK;
    for _ in 0..5 {
        let script = Script::new();
        let addr = serve(&script, access(8)).await;
        let mut v = Viewer::open(connect(addr).await, URI).await;
        v.expect("hello", Some(0)).await;
        let since = Instant::now();
        script.say("bye", r#"{"reason":"failed"}"#);
        v.expect("bye", None).await;
        v.closed().await;
        fastest = fastest.min(since.elapsed());
    }
    assert!(fastest < 100 * MS, "{fastest:?}");
}

#[tokio::test(start_paused = true)]
async fn an_engine_that_is_over_ends_the_stream_however_it_becomes_known() {
    for state in ["draining", "stopped", "failed"] {
        let bye = format!(r#"{{"reason":"{state}"}}"#);
        // To somebody who comes after the event: the state, and the end.
        let script = Script::new();
        script.becomes(state);
        let server = InMemory::serve(&script, access(8), ROOM);
        let mut late = server.view(URI).await;
        late.expect("hello", Some(0)).await;
        assert_eq!(late.expect("bye", None).await.data, bye);
        late.closed().await;
        // From a frame, if the event never comes.
        let script = Script::new();
        let server = InMemory::serve(&script, access(8), ROOM);
        let mut v = server.view(URI).await;
        v.expect("hello", Some(0)).await;
        script.becomes(state);
        script.publish();
        v.expect("frame", Some(1)).await;
        assert_eq!(v.expect("bye", None).await.data, bye);
        v.closed().await;
    }
    // And if there is nobody left to say it: then the last frame may.
    for (last, bye) in [(None, r#"{"reason":"stopped"}"#), (Some("failed"), r#"{"reason":"failed"}"#)] {
        let script = Script::new();
        let server = InMemory::serve(&script, access(8), ROOM);
        let mut v = server.view(URI).await;
        v.expect("hello", Some(0)).await;
        // By then a frame may come at once.
        tokio::time::sleep(300 * MS).await;
        if let Some(state) = last {
            script.becomes(state);
            script.publish();
        }
        script.vanish();
        if last.is_some() {
            v.expect("frame", Some(1)).await;
        }
        assert_eq!(v.expect("bye", None).await.data, bye);
        v.closed().await;
    }
}

/// The source goes away before the viewer may have the last frame.
#[tokio::test(start_paused = true)]
async fn why_it_is_over_is_told_also_to_a_viewer_who_has_not_had_the_last_frame() {
    for (state, reason) in [("busy", "stopped"), ("draining", "draining"), ("stopped", "stopped"), ("failed", "failed")] {
        for hz in [1, 4] {
            let script = Script::new();
            let server = InMemory::serve(&script, access(8), ROOM);
            let mut v = server.view(&format!("{URI}?hz={hz}")).await;
            v.expect("hello", Some(0)).await;
            script.say("done", r#"{"id":812}"#);
            script.becomes(state);
            script.publish();
            script.vanish();
            v.expect("done", None).await;
            assert_eq!(v.expect("bye", None).await.data, format!(r#"{{"reason":"{reason}"}}"#), "{state} at {hz} Hz");
            v.closed().await;
        }
    }
    // Or the last frame was there a moment before the snapshot had it, and the viewer waits for one that is newer.
    let script = Script::new();
    script.becomes("failed");
    script.publish();
    script.becomes("busy");
    let server = InMemory::serve(&script, access(8), ROOM);
    let mut v = server.view(URI).await;
    v.expect("hello", Some(1)).await;
    tokio::time::sleep(300 * MS).await;
    script.vanish();
    assert_eq!(v.expect("bye", None).await.data, r#"{"reason":"failed"}"#);
    v.closed().await;
}

#[tokio::test(start_paused = true)]
async fn a_frame_may_have_the_last_number_that_there_is() {
    let script = Script::new();
    script.counts_from(u64::MAX);
    let server = InMemory::serve(&script, access(8), ROOM);
    let mut v = server.view(URI).await;
    for _ in 0..2 {
        v.expect("hello", Some(u64::MAX)).await;
        script.say("hello", "");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_connection_that_is_dropped_releases_its_guard() {
    let script = Script::new();
    let addr = serve(&script, access(1)).await;
    for _ in 0..3 {
        let mut v = Viewer::open(connect(addr).await, URI).await;
        assert_eq!(v.status(), 200);
        v.expect("hello", Some(0)).await;
        assert_eq!(script.viewers(), 1);
        drop(v);
        // Without a frame or an event that would have to fail first.
        until("the guard is dropped", || script.viewers() == 0).await;
    }
}

#[tokio::test]
async fn hz_is_a_number_from_1_to_4() {
    let app = sparkplug_dashboard::router(Script::new(), Access::default());
    for bad in ["0", "5", "-1", "2.5", "x", "", "4294967297"] {
        let (status, _, body) = get(&app, &format!("{URI}?hz={bad}")).await;
        assert_eq!((status.as_u16(), error(&body).0.as_str()), (400, "invalid_value"), "hz={bad}");
    }
    assert_eq!(get(&app, &format!("{URI}?hz=1&hz=2")).await.0.as_u16(), 400);
}

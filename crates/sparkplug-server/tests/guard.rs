//! What the server does when it may not go on, and when the machine is short of memory, against a real engine
//! on the tiny fixture whose device fails, or hangs, where the test says.
mod common;

use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::*;
use serde_json::{json, Value};
use sparkplug_core::arch::StateGeometry;
use sparkplug_core::backend::{KernelCall, SpkStepCtl};
use sparkplug_core::engine::{Event, GenerateRequest, Generation};
use sparkplug_core::testing::{scripted_generation, CallFilter, ScriptedGeneration};
use sparkplug_core::{Health, Rejected};
use sparkplug_server::guard::Room;
use sparkplug_server::{router, AppState, Guard, Memory, Outcome, TokenSource};
use tokio::task::JoinHandle;

/// Every way to ask for an answer: the endpoint, and whether it streams.
const WAYS: [(&str, bool); 6] =
    [(CHAT, false), (CHAT, true), ("/v1/completions", false), ("/v1/completions", true), ("/v1/responses", false), ("/v1/responses", true)];

/// The body of a request for `tokens` tokens after `text`.
fn ask((path, stream): (&str, bool), text: &str, tokens: u32) -> String {
    body(match path {
        CHAT => json!({"messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0, "stream": stream}),
        "/v1/completions" => json!({"prompt": text, "max_tokens": tokens, "temperature": 0, "stream": stream}),
        _ => json!({"input": text, "max_output_tokens": tokens, "temperature": 0, "stream": stream}),
    })
}

/// An answer on its way, whose end has to come.
fn post(rig: &Rig, way: (&'static str, bool), text: &str, tokens: u32) -> JoinHandle<(StatusCode, String)> {
    let (app, request) = (rig.app.clone(), to(way.0, &ask(way, text, tokens)));
    tokio::spawn(async move {
        let (status, _, body) = tokio::time::timeout(STUCK, call(&app, request)).await.expect("a request hangs");
        (status, body)
    })
}

/// Checks that an answer ended with `error.code` in the format of its endpoint, and with nothing after it.
fn ended_with(code: &str, (path, stream): (&str, bool), status: StatusCode, body: &str) {
    if !stream {
        let v: Value = serde_json::from_str(body).unwrap();
        let expected = if code == "shutting_down" { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::INTERNAL_SERVER_ERROR };
        assert_eq!((status, error_code(&v).as_str()), (expected, code), "{path}: {body}");
        return;
    }
    assert!(status == StatusCode::OK && !body.contains("[DONE]"), "{path}: {status} {body}");
    if path == "/v1/responses" {
        let events = response_events(body);
        let last = events.last().unwrap();
        // This endpoint has a list of codes of its own.
        assert_eq!((&last["type"], &last["response"]["error"]["code"]), (&json!("response.failed"), &json!("server_error")), "{body}");
    } else {
        let events = sse_events(body);
        let Some(SseEvent::Data(last)) = events.last() else { panic!("{path}: {body}") };
        assert_eq!(error_code(last), code, "{path}: {body}");
    }
}

/// The text of an answer that is whole.
fn text_of((path, stream): (&str, bool), status: StatusCode, body: &str) -> String {
    assert_eq!(status, StatusCode::OK, "{path}: {body}");
    let part = |v: &Value| {
        let choice = &v["choices"][0];
        let places = [&choice["message"]["content"], &choice["delta"]["content"], &choice["text"], &v["output"][0]["content"][0]["text"]];
        places.iter().find_map(|text| text.as_str()).unwrap_or_default().to_owned()
    };
    match (path, stream) {
        (_, false) => part(&serde_json::from_str(body).unwrap()),
        ("/v1/responses", true) => part(&response_events(body).last().unwrap()["response"]),
        (_, true) => chunks_of(&sse_events(body)).iter().map(part).collect(),
    }
}

async fn health(rig: &Rig) -> (StatusCode, String) {
    let (status, _, body) = call(&rig.app, get("/healthz")).await;
    (status, serde_json::from_str::<Value>(&body).unwrap()["status"].as_str().unwrap().to_owned())
}

/// Counts launches once `armed`, and is true for number `at`.
fn launch(armed: &Arc<AtomicBool>, count: &Arc<AtomicU64>, at: u64) -> CallFilter {
    let (armed, count) = (armed.clone(), count.clone());
    Box::new(move |_: &KernelCall<'_>| armed.load(SeqCst) && count.fetch_add(1, SeqCst) == at)
}

/// The device can fail at every launch of a request: in its prefill, in the middle of a step, at the last one.
/// Wherever it does, the client is told, the server says that it has failed, and it takes no other request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fault_at_any_launch_reaches_the_client() {
    let run = |at: u64, way: (&'static str, bool)| async move {
        let (armed, count) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let rig = real(server_config(), EngineOptions { fail_on: Some(launch(&armed, &count, at)), ..Default::default() });
        armed.store(true, SeqCst);
        let (status, body) = post(&rig, way, "hi", 3).await.unwrap();
        (rig, status, body, count.load(SeqCst))
    };
    let (_, status, body, launches) = run(u64::MAX, WAYS[2]).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    println!("{launches} launches");
    assert!(launches > 30, "a prefill and two steps");
    for at in 0..launches {
        let way = WAYS[at as usize % WAYS.len()];
        let (rig, status, body, count) = run(at, way).await;
        assert!(count > at, "launch {at} of {launches} never came: {body}");
        ended_with("device_fault", way, status, &body);
        assert_eq!(health(&rig).await, (StatusCode::SERVICE_UNAVAILABLE, "failed".into()), "launch {at}");
        let (status, body) = post(&rig, WAYS[0], "hi", 3).await.unwrap();
        ended_with("device_fault", WAYS[0], status, &body);
        // Not the watchdog's nor anybody's verdict: the engine has said so itself.
        assert!(rig.state.guard().verdict().is_none() && rig.engine.health() == Health::Failed);
    }
}

/// Six streams and answers in one step program, and two more in the queue: the fault of that step is all of
/// theirs, in the format of their endpoint.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fault_in_a_shared_step_reaches_every_client() {
    let (armed, count) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
    let o = EngineOptions { slots: 6, max_concurrency: 6, fail_on: Some(launch(&armed, &count, 100)), ..Default::default() };
    let rig = real(server_config(), o);
    let answers: Vec<_> = WAYS.iter().chain(&WAYS[..2]).map(|&way| (way, post(&rig, way, "hi", 900))).collect();
    until("all have a place, and the first six are at work", || {
        let st = rig.engine.stats();
        st.admitted >= 6 && st.steps > 8 && st.queued == 2
    })
    .await;
    armed.store(true, SeqCst);
    for (way, answer) in answers {
        let (status, body) = answer.await.unwrap();
        ended_with("device_fault", way, status, &body);
    }
    assert_eq!(rig.state.metrics().outcome(Outcome::Failed), 8);
}

/// In the same step the logits of one of them are not numbers. That client is told, in the format of its endpoint, and
/// nobody else notices: the answers are whole, and the server is as ready as before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_numeric_fault_reaches_the_client_whose_it_is() {
    let run = |hit: Option<usize>| async move {
        let mut steps = 0;
        let whose = move |ctl: &SpkStepCtl| {
            steps += u32::from(Some(ctl.slot_id as usize) == hit);
            Some(ctl.slot_id as usize) == hit && steps == 20
        };
        let rig = real(server_config(), EngineOptions { slots: 6, max_concurrency: 6, after: Some(no_numbers(whose)), ..Default::default() });
        let mut answers = vec![];
        for (i, way) in WAYS.into_iter().enumerate() {
            answers.push(post(&rig, way, "hi", 60));
            until("it has a slot", || rig.engine.stats().admitted > i as u64).await;
        }
        let mut ended = vec![];
        for answer in answers {
            ended.push(answer.await.unwrap());
        }
        (rig, ended)
    };
    let (_, whole) = run(None).await;
    for hit in 0..WAYS.len() {
        let (rig, ended) = run(Some(hit)).await;
        for (i, (way, (status, body))) in WAYS.into_iter().zip(ended).enumerate() {
            if i == hit {
                ended_with("numeric_fault", way, status, &body);
            } else {
                let text = text_of(way, status, &body);
                assert!(!text.is_empty() && text == text_of(way, whole[i].0, &whole[i].1), "{way:?} beside {:?}: {text:?}", WAYS[hit]);
            }
        }
        assert_eq!(health(&rig).await, (StatusCode::OK, "ready".into()));
        let m = rig.metrics().await;
        for line in ["sparkplug_requests_total{outcome=\"failed\"} 1\n", "sparkplug_device_errors_total 1\n", "sparkplug_numeric_faults_total 1\n"] {
            assert!(m.contains(line), "missing {line:?} in\n{m}");
        }
        let (status, body) = post(&rig, WAYS[hit], "hi", 60).await.unwrap();
        assert_eq!(text_of(WAYS[hit], status, &body), text_of(WAYS[hit], whole[hit].0, &whole[hit].1), "the same once more");
    }
}

/// A step that never comes back: the engine says nothing any more, and does not know that it hangs.
/// Whoever looks at it from outside sees that, and with the verdict everybody gets an answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_that_hangs_in_a_step_is_noticed_and_nobody_waits_for_it() {
    let (armed, count) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
    let o = EngineOptions { slots: 6, max_concurrency: 6, pause_on: Some(launch(&armed, &count, 7)), ..Default::default() };
    let rig = real(server_config(), o);
    let guard = rig.state.guard().clone();
    let answers: Vec<_> = WAYS.iter().chain(&WAYS[..2]).map(|&way| (way, post(&rig, way, "hi", 900))).collect();
    until("all have a place, and the first six are at work", || {
        let st = rig.engine.stats();
        st.admitted >= 6 && st.steps > 8 && st.queued == 2
    })
    .await;
    armed.store(true, SeqCst);
    let limit = Duration::from_millis(400);
    let since = Instant::now();
    let stalled = tokio::time::timeout(STUCK, guard.stalled(limit)).await.expect("nobody notices");
    assert!(since.elapsed() >= limit, "{:?}", since.elapsed());
    assert!(stalled.contains("6 active and 2 waiting requests"), "{stalled}");
    assert_eq!(health(&rig).await, (StatusCode::OK, "ready".into()), "the engine itself has not noticed");
    assert!(answers.iter().all(|(_, answer)| !answer.is_finished()));

    let waiting = tokio::spawn({
        let guard = guard.clone();
        async move { guard.condemned().await }
    });
    guard.condemn(stalled.clone());
    guard.condemn("a second reason");
    assert_eq!(waiting.await.unwrap(), stalled, "the first reason stands");
    assert_eq!(guard.condemned().await, stalled);
    for (way, answer) in answers {
        let (status, body) = answer.await.unwrap();
        ended_with("device_fault", way, status, &body);
        assert!(!body.contains("stands still"), "why is for the log: {body}");
    }
    assert_eq!(health(&rig).await, (StatusCode::SERVICE_UNAVAILABLE, "failed".into()));
    for way in WAYS {
        let (app, request) = (rig.app.clone(), to(way.0, &ask(way, "hi", 3)));
        let (status, headers, body) = call(&app, request).await;
        ended_with("device_fault", (way.0, false), status, &body);
        assert!(headers.iter().any(|(k, v)| k == "connection" && v == "close"), "{headers:?}");
    }
    let m = rig.metrics().await;
    for line in [
        "sparkplug_engine_state{state=\"failed\"} 1\n",
        "sparkplug_engine_state{state=\"busy\"} 0\n",
        "sparkplug_requests_total{outcome=\"failed\"} 8\n",
        "sparkplug_requests_total{outcome=\"rejected\"} 6\n",
    ] {
        assert!(m.contains(line), "missing {line:?} in\n{m}");
    }
    // What needs no engine is still there.
    assert_eq!(call(&rig.app, get("/v1/models")).await.0, StatusCode::OK);
}

/// What a server can come to while a request is on its way.
type End = fn(&Guard);

/// What the request is told then.
const ENDS: [(&str, End); 2] = [("device_fault", |guard| guard.condemn("it hangs")), ("shutting_down", |guard| guard.close())];

/// The parts of a body, as somebody sends them.
struct Parts(tokio::sync::mpsc::Receiver<String>);

impl futures_core::Stream for Parts {
    type Item = Result<String, std::convert::Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|part| part.map(Ok))
    }
}

/// The body of a request can come long after its head, and the verdict in between. Its client is told what one is told
/// who asks after that, though the engine, which hangs, knows nothing of it. It is the same with a shutdown.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_whose_body_comes_after_the_verdict_hears_of_it() {
    // One body is read where it arrives, the other waits until somebody has time for it.
    for text in ["hi".to_owned(), long_text().repeat(8)] {
        for way in WAYS {
            for (code, end) in ENDS {
                let rig = real(server_config(), EngineOptions { max_context: 8_192, ..Default::default() });
                let body = ask(way, &text, 3);
                let (first, rest) = body.split_at(body.len() / 2);
                let (send, parts) = tokio::sync::mpsc::channel(1);
                let request = Request::post(way.0).header("content-type", "application/json").body(Body::from_stream(Parts(parts))).unwrap();
                let app = rig.app.clone();
                let answer = tokio::spawn(async move { call(&app, request).await });
                send.send(first.to_owned()).await.unwrap();
                // There is room for this one when the first part has been taken: the request is on its way.
                send.send(String::new()).await.unwrap();
                end(rig.state.guard());
                send.send(rest.to_owned()).await.unwrap();
                drop(send);
                let (status, _, body) = tokio::time::timeout(STUCK, answer).await.expect("a request hangs").unwrap();
                ended_with(code, (way.0, false), status, &body);
                let m = rig.state.metrics();
                assert_eq!((m.outcome(Outcome::Rejected), rig.engine.stats().submitted), (1, 0), "{way:?}: {code}");
            }
        }
    }
}

/// Takes so many requests, and begins to answer them. The server comes to its `end` while the next one is on its way.
struct Overtaken {
    takes: usize,
    taken: Mutex<Vec<ScriptedGeneration>>,
    end: End,
    guard: OnceLock<Arc<Guard>>,
}

impl TokenSource for Overtaken {
    fn submit(&self, _: GenerateRequest) -> Result<Generation, Rejected> {
        let mut taken = self.taken.lock().unwrap();
        if taken.len() == self.takes {
            (self.end)(self.guard.get().unwrap());
            return Err(Rejected::NotAccepting);
        }
        let (generation, engine) = scripted_generation(taken.len() as u64, 1);
        engine.events.try_send(Event::Started { prompt_tokens: 3, cached_tokens: 0, queue_wait: Duration::ZERO }).unwrap();
        taken.push(engine);
        Ok(generation)
    }
}

/// The verdict can also come when a request has been read, or when it has one of its choices and asks for the other.
#[tokio::test]
async fn a_request_that_the_verdict_overtakes_hears_of_it() {
    for (takes, n) in [(0, 1), (1, 2)] {
        // `/v1/responses` has no choices.
        for way in WAYS.into_iter().filter(|way| n == 1 || way.0 != "/v1/responses") {
            for (code, end) in ENDS {
                let rig = scripted(server_config());
                let source = Arc::new(Overtaken { takes, taken: Mutex::default(), end, guard: OnceLock::new() });
                let state = AppState::with_source(rig.engine.clone(), source.clone(), Arc::new(rig.tok.clone()), server_config());
                assert!(source.guard.set(state.guard().clone()).is_ok());
                let mut request: Value = serde_json::from_str(&ask(way, "hi", 3)).unwrap();
                if n > 1 {
                    request["n"] = json!(n);
                }
                let answer = call(&router(state), to(way.0, &request.to_string())).await;
                // A stream begins when the engine has taken the first choice.
                ended_with(code, (way.0, way.1 && takes > 0), answer.0, &answer.2);
            }
        }
    }
}

/// A request that waits for pages of the pool that the slots share waits like one in the queue, and is told at once as well.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shutdown_also_ends_a_request_that_waits_for_pages() {
    // The first conversation is promised all pages there are.
    let rig = real(server_config(), EngineOptions { kv_pool: 1024, pause_on: Some(decode_start()), ..Default::default() });
    let way = ("/v1/completions", false);
    let works = post(&rig, way, "a", 8);
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    let waits = post(&rig, way, "b", 8);
    until("it is in the queue", || rig.engine.stats().queued == 1).await;
    rig.gate.release();
    until("there are no pages for it", || rig.engine.stats().waited_for_pages == 1).await;

    rig.state.guard().close();
    let (status, body) = waits.await.unwrap();
    ended_with("shutting_down", way, status, &body);
    assert!(!works.is_finished());
    rig.gate.open();
    assert_eq!(works.await.unwrap().0, StatusCode::OK, "it has its slot, and time");
}

/// A server that shuts down tells those who wait at once, lets the others finish, and ends them when it has waited
/// long enough. The engine is not stopped with them: it still has something to save, and an answer to give.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shutdown_ends_the_requests_and_not_the_engine() {
    let (armed, count) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
    let o = EngineOptions { slots: 6, max_concurrency: 6, pause_on: Some(launch(&armed, &count, 7)), ..Default::default() };
    let rig = real(server_config(), o);
    let guard = rig.state.guard().clone();
    let ask_all = || WAYS.map(|way| (way, post(&rig, way, "hi", 900)));
    let working = ask_all();
    until("the first six are at work", || rig.engine.stats().admitted == 6 && rig.engine.stats().steps > 8).await;
    let waiting = ask_all();
    until("the others wait", || rig.engine.stats().queued == 6).await;
    // In the middle of a step, for as long as the test looks: none of what follows is the engine's doing.
    armed.store(true, SeqCst);
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();

    guard.close();
    for (way, answer) in waiting {
        let (status, body) = answer.await.unwrap();
        ended_with("shutting_down", way, status, &body);
    }
    assert_eq!(health(&rig).await, (StatusCode::SERVICE_UNAVAILABLE, "draining".into()));
    for way in WAYS {
        let (status, body) = post(&rig, way, "hi", 3).await.unwrap();
        ended_with("shutting_down", (way.0, false), status, &body);
    }
    assert!(working.iter().all(|(_, answer)| !answer.is_finished()), "they have their slots, and time");
    assert_eq!(rig.engine.stats().active, 6);

    guard.cut_off();
    for (way, answer) in working {
        let (status, body) = answer.await.unwrap();
        ended_with("shutting_down", way, status, &body);
    }
    rig.gate.open();
    until("the engine is idle", || rig.engine.stats().active == 0 && rig.engine.health() == Health::Ready).await;
    assert_eq!(rig.engine.stats().failed, 0);
    assert_eq!((rig.state.metrics().outcome(Outcome::Cancelled), rig.state.metrics().outcome(Outcome::Failed)), (12, 0));
}

/// An engine that is slow does not hang, and one that has nothing to do does not either.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_that_is_slow_or_idle_does_not_hang() {
    // Here the steps come from the test: one that stands still is an engine that hangs.
    unless_it_stood_still(slow_and_idle).await;
}

async fn slow_and_idle() {
    let limit = Duration::from_millis(400);
    let rig = real(server_config(), EngineOptions { pause_on: Some(decode_start()), ..Default::default() });
    let guard = rig.state.guard().clone();
    let noticed = tokio::spawn(async move { guard.stalled(limit).await });
    tokio::time::sleep(2 * limit).await;
    assert!(!noticed.is_finished(), "it is idle");
    let answer = post(&rig, WAYS[0], "hi", 16);
    // A step takes a tenth of the limit; all of them take longer than it.
    let since = Instant::now();
    while !answer.is_finished() {
        tokio::time::sleep(limit / 10).await;
        rig.gate.release();
    }
    let (status, body) = answer.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    println!("{:?} for an answer, with a limit of {limit:?}", since.elapsed());
    assert!(!noticed.is_finished(), "it is slow");
    // The next step does not come.
    let answer = post(&rig, WAYS[0], "hi", 16);
    let what = tokio::time::timeout(STUCK, noticed).await.expect("nobody notices").unwrap();
    assert!(what.contains("1 active and 0 waiting requests"), "{what}");
    rig.gate.open();
    assert_eq!(answer.await.unwrap().0, StatusCode::OK, "nobody was condemned for it");
}

/// Positions of a mebibyte each: a request takes about as many as it has tokens.
fn large_rows() -> StateGeometry {
    StateGeometry { kv_layers: 1, kv_row_bytes: 1 << 20, index_key_bytes: 0, recurrent_bytes: 0, checkpoint_grid: 64, ring_entries: 1 }
}

const MIB: u64 = 1 << 20;

/// About 600 tokens.
fn long_text() -> String {
    "The quick brown fox jumps over the lazy dog. ".repeat(60)
}

/// A server that has to leave a gibibyte, on a machine whose memory the test sets.
fn short_of_memory(o: EngineOptions, available: u64) -> (Rig, Arc<Mutex<Room>>) {
    let room = Arc::new(Mutex::new(Room { available, untouched: 1 << 40 }));
    let shown = room.clone();
    let memory = Memory::new(&large_rows(), 4_096, 0, 1024 * MIB).with_room(move || Some(*shown.lock().unwrap()));
    (guarded(server_config(), o, |guard| guard.with_memory(memory)), room)
}

/// A prompt whose state the machine has no room for is refused before it starts, on every endpoint, with a
/// time to come back; a short one is answered. When the room is there again, so is the long one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_prompt_there_is_no_memory_for_is_told_to_come_back() {
    let long = long_text();
    let (rig, room) = short_of_memory(EngineOptions::default(), 1200 * MIB);
    for way in WAYS {
        let (status, headers, body) = call(&rig.app, to(way.0, &ask(way, &long, 3))).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!((status, error_code(&v).as_str()), (StatusCode::TOO_MANY_REQUESTS, "memory_full"), "{body}");
        assert_eq!(v["error"]["type"], "rate_limit_error");
        assert!(headers.iter().any(|(k, v)| k == "retry-after" && v == "5"), "{headers:?}");
        let (status, body) = post(&rig, way, "hi", 3).await.unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    let st = rig.engine.stats();
    assert_eq!((st.submitted, st.rejected_queue_full), (6, 0), "the engine has not heard of the others");
    let m = rig.metrics().await;
    for line in [
        "sparkplug_memory_refused_total 6\n",
        "sparkplug_requests_total{outcome=\"rejected\"} 6\n",
        "sparkplug_memory_reserve_bytes 1073741824\n",
        "sparkplug_memory_promised_bytes 0\n",
    ] {
        assert!(m.contains(line), "missing {line:?} in\n{m}");
    }
    room.lock().unwrap().available = 4096 * MIB;
    for way in WAYS {
        let (status, body) = post(&rig, way, &long, 3).await.unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
    }
}

/// Two long prompts and room for one: the second waits for its client to come back, and is taken when the
/// first is done. That its queue is full, a server says as before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn room_that_one_request_was_given_is_not_given_to_the_next() {
    let long = long_text();
    let o = EngineOptions { slots: 1, max_concurrency: 1, queue_capacity: 1, pause_on: Some(prefill_start()), ..Default::default() };
    let (rig, _) = short_of_memory(o, 2000 * MIB);
    let first = post(&rig, WAYS[1], &long, 3);
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    let promised = rig.state.guard().memory().unwrap().promised();
    assert!(promised > 500 * MIB, "{promised}");
    let refusal = |ask: String| {
        let app = rig.app.clone();
        async move {
            let (status, _, body) = call(&app, to(CHAT, &ask)).await;
            (status.as_u16(), error_code(&serde_json::from_str(&body).unwrap()))
        }
    };
    assert_eq!(refusal(ask(WAYS[0], &long, 3)).await, (429, "memory_full".into()));
    let second = post(&rig, WAYS[0], "hi", 3);
    until("the queue is full", || rig.engine.stats().queued == 1).await;
    assert_eq!(refusal(ask(WAYS[0], "hi", 3)).await, (429, "queue_full".into()));
    rig.gate.open();
    assert_eq!((first.await.unwrap().0, second.await.unwrap().0), (StatusCode::OK, StatusCode::OK));
    assert_eq!(rig.state.guard().memory().unwrap().promised(), 0, "with the last event, the room is there again");
    assert_eq!(post(&rig, WAYS[0], &long, 3).await.unwrap().0, StatusCode::OK);
}

/// The room of a request whose client leaves comes back as well.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_leaves_takes_no_room_with_it() {
    let long = long_text();
    let (rig, _) = short_of_memory(EngineOptions { pause_on: Some(prefill_start()), ..Default::default() }, 2000 * MIB);
    let leaves = post(&rig, WAYS[0], &long, 3);
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    leaves.abort();
    assert!(leaves.await.unwrap_err().is_cancelled());
    rig.gate.open();
    until("its room is there again", || rig.state.guard().memory().unwrap().promised() == 0).await;
    assert_eq!(post(&rig, WAYS[0], &long, 3).await.unwrap().0, StatusCode::OK);
}

/// The model is made to say a prompt whose tokens are to be listed, so the engine hears of a prompt of one token and of
/// a long answer. It leaves the checkpoints of that prompt behind all the same: where there is no room for the prompt
/// as it is, there is none for it with its tokens listed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_listed_prompt_there_is_no_memory_for_is_told_to_come_back() {
    // 64 rows of a mebibyte and a checkpoint of 64 MiB, over and over.
    let geometry = StateGeometry { recurrent_bytes: 64 * MIB, ..large_rows() };
    let room = Arc::new(Mutex::new(Room { available: 1024 * MIB + 1_250 * MIB, untouched: 1 << 40 }));
    let shown = room.clone();
    let memory = Memory::new(&geometry, 64, 1 << 40, 1024 * MIB).with_room(move || Some(*shown.lock().unwrap()));
    let rig = guarded(server_config(), EngineOptions::default(), |guard| guard.with_memory(memory));
    for stream in [false, true] {
        for listed in [json!({}), json!({"echo": true, "logprobs": 0})] {
            let mut fields = json!({"prompt": vec![300; 600], "max_tokens": 3, "stream": stream});
            fields.as_object_mut().unwrap().extend(listed.as_object().unwrap().clone());
            let ask = body(fields);
            room.lock().unwrap().available = 1024 * MIB + 1_250 * MIB;
            let (status, headers, text) = call(&rig.app, to("/v1/completions", &ask)).await;
            assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{listed}: {text}");
            assert_eq!(error_code(&serde_json::from_str(&text).unwrap()), "memory_full");
            assert!(headers.iter().any(|(k, v)| k == "retry-after" && v == "5"), "{headers:?}");
            // Where there is room it is answered, and gives back what it was promised.
            room.lock().unwrap().available = 1024 * MIB + 1_700 * MIB;
            let (status, _, text) = call(&rig.app, to("/v1/completions", &ask)).await;
            assert_eq!(status, StatusCode::OK, "{listed}: {text}");
            until("its room is there again", || rig.state.guard().memory().unwrap().promised() == 0).await;
        }
    }
}

#[tokio::test]
async fn a_later_prompt_that_cannot_fit_is_refused_once() {
    let path = "/v1/completions";
    for stream in [false, true] {
        for first in [false, true] {
            let options = EngineOptions { slots: 1, max_concurrency: 1, ..Default::default() };
            let (rig, _) = short_of_memory(options, 1200 * MIB);
            let mut prompts = [vec![300], vec![301; 200]];
            if first {
                prompts.reverse();
            }
            let request = body(json!({"prompt": prompts, "max_tokens": 1, "stream": stream}));
            let response = tokio::time::timeout(Duration::from_secs(1), call(&rig.app, to(path, &request))).await;
            let memory = rig.state.guard().memory().unwrap();
            let (status, headers, text) = response.unwrap_or_else(|_| panic!("still waiting after {} refusals", memory.refused()));
            if stream && !first {
                assert_eq!(status, StatusCode::OK);
                let events = sse_events(&text);
                assert!(matches!(events.last(), Some(SseEvent::Data(v)) if error_code(v) == "memory_full"));
                assert_eq!(events.iter().filter(|e| matches!(e, SseEvent::Data(v) if v.get("error").is_some())).count(), 1);
                assert!(!events.contains(&SseEvent::Done));
            } else {
                assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
                assert!(headers.iter().any(|(k, v)| k == "retry-after" && v == "5"));
                assert_eq!(error_code(&serde_json::from_str(&text).unwrap()), "memory_full");
            }
            assert_eq!((memory.refused(), memory.promised()), (1, 0));
            assert_eq!(rig.state.metrics().outcome(Outcome::Rejected), 1);
            let stats = rig.engine.stats();
            assert_eq!((stats.active, stats.queued), (0, 0));
            rig.answer(path, &body(json!({"prompt": [300], "max_tokens": 1}))).await;
        }
    }
}

#[tokio::test]
async fn a_sibling_can_make_room_for_a_later_prompt() {
    let (rig, _) = short_of_memory(EngineOptions::default(), 1200 * MIB);
    let request = body(json!({"prompt": [vec![300; 150], vec![301; 150]], "max_tokens": 1}));
    let v = rig.answer("/v1/completions", &request).await;
    assert_eq!(v["choices"].as_array().unwrap().len(), 2);
    let memory = rig.state.guard().memory().unwrap();
    assert_eq!((memory.refused(), memory.promised()), (0, 0));
}

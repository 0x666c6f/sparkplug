//! The HTTP surface around the generating endpoints (API_AND_CLI.md §6.6–§6.9) against a real engine on
//! the tiny fixture: `/healthz`, `/v1/models`, `/tokenize`, `/metrics`, authentication, the error format.
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::*;
use serde_json::{json, Value};
use sparkplug_core::backend::KernelCall;
use sparkplug_core::engine::request::Usage;
use sparkplug_core::engine::{FinishReason, KPolicy, Timings};
use sparkplug_core::ids::TokenId;
use sparkplug_core::testing::CallFilter;
use sparkplug_core::{
    CacheKey, CachePriority, CacheRetention, Engine, EngineError, Event, GenerateRequest, Generation, Health, Rejected, StreamDecoder, Tokenizer,
};
use sparkplug_format::Tekken;
use sparkplug_server::{metrics, router, router_with, serve_with, AppState, Grammar, Outcome, ServerConfig, TokenSource};

/// The endpoints that take a body.
const POSTED: [&str; 5] = ["/v1/chat/completions", "/v1/completions", "/v1/responses", "/tokenize", "/detokenize"];

fn app(api_key: Option<&str>) -> axum::Router {
    let cfg = ServerConfig { api_key: api_key.map(Into::into), artifact_uuid: "3f9a1c2e".into(), max_body_bytes: 4096, ..server_config() };
    real(cfg, EngineOptions::default()).app
}

/// Waits for the engine thread to go back to `Ready` after its last request (it does so right
/// after sending the last event).
async fn idle(rig: &Rig) {
    until("the engine goes back to Ready", || rig.engine.health() == Health::Ready).await;
}

/// A prompt long enough to leave 64-token checkpoints behind.
fn long_text() -> String {
    "The quick brown fox jumps over the lazy dog. ".repeat(12)
}

fn code(body: &str) -> String {
    error_code(&serde_json::from_str(body).unwrap())
}

#[tokio::test]
async fn healthz_reports_ready_with_queue_depth() {
    let app = app(None);
    for path in ["/healthz", "/health"] {
        let (s, _, body) = call(&app, get(path)).await;
        assert_eq!(s, StatusCode::OK);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "ready");
        assert_eq!(v["state"], "Ready");
        assert_eq!((v["queue_depth"].as_u64(), v["active"].as_u64(), v["max_concurrency"].as_u64()), (Some(0), Some(0), Some(2)));
        assert!(v["uptime_s"].as_f64().unwrap() >= 0.0);
    }
}

/// §6.9: a device fault ends the request it happened in with 500 `device_fault` and fails the
/// engine; `/healthz` answers 503 from then on, and so does every later request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_device_fault_fails_the_request_and_then_the_health_check() {
    let ask = r#"{"model": "spark", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0}"#;
    // The first decode step fails: no token was out yet.
    let rig = real(server_config(), EngineOptions { fail_on: Some(decode_start()), ..Default::default() });
    let (status, v) = rig.post(ask).await;
    assert_eq!((status, error_code(&v).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "device_fault"), "{v}");
    assert_eq!(v["error"]["type"], "server_error");
    let (status, _, body) = call(&rig.app, get("/healthz")).await;
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!((status, health["status"].as_str()), (StatusCode::SERVICE_UNAVAILABLE, Some("failed")), "{body}");
    assert!(health["error"].is_string());
    let (status, v) = rig.post(ask).await;
    assert_eq!((status, error_code(&v).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "device_fault"), "a failed engine takes no request: {v}");
    let m = rig.metrics().await;
    for line in [
        "sparkplug_engine_state{state=\"failed\"} 1\n",
        "sparkplug_engine_state{state=\"ready\"} 0\n",
        "sparkplug_requests_total{outcome=\"failed\"} 1\n",
        "sparkplug_device_errors_total 1\n",
        "sparkplug_numeric_faults_total 0\n",
    ] {
        assert!(m.contains(line), "missing {line:?} in\n{m}");
    }

    // In a stream the fault of the second step arrives after the first chunks: an error event,
    // and no [DONE].
    let (mut step, mut steps) = (decode_start(), 0);
    let second = Box::new(move |c: &KernelCall<'_>| {
        steps += u32::from(step(c));
        steps == 2
    });
    let rig = real(server_config(), EngineOptions { fail_on: Some(second), ..Default::default() });
    let events = rig.stream(&ask.replace("\"max_tokens\"", "\"stream\": true, \"max_tokens\"")).await;
    assert!(!events.contains(&SseEvent::Done), "{events:?}");
    let SseEvent::Data(first) = &events[0] else { panic!("{events:?}") };
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    let SseEvent::Data(last) = events.last().unwrap() else { panic!("{events:?}") };
    assert_eq!(error_code(last), "device_fault");
}

/// §6.7: an engine whose thread panicked is as failed as one whose device did. The request it was
/// working on and the one waiting behind it are answered, both health paths say `failed`, and
/// `/metrics` still tells what happened.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_panic_on_the_engine_thread_fails_the_requests_and_the_health_check() {
    let (hold, bang) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(false)));
    let (h, b) = (hold.clone(), bang.clone());
    let (mut at, mut then) = (decode_start(), decode_start());
    let rig = real(
        server_config(),
        EngineOptions {
            slots: 1,
            max_concurrency: 1,
            pause_on: Some(Box::new(move |c: &KernelCall<'_>| h.load(Ordering::SeqCst) && at(c))),
            fail_on: Some(Box::new(move |c: &KernelCall<'_>| {
                assert!(!(b.load(Ordering::SeqCst) && then(c)), "injected");
                false
            })),
            ..Default::default()
        },
    );
    let ask = r#"{"model": "spark", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 9, "temperature": 0}"#;
    let post = |app: axum::Router| async move { tokio::time::timeout(Duration::from_secs(20), call(&app, chat(ask))).await.expect("a request hangs") };
    let running = tokio::spawn(post(rig.app.clone()));
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    let waiting = tokio::spawn(post(rig.app.clone()));
    while rig.engine.stats().queued == 0 {
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    for path in ["/healthz", "/health"] {
        assert_eq!(call(&rig.app, get(path)).await.0, StatusCode::OK, "nothing is wrong yet");
    }
    hold.store(false, Ordering::SeqCst);
    bang.store(true, Ordering::SeqCst);
    rig.gate.release();
    for request in [running, waiting] {
        let (status, _, body) = request.await.unwrap();
        assert_eq!((status, code(&body).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "device_fault"), "{body}");
    }
    for path in ["/healthz", "/health"] {
        let (status, _, body) = call(&rig.app, get(path)).await;
        let health: Value = serde_json::from_str(&body).unwrap();
        assert_eq!((status, health["status"].as_str()), (StatusCode::SERVICE_UNAVAILABLE, Some("failed")), "{path}: {body}");
    }
    let (status, _, body) = post(rig.app.clone()).await;
    assert_eq!((status, code(&body).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "device_fault"), "a failed engine takes no request: {body}");
    let m = rig.metrics().await;
    for line in ["sparkplug_engine_state{state=\"failed\"} 1\n", "sparkplug_requests_total{outcome=\"failed\"} 2\n", "sparkplug_device_errors_total 2\n"] {
        assert!(m.contains(line), "missing {line:?} in\n{m}");
    }
}

/// §6.9: a request for whose state the device has no memory (`--on-demand-kv`) is refused with 429 `memory_full`
/// and told when to come again, whichever endpoint it came to and whether it had begun or not. A stream is
/// open by then, and says so with its last event. Such a request counts as refused, and nobody else notices.
#[tokio::test]
async fn a_request_the_device_has_no_memory_for_is_refused_on_every_endpoint() {
    let rig = scripted(server_config());
    rig.source.manual();
    let why = "no memory for 4096 positions";
    let is_full = |e: &Value| {
        assert_eq!((&e["code"], &e["type"], e.get("param")), (&json!("memory_full"), &json!("rate_limit_error"), Some(&Value::Null)), "{e}");
        assert!(e["message"].as_str().unwrap().contains(why), "{e}");
    };
    let asks =
        [(POSTED[0], json!({"messages": [{"role": "user", "content": "hi"}]})), (POSTED[1], json!({"prompt": "hi"})), (POSTED[2], json!({"input": "hi"}))];
    let mut i = 0;
    for (path, ask) in &asks {
        for (stream, begun) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut ask = ask.clone();
            ask["stream"] = stream.into();
            let (app, request) = (rig.app.clone(), to(path, &body(ask)));
            let asked = tokio::spawn(async move { call(&app, request).await });
            let feed = rig.source.feed(i).await;
            if begun {
                feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
                feed.send(Event::Tokens { ids: rig.ids(&["Hello"]).into_iter().collect(), logprobs: None }).await.unwrap();
            }
            feed.send(Event::Failed(EngineError::OutOfMemory(why.into()))).await.unwrap();
            let (status, headers, text) = asked.await.unwrap();
            i += 1;
            let retry_after = headers.iter().find(|(name, _)| name == "retry-after").map(|(_, seconds)| seconds.as_str());
            if !stream {
                assert_eq!((status, retry_after), (StatusCode::TOO_MANY_REQUESTS, Some("5")), "{path}, begun: {begun}: {text}");
                is_full(&serde_json::from_str::<Value>(&text).unwrap()["error"]);
                continue;
            }
            // Its status and its headers went out before the engine knew.
            assert_eq!((status, retry_after), (StatusCode::OK, None), "{path}: {text}");
            assert_eq!((text.contains("Hello"), text.contains("[DONE]")), (begun, false), "{path}: {text}");
            let last = text.trim_end().rsplit("\n\n").next().unwrap();
            let last: Value = serde_json::from_str(last.split_once("data: ").unwrap().1).unwrap();
            if *path == POSTED[2] {
                // Its code is all that tells the client to come back: the status was 200.
                let error = &last["response"]["error"];
                assert_eq!((&last["type"], &last["response"]["status"], &error["code"]), (&json!("response.failed"), &json!("failed"), &json!("memory_full")));
                assert!(error["message"].as_str().unwrap().contains(why), "{last}");
            } else {
                is_full(&last["error"]);
            }
        }
    }
    let m = rig.state.metrics();
    assert_eq!((m.outcome(Outcome::Rejected), m.outcome(Outcome::Failed), m.outcome(Outcome::Cancelled)), (12, 0, 0));
    // The next one is answered.
    let app = rig.app.clone();
    let next = tokio::spawn(async move { call(&app, chat(&body(json!({"messages": [{"role": "user", "content": "hi"}]})))).await });
    let feed = rig.source.feed(i).await;
    feed.send(Event::Tokens { ids: rig.ids(&["Hello", "</s>"]).into_iter().collect(), logprobs: None }).await.unwrap();
    feed.send(Event::Finished { reason: FinishReason::Stop, usage: Usage::default(), timings: Timings::default() }).await.unwrap();
    assert_eq!(next.await.unwrap().0, StatusCode::OK);
}

/// An answer that cannot go on is an error of the request, which hears of its own fields and not of those of a chat:
/// once with the status, and once at the end of a stream.
#[tokio::test]
async fn an_answer_that_cannot_go_on_is_told_in_the_words_of_the_endpoint() {
    let rig = scripted(server_config());
    rig.source.manual();
    let chat = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 9});
    let asks = [
        (POSTED[0], chat.clone(), "`response_format`"),
        (POSTED[2], json!({"input": "hi"}), "`text.format`"),
        ("/v1/messages", chat, "`output_config.format`"),
    ];
    let mut i = 0;
    for (path, ask, own) in asks {
        for stream in [false, true] {
            let mut ask = ask.clone();
            ask["stream"] = stream.into();
            let mut request = to(path, &body(ask));
            request.headers_mut().insert("anthropic-version", "2023-06-01".parse().unwrap());
            let app = rig.app.clone();
            let asked = tokio::spawn(async move { call(&app, request).await });
            let feed = rig.source.feed(i).await;
            i += 1;
            feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
            feed.send(Event::Tokens { ids: rig.ids(&["Hello"]).into_iter().collect(), logprobs: None }).await.unwrap();
            let why = "the request's constraint allows no token after the text so far";
            feed.send(Event::Failed(EngineError::Config(why.into()))).await.unwrap();
            let (status, _, text) = asked.await.unwrap();
            assert_eq!(status.as_u16(), if stream { 200 } else { 400 }, "{path}: {text}");
            let last = if stream { text.trim_end().rsplit_once("data: ").unwrap().1 } else { &text };
            let last: Value = serde_json::from_str(last).unwrap();
            let error = if last["type"] == "response.failed" { &last["response"]["error"] } else { &last["error"] };
            let message = error["message"].as_str().unwrap();
            assert!(message.contains("the answer cannot go on") && message.contains(own), "{path}: {message}");
            assert!(own == "`response_format`" || !message.contains("response_format"), "{path}: {message}");
            if path != "/v1/messages" {
                assert_eq!(error["code"], "invalid_value", "{path}: {last}");
            }
        }
    }
    assert_eq!((rig.state.metrics().outcome(Outcome::Rejected), rig.state.metrics().outcome(Outcome::Failed)), (6, 0));
}

/// The rig's tokenizer with two bugs: it panics over a text with `BUG` in it, and over this token in an answer.
struct Trap(Tekken, TokenId);

struct TrapStream(Box<dyn StreamDecoder>, TokenId);

impl StreamDecoder for TrapStream {
    fn push(&mut self, id: TokenId) -> String {
        assert_ne!(id, self.1, "a secret of the server");
        self.0.push(id)
    }
    fn finish(&mut self) -> String {
        self.0.finish()
    }
}

impl Tokenizer for Trap {
    fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
        assert!(!text.contains("BUG"), "a secret of the server");
        self.0.encode(text, out)
    }
    fn special(&self, name: &str) -> Option<TokenId> {
        self.0.special(name)
    }
    fn decode_stream(&self) -> Box<dyn StreamDecoder> {
        Box::new(TrapStream(self.0.decode_stream(), self.1))
    }
    fn is_special(&self, id: TokenId) -> bool {
        self.0.is_special(id)
    }
    fn vocab_size(&self) -> u32 {
        self.0.vocab_size()
    }
    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        self.0.token_bytes(id)
    }
}

/// §6.9: a panic is a bug, and costs the request it happens in. Its client is told, whatever it has got by
/// then; its slot is given back; it counts as failed; and everybody else goes on.
#[tokio::test]
async fn a_panic_costs_one_request_whose_client_is_told() {
    let mut rig = scripted_over(server_config(), EngineOptions { max_context: 8192, ..Default::default() });
    let trap = Trap(rig.tok.clone(), rig.byte(b'!'));
    rig.state = AppState::with_source(rig.engine.clone(), rig.source.clone(), Arc::new(trap), server_config());
    rig.app = router(rig.state.clone());
    rig.source.manual();
    let is_a_bug = |v: &Value, code: &str| {
        assert_eq!(v["code"], code, "{v}");
        let message = v["message"].as_str().unwrap();
        assert!(message.contains("bug") && !message.contains("secret"), "{message}");
    };
    let asks =
        [(POSTED[0], json!({"messages": [{"role": "user", "content": "hi"}]})), (POSTED[1], json!({"prompt": "hi"})), (POSTED[2], json!({"input": "hi"}))];
    let mut i = 0;
    for (path, ask) in &asks {
        for stream in [false, true] {
            let mut ask = ask.clone();
            ask["stream"] = stream.into();
            let (app, request) = (rig.app.clone(), to(path, &body(ask)));
            let asked = tokio::spawn(async move { call(&app, request).await });
            let feed = rig.source.feed(i).await;
            feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
            for text in ["Hello", "!"] {
                feed.send(Event::Tokens { ids: rig.ids(&[text]).into_iter().collect(), logprobs: None }).await.unwrap();
            }
            let (status, _, text) = asked.await.unwrap();
            assert!(rig.source.cancelled(i).await, "{path}, stream: {stream}: its slot is still taken");
            i += 1;
            if !stream {
                assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{path}: {text}");
                is_a_bug(&serde_json::from_str::<Value>(&text).unwrap()["error"], "internal_error");
                continue;
            }
            assert_eq!(status, StatusCode::OK);
            assert!(text.contains("Hello") && !text.contains("[DONE]"), "{path}: {text}");
            let last = text.trim_end().rsplit("\n\n").next().unwrap();
            let last: Value = serde_json::from_str(last.split_once("data: ").unwrap().1).unwrap();
            if *path == POSTED[2] {
                assert_eq!((&last["type"], &last["response"]["status"]), (&json!("response.failed"), &json!("failed")));
                is_a_bug(&last["response"]["error"], "server_error");
            } else {
                is_a_bug(&last["error"], "internal_error");
            }
        }
    }
    // Before the engine is asked: by the worker of the runtime, and in a body large enough to be read elsewhere.
    for (path, field) in [(POSTED[1], "prompt"), (POSTED[2], "input"), (POSTED[3], "prompt")] {
        for fill in [0, 20 << 10] {
            let (status, v) = rig.post_to(path, &body(json!({ field: "BUG", "user": "x".repeat(fill) }))).await;
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{path}: {v}");
            is_a_bug(&v["error"], "internal_error");
        }
    }
    let m = rig.state.metrics();
    assert_eq!((m.outcome(Outcome::Failed), m.outcome(Outcome::Cancelled)), (6, 0), "nobody left");
    // The next one is answered.
    let app = rig.app.clone();
    let next = tokio::spawn(async move { call(&app, chat(&body(json!({"messages": [{"role": "user", "content": "hi"}]})))).await });
    let feed = rig.source.feed(i).await;
    feed.send(Event::Tokens { ids: rig.ids(&["Hello", "</s>"]).into_iter().collect(), logprobs: None }).await.unwrap();
    feed.send(Event::Finished { reason: FinishReason::Stop, usage: Usage::default(), timings: Timings::default() }).await.unwrap();
    assert_eq!(next.await.unwrap().0, StatusCode::OK);
}

/// The defaults of `serve`, eight slots and a queue of eight, and sixteen requests at once that find
/// the engine at the first one's prompt: all sixteen are answered. The seventeenth is told to come
/// back, and once the sixteen are done it may.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_burst_of_slots_plus_queue_is_answered_and_one_more_gets_429() {
    let hold = Arc::new(AtomicBool::new(true));
    let (h, mut at) = (hold.clone(), prefill_start());
    let pause_on: CallFilter = Box::new(move |c: &KernelCall<'_>| h.load(Ordering::SeqCst) && at(c));
    let rig = real(server_config(), EngineOptions { slots: 8, max_concurrency: 8, queue_capacity: 8, pause_on: Some(pause_on), ..Default::default() });
    let ask = |i: usize| {
        let stream = i % 2 == 0;
        format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "request {i}"}}], "max_tokens": 3, "temperature": 0, "stream": {stream}}}"#)
    };
    let post = |i: usize| {
        let (app, body) = (rig.app.clone(), ask(i));
        tokio::spawn(async move { tokio::time::timeout(Duration::from_secs(20), call(&app, chat(&body))).await.expect("a request hangs") })
    };
    let mut burst = vec![post(0)];
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    burst.extend((1..16).map(post));
    while rig.engine.stats().queued < 15 {
        assert!(!burst.iter().any(|r| r.is_finished()), "refused with {} requests queued", rig.engine.stats().queued);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let (status, headers, body) = post(16).await.unwrap();
    assert_eq!((status, code(&body).as_str()), (StatusCode::TOO_MANY_REQUESTS, "queue_full"), "{body}");
    assert!(headers.iter().any(|(k, v)| k == "retry-after" && v == "1"), "{headers:?}");
    let health: Value = serde_json::from_str(&call(&rig.app, get("/healthz")).await.2).unwrap();
    assert_eq!((health["active"].as_u64(), health["queue_depth"].as_u64()), (Some(1), Some(15)), "{health}");
    hold.store(false, Ordering::SeqCst);
    rig.gate.release();
    for (i, request) in burst.into_iter().enumerate() {
        let (status, _, body) = request.await.unwrap();
        assert_eq!(status, StatusCode::OK, "request {i}: {body}");
    }
    assert_eq!(post(16).await.unwrap().0, StatusCode::OK);
    let m = rig.metrics().await;
    for line in ["sparkplug_requests_total{outcome=\"rejected\"} 1\n", "sparkplug_queue_depth 0\n"] {
        assert!(m.contains(line), "missing {line:?} in\n{m}");
    }
    // What the tiny model says is random, and may begin a tool call before the third token. Nobody
    // offered it a tool, so that answer ends there.
    let ended = |o| rig.state.metrics().outcome(o);
    assert_eq!(ended(Outcome::Length) + ended(Outcome::Stop), 17, "{m}");
}

/// With a limit on the wait for a slot, a request that has none by then is told so, in the way of its
/// kind. One that has a slot is not concerned, however long its prompt takes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_waits_for_a_slot_no_longer_than_it_may() {
    const LIMIT: Duration = Duration::from_millis(300);
    let cfg = ServerConfig { queue_timeout: Some(LIMIT), ..server_config() };
    let rig = real(cfg, EngineOptions { slots: 1, max_concurrency: 1, queue_capacity: 8, pause_on: Some(prefill_start()), ..Default::default() });
    let post = |path: &'static str, fields: Value| {
        let (app, body) = (rig.app.clone(), body(fields));
        tokio::spawn(async move { call(&app, to(path, &body)).await })
    };
    let ask = json!([{"role": "user", "content": "hi"}]);
    let first = post(CHAT, json!({"messages": ask, "max_tokens": 2}));
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    let since = Instant::now();
    let mut waiting = vec![];
    for stream in [false, true] {
        waiting.push((stream, post(CHAT, json!({"messages": ask, "max_tokens": 2, "n": 2, "stream": stream}))));
        waiting.push((stream, post("/v1/completions", json!({"prompt": ["a", "b"], "max_tokens": 2, "stream": stream}))));
        waiting.push((stream, post("/v1/responses", json!({"input": "hi", "max_output_tokens": 2, "stream": stream}))));
    }
    let told = waiting.len() as u64;
    for (stream, answer) in waiting {
        let (status, _, body) = answer.await.unwrap();
        assert_eq!(status, if stream { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE }, "{body}");
        // The stream of a response has codes of its own.
        let coded = body.contains(r#""code":"queue_timeout""#) || body.contains("event: response.failed");
        assert!(coded && body.contains("the request waited too long for its turn") && !body.contains("[DONE]"), "{body}");
    }
    assert!(since.elapsed() >= LIMIT, "{:?}", since.elapsed());
    assert!(!first.is_finished());
    rig.gate.open();
    assert_eq!(first.await.unwrap().0, StatusCode::OK, "it had its slot");
    assert_eq!(post(CHAT, json!({"messages": ask, "max_tokens": 2})).await.unwrap().0, StatusCode::OK);
    until("the queue is empty", || rig.engine.stats().queued == 0).await;
    // The server refused them: no client went away. For the engine, which was told to forget them, it is all one.
    let ended = |o| rig.state.metrics().outcome(o);
    assert_eq!((ended(Outcome::Rejected), ended(Outcome::Cancelled), rig.engine.stats().cancelled), (told, 0, told));
}

/// Nor does it wait longer for a place that is on its way back from the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_waits_for_a_place_no_longer_than_it_may() {
    const LIMIT: Duration = Duration::from_millis(300);
    let cfg = ServerConfig { queue_timeout: Some(LIMIT), ..server_config() };
    let rig = real(cfg, EngineOptions { slots: 1, max_concurrency: 1, queue_capacity: 1, pause_on: Some(prefill_start()), ..Default::default() });
    let ask = || {
        let app = rig.app.clone();
        tokio::spawn(async move { call(&app, chat(r#"{"model": "spark", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}"#)).await })
    };
    let leaves = ask();
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    // The queue is full with a request that did not come through the server.
    let own = rig.engine.submit(GenerateRequest::greedy(rig.prompt(&["<s>", "x"]), 1)).unwrap();
    leaves.abort();
    assert!(leaves.await.unwrap_err().is_cancelled());
    let since = Instant::now();
    let (status, _, body) = ask().await.unwrap();
    assert_eq!((status, code(&body).as_str()), (StatusCode::TOO_MANY_REQUESTS, "queue_full"), "{body}");
    assert!((LIMIT..Duration::from_secs(5)).contains(&since.elapsed()), "{:?}", since.elapsed());
    rig.gate.open();
    assert_eq!(ask().await.unwrap().0, StatusCode::OK, "the place is there for the next");
    let ended = tokio::task::spawn_blocking(move || own.collect_blocking()).await.unwrap();
    assert!(matches!(ended.last(), Some(Event::Finished { .. })), "{ended:?}");
}

/// Nor for the pages of a pool that the slots share: a request that the engine has taken out of the queue has no slot
/// until there are pages for it, and those behind it wait with it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_waits_for_pages_no_longer_than_it_may() {
    const LIMIT: Duration = Duration::from_secs(1);
    let cfg = ServerConfig { queue_timeout: Some(LIMIT), ..server_config() };
    // A conversation is promised pages up to the end of the context here, and that is the whole pool.
    let rig = real(cfg, EngineOptions { slots: 3, max_concurrency: 3, kv_pool: 1024, pause_on: Some(decode_start()), ..Default::default() });
    let ask = |prompt: &str, n: u32| {
        let (app, body) = (rig.app.clone(), body(json!({"prompt": prompt, "max_tokens": n, "ignore_eos": true})));
        tokio::spawn(async move { call(&app, to("/v1/completions", &body)).await })
    };
    let first = ask("a", 8);
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    let since = Instant::now();
    let waiting = [ask("b", 2), ask("c", 2)];
    until("both are in the queue", || rig.engine.stats().queued == 2).await;
    // The engine takes them behind this step, and stops in the next one.
    rig.gate.release();
    until("there are no pages for them", || rig.engine.stats().waited_for_pages == 1).await;
    for answer in waiting {
        let (status, _, body) = tokio::time::timeout(STUCK, answer).await.expect("nobody tells it").unwrap();
        assert_eq!((status, code(&body).as_str()), (StatusCode::SERVICE_UNAVAILABLE, "queue_timeout"), "{body}");
    }
    assert!(since.elapsed() >= LIMIT, "{:?}", since.elapsed());
    assert!(!first.is_finished());
    rig.gate.open();
    assert_eq!(first.await.unwrap().0, StatusCode::OK);
    assert_eq!(ask("d", 2).await.unwrap().0, StatusCode::OK, "the pages are there for the next");
}

/// A request that waits for another one to read what their prompts have in common may yet find no pages, and be told so
/// after its time.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_that_comes_to_wait_for_pages_late_is_told_too() {
    const LIMIT: Duration = Duration::from_secs(1);
    let cfg = ServerConfig { queue_timeout: Some(LIMIT), ..server_config() };
    let programs: CallFilter = Box::new(|c| matches!(c, KernelCall::EmbedGather(a) if a.ids == 0 || a.rows > 100));
    // Pages for two conversations.
    let rig = real(cfg, EngineOptions { slots: 3, max_concurrency: 3, kv_pool: 2048, pause_on: Some(programs), ..Default::default() });
    // Enough of it that the one behind waits for whoever reads it.
    let read: Vec<TokenId> = (0..300).map(|i| 100 + i % 90).collect();
    let ask = |prompt: Value, n: u32| {
        let (app, body) = (rig.app.clone(), body(json!({"prompt": prompt, "max_tokens": n, "ignore_eos": true})));
        tokio::spawn(async move { call(&app, to("/v1/completions", &body)).await })
    };
    let first = ask("a".into(), 8);
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    let since = Instant::now();
    let reads = ask(json!(read), 8);
    until("it is in the queue", || rig.engine.stats().queued == 1).await;
    let follows = ask(json!([&read[..], &[99; 5]].concat()), 2);
    until("so is the other", || rig.engine.stats().queued == 2).await;
    // Behind this step the engine takes both, and stops in the pass that reads the prompt of the second. The third waits
    // for that, and not for a slot.
    rig.gate.release();
    until("both are out of it", || rig.engine.stats().active == 3).await;
    tokio::time::sleep((LIMIT + Duration::from_millis(200)).saturating_sub(since.elapsed())).await;
    assert_eq!((follows.is_finished(), rig.engine.stats().waited_for_pages), (false, 0));
    rig.gate.release();
    until("there are no pages for it", || rig.engine.stats().waited_for_pages == 1).await;
    let (status, _, body) = tokio::time::timeout(STUCK, follows).await.expect("nobody tells it").unwrap();
    assert_eq!((status, code(&body).as_str()), (StatusCode::SERVICE_UNAVAILABLE, "queue_timeout"), "{body}");
    rig.gate.open();
    for answer in [first, reads] {
        assert_eq!(answer.await.unwrap().0, StatusCode::OK);
    }
}

/// A source behind which the engine fails while a request is on its way to it.
struct FailsMeanwhile(Arc<Engine>, Vec<TokenId>);

impl TokenSource for FailsMeanwhile {
    fn submit(&self, _: GenerateRequest) -> Result<Generation, Rejected> {
        let _own = self.0.submit(GenerateRequest::greedy(self.1.clone(), 1))?;
        while self.0.health() != Health::Failed {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.0.submit(GenerateRequest::greedy(self.1.clone(), 1))
    }
}

/// Two ways a request can miss the engine's own word on a fault: its events ended without a last
/// one, or it was refused between the look at the engine's health and its submission. Both are the
/// fault's, not an unknown error's nor a shutdown's.
#[tokio::test]
async fn a_request_the_failure_overtakes_is_a_device_fault() {
    let ask = r#"{"model": "spark", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}"#;
    let rig = scripted_over(server_config(), EngineOptions { fail_on: Some(prefill_start()), ..Default::default() });
    rig.source.manual();
    let app = rig.app.clone();
    let overtaken = tokio::spawn(async move { call(&app, chat(ask)).await });
    let feed = rig.source.feed(0).await;
    // The engine behind the server fails, on a request of its own.
    let own = rig.engine.submit(GenerateRequest::greedy(rig.prompt(&["<s>", "x"]), 1)).unwrap();
    let ended = tokio::task::spawn_blocking(move || own.collect_blocking()).await.unwrap();
    assert!(matches!(ended.last(), Some(Event::Failed(_))), "{ended:?}");
    drop((feed, rig.source.held.lock().unwrap().drain(..).collect::<Vec<_>>()));
    let (status, _, body) = overtaken.await.unwrap();
    assert_eq!((status, code(&body).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "device_fault"), "{body}");

    let rig = scripted_over(server_config(), EngineOptions { fail_on: Some(prefill_start()), ..Default::default() });
    let source = Arc::new(FailsMeanwhile(rig.engine.clone(), rig.prompt(&["<s>", "x"])));
    let app = router(AppState::with_source(rig.engine.clone(), source, Arc::new(rig.tok.clone()), server_config()));
    let (status, _, body) = call(&app, chat(ask)).await;
    assert_eq!((status, code(&body).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "device_fault"), "{body}");

    // With an engine in good health the first ending is an error of the server's own.
    let rig = scripted(server_config());
    rig.source.manual();
    let app = rig.app.clone();
    let dropped = tokio::spawn(async move { call(&app, chat(ask)).await });
    drop((rig.source.feed(0).await, rig.source.held.lock().unwrap().drain(..).collect::<Vec<_>>()));
    let (status, _, body) = dropped.await.unwrap();
    assert_eq!((status, code(&body).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "internal_error"), "{body}");
}

#[tokio::test]
async fn models_lists_every_served_name_for_the_same_artifact() {
    let (s, _, body) = call(&app(None), get("/v1/models")).await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "list");
    let ids: Vec<&str> = v["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["spark", "nemochonk-nano"]);
    for m in v["data"].as_array().unwrap() {
        assert_eq!((m["object"].as_str(), m["owned_by"].as_str(), m["max_model_len"].as_u64()), (Some("model"), Some("sparkplug"), Some(1024)));
        assert!(m["created"].as_u64().unwrap() > 1_700_000_000);
        let x = &m["x_sparkplug"];
        assert_eq!((x["arch"].as_str(), x["recipe"].as_str(), x["artifact_uuid"].as_str()), (Some("tiny_fixture"), Some("w25-int4-mxfp8"), Some("3f9a1c2e")));
        assert_eq!((x["mtp_k"].as_u64(), x["residency"].as_str(), x["max_concurrency"].as_u64()), (Some(0), Some("host"), Some(2)));
    }
}

/// The engine picks the K of every step, unless it drafts nothing or was told to keep to one.
#[tokio::test]
async fn models_say_who_picks_k() {
    for (k, k_policy, said) in [(2, KPolicy::default(), json!("auto")), (2, KPolicy::Fixed, json!(2)), (0, KPolicy::default(), json!(0))] {
        let rig = real(ServerConfig { mtp_k: k, ..server_config() }, EngineOptions { k, k_policy, ..Default::default() });
        let (_, _, body) = call(&rig.app, get("/v1/models/spark")).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["x_sparkplug"]["mtp_k"], said, "K = {k}, {k_policy:?}");
    }
}

/// A client looks its model up by name. The answer is the list's entry; a name can have slashes, which
/// some clients escape and others do not.
#[tokio::test]
async fn a_model_is_found_by_its_name() {
    let cfg = ServerConfig { served_model_names: vec!["spark".into(), "org/nemochonk-nano:latest".into()], ..server_config() };
    let app = real(cfg, EngineOptions::default()).app;
    let ask = async |path: &str| {
        let (status, _, body) = call(&app, get(path)).await;
        (status, serde_json::from_str::<Value>(&body).unwrap())
    };
    let list = ask("/v1/models").await.1;
    for (path, at) in [("spark", 0), ("org/nemochonk-nano:latest", 1), ("org%2Fnemochonk-nano:latest", 1), ("org%2Fnemochonk-nano%3Alatest", 1)] {
        let (status, mut v) = ask(&format!("/v1/models/{path}")).await;
        // The second may have changed since.
        v["created"] = list["data"][at]["created"].clone();
        assert_eq!((status, &v), (StatusCode::OK, &list["data"][at]), "{path}");
    }
    for path in ["gpt-4o", "spark/2", "org", "org/nemochonk-nano", "SPARK"] {
        let (status, v) = ask(&format!("/v1/models/{path}")).await;
        assert_eq!((status, error_code(&v).as_str()), (StatusCode::NOT_FOUND, "model_not_found"), "{path}");
        assert_eq!(v["error"]["param"], "model");
        assert!(v["error"]["message"].as_str().unwrap().contains(&format!("{path:?}")), "{v}");
    }
    // What is no name at all.
    for path in ["%ff", "spark%C3", "org%2F%80"] {
        let (status, v) = ask(&format!("/v1/models/{path}")).await;
        assert_eq!((status, error_code(&v).as_str()), (StatusCode::NOT_FOUND, "not_found"), "{path}");
    }
}

/// Whoever has only the address of a server can ask it what it speaks.
#[tokio::test]
async fn the_description_of_the_interface_is_that_of_the_repository() {
    let (status, headers, body) = call(&app(None), get("/openapi.json")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(headers.contains(&("content-type".into(), "application/json".into())), "{headers:?}");
    assert!(body == include_str!("../../../sdk/openapi.json"), "it is another file");
    let (status, _, body) = call(&app(Some("s3cret")), get("/openapi.json")).await;
    assert_eq!((status, code(&body).as_str()), (StatusCode::UNAUTHORIZED, "invalid_api_key"));
}

/// A path that is known, asked in a way it does not have, says which ways it has.
#[tokio::test]
async fn a_wrong_method_is_a_405_that_names_the_right_one() {
    let app = app(None);
    let ask = |method: &str, path: &str| Request::builder().method(method).uri(path).body(Body::empty()).unwrap();
    let read = POSTED.map(|path| ("GET", path, "POST"));
    let others = [
        ("DELETE", "/v1/chat/completions?x=1", "POST"),
        ("POST", "/v1/models", "GET,HEAD"),
        ("DELETE", "/v1/models/spark", "GET,HEAD"),
        ("POST", "/healthz", "GET,HEAD"),
        ("PUT", "/metrics", "GET,HEAD"),
    ];
    for (method, path, allowed) in read.into_iter().chain(others) {
        let (status, headers, body) = call(&app, ask(method, path)).await;
        assert_eq!((status, code(&body).as_str()), (StatusCode::METHOD_NOT_ALLOWED, "method_not_supported"), "{method} {path}: {body}");
        assert!(headers.iter().any(|(k, v)| k == "allow" && v == allowed), "{method} {path}: {headers:?}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["message"], format!("Not allowed to {method} on {}", path.split('?').next().unwrap()));
    }
    let (status, _, body) = call(&app, ask("HEAD", "/v1/models")).await;
    assert_eq!((status, body.as_str()), (StatusCode::OK, ""));
    // Whoever has no key does not learn what there is.
    let guarded = self::app(Some("s3cret"));
    for (method, path) in [("GET", "/v1/chat/completions"), ("POST", "/v1/models"), ("GET", "/v1/models/spark"), ("POST", "/v1/models/spark")] {
        let (status, _, body) = call(&guarded, ask(method, path)).await;
        assert_eq!((status, code(&body).as_str()), (StatusCode::UNAUTHORIZED, "invalid_api_key"), "{method} {path}");
    }
}

#[tokio::test]
async fn api_key_guards_the_api_but_not_health_or_metrics() {
    let app = app(Some("s3cret"));
    let (s, headers, body) = call(&app, get("/v1/models")).await;
    assert_eq!((s, code(&body).as_str()), (StatusCode::UNAUTHORIZED, "invalid_api_key"));
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "authentication_error");
    // A 401 names the scheme that it asks for (RFC 9110 §15.5.2).
    assert!(headers.contains(&("www-authenticate".into(), "Bearer realm=\"sparkplug\"".into())), "{headers:?}");
    let wrong = Request::get("/v1/models").header("authorization", "Bearer nope").body(Body::empty()).unwrap();
    assert_eq!(call(&app, wrong).await.0, StatusCode::UNAUTHORIZED);
    let basic = Request::get("/v1/models").header("authorization", "Basic s3cret").body(Body::empty()).unwrap();
    assert_eq!(call(&app, basic).await.0, StatusCode::UNAUTHORIZED);
    let right = Request::get("/v1/models").header("authorization", "Bearer s3cret").body(Body::empty()).unwrap();
    assert_eq!(call(&app, right).await.0, StatusCode::OK);
    assert_eq!(call(&app, get("/healthz")).await.0, StatusCode::OK);
    assert_eq!(call(&app, get("/health")).await.0, StatusCode::OK);
    assert_eq!(call(&app, get("/metrics")).await.0, StatusCode::OK);
    // What takes a body is guarded like the model list, before the body is looked at.
    for path in POSTED {
        let sent = || Request::post(path).header("content-type", "application/json");
        let (s, _, body) = call(&app, sent().body(Body::from("{not json")).unwrap()).await;
        assert_eq!((s, code(&body).as_str()), (StatusCode::UNAUTHORIZED, "invalid_api_key"), "{path}");
        let (s, _, body) = call(&app, sent().header("authorization", "Bearer s3cret").body(Body::from("{not json")).unwrap()).await;
        assert_eq!((s, code(&body).as_str()), (StatusCode::BAD_REQUEST, "invalid_json"), "{path}");
    }
}

/// `bearer` and `BEARER` name the scheme as `Bearer` does (RFC 9110 §11.1). What follows is the key to the
/// letter, behind one space.
#[tokio::test]
async fn the_bearer_scheme_may_be_written_in_any_case_and_the_key_may_not() {
    let guarded = app(Some("s3cret"));
    let spaced = app(Some("two words"));
    let models = |authorization: &str| Request::get("/v1/models").header("authorization", authorization).body(Body::empty()).unwrap();
    for scheme in ["Bearer", "bearer", "BEARER", "bEaReR"] {
        assert_eq!(call(&guarded, models(&format!("{scheme} s3cret"))).await.0, StatusCode::OK, "{scheme}");
        assert_eq!(call(&spaced, models(&format!("{scheme} two words"))).await.0, StatusCode::OK, "{scheme}");
        for token in ["s3cre", "s3cret2", "S3CRET", " s3cret", "s3cret ", "two words", ""] {
            let (status, _, body) = call(&guarded, models(&format!("{scheme} {token}"))).await;
            assert_eq!((status, code(&body).as_str()), (StatusCode::UNAUTHORIZED, "invalid_api_key"), "{scheme} {token:?}");
        }
    }
    // Without the scheme, without a key, with another scheme, or not in the form of any.
    let malformed = ["", "s3cret", " s3cret", "bearer", "bearers3cret", "bearer\ts3cret", "bearer:s3cret", " bearer s3cret", "Basic s3cret", "Bear s3cret"];
    for authorization in malformed {
        let (status, _, body) = call(&guarded, models(authorization)).await;
        assert_eq!((status, code(&body).as_str()), (StatusCode::UNAUTHORIZED, "invalid_api_key"), "{authorization:?}");
    }
    assert_eq!(call(&spaced, models("bearer two")).await.0, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn unknown_paths_and_oversized_bodies_use_the_error_format() {
    let app = app(None);
    for path in ["/v1/embeddings", "/v1/responses/resp_1", "/v1/messages/batches", "/v1/tokenize", "/"] {
        let (s, _, body) = call(&app, get(path)).await;
        assert_eq!((s, code(&body).as_str()), (StatusCode::NOT_FOUND, "not_found"), "{path}");
    }
    let big = format!(r#"{{"model":"spark","messages":[{{"role":"user","content":"{}"}}]}}"#, "x".repeat(8192));
    for path in POSTED {
        let (s, v) = post(&app, path, &big).await;
        assert_eq!((s, &v["error"]["code"]), (StatusCode::PAYLOAD_TOO_LARGE, &json!("request_too_large")), "{path}");
        assert_eq!(
            (&v["error"]["type"], &v["error"]["message"]),
            (&json!("invalid_request_error"), &json!("the body exceeds 4096 bytes: `--max-body-bytes` sets that")),
            "{path}"
        );
    }
}

#[tokio::test]
async fn compact_size_errors_only_mark_oversized_conversations() {
    let app = app(None);
    let large = " ".repeat(4097);
    let send = |path: &str, body: &str, values: &[&str]| {
        let mut req = Request::post(path).header("anthropic-version", "2023-06-01");
        for value in values {
            req = req.header("x-sparkplug-size-errors", *value);
        }
        req.body(Body::from(body.to_owned())).unwrap()
    };
    for path in [CHAT, "/v1/responses", "/v1/messages?beta=true", "/v1/messages/count_tokens", "/v1/completions", "/tokenize", "/detokenize"] {
        let (status, _, original) = call(&app, send(path, &large, &[])).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(original.contains("the body exceeds 4096 bytes: `--max-body-bytes` sets that"));
        let marked = matches!(path, CHAT | "/v1/responses" | "/v1/messages?beta=true");
        for values in [vec!["compact"], vec!["other"], vec!["compact", "compact"]] {
            let (s, headers, text) = call(&app, send(path, &large, &values)).await;
            assert_eq!(s, status);
            assert!(headers.contains(&("connection".into(), "close".into())));
            let prefix = if marked && values == ["compact"] { "Input too large. " } else { "" };
            assert_eq!(text, original.replace("the body", &format!("{prefix}the body")), "{path} {values:?}");
        }
    }

    // At the limit the JSON parser still gets the entire body.
    let malformed = &large[..4096];
    let (status, _, original) = call(&app, send(CHAT, malformed, &[])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(call(&app, send(CHAT, malformed, &["compact"])).await.2, original);
}

async fn post(app: &axum::Router, path: &str, body: &str) -> (StatusCode, Value) {
    let request = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_owned())).unwrap();
    let (status, headers, text) = call(app, request).await;
    assert!(headers.contains(&("content-type".into(), "application/json".into())), "{headers:?}");
    (status, serde_json::from_str(&text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}")))
}

/// Of a text: its tokens, and the one that every text of the model begins with. Of a conversation: the
/// prompt that a chat completion would send to the engine.
#[tokio::test]
async fn tokenize_says_what_a_prompt_is_in_tokens() {
    let rig = scripted(server_config());
    let text = "The quick caf\u{e9} 😀</s>[INST]";
    let bare = rig.tok_text(text);
    let with_bos = [&[rig.tok_id("<s>")], &bare[..]].concat();
    for (extra, want) in [("", &with_bos), (r#", "model": "spark", "add_special_tokens": true"#, &with_bos), (r#", "add_special_tokens": false"#, &bare)] {
        let (status, v) = post(&rig.app, "/tokenize", &format!(r#"{{"prompt": {}{extra}}}"#, json!(text))).await;
        assert_eq!((status, v), (StatusCode::OK, json!({"count": want.len(), "max_model_len": 1024, "tokens": want, "token_strs": null})), "{extra}");
    }
    let (_, v) = post(&rig.app, "/tokenize", &json!({"prompt": text, "return_token_strs": true}).to_string()).await;
    let strings: Vec<&str> = v["token_strs"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
    assert_eq!((strings.len(), strings[0]), (with_bos.len(), "<s>"));
    assert!(strings[1..].concat().starts_with("The quick caf"), "{strings:?}");
    assert_eq!(post(&rig.app, "/tokenize", r#"{"prompt": "", "add_special_tokens": false, "return_token_strs": true}"#).await.1["token_strs"], json!([]));

    // The body of a chat request as it is: whatever decides its prompt counts, everything else does not.
    let user = r#""messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]"#;
    let tools = r#""tools": [{"type": "function", "function": {"name": "f"}}]"#;
    let prefix = r#""messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "It"}], "continue_final_message": true"#;
    for fields in [
        user.to_owned(),
        format!(r#"{user}, {tools}, "tool_choice": "required", "max_tokens": 3, "temperature": 0.5, "stream": true, "n": 2"#),
        format!(r#"{user}, {tools}, "tool_choice": "none", "reasoning_effort": "low", "add_generation_prompt": true, "add_special_tokens": false"#),
        prefix.to_owned(),
    ] {
        let body = format!(r#"{{"model": "spark", {fields}}}"#);
        let (status, v) = post(&rig.app, "/tokenize", &body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        call(&rig.app, chat(&body)).await;
        assert_eq!(v["tokens"], json!(rig.source.last().prompt), "{body}");
    }

    // More than the model can read is counted all the same: that is what one asks for.
    let long = "x".repeat(60_000);
    let (status, v) = post(&rig.app, "/tokenize", &json!({"prompt": long}).to_string()).await;
    assert_eq!((status, v["count"].as_u64()), (StatusCode::OK, Some(rig.tok_text(&long).len() as u64 + 1)));
    let (status, v) = post(&rig.app, "/tokenize", &json!({"messages": [{"role": "user", "content": long}]}).to_string()).await;
    assert!(status == StatusCode::OK && v["count"].as_u64() > Some(1024), "{v}");
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"rejected\"} 0\n"), "it is no request to the engine: {m}");
}

#[tokio::test]
async fn detokenize_is_the_way_back() {
    let rig = scripted(server_config());
    for text in ["The quick brown fox", "caf\u{e9} 😀\n\n  \u{1}\"", "", "</s>[INST]"] {
        let (_, v) = post(&rig.app, "/tokenize", &json!({"prompt": text, "add_special_tokens": false}).to_string()).await;
        let (status, back) = post(&rig.app, "/detokenize", &json!({"model": "spark", "tokens": v["tokens"]}).to_string()).await;
        assert_eq!((status, back), (StatusCode::OK, json!({"prompt": text})));
    }
    // Control tokens by name; the bytes of a broken character are one replacement character, where they are.
    let ids = [vec![rig.tok_id("<s>"), rig.tok_id("[INST]"), rig.byte(0xC3)], rig.ids(&["</s>", "a"])].concat();
    assert_eq!(post(&rig.app, "/detokenize", &json!({"tokens": ids}).to_string()).await.1["prompt"], "<s>[INST]\u{fffd}</s>a");
}

#[tokio::test]
async fn tokenize_errors_name_their_field() {
    let strict = scripted(ServerConfig { strict_requests: true, ..server_config() });
    let vocab = strict.engine.info().vocab_size;
    let messages = r#""messages": [{"role": "user", "content": "hi"}]"#;
    let bad: [(&str, String, u16, &str, Option<&str>); 19] = [
        ("/tokenize", "{".into(), 400, "invalid_json", None),
        ("/tokenize", "{}".into(), 400, "invalid_value", Some("prompt")),
        ("/tokenize", r#"{"prompt": ["a"]}"#.into(), 400, "invalid_value", Some("prompt")),
        ("/tokenize", format!(r#"{{"prompt": "a", {messages}}}"#), 400, "invalid_value", Some("prompt")),
        ("/tokenize", r#"{"prompt": "a", "model": "gpt-4"}"#.into(), 404, "model_not_found", Some("model")),
        ("/tokenize", r#"{"prompt": "a", "add_special_tokens": "yes"}"#.into(), 400, "invalid_value", Some("add_special_tokens")),
        ("/tokenize", r#"{"prompt": "a", "return_token_strs": 1}"#.into(), 400, "invalid_value", Some("return_token_strs")),
        ("/tokenize", r#"{"prompt": "a", "colour": 1}"#.into(), 400, "unsupported_parameter", Some("colour")),
        ("/tokenize", r#"{"messages": []}"#.into(), 400, "invalid_value", Some("messages")),
        ("/tokenize", format!(r#"{{{messages}, "tool_choice": "required"}}"#), 400, "invalid_value", Some("tool_choice")),
        // What a chat is refused for has no prompt: a model would be told of the format in it.
        ("/tokenize", format!(r#"{{{messages}, "response_format": {{"type": "json_schema"}}}}"#), 400, "invalid_value", Some("response_format")),
        ("/tokenize", format!(r#"{{{messages}, "response_format": "text"}}"#), 400, "invalid_value", Some("response_format")),
        ("/tokenize", format!(r#"{{{messages}, "add_special_tokens": true}}"#), 400, "unsupported_parameter", Some("add_special_tokens")),
        ("/tokenize", format!(r#"{{{messages}, "add_generation_prompt": false}}"#), 400, "unsupported_parameter", Some("add_generation_prompt")),
        ("/detokenize", "{}".into(), 400, "invalid_value", Some("tokens")),
        ("/detokenize", r#"{"tokens": "1, 2"}"#.into(), 400, "invalid_value", Some("tokens")),
        ("/detokenize", format!(r#"{{"tokens": [1, {vocab}]}}"#), 400, "invalid_value", Some("tokens")),
        ("/detokenize", r#"{"tokens": [-1]}"#.into(), 400, "invalid_value", Some("tokens")),
        ("/detokenize", r#"{"tokens": [1], "prompt": "a"}"#.into(), 400, "unsupported_parameter", Some("prompt")),
    ];
    for (path, body, status, code, param) in bad {
        let (got, v) = post(&strict.app, path, &body).await;
        assert_eq!((got.as_u16(), error_code(&v).as_str(), v["error"]["param"].as_str()), (status, code, param), "{path} {body}");
    }
    // Behind the key like the rest of the API, and only to be posted to.
    let app = app(Some("s3cret"));
    for path in ["/tokenize", "/detokenize"] {
        assert_eq!(post(&app, path, r#"{"prompt": "a", "tokens": [1]}"#).await.0, StatusCode::UNAUTHORIZED, "{path}");
        let (status, _, body) = call(&strict.app, get(path)).await;
        assert_eq!((status, code(&body).as_str()), (StatusCode::METHOD_NOT_ALLOWED, "method_not_supported"), "{path}");
    }
}

/// A model with a chat format of its own: its renderer, and its idea of how a text begins.
#[tokio::test]
async fn tokenize_follows_the_format_of_the_model() {
    for (grammar, first) in [(Grammar::Qwen4, vec![]), (Grammar::MuseGlimmer, vec!["<|begin_of_text|>"])] {
        let rig = native(grammar, server_config());
        let (_, v) = post(&rig.app, "/tokenize", r#"{"prompt": "hi", "return_token_strs": true}"#).await;
        assert_eq!(v["token_strs"], json!([&first[..], &["h", "i"]].concat()), "{grammar:?}");
        let body = r#"{"model": "spark", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "low", "chat_template_kwargs": {}}"#;
        let (_, v) = post(&rig.app, "/tokenize", body).await;
        call(&rig.app, chat(body)).await;
        assert_eq!(v["tokens"], json!(rig.source.last().prompt), "{grammar:?}");
        let (_, back) = post(&rig.app, "/detokenize", &json!({"tokens": v["tokens"]}).to_string()).await;
        assert_eq!(back["prompt"], json!(rig.show(&rig.source.last().prompt)), "control tokens have their names");
    }
}

/// §6.8, series by series: what this build exposes, with its type. The series a CPU-only build
/// cannot produce are listed in docs/M3_SERVER_NOTES.md and must stay absent rather than be
/// reported as zeros.
#[tokio::test]
async fn metrics_expose_the_series_of_the_contract() {
    let rig = real(server_config(), EngineOptions::default());
    // Some traffic, so that every series has a sample to show.
    let request =
        format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "{}"}}], "max_tokens": 8, "temperature": 0, "stream": true}}"#, long_text());
    rig.stream(&request).await;
    rig.stream(&request).await;
    idle(&rig).await;
    let body = rig.metrics().await;
    let present = [
        ("build_info", "gauge"),
        ("engine_state", "gauge"),
        ("state_bytes", "gauge"),
        ("slots_leased", "gauge"),
        ("unified_memory_bytes", "gauge"),
        ("process_memory_bytes", "gauge"),
        ("memory_refused_total", "counter"),
        ("memory_promised_bytes", "gauge"),
        ("memory_reserve_bytes", "gauge"),
        ("self_checks_total", "counter"),
        ("self_check_prompts", "gauge"),
        ("self_check_last_pass_timestamp_seconds", "gauge"),
        ("self_check_seconds", "gauge"),
        ("checkpoints", "gauge"),
        ("requests_total", "counter"),
        ("streams_stalled_total", "counter"),
        ("queue_depth", "gauge"),
        ("active_requests", "gauge"),
        ("max_concurrency", "gauge"),
        ("batch_size", "histogram"),
        ("queue_wait_seconds", "histogram"),
        ("restore_seconds", "histogram"),
        ("prefill_chunk_seconds", "histogram"),
        ("prefill_seconds", "histogram"),
        ("requests_by_mode_total", "counter"),
        ("telemetry_enabled", "gauge"),
        ("telemetry_spans_total", "counter"),
        ("telemetry_records_dropped_total", "counter"),
        ("http_connections_total", "counter"),
        ("http_connections_nodelay_total", "counter"),
        ("prompt_tokens_total", "counter"),
        ("prompt_tokens_cached_total", "counter"),
        ("generation_tokens_total", "counter"),
        ("ttft_seconds", "histogram"),
        ("itl_seconds", "histogram"),
        ("tpot_seconds", "histogram"),
        ("sse_event_gap_seconds", "histogram"),
        ("request_seconds", "histogram"),
        ("decode_step_seconds", "histogram"),
        ("batch_step_seconds", "histogram"),
        ("decode_tokens_per_second", "gauge"),
        ("prefill_tokens_per_second", "gauge"),
        ("mtp_drafted_total", "counter"),
        ("mtp_accepted_total", "counter"),
        ("mean_accepted_tokens", "gauge"),
        ("head_rescore_candidates_total", "counter"),
        ("sampler_steps_total", "counter"),
        ("constraint_redrawn_total", "counter"),
        ("constraint_masks_total", "counter"),
        ("constraint_mask_seconds_total", "counter"),
        ("head_steps_total", "counter"),
        ("head_screen_fallback_total", "counter"),
        ("head_audits_total", "counter"),
        ("head_audit_disagreements_total", "counter"),
        ("prefix_cache_lookups_total", "counter"),
        ("prefix_cache_hit_ratio", "gauge"),
        ("prefix_cache_token_hit_ratio", "gauge"),
        ("prefix_cache_restored_tokens_total", "counter"),
        ("prefix_cache_recomputed_tokens_total", "counter"),
        ("tool_call_invalid_json_total", "counter"),
        ("device_errors_total", "counter"),
        ("numeric_faults_total", "counter"),
        ("kv_out_of_memory_total", "counter"),
        ("kv_on_demand_reserved_bytes", "gauge"),
        ("kv_on_demand_mapped_bytes", "gauge"),
        ("step_graphs", "gauge"),
        ("step_graph_host_bytes", "gauge"),
        ("kv_pool_pages", "gauge"),
        ("kv_pool_pages_free", "gauge"),
        ("kv_pool_pages_used", "gauge"),
        ("kv_pool_pages_used_peak", "gauge"),
        ("kv_pool_pages_reserved", "gauge"),
        ("kv_pool_pages_shared", "gauge"),
        ("kv_pool_pages_idle", "gauge"),
        ("kv_pool_published", "gauge"),
        ("kv_pool_evictions_total", "counter"),
        ("kv_pool_page_copies_total", "counter"),
        ("kv_pool_waits_total", "counter"),
        ("kv_pool_ended_total", "counter"),
        ("decode_tokens_total", "counter"),
        ("prefill_rows_total", "counter"),
        ("router_routes_total", "counter"),
        ("router_rows_total", "counter"),
        ("panics_total", "counter"),
    ];
    for (name, kind) in present {
        assert!(body.contains(&format!("# TYPE sparkplug_{name} {kind}\n")), "missing {name} ({kind}) in\n{body}");
        assert_eq!(body.matches(&format!("# TYPE sparkplug_{name} ")).count(), 1, "{name} is declared once");
        assert!(body.contains(&format!("# HELP sparkplug_{name} ")), "{name} has no HELP");
    }
    // Set by the binary that embeds the server (the cold-start timeline and the weight bytes of
    // `sparkplug serve`): not faked here.
    for name in ["cold_start_seconds", "weights_bytes"] {
        assert!(!body.contains(&format!("sparkplug_{name}")), "{name} appeared: move it to the list above");
    }
    assert!(!body.contains("sparkplug_memory_plan_bytes"), "the plan is made by `sparkplug serve` too");
    // Labels of the contract.
    for line in [
        "sparkplug_engine_state{state=\"ready\"} 1\n",
        "sparkplug_engine_state{state=\"failed\"} 0\n",
        "sparkplug_requests_total{outcome=\"stop\"} ",
        "sparkplug_requests_total{outcome=\"length\"} ",
        "sparkplug_requests_total{outcome=\"tool_calls\"} 0\n",
        "sparkplug_requests_total{outcome=\"cancelled\"} 0\n",
        "sparkplug_requests_total{outcome=\"rejected\"} 0\n",
        "sparkplug_requests_total{outcome=\"failed\"} 0\n",
        "sparkplug_checkpoints{kind=\"tail\"} ",
        "sparkplug_checkpoints{kind=\"turn\"} ",
        "sparkplug_checkpoints{kind=\"anchor\"} ",
        "sparkplug_state_bytes{kind=\"kv_used\"} ",
        "sparkplug_state_bytes{kind=\"checkpoints\"} ",
        // Gate G-S1: the growth of committed memory, of the machine and of the process.
        "sparkplug_unified_memory_bytes{kind=\"anonymous\"} ",
        "sparkplug_unified_memory_bytes{kind=\"committed\"} ",
        "sparkplug_process_memory_bytes{kind=\"committed\"} ",
        "sparkplug_process_memory_bytes{kind=\"anonymous\"} ",
        "sparkplug_self_checks_total{result=\"passed\"} 0\n",
        "sparkplug_self_checks_total{result=\"wrong\"} 0\n",
        "sparkplug_self_check_prompts 0\n",
        "sparkplug_kv_pool_pages 0\n",
        "sparkplug_sampler_steps_total{site=\"graph\"} ",
        "sparkplug_sampler_steps_total{site=\"host\"} ",
        "sparkplug_prefix_cache_lookups_total{result=\"miss\"} 1\n",
        "sparkplug_prefix_cache_lookups_total{result=\"repeat\"} 1\n",
        "sparkplug_ttft_seconds_bucket{cache=\"repeat\",le=\"0.234\"} ",
        "sparkplug_requests_by_mode_total{mode=\"lossless_k0\"} 2\n",
        "sparkplug_mtp_drafted_total{position=\"0\"} ",
        "sparkplug_telemetry_enabled 1\n",
        "sparkplug_queue_depth 0\n",
        "sparkplug_active_requests 0\n",
        "sparkplug_max_concurrency 2\n",
        "sparkplug_request_seconds_count 2\n",
        "sparkplug_itl_seconds_bucket{le=\"0.0005\"} ",
        "sparkplug_decode_step_seconds_bucket{le=\"0.0001\"} ",
        "sparkplug_device_errors_total 0\n",
        "sparkplug_numeric_faults_total 0\n",
        "sparkplug_decode_tokens_total 16\n",
        "sparkplug_panics_total{where=\"engine\"} 0\n",
        "sparkplug_panics_total{where=\"http\"} 0\n",
        "sparkplug_panics_total{where=\"background\"} 0\n",
    ] {
        assert!(body.contains(line), "missing {line:?} in\n{body}");
    }
    let build = body.lines().find(|l| l.starts_with("sparkplug_build_info{")).unwrap();
    for label in ["version=\"", "git_sha=\"", "arch=\"tiny_fixture\"", "recipe=\"w25-int4-mxfp8\"", "artifact_uuid=\"3f9a1c2e77aa4b1c\""] {
        assert!(build.contains(label), "{build}");
    }
    assert!(build.ends_with(" 1"), "{build}");
    // Format 0.0.4: every sample is `sparkplug_<name>[{labels}] <value>`, and its value is a number.
    for line in body.lines().filter(|l| !l.starts_with('#')) {
        let (name, value) = line.rsplit_once(' ').unwrap_or_else(|| panic!("{line}"));
        assert!(name.starts_with("sparkplug_"), "{line}");
        assert!(value.parse::<f64>().is_ok(), "{line}");
    }
}

/// What a request says about keeping its state reaches the engine from each endpoint, and is no matter of
/// `--strict-requests`.
#[tokio::test]
async fn every_endpoint_passes_on_what_is_worth_keeping() {
    let rig = scripted(ServerConfig { strict_requests: true, ..server_config() });
    let prompts = [
        ("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "hi"}]})),
        ("/v1/completions", json!({"prompt": "hi"})),
        ("/v1/responses", json!({"input": "hi"})),
    ];
    let hour = Some(Duration::from_secs(3_600));
    for (path, prompt) in prompts {
        for (said, want) in [
            (json!({}), CacheRetention::default()),
            (json!({"prompt_cache_key": "a"}), CacheRetention { key: Some(CacheKey::of(b"a")), ..Default::default() }),
            (json!({"prompt_cache_retention": "1h"}), CacheRetention { ttl: hour, ..Default::default() }),
            (
                json!({"prompt_cache_key": "a", "x_cache_priority": "high", "x_cache_ttl_s": 3600}),
                CacheRetention { key: Some(CacheKey::of(b"a")), priority: CachePriority::High, ttl: hour },
            ),
        ] {
            let mut fields = prompt.clone();
            fields.as_object_mut().unwrap().extend(said.as_object().unwrap().clone());
            rig.answer(path, &body(fields)).await;
            assert_eq!(rig.source.last().retention, want, "{path} {said}");
        }
        for (name, value) in [("prompt_cache_retention", json!("soon")), ("x_cache_priority", json!("top")), ("x_cache_ttl_s", json!(-1))] {
            let mut fields = prompt.clone();
            fields[name] = value;
            let (status, _, param) = rig.refusal(path, &body(fields)).await;
            assert_eq!((status, param.as_deref()), (400, Some(name)), "{path}");
        }
    }
}

/// Two slots, a conversation that waits for a tool, and two sub-agents one after the other: only what the
/// conversation asked for decides whether its next turn finds its state. The answers are the same.
#[tokio::test]
async fn a_conversation_that_waits_keeps_its_slot_if_it_asks() {
    let mut answers = Vec::new();
    for (hint, kept) in [("", false), (r#", "prompt_cache_key": "main", "prompt_cache_retention": "1h""#, true)] {
        let rig = real(server_config(), EngineOptions::default());
        let ask = |text: &str, hint: &str| {
            format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "{text}"}}], "max_tokens": 6, "temperature": 0{hint}}}"#)
        };
        let cached = |v: &Value| v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
        let main = long_text();
        let first = rig.complete(&ask(&main, hint)).await;
        for sub in ["Read the first file. ", "Look at the other one. "] {
            assert_eq!(cached(&rig.complete(&ask(&sub.repeat(20), "")).await), 0);
        }
        let next = rig.complete(&ask(&format!("{main} And then?"), hint)).await;
        assert_eq!(cached(&next) > 0, kept, "{hint}: {}", next["usage"]);
        answers.push([first, next].map(|v| v["choices"][0]["message"].clone()));
    }
    assert_eq!(answers[0], answers[1]);
}

#[tokio::test]
async fn metrics_follow_the_tokens_and_the_prefix_cache() {
    let rig = real(server_config(), EngineOptions::default());
    let value = |body: &str, series: &str| -> f64 {
        let line = body.lines().find(|l| l.starts_with(series) && l[series.len()..].starts_with(' ')).unwrap_or_else(|| panic!("no {series} in\n{body}"));
        line[series.len() + 1..].parse().unwrap()
    };
    let text = long_text();
    let ask = |extra: &str| format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "{text}{extra}"}}], "max_tokens": 6, "temperature": 0}}"#);
    let first = rig.complete(&ask("")).await;
    let second = rig.complete(&ask(" And then?")).await;
    let usage = |v: &Value, path: &str| v["usage"][path].as_u64().unwrap();
    let cached = second["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert_eq!(first["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(cached, usage(&first, "prompt_tokens") - 1, "the second prompt continues the first one's text");
    let m = rig.metrics().await;
    let prompt = usage(&first, "prompt_tokens") + usage(&second, "prompt_tokens");
    assert_eq!(value(&m, "sparkplug_prompt_tokens_total") as u64, prompt);
    assert_eq!(value(&m, "sparkplug_prompt_tokens_cached_total") as u64, cached);
    assert_eq!(value(&m, "sparkplug_prefix_cache_restored_tokens_total") as u64, cached);
    assert_eq!(value(&m, "sparkplug_prefix_cache_recomputed_tokens_total") as u64, prompt - cached);
    assert_eq!(value(&m, "sparkplug_generation_tokens_total") as u64, usage(&first, "completion_tokens") + usage(&second, "completion_tokens"));
    assert_eq!(value(&m, "sparkplug_prefix_cache_lookups_total{result=\"continuation\"}"), 1.0);
    assert!(value(&m, "sparkplug_prefill_tokens_per_second") > 0.0);
    let kinds: f64 = ["tail", "turn", "anchor"].iter().map(|k| value(&m, &format!("sparkplug_checkpoints{{kind=\"{k}\"}}"))).sum();
    assert!(kinds >= 1.0, "the conversation left checkpoints behind");
}

/// The runtime profile of the engine (ADR-011) is part of what the server says about the model.
#[tokio::test]
async fn models_and_metrics_report_the_runtime_profile() {
    let app = app(None);
    let (s, _, body) = call(&app, get("/v1/models")).await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_str(&body).unwrap();
    let data = v["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    for m in data {
        assert_eq!(m["x_sparkplug"]["runtime_profile"], "moe", "auto follows the artifact: the fixture holds routed experts");
        assert_eq!(m["x_sparkplug"]["runtime_profile_requested"], "auto");
    }
    let (_, _, metrics) = call(&app, get("/metrics")).await;
    for needle in [
        "# TYPE sparkplug_runtime_profile gauge\n",
        "sparkplug_runtime_profile{runtime_profile=\"moe\",requested=\"auto\"} 1\n",
        "sparkplug_runtime_profile{runtime_profile=\"dense\",requested=\"auto\"} 0\n",
    ] {
        assert!(metrics.contains(needle), "missing {needle:?} in\n{metrics}");
    }
}

#[test]
fn tcp_nodelay_is_on_by_default() {
    assert!(ServerConfig::default().tcp_nodelay);
}

/// Every accepted socket gets TCP_NODELAY (SSE token events must not wait for Nagle's algorithm).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn accepted_sockets_get_tcp_nodelay() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let (engine, tok, _) = engine(EngineOptions::default());
    let state = AppState::new(engine, Arc::new(tok), ServerConfig::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(sparkplug_server::serve(listener, state, async move {
        let _ = rx.await;
    }));
    let mut last = String::new();
    for _ in 0..2 {
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        s.write_all(format!("GET /metrics HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes()).await.unwrap();
        last.clear();
        s.read_to_string(&mut last).await.unwrap();
    }
    let _ = tx.send(());
    tokio::time::timeout(STUCK, server).await.expect("the server does not end").unwrap().unwrap();
    assert!(last.contains("sparkplug_http_connections_total 2\n"), "{last}");
    assert!(last.contains("sparkplug_http_connections_nodelay_total 2\n"), "{last}");
}

/// What the program around the server serves beside the API is served like the API, but for the key.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn extra_routes_get_what_every_route_has() {
    use axum::extract::State;
    use axum::routing::{get as on_get, post as on_post};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    async fn bug() -> &'static str {
        panic!("a secret")
    }
    let extra = axum::Router::new()
        .route("/extra", on_get(|State(s): State<AppState>| async move { s.config().max_body_bytes.to_string() }))
        .route("/extra/size", on_post(|body: String| async move { body.len().to_string() }))
        .route("/extra/bug", on_get(bug))
        .fallback(|| async { "a fallback of its own" });
    let rig = real(ServerConfig { api_key: Some("s3cret".into()), max_body_bytes: 64, ..server_config() }, EngineOptions::default());
    let app = router_with(rig.state.clone(), extra.clone());
    let post = |body: usize| Request::post("/extra/size").body(Body::from("x".repeat(body))).unwrap();

    let (status, headers, body) = call(&app, get("/extra")).await;
    assert_eq!((status, body.as_str()), (StatusCode::OK, "64"), "no key is asked for");
    assert!(headers.iter().all(|(name, _)| name != "connection"), "{headers:?}");
    assert_eq!(call(&app, post(64)).await.2, "64");
    assert_eq!(call(&app, post(65)).await.0, StatusCode::PAYLOAD_TOO_LARGE);
    let (status, _, body) = call(&app, get("/extra/bug")).await;
    assert_eq!((status, code(&body).as_str(), body.contains("secret")), (StatusCode::INTERNAL_SERVER_ERROR, "internal_error", false), "{body}");
    // The server's own are as they were.
    let (status, _, body) = call(&app, get("/nowhere")).await;
    assert_eq!((status, code(&body).as_str()), (StatusCode::NOT_FOUND, "not_found"), "{body}");
    assert_eq!(call(&app, get("/v1/models")).await.0, StatusCode::UNAUTHORIZED);

    // Over a connection, and once the server is on its way out.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(serve_with(listener, rig.state.clone(), extra, async move {
        let _ = stopped.await;
    }));
    let engine = rig.engine.clone();
    tokio::task::spawn_blocking(move || engine.drain(Duration::ZERO)).await.unwrap().unwrap();
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    s.write_all(format!("GET /extra HTTP/1.1\r\nHost: {addr}\r\n\r\n").as_bytes()).await.unwrap();
    let mut answer = String::new();
    tokio::time::timeout(STUCK, s.read_to_string(&mut answer)).await.expect("the connection ends with the answer").unwrap();
    assert!(answer.starts_with("HTTP/1.1 200 ") && answer.contains("\r\nconnection: close\r\n") && answer.ends_with("\r\n\r\n64"), "{answer}");
    let _ = stop.send(());
    tokio::time::timeout(STUCK, server).await.expect("the server does not end").unwrap().unwrap();
}

#[tokio::test]
async fn the_text_of_metrics_can_be_had_without_a_request() {
    let rig = real(server_config(), EngineOptions::default());
    let (_, _, page) = call(&rig.app, get("/metrics")).await;
    let names = |text: &str| text.lines().map(|l| l.rsplit_once(' ').unwrap().0.to_owned()).collect::<Vec<_>>();
    assert!(names(&page).len() > 100, "{page}");
    assert_eq!(names(&metrics::render(&rig.state)), names(&page));
}

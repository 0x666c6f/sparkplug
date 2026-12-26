//! P2-10: large request bodies. Reading one is a second's work at the size limit: it must not hold up
//! the runtime that serves everybody else, nor be done for a prompt that cannot fit. And before that it
//! takes memory, of which there is so much for all of them together (`src/inbox.rs`).
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;
use std::time::Duration;

use axum::http::StatusCode;
use common::*;
use serde_json::json;
use sparkplug_core::ids::TokenId;
use sparkplug_core::{StreamDecoder, Tokenizer};
use sparkplug_format::Tekken;
use sparkplug_server::prompt::Conversation;
use sparkplug_server::template::ChatRequest;
use sparkplug_server::{router, AppState, Outcome, ServerConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::{sleep, timeout, Instant};

/// The rig's tokenizer, which notes the long texts it is given, and on which threads, and can be made
/// to take its time over them.
struct Watched {
    inner: Tekken,
    seen: Mutex<Vec<(usize, ThreadId)>>,
    reading: AtomicUsize,
    held: Mutex<Option<&'static str>>,
    go: Condvar,
}

/// Texts from this length on are noted. The prompts here have none in between.
const LONG: usize = 1_000;

impl Watched {
    fn hold(&self, held: bool) {
        self.hold_prefix(held.then_some(""));
    }

    fn hold_prefix(&self, prefix: Option<&'static str>) {
        *self.held.lock().unwrap() = prefix;
        self.go.notify_all();
    }

    fn reading(&self) -> usize {
        self.reading.load(Ordering::SeqCst)
    }

    fn seen(&self) -> Vec<(usize, ThreadId)> {
        std::mem::take(&mut self.seen.lock().unwrap())
    }
}

impl Tokenizer for Watched {
    fn independent_segments(&self) -> bool {
        self.inner.independent_segments()
    }

    fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
        if text.len() >= LONG {
            self.seen.lock().unwrap().push((text.len(), std::thread::current().id()));
            self.reading.fetch_add(1, Ordering::SeqCst);
            let held = self.go.wait_while(self.held.lock().unwrap(), |prefix| prefix.is_some_and(|p| text.starts_with(p))).unwrap();
            drop(held);
            self.reading.fetch_sub(1, Ordering::SeqCst);
        }
        self.inner.encode(text, out)
    }
    fn special(&self, name: &str) -> Option<TokenId> {
        self.inner.special(name)
    }
    fn decode_stream(&self) -> Box<dyn StreamDecoder> {
        self.inner.decode_stream()
    }
    fn is_special(&self, id: TokenId) -> bool {
        self.inner.is_special(id)
    }
    fn vocab_size(&self) -> u32 {
        self.inner.vocab_size()
    }
    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        self.inner.token_bytes(id)
    }
}

fn watching(tok: &Tekken) -> Arc<Watched> {
    Arc::new(Watched { inner: tok.clone(), seen: Mutex::default(), reading: AtomicUsize::new(0), held: Mutex::new(None), go: Condvar::new() })
}

/// A scripted server with `max_context` tokens over a watched tokenizer.
fn watched(max_context: u32) -> (Rig, Arc<Watched>) {
    watched_with(server_config(), max_context)
}

fn watched_with(cfg: ServerConfig, max_context: u32) -> (Rig, Arc<Watched>) {
    watch_rig(scripted_over(cfg.clone(), EngineOptions { max_context, ..Default::default() }), cfg)
}

fn watch_rig(mut rig: Rig, cfg: ServerConfig) -> (Rig, Arc<Watched>) {
    let tok = watching(&rig.tok);
    rig.state = AppState::with_source(rig.engine.clone(), rig.source.clone(), tok.clone(), cfg);
    rig.app = router(rig.state.clone());
    (rig, tok)
}

fn ask(text: &str) -> String {
    json!({"model": "spark", "messages": [{"role": "user", "content": text}]}).to_string()
}

/// A body of more than 20 KiB around a prompt that fits the fixture's 4,096 tokens.
fn ask_at_length(text: &str) -> String {
    json!({"model": "spark", "messages": [{"role": "user", "content": text}], "user": "x".repeat(20 << 10)}).to_string()
}

/// A body of so many bytes around a prompt that fits, and is noted.
fn ask_of(len: usize) -> String {
    let of = |fill: usize| json!({"model": "spark", "messages": [{"role": "user", "content": "a b ".repeat(LONG / 2)}], "user": "x".repeat(fill)}).to_string();
    of(len - of(0).len())
}

/// Lets go of the held readers when a test ends early: the runtime waits for them.
struct Release(Arc<Watched>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.hold(false);
    }
}

// The runtime of these tests has one thread, the test's own.
#[tokio::test]
async fn a_large_body_is_read_away_from_the_runtime() {
    let (rig, tok) = watched(4096);
    let here = std::thread::current().id();
    // A short one is not worth the detour.
    let (status, _) = rig.post(&ask(&"a ".repeat(LONG))).await;
    assert_eq!((status, tok.seen()), (StatusCode::OK, vec![(2 * LONG, here)]));
    let text = "a b ".repeat(LONG / 2);
    let (status, _) = rig.post(&ask_at_length(&text)).await;
    let seen = tok.seen();
    assert_eq!((status, seen.len(), seen[0].0), (StatusCode::OK, 1, text.len()));
    assert_ne!(seen[0].1, here, "tokenised by the runtime's only worker");
    assert_eq!(rig.source.last().prompt, rig.ids(&["<s>", "[INST]", &text, "[/INST]"]), "the same prompt either way");
    // What it says about a bad request does not depend on who read it.
    let fill = "x".repeat(20 << 10);
    for (body, code) in [
        (format!(r#"{{"model": "spark", "messages": [], "user": "{fill}"}}"#), "invalid_value"),
        (format!(r#"{{"model": "other", "messages": [], "user": "{fill}"}}"#), "model_not_found"),
        (format!(r#"{{"model": "spark", "user": "{fill}"#), "invalid_json"),
    ] {
        assert_eq!(error_code(&rig.post(&body).await.1), code);
    }
}

fn balanced_text() -> (String, String) {
    ("Hello world! café ".repeat(3600), "The quick brown fox. 東京 ".repeat(2600))
}

fn balanced_chat(system: &str, user: &str) -> String {
    body(json!({"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}))
}

fn two_text_threads(tok: &Watched, system: &str, user: &str) -> (ThreadId, ThreadId) {
    let mut seen = tok.seen();
    seen.sort_unstable_by_key(|&(len, _)| len);
    assert_eq!(seen.iter().map(|&(len, _)| len).collect::<Vec<_>>(), [system.len(), user.len()]);
    (seen[0].1, seen[1].1)
}

#[tokio::test]
async fn parallel_encode_keeps_the_same_cpu_prompts_through_the_wire() {
    use sparkplug_format::fixture;

    // Give the tiny reference artifact a window big enough for either encoding even if each
    // byte takes one token. The scripted source handles every generation, with no prefill.
    const CONTEXT: u32 = 1 << 18;
    let mut params: serde_json::Value = serde_json::from_str(&fixture::params_json()).unwrap();
    params["max_position_embeddings"] = json!(CONTEXT);
    let bytes = fixture::wide::artifact(&params, sparkplug_core::RecipeId::MXFP4, 7).unwrap();
    let (engine, tokenizer, gate) = engine_from_artifact(&bytes, EngineOptions { max_context: CONTEXT, slots: 1, max_concurrency: 1, ..Default::default() });
    assert_eq!(engine.info().max_context, CONTEXT);
    let cfg = ServerConfig { parallel_encode: true, ..server_config() };
    let (rig, tok) = watch_rig(with_script(cfg.clone(), engine, tokenizer, gate, &fixture::SPECIALS), cfg);
    let (system, user) = balanced_text();
    let chat = balanced_chat(&system, &user);
    let mut conversation = Conversation::Mistral { request: ChatRequest::single_turn(Some(&system), &user), effort: None };
    let serial = rig.state.renderer().render(tok.as_ref(), &mut conversation, u32::MAX).unwrap().tokens;
    let here = std::thread::current().id();
    assert_eq!(two_text_threads(&tok, &system, &user), (here, here), "a direct render has no reader scope");

    let _release = Release(tok.clone());
    tok.hold(true);
    let tokenized = {
        let app = rig.app.clone();
        let chat = chat.clone();
        tokio::spawn(async move { call(&app, to("/tokenize", &chat)).await })
    };
    until("both parts of the same request are inside the tokenizer", || tok.reading() == 2).await;
    let (first, second) = two_text_threads(&tok, &system, &user);
    assert_ne!(first, second);
    assert_ne!(first, here);
    assert_ne!(second, here);

    // The helper spends one permit. The reservation used to verify idleness leaves room for
    // exactly two other blocking readers once the helper has started.
    let other: Vec<_> = (0..2)
        .map(|_| {
            let app = rig.app.clone();
            let body = ask_at_length(&"a b ".repeat(LONG / 2));
            tokio::spawn(async move { call(&app, to("/tokenize", &body)).await.0 })
        })
        .collect();
    until("two other readers fit while the split prompt is held", || tok.reading() == 4).await;
    assert_eq!(tok.seen().len(), 2);
    tok.hold(false);
    for reader in other {
        assert_eq!(reader.await.unwrap(), StatusCode::OK);
    }
    let (status, _, text) = tokenized.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{text}");
    let tokenized: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert!(tokenized["tokens"] == json!(&serial), "tokenize changed the token IDs");
    assert_eq!(tokenized["count"], json!(serial.len()));
    assert!(rig.source.requests.lock().unwrap().is_empty());

    let messages = body(json!({"system": system, "messages": [{"role": "user", "content": user}], "max_tokens": 1}));
    let responses = body(json!({"instructions": system, "input": user}));
    for (path, body) in [(CHAT, &chat), ("/v1/responses", &responses), ("/v1/messages", &messages), ("/v1/messages/count_tokens", &messages)] {
        let mut request = to(path, body);
        if path.starts_with("/v1/messages") {
            request.headers_mut().insert("anthropic-version", axum::http::HeaderValue::from_static("2023-06-01"));
        }
        let (status, _, text) = call(&rig.app, request).await;
        assert_eq!(status, StatusCode::OK, "{path}: {text}");
        let (first, second) = two_text_threads(&tok, &system, &user);
        assert_ne!(first, second, "{path} should enter the parallel renderer");
        if path == "/v1/messages/count_tokens" {
            let count: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert_eq!(count["input_tokens"], json!(serial.len()));
        } else {
            assert!(rig.source.last().prompt == serial, "{path} changed the token IDs");
        }
    }
    assert_eq!(rig.source.requests.lock().unwrap().len(), 3, "the two count-only endpoints submit no generation");

    let off = router(AppState::with_source(rig.engine.clone(), rig.source.clone(), tok.clone(), server_config()));
    let (status, _, text) = call(&off, to("/tokenize", &chat)).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let (first, second) = two_text_threads(&tok, &system, &user);
    assert_eq!(first, second, "the default is serial even for an eligible body");
    let tokenized: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert!(tokenized["tokens"] == json!(&serial), "turning off parallel encoding changed the token IDs");
}

#[tokio::test]
async fn parallel_encode_falls_back_while_another_reader_is_admitted() {
    let cfg = ServerConfig { parallel_encode: true, ..server_config() };
    let (rig, tok) = watched_with(cfg, 4096);
    let _release = Release(tok.clone());
    tok.hold_prefix(Some("blocked "));
    let first = {
        let app = rig.app.clone();
        let body = ask_at_length(&"blocked ".repeat(LONG / 4));
        tokio::spawn(async move { call(&app, to("/tokenize", &body)).await.0 })
    };
    until("the first reader holds its permit", || tok.reading() == 1).await;
    let blocked = tok.seen();
    assert_eq!(blocked.len(), 1);
    let (system, user) = balanced_text();
    let (status, _, text) = call(&rig.app, to("/tokenize", &balanced_chat(&system, &user))).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let (head, tail) = two_text_threads(&tok, &system, &user);
    assert_eq!(head, tail, "the second reader must tokenize both parts itself");
    assert_ne!(head, blocked[0].1);
    assert_eq!(tok.reading(), 1, "the first reader stayed admitted");
    tok.hold(false);
    assert_eq!(first.await.unwrap(), StatusCode::OK);

    // In a fresh read the helper does start. Cancelling its caller cannot stop either blocked
    // encoding call, and releasing the barrier lets both leave.
    tok.hold(true);
    let split = {
        let app = rig.app.clone();
        let body = balanced_chat(&system, &user);
        tokio::spawn(async move { call(&app, to("/tokenize", &body)).await })
    };
    until("the idle reader and its helper are blocked", || tok.reading() == 2).await;
    split.abort();
    assert!(split.await.unwrap_err().is_cancelled());
    assert_eq!(tok.reading(), 2);
    tok.hold(false);
    until("both parts of the cancelled request left the barrier", || tok.reading() == 0).await;
}

#[tokio::test]
async fn a_prompt_that_cannot_fit_is_refused_without_tokenising_it() {
    let (rig, tok) = watched(1024);
    let longest = (0..rig.tok.vocab_size()).map(|id| rig.tok.token_bytes(id).len()).max().unwrap();
    assert!(longest > 1);
    let message = |v: &serde_json::Value| v["error"]["message"].as_str().unwrap().to_owned();
    // <s>[INST] and [/INST]: three of the 1,023 tokens that fit.
    let most = 1020 * longest;
    for (text, at_least) in [("x".repeat(most + 1), 1024), ("x y ".repeat(1 << 20), (4usize << 20).div_ceil(longest) + 3)] {
        let (status, v) = rig.post(&ask(&text)).await;
        assert_eq!((status, error_code(&v).as_str()), (StatusCode::BAD_REQUEST, "context_length_exceeded"));
        assert_eq!(message(&v), format!("prompt is at least {at_least} tokens; the context limit is 1024"));
        assert_eq!(tok.seen(), vec![], "{} bytes were tokenised for nothing", text.len());
    }
    // One that might fit is counted, and the answer is exact.
    let text = "x y ".repeat(most / 4);
    let (status, v) = rig.post(&ask(&text)).await;
    assert_eq!((status, tok.seen().len()), (StatusCode::BAD_REQUEST, 1));
    assert_eq!(message(&v), format!("prompt is {} tokens; the context limit is 1024", rig.ids(&[&text]).len() + 3));
    assert!(rig.source.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_few_large_bodies_are_read_at_a_time_and_everybody_else_is_served_meanwhile() {
    let (rig, tok) = watched(4096);
    let _release = Release(tok.clone());
    tok.hold(true);
    let post = || {
        let (app, body) = (rig.app.clone(), ask_at_length(&"a b ".repeat(LONG / 2)));
        tokio::spawn(async move { call(&app, chat(&body)).await.0 })
    };
    let mut large: Vec<_> = (0..10).map(|_| post()).collect();
    let reads = |n: usize| {
        let tok = tok.clone();
        async move { until("so many bodies are being read", || tok.reading() == n).await }
    };
    reads(4).await;
    // The others wait their turn; a small request, a probe and a scrape do not.
    for _ in 0..20 {
        let (status, _) = rig.post(&ask("hi")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(call(&rig.app, get("/healthz")).await.0, StatusCode::OK);
        assert!(rig.metrics().await.contains("sparkplug_requests_total"));
        assert_eq!(tok.reading(), 4);
    }
    // Clients that leave while their body is read, or waits to be: neither gets a slot.
    let submitted = || rig.source.requests.lock().unwrap().len();
    let before = submitted();
    for gone in [large.remove(9), large.remove(0)] {
        gone.abort();
        assert!(gone.await.unwrap_err().is_cancelled());
    }
    tok.hold(false);
    for answer in large {
        assert_eq!(answer.await.unwrap(), StatusCode::OK);
    }
    reads(0).await;
    assert_eq!(submitted() - before, 8, "the ones whose clients stayed");
    // Nobody kept a turn that was given up.
    tok.hold(true);
    let large: Vec<_> = (0..4).map(|_| post()).collect();
    reads(4).await;
    tok.hold(false);
    for answer in large {
        assert_eq!(answer.await.unwrap(), StatusCode::OK);
    }
}

/// A client that leaves while its body is read is noticed, also if it has sent a line break after that,
/// with which hyper would not look any more. Nothing is generated for it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_leaves_while_its_body_is_read_gets_no_slot() {
    let (rig, tok) = watched(4096);
    let _release = Release(tok.clone());
    let (addr, stop, server) = serve_rig(&rig).await;
    let body = ask_at_length(&"a b ".repeat(LONG / 2));
    for path in [CHAT, "/tokenize"] {
        tok.hold(true);
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        s.write_all((request(addr, &body).replace(CHAT, path) + "\r\n").as_bytes()).await.unwrap();
        until("it is being read", || tok.reading() == 1).await;
        // It says that it has nothing more to say, which is how one leaves; this one waits for what becomes
        // of that.
        s.shutdown().await.unwrap();
        let mut answer = String::new();
        tokio::time::timeout(STUCK, s.read_to_string(&mut answer)).await.expect("nobody noticed").unwrap();
        assert!(answer.starts_with("HTTP/1.1 499 "), "{path}: {answer}");
        tok.hold(false);
        until("it is read", || tok.reading() == 0).await;
    }
    // The one that comes next is the first for the engine.
    assert_eq!(rig.post(&ask("hi")).await.0, StatusCode::OK);
    assert_eq!(rig.source.requests.lock().unwrap().len(), 1);
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// Reading a large body takes a while, and so does waiting for that. A request that will be refused is
/// not read first: not when the server drains by the time its turn has come, ...
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_drain_does_not_read_the_bodies_that_wait() {
    let (rig, tok) = watched(4096);
    let _release = Release(tok.clone());
    tok.hold(true);
    let post = || {
        let (app, body) = (rig.app.clone(), ask_at_length(&"a b ".repeat(LONG / 2)));
        tokio::spawn(async move { call(&app, chat(&body)).await })
    };
    let all: Vec<_> = (0..12).map(|_| post()).collect();
    until("four are being read", || tok.reading() == 4).await;
    let engine = rig.engine.clone();
    tokio::task::spawn_blocking(move || engine.drain(Duration::ZERO)).await.unwrap().unwrap();
    tok.hold(false);
    let mut refused = 0;
    for one in all {
        let (status, _, body) = one.await.unwrap();
        // The scripted engine takes those whose bodies were being read.
        if status != StatusCode::OK {
            assert_eq!((status, error_code(&serde_json::from_str(&body).unwrap()).as_str()), (StatusCode::SERVICE_UNAVAILABLE, "shutting_down"));
            refused += 1;
        }
    }
    assert_eq!((refused, tok.seen().len()), (8, 4));
    assert_eq!(rig.state.metrics().outcome(Outcome::Rejected), 8);
}

/// ... and not when the engine's queue is full. Unless a place is on its way back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_full_queue_is_told_before_the_body_is_read() {
    let mut rig =
        real(server_config(), EngineOptions { slots: 1, max_concurrency: 1, queue_capacity: 1, pause_on: Some(decode_start()), ..Default::default() });
    let tok = watching(&rig.tok);
    rig.state = AppState::new(rig.engine.clone(), tok.clone(), server_config());
    rig.app = router(rig.state.clone());
    let post = |body: String| {
        let app = rig.app.clone();
        tokio::spawn(async move { call(&app, chat(&body)).await.0 })
    };
    let first = post(ask("hi"));
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    let queued = post(ask("hi"));
    until("the queue is full", || rig.engine.stats().queued == 1).await;
    let large = ask_at_length(&"a b ".repeat(LONG / 2));
    assert_eq!(post(large.clone()).await.unwrap(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(tok.seen(), vec![], "tokenised for nothing");
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    let waits = post(large.clone());
    until("the prompt is tokenised", || !tok.seen().is_empty()).await;
    rig.gate.open();
    assert_eq!((queued.await.unwrap(), waits.await.unwrap()), (StatusCode::OK, StatusCode::OK));
    assert_eq!(rig.state.metrics().outcome(Outcome::Rejected), 1);
}

/// A prediction is a hint: one that is longer than any answer is cut, not refused, and what nobody
/// can use of it is not tokenised.
#[tokio::test]
async fn of_a_prediction_no_more_is_read_than_an_answer_can_have() {
    const CONTEXT: usize = 1024;
    let (rig, tok) = watched(CONTEXT as u32);
    let longest = (0..rig.tok.vocab_size()).map(|id| rig.tok.token_bytes(id).len()).max().unwrap();
    let predicted = async |text: &str| {
        let body = json!({"model": "spark", "messages": [{"role": "user", "content": "hi"}], "prediction": {"type": "content", "content": text}});
        assert_eq!(rig.post(&body.to_string()).await.0, StatusCode::OK);
        (rig.source.predictions.lock().unwrap().pop().unwrap(), tok.seen().into_iter().map(|(len, _)| len).collect::<Vec<_>>())
    };
    // Four megabytes, of which the tokenizer sees what 1,024 of the longest tokens can stand for; the
    // two-byte characters are not cut in half.
    for unit in ["x y ", "\u{e9}t\u{e9} "] {
        let text = unit.repeat(1 << 20);
        let (tokens, seen) = predicted(&text).await;
        assert_eq!(tokens, rig.tok_text(&text[..8 * CONTEXT])[..CONTEXT], "{unit:?}");
        assert!(seen.len() == 1 && (CONTEXT * longest - 1..=CONTEXT * longest).contains(&seen[0]), "{seen:?} bytes were tokenised, {longest} a token");
    }
    // One that fits is taken whole.
    let text = "x y ".repeat(LONG / 4);
    let (tokens, seen) = predicted(&text).await;
    assert_eq!((tokens, seen), (rig.tok_text(&text)[..CONTEXT.min(rig.tok_text(&text).len())].to_vec(), vec![text.len()]));
}

/// The largest body of the tests below. Those on their way in have room for four of them, beside the 16 KiB
/// that each has in any case.
const MOST: usize = 1 << 20;

/// Bodies that take all the room there is, for as long as the tokenizer is held: four are being read, the
/// fifth has what they left over. With `turn` there is a sixth, which got in without room; only one can.
async fn fill(rig: &Rig, tok: &Watched, turn: bool) -> Vec<tokio::task::JoinHandle<StatusCode>> {
    let mut all = vec![];
    for len in [MOST, MOST, MOST, MOST, 5 * (16 << 10), MOST].into_iter().take(5 + usize::from(turn)) {
        let app = rig.app.clone();
        let mut answer = Box::pin(async move { call(&app, chat(&ask_of(len))).await.0 });
        // The body is there at once: by the end of this it has what it needs.
        assert!(timeout(5 * MS, answer.as_mut()).await.is_err());
        all.push(tokio::spawn(answer));
    }
    until("four are being read", || tok.reading() == 4).await;
    all
}

/// The head of a request with a body of so many bytes, and of no other after it.
fn head(path: &str, len: usize) -> String {
    format!("POST {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {len}\r\n\r\n")
}

/// A client that can send little more than the server reads: its own kernel takes next to nothing of it.
async fn unbuffered(addr: std::net::SocketAddr) -> TcpStream {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.set_send_buffer_size(8 << 10).unwrap();
    socket.connect(addr).await.unwrap()
}

/// Reads an answer up to where the server closes the connection, in an orderly way or not.
async fn answer(s: &mut TcpStream) -> String {
    let (mut answer, mut buf) = (vec![], [0; 4096]);
    while let Ok(n @ 1..) = timeout(STUCK, s.read(&mut buf)).await.expect("the server went quiet") {
        answer.extend_from_slice(&buf[..n]);
    }
    String::from_utf8(answer).unwrap()
}

/// When the room is used up, nobody reads on what a client sends, so that it cannot send on. It is not
/// refused, nor given up for a silence that is not its own; and an ordinary request waits for nobody.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_body_without_room_waits_unread_and_an_ordinary_request_does_not() {
    unless_it_stood_still(three_that_wait_and_many_that_do_not).await;
}

async fn three_that_wait_and_many_that_do_not() {
    const PATIENCE: Duration = Duration::from_millis(300);
    let (rig, tok) = watched_with(ServerConfig { max_body_bytes: MOST, client_timeout: Some(PATIENCE), ..server_config() }, 4096);
    let _release = Release(tok.clone());
    let (addr, stop, server) = serve_rig(&rig).await;
    tok.hold(true);
    let others = fill(&rig, &tok, true).await;
    let sent = Arc::new(AtomicUsize::new(0));
    let clients: Vec<_> = (0..3)
        .map(|_| {
            let sent = sent.clone();
            tokio::spawn(async move {
                let mut s = unbuffered(addr).await;
                s.write_all(head(CHAT, MOST).as_bytes()).await.unwrap();
                for piece in ask_of(MOST).as_bytes().chunks(4 << 10) {
                    s.write_all(piece).await.unwrap();
                    sent.fetch_add(piece.len(), Ordering::SeqCst);
                }
                answer(&mut s).await
            })
        })
        .collect();
    // Much longer than a client may be silent.
    let since = Instant::now();
    let mut ordinary = 0;
    while since.elapsed() < 5 * PATIENCE {
        let mut s = send_chat(addr, &ask("hi")).await;
        s.write_all(b"GET /healthz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").await.unwrap();
        let answers = answer(&mut s).await;
        assert_eq!(answers.matches("HTTP/1.1 200 OK").count(), 2, "{answers}");
        ordinary += 1;
        // Thousands of connections a second would only try the kernel.
        sleep(5 * MS).await;
    }
    let sent = sent.load(Ordering::SeqCst);
    println!("{ordinary} ordinary requests answered; the three that wait could send {sent} of {} bytes", 3 * MOST);
    assert!(sent < 3 * MOST / 2, "somebody has read {sent} bytes, or the kernel takes that much");
    assert!(clients.iter().all(|client| !client.is_finished()));
    tok.hold(false);
    for client in clients {
        let answer = client.await.unwrap();
        assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
    }
    for other in others {
        assert_eq!(other.await.unwrap(), StatusCode::OK);
    }
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// hyper does not look at the socket of a client while nobody asks for its body. Somebody else does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_leaves_while_its_body_waits_for_room_is_noticed() {
    let (rig, tok) = watched_with(ServerConfig { max_body_bytes: MOST, ..server_config() }, 4096);
    let _release = Release(tok.clone());
    let (addr, stop, server) = serve_rig(&rig).await;
    tok.hold(true);
    let others = fill(&rig, &tok, true).await;
    for path in [CHAT, "/v1/completions", "/v1/responses", "/tokenize", "/detokenize"] {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(head(path, MOST).as_bytes()).await.unwrap();
        s.write_all(&ask_of(MOST).as_bytes()[..40 << 10]).await.unwrap();
        s.shutdown().await.unwrap();
        let answer = answer(&mut s).await;
        assert!(answer.starts_with("HTTP/1.1 499 "), "{path}: {answer}");
    }
    assert_eq!(tok.reading(), 4, "the room is still used up");
    tok.hold(false);
    for other in others {
        assert_eq!(other.await.unwrap(), StatusCode::OK);
    }
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// One that sends slowly has all the time it wants, unless it has got in without room: then the others wait
/// for it, and it has `client_timeout` for the rest.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_body_does_not_keep_the_others_out() {
    unless_it_stood_still(a_slow_one_and_the_next).await;
}

async fn a_slow_one_and_the_next() {
    const PATIENCE: Duration = Duration::from_millis(500);
    let (rig, tok) = watched_with(ServerConfig { max_body_bytes: MOST, client_timeout: Some(PATIENCE), ..server_config() }, 4096);
    let _release = Release(tok.clone());
    let (addr, stop, server) = serve_rig(&rig).await;
    // Forty kilobytes at once, and then a byte at a time for twice as long as it could be silent.
    let slow = || async move {
        let body = ask_of(40 << 10);
        let (first, rest) = body.as_bytes().split_at(body.len() - 50);
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(head(CHAT, body.len()).as_bytes()).await.unwrap();
        s.write_all(first).await.unwrap();
        let since = Instant::now();
        for byte in rest.chunks(1) {
            sleep(PATIENCE / 25).await;
            // It may have been told by now.
            if s.write_all(byte).await.is_err() {
                break;
            }
        }
        (answer(&mut s).await, since.elapsed())
    };
    let (with_room, took) = slow().await;
    assert!(with_room.starts_with("HTTP/1.1 200 OK") && took > PATIENCE, "after {took:?}: {with_room}");
    tok.hold(true);
    let others = fill(&rig, &tok, false).await;
    let (without, _) = slow().await;
    assert!(without.starts_with("HTTP/1.1 408 ") && without.contains("request_timeout"), "{without}");
    // Now the next one gets in without room, and is read to its end.
    let mut next = unbuffered(addr).await;
    let asks = head(CHAT, MOST) + &ask_of(MOST);
    timeout(STUCK, next.write_all(asks.as_bytes())).await.expect("nobody reads it").unwrap();
    assert_eq!(tok.reading(), 4, "the room is still used up");
    tok.hold(false);
    let next = answer(&mut next).await;
    assert!(next.starts_with("HTTP/1.1 200 OK"), "{next}");
    for other in others {
        assert_eq!(other.await.unwrap(), StatusCode::OK);
    }
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// A server that stops does not wait for bodies of which it has a half, nor for those that wait for these.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bodies_that_wait_for_room_do_not_hold_a_server_that_stops() {
    for client_timeout in [None, Some(Duration::from_secs(30))] {
        let (rig, _) = watched_with(ServerConfig { max_body_bytes: MOST, client_timeout, ..server_config() }, 4096);
        let (addr, stop, server) = serve_rig(&rig).await;
        let clients: Vec<_> = (0..12)
            .map(|_| {
                tokio::spawn(async move {
                    let mut s = TcpStream::connect(addr).await.unwrap();
                    let mut all_but_one = head(CHAT, MOST) + &ask_of(MOST);
                    all_but_one.pop();
                    // As far as it gets.
                    let _ = s.write_all(all_but_one.as_bytes()).await;
                    answer(&mut s).await
                })
            })
            .collect();
        until("all of them are there", || rig.state.connections().accepted.load(Ordering::SeqCst) == 12).await;
        sleep(100 * MS).await;
        assert!(clients.iter().all(|client| !client.is_finished()));
        let _ = stop.send(());
        timeout(Duration::from_secs(10), server).await.unwrap_or_else(|_| panic!("held, {client_timeout:?}")).unwrap().unwrap();
        for client in clients {
            let answer = client.await.unwrap();
            assert!(answer.is_empty() || answer.starts_with("HTTP/1.1 408 "), "{answer}");
        }
    }
}

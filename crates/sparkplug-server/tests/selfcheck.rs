//! The self-check against a real engine on the tiny fixture, whose device computes something else from the
//! moment on that the test says.
mod common;

use std::convert::Infallible;
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::http::StatusCode;
use common::*;
use serde_json::{json, Value};
use sparkplug_core::backend::{Backend, KernelCall};
use sparkplug_core::engine::request::emitted_tokens;
use sparkplug_core::engine::GenerateRequest;
use sparkplug_core::ids::TokenId;
use sparkplug_core::testing::AfterLaunch;
use sparkplug_core::{EngineError, Tokenizer};
use sparkplug_server::{Checked, Guard, KnownAnswer, ServerConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::task::JoinHandle;

const PATH: &str = "/selfcheck";

/// Three prompts, and what the fixture's engine says to them.
fn known() -> Vec<KnownAnswer> {
    static KNOWN: OnceLock<Vec<KnownAnswer>> = OnceLock::new();
    // A thread of its own: a test's runtime does not let its threads wait for an engine.
    let ask = || {
        let (engine, tokenizer, _) = engine(EngineOptions::default());
        let ask = |name: &str, text: &str| {
            let mut prompt: Vec<TokenId> = vec![engine.info().bos];
            tokenizer.encode(text, &mut prompt);
            let answer = engine.submit(GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt.clone(), 24) }).unwrap();
            KnownAnswer { name: name.into(), prompt, tokens: emitted_tokens(&answer.collect_blocking()) }
        };
        vec![ask("counting", "one two three"), ask("fox", "The quick brown fox jumps over"), ask("long", &"a line of text, and another. ".repeat(9))]
    };
    KNOWN.get_or_init(|| std::thread::spawn(ask).join().unwrap()).clone()
}

/// Once `armed`, the device embeds every token with the wrong sign. Nothing fails; only the answers are wrong.
fn wrong_once(armed: &Arc<AtomicBool>) -> AfterLaunch {
    let armed = armed.clone();
    Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| {
        let KernelCall::EmbedGather(a) = call else { return };
        if !armed.load(SeqCst) {
            return;
        }
        for (at, vectors) in [(a.streams, 3), (a.plain, 1)] {
            if at != 0 {
                let mut values = vec![0; (a.rows * vectors * a.d_model * 2) as usize];
                backend.read(at, &mut values).unwrap();
                // BF16, little-endian: the sign is the top bit of the second byte.
                values.iter_mut().skip(1).step_by(2).for_each(|b| *b ^= 0x80);
                backend.write(at, &values).unwrap();
            }
        }
    })
}

/// A cache that has saved ten more records every time somebody looks.
fn ten_more() -> impl Fn() -> Option<u64> + Send + Sync + 'static {
    let saved = AtomicU64::new(0);
    move || Some(saved.fetch_add(10, SeqCst))
}

fn checking(guard: Guard) -> Guard {
    guard.with_known_answers(known(), ten_more())
}

async fn ask_for_a_check(rig: &Rig) -> (StatusCode, Value) {
    let (status, _, body) = tokio::time::timeout(STUCK, call(&rig.app, to(PATH, ""))).await.expect("the self-check hangs");
    (status, serde_json::from_str(&body).unwrap())
}

fn chat_for(text: &str, tokens: u32, stream: bool) -> String {
    body(json!({"messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0, "stream": stream}))
}

/// The answers are the same whoever else asks for something, and however many are asked for at a time.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_healthy_engine_passes_alone_and_among_other_requests() {
    let rig = guarded(server_config(), EngineOptions { slots: 4, max_concurrency: 4, ..Default::default() }, checking);
    let guard = rig.state.guard();
    assert_eq!((guard.known_answers(), guard.trusted()), (3, Some(0)), "what was there before is right");
    let (status, v) = ask_for_a_check(&rig).await;
    assert_eq!((status, &v["status"], &v["prompts"], &v["tokens"]), (StatusCode::OK, &json!("passed"), &json!(3), &json!(72)), "{v}");
    assert!(v["seconds"].as_f64().unwrap() > 0.0, "{v}");
    assert_eq!(guard.trusted(), Some(10));

    let others: Vec<_> = (0..3).map(|i| (rig.app.clone(), chat(&chat_for(&format!("hello {i}"), 400, true)))).collect();
    let others: Vec<_> = others.into_iter().map(|(app, request)| tokio::spawn(async move { call(&app, request).await })).collect();
    until("the others are at work", || rig.engine.stats().active == 3).await;
    assert!(matches!(guard.self_check(1).await, Checked::Passed { prompts: 3, tokens: 72, .. }));
    assert!(matches!(guard.self_check(4).await, Checked::Passed { .. }), "all at once");
    assert_eq!(guard.trusted(), Some(30));
    others.iter().for_each(|o| o.abort());

    let m = rig.metrics().await;
    for line in ["sparkplug_self_checks_total{result=\"passed\"} 3\n", "sparkplug_self_checks_total{result=\"wrong\"} 0\n", "sparkplug_self_check_prompts 3\n"]
    {
        assert!(m.contains(line), "missing {line:?} in\n{m}");
    }
    let value = |name: &str| m.lines().find_map(|l| l.strip_prefix(name)).unwrap().trim().parse::<f64>().unwrap();
    assert!(value("sparkplug_self_check_last_pass_timestamp_seconds") > 1.7e9);
    assert!(value("sparkplug_self_check_seconds") > 0.0);
}

/// A device that begins to compute something else reports nothing. The next check finds out: it names the prompt,
/// nobody gets another token, and what was saved since the last good check is known.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_device_that_computes_something_else_is_found_out() {
    let armed = Arc::new(AtomicBool::new(false));
    let rig = guarded(server_config(), EngineOptions { after: Some(wrong_once(&armed)), ..Default::default() }, checking);
    let guard = rig.state.guard().clone();
    assert!(matches!(guard.self_check(1).await, Checked::Passed { .. }));
    let trusted = guard.trusted();

    armed.store(true, SeqCst);
    let (app, request) = (rig.app.clone(), chat(&chat_for("hello", 900, true)));
    let open = tokio::spawn(async move { call(&app, request).await });
    until("a stream is open", || rig.engine.stats().steps > 0).await;
    let (status, v) = ask_for_a_check(&rig).await;
    assert_eq!((status, error_code(&v).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "self_check_failed"), "{v}");
    let how = v["error"]["message"].as_str().unwrap();
    assert!(how.starts_with("the answer to the prompt \"counting\" is wrong: token ") && how.contains(" of 24 is "), "{how}");

    assert_eq!(guard.condemned().await, format!("the self-check failed: {how}"));
    let (_, _, streamed) = tokio::time::timeout(STUCK, open).await.expect("the stream hangs").unwrap();
    let events = sse_events(&streamed);
    let Some(SseEvent::Data(last)) = events.last() else { panic!("{streamed}") };
    assert_eq!(error_code(last), "device_fault", "{streamed}");
    let (status, _, health) = call(&rig.app, get("/healthz")).await;
    assert!(status == StatusCode::SERVICE_UNAVAILABLE && health.contains("failed"), "{health}");
    assert_eq!(guard.trusted(), trusted, "what came after the last good check is not vouched for");
    assert!(rig.metrics().await.contains("sparkplug_self_checks_total{result=\"wrong\"} 1\n"));
    // It takes no further one: the engine is not asked again.
    let (status, v) = ask_for_a_check(&rig).await;
    assert_eq!((status, error_code(&v).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "device_fault"), "{v}");
}

/// Nobody has to ask: the server checks itself time and again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_server_checks_itself_at_intervals() {
    let armed = Arc::new(AtomicBool::new(false));
    let rig = guarded(server_config(), EngineOptions { after: Some(wrong_once(&armed)), ..Default::default() }, checking);
    let guard = rig.state.guard().clone();
    let checks = tokio::spawn({
        let guard = guard.clone();
        async move { guard.check_every(Duration::from_millis(20)).await }
    });
    until("it has passed twice", || guard.trusted() >= Some(20)).await;
    assert_eq!(guard.verdict(), None);
    armed.store(true, SeqCst);
    let why = tokio::time::timeout(STUCK, guard.condemned()).await.expect("nobody notices");
    assert!(why.starts_with("the self-check failed: the answer to the prompt "), "{why}");
    checks.abort();
}

/// `what` of a guard, for as long as the test runs.
fn meanwhile<F: Future<Output = Infallible> + Send>(guard: &Arc<Guard>, what: impl FnOnce(Arc<Guard>) -> F + Send + 'static) -> JoinHandle<Infallible> {
    let guard = guard.clone();
    tokio::spawn(async move { what(guard).await })
}

async fn check_after_faults(guard: Arc<Guard>) -> Infallible {
    guard.check_after_faults().await
}

/// Asks for an answer and is told that its logits were not numbers.
async fn ends_in_a_numeric_fault(rig: &Rig, text: &str) {
    let (status, v) = rig.post(&chat_for(text, 9, false)).await;
    assert_eq!((status, error_code(&v).as_str()), (StatusCode::INTERNAL_SERVER_ERROR, "numeric_fault"), "{v}");
    assert_eq!((&v["error"]["message"], &v["error"]["type"]), (&json!("non-finite logits"), &json!("server_error")));
}

/// The engine ends a request whose logits are not numbers, and goes on. Whether it still gives the right answers is
/// known a moment later, although nobody has asked and no interval is over. The answers were right three times: then
/// it is the engine that gives up.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_numeric_fault_is_followed_by_a_check_at_once() {
    let armed = Arc::new(AtomicBool::new(false));
    let next = armed.clone();
    let o = EngineOptions { after: Some(no_numbers(move |_| next.swap(false, SeqCst))), ..Default::default() };
    let rig = guarded(server_config(), o, checking);
    let guard = rig.state.guard().clone();
    let checks = meanwhile(&guard, check_after_faults);
    assert!(!guard.owes_a_check());
    for n in 1..=3 {
        armed.store(true, SeqCst);
        ends_in_a_numeric_fault(&rig, &format!("hello {n}")).await;
        until("a check has passed", || !guard.owes_a_check()).await;
        assert_eq!(guard.trusted(), Some(10 * n), "one check for each");
        let (status, _, body) = call(&rig.app, get("/healthz")).await;
        assert!(status == StatusCode::OK && body.contains("\"ready\""), "{body}");
        assert_eq!(rig.post(&chat_for("hello", 9, false)).await.0, StatusCode::OK);
    }
    let m = rig.metrics().await;
    for line in
        ["sparkplug_self_checks_total{result=\"passed\"} 3\n", "sparkplug_self_checks_total{result=\"wrong\"} 0\n", "sparkplug_numeric_faults_total 3\n"]
    {
        assert!(m.contains(line), "missing {line:?} in\n{m}");
    }
    armed.store(true, SeqCst);
    ends_in_a_numeric_fault(&rig, "hello again").await;
    let fault = tokio::time::timeout(STUCK, rig.engine.failed()).await.expect("the engine goes on");
    assert!(matches!(&fault, EngineError::Device(m) if m.starts_with("non-finite logits, again and again")), "{fault:?}");
    assert_eq!(call(&rig.app, get("/healthz")).await.0, StatusCode::SERVICE_UNAVAILABLE);
    assert!(guard.verdict().is_none(), "the engine has said so itself");
    checks.abort();
}

/// The fault was the first sign of a device that does not compute right any more. The check finds that out, and nobody
/// gets another token.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_numeric_fault_of_a_device_that_computes_wrong_ends_the_server() {
    let armed = Arc::new(AtomicBool::new(false));
    let (mut wrong, on, mut told) = (wrong_once(&armed), armed.clone(), false);
    let mut fault = no_numbers(move |ctl| ctl.slot_id == 1 && on.load(SeqCst) && !std::mem::replace(&mut told, true));
    let after: AfterLaunch = Box::new(move |call, backend| {
        wrong(call, backend);
        fault(call, backend);
    });
    let rig = guarded(server_config(), EngineOptions { slots: 4, max_concurrency: 4, after: Some(after), ..Default::default() }, checking);
    let guard = rig.state.guard().clone();
    let checks = meanwhile(&guard, check_after_faults);
    let (app, request) = (rig.app.clone(), chat(&chat_for("hello", 900, true)));
    let open = tokio::spawn(async move { call(&app, request).await });
    until("a stream is open", || rig.engine.stats().steps > 0).await;
    armed.store(true, SeqCst);
    ends_in_a_numeric_fault(&rig, "somebody else").await;
    let why = tokio::time::timeout(STUCK, guard.condemned()).await.expect("nobody notices");
    assert!(why.starts_with("the self-check failed: the answer to the prompt ") && why.contains(" of 24 is "), "{why}");
    let (_, _, streamed) = tokio::time::timeout(STUCK, open).await.expect("the stream hangs").unwrap();
    let events = sse_events(&streamed);
    let Some(SseEvent::Data(last)) = events.last() else { panic!("{streamed}") };
    assert_eq!(error_code(last), "device_fault", "{streamed}");
    assert!(guard.is_wrong() && guard.trusted() == Some(0));
    checks.abort();
}

/// A device that has no numbers for anything: the prompts of the check, which had some once, end like the request
/// before them. That is as wrong as an answer can be.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_known_answer_that_ends_in_a_numeric_fault_is_wrong() {
    let armed = Arc::new(AtomicBool::new(false));
    let on = armed.clone();
    let o = EngineOptions { after: Some(no_numbers(move |_| on.load(SeqCst))), ..Default::default() };
    let rig = guarded(server_config(), o, checking);
    let guard = rig.state.guard().clone();
    let checks = meanwhile(&guard, check_after_faults);
    armed.store(true, SeqCst);
    ends_in_a_numeric_fault(&rig, "hello").await;
    let why = tokio::time::timeout(STUCK, guard.condemned()).await.expect("nobody notices");
    assert_eq!(why, "the self-check failed: the answer to the prompt \"counting\" is wrong: it ends after 0 of 24 tokens: non-finite logits");
    checks.abort();
}

/// Whoever waits for the check may have to stop, as a server does that is told to: the check is due until it has been
/// made.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_check_that_was_cut_short_is_made_again() {
    let (armed, held) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let (next, hold, mut start) = (armed.clone(), held.clone(), prefill_start());
    let o = EngineOptions {
        after: Some(no_numbers(move |_| next.swap(false, SeqCst) && !hold.swap(true, SeqCst))),
        // The first prompt after the fault is one of the check's.
        pause_on: Some(Box::new({
            let held = held.clone();
            move |c| start(c) && held.swap(false, SeqCst)
        })),
        ..Default::default()
    };
    let rig = guarded(server_config(), o, checking);
    let guard = rig.state.guard().clone();
    let first = meanwhile(&guard, check_after_faults);
    armed.store(true, SeqCst);
    ends_in_a_numeric_fault(&rig, "hello").await;
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    until("the engine is at the first prompt, and has been asked for all of them", || rig.engine.stats().submitted == 1 + 3).await;
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    rig.gate.release();
    assert!(guard.owes_a_check() && guard.trusted() == Some(0));
    // The server shuts down: no client is served any more, but the check is.
    guard.close();
    let second = meanwhile(&guard, check_after_faults);
    until("the check has passed", || !guard.owes_a_check()).await;
    assert_eq!((guard.trusted(), guard.verdict()), (Some(20), None));
    second.abort();
}

/// Without known answers nobody can tell what a fault means. It is the request's, until there are too many.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_numeric_fault_without_known_answers_ends_its_request_and_nothing_else() {
    let armed = Arc::new(AtomicBool::new(false));
    let next = armed.clone();
    let rig = real(server_config(), EngineOptions { after: Some(no_numbers(move |_| next.swap(false, SeqCst))), ..Default::default() });
    let guard = rig.state.guard().clone();
    let checks = meanwhile(&guard, check_after_faults);
    for _ in 0..3 {
        armed.store(true, SeqCst);
        ends_in_a_numeric_fault(&rig, "hello").await;
        assert!(!guard.owes_a_check(), "there is nothing to ask");
        assert_eq!(rig.post(&chat_for("hello", 9, false)).await.0, StatusCode::OK);
    }
    assert_eq!((guard.verdict(), rig.engine.stats().submitted), (None, 6));
    checks.abort();
}

/// A check waits for a place like every client, and one check waits for the other.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_check_waits_for_its_turn() {
    let o = EngineOptions { slots: 1, max_concurrency: 1, queue_capacity: 1, pause_on: Some(prefill_start()), ..Default::default() };
    let rig = guarded(server_config(), o, checking);
    let post = |request| {
        let app = rig.app.clone();
        tokio::spawn(async move { call(&app, request).await })
    };
    let first = post(chat(&chat_for("hello", 3, false)));
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    let second = post(chat(&chat_for("hello", 3, false)));
    until("the queue is full", || rig.engine.stats().queued == 1).await;
    let checks = [post(to(PATH, "")), post(to(PATH, ""))];
    until("a check is refused", || rig.engine.stats().rejected_queue_full >= 1).await;
    assert!(checks.iter().all(|c| !c.is_finished()));
    rig.gate.open();
    assert_eq!((first.await.unwrap().0, second.await.unwrap().0), (StatusCode::OK, StatusCode::OK));
    for check in checks {
        let (status, _, body) = tokio::time::timeout(STUCK, check).await.expect("the self-check hangs").unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    assert!(rig.metrics().await.contains("sparkplug_self_checks_total{result=\"passed\"} 2\n"));
}

/// A check can take longer than a client may be silent in the middle of a request. Whoever has asked for one has
/// nothing more to say.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn whoever_waits_for_a_check_is_not_given_up() {
    const PATIENCE: Duration = Duration::from_millis(300);
    let o = EngineOptions { pause_on: Some(prefill_start()), ..Default::default() };
    let rig = guarded(ServerConfig { client_timeout: Some(PATIENCE), ..server_config() }, o, checking);
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut clients = vec![];
    // What comes at once, and what comes of it later: the body is ignored, also if there is never all of it.
    let cases = [
        ("\r\n", ""),
        ("Content-Length: 0\r\n\r\n", ""),
        ("Content-Length: 2\r\n\r\n{}", ""),
        ("Content-Length: 2\r\n\r\n", "{}"),
        ("Content-Length: 2\r\n\r\n{", "}"),
        ("Content-Length: 2\r\n\r\n{", ""),
        ("Transfer-Encoding: chunked\r\n\r\n", "2\r\n{}\r\n0\r\n\r\n"),
    ];
    for (rest, _) in cases {
        let mut client = TcpStream::connect(addr).await.unwrap();
        client.write_all(format!("POST {PATH} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n{rest}").as_bytes()).await.unwrap();
        clients.push((rest, client));
    }
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    for ((_, later), (_, client)) in cases.iter().zip(&mut clients) {
        client.write_all(later.as_bytes()).await.unwrap();
    }
    tokio::time::sleep(4 * PATIENCE).await;
    rig.gate.open();
    for (rest, mut client) in clients {
        let mut answer = String::new();
        tokio::time::timeout(STUCK, client.read_to_string(&mut answer)).await.expect("the self-check hangs").unwrap();
        assert!(answer.starts_with("HTTP/1.1 200 ") && answer.contains("\"passed\""), "{rest:?}: {answer:?}");
    }
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// Nobody waits for a check whose client has left, whatever that has sent with its request: it ends with the prompt it is
/// at, and one that waits for its turn never gets it. Otherwise whoever asks again and again, with less patience than a
/// check takes, keeps the engine busy with checks for nobody.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_check_ends_when_its_client_leaves() {
    async fn ask(addr: std::net::SocketAddr, rest: &str) -> TcpStream {
        let mut client = TcpStream::connect(addr).await.unwrap();
        client.write_all(format!("POST {PATH} HTTP/1.1\r\nHost: x\r\n{rest}").as_bytes()).await.unwrap();
        client
    }
    let case = |rest: String, waits: bool| async move {
        let rig = guarded(server_config(), EngineOptions { pause_on: Some(prefill_start()), ..Default::default() }, checking);
        let (addr, stop, server) = serve_rig(&rig).await;
        let first = ask(addr, &rest).await;
        let gate = rig.gate.clone();
        tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
        // It is the one who waits for its turn that leaves, or the one whose check it is.
        let (leaves, stays, prompts, passed) = if waits { (ask(addr, &rest).await, Some(first), 3, 1) } else { (first, None, 1, 0) };
        tokio::time::sleep(50 * MS).await;
        drop(leaves);
        // Far longer than it takes to look at a connection again.
        tokio::time::sleep(1_000 * MS).await;
        rig.gate.open();
        let what = format!("{rest:?}, it waits for its turn: {waits}");
        let ended = || rig.engine.stats().completed + rig.engine.stats().cancelled;
        until(&what, || ended() >= prompts && rig.engine.stats().active == 0).await;
        // Whatever else it would do, it would do now.
        tokio::time::sleep(50 * MS).await;
        assert_eq!(rig.engine.stats().submitted, prompts, "{what}");
        assert!(rig.metrics().await.contains(&format!("sparkplug_self_checks_total{{result=\"passed\"}} {passed}\n")), "{what}");
        drop(stays);
        let _ = stop.send(());
        server.await.unwrap().unwrap();
    };
    let mut cases = tokio::task::JoinSet::new();
    for body in ["{}", "{}\r\n", "{", ""].map(|body| format!("Content-Length: 2\r\n\r\n{body}")) {
        cases.spawn(case(body.clone(), false));
        cases.spawn(case(body, true));
    }
    for rest in ["\r\n", "Transfer-Encoding: chunked\r\n\r\n"] {
        cases.spawn(case(rest.into(), false));
        cases.spawn(case(rest.into(), true));
    }
    while let Some(case) = cases.join_next().await {
        case.unwrap();
    }
}

/// The last check comes when nobody else is served any more, and has to be heard.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_server_that_has_ended_every_request_still_checks_itself() {
    let armed = Arc::new(AtomicBool::new(false));
    let rig = guarded(server_config(), EngineOptions { after: Some(wrong_once(&armed)), ..Default::default() }, checking);
    let guard = rig.state.guard().clone();
    guard.close();
    guard.cut_off();
    assert_eq!(call(&rig.app, chat(&chat_for("hello", 3, false))).await.0, StatusCode::SERVICE_UNAVAILABLE);
    assert!(matches!(guard.self_check(2).await, Checked::Passed { .. }));
    armed.store(true, SeqCst);
    assert!(matches!(guard.self_check(2).await, Checked::Wrong(_)));
    assert!(guard.is_wrong() && guard.verdict().is_some());
}

/// Who may ask for a check, and what a server says that cannot do one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn who_gets_no_check_is_told_why() {
    let refusal = |(status, v): (StatusCode, Value)| (status.as_u16(), error_code(&v));
    let rig = real(server_config(), EngineOptions::default());
    assert_eq!(refusal(ask_for_a_check(&rig).await), (404, "no_self_check".into()));
    assert!(rig.metrics().await.contains("sparkplug_self_check_prompts 0\n"));

    let rig = guarded(ServerConfig { api_key: Some("s3cret".into()), ..server_config() }, EngineOptions::default(), checking);
    assert_eq!(refusal(ask_for_a_check(&rig).await), (401, "invalid_api_key".into()));

    let rig = guarded(server_config(), EngineOptions::default(), checking);
    let (status, _, _) = call(&rig.app, get(PATH)).await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);

    // In a drain the slots belong to the conversations that are being saved.
    let closed = guarded(server_config(), EngineOptions::default(), checking);
    closed.state.guard().close();
    assert_eq!(refusal(ask_for_a_check(&closed).await), (503, "shutting_down".into()));
    assert_eq!(closed.engine.stats().submitted, 0, "the engine has not heard of it");

    let engine = rig.engine.clone();
    tokio::task::spawn_blocking(move || engine.drain(Duration::ZERO)).await.unwrap().unwrap();
    assert_eq!(refusal(ask_for_a_check(&rig).await), (503, "shutting_down".into()));
    assert_eq!(rig.state.guard().verdict(), None, "that says nothing about the engine");
}

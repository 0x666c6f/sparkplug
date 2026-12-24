//! Clients that stop reading, read slowly, or go away, over real sockets (API_AND_CLI.md §6.3):
//! none of them keeps a slot, none of them makes the server hold more than its share, and a client
//! that is merely slow loses nothing.
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::routing::get;
use common::*;
use sparkplug_core::engine::request::{TokenLogprobs, Usage};
use sparkplug_core::engine::{Event, FinishReason, Timings};
use sparkplug_core::ids::TokenId;
use sparkplug_server::{serve_with, Aside, Outcome, ServerConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc::Sender;

fn body(stream: bool) -> String {
    format!(r#"{{"model": "spark", "messages": [{{"role": "user", "content": "hi"}}], "stream": {stream}}}"#)
}

/// Feeds `n` steps, each saying its own number, as fast as the server takes them, and counts them.
/// Ends early when the server drops the request.
async fn talk(rig: &Rig, feed: Sender<Event>, n: usize, taken: Arc<AtomicUsize>) -> bool {
    feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
    for i in 0..n {
        let ids: Vec<TokenId> = rig.ids(&[&format!("{i:06} ")]);
        if feed.send(Event::Tokens { ids: ids.into_iter().collect(), logprobs: None }).await.is_err() {
            return false;
        }
        taken.fetch_add(1, Ordering::Relaxed);
    }
    feed.send(Event::Finished { reason: FinishReason::Stop, usage: Usage::default(), timings: Timings::default() }).await.is_ok()
}

/// What `talk` makes a client hear.
fn said(n: usize) -> String {
    (0..n).map(|i| format!("{i:06} ")).collect()
}

/// The text of a chunked SSE response so far, without the framing.
fn content(raw: &[u8]) -> String {
    String::from_utf8_lossy(raw)
        .lines()
        .filter_map(|l| l.strip_prefix("data: {"))
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(&format!("{{{l}")).ok())
        .filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_owned))
        .collect()
}

async fn read_until(s: &mut TcpStream, raw: &mut Vec<u8>, what: &str) {
    let mut buf = [0u8; 4096];
    while !String::from_utf8_lossy(raw).contains(what) {
        let n = tokio::time::timeout(STUCK, s.read(&mut buf)).await.expect("the server went quiet").unwrap();
        assert!(n > 0, "the stream ended before {what:?}: {}", String::from_utf8_lossy(raw));
        raw.extend_from_slice(&buf[..n]);
    }
}

/// P2-2. The client reads the beginning of a stream and then nothing, with the connection open.
/// Its request is cancelled after `client_timeout` and the connection reset; a stream beside it
/// notices nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_stops_reading_gives_up_its_slot() {
    unless_it_stood_still(one_stops_reading_beside_one_that_reads).await;
}

async fn one_stops_reading_beside_one_that_reads() {
    const N: usize = 400_000;
    let rig = scripted(ServerConfig { client_timeout: Some(400 * MS), max_stream_backlog_bytes: 1 << 30, ..server_config() });
    rig.source.manual();
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut stalled = connect(addr).await;
    stalled.write_all(request(addr, &body(true)).as_bytes()).await.unwrap();
    let (feed, taken) = (rig.source.feed(0).await, Arc::new(AtomicUsize::new(0)));
    let mut raw = vec![];
    let mut healthy = connect(addr).await;
    healthy.write_all(request(addr, &body(true)).as_bytes()).await.unwrap();
    let healthy_feed = rig.source.feed(1).await;

    let since = Instant::now();
    let flood = async {
        // Slowly enough that the time limit, not the amount, is what ends it.
        feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
        let ids = rig.ids(&[&"stalled ".repeat(16)]);
        for _ in 0..N {
            if feed.send(Event::Tokens { ids: ids.iter().copied().collect(), logprobs: None }).await.is_err() {
                return since.elapsed();
            }
            if taken.fetch_add(1, Ordering::Relaxed) % 64 == 0 {
                tokio::time::sleep(MS).await;
            }
        }
        panic!("the server took {N} events for a client that reads none");
    };
    let beside = async {
        assert!(talk(&rig, healthy_feed, 3_000, Arc::default()).await);
    };
    let reading = async {
        read_until(&mut stalled, &mut raw, "stalled").await;
        let mut heard = vec![];
        read_until(&mut healthy, &mut heard, "[DONE]").await;
        assert_eq!(content(&heard), said(3_000));
    };
    let all = async { tokio::join!(flood, beside, reading) };
    let (gave_up, (), ()) = tokio::time::timeout(STUCK, all).await.expect("the client that does not read still has its slot");
    assert!(gave_up >= 400 * MS, "{gave_up:?}");
    assert!(rig.source.cancelled(0).await, "the engine's request was cancelled");

    let m = rig.state.metrics();
    let counts = || (m.outcome(Outcome::Cancelled), m.outcome(Outcome::Stop), m.streams_stalled());
    until("each stream is counted as what it was", || counts() == (1, 1, 1)).await;
    // The client comes back: it finds what it had been sent, and that this is not the end.
    let ended = tokio::time::timeout(STUCK, stalled.read_to_end(&mut raw)).await.expect("the connection is still open");
    assert_eq!(ended.map_err(|e| e.kind()), Err(std::io::ErrorKind::ConnectionReset));
    assert!(!String::from_utf8_lossy(&raw).contains("[DONE]"));
    let _ = stop.send(());
    tokio::time::timeout(STUCK, server).await.expect("something holds the server open").unwrap().unwrap();
}

/// The same at the pace of a model: before the server has more than the kernel takes, the kernel has
/// given the client up. That is no client that disconnected, and it is not counted as one.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_stops_reading_a_slow_stream_is_counted_as_stalled_too() {
    let rig = scripted(ServerConfig { client_timeout: Some(400 * MS), ..server_config() });
    rig.source.manual();
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut stalled = connect(addr).await;
    stalled.write_all(request(addr, &body(true)).as_bytes()).await.unwrap();
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
    let ids = rig.ids(&[&"slow ".repeat(16)]);
    let mut sent = 0;
    while feed.send(Event::Tokens { ids: ids.iter().copied().collect(), logprobs: None }).await.is_ok() {
        sent += 1;
        // A chunk is some 300 bytes: a second for each hundred kilobytes, 128 of which the kernel takes.
        assert!(sent < 5_000, "the client that does not read still has its slot");
        tokio::time::sleep(3 * MS).await;
    }
    let m = rig.state.metrics();
    until("the stream is counted", || m.outcome(Outcome::Cancelled) == 1).await;
    until("and as a stalled one", || m.streams_stalled() == 1).await;
    drop(stalled);
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// P2-2, by the amount: a fast model and a client that reads nothing. The time limit is far away.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_falls_too_far_behind_is_cut_off() {
    const BACKLOG: usize = 256 << 10;
    let rig = scripted(ServerConfig { client_timeout: None, max_stream_backlog_bytes: BACKLOG, ..server_config() });
    rig.source.manual();
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut socket = connect(addr).await;
    socket.write_all(request(addr, &body(true)).as_bytes()).await.unwrap();
    let (feed, taken) = (rig.source.feed(0).await, Arc::new(AtomicUsize::new(0)));
    let all = tokio::time::timeout(STUCK, talk(&rig, feed, 200_000, taken.clone())).await.expect("the client that does not read still has its slot");
    assert!(!all, "all of it was taken for a client that reads nothing");
    // The backlog, and what the kernel took: a chunk here is about 200 bytes. 4,096 may wait in the channel.
    let taken = taken.load(Ordering::Relaxed);
    assert!(taken < 4_096 + (BACKLOG + (4 << 20)) / 150, "{taken} events were taken");
    assert!(rig.source.cancelled(0).await);
    until("the stall is counted", || rig.state.metrics().streams_stalled() == 1).await;
    drop(socket);
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// The other side of P2-2: whoever takes something now and then is slow, not gone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_client_gets_the_whole_stream() {
    unless_it_stood_still(one_reads_slowly).await;
}

async fn one_reads_slowly() {
    const N: usize = 4_000;
    let rig = scripted(ServerConfig { client_timeout: Some(500 * MS), ..server_config() });
    rig.source.manual();
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut socket = connect(addr).await;
    socket.write_all(request(addr, &body(true)).as_bytes()).await.unwrap();
    let feed = rig.source.feed(0).await;
    let since = Instant::now();
    let reading = async {
        let (mut raw, mut buf) = (vec![], vec![0u8; 32 << 10]);
        // A pause below the limit, then a reader that never catches up with the model, for longer
        // in all than the limit.
        tokio::time::sleep(250 * MS).await;
        while !raw.ends_with(b"data: [DONE]\n\n\r\n0\r\n\r\n") {
            let n = tokio::time::timeout(STUCK, socket.read(&mut buf)).await.expect("the server went quiet").unwrap();
            assert!(n > 0, "cut off after {} bytes", raw.len());
            raw.extend_from_slice(&buf[..n]);
            tokio::time::sleep(8 * MS).await;
        }
        raw
    };
    let (raw, finished) = tokio::join!(reading, talk(&rig, feed, N, Arc::default()));
    assert!(finished && since.elapsed() > 750 * MS, "too fast to show anything: {:?}", since.elapsed());
    assert_eq!(content(&raw), said(N), "every token once and in order");
    let m = rig.state.metrics();
    assert_eq!((m.outcome(Outcome::Stop), m.outcome(Outcome::Cancelled), m.streams_stalled()), (1, 0, 0));
    drop(socket);
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// An answer in one piece needs no slot once it is complete, but it needs memory: the kernel closes
/// the connection of a client that does not take it.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_answer_nobody_reads_is_not_kept() {
    let rig = scripted(ServerConfig { client_timeout: Some(Duration::from_secs(1)), ..server_config() });
    rig.source.manual();
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut socket = connect(addr).await;
    let body = r#"{"model": "spark", "messages": [{"role": "user", "content": "hi"}], "logprobs": true, "top_logprobs": 20}"#;
    socket.write_all(request(addr, body).as_bytes()).await.unwrap();
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
    // Well over a megabyte of log-probabilities: more than the two sockets take.
    let id = rig.byte(b'x');
    for _ in 0..1_500 {
        let lp = TokenLogprobs { token: id, logprob: -0.5, top: (0..20).map(|j| (id, -0.5 - j as f32)).collect() };
        feed.send(Event::Tokens { ids: [id].into_iter().collect(), logprobs: Some(vec![lp]) }).await.unwrap();
    }
    feed.send(Event::Finished { reason: FinishReason::Stop, usage: Usage::default(), timings: Timings::default() }).await.unwrap();
    until("the answer is complete", || rig.state.metrics().outcome(Outcome::Stop) == 1).await;
    // A server that stops waits for its open connections, and nobody closes this one.
    let since = Instant::now();
    let _ = stop.send(());
    tokio::time::timeout(STUCK, server).await.expect("the answer is still kept for a client that does not read it").unwrap().unwrap();
    assert!(since.elapsed() > 500 * MS, "the client had taken all of it, which shows nothing: {:?}", since.elapsed());
    drop(socket);
}

/// P2-5. hyper does not see the client leave while it holds a byte it has not parsed: a line break
/// after the body, as some clients send, or the next request of a pipeline.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_leaves_is_noticed_whatever_it_sent_after_the_body() {
    let rig = scripted(server_config());
    rig.source.manual();
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut i = 0;
    for stream in [false, true] {
        for after in ["", "\r\n", "\r\n\r\n", &request(addr, &body(false)), "GET /healthz HTTP/1.1\r\n"] {
            let mut socket = TcpStream::connect(addr).await.unwrap();
            socket.write_all((request(addr, &body(stream)) + after).as_bytes()).await.unwrap();
            let feed = rig.source.feed(i).await;
            if !stream {
                feed.send(Event::Started { prompt_tokens: 5, cached_tokens: 0, queue_wait: Duration::ZERO }).await.unwrap();
                feed.send(Event::Tokens { ids: rig.ids(&["Hello"]).into_iter().collect(), logprobs: None }).await.unwrap();
            }
            tokio::time::sleep(20 * MS).await;
            assert!(!rig.source.held.lock().unwrap()[i].cancelled(), "it is still there");
            drop(socket);
            assert!(rig.source.cancelled(i).await, "stream: {stream}, after the body: {after:?}");
            i += 1;
        }
    }
    let m = rig.state.metrics();
    until("every one of them is counted", || m.outcome(Outcome::Cancelled) == i as u64).await;
    assert_eq!(rig.source.requests.lock().unwrap().len(), i, "a request behind one whose client left is not run");
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// Bytes after the body are no sign that the client left: a pipeline is answered in order.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pipelined_request_waits_for_the_first_and_is_answered() {
    let rig = scripted(server_config());
    rig.source.manual();
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut socket = TcpStream::connect(addr).await.unwrap();
    let both = request(addr, &body(false)) + &request(addr, &body(true));
    socket.write_all(both.as_bytes()).await.unwrap();
    let mut raw = vec![];
    for (i, end) in [(0, "\"total_tokens\""), (1, "[DONE]")] {
        let feed = rig.source.feed(i).await;
        // Longer than the watcher's own interval.
        tokio::time::sleep(300 * MS).await;
        assert!(talk(&rig, feed, 3, Arc::default()).await, "request {i} was dropped");
        read_until(&mut socket, &mut raw, end).await;
    }
    let text = String::from_utf8(raw).unwrap();
    assert_eq!(text.matches("HTTP/1.1 200 OK").count(), 2, "{text}");
    assert!(text.contains(r#""content":"000000 000001 000002 ""#), "{text}");
    let m = rig.state.metrics();
    assert_eq!((m.outcome(Outcome::Stop), m.outcome(Outcome::Cancelled)), (2, 0));
    drop(socket);
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// Reads until the server closes the connection.
async fn rest(s: &mut TcpStream) -> String {
    let mut raw = vec![];
    tokio::time::timeout(STUCK, s.read_to_end(&mut raw)).await.expect("the connection is still open").unwrap();
    String::from_utf8(raw).unwrap()
}

/// The head of a request with a body, but for the empty line.
fn head(path: &str) -> String {
    format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n")
}

/// `serve` ends when it is told to, whatever its clients have sent by then, and however patient it is with
/// them otherwise: whoever is in the middle of a request gets a moment to send the rest.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn half_a_request_does_not_hold_a_server_that_stops() {
    let (head, whole) = (head(CHAT), "GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n");
    let sent = [
        String::new(),
        "POST /v1/cha".into(),
        head.clone(),
        format!("{head}Content-Length: 100\r\n\r\n"),
        format!("{head}Content-Length: 100\r\n\r\n{{\"model\""),
        format!("{head}Transfer-Encoding: chunked\r\n\r\n8\r\n{{\"mod"),
        whole.into(),
        format!("{whole}{head}"),
        format!("{whole}{head}Content-Length: 100\r\n\r\n{{\"model\""),
    ];
    let stops = |sent: String, client_timeout| async move {
        let rig = scripted(ServerConfig { client_timeout, ..server_config() });
        let (addr, stop, server) = serve_rig(&rig).await;
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(sent.as_bytes()).await.unwrap();
        tokio::time::sleep(50 * MS).await;
        let _ = stop.send(());
        tokio::time::timeout(Duration::from_secs(10), server).await.unwrap_or_else(|_| panic!("held by {sent:?}, {client_timeout:?}")).unwrap().unwrap();
        drop(s);
    };
    let all: Vec<_> = sent.into_iter().flat_map(|s| [None, Some(Duration::from_secs(30))].map(|t| tokio::spawn(stops(s.clone(), t)))).collect();
    for one in all {
        one.await.unwrap();
    }
}

/// Whoever says that more comes than the server takes is told before any of it has come. A client that asks
/// first whether it may send its body, as curl does with a large one, does not send it for nothing.
#[tokio::test]
async fn a_body_that_is_too_large_is_refused_by_its_length() {
    let rig = scripted(ServerConfig { max_body_bytes: 4096, ..server_config() });
    let (addr, stop, server) = serve_rig(&rig).await;
    for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses", "/tokenize", "/detokenize"] {
        for asks in ["", "Expect: 100-continue\r\n"] {
            let mut s = TcpStream::connect(addr).await.unwrap();
            s.write_all(format!("POST {path} HTTP/1.1\r\nHost: x\r\n{asks}Content-Length: 4097\r\n\r\n").as_bytes()).await.unwrap();
            let answer = tokio::time::timeout(5_000 * MS, rest(&mut s)).await.unwrap_or_else(|_| panic!("{path} {asks:?}: it waits for the body"));
            assert!(answer.starts_with("HTTP/1.1 413 ") && answer.contains("\r\nconnection: close\r\n") && answer.contains("request_too_large"), "{answer}");
        }
    }
    // One that it takes is asked for.
    let mut s = TcpStream::connect(addr).await.unwrap();
    let request = request(addr, &body(false)).replacen("\r\n", "\r\nExpect: 100-continue\r\n", 1);
    let (head, body) = request.split_at(request.find('{').unwrap());
    s.write_all(head.as_bytes()).await.unwrap();
    let mut raw = vec![];
    read_until(&mut s, &mut raw, "\r\n\r\n").await;
    assert_eq!(String::from_utf8_lossy(&raw), "HTTP/1.1 100 Continue\r\n\r\n");
    s.write_all(body.as_bytes()).await.unwrap();
    read_until(&mut s, &mut raw, "chat.completion").await;
    drop(s);
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// A body that is cut short is not taken for a whole one, though what is there of it reads like one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn half_a_body_is_no_request() {
    let rig = scripted(server_config());
    let (addr, stop, server) = serve_rig(&rig).await;
    // As small as most are, and one that hyper hands over in many pieces.
    for asks in [body(false), body(false) + &" ".repeat(100 << 10)] {
        for sent in [format!("Content-Length: {}\r\n\r\n{asks}", asks.len() + 1), format!("Transfer-Encoding: chunked\r\n\r\n{:x}\r\n{asks}\r\n", asks.len())] {
            let mut s = TcpStream::connect(addr).await.unwrap();
            s.write_all((head(CHAT) + &sent).as_bytes()).await.unwrap();
            s.shutdown().await.unwrap();
            let answer = rest(&mut s).await;
            assert!(answer.starts_with("HTTP/1.1 400 ") && answer.contains("invalid_json") && answer.contains("the body cannot be read: "), "{answer}");
        }
    }
    assert!(rig.source.requests.lock().unwrap().is_empty());
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// A client that says nothing for `client_timeout` in the middle of a request has given it up. If the
/// server knows by then what it is asked, it answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_stops_in_the_middle_of_a_request_is_given_up() {
    const PATIENCE: Duration = Duration::from_millis(400);
    let rig = scripted(ServerConfig { client_timeout: Some(PATIENCE), ..server_config() });
    let (addr, stop, server) = serve_rig(&rig).await;
    let given_up = |sent: String| async move {
        let mut s = TcpStream::connect(addr).await.unwrap();
        let since = Instant::now();
        s.write_all(sent.as_bytes()).await.unwrap();
        let answer = rest(&mut s).await;
        assert!(since.elapsed() >= PATIENCE, "{sent:?} was given up after {:?}", since.elapsed());
        answer
    };
    for half_a_head in ["P".to_owned(), head(CHAT)] {
        assert_eq!(given_up(half_a_head).await, "");
    }
    for path in [CHAT, "/v1/completions", "/v1/responses", "/tokenize", "/detokenize"] {
        for half_a_body in ["Content-Length: 100\r\n\r\n", "Content-Length: 100\r\n\r\n{\"model\"", "Transfer-Encoding: chunked\r\n\r\n8\r\n{\"model\"\r\n"] {
            let answer = given_up(head(path) + half_a_body).await;
            let (head, body) = answer.split_once("\r\n\r\n").unwrap_or_else(|| panic!("{path}, {half_a_body:?}: {answer:?}"));
            assert!(head.starts_with("HTTP/1.1 408 ") && head.to_lowercase().contains("connection: close"), "{path}, {half_a_body:?}: {head}");
            assert_eq!(error_code(&serde_json::from_str(body).unwrap()), "request_timeout");
        }
    }
    // The same of the second request of a pipeline, all of which came with the first.
    let whole = format!("{}Content-Length: 2\r\n\r\n{{}}", head("/tokenize"));
    let answer = given_up(whole + &head(CHAT) + "Content-Length: 100\r\n\r\n{\"model\"").await;
    assert!(answer.starts_with("HTTP/1.1 400 ") && answer.contains("HTTP/1.1 408 "), "{answer}");
    assert_eq!(rig.state.metrics().outcome(Outcome::Rejected), 0, "none of these was a request");
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// But one that is only slow is waited for, and one that has nothing to ask may stay.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_sends_slowly_or_asks_seldom_is_not_given_up() {
    unless_it_stood_still(slow_and_seldom).await;
}

async fn slow_and_seldom() {
    const PATIENCE: Duration = Duration::from_millis(600);
    let rig = scripted(ServerConfig { client_timeout: Some(PATIENCE), ..server_config() });
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut s = TcpStream::connect(addr).await.unwrap();
    let asks = |path: &str, body: &str| format!("{}Content-Length: {}\r\n\r\n{body}", head(path), body.len());
    // Eleven pieces of a request, which together take longer than anybody may be silent.
    let whole = asks(CHAT, &body(false));
    rig.say(&[&["slow"]]);
    for piece in whole.as_bytes().chunks(whole.len() / 10) {
        tokio::time::sleep(PATIENCE / 6).await;
        s.write_all(piece).await.unwrap();
    }
    read_until(&mut s, &mut vec![], "slow").await;
    // Whatever it was that the client asked, and with a line too many behind it.
    let no_such = asks("/v1/embeddings", "{}");
    for asked in ["GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n".to_owned(), asks("/tokenize", r#"{"content": "hi"}"#) + "\r\n", asks(CHAT, "{"), no_such] {
        s.write_all(asked.as_bytes()).await.unwrap();
        read_until(&mut s, &mut vec![], "}").await;
        tokio::time::sleep(2 * PATIENCE).await;
    }
    rig.say(&[&["seldom"]]);
    s.write_all(whole.as_bytes()).await.unwrap();
    read_until(&mut s, &mut vec![], "seldom").await;
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// Half of the next request, sent with one or while that is answered, does not cut the answer short. Then
/// the client has as long as anybody for the other half, where the server notices that there is one: at
/// the latest when it stops.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn half_of_the_next_request_does_not_disturb_an_answer() {
    let cases =
        [(true, true), (true, false), (false, true), (false, false)].map(|(stream, at_once)| tokio::spawn(answered_with_half_a_request(stream, at_once)));
    for case in cases {
        case.await.unwrap();
    }
}

async fn answered_with_half_a_request(stream: bool, at_once: bool) {
    const PATIENCE: Duration = Duration::from_millis(400);
    let what = format!("stream: {stream}, at once: {at_once}");
    let rig = scripted(ServerConfig { client_timeout: Some(PATIENCE), ..server_config() });
    rig.source.manual();
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut s = TcpStream::connect(addr).await.unwrap();
    let (one, half) = (request(addr, &body(stream)), head(CHAT));
    let (first, later) = if at_once { (one + &half, String::new()) } else { (one, half) };
    s.write_all(first.as_bytes()).await.unwrap();
    let feed = rig.source.feed(0).await;
    s.write_all(later.as_bytes()).await.unwrap();
    tokio::time::sleep(3 * PATIENCE).await;
    assert!(!feed.is_closed(), "{what}");
    assert!(talk(&rig, feed, 3, Arc::default()).await, "{what}");
    let (mut answer, since) = (vec![], Instant::now());
    read_until(&mut s, &mut answer, if stream { "[DONE]" } else { "000002 " }).await;
    if !at_once {
        rest(&mut s).await;
        assert!(since.elapsed() >= PATIENCE, "{what}: {:?}", since.elapsed());
    }
    let _ = stop.send(());
    tokio::time::timeout(Duration::from_secs(10), server).await.expect(&what).unwrap().unwrap();
    rest(&mut s).await;
}

const KEY: &str = "Authorization: Bearer s3cret\r\n";

/// Requests that are answered whatever is in their bodies, which nobody reads: the path, the key, the status.
const UNREAD: [(&str, &str, u16); 4] = [(CHAT, "", 401), ("/v1/embeddings", "", 404), ("/v1/models", KEY, 405), ("/selfcheck", KEY, 404)];

/// Most clients send all of a request before they look for an answer. If nobody wants the body they still find out
/// why, and not only that the connection was broken under them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_answer_reaches_a_client_that_is_still_sending() {
    let rig = scripted(ServerConfig { api_key: Some("s3cret".into()), max_body_bytes: 64 << 10, ..server_config() });
    let (addr, stop, server) = serve_rig(&rig).await;
    // More than the kernel takes on both sides together.
    let long = vec![b'x'; 16 << 20];
    for (path, key, status) in UNREAD.into_iter().chain([(CHAT, KEY, 413)]) {
        for size in [format!("Content-Length: {}\r\n\r\n", long.len()), format!("Transfer-Encoding: chunked\r\n\r\n{:x}\r\n", long.len())] {
            let mut s = TcpStream::connect(addr).await.unwrap();
            s.write_all((head(path) + key + &size).as_bytes()).await.unwrap();
            let sent = tokio::time::timeout(STUCK, s.write_all(&long)).await.expect("nobody takes it");
            sent.unwrap_or_else(|e| panic!("{path} {status}, {size:?}: {e}"));
            let answer = rest(&mut s).await;
            let (head, body) = answer.split_once("\r\n\r\n").unwrap_or_else(|| panic!("{path} {status}, {size:?}: {answer:?}"));
            assert!(head.starts_with(&format!("HTTP/1.1 {status} ")) && head.contains("\r\nconnection: close"), "{path}, {size:?}: {head}");
            assert!(serde_json::from_str::<serde_json::Value>(body).unwrap()["error"]["code"].is_string(), "{body}");
        }
    }
    // Nor does anybody read on behind a head that is none, or that has too many lines.
    let lines: String = (0..101).map(|i| format!("x-{i}: 1\r\n")).collect();
    for (wrong, status) in [("Content-Length: x\r\n".to_owned(), 400), (lines, 431)] {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all((head(CHAT) + &wrong + "\r\n").as_bytes()).await.unwrap();
        let sent = tokio::time::timeout(STUCK, s.write_all(&long)).await.expect("nobody takes it");
        sent.unwrap_or_else(|e| panic!("{status}: {e}"));
        let answer = rest(&mut s).await;
        assert!(answer.starts_with(&format!("HTTP/1.1 {status} ")) && answer.contains("\r\nconnection: close"), "{answer}");
    }
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// Another request can follow one whose body nobody has read, if all of that is there. If not, the connection ends
/// with the answer, and the answer says so: a client that keeps it for its next request would lose that.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_answer_says_when_no_other_can_follow() {
    let rig = scripted(ServerConfig { api_key: Some("s3cret".into()), ..server_config() });
    let (addr, stop, server) = serve_rig(&rig).await;
    let ask = |sent: String| async move {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(sent.as_bytes()).await.unwrap();
        rest(&mut s).await
    };
    for (path, key, status) in UNREAD {
        let status = format!("HTTP/1.1 {status} ");
        let answers = ask(head(path) + key + "Content-Length: 2\r\n\r\n{}GET /healthz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").await;
        let first = answers.split("\r\n\r\n").next().unwrap();
        assert!(first.starts_with(&status) && !first.contains("connection:") && answers.contains("HTTP/1.1 200 "), "{path}: {answers}");
        // One that asks whether it may send its body is not told to.
        for sent in [
            "Content-Length: 2\r\n\r\n",
            "Content-Length: 2\r\n\r\n{",
            "Content-Length: 2\r\nExpect: 100-continue\r\n\r\n",
            "Transfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n",
        ] {
            let answer = ask(head(path) + key + sent).await;
            assert!(answer.starts_with(&status) && answer.contains("\r\nconnection: close\r\n"), "{path}, {sent:?}: {answer}");
            assert_eq!(answer.matches("HTTP/1.1 ").count(), 1, "{path}, {sent:?}: {answer}");
        }
    }
    // What is no body is read as far as it goes. Nobody knows where the next request would begin.
    for broken in ["x\r\n", "2\r\n{}{}\r\n", "fffffffffffffffff\r\n{}"] {
        let answer = ask(head("/tokenize") + KEY + "Transfer-Encoding: chunked\r\n\r\n" + broken).await;
        assert!(answer.starts_with("HTTP/1.1 400 ") && answer.contains("\r\nconnection: close\r\n"), "{broken:?}: {answer}");
        assert!(answer.contains("the body cannot be read: "), "{broken:?}: {answer}");
    }
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// Of a message that says in two ways how long it is, or in one that not everybody understands, a proxy may believe
/// something else than the server. Then what the server finds behind it can be a part of it that was made to look like
/// a request, and is not answered.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_follows_a_body_of_doubtful_length_is_no_request() {
    let rig = scripted(server_config());
    let (addr, stop, server) = serve_rig(&rig).await;
    let (whole, chunks) = (r#"{"prompt": "a"}"#, "f\r\n{\"prompt\": \"a\"}\r\n0\r\n\r\n");
    let cases = [
        ("Content-Length: 25\r\nTransfer-Encoding: chunked", chunks),
        ("Transfer-Encoding: chunked\r\nContent-Length: 25", chunks),
        ("Content-Length: 5\r\nTransfer-Encoding: chunked", "0\r\n\r\n"),
        ("Content-Length: 15\r\nContent-Length: 1", whole),
        ("Content-Length: 15, 1", whole),
        ("Content-Length: +15", whole),
        ("Transfer-Encoding: chunked, identity", chunks),
        ("Transfer-Encoding: xchunked", chunks),
        ("Transfer-Encoding : chunked", chunks),
        ("Transfer-Encoding:\r\n chunked", chunks),
    ];
    for (length, body) in cases {
        let mut s = TcpStream::connect(addr).await.unwrap();
        let sent = format!("{}{length}\r\n\r\n{body}GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n", head("/tokenize"));
        s.write_all(sent.as_bytes()).await.unwrap();
        // It comes to an end by itself.
        let answer = rest(&mut s).await;
        assert!(answer.matches("HTTP/1.1 ").count() == 1 && answer.contains("\r\nconnection: close\r\n"), "{length:?}: {answer}");
        assert!(["HTTP/1.1 200 ", "HTTP/1.1 400 "].iter().any(|status| answer.starts_with(status)), "{length:?}: {answer}");
    }
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// Whoever has sent all of its request has nothing more to say, however long the answer takes: also that of a route
/// which the program around the server has added, and also while the server stops.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn whoever_waits_for_an_answer_is_not_given_up() {
    const PATIENCE: Duration = Duration::from_millis(300);
    let asked = Arc::new(AtomicUsize::new(0));
    let count = asked.clone();
    // Longer than a server that stops waits for the rest of a request, too.
    let slow = get(move || async move {
        count.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(5 * PATIENCE).await;
        "at last"
    });
    let rig = scripted(ServerConfig { client_timeout: Some(PATIENCE), ..server_config() });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(serve_with(listener, rig.state.clone(), axum::Router::new().route("/slow", slow), async move {
        let _ = stopped.await;
    }));
    let ask = || async move {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(b"GET /slow HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").await.unwrap();
        rest(&mut s).await
    };
    let answer = ask().await;
    assert!(answer.starts_with("HTTP/1.1 200 ") && answer.ends_with("at last"), "{answer:?}");
    let last = tokio::spawn(ask());
    until("it is asked again", || asked.load(Ordering::SeqCst) == 2).await;
    let _ = stop.send(());
    let answer = last.await.unwrap();
    assert!(answer.starts_with("HTTP/1.1 200 ") && answer.ends_with("at last"), "while the server stops: {answer:?}");
    tokio::time::timeout(STUCK, server).await.expect("the server does not end").unwrap().unwrap();
}

/// A page beside the API: a client that does not read its answer, and one whose answer is still being worked out, hold up a
/// server that stops for as long as they like, unless the routes are ones that can be broken off.
#[tokio::test]
async fn nobody_waits_for_a_client_of_routes_that_are_broken_off() {
    let asked = Arc::new(AtomicUsize::new(0));
    let count = asked.clone();
    let never = get(move || async move {
        count.fetch_add(1, Ordering::SeqCst);
        std::future::pending::<()>().await;
    });
    // More than a connection takes without being read.
    let large = get(|| async { vec![b'x'; 64 << 20] });
    let who = get(|axum::extract::ConnectInfo(peer): axum::extract::ConnectInfo<std::net::SocketAddr>| async move { peer.to_string() });
    let aside = Aside::default();
    let page = aside.routes(axum::Router::new().route("/large", large).route("/never", never).route("/who", who));
    // Without a limit of its own for a client that does not read.
    let rig = scripted(ServerConfig { client_timeout: None, ..server_config() });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let mut server = tokio::spawn(serve_with(listener, rig.state.clone(), page, async move {
        let _ = stopped.await;
    }));
    let ask = |path: &'static str| async move {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes()).await.unwrap();
        s
    };
    let mut client = ask("/who").await;
    let me = client.local_addr().unwrap().to_string();
    let answer = rest(&mut client).await;
    assert!(answer.starts_with("HTTP/1.1 200 ") && answer.ends_with(&me), "the routes know who asks: {answer:?}");
    assert!(answer.contains("\r\nconnection: close\r\n"), "no answer of the API comes behind it: {answer:?}");

    let (mut large, mut never) = (ask("/large").await, ask("/never").await);
    let mut raw = vec![];
    read_until(&mut large, &mut raw, "xxx").await;
    until("both are asked", || asked.load(Ordering::SeqCst) == 1).await;
    let _ = stop.send(());
    let waits = tokio::time::timeout(300 * MS, &mut server).await;
    assert!(waits.is_err(), "it waits for them as for any other answer");
    aside.break_off();
    tokio::time::timeout(STUCK, server).await.expect("the server still waits").unwrap().unwrap();
    // Neither gets an answer that looks whole.
    let mut buf = vec![0; 1 << 20];
    let mut more = 0;
    let end = loop {
        match large.read(&mut buf).await {
            Ok(0) => break "its end",
            Ok(n) => more += n,
            Err(_) => break "a reset",
        }
    };
    assert!(end == "a reset" && more < 64 << 20, "{end} after {more} bytes");
    let mut raw = vec![];
    let _ = never.read_to_end(&mut raw).await;
    assert!(raw.is_empty(), "{}", String::from_utf8_lossy(&raw));
}

/// Whoever comes over a connection that was accepted before is turned away as well.
#[tokio::test]
async fn routes_that_were_broken_off_stay_so() {
    let aside = Aside::default();
    let page = aside.routes(axum::Router::new().route("/page", get(|| async { "the page" })));
    let rig = scripted(server_config());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (_stop, stopped) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(serve_with(listener, rig.state.clone(), page, async move {
        let _ = stopped.await;
    }));
    let ask = |path: &'static str| async move {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").as_bytes()).await.unwrap();
        let mut raw = vec![];
        let _ = s.read_to_end(&mut raw).await;
        String::from_utf8(raw).unwrap()
    };
    assert!(ask("/page").await.ends_with("the page"));
    aside.break_off();
    assert_eq!(ask("/page").await, "");
    assert!(ask("/healthz").await.starts_with("HTTP/1.1 200 "), "the API goes on");
}

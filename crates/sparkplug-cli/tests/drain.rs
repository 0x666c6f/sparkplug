//! `sparkplug serve` with every slot taken and as many requests waiting when SIGTERM comes, at c4, c8
//! and c16 (API_AND_CLI.md §1.3): the answers that run are finished, or ended at the limit with an
//! error that says why; those that wait, and whoever comes, are told so at once; and the process is
//! gone in time, with exit code 0 and one line in its log for each request.
//!
//! What such a server counts, and clients that leave or stall in the middle of a drain, are the subject
//! of sparkplug-server/tests/stress.rs.
mod common;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use common::{bin, exchange, fixture, long_answer, metric, request, s, says_close, status, Server};
use serde_json::Value;

const SIGTERM: i32 = 15;
/// Far more than anything here takes; what is not over by then is stuck.
const STUCK: Duration = Duration::from_secs(30);

/// Runs `test` with 4, 8 and 16 slots, side by side.
fn at_c4_c8_and_c16(test: fn(usize)) {
    std::thread::scope(|sc| {
        for slots in [4, 8, 16] {
            sc.spawn(move || test(slots));
        }
    });
}

fn serve(slots: usize, grace: u32) -> Server {
    let mut c = bin();
    c.args(["serve", s(&fixture().artifact), "--port", "0", "--max-context", "4096", "--checkpoint-budget", "64MiB", "--log-format", "json"]);
    c.args(["--max-concurrency", &slots.to_string(), "--queue-capacity", &slots.to_string(), "--shutdown-grace", &grace.to_string()]);
    c.env("SPARKPLUG_LOG_LEVEL", "info");
    Server::try_start(c).unwrap_or_else(|(code, log)| panic!("serve exited with {code:?} before listening:\n{log}"))
}

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let since = Instant::now();
    while !done() {
        assert!(since.elapsed() < STUCK, "waited {STUCK:?} until {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// `n` clients that ask for `tokens` tokens, every other one for a stream, and read to the end of
/// their connections.
fn ask(srv: &Server, n: usize, tokens: u32) -> Vec<JoinHandle<String>> {
    let client = |i| {
        let (addr, r) = (srv.addr.clone(), request("POST", "/v1/chat/completions", &long_answer(tokens, i % 2 == 0)));
        std::thread::spawn(move || exchange(&addr, &r).unwrap_or_else(|e| panic!("client {i} was cut off: {e}")))
    };
    (0..n).map(client).collect()
}

fn answers(clients: Vec<JoinHandle<String>>) -> Vec<String> {
    clients.into_iter().map(|c| c.join().unwrap()).collect()
}

fn read(srv: &Server, name: &str) -> usize {
    metric(&srv.get("/metrics").1, name).unwrap() as usize
}

/// Every slot taken, and `waiting` requests in the queue.
fn is_full(srv: &Server, slots: usize, waiting: usize) -> bool {
    (read(srv, "sparkplug_active_requests"), read(srv, "sparkplug_queue_depth")) == (slots, waiting)
}

/// Sends SIGTERM and waits until the server drains, which is a moment after it has said so.
fn drain(srv: &mut Server) -> Instant {
    let t = Instant::now();
    srv.signal(SIGTERM);
    until("the server drains", || !srv.try_get("/healthz").is_ok_and(|(status, _)| status == 200));
    t
}

/// The server said that it is shutting down: to a client that waits or came, or that reads a stream.
fn is_told(raw: &str) -> bool {
    let streams = raw.contains("content-type: text/event-stream");
    status(raw) == if streams { 200 } else { 503 } && raw.contains(r#""code":"shutting_down""#) && !raw.contains("[DONE]")
}

/// How the chat requests in the log ended, as `(finish_reason or outcome, how many)`.
fn logged(srv: &Server) -> Vec<(String, usize)> {
    let mut ended: Vec<(String, usize)> = vec![];
    for line in srv.log.iter().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|l| l["target"] == "sparkplug::request") {
        let fields = &line["fields"];
        let how = fields["finish_reason"].as_str().or(fields["outcome"].as_str()).unwrap_or_else(|| panic!("{line}")).to_string();
        match ended.iter_mut().find(|(h, _)| *h == how) {
            Some((_, n)) => *n += 1,
            None => ended.push((how, 1)),
        }
    }
    ended.sort();
    ended
}

fn assert_stopped(srv: &mut Server, within: Duration, since: Instant) {
    let code = srv.wait(STUCK);
    let (t, log) = (since.elapsed(), srv.log.join("\n"));
    assert_eq!(code, Some(0), "{log}");
    assert!(t < within, "it took {t:?}, {within:?} at most:\n{log}");
    assert!(srv.log.iter().any(|l| l == "stopped") && !log.contains("panicked"), "{log}");
    assert!(TcpStream::connect(&srv.addr).is_err(), "the socket is closed");
}

#[test]
fn a_drain_with_time_enough_finishes_what_runs() {
    at_c4_c8_and_c16(|slots| {
        // Two seconds of work for all the slots together. Where that is over before everybody has come, it has shown nothing:
        // once more, with longer answers.
        let mut work = [4_000, 16_000, 62_400].iter().map(|all| (all / slots as u32).min(3_900));
        assert!(work.any(|tokens| finishes_what_runs(slots, tokens)), "c{slots}: the server did not wait for its answers");
    });
}

/// Whether the answers ran until everybody had come and gone who comes during the drain.
fn finishes_what_runs(slots: usize, tokens: u32) -> bool {
    let mut srv = serve(slots, 60);
    let running = ask(&srv, slots, tokens);
    until("every slot is taken", || is_full(&srv, slots, 0) || srv.is_over());
    let waiting = ask(&srv, slots, tokens);
    until("the queue is full", || is_full(&srv, slots, slots) || srv.is_over());
    let since = drain(&mut srv);

    let late: Result<Vec<_>, _> = ask(&srv, slots, tokens).into_iter().map(JoinHandle::join).collect();
    if srv.is_over() {
        return false;
    }
    let late = late.unwrap();
    assert!(late.iter().all(|raw| status(raw) == 503 && is_told(raw) && says_close(raw)), "c{slots}: {late:#?}");
    for raw in answers(running) {
        let letters = raw.matches(r#""content":"a""#).count() + raw.matches(&"a".repeat(tokens as usize)).count() * tokens as usize;
        assert!(letters == tokens as usize && raw.contains(r#""finish_reason":"length""#), "c{slots}, {letters} of {tokens}: {raw}");
    }
    let waiting = answers(waiting);
    assert!(waiting.iter().all(|raw| is_told(raw)), "c{slots}: {waiting:#?}");
    assert_stopped(&mut srv, STUCK, since);
    assert_eq!(logged(&srv), [("cancelled".into(), slots), ("length".into(), slots), ("rejected".into(), slots)], "c{slots}");
    true
}

#[test]
fn a_drain_without_time_ends_every_answer_with_the_reason() {
    at_c4_c8_and_c16(|slots| {
        let mut srv = serve(slots, 1);
        // One of the clients has stopped reading, and its answer is more than the kernel takes for it.
        let mut stalled = TcpStream::connect(&srv.addr).unwrap();
        let heavy = long_answer(3_900, true).replacen('{', r#"{"logprobs":true,"top_logprobs":20,"#, 1);
        stalled.write_all(request("POST", "/v1/chat/completions", &heavy).as_bytes()).unwrap();
        stalled.read_exact(&mut [0; 1024]).unwrap();
        let running = ask(&srv, slots - 1, 3_900);
        until("every slot is taken", || is_full(&srv, slots, 0));
        let waiting = ask(&srv, slots, 3_900);
        until("the queue is full", || is_full(&srv, slots, slots));
        // They take turns, a token each: ten rounds from here, every client has the beginning of its answer.
        let sampled = || ["graph", "host"].map(|site| read(&srv, &format!("sparkplug_sampler_steps_total{{site=\"{site}\"}}"))).iter().sum::<usize>();
        let before = sampled();
        until("every answer has begun", || sampled() > before + 10 * slots);
        let since = drain(&mut srv);

        let (running, waiting) = (answers(running), answers(waiting));
        assert!(running.iter().chain(&waiting).all(|raw| is_told(raw)), "c{slots}: {running:#?} {waiting:#?}");
        assert!(running.iter().filter(|raw| status(raw) == 200).all(|raw| raw.contains(r#""content":"a""#)), "c{slots}: {running:#?}");
        // The limit, two seconds for the connections, of which one does not end by itself, and what a
        // busy machine adds. It would be 30 s if the server waited until it gives that client up.
        assert_stopped(&mut srv, Duration::from_secs(1 + 2 + 15), since);
        assert!(since.elapsed() > Duration::from_secs(1), "c{slots}: the answers had no time at all");
        assert_eq!(logged(&srv), [("cancelled".into(), 2 * slots)], "c{slots}");
        drop(stalled);
    });
}

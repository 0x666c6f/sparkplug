//! Four, eight and sixteen streams at once, over real sockets and a real engine on the tiny fixture:
//! clients that stop reading while others wait for their slots, conversations that live off the prefix
//! cache, and clients of every kind until the server drains under them. What the server counted is held
//! against what the clients saw.
//!
//! The engine's own schedule under such traffic is the subject of sparkplug-models/tests/scheduler.rs,
//! and the process around it, from the signal to the exit code, that of sparkplug-cli/tests/drain.rs.
mod common;

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use serde_json::{json, Value};
use sparkplug_core::engine::Engine;
use sparkplug_core::Health;
use sparkplug_format::fixture::N_SPECIAL;
use sparkplug_server::{Outcome, ServerConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// Runs a scenario with 4, 8 and 16 slots, each as a test of its own.
macro_rules! at_c4_c8_and_c16 {
    ($($scenario:ident),*) => {$(
        mod $scenario {
            #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
            async fn at_c4() {
                super::unless_it_stood_still(|| super::$scenario(4)).await;
            }
            #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
            async fn at_c8() {
                super::unless_it_stood_still(|| super::$scenario(8)).await;
            }
            #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
            async fn at_c16() {
                super::unless_it_stood_still(|| super::$scenario(16)).await;
            }
        }
    )*};
}
at_c4_c8_and_c16!(stalled_clients_make_room, conversations_live_off_the_cache, every_request_is_accounted_for);

fn options(slots: u32, queue_capacity: usize) -> EngineOptions {
    EngineOptions { slots, max_concurrency: slots, queue_capacity, max_context: 4096, ..Default::default() }
}

/// An answer that takes seconds, with a prompt almost all the context there is.
const LONG: u32 = 3_900;

/// What the tiny model says. Either way it never ends by itself: the answer has `max_tokens` tokens.
#[derive(Clone, Copy)]
enum Say {
    /// The letter `a`, over and over.
    A,
    /// Printable ASCII, drawn with this seed: each token depends on all before it.
    Anything(u64),
}

fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

fn chat_request(messages: &[Value], tokens: u32, say: Say, stream: bool) -> Value {
    let mut r = json!({"model": "spark", "messages": messages, "max_tokens": tokens});
    // The special tokens come first in the vocabulary, then the 256 bytes.
    match say {
        Say::A => {
            r["temperature"] = json!(0);
            r["logit_bias"] = json!({ (N_SPECIAL + b'a' as usize).to_string(): 100 });
        }
        Say::Anything(seed) => {
            r["temperature"] = json!(1);
            r["seed"] = json!(seed);
            let other = (0..=255u8).filter(|b| !(b' '..=b'~').contains(b)).map(|b| N_SPECIAL + b as usize);
            r["logit_bias"] = (0..N_SPECIAL).chain(other).map(|id| (id.to_string(), json!(-100))).collect::<serde_json::Map<_, _>>().into();
        }
    }
    streamed(r, stream)
}

/// The same request, for an answer in one piece or in many.
fn streamed(mut r: Value, stream: bool) -> Value {
    r["stream"] = json!(stream);
    r["stream_options"] = if stream { json!({"include_usage": true}) } else { Value::Null };
    r
}

/// The same request, with two kilobytes to send for each token.
fn heavy(mut r: Value) -> Value {
    r["logprobs"] = json!(true);
    r["top_logprobs"] = json!(20);
    r
}

/// A request on a connection of its own, and what has come back.
struct Exchange {
    s: TcpStream,
    raw: Vec<u8>,
}

impl Exchange {
    async fn begin(addr: SocketAddr, r: &Value) -> Exchange {
        let mut s = connect(addr).await;
        // It wants no other answer after this one, so that the end of the connection is the end of it.
        let request = request(addr, &r.to_string()).replacen("\r\n", "\r\nConnection: close\r\n", 1);
        s.write_all(request.as_bytes()).await.unwrap();
        Exchange { s, raw: vec![] }
    }

    /// False at the end.
    async fn read(&mut self) -> bool {
        let read = tokio::time::timeout(STUCK, self.s.read_buf(&mut self.raw)).await;
        read.expect("an answer that does not go on").unwrap() > 0
    }

    /// Reads until `mark` has come; false if it does not.
    async fn read_to(&mut self, mark: &str) -> bool {
        while !self.raw.windows(mark.len()).any(|w| w == mark.as_bytes()) {
            if !self.read().await {
                return false;
            }
        }
        true
    }

    /// Reads to the end, with a pause after each read.
    async fn answer(mut self, pause: Duration) -> Answer {
        while self.read().await {
            if !pause.is_zero() {
                tokio::time::sleep(pause).await;
            }
        }
        Answer::of(&self.raw)
    }
}

async fn ask(addr: SocketAddr, r: &Value) -> Answer {
    Exchange::begin(addr, r).await.answer(Duration::ZERO).await
}

/// What a client that reads to the end was told.
#[derive(Debug, Clone, Default)]
struct Answer {
    status: u16,
    text: String,
    finish: Option<String>,
    /// `error.code`, of the response or of the event a stream broke off with.
    error: Option<String>,
    prompt: u64,
    cached: u64,
    completion: u64,
}

impl Answer {
    fn of(raw: &[u8]) -> Answer {
        let end = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or_else(|| panic!("no response: {:?}", String::from_utf8_lossy(raw)));
        let (head, body) = (std::str::from_utf8(&raw[..end]).unwrap().to_ascii_lowercase(), &raw[end + 4..]);
        let body = if head.contains("transfer-encoding: chunked") { unchunked(body) } else { body.to_vec() };
        let body = String::from_utf8(body).unwrap();
        let mut a = Answer { status: head.split_whitespace().nth(1).unwrap().parse().unwrap(), ..Default::default() };
        let usage = if head.contains("text/event-stream") {
            let events = sse_events(&body);
            if let Some(SseEvent::Data(last)) = events.last() {
                a.error = Some(error_code(last));
                return a;
            }
            let whole = assemble(&chunks_of(&events));
            (a.text, a.finish) = (whole.content, whole.finish_reason);
            whole.usage.expect("asked for")
        } else {
            let v: Value = serde_json::from_str(&body).unwrap_or_else(|e| panic!("{e}: {body}"));
            if v.get("error").is_some() {
                a.error = Some(error_code(&v));
                return a;
            }
            let choice = &v["choices"][0];
            (a.text, a.finish) = (choice["message"]["content"].as_str().unwrap().into(), choice["finish_reason"].as_str().map(Into::into));
            v["usage"].clone()
        };
        let n = |v: &Value| v.as_u64().unwrap();
        (a.prompt, a.completion, a.cached) = (n(&usage["prompt_tokens"]), n(&usage["completion_tokens"]), n(&usage["prompt_tokens_details"]["cached_tokens"]));
        a
    }

    /// The whole of an answer of `tokens` tokens.
    fn is_whole(&self, tokens: u32) -> bool {
        (self.status, self.finish.as_deref(), self.completion) == (200, Some("length"), tokens as u64)
    }
}

/// The bytes of a chunked body that ended as it should.
fn unchunked(mut body: &[u8]) -> Vec<u8> {
    let mut out = vec![];
    loop {
        let line = body.windows(2).position(|w| w == b"\r\n").expect("the body breaks off");
        let n = usize::from_str_radix(std::str::from_utf8(&body[..line]).unwrap(), 16).unwrap();
        body = &body[line + 2..];
        if n == 0 {
            assert_eq!(body, b"\r\n");
            return out;
        }
        out.extend_from_slice(&body[..n]);
        assert_eq!(&body[n..n + 2], b"\r\n");
        body = &body[n + 2..];
    }
}

/// Starts all of these at once, and resolves when they are done.
fn together<T: Send + 'static>(tasks: impl IntoIterator<Item = impl Future<Output = T> + Send + 'static>) -> impl Future<Output = Vec<T>> {
    let running: Vec<_> = tasks.into_iter().map(tokio::spawn).collect();
    async move {
        let mut done = vec![];
        for task in running {
            done.push(task.await.unwrap());
        }
        done
    }
}

/// The requests the server took and has counted as ended.
fn ended(rig: &Rig) -> u64 {
    Outcome::ALL.iter().filter(|&&o| o != Outcome::Rejected).map(|&o| rig.state.metrics().outcome(o)).sum()
}

/// `(active, queued, slots leased)`.
fn occupied(rig: &Rig) -> (u32, u32, u64) {
    let st = rig.engine.stats();
    (st.active, st.queued, rig.engine.telemetry().state().slots_leased)
}

/// P2-2 with every slot taken by a client that has stopped reading, and as many waiting for one: these
/// get their answers, and the long ones that nobody reads are given up long before their end.
async fn stalled_clients_make_room(slots: u32) {
    const SHORT: u32 = 24;
    let rig = real(ServerConfig { client_timeout: Some(400 * MS), ..server_config() }, options(slots, slots as usize));
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut stalled = vec![];
    for _ in 0..slots {
        stalled.push(Exchange::begin(addr, &heavy(chat_request(&[user("hi")], LONG, Say::A, true))).await);
    }
    until("every slot is taken", || rig.engine.stats().active == slots).await;
    let waiting = (0..slots).map(|i| async move { ask(addr, &chat_request(&[user("hi")], SHORT, Say::A, i % 2 == 0)).await });
    for a in together(waiting).await {
        assert!(a.is_whole(SHORT) && a.text == "a".repeat(SHORT as usize), "{a:?}");
    }
    let (m, n) = (rig.state.metrics(), slots as u64);
    until("every stalled stream is counted", || m.streams_stalled() == n).await;
    assert_eq!((m.outcome(Outcome::Length), m.outcome(Outcome::Cancelled), ended(&rig)), (n, n, 2 * n));
    until("nothing is left behind", || occupied(&rig) == (0, 0, 0)).await;
    let generated = rig.engine.stats().generated_tokens;
    assert!(generated < n * LONG as u64 / 2, "{generated} tokens were generated, most of them for clients that read none");
    // They are still connected, or think so, and do not keep the server from stopping.
    let _ = stop.send(());
    tokio::time::timeout(STUCK, server).await.expect("a client that does not read holds the server open").unwrap().unwrap();
    drop(stalled);
}

/// The checkpoints of the cache lie on this grid (ARCHITECTURE.md §8.2).
const GRID: u64 = 64;
const SYSTEM: &str = "You are a small machine with a large memory that keeps a queue of requests and serves them in order. Each request owns a \
                      slot of state while it runs. When the request is done the slot is released and the next request in the queue starts. \
                      Answer briefly, and with numbers.";

/// A conversation: the messages so far, and every request with its answer.
struct Talk {
    id: usize,
    messages: Vec<Value>,
    turns: Vec<(Value, Answer)>,
}

impl Talk {
    const TOKENS: u32 = 24;

    fn new(id: usize) -> Talk {
        Talk { id, messages: vec![json!({"role": "system", "content": SYSTEM})], turns: vec![] }
    }

    /// Asks the next question and keeps the answer, as a chat client does.
    async fn go_on(&mut self, addr: SocketAddr) {
        let turn = self.turns.len();
        // It starts with a letter of its own: no two conversations share more than the system prompt.
        // The first question is a long one, so that no other prompt ends near the end of that.
        let name = (b'A' + self.id as u8) as char;
        let words = "how many tokens are stored now? ".repeat(if turn == 0 { 10 } else { 1 + (self.id + turn) % 3 });
        self.messages.push(user(&format!("{name}{turn}: {words}")));
        let r = chat_request(&self.messages, Talk::TOKENS, Say::Anything((100 * self.id + turn) as u64), (self.id + turn) % 2 == 0);
        let a = ask(addr, &r).await;
        assert!(a.is_whole(Talk::TOKENS), "conversation {}, turn {turn}: {a:?}", self.id);
        self.messages.push(json!({"role": "assistant", "content": a.text}));
        self.turns.push((r, a));
    }
}

/// `/metrics` against the usage the clients were sent, `repeats` of whose prompts were there before.
fn assert_counted(page: &str, answers: &[Answer], repeats: usize) {
    let sum = |of: fn(&Answer) -> u64| answers.iter().map(of).sum::<u64>() as f64;
    let (prompt, cached, completion) = (sum(|a| a.prompt), sum(|a| a.cached), sum(|a| a.completion));
    let (all, repeats) = (answers.len() as f64, repeats as f64);
    let misses = answers.iter().filter(|a| a.cached == 0).count() as f64;
    let continuations = all - misses - repeats;
    let expected = [
        ("prompt_tokens_total", prompt),
        ("prompt_tokens_cached_total", cached),
        ("generation_tokens_total", completion),
        ("prefix_cache_restored_tokens_total", cached),
        ("prefix_cache_recomputed_tokens_total", prompt - cached),
        ("prefix_cache_token_hit_ratio", cached / prompt),
        ("prefix_cache_hit_ratio", (continuations + repeats) / all),
        (r#"prefix_cache_lookups_total{result="miss"}"#, misses),
        (r#"prefix_cache_lookups_total{result="continuation"}"#, continuations),
        (r#"prefix_cache_lookups_total{result="repeat"}"#, repeats),
        (r#"ttft_seconds_count{cache="miss"}"#, misses),
        (r#"ttft_seconds_count{cache="continuation"}"#, continuations),
        (r#"ttft_seconds_count{cache="repeat"}"#, repeats),
        (r#"requests_total{outcome="length"}"#, all),
        ("request_seconds_count", all),
        ("active_requests", 0.0),
        ("queue_depth", 0.0),
    ];
    let value = |name: &str| page.lines().find_map(|l| l.strip_prefix("sparkplug_")?.strip_prefix(name)?.strip_prefix(' ')?.parse::<f64>().ok());
    for (name, expected) in expected {
        assert_eq!(value(name), Some(expected), "{name}, after {all} answers");
    }
}

/// As many conversations as there are slots, side by side. A turn goes on from where the first step of
/// the last one started, or from a checkpoint its answer left; who comes later finds the system prompt;
/// and what is restored is what a cold prompt computes, whatever the other slots do meanwhile.
async fn conversations_live_off_the_cache(slots: u32) {
    const TURNS: usize = 4;
    let rig = real(server_config(), options(slots, slots as usize));
    let (addr, stop, server) = serve_rig(&rig).await;
    let system = rig.prompt(&["<s>", "[SYSTEM_PROMPT]", SYSTEM, "[/SYSTEM_PROMPT]", "[INST]"]).len() as u64;
    assert!(system > GRID, "{system} tokens leave nothing to share");

    // Nothing is stored where the first prompt goes on from the system prompt. The second leaves a
    // checkpoint there, because it is where the two part.
    let mut talks: Vec<Talk> = (0..slots as usize).map(Talk::new).collect();
    for talk in &mut talks[..2] {
        talk.go_on(addr).await;
    }
    let talks = together(talks.into_iter().map(|mut talk| async move {
        while talk.turns.len() < TURNS {
            talk.go_on(addr).await;
        }
        talk
    }))
    .await;
    for talk in &talks {
        let cached: Vec<(u64, u64)> = talk.turns.iter().map(|(_, a)| (a.prompt, a.cached)).collect();
        let what = format!("conversation {}: (prompt, cached) {cached:?}, {system} of them shared", talk.id);
        assert_eq!(cached[0].1, if talk.id < 2 { 0 } else { system / GRID * GRID }, "{what}");
        // The last prompt but for its last token, or a grid position behind it.
        let resumes = |w: &[(u64, u64)]| w[1].1 == w[0].0 - 1 || (w[1].1 % GRID == 0 && (w[0].0..w[1].0).contains(&w[1].1));
        assert!(cached.windows(2).all(resumes), "{what}");
    }
    let mut answers: Vec<Answer> = talks.iter().flat_map(|t| t.turns.iter().map(|(_, a)| a.clone())).collect();
    assert_counted(&rig.metrics().await, &answers, 0);

    // The last question of each once more, and the answer the other way: streamed if it was not.
    let again = together(talks.iter().map(|talk| {
        let (r, a) = talk.turns.last().unwrap().clone();
        let stream = r["stream"] == false;
        async move { (ask(addr, &streamed(r, stream)).await, a) }
    }))
    .await;
    for (b, a) in again {
        assert_eq!((&b.text, b.prompt, b.cached), (&a.text, a.prompt, a.prompt - 1));
        answers.push(b);
    }
    assert_counted(&rig.metrics().await, &answers, talks.len());

    // Everything from nothing.
    together(talks.into_iter().map(|talk| async move {
        for (turn, (mut r, a)) in talk.turns.into_iter().enumerate() {
            r["x_cache"] = json!("bypass");
            let cold = ask(addr, &r).await;
            assert_eq!((&cold.text, cold.prompt, cold.cached), (&a.text, a.prompt, 0), "conversation {}, turn {turn}", talk.id);
        }
    }))
    .await;
    assert_eq!(occupied(&rig), (0, 0, 0));
    let _ = stop.send(());
    server.await.unwrap().unwrap();
}

/// How the clients of the mixed traffic behave.
#[derive(Debug, Clone, Copy)]
enum Client {
    /// Reads its answer, streamed or not.
    Reads,
    /// Reads in small pieces, with pauses, an answer that is more than the kernel holds.
    ReadsSlowly,
    /// Asks for something there is not first.
    Errs,
    /// Leaves right after it has asked.
    LeavesAtOnce,
    /// Leaves when it knows that it was heard, while it waits for a slot or for the first token.
    LeavesTheQueue,
    /// Leaves when the answer has begun.
    LeavesMidway,
    /// Stays, and does not read what there is after the beginning.
    Stalls,
}

/// What a client saw of a request.
#[derive(Debug, Clone, PartialEq)]
enum Seen {
    /// The answer, all of it.
    Whole,
    /// `error.code`, instead of an answer or in the middle of it.
    Error(String),
    /// That the server took it, or how the answer begins. It left.
    Beginning,
    /// The beginning of the answer. It stayed and did not read on.
    Stalled,
    /// Nothing. The server may have found it gone before it had read the request.
    Nothing,
}

/// What the clients of the mixed traffic know.
struct Traffic {
    addr: SocketAddr,
    engine: Arc<Engine>,
    /// Requests, and what the model answers them when nobody else asks.
    questions: Vec<(Value, String)>,
}

impl Traffic {
    const TIMEOUT: Duration = Duration::from_millis(500);
    const SHORT: u32 = 24;

    fn judge(a: Answer, text: &str) -> Seen {
        match (a.status, a.error.as_deref()) {
            (200, None) => assert!(a.text == text && a.finish.as_deref() == Some("length"), "{a:?} is not {text:?}"),
            // Refused, or cancelled before it had a slot or at the end of the drain.
            (429, Some("queue_full")) | (503, Some("shutting_down")) | (200, Some("shutting_down")) => {}
            _ => panic!("{a:?}"),
        }
        a.error.map_or(Seen::Whole, Seen::Error)
    }

    async fn one(&self, client: Client, round: usize) -> Seen {
        let (question, text) = &self.questions[round % self.questions.len()];
        let long = || chat_request(&[user("hi")], LONG, Say::A, true);
        match client {
            Client::Reads => Traffic::judge(ask(self.addr, &streamed(question.clone(), round % 2 == 0)).await, text),
            Client::ReadsSlowly => {
                let x = Exchange::begin(self.addr, &heavy(chat_request(&[user("hi")], 120, Say::A, true))).await;
                Traffic::judge(x.answer(2 * MS).await, &"a".repeat(120))
            }
            Client::Errs => {
                let mut r = question.clone();
                r["temperature"] = json!(9);
                let a = ask(self.addr, &r).await;
                if a.status == 503 {
                    // The drain has just begun: nobody looks at a request any more.
                    return Traffic::judge(a, text);
                }
                // No outcome of a chat request: there was none.
                assert_eq!((a.status, a.error.as_deref()), (400, Some("invalid_value")));
                Traffic::judge(ask(self.addr, question).await, text)
            }
            Client::LeavesAtOnce => {
                drop(Exchange::begin(self.addr, &long()).await);
                Seen::Nothing
            }
            Client::LeavesTheQueue | Client::LeavesMidway | Client::Stalls => {
                let mut x = Exchange::begin(self.addr, &heavy(long())).await;
                // The head of a stream is sent when the engine has taken the request.
                if !x.read_to(if matches!(client, Client::LeavesTheQueue) { "HTTP/1.1 200 OK\r\n" } else { "data: " }).await {
                    return Traffic::judge(Answer::of(&x.raw), "");
                }
                if !matches!(client, Client::Stalls) {
                    return Seen::Beginning;
                }
                tokio::time::sleep(5 * Traffic::TIMEOUT / 2).await;
                Seen::Stalled
            }
        }
    }

    /// Asks again and again, and once more when the server has begun to drain.
    async fn run(self: Arc<Self>, client: Client, first: usize) -> Vec<Seen> {
        let mut seen = vec![];
        for round in first.. {
            if !matches!(self.engine.health(), Health::Ready | Health::Busy) {
                break;
            }
            seen.push(self.one(client, round).await);
            if !matches!(seen.last(), Some(Seen::Whole)) {
                tokio::time::sleep(20 * MS).await;
            }
        }
        let a = ask(self.addr, &self.questions[0].0).await;
        assert_eq!((a.status, a.error.as_deref()), (503, Some("shutting_down")));
        seen.push(Seen::Error(a.error.unwrap()));
        seen
    }

    /// Reads a stream that is far from its end when the drain begins, which is after it has begun.
    async fn is_cut_off(self: Arc<Self>, begun: tokio::sync::mpsc::Sender<()>) -> Vec<Seen> {
        let mut seen = vec![];
        loop {
            let mut x = Exchange::begin(self.addr, &chat_request(&[user("hi")], LONG, Say::A, true)).await;
            if x.read_to("data: ").await {
                begun.send(()).await.unwrap();
                let a = x.answer(Duration::ZERO).await;
                assert_eq!((a.status, a.error.as_deref()), (200, Some("shutting_down")));
                seen.push(Seen::Error(a.error.unwrap()));
                return seen;
            }
            seen.push(Traffic::judge(Answer::of(&x.raw), ""));
            assert_eq!(seen.last(), Some(&Seen::Error("queue_full".into())));
            tokio::time::sleep(5 * MS).await;
        }
    }
}

/// Two clients for each slot, of every kind, that come back for more, until the server drains with long
/// answers under way. Every request ends once: for its client, for the server's counters, and for the
/// engine's.
async fn every_request_is_accounted_for(slots: u32) {
    const GRACE: Duration = Duration::from_millis(300);
    let rig = real(ServerConfig { client_timeout: Some(Traffic::TIMEOUT), ..server_config() }, options(slots, slots as usize / 2));
    let (addr, stop, server) = serve_rig(&rig).await;
    let mut questions = vec![];
    for i in 0..5 {
        let system = json!({"role": "system", "content": SYSTEM});
        let r = chat_request(&[system, user(&format!("{i}: {}", "what is next? ".repeat(3 * i)))], Traffic::SHORT, Say::Anything(i as u64), i % 2 == 0);
        let a = ask(addr, &r).await;
        assert!(a.is_whole(Traffic::SHORT), "{a:?}");
        questions.push((r, a.text));
    }
    let (m, alone) = (rig.state.metrics(), questions.len() as u64);
    let traffic = Arc::new(Traffic { addr, engine: rig.engine.clone(), questions });

    use Client::*;
    let kinds = [Reads, ReadsSlowly, LeavesAtOnce, Stalls, Reads, LeavesTheQueue, Errs, LeavesMidway];
    let clients = together((0..2 * slots as usize).map(|i| traffic.clone().run(kinds[i % kinds.len()], i)));
    let n = slots as u64;
    until("there was traffic of every kind", || {
        let whole = m.outcome(Outcome::Length) - alone;
        whole >= 6 * n && m.outcome(Outcome::Cancelled) >= 2 * n && m.streams_stalled() >= n / 4 && m.outcome(Outcome::Rejected) > 0
    })
    .await;
    let (begun, mut have_begun) = tokio::sync::mpsc::channel(16);
    // Only these clients have `begun`: when they have failed, nobody waits for them.
    let traffic = &traffic;
    let cut_off = together((0..slots / 4).map(move |_| traffic.clone().is_cut_off(begun.clone())));
    for _ in 0..slots / 4 {
        have_begun.recv().await.unwrap();
    }
    let (engine, t) = (rig.engine.clone(), Instant::now());
    tokio::task::spawn_blocking(move || engine.drain(GRACE)).await.unwrap().unwrap();
    assert!((GRACE..GRACE + STUCK).contains(&t.elapsed()), "a drain of {:?}", t.elapsed());
    assert_eq!((rig.engine.health(), occupied(&rig)), (Health::Stopped, (0, 0, 0)));

    let seen: Vec<Seen> = [clients.await, cut_off.await].concat().concat();
    let _ = stop.send(());
    tokio::time::timeout(STUCK, server).await.expect("the server does not end").unwrap().unwrap();
    let st = rig.engine.stats();
    until("the server has counted what the engine has", || ended(&rig) == st.completed + st.cancelled + st.failed).await;
    let count = |what: fn(&Seen) -> bool| seen.iter().filter(|s| what(s)).count() as u64;
    let [length, cancelled, rejected, stalled] = [m.outcome(Outcome::Length), m.outcome(Outcome::Cancelled), m.outcome(Outcome::Rejected), m.streams_stalled()];
    let what = format!("{length} whole, {cancelled} cancelled, {rejected} rejected, {stalled} stalled, {st:?}");
    println!("c{slots}: {what}");
    assert_eq!((length - alone, st.failed), (count(|s| *s == Seen::Whole), 0), "{what}");
    assert_eq!(ended(&rig), length + cancelled, "{what}");
    let without_answer = count(|s| matches!(s, Seen::Error(_) | Seen::Beginning | Seen::Stalled));
    assert!((without_answer..=without_answer + count(|s| *s == Seen::Nothing)).contains(&(cancelled + rejected)), "{without_answer} without an answer; {what}");
    assert!(stalled <= count(|s| *s == Seen::Stalled), "{what}");
    // Of those refused, the clients that read saw why: a full queue, or the drain, at least the last time.
    // The engine may have refused a request more than once: it asks again when a place comes back.
    let queue_full = count(|s| *s == Seen::Error("queue_full".into()));
    assert!(st.rejected_queue_full >= queue_full, "{what}");
    assert!(rejected >= queue_full + 2 * n, "{queue_full} saw a full queue; {what}");
}

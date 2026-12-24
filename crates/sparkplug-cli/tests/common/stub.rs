//! A deterministic OpenAI-compatible chat server for tests: what `bench --url` is driven against,
//! in-process from the crate's unit tests and as the target of the binary in `tests/`.
//!
//! Its "model" answers a request with words drawn from a hash of the request, so the same request
//! always gets the same answer and a longer answer extends a shorter one. Its "tokenizer" counts
//! words: a message costs its words plus three, a prompt one more. One word is one token and one
//! stream event. A [`Fault`] makes it break one rule a client must notice.
//!
//! It counts a decode step for every token after the first, with the drafts of the K the request ran
//! at: the one it names (`x_mtp_k`), else the server's own. Where that is its engine's to choose, the
//! first third of a request drafts two tokens a step and the rest one.
//!
//! With [`Options::one_engine`] a prompt holds up the streams that write, as on an engine of one thread, and
//! prompts are cached with a checkpoint at every 64th token. Its `/metrics` then say both.
#![allow(dead_code)]
use std::collections::HashSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const VOCABULARY: [&str; 16] =
    ["amber", "birch", "cedar", "delta", "ember", "fjord", "grove", "heron", "ivory", "jetty", "kelp", "larch", "moss", "north", "ochre", "pine"];

/// One rule broken on purpose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    None,
    /// The same request is answered differently every time.
    Unstable,
    /// Streams end without `[DONE]`.
    NoDone,
    /// `usage.completion_tokens` counts more than `max_tokens`.
    Overcount,
    /// Stop strings are ignored.
    IgnoresStop,
    /// A request's own K is ignored.
    IgnoresK,
    /// `stream_options.include_usage` is ignored.
    NoUsage,
    /// Every chat completion is a 500.
    Broken,
    /// Every one after this many.
    BrokenAfter(u64),
}

#[derive(Debug, Clone)]
pub struct Options {
    /// `x_sparkplug.residency` of the model entry; `None` for a server that is not sparkplug
    /// (no `x_sparkplug`, no `/metrics`).
    pub residency: Option<&'static str>,
    /// The K of a request that names none; `None` where the engine chooses it.
    pub mtp_k: Option<u8>,
    /// Its requests are counted as lossy: a router that prunes more than the model card.
    pub lossy: bool,
    pub max_model_len: u64,
    /// Chat completions answered at once; one more gets a 429.
    pub max_active: usize,
    /// Time per generated token.
    pub token_delay: Duration,
    /// Time before the first token, per prompt token.
    pub prompt_token_delay: Duration,
    pub api_key: Option<&'static str>,
    /// A prompt that comes again is restored from a prefix cache, in whole blocks of 64 tokens.
    pub prefix_cache: bool,
    /// The answer to a later turn begins with another token where its prompt came from the prefix cache, one that is
    /// less likely by this much.
    pub cache_moves: Option<f64>,
    /// The first token of every answer has no text, as the mark that opens the reasoning of a model.
    pub marked: bool,
    /// Decode steps of one token each that the server ran before its first request here.
    pub past_steps: u64,
    pub fault: Fault,
    /// Prompts and tokens take turns, and prompts are cached.
    pub one_engine: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            residency: Some("device"),
            mtp_k: Some(2),
            lossy: false,
            max_model_len: 131_072,
            max_active: 64,
            token_delay: Duration::ZERO,
            prompt_token_delay: Duration::ZERO,
            api_key: None,
            prefix_cache: false,
            cache_moves: None,
            marked: false,
            past_steps: 0,
            fault: Fault::None,
            one_engine: false,
        }
    }
}

/// What [`Options::one_engine`] counts, times in µs.
#[derive(Default)]
struct Streams {
    /// Streams that have written and are not over.
    writing: u64,
    /// Long pauses of these (0.1 s or more) while a prompt was read, and the time lost in them.
    pauses: u64,
    lost: u64,
    /// Pieces of text after the first of each stream, and the time between them.
    gaps: u64,
    wrote: u64,
    /// The prompts so far, each as its tokens.
    prompts: Vec<Vec<String>>,
    /// Prompt tokens that were read.
    read: u64,
    /// How many have had their turn on the engine.
    served: u64,
}

#[derive(Default)]
pub struct Counters {
    streams: Mutex<Streams>,
    /// How many have asked for a turn on the engine, and a call to them when one is over.
    asked: AtomicU64,
    turn: Condvar,
    /// Chat completions answered (not the refused ones), and those of them that ran without the drafter.
    pub completions: AtomicU64,
    exact: AtomicU64,
    steps: AtomicU64,
    drafted: [AtomicU64; 2],
    /// `x_mtp_k` of every one of them, in the order they came.
    pub asked_k: Mutex<Vec<Option<u64>>>,
    /// Chat completions refused with 429.
    pub refused: AtomicU64,
    /// Streams the client left before their end.
    pub disconnects: AtomicU64,
    pub active: AtomicUsize,
    pub max_active_seen: AtomicUsize,
    unstable: AtomicU64,
    seen: Mutex<HashSet<String>>,
}

pub struct Stub {
    pub url: String,
    pub counters: Arc<Counters>,
}

struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: String,
}

fn read_request(s: &TcpStream) -> Option<Request> {
    let mut r = BufReader::new(s.try_clone().ok()?);
    let mut line = String::new();
    if r.read_line(&mut line).ok()? == 0 {
        return None;
    }
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next()?.to_string(), parts.next()?.to_string());
    let mut headers = vec![];
    loop {
        let mut h = String::new();
        if r.read_line(&mut h).ok()? == 0 || h.trim().is_empty() {
            break;
        }
        let (k, v) = h.trim().split_once(':')?;
        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
    }
    let len: usize = headers.iter().find(|(k, _)| k == "content-length").and_then(|(_, v)| v.parse().ok()).unwrap_or(0);
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).ok()?;
    Some(Request { method, path, headers, body: String::from_utf8_lossy(&body).into_owned() })
}

fn respond(s: &mut TcpStream, status: u16, content_type: &str, body: &str) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        429 => "Too Many Requests",
        _ => "Internal Server Error",
    };
    let retry = if status == 429 { "Retry-After: 1\r\n" } else { "" };
    let _ = s.write_all(
        format!("HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{retry}Connection: close\r\n\r\n{body}", body.len())
            .as_bytes(),
    );
}

fn error(s: &mut TcpStream, status: u16, kind: &str, code: &str, message: &str) {
    respond(s, status, "application/json", &json!({"error": {"message": message, "type": kind, "param": null, "code": code}}).to_string());
}

fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Words plus three per message, plus one.
pub fn prompt_tokens(messages: &Value) -> u64 {
    let empty = vec![];
    1 + messages.as_array().unwrap_or(&empty).iter().map(|m| 3 + m["content"].as_str().unwrap_or("").split_whitespace().count() as u64).sum::<u64>()
}

/// The tokens of a prompt: three for the role of each message, and its words.
fn tokens(messages: &Value) -> Vec<String> {
    let empty = vec![];
    let of = |m: &Value| {
        let role = m["role"].as_str().unwrap_or("").to_string();
        [role, "[".into(), "]".into()].into_iter().chain(m["content"].as_str().unwrap_or("").split_whitespace().map(String::from)).collect::<Vec<_>>()
    };
    std::iter::once("<s>".to_string()).chain(messages.as_array().unwrap_or(&empty).iter().flat_map(of)).collect()
}

/// Runs on the one engine, in the order of the calls. A lock alone would go to whoever is quickest: on a busy machine a
/// stream writes its whole answer before a prompt gets it.
fn on_the_engine<T>(c: &Counters, run: impl FnOnce(&mut Streams) -> T) -> T {
    let mine = c.asked.fetch_add(1, Ordering::SeqCst);
    let mut e = c.turn.wait_while(c.streams.lock().unwrap(), |e| e.served != mine).unwrap();
    let out = run(&mut e);
    e.served += 1;
    drop(e);
    c.turn.notify_all();
    out
}

/// Reads a prompt on the one engine, for which every stream that writes waits. Returns how much of it was cached.
fn read_on_the_engine(o: &Options, c: &Counters, prompt: Vec<String>) -> u64 {
    on_the_engine(c, |e| {
        let common = |other: &Vec<String>| other.iter().zip(&prompt).take_while(|(a, b)| a == b).count();
        let cached = e.prompts.iter().map(common).max().unwrap_or(0).min(prompt.len() - 1) / 64 * 64;
        let took = o.prompt_token_delay * (prompt.len() - cached) as u32;
        std::thread::sleep(took);
        if took >= Duration::from_millis(100) {
            e.pauses += e.writing;
            e.lost += e.writing * took.as_micros() as u64;
        }
        e.read += (prompt.len() - cached) as u64;
        e.prompts.push(prompt);
        cached as u64
    })
}

/// The turns of one stream on the one engine.
struct Turns<'a> {
    c: &'a Counters,
    last: Option<Instant>,
}

impl Turns<'_> {
    fn token(&mut self, took: Duration) {
        on_the_engine(self.c, |e| {
            std::thread::sleep(took);
            let now = Instant::now();
            match self.last.replace(now) {
                Some(last) => (e.gaps, e.wrote) = (e.gaps + 1, e.wrote + (now - last).as_micros() as u64),
                None => e.writing += 1,
            }
        });
    }
}

impl Drop for Turns<'_> {
    fn drop(&mut self) {
        if self.last.is_some() {
            self.c.streams.lock().unwrap().writing -= 1;
        }
    }
}

/// The answer to a request, one piece per token; greedy ignores the seed.
pub fn answer(messages: &Value, temperature: f64, seed: u64, max_tokens: u64, salt: u64) -> Vec<String> {
    let sampled = if temperature > 0.0 { mix(seed ^ temperature.to_bits()) } else { 0 };
    let h = fnv(&messages.to_string()) ^ sampled ^ salt;
    (0..max_tokens)
        .map(|i| format!(" {}", VOCABULARY[(mix(h.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15))) % VOCABULARY.len() as u64) as usize]))
        .collect()
}

/// Counts a request as active until dropped.
struct Active<'a>(&'a Counters);

impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

fn chat(o: &Options, c: &Counters, s: &mut TcpStream, body: &str) {
    let Ok(v) = serde_json::from_str::<Value>(body) else {
        return error(s, 400, "invalid_request_error", "invalid_json", "the body is not JSON");
    };
    let active = c.active.fetch_add(1, Ordering::SeqCst) + 1;
    let _active = Active(c);
    if active > o.max_active {
        c.refused.fetch_add(1, Ordering::SeqCst);
        return error(s, 429, "rate_limit_error", "queue_full", "the queue is full");
    }
    c.max_active_seen.fetch_max(active, Ordering::SeqCst);
    if o.fault == Fault::Broken || matches!(o.fault, Fault::BrokenAfter(n) if c.completions.load(Ordering::SeqCst) >= n) {
        return error(s, 500, "server_error", "internal_error", "broken on purpose");
    }
    c.completions.fetch_add(1, Ordering::SeqCst);
    c.asked_k.lock().unwrap().push(v["x_mtp_k"].as_u64());
    let k = v["x_mtp_k"].as_u64().filter(|_| o.fault != Fault::IgnoresK).map(|k| k as u8).or(o.mtp_k);
    c.exact.fetch_add(u64::from(k == Some(0)), Ordering::SeqCst);
    let messages = &v["messages"];
    if !messages.is_array() {
        return error(s, 400, "invalid_request_error", "invalid_messages", "messages must be an array");
    }
    let p = prompt_tokens(messages);
    let max_tokens = v["max_tokens"].as_u64().or(v["max_completion_tokens"].as_u64()).unwrap_or(16);
    if p + max_tokens > o.max_model_len {
        return error(s, 400, "invalid_request_error", "context_length_exceeded", "the prompt and max_tokens exceed the context");
    }
    let stream = v["stream"].as_bool().unwrap_or(false);
    let model = v["model"].as_str().unwrap_or("stub").to_string();
    let salt = if o.fault == Fault::Unstable { 1 + c.unstable.fetch_add(1, Ordering::SeqCst) } else { 0 };
    // Nothing of this comes from the cache, or stays in it.
    let bypass = v["x_cache"] == "bypass";
    let later = messages.as_array().is_some_and(|m| m.len() > 1);
    let cached = if bypass {
        0
    } else if o.one_engine {
        read_on_the_engine(o, c, tokens(messages))
    } else {
        std::thread::sleep(o.prompt_token_delay * p as u32);
        let again = o.prefix_cache && !c.seen.lock().unwrap().insert(messages.to_string());
        if again && later && o.cache_moves.is_some() {
            p - 1
        } else if again {
            p / 64 * 64
        } else {
            0
        }
    };
    let tools = v["tools"].as_array().is_some_and(|t| !t.is_empty());
    let (mut pieces, mut finish) = (answer(messages, v["temperature"].as_f64().unwrap_or(1.0), v["seed"].as_u64().unwrap_or(0), max_tokens, salt), "length");
    let instead = o.cache_moves.map(|less| (" moved", less));
    if let (Some((other, _)), Some(first), true) = (instead, pieces.first_mut(), later && cached > 0) {
        *first = other.to_string();
    }
    // A stop string ends the answer where it first occurs and is not returned.
    let stops: Vec<String> = match &v["stop"] {
        Value::String(x) => vec![x.clone()],
        Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        _ => vec![],
    };
    let text: String = pieces.concat();
    let cut = stops.iter().filter(|x| !x.is_empty()).filter_map(|x| text.find(x.as_str())).min();
    if let (Some(cut), true) = (cut, o.fault != Fault::IgnoresStop) {
        let (mut kept, mut used) = (vec![], 0usize);
        for piece in pieces {
            if used >= cut {
                break;
            }
            let take = piece.len().min(cut - used);
            kept.push(piece[..take].to_string());
            used += piece.len();
        }
        (pieces, finish) = (kept, "stop");
    }
    if let (true, Some(first)) = (o.marked, pieces.first_mut()) {
        first.clear();
    }
    let mut completion = pieces.len() as u64;
    if o.fault == Fault::Overcount {
        completion = max_tokens + 1;
    }
    let call = json!({"id": "call_stub0001", "type": "function", "function": {"name": v["tools"][0]["function"]["name"].as_str().unwrap_or("tool"), "arguments": "{\"city\":\"Paris\"}"}});
    if tools {
        (pieces, finish, completion) = (vec![], "tool_calls", 6);
    }
    for step in 1..pieces.len() {
        c.steps.fetch_add(1, Ordering::SeqCst);
        let drafts = k.unwrap_or(if step <= pieces.len() / 3 { 2 } else { 1 });
        for position in c.drafted.iter().take(drafts as usize) {
            position.fetch_add(1, Ordering::SeqCst);
        }
    }
    let usage =
        json!({"prompt_tokens": p, "completion_tokens": completion, "total_tokens": p + completion, "prompt_tokens_details": {"cached_tokens": cached}});
    if !stream {
        std::thread::sleep(o.token_delay * pieces.len() as u32);
        let message =
            if tools { json!({"role": "assistant", "content": null, "tool_calls": [call]}) } else { json!({"role": "assistant", "content": pieces.concat()}) };
        let likely = |piece: &String| {
            let own = json!({"token": piece, "logprob": -0.5});
            let other = instead.map(|(other, less)| json!({"token": other, "logprob": -0.5 - less}));
            json!({"token": piece, "logprob": -0.5, "top_logprobs": std::iter::once(own).chain(other).collect::<Vec<_>>()})
        };
        let logprobs = (v["logprobs"] == true).then(|| json!({"content": pieces.iter().map(likely).collect::<Vec<_>>()}));
        let body = json!({"id": "chatcmpl-stub", "object": "chat.completion", "created": 0, "model": model,
                          "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": logprobs}], "usage": usage});
        return respond(s, 200, "application/json", &body.to_string());
    }
    let chunk = |delta: Value, finish: Value| json!({"id": "chatcmpl-stub", "object": "chat.completion.chunk", "created": 0, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    let send = |s: &mut TcpStream, data: String| s.write_all(format!("data: {data}\n\n").as_bytes()).and_then(|_| s.flush());
    if s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n").is_err() {
        return;
    }
    let gone = |c: &Counters| {
        c.disconnects.fetch_add(1, Ordering::SeqCst);
    };
    // A sparkplug server sends the role with the first token, others as soon as they have the request.
    let with_the_role = o.residency.is_some();
    let mut turns = Turns { c, last: None };
    let mut turn = || if o.one_engine { turns.token(o.token_delay) } else { std::thread::sleep(o.token_delay) };
    if with_the_role {
        turn();
    }
    if send(s, chunk(json!({"role": "assistant", "content": ""}), Value::Null).to_string()).is_err() {
        return gone(c);
    }
    if tools {
        let delta = json!({"tool_calls": [{"index": 0, "id": call["id"], "type": "function", "function": call["function"]}]});
        if send(s, chunk(delta, Value::Null).to_string()).is_err() {
            return gone(c);
        }
    }
    for (i, piece) in pieces.iter().enumerate() {
        if i > 0 || !with_the_role {
            turn();
        }
        if piece.is_empty() {
            continue;
        }
        if send(s, chunk(json!({"content": piece}), Value::Null).to_string()).is_err() {
            return gone(c);
        }
    }
    let mut tail = vec![chunk(json!({}), json!(finish)).to_string()];
    if v["stream_options"]["include_usage"].as_bool().unwrap_or(false) && o.fault != Fault::NoUsage {
        tail.push(json!({"id": "chatcmpl-stub", "object": "chat.completion.chunk", "created": 0, "model": model, "choices": [], "usage": usage}).to_string());
    }
    if o.fault != Fault::NoDone {
        tail.push("[DONE]".into());
    }
    for data in tail {
        if send(s, data).is_err() {
            return gone(c);
        }
    }
}

/// The series of the streams and of the prompt cache. All streams are one class, and none is compared with another.
fn streams_page(e: &Streams) -> String {
    let seconds = |us: u64| us as f64 / 1e6;
    format!(
        "sparkplug_stream_pauses_total{{cause=\"prompt\"}} {}\nsparkplug_stream_pauses_total{{cause=\"unknown\"}} 0\n\
         sparkplug_stream_pause_lost_seconds_total{{cause=\"prompt\"}} {}\nsparkplug_stream_pause_lost_seconds_total{{cause=\"unknown\"}} 0\n\
         sparkplug_stream_pause_spans_missed_total 0\n\
         sparkplug_stream_gap_seconds_sum{{streams=\"16\"}} {}\nsparkplug_stream_gap_seconds_count{{streams=\"16\"}} {}\n\
         sparkplug_stream_piece_tokens_total{{streams=\"16\"}} {}\n\
         sparkplug_prefix_cache_read_tokens_total{{reason=\"never_seen\"}} {}\n",
        e.pauses,
        seconds(e.lost),
        seconds(e.wrote),
        e.gaps,
        e.gaps,
        e.read
    )
}

fn handle(o: &Options, c: &Counters, mut s: TcpStream) {
    let Some(req) = read_request(&s) else { return };
    if let Some(key) = o.api_key {
        if !req.headers.iter().any(|(k, v)| k == "authorization" && v == &format!("Bearer {key}")) {
            return error(&mut s, 401, "authentication_error", "invalid_api_key", "missing or wrong API key");
        }
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/healthz") => {
            let body = json!({"status": "ready", "state": "ready", "queue_depth": 0, "active": c.active.load(Ordering::SeqCst), "max_concurrency": o.max_active, "uptime_s": 1.0});
            respond(&mut s, 200, "application/json", &body.to_string())
        }
        ("GET", "/v1/models") => {
            let mut entry = json!({"id": "stub-model", "object": "model", "created": 0, "owned_by": "tests", "max_model_len": o.max_model_len});
            if let Some(residency) = o.residency {
                entry["x_sparkplug"] = json!({"arch": "nemochonk_nano", "recipe": "w25-int4-mxfp8", "artifact_uuid": "00112233445566778899aabbccddeeff",
                                               "mtp_k": o.mtp_k.map_or(json!("auto"), |k| json!(k)), "residency": residency, "max_concurrency": o.max_active});
            }
            respond(&mut s, 200, "application/json", &json!({"object": "list", "data": [entry, {"id": "other-model", "object": "model"}]}).to_string())
        }
        ("GET", "/metrics") if o.residency.is_some() => {
            let n = |counter: &AtomicU64| counter.load(Ordering::SeqCst);
            let (all, exact, steps, drafted) = (n(&c.completions), n(&c.exact), n(&c.steps), [n(&c.drafted[0]), n(&c.drafted[1])]);
            // 2.25 tokens a step of these requests, and one of those before them: the gauge is over all.
            let all_steps = o.past_steps + steps;
            let mean_a = (o.past_steps as f64 + 2.25 * steps as f64) / all_steps.max(1) as f64;
            let (k0, spec, lossy) = if o.lossy { (0, 0, all) } else { (exact, all - exact, 0) };
            let text = format!(
                "# TYPE sparkplug_build_info gauge\nsparkplug_build_info{{version=\"0.1.0\",git_sha=\"0a1b2c3d4e5f\",arch=\"nemochonk_nano\"}} 1\n\
                 # TYPE sparkplug_requests_by_mode_total counter\nsparkplug_requests_by_mode_total{{mode=\"lossless_k0\"}} {k0}\n\
                 sparkplug_requests_by_mode_total{{mode=\"speculative\"}} {spec}\nsparkplug_requests_by_mode_total{{mode=\"lossy\"}} {lossy}\n\
                 sparkplug_requests_total{{outcome=\"failed\"}} 0\nsparkplug_mean_accepted_tokens {mean_a}\nsparkplug_decode_step_seconds_count {all_steps}\n\
                 sparkplug_mtp_drafted_total{{position=\"0\"}} {}\nsparkplug_mtp_drafted_total{{position=\"1\"}} {}\n\
                 sparkplug_mtp_accepted_total{{position=\"0\"}} 0\nsparkplug_mtp_accepted_total{{position=\"1\"}} 0\n\
                 sparkplug_router_routes_total {}\nsparkplug_router_rows_total {}\n",
                drafted[0],
                drafted[1],
                // Every step routes its rows in 4 blocks, each row to 7 experts and now and then to 8.
                steps * 4 * 7 + steps / 2,
                steps * 4
            );
            let text = if o.one_engine { text + &streams_page(&c.streams.lock().unwrap()) } else { text };
            respond(&mut s, 200, "text/plain; version=0.0.4", &text)
        }
        ("POST", "/v1/chat/completions") => chat(o, c, &mut s, &req.body),
        _ => error(&mut s, 404, "invalid_request_error", "not_found", "no such route"),
    }
}

impl Stub {
    /// Serves on a free local port until the process ends.
    pub fn start(options: Options) -> Stub {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free local port");
        let url = format!("http://{}", listener.local_addr().expect("a bound socket"));
        let counters = Arc::new(Counters::default());
        let (o, c) = (Arc::new(options), counters.clone());
        std::thread::spawn(move || {
            for s in listener.incoming().flatten() {
                let (o, c) = (o.clone(), c.clone());
                std::thread::spawn(move || handle(&o, &c, s));
            }
        });
        Stub { url, counters }
    }

    pub fn completions(&self) -> u64 {
        self.counters.completions.load(Ordering::SeqCst)
    }

    pub fn refused(&self) -> u64 {
        self.counters.refused.load(Ordering::SeqCst)
    }

    pub fn disconnects(&self) -> u64 {
        self.counters.disconnects.load(Ordering::SeqCst)
    }
}

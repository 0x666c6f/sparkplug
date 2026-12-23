//! A CPU-only stand-in for an OpenAI-compatible inference server, for the tests and for a dry run
//! of the harness (`prod-bench mock-serve`): no model, no GPU, timed SSE streams of placeholder
//! tokens, and the side channels the harness reads — `usage` with cached prompt tokens, MTP
//! counters and sparkplug's mode tag on `/metrics`, and `x_sparkplug` on `/v1/models`, in the
//! dialect of sparkplug or of vLLM.
//!
//! A streamed answer depends on its prompt and nothing else, as greedy decoding does. The mock has
//! just enough of a brain for the quality runners: a GSM8K question is answered with
//! `#### <its last integer>`, a Needle prompt with the identifier it asks for. A request that sets
//! `ignore_eos` gets placeholder tokens whatever it asks. Its prefix cache never forgets a prompt, and has what
//! only requests at K = 0 have computed for their like alone. A request with `"x_cache": "bypass"` has no part in it.
//!
//! A request runs at the K it names (`x_mtp_k`), else at the mock's own. With more than
//! [`FULL_K_STREAMS`] streams at once each of them gets one draft at most, as sparkplug does it. A mock
//! that chooses for itself ([`K::Auto`]) draws that line one stream later, so that the two differ.
//!
//! It answers every request at once, unless it is given slots: then so many run and the others wait in
//! the order they came, and with a limit on that queue the next is refused with HTTP 429, as sparkplug does.
//!
//! It can fail the way servers do: give requests up in the middle of their answers ([`MockConfig::gives_up`]), or be gone
//! from one request on ([`MockConfig::dies_at`]).
//!
//! The mock says it runs the model `mock`, on which no gate is judged ([`crate::report`]): a dry
//! run passes nothing. The tests give it the real model's name.
use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use serde_json::{json, Value};

use crate::gsm8k::INSTRUCTION;
use crate::k::{self, K};
use crate::prompts;

/// The most streams at once that get two drafts a step (`--mtp-full-batch` of `sparkplug serve`).
pub const FULL_K_STREAMS: usize = 3;

/// Whose dialect the mock speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    /// `x_sparkplug` on `/v1/models`, `reasoning` deltas, cached tokens in `usage`, `sparkplug_*` series.
    Sparkplug,
    /// `owned_by: vllm`, `reasoning_content` deltas, no prompt token details, `vllm:*` series.
    Vllm,
}

#[derive(Debug, Clone)]
pub struct MockConfig {
    pub flavor: Flavor,
    pub model: String,
    /// `x_sparkplug`: what the server says it runs.
    pub arch: String,
    pub recipe: String,
    /// The K of a request that names none.
    pub mtp_k: K,
    /// What it says it runs at once.
    pub max_concurrency: u64,
    pub max_model_len: u64,
    /// Requests are tagged `lossy` instead of `speculative` or `lossless_k0`.
    pub lossy: bool,
    /// Runs every request at its own K and says nothing about it.
    pub ignores_k: bool,
    /// Requests it does run at once; `None`: all of them.
    pub slots: Option<usize>,
    /// Requests that may wait for a slot; `None`: any number.
    pub queue: Option<usize>,
    pub first_token_ms: u64,
    /// Prompt tokens it reads a second, those in its prefix cache aside; `None`: a prompt costs no time.
    pub prefill_tok_s: Option<u64>,
    pub chunk_ms: u64,
    /// Tokens per streamed chunk: 1 + accepted drafts, as a server with MTP sends them. At most 1 + K.
    pub tokens_per_chunk: u64,
    /// Whether `ignore_eos` is obeyed; if not, a stream stops with `stop` after `natural_tokens`.
    pub honor_ignore_eos: bool,
    pub natural_tokens: u64,
    /// Leading tokens of a stream sent as reasoning rather than content.
    pub reasoning_tokens: u64,
    pub api_key: Option<String>,
    /// Needle answers wrapped in a sentence (an answer the study's check rejects).
    pub chatty_needle: bool,
    /// The second half of a stream comes out wrong when other streams run next to it.
    pub mixes_streams: bool,
    /// Resumes requests with drafts from what requests at K = 0 have computed.
    pub resumes_undrafted: bool,
    /// The requests it gives up, by the order they came in, from 0: HTTP 200, half an answer and `finish_reason` `abort`,
    /// which is what vLLM makes of those it still has when it shuts down.
    pub gives_up: Range<u64>,
    /// The request, counted likewise, at which it dies: that one and all after it find their connections closed without a
    /// word, whatever they ask for. What it has begun it finishes.
    pub dies_at: Option<u64>,
}

impl Default for MockConfig {
    fn default() -> MockConfig {
        MockConfig {
            flavor: Flavor::Sparkplug,
            model: "mock-model".into(),
            arch: "mock".into(),
            recipe: "mock".into(),
            mtp_k: K::Fixed(2),
            max_concurrency: 8,
            max_model_len: 131_072,
            lossy: false,
            ignores_k: false,
            slots: None,
            queue: None,
            first_token_ms: 5,
            prefill_tok_s: None,
            chunk_ms: 2,
            tokens_per_chunk: 1,
            honor_ignore_eos: true,
            natural_tokens: 64,
            reasoning_tokens: 4,
            api_key: None,
            chatty_needle: false,
            mixes_streams: false,
            resumes_undrafted: false,
            gives_up: 0..0,
            dies_at: None,
        }
    }
}

const MODES: [&str; 3] = ["lossless_k0", "speculative", "lossy"];

/// Who runs and who waits.
#[derive(Debug, Default)]
struct Line {
    running: usize,
    waiting: VecDeque<u64>,
    came: u64,
}

/// What the mock saw.
#[derive(Debug, Default)]
struct State {
    line: Mutex<Line>,
    moved: Condvar,
    refused: AtomicU64,
    requests: AtomicU64,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    /// Requests by mode, in the order of [`MODES`].
    modes: [AtomicU64; 3],
    steps: AtomicU64,
    drafted: [AtomicU64; 2],
    accepted: [AtomicU64; 2],
    /// The prompts in the prefix cache, and whether a request with drafts has computed each.
    seen_prompts: Mutex<Vec<(String, bool)>>,
    bodies: Mutex<Vec<Value>>,
}

impl State {
    /// Waits for a slot, first come first served; `false` if the queue is full.
    fn enter(&self, cfg: &MockConfig) -> bool {
        let slots = cfg.slots.unwrap_or(usize::MAX);
        let mut line = self.line.lock().unwrap_or_else(|e| e.into_inner());
        if line.running >= slots && line.waiting.len() >= cfg.queue.unwrap_or(usize::MAX) {
            return false;
        }
        line.came += 1;
        let me = line.came;
        line.waiting.push_back(me);
        while line.running >= slots || line.waiting.front() != Some(&me) {
            line = self.moved.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        line.waiting.pop_front();
        line.running += 1;
        // The next in line may have a slot as well.
        self.moved.notify_all();
        true
    }

    fn leave(&self) {
        self.line.lock().unwrap_or_else(|e| e.into_inner()).running -= 1;
        self.moved.notify_all();
    }

    /// The part of a prompt that the prefix cache has for a request.
    fn known(&self, cfg: &MockConfig, body: &Value, k: K) -> f64 {
        let (prompt, any) = (prompt_text(body), k == K::Fixed(0) || cfg.resumes_undrafted);
        let seen = self.seen_prompts.lock().unwrap_or_else(|e| e.into_inner());
        let there = seen.iter().filter(|(_, drafted)| (*drafted || any) && body["x_cache"] != "bypass");
        let common = |(s, _): &(String, bool)| s.bytes().zip(prompt.bytes()).take_while(|(a, b)| a == b).count();
        there.map(common).max().unwrap_or(0) as f64 / prompt.len().max(1) as f64
    }
}

/// A running mock; stops accepting when dropped.
pub struct MockServer {
    addr: SocketAddr,
    state: Arc<State>,
    stop: Arc<AtomicBool>,
}

impl MockServer {
    /// Binds `127.0.0.1:port` (0: any free port) and serves on background threads.
    pub fn start(cfg: MockConfig, port: u16) -> io::Result<MockServer> {
        let l = TcpListener::bind(("127.0.0.1", port))?;
        let addr = l.local_addr()?;
        let (state, stop) = (Arc::new(State::default()), Arc::new(AtomicBool::new(false)));
        let (st, sp, cfg) = (state.clone(), stop.clone(), Arc::new(cfg));
        std::thread::spawn(move || {
            for s in l.incoming() {
                if sp.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(s) = s else { continue };
                let (st, cfg) = (st.clone(), cfg.clone());
                std::thread::spawn(move || {
                    let _ = s.set_nodelay(true);
                    let _ = handle(&cfg, &st, s);
                });
            }
        });
        Ok(MockServer { addr, state, stop })
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Chat requests answered so far.
    pub fn requests(&self) -> u64 {
        self.state.requests.load(Ordering::SeqCst)
    }

    /// Chat requests turned away because the queue was full.
    pub fn refused(&self) -> u64 {
        self.state.refused.load(Ordering::SeqCst)
    }

    /// The most chat requests that ran at once.
    pub fn max_in_flight(&self) -> usize {
        self.state.max_in_flight.load(Ordering::SeqCst)
    }

    /// Every chat request body received, in arrival order.
    pub fn bodies(&self) -> Vec<Value> {
        self.state.bodies.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Wakes the accept loop so that it sees the flag.
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
    }
}

struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn read_request(s: &TcpStream) -> io::Result<Option<Request>> {
    let mut r = BufReader::new(s.try_clone()?);
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or_default().to_string(), parts.next().unwrap_or_default().to_string());
    let mut headers = vec![];
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.trim().split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    let len: usize = headers.iter().find(|(k, _)| k == "content-length").and_then(|(_, v)| v.parse().ok()).unwrap_or(0);
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok(Some(Request { method, path, headers, body }))
}

fn respond(s: &mut TcpStream, status: u16, content_type: &str, body: &str) -> io::Result<()> {
    write!(s, "HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    s.flush()
}

fn error(s: &mut TcpStream, status: u16, message: &str) -> io::Result<()> {
    respond(s, status, "application/json", &json!({"error": {"message": message, "code": status}}).to_string())
}

fn handle(cfg: &MockConfig, st: &State, mut s: TcpStream) -> io::Result<()> {
    let Some(req) = read_request(&s)? else { return Ok(()) };
    if cfg.dies_at.is_some_and(|n| st.requests.load(Ordering::SeqCst) > n) {
        return Ok(());
    }
    let path = req.path.split('?').next().unwrap_or_default().to_string();
    let open = matches!(path.as_str(), "/healthz" | "/health" | "/metrics");
    if let Some(key) = cfg.api_key.as_deref().filter(|_| !open) {
        let auth = req.headers.iter().find(|(k, _)| k == "authorization").map(|(_, v)| v.as_str());
        if auth != Some(&format!("Bearer {key}")) {
            return error(&mut s, 401, "missing or wrong bearer token");
        }
    }
    match (req.method.as_str(), path.as_str()) {
        ("GET", "/healthz" | "/health") => respond(&mut s, 200, "application/json", r#"{"status":"ready"}"#),
        ("GET", "/v1/models") => respond(&mut s, 200, "application/json", &models(cfg).to_string()),
        ("GET", "/metrics") => respond(&mut s, 200, "text/plain; version=0.0.4", &metrics(cfg, st)),
        ("POST", "/v1/chat/completions") => {
            let Ok(body) = serde_json::from_slice::<Value>(&req.body) else { return error(&mut s, 400, "the body is not JSON") };
            if body["model"] != cfg.model.as_str() {
                return error(&mut s, 404, &format!("the model `{}` does not exist", body["model"]));
            }
            let k = match &body["x_mtp_k"] {
                _ if cfg.ignores_k => cfg.mtp_k,
                Value::Null => cfg.mtp_k,
                v => match v.as_u64().filter(|k| *k <= k::MAX) {
                    Some(k) => K::Fixed(k),
                    None => return error(&mut s, 400, "`x_mtp_k` must be 0, 1 or 2"),
                },
            };
            if !st.enter(cfg) {
                st.refused.fetch_add(1, Ordering::SeqCst);
                return error(&mut s, 429, "the request queue is full; retry shortly");
            }
            let number = st.requests.fetch_add(1, Ordering::SeqCst);
            // Counted at admission, so that a scrape right after a stream's [DONE] sees it.
            let mode = if cfg.lossy { 2 } else { usize::from(k != K::Fixed(0)) };
            st.modes[mode].fetch_add(1, Ordering::SeqCst);
            st.bodies.lock().unwrap_or_else(|e| e.into_inner()).push(body.clone());
            let now = st.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            st.max_in_flight.fetch_max(now, Ordering::SeqCst);
            let gives_up = cfg.gives_up.contains(&number);
            let r = if cfg.dies_at.is_some_and(|n| number >= n) {
                Ok(())
            } else if body["stream"] == true {
                stream(cfg, st, &mut s, &body, k, gives_up)
            } else {
                complete(cfg, st, &mut s, &body, k, gives_up)
            };
            st.in_flight.fetch_sub(1, Ordering::SeqCst);
            st.leave();
            r
        }
        _ => error(&mut s, 404, "no such route"),
    }
}

fn models(cfg: &MockConfig) -> Value {
    let entry = match cfg.flavor {
        Flavor::Sparkplug => json!({
            "id": cfg.model, "object": "model", "owned_by": "sparkplug", "max_model_len": cfg.max_model_len,
            "x_sparkplug": {"arch": cfg.arch, "recipe": cfg.recipe, "artifact_uuid": "00000000000000000000000000000000", "mtp_k": cfg.mtp_k.json(),
                            "residency": "host", "max_concurrency": cfg.max_concurrency},
        }),
        Flavor::Vllm => json!({"id": cfg.model, "object": "model", "owned_by": "vllm", "max_model_len": cfg.max_model_len}),
    };
    json!({"object": "list", "data": [entry]})
}

fn metrics(cfg: &MockConfig, st: &State) -> String {
    let (d, a) = ([0, 1].map(|p| st.drafted[p].load(Ordering::SeqCst)), [0, 1].map(|p| st.accepted[p].load(Ordering::SeqCst)));
    let steps = st.steps.load(Ordering::SeqCst);
    match cfg.flavor {
        Flavor::Sparkplug => {
            let count = |(mode, n): (&str, &AtomicU64)| format!("sparkplug_requests_by_mode_total{{mode=\"{mode}\"}} {}\n", n.load(Ordering::SeqCst));
            let modes: String = MODES.into_iter().zip(&st.modes).map(count).collect();
            format!(
                "# TYPE sparkplug_build_info gauge\nsparkplug_build_info{{version=\"0.0.0\",git_sha=\"mock\",arch=\"{}\",recipe=\"{}\",artifact_uuid=\"0\"}} 1\n\
                 # TYPE sparkplug_decode_step_seconds histogram\nsparkplug_decode_step_seconds_count {steps}\n\
                 # TYPE sparkplug_mtp_drafted_total counter\nsparkplug_mtp_drafted_total{{position=\"0\"}} {}\nsparkplug_mtp_drafted_total{{position=\"1\"}} {}\n\
                 # TYPE sparkplug_mtp_accepted_total counter\nsparkplug_mtp_accepted_total{{position=\"0\"}} {}\nsparkplug_mtp_accepted_total{{position=\"1\"}} {}\n\
                 # TYPE sparkplug_requests_by_mode_total counter\n{modes}",
                cfg.arch, cfg.recipe, d[0], d[1], a[0], a[1]
            )
        }
        Flavor::Vllm => format!(
            "# TYPE vllm:spec_decode_num_drafts_total counter\nvllm:spec_decode_num_drafts_total{{engine=\"0\",model_name=\"{m}\"}} {steps}\n\
             # TYPE vllm:spec_decode_num_accepted_tokens_total counter\nvllm:spec_decode_num_accepted_tokens_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # TYPE vllm:spec_decode_num_draft_tokens_total counter\nvllm:spec_decode_num_draft_tokens_total{{engine=\"0\",model_name=\"{m}\"}} {}\n",
            a[0] + a[1],
            d[0] + d[1],
            m = cfg.model
        ),
    }
}

/// The user's text: every message's content, and right behind it the start of the answer, if it is given.
fn prompt_text(body: &Value) -> String {
    let messages: Vec<&str> = body["messages"].as_array().into_iter().flatten().filter_map(|m| m["content"].as_str()).collect();
    match messages.split_last() {
        Some((start, asked)) if body["continue_final_message"] == true => asked.join("\n") + start,
        _ => messages.join("\n"),
    }
}

/// Tokens of a prompt: the real count of a protocol prompt, else the bench prompt's ratio of 5,633
/// tokens to 13,892 characters.
pub fn prompt_tokens(text: &str) -> u64 {
    prompts::protocol_tokens(text).unwrap_or_else(|| (text.chars().count() as f64 * 5633.0 / 13892.0).round() as u64)
}

fn usage(cfg: &MockConfig, st: &State, body: &Value, k: K, completion: u64) -> Value {
    let prompt = prompt_text(body);
    let (p, known) = (prompt_tokens(&prompt), st.known(cfg, body, k));
    if body["x_cache"] != "bypass" {
        st.seen_prompts.lock().unwrap_or_else(|e| e.into_inner()).push((prompt, k != K::Fixed(0)));
    }
    let details = match cfg.flavor {
        // The last token is always computed.
        Flavor::Sparkplug => json!({"cached_tokens": ((p as f64 * known) as u64).min(p.saturating_sub(1))}),
        Flavor::Vllm => Value::Null,
    };
    json!({"prompt_tokens": p, "completion_tokens": completion, "total_tokens": p + completion, "prompt_tokens_details": details})
}

fn sse(s: &mut TcpStream, event: &Value) -> io::Result<()> {
    let data = format!("data: {event}\n\n");
    write!(s, "{:x}\r\n{data}\r\n", data.len())?;
    s.flush()
}

fn stream(cfg: &MockConfig, st: &State, s: &mut TcpStream, body: &Value, k: K, gives_up: bool) -> io::Result<()> {
    let max = body["max_tokens"].as_u64().or_else(|| body["max_completion_tokens"].as_u64()).unwrap_or(16);
    let prompt = prompt_text(body);
    // The tokens of an answer, if the prompt asks for one: a word each, the reasoning's first.
    let words = |s: &str| s.split_inclusive(' ').map(String::from).collect::<Vec<_>>();
    let reply = answer(cfg, &prompt).filter(|_| body["ignore_eos"] != true).map(|(r, c)| (words(&r), words(&c)));
    let n = match &reply {
        Some((r, c)) => max.min((r.len() + c.len()) as u64),
        None if body["ignore_eos"] == true && cfg.honor_ignore_eos => max,
        None => max.min(cfg.natural_tokens),
    };
    let (n, finish) = if gives_up { (n / 2, "abort") } else { (n, if n == max { "length" } else { "stop" }) };
    let reasoning_field = match cfg.flavor {
        Flavor::Sparkplug => "reasoning",
        Flavor::Vllm => "reasoning_content",
    };
    write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")?;
    let chunk = |delta: Value, finish: Option<&str>| json!({"id": "mock", "object": "chat.completion.chunk", "model": cfg.model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    sse(s, &chunk(json!({"role": "assistant", "content": ""}), None))?;
    let read = cfg.prefill_tok_s.map_or(0.0, |rate| prompt_tokens(&prompt) as f64 * (1.0 - st.known(cfg, body, k)) / rate as f64);
    std::thread::sleep(Duration::from_millis(cfg.first_token_ms) + Duration::from_secs_f64(read));
    let tag = prompts::fingerprint(&prompt)[..4].to_string();
    let mut sent = 0u64;
    while sent < n {
        let streams = st.in_flight.load(Ordering::SeqCst);
        let drafts = match k {
            K::Fixed(k) if streams <= FULL_K_STREAMS => k,
            K::Fixed(k) => k.min(1),
            K::Auto if streams <= FULL_K_STREAMS + 1 => 2,
            K::Auto => 1,
        };
        let per = cfg.tokens_per_chunk.clamp(1, 1 + drafts);
        // The first chunk is the prefill's one token; later chunks carry `per` tokens, of one kind.
        let reasoning = reply.as_ref().map_or(cfg.reasoning_tokens, |(r, _)| r.len() as u64);
        let k = if sent == 0 { 1 } else { per.min(n - sent).min(if sent < reasoning { reasoning - sent } else { u64::MAX }) };
        let mixed = cfg.mixes_streams && sent > n / 2 && st.in_flight.load(Ordering::SeqCst) > 1;
        let token = |i: u64| match &reply {
            Some((r, c)) => r.iter().chain(c).nth(i as usize).cloned().unwrap_or_default(),
            None => format!(" {tag}{}{i}", if mixed { '!' } else { '.' }),
        };
        let text: String = (sent..sent + k).map(token).collect();
        let field = if sent < reasoning { reasoning_field } else { "content" };
        sse(s, &chunk(json!({ field: text }), None))?;
        if sent > 0 {
            st.steps.fetch_add(1, Ordering::SeqCst);
            for p in 0..drafts as usize {
                st.drafted[p].fetch_add(1, Ordering::SeqCst);
                if k > p as u64 + 1 {
                    st.accepted[p].fetch_add(1, Ordering::SeqCst);
                }
            }
        }
        sent += k;
        if sent < n {
            std::thread::sleep(Duration::from_millis(cfg.chunk_ms));
        }
    }
    sse(s, &chunk(json!({}), Some(finish)))?;
    if body["stream_options"]["include_usage"] == true {
        sse(s, &json!({"id": "mock", "object": "chat.completion.chunk", "model": cfg.model, "choices": [], "usage": usage(cfg, st, body, k, n)}))?;
    }
    let done = "data: [DONE]\n\n";
    write!(s, "{:x}\r\n{done}\r\n0\r\n\r\n", done.len())?;
    s.flush()
}

/// The identifier a Needle prompt asks for: its last line names the project, one of its rows has the code.
fn needle_code(prompt: &str) -> Option<String> {
    let (ask, _) = prompts::NEEDLE_QUESTION.split_once(prompts::LONG_PROJECTS[0])?;
    let project = prompt.lines().last()?.strip_prefix(ask)?.strip_suffix('.')?;
    let sentence = format!("archival identifier for project {project} is ");
    let at = prompt.find(&sentence)? + sentence.len();
    Some(prompt[at..].chars().take_while(|c| c.is_ascii_alphanumeric()).collect())
}

/// The reasoning and the answer to a prompt that asks for something the mock knows.
fn answer(cfg: &MockConfig, prompt: &str) -> Option<(String, String)> {
    if let Some(q) = prompt.strip_prefix(INSTRUCTION) {
        return Some(("Add it up.".into(), format!("Working.\n\n#### {}", last_integer(q).unwrap_or("0"))));
    }
    let code = needle_code(prompt)?;
    Some(("Searching the rows.".into(), if cfg.chatty_needle { format!("The identifier is {code}.") } else { format!("{code}\n") }))
}

/// The last run of ASCII digits in a text.
fn last_integer(text: &str) -> Option<&str> {
    let b = text.as_bytes();
    let end = b.iter().rposition(u8::is_ascii_digit)? + 1;
    let start = b[..end].iter().rposition(|c| !c.is_ascii_digit()).map_or(0, |i| i + 1);
    Some(&text[start..end])
}

fn complete(cfg: &MockConfig, st: &State, s: &mut TcpStream, body: &Value, k: K, gives_up: bool) -> io::Result<()> {
    let prompt = prompt_text(body);
    let max = body["max_tokens"].as_u64().unwrap_or(16);
    let (reasoning, mut content) = answer(cfg, &prompt).unwrap_or_else(|| (String::new(), "A mock reply.".into()));
    if gives_up {
        content = content.chars().take(content.chars().count() / 2).collect();
    }
    let completion = (reasoning.split_whitespace().count() + content.split_whitespace().count()) as u64;
    let mut message = json!({"role": "assistant", "content": content});
    let field = match cfg.flavor {
        Flavor::Sparkplug => "reasoning",
        Flavor::Vllm => "reasoning_content",
    };
    message[field] = json!(reasoning);
    let finish = if gives_up {
        "abort"
    } else if completion >= max {
        "length"
    } else {
        "stop"
    };
    let v = json!({
        "id": "mock", "object": "chat.completion", "model": cfg.model, "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage(cfg, st, body, k, completion.min(max)),
    });
    respond(s, 200, "application/json", &v.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::Endpoint;

    #[test]
    fn the_last_integer_is_the_last_digit_run() {
        assert_eq!(last_integer("Tom has 3 apples and 12 pears."), Some("12"));
        assert_eq!(last_integer("7"), Some("7"));
        assert_eq!(last_integer("none"), None);
        assert_eq!(prompt_tokens(&crate::prompts::bench_prompt()), 5633);
    }

    #[test]
    fn the_mock_speaks_both_dialects_and_checks_the_key() {
        let m = MockServer::start(MockConfig { api_key: Some("k".into()), ..MockConfig::default() }, 0).unwrap();
        let t = Duration::from_secs(5);
        let open = Endpoint::parse(&m.url(), None).unwrap();
        assert_eq!(open.get("/v1/models", t).unwrap().status, 401);
        assert_eq!(open.get("/healthz", t).unwrap().status, 200, "health needs no key");
        let keyed = Endpoint::parse(&m.url(), Some("k".into())).unwrap();
        let v: Value = serde_json::from_slice(&keyed.get("/v1/models", t).unwrap().body).unwrap();
        assert_eq!(v["data"][0]["x_sparkplug"]["mtp_k"], 2);
        let r = keyed.post_json("/v1/chat/completions", r#"{"model":"other","messages":[]}"#, t).unwrap();
        assert_eq!(r.status, 404);
        for bad in ["3", "\"auto\""] {
            let r = keyed.post_json("/v1/chat/completions", &format!(r#"{{"model":"mock-model","messages":[],"x_mtp_k":{bad}}}"#), t).unwrap();
            assert_eq!(r.status, 400, "a request names a number or nothing, as in crates/sparkplug-server/src/schema.rs");
        }
        let vllm = MockServer::start(MockConfig { flavor: Flavor::Vllm, ..MockConfig::default() }, 0).unwrap();
        let ep = Endpoint::parse(&vllm.url(), None).unwrap();
        let v: Value = serde_json::from_slice(&ep.get("/v1/models", t).unwrap().body).unwrap();
        assert_eq!(v["data"][0]["owned_by"], "vllm");
        assert!(ep.get("/metrics", t).unwrap().text().contains("vllm:spec_decode_num_draft_tokens_total"));
    }
}

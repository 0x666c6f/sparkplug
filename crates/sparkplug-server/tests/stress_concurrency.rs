//! Four, eight and sixteen clients at once, on the three endpoints that generate, over real sockets.
//!
//! The engine is the real one, with its slots, its queue, its cache, its cancellations and its drain, but
//! what it says is written here: [`Dubbed`] puts the words of a script in the place of the tiny model's. So
//! every answer is known beforehand to the last character and token, whatever goes on beside it, and says
//! whose it is: words that went to the wrong client would show.
//!
//! What single requests get is the subject of the suites of the endpoints, and slow and silent clients that
//! of `stress.rs` and `clients.rs`.
mod common;

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use common::*;
use serde_json::{json, Value};
use sparkplug_core::engine::{Constraint, Dictation, Engine, Event, FinishReason, GenerateRequest, Generation};
use sparkplug_core::ids::TokenId;
use sparkplug_core::testing::{scripted_generation, ScriptedGeneration};
use sparkplug_core::{EngineError, Health, Rejected, Tokenizer};
use sparkplug_format::fixture::{N_SPECIAL, SPECIALS};
use sparkplug_format::Tekken;
use sparkplug_server::parser::next_random;
use sparkplug_server::{router, AppState, Grammar, Outcome, ServerConfig, TokenSource};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

// ---------------------------------------------------------------------------------------------
// The engine, and what it says.
// ---------------------------------------------------------------------------------------------

/// The real engine with other words. A prompt has a mark, `#` to `;`, by which its answers are found.
struct Dubbed {
    engine: Arc<Engine>,
    tok: Tekken,
    /// By mark, for each answer in the order in which they are asked for: the tokens of its steps.
    scripts: Mutex<HashMap<String, VecDeque<Vec<Vec<TokenId>>>>>,
    cached: Cached,
}

/// By mark: how much of the prompt was cached when the first of its answers began, which is the one that
/// reads it. The others go on from there.
type Cached = Arc<Mutex<HashMap<String, u64>>>;

impl TokenSource for Dubbed {
    fn submit(&self, mut req: GenerateRequest) -> Result<Generation, Rejected> {
        let prompt: Vec<u8> = req.prompt.iter().flat_map(|&id| self.tok.token_bytes(id)).collect();
        let prompt = String::from_utf8(prompt).unwrap();
        let mark = &prompt[prompt.rfind('#').expect("a prompt without a mark")..];
        let mark = &mark[..mark.find(';').unwrap()];
        let mut scripts = self.scripts.lock().unwrap();
        let answers = scripts.get_mut(mark).unwrap_or_else(|| panic!("nothing to say to {prompt:?}"));
        let steps = answers.front().unwrap_or_else(|| panic!("one answer too many to {prompt:?}"));
        let len = steps.iter().map(|step| step.len() as u32).sum();
        let ends = steps.last().and_then(|step| step.last()) == Some(&self.engine.info().eos);
        let whole = ends && len <= req.max_new_tokens;
        (req.max_new_tokens, req.ignore_eos) = (req.max_new_tokens.min(len), true);
        req.stop_token_ids.clear();
        // An answer that is held to something says the script under what holds it, which has to allow every token.
        if let Some(held) = req.constraint.take() {
            req.dictated = len;
            req.constraint = Some(Box::new(HeldScript { held, script: Dictation::of(&steps.concat()) }));
        }
        let own = self.engine.submit(req)?;
        let (generation, feed) = scripted_generation(own.id.0, 4096);
        let (cached, mark) = (self.cached.clone(), mark.to_owned());
        let begun = move |tokens: u32| {
            cached.lock().unwrap().entry(mark).or_insert(tokens.into());
        };
        tokio::spawn(dub(own, feed, answers.pop_front().unwrap(), whole, begun));
        Ok(generation)
    }

    fn ends_what_is_cancelled(&self) -> bool {
        true
    }
}

/// Allows the tokens of a script, as far as `held` does: what the server holds the answer to.
#[derive(Debug, Clone)]
struct HeldScript {
    held: Box<dyn Constraint>,
    script: Dictation,
}

impl Constraint for HeldScript {
    fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]) {
        let mut said = vec![0; masks.len()];
        self.script.masks(drafts, &mut said);
        self.held.masks(drafts, masks);
        masks.iter_mut().zip(said).for_each(|(mask, said)| *mask &= said);
    }

    fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
        let n = self.script.draft(drafts, len);
        self.held.allowed(&drafts[..n])
    }

    fn commit(&mut self, emitted: &[TokenId]) {
        self.script.commit(emitted);
        self.held.commit(emitted);
    }

    fn boxed(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
}

/// Passes on what the engine says about a generation, with the tokens of `steps` for its own. A step is said
/// when the engine has made as many tokens, as with a drafter. `begun` hears how much of the prompt was cached.
async fn dub(mut own: Generation, feed: ScriptedGeneration, steps: Vec<Vec<TokenId>>, whole: bool, begun: impl FnOnce(u32)) {
    let (mut steps, mut begun) = (steps.into_iter().peekable(), Some(begun));
    let say = |ids: &[TokenId]| drop(feed.events.try_send(Event::Tokens { ids: ids.iter().copied().collect(), logprobs: None }));
    let (mut made, mut wanted) = (0, true);
    loop {
        let event = tokio::select! {
            event = own.events.recv() => event,
            // Nothing tells that the server has cancelled it.
            _ = tokio::time::sleep(MS), if wanted => {
                if feed.cancelled() {
                    own.cancel();
                    wanted = false;
                }
                continue;
            }
        };
        match event {
            Some(Event::Tokens { ids, .. }) => {
                made += ids.len();
                while steps.peek().is_some_and(|step| step.len() <= made) {
                    let step = steps.next().unwrap();
                    made -= step.len();
                    say(&step);
                }
            }
            Some(Event::Finished { reason, usage, timings }) => {
                if made > 0 {
                    say(&steps.next().unwrap()[..made]);
                }
                let reason = if whole && reason == FinishReason::Length { FinishReason::Stop } else { reason };
                let _ = feed.events.try_send(Event::Finished { reason, usage, timings });
                return;
            }
            Some(other) => {
                if let (Event::Started { cached_tokens, .. }, Some(begun)) = (&other, begun.take()) {
                    begun(*cached_tokens);
                }
                let _ = feed.events.try_send(other);
            }
            None => return,
        }
    }
}

/// The steps of an answer as they are written here: `|` ends a step, the name of a special token stands for
/// it, `{C3}` is a token of one byte, and what is behind `^` the server does not read any more. With how many
/// tokens it reads, and how many of them are reasoning.
fn script(tok: &Tekken, line: &str) -> (Vec<Vec<TokenId>>, usize, usize) {
    let (mut steps, mut text) = (vec![vec![]], String::new());
    let (mut tokens, mut read, mut reasoning, mut thinks) = (0, None, 0, false);
    let mut rest = line;
    loop {
        let special = SPECIALS.iter().find(|name| rest.starts_with(**name));
        let byte = rest.get(..4).filter(|b| b.starts_with('{') && b.ends_with('}')).and_then(|b| u8::from_str_radix(&b[1..3], 16).ok());
        if !(special.is_some() || byte.is_some() || rest.is_empty() || rest.starts_with(['|', '^'])) {
            let next = rest.chars().next().unwrap();
            text.push(next);
            rest = &rest[next.len_utf8()..];
            continue;
        }
        let mut ids = vec![];
        tok.encode(&std::mem::take(&mut text), &mut ids);
        reasoning += if thinks && read.is_none() { ids.len() } else { 0 };
        let mut skip = 1;
        if let Some(name) = special {
            ids.push(tok.special(name).unwrap());
            thinks |= *name == "[THINK]";
            reasoning += usize::from(thinks && read.is_none());
            thinks &= *name != "[/THINK]";
            skip = name.len();
        } else if let Some(byte) = byte {
            ids.push((N_SPECIAL + byte as usize) as TokenId);
            reasoning += usize::from(thinks && read.is_none());
            skip = 4;
        }
        tokens += ids.len();
        steps.last_mut().unwrap().extend(ids);
        if rest.is_empty() {
            steps.retain(|step| !step.is_empty());
            return (steps, read.unwrap_or(tokens), reasoning);
        }
        match &rest[..1] {
            "|" => steps.push(vec![]),
            "^" => read = Some(tokens),
            _ => {}
        }
        rest = &rest[skip..];
    }
}

/// A server over a [`Dubbed`] engine, and what there was before it.
struct Stage {
    rig: Rig,
    source: Arc<Dubbed>,
    tasks: usize,
}

impl Stage {
    fn new(cfg: ServerConfig, o: EngineOptions) -> Stage {
        let tasks = tokio::runtime::Handle::current().metrics().num_alive_tasks();
        let cfg = ServerConfig { max_concurrency: o.max_concurrency, ..cfg };
        let mut rig = real(cfg.clone(), o);
        let source = Arc::new(Dubbed { engine: rig.engine.clone(), tok: rig.tok.clone(), scripts: Mutex::default(), cached: Cached::default() });
        rig.state = AppState::with_source(rig.engine.clone(), source.clone(), Arc::new(rig.tok.clone()), cfg);
        rig.app = router(rig.state.clone());
        Stage { rig, source, tasks }
    }

    /// The server has counted these outcomes, and no others.
    fn has_counted(&self, outcomes: &[Outcome]) {
        let m = self.rig.state.metrics();
        for outcome in Outcome::ALL {
            assert_eq!(m.outcome(outcome), outcomes.iter().filter(|o| **o == outcome).count() as u64, "{outcome:?}");
        }
    }

    /// Nothing is left behind: no slot, no place in the queue, and, once the server has ended, nothing that
    /// holds a part of it, and no task.
    async fn leaves_nothing_behind(self, server: tokio::task::JoinHandle<std::io::Result<()>>) {
        let Stage { rig, source, tasks } = self;
        let occupied = || {
            let st = rig.engine.stats();
            (st.active, st.queued, rig.engine.telemetry().state().slots_leased)
        };
        until("the slots are free", || occupied() == (0, 0, 0)).await;
        tokio::time::timeout(STUCK, server).await.expect("the server does not end").unwrap().unwrap();
        drop(rig);
        until("nobody holds the server's state any more", || Arc::strong_count(&source) == 1).await;
        let alive = || tokio::runtime::Handle::current().metrics().num_alive_tasks();
        until("every task has ended", || alive() == tasks).await;
    }
}

// ---------------------------------------------------------------------------------------------
// The clients, and what they are told.
// ---------------------------------------------------------------------------------------------

/// A client with a connection that it keeps for all its requests. It takes nothing for an answer that is not
/// framed as one, to the last chunk.
struct Client {
    s: TcpStream,
    /// What has come and is not part of a reply yet.
    raw: Vec<u8>,
}

struct Reply {
    status: u16,
    /// In lower case.
    head: String,
    body: String,
}

impl Client {
    async fn to(addr: SocketAddr) -> Client {
        Client { s: TcpStream::connect(addr).await.unwrap(), raw: vec![] }
    }

    async fn send(&mut self, path: &str, body: &str) {
        let head = format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", body.len());
        self.s.write_all((head + body).as_bytes()).await.unwrap();
    }

    /// False if the server has closed the connection.
    async fn hears_more(&mut self) -> bool {
        tokio::time::timeout(STUCK, self.s.read_buf(&mut self.raw)).await.expect("the server went quiet").unwrap() > 0
    }

    /// The bytes up to the first for which `end` knows how many are wanted.
    async fn take(&mut self, end: impl Fn(&[u8]) -> Option<usize>) -> Vec<u8> {
        loop {
            if let Some(n) = end(&self.raw) {
                return self.raw.drain(..n).collect();
            }
            assert!(self.hears_more().await, "the answer breaks off after {:?}", String::from_utf8_lossy(&self.raw));
        }
    }

    async fn take_to(&mut self, mark: &str) -> String {
        let end = |raw: &[u8]| raw.windows(mark.len()).position(|w| w == mark.as_bytes()).map(|at| at + mark.len());
        String::from_utf8(self.take(end).await).unwrap()
    }

    /// Waits until `mark` has come, and takes nothing.
    async fn sees(&mut self, mark: &str) {
        while !self.raw.windows(mark.len()).any(|w| w == mark.as_bytes()) {
            assert!(self.hears_more().await, "no {mark:?} in {:?}", String::from_utf8_lossy(&self.raw));
        }
    }

    async fn reply(&mut self) -> Reply {
        let head = self.take_to("\r\n\r\n").await.to_ascii_lowercase();
        let field = |name: &str| head.lines().find_map(|line| line.strip_prefix(name)).map(str::trim);
        let mut body = vec![];
        if let Some(len) = field("content-length:") {
            let len = len.parse().unwrap();
            body = self.take(|raw| (raw.len() >= len).then_some(len)).await;
        } else {
            assert_eq!(field("transfer-encoding:"), Some("chunked"), "{head}");
            loop {
                let len = usize::from_str_radix(self.take_to("\r\n").await.trim_end(), 16).unwrap();
                let chunk = self.take(|raw| (raw.len() >= len + 2).then_some(len + 2)).await;
                assert!(chunk.ends_with(b"\r\n"));
                if len == 0 {
                    break;
                }
                body.extend_from_slice(&chunk[..len]);
            }
        }
        let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        Reply { status, body: String::from_utf8(body).unwrap(), head }
    }

    async fn ask(&mut self, path: &str, body: &Value) -> Reply {
        self.send(path, &body.to_string()).await;
        self.reply().await
    }

    /// The server has said everything, and closes the connection.
    async fn ends(mut self) {
        assert!(!self.hears_more().await && self.raw.is_empty(), "{:?}", String::from_utf8_lossy(&self.raw));
    }
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }

    /// Of an answer that is an error: its status and code.
    fn refusal(&self) -> (u16, String) {
        (self.status, error_code(&self.json()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Endpoint {
    Chat,
    Completions,
    Responses,
}
use Endpoint::*;

impl Endpoint {
    fn path(self) -> &'static str {
        match self {
            Chat => CHAT,
            Completions => "/v1/completions",
            Responses => "/v1/responses",
        }
    }
}

/// One answer, however it came.
#[derive(Debug, Clone, Default, PartialEq)]
struct Said {
    reasoning: String,
    text: String,
    /// Names and arguments.
    calls: Vec<(String, String)>,
    finish: String,
}

fn said(text: &str, finish: &str) -> Said {
    Said { text: text.into(), finish: finish.into(), ..Default::default() }
}

impl Said {
    fn thinking(self, reasoning: &str) -> Said {
        Said { reasoning: reasoning.into(), ..self }
    }

    fn calling(mut self, name: &str, arguments: &str) -> Said {
        self.calls.push((name.into(), arguments.into()));
        self
    }

    /// Whether `whole` is this and what comes after it.
    fn begins(&self, whole: &Said) -> bool {
        let one = |(call, of): (&(String, String), &(String, String))| call.0 == of.0 && of.1.starts_with(&call.1);
        let calls = self.calls.len() <= whole.calls.len() && self.calls.iter().zip(&whole.calls).all(one);
        calls && whole.reasoning.starts_with(&self.reasoning) && whole.text.starts_with(&self.text) && self.finish.is_empty()
    }
}

/// `usage`, whose names differ between the endpoints.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Tokens {
    prompt: u64,
    cached: u64,
    completion: u64,
    reasoning: u64,
}

fn tokens(usage: &Value) -> Tokens {
    let n = |names: [&str; 2]| names.iter().find_map(|name| usage.pointer(name)).unwrap_or_else(|| panic!("no {names:?} in {usage}")).as_u64().unwrap();
    let t = Tokens {
        prompt: n(["/prompt_tokens", "/input_tokens"]),
        cached: n(["/prompt_tokens_details/cached_tokens", "/input_tokens_details/cached_tokens"]),
        completion: n(["/completion_tokens", "/output_tokens"]),
        reasoning: n(["/completion_tokens_details/reasoning_tokens", "/output_tokens_details/reasoning_tokens"]),
    };
    assert_eq!(usage["total_tokens"], t.prompt + t.completion, "{usage}");
    t
}

/// Whether the parts of an answer came as the scripts have them: thoughts, then words, then calls, which is
/// what `order` calls them. [`Said`] does not tell.
fn in_order<'a>(parts: impl Iterator<Item = &'a str>, order: [&str; 3]) -> bool {
    parts.is_sorted_by_key(|part| order.iter().position(|one| *one == part))
}

/// What the items of a response say.
fn of_items(items: &[Value]) -> Said {
    let kinds = items.iter().map(|item| item["type"].as_str().unwrap());
    assert!(in_order(kinds, ["reasoning", "message", "function_call"]), "{items:?}");
    let mut one = Said::default();
    for item in items {
        let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
        match item["type"].as_str().unwrap() {
            "reasoning" => one.reasoning += &text(&item["content"][0]["text"]),
            "message" => one.text += &text(&item["content"][0]["text"]),
            "function_call" => one.calls.push((text(&item["name"]), text(&item["arguments"]))),
            other => panic!("an item of type {other}"),
        }
    }
    one
}

/// What the chunks of the other two endpoints say in each of `n` choices, and what they say it cost.
fn of_chunks(on: Endpoint, chunks: &[Value], n: usize) -> (Vec<Said>, Option<Tokens>) {
    if on == Chat {
        for i in 0..n {
            const FIELDS: [&str; 3] = ["reasoning", "content", "tool_calls"];
            let deltas = chunks.iter().map(|chunk| &chunk["choices"][0]).filter(|choice| choice["index"] == i).map(|choice| &choice["delta"]);
            let fields = deltas.flat_map(|delta| FIELDS.into_iter().filter(|field| !delta[*field].is_null() && delta[*field] != ""));
            assert!(in_order(fields, FIELDS), "{chunks:?}");
        }
        let choices = assemble_choices(chunks, n);
        let usage = choices[n - 1].usage.as_ref().map(tokens);
        let one = |a: Assembled| Said {
            reasoning: a.reasoning,
            text: a.content,
            calls: a.tool_calls.into_iter().map(|(_, name, arguments)| (name, arguments)).collect(),
            finish: a.finish_reason.unwrap_or_default(),
        };
        return (choices.into_iter().map(one).collect(), usage);
    }
    let (mut choices, mut usage) = (vec![Said::default(); n], None);
    for chunk in chunks {
        let Some(choice) = chunk["choices"].get(0) else {
            usage = Some(tokens(&chunk["usage"]));
            continue;
        };
        let of = &mut choices[choice["index"].as_u64().unwrap() as usize];
        assert!(of.finish.is_empty(), "it has ended: {chunk}");
        of.text += choice["text"].as_str().unwrap();
        of.finish = choice["finish_reason"].as_str().unwrap_or_default().into();
    }
    (choices, usage)
}

/// What a client makes of the whole answer to a request for `n` choices.
fn heard(on: Endpoint, stream: bool, n: usize, reply: &Reply) -> (Vec<Said>, Tokens) {
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(reply.head.contains(if stream { "content-type: text/event-stream" } else { "content-type: application/json" }), "{}", reply.head);
    if on == Responses {
        let response = if stream {
            let events = response_events(&reply.body);
            let last = &events.last().unwrap()["response"];
            assert_eq!(json!(assembled_items(&events)), last["output"], "the events do not add up to the response they end with");
            last.clone()
        } else {
            reply.json()
        };
        let mut one = of_items(response["output"].as_array().unwrap());
        one.finish = match (response["status"].as_str().unwrap(), response["incomplete_details"]["reason"].as_str()) {
            ("completed", None) if one.calls.is_empty() => "stop",
            ("completed", None) => "tool_calls",
            ("incomplete", Some("max_output_tokens")) => "length",
            other => panic!("{other:?}: {response}"),
        }
        .into();
        return (vec![one], tokens(&response["usage"]));
    }
    if stream {
        let (choices, usage) = of_chunks(on, &chunks_of(&sse_events(&reply.body)), n);
        return (choices, usage.expect("asked for"));
    }
    let v = reply.json();
    let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    let call = |c: &Value| (text(&c["function"]["name"]), text(&c["function"]["arguments"]));
    let one = |(i, c): (usize, &Value)| {
        assert_eq!(c["index"], i);
        let (m, finish) = (&c["message"], text(&c["finish_reason"]));
        if on == Completions {
            return Said { text: text(&c["text"]), finish, ..Default::default() };
        }
        let calls: Vec<_> = m["tool_calls"].as_array().into_iter().flatten().map(call).collect();
        assert_eq!(m["content"].is_null(), text(&m["content"]).is_empty() && !calls.is_empty(), "null is for calls alone: {m}");
        Said { reasoning: text(&m["reasoning"]), text: text(&m["content"]), calls, finish }
    };
    let choices: Vec<Said> = v["choices"].as_array().unwrap().iter().enumerate().map(one).collect();
    assert_eq!(choices.len(), n);
    (choices, tokens(&v["usage"]))
}

/// What a client has of a stream that the drain of the server broke off. It says so, with an error in the
/// place of the usual end, and is framed to the last chunk all the same.
fn broken_off(on: Endpoint, reply: &Reply) -> Said {
    assert_eq!(reply.status, 200, "{}", reply.body);
    if on == Responses {
        let events = response_events(&reply.body);
        let (last, items) = (events.last().unwrap(), assembled_items(&events));
        assert_eq!((&last["type"], &last["response"]["status"]), (&json!("response.failed"), &json!("failed")));
        assert_eq!(last["response"]["error"], json!({"code": "server_error", "message": "the server is shutting down"}));
        return of_items(&items);
    }
    let mut events = sse_events(&reply.body);
    let Some(SseEvent::Data(error)) = events.pop() else { panic!("no error at the end: {}", reply.body) };
    assert_eq!(error_code(&error), "shutting_down");
    // Nothing before it has said that this is the end.
    events.push(SseEvent::Done);
    of_chunks(on, &chunks_of(&events), 1).0.remove(0)
}

// ---------------------------------------------------------------------------------------------
// The scenes.
// ---------------------------------------------------------------------------------------------

/// A request and its answers. In all texts `~` stands for the name of the request.
#[derive(Clone)]
struct Scene {
    on: &'static [Endpoint],
    /// As a chat has them. A budget of `"^"` is what the script has up to its `^`.
    fields: Value,
    prompts: usize,
    /// For each choice: what the model says ([`script`]), and what becomes of that.
    says: Vec<(&'static str, Said)>,
}

/// Where words go that are neither thoughts nor calls.
const ALL: &[Endpoint] = &[Chat, Completions, Responses];
const CONVERSATIONS: &[Endpoint] = &[Chat, Responses];

fn scene<const N: usize>(on: &'static [Endpoint], fields: Value, says: [(&'static str, Said); N]) -> Scene {
    Scene { on, fields, prompts: 1, says: says.into() }
}

fn with(mut fields: Value, more: Value) -> Value {
    fields.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    fields
}

/// Two tools, and more fields.
fn tools(more: Value) -> Value {
    let city = json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]});
    let functions = [json!({"name": "get_weather", "description": "Weather in a city", "parameters": city}), json!({"name": "now"})];
    with(json!({"tools": functions.map(|function| json!({"type": "function", "function": function}))}), more)
}

/// The same, and the first one is `strict`.
fn strict(more: Value) -> Value {
    let mut fields = tools(more);
    fields["tools"][0]["function"]["strict"] = json!(true);
    fields
}

/// A chat whose answer is JSON of a schema, and more fields.
fn formatted(more: Value) -> Value {
    let schema = json!({"type": "object", "properties": {"city": {"type": "string"}, "size": {"enum": ["S", "L"]}}, "required": ["city", "size"]});
    with(json!({"response_format": {"type": "json_schema", "json_schema": {"name": "place", "schema": schema}}}), more)
}

fn scenes() -> Vec<Scene> {
    let cut = || json!({"max_tokens": "^"});
    vec![
        // Words, in steps that mind neither characters nor words.
        scene(ALL, json!({}), [("Answer |to ~: na{C3}|{AF}ve, {F0}{9F}|{A6}|{80}.|</s>", said("Answer to ~: naïve, 🦀.", "stop"))]),
        scene(ALL, json!({}), [("</s>", said("", "stop"))]),
        // The budget is spent in the middle of a step, or of a character.
        scene(ALL, cut(), [("~ is |a, b^, c|, d|</s>", said("~ is a, b", "length"))]),
        scene(ALL, cut(), [("~ is |caf{C3}^{A9}|</s>", said("~ is caf\u{FFFD}", "length"))]),
        // It is just enough.
        scene(ALL, cut(), [("~ is |enough.|</s>^", said("~ is enough.", "stop"))]),
        // What spells a marker is none.
        scene(ALL, json!({}), [("[TOOL_{43}ALLS]~[ARGS{5D}{}|</s>", said("[TOOL_CALLS]~[ARGS]{}", "stop"))]),
        // Thoughts.
        scene(CONVERSATIONS, json!({}), [("[THINK]It is about |~.[/THINK]It |is.|</s>", said("It is.", "stop").thinking("It is about ~."))]),
        scene(CONVERSATIONS, cut(), [("[THINK]Hm, |~^ again|[/THINK]No.|</s>", said("", "length").thinking("Hm, ~"))]),
        // Calls: names and arguments in pieces, a brace in a string, a character in two halves; words and
        // thoughts before them; no arguments at all.
        scene(
            CONVERSATIONS,
            tools(json!({})),
            [("[TOOL_CALLS]get_|weather|[ARGS]{\"city\": |\"Pa~|ris\"}</s>", said("", "tool_calls").calling("get_weather", "{\"city\": \"Pa~ris\"}"))],
        ),
        scene(
            CONVERSATIONS,
            tools(json!({})),
            [(
                "[THINK]~?[/THINK]I look. |[TOOL_CALLS]get_weather[ARGS]{\"city\": \"}]\\\"|{C3}|{89}vry ~\"}|[TOOL_CALLS]now[ARGS]|{ }|[TOOL_CALLS]now</s>",
                said("I look. ", "tool_calls").thinking("~?").calling("get_weather", "{\"city\": \"}]\\\"Évry ~\"}").calling("now", "{ }").calling("now", "{}"),
            )],
        ),
        // The budget ends in the arguments, which are returned as far as they go, or in a name, which is not.
        scene(
            CONVERSATIONS,
            tools(cut()),
            [("[TOOL_CALLS]get_weather[ARGS]{\"city\": |\"~^ or|\"}</s>", said("", "tool_calls").calling("get_weather", "{\"city\": \"~"))],
        ),
        scene(CONVERSATIONS, tools(cut()), [("I ask ~: |[TOOL_CALLS]get_^weather[ARGS]{}</s>", said("I ask ~: ", "length"))]),
        // One call only; none at all; one in any case; a certain one.
        scene(
            CONVERSATIONS,
            tools(json!({"parallel_tool_calls": false})),
            [(
                "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"~\"}|[TOOL_CALLS]^now[ARGS]{}</s>",
                said("", "tool_calls").calling("get_weather", "{\"city\": \"~\"}"),
            )],
        ),
        scene(CONVERSATIONS, tools(json!({"tool_choice": "none"})), [("No, ~. |[TOOL_CALLS]^now[ARGS]{}</s>", said("No, ~. ", "stop"))]),
        scene(
            CONVERSATIONS,
            tools(json!({"tool_choice": "required"})),
            [("get_weather[ARGS]|{\"city\": \"~\"}</s>", said("", "tool_calls").calling("get_weather", "{\"city\": \"~\"}"))],
        ),
        scene(
            CONVERSATIONS,
            tools(json!({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}})),
            [("{\"city\": |\"~\"}</s>", said("", "tool_calls").calling("get_weather", "{\"city\": \"~\"}"))],
        ),
        // Answers that are held to something else than names: a call of a `strict` tool, which the budget may cut, and JSON.
        scene(
            CONVERSATIONS,
            strict(json!({})),
            [(
                "[THINK]~?[/THINK]I look. |[TOOL_CALLS]get_|weather[ARGS]{\"city\": |\"~, {C3}|{89}vry\"}|[TOOL_CALLS]now[ARGS]{}</s>",
                said("I look. ", "tool_calls").thinking("~?").calling("get_weather", "{\"city\": \"~, Évry\"}").calling("now", "{}"),
            )],
        ),
        scene(
            CONVERSATIONS,
            with(strict(cut()), json!({"tool_choice": "required"})),
            [("get_weather[ARGS]{\"city\": |\"~^ or|\"}</s>", said("", "length").calling("get_weather", "{\"city\": \"~"))],
        ),
        scene(
            &[Chat],
            formatted(json!({"n": 2})),
            [
                ("{\"city\": \"~|\", \"size\"|: \"S\"}|</s>", said("{\"city\": \"~\", \"size\": \"S\"}", "stop")),
                ("[THINK]No |JSON: ~[/THINK]{\"city\"|: \"\", \"size\": \"L\"}</s>", said("{\"city\": \"\", \"size\": \"L\"}", "stop").thinking("No JSON: ~")),
            ],
        ),
        // Stop strings. One in three steps, one that a longer one hides, one that ends with another, one that
        // begins twice, one that never comes, and one of four.
        scene(ALL, json!({"stop": "three"}), [("~, t|wo, t|hr|ee^, four|</s>", said("~, two, ", "stop"))]),
        scene(ALL, json!({"stop": ["abcd", "bc"]}), [("~ xa|bc^|d|</s>", said("~ xa", "stop"))]),
        scene(ALL, json!({"stop": ["bc", "abc"]}), [("~ xa|bc^|d|</s>", said("~ x", "stop"))]),
        scene(ALL, json!({"stop": "aab"}), [("~ a|a|a|b^|</s>", said("~ a", "stop"))]),
        scene(ALL, json!({"stop": "END."}), [("~, the EN|D|</s>", said("~, the END", "stop"))]),
        scene(ALL, json!({"stop": ["zz", "seven", "five", "six"]}), [("~, four fi|ve^ six seven|</s>", said("~, four ", "stop"))]),
        // At the very beginning; with the end token behind it; half a character; empty lines.
        scene(ALL, json!({"stop": "STOP"}), [("ST|OP^ ~|</s>", said("", "stop"))]),
        scene(ALL, json!({"stop": " the end"}), [("~| the| end^</s>", said("~", "stop"))]),
        scene(ALL, json!({"stop": "é"}), [("~ caf{C3}|{A9}^ noir|</s>", said("~ caf", "stop"))]),
        scene(ALL, json!({"stop": ["\n\n", "\r"]}), [("~{0A}|a{0A}|{0A}^b|</s>", said("~\na", "stop"))]),
        // Beginnings of a stop string when the budget is spent: they are words after all.
        scene(ALL, json!({"stop": "END", "max_tokens": "^"}), [("~ E|N^|D|</s>", said("~ EN", "length"))]),
        // In thoughts and arguments the same is no stop.
        scene(
            CONVERSATIONS,
            tools(json!({"stop": "END"})),
            [("[THINK]END ~[/THINK]EN|[TOOL_CALLS]now[ARGS]{\"END\": 1}</s>", said("EN", "tool_calls").thinking("END ~").calling("now", "{\"END\": 1}"))],
        ),
        // Several choices, each with an end of its own.
        scene(
            &[Chat, Completions],
            json!({"n": 3, "stop": "blue"}),
            [
                ("Red ~.|</s>", said("Red ~.", "stop")),
                ("Green ~ or b|lue^.|</s>", said("Green ~ or ", "stop")),
                ("Any of |them, ~|</s>", said("Any of them, ~", "stop")),
            ],
        ),
        scene(
            &[Chat, Completions],
            json!({"n": 2, "max_tokens": 4}),
            [("{61}|{62}|{63}{64}^{65}</s>", said("abcd", "length")), ("{78}|</s>", said("x", "stop"))],
        ),
        scene(
            &[Chat],
            tools(json!({"n": 3})),
            [
                ("[TOOL_CALLS]now[ARGS]{}|</s>", said("", "tool_calls").calling("now", "{}")),
                ("[THINK]~|[/THINK]No.|</s>", said("No.", "stop").thinking("~")),
                ("~: |[TOOL_CALLS]get_weather[ARGS]{\"city\"|: \"~\"}</s>", said("~: ", "tool_calls").calling("get_weather", "{\"city\": \"~\"}")),
            ],
        ),
        Scene {
            prompts: 2,
            ..scene(
                &[Completions],
                json!({"n": 2, "stop": "!"}),
                [
                    ("one, ~|</s>", said("one, ~", "stop")),
                    ("two|, ~!^|</s>", said("two, ~", "stop")),
                    ("three|</s>", said("three", "stop")),
                    ("four| ~|</s>", said("four ~", "stop")),
                ],
            )
        },
        // `@` is the prompt.
        scene(&[Completions], json!({"echo": true, "stop": "say"}), [(" It |say^s ~.|</s>", said("@ It ", "stop"))]),
    ]
}

/// A scene that is played under a name of its own.
struct Take {
    on: Endpoint,
    stream: bool,
    body: Value,
    /// The request of a chat with the same prompt, or the texts of the prompts, for `/tokenize`.
    prompts: Vec<Value>,
    /// The marks of the prompts, and what the engine says of them.
    marks: Vec<String>,
    cached: Cached,
    wants: Vec<Said>,
    completion: u64,
    reasoning: u64,
    /// How the server counts it: by the choice that says the most.
    outcome: Outcome,
}

impl Stage {
    /// Tells the engine what it says in this scene, and gives the request.
    fn rehearse(&self, scene: &Scene, on: Endpoint, stream: bool, name: &str) -> Take {
        let named = |text: &str| text.replace('~', name);
        let text = |i: usize| format!("say #{name}-{i}; to me");
        let n = scene.says.len() / scene.prompts;
        let scripts: Vec<_> = scene.says.iter().map(|(line, _)| script(&self.rig.tok, &named(line))).collect();
        let (completion, reasoning) = scripts.iter().fold((0, 0), |sum, s| (sum.0 + s.1 as u64, sum.1 + s.2 as u64));
        let mut fields = with(json!({"model": "spark", "stream": stream}), scene.fields.clone());
        let cut = fields["max_tokens"] == "^";
        if cut {
            fields["max_tokens"] = json!(completion);
        }
        let marks: Vec<String> = (0..scene.prompts).map(|i| format!("#{name}-{i}")).collect();
        for (mark, answers) in marks.iter().zip(scripts.chunks(n)) {
            let answers = answers.iter().map(|s| s.0.clone()).collect();
            self.source.scripts.lock().unwrap().insert(mark.clone(), answers);
        }
        let chat = with(fields.clone(), json!({"messages": [{"role": "user", "content": text(0)}]}));
        let usage = json!({"stream_options": if stream { json!({"include_usage": true}) } else { Value::Null }});
        let texts: Vec<String> = (0..scene.prompts).map(text).collect();
        let (body, prompts) = match on {
            Chat => (with(chat.clone(), usage), vec![chat]),
            Completions => {
                let prompts = texts.iter().map(|text| json!({"model": "spark", "prompt": text})).collect();
                // Without a budget this endpoint gives sixteen tokens.
                let fields = with(json!({"max_tokens": 500}), fields);
                (with(with(fields, json!({"prompt": texts})), usage), prompts)
            }
            // The same with other names.
            Responses => {
                let flat = |f: &Value| with(json!({"type": "function"}), f["function"].clone());
                let of = fields.as_object_mut().unwrap();
                of.insert("input".into(), json!(texts[0]));
                if let Some(budget) = of.remove("max_tokens") {
                    of.insert("max_output_tokens".into(), budget);
                }
                if let Some(tools) = of.get_mut("tools") {
                    *tools = tools.as_array().unwrap().iter().map(flat).collect();
                }
                if let Some(choice) = of.get_mut("tool_choice").filter(|c| c.is_object()) {
                    *choice = flat(choice);
                }
                (fields, vec![chat])
            }
        };
        let mut wants: Vec<Said> = scene.says.iter().map(|(_, said)| said.clone()).collect();
        let ends = |finish: &str| wants.iter().any(|want| want.finish == finish);
        let outcome = if ends("tool_calls") {
            Outcome::ToolCalls
        } else if ends("length") {
            Outcome::Length
        } else {
            Outcome::Stop
        };
        for want in &mut wants {
            want.text = named(&want.text).replace('@', &texts[0]);
            want.reasoning = named(&want.reasoning);
            want.calls.iter_mut().for_each(|(_, arguments)| *arguments = named(arguments));
            // A response whose budget is spent is incomplete, whatever it was at.
            if on == Responses && cut && want.finish == "tool_calls" {
                want.finish = "length".into();
            }
        }
        Take { on, stream, body, prompts, marks, cached: self.source.cached.clone(), wants, completion, reasoning, outcome }
    }
}

impl Take {
    /// Asks, and holds the answer to the script.
    async fn play(&self, client: &mut Client) -> Tokens {
        let reply = client.ask(self.on.path(), &self.body).await;
        let (says, usage) = heard(self.on, self.stream, self.wants.len(), &reply);
        assert_eq!(says, self.wants, "{}", self.body);
        // `/tokenize` counts a prompt without the engine.
        let mut prompt = 0;
        for one in &self.prompts {
            let count = client.ask("/tokenize", one).await.json();
            prompt += count["count"].as_u64().unwrap_or_else(|| panic!("{count}"));
        }
        let cached = self.marks.iter().map(|mark| self.cached.lock().unwrap()[mark]).sum();
        let costs = Tokens { prompt, cached, completion: self.completion, reasoning: self.reasoning };
        assert_eq!(usage, costs, "{}: {}", self.body, reply.body);
        assert!(cached < prompt, "{usage:?}");
        usage
    }
}

/// Every scene on each of its endpoints, streamed and not.
fn takes() -> Vec<(Scene, Endpoint, bool)> {
    let on_each = |scene: Scene| scene.on.iter().flat_map(move |&on| [false, true].map(|stream| (scene.clone(), on, stream)));
    scenes().into_iter().flat_map(on_each).collect()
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

// ---------------------------------------------------------------------------------------------
// All of it at once.
// ---------------------------------------------------------------------------------------------

/// A queue that takes all there is: here nobody is refused.
const ROOM: usize = 1_000;

/// Two clients for each slot, each with its own way through the scenes. Every answer is what the script
/// says, for whoever asked for it, and costs what it should.
async fn everybody_gets_their_own_answer(slots: u32) {
    let stage = Arc::new(Stage::new(server_config(), EngineOptions { slots, max_concurrency: slots, queue_capacity: ROOM, ..Default::default() }));
    let (addr, stop, server) = serve_rig(&stage.rig).await;
    let takes = Arc::new(takes());
    let clients = 2 * slots as usize;
    // Each scene is played twice or more, and never by the same client.
    let each = (2 * takes.len()).div_ceil(clients).max(16);
    let since = Instant::now();
    let played = together((0..clients).map(|i| {
        let (stage, takes) = (stage.clone(), takes.clone());
        async move {
            let (mut client, mut played) = (Client::to(addr).await, vec![]);
            for k in 0..each {
                let (scene, on, stream) = &takes[(i + k * clients) % takes.len()];
                let take = stage.rehearse(scene, *on, *stream, &format!("c{i}r{k}"));
                let usage = take.play(&mut client).await;
                // The answer names its prompts once; the engine has them for each choice.
                played.push((take.outcome, usage.prompt * (take.wants.len() / take.prompts.len()) as u64));
            }
            played
        }
    }))
    .await
    .concat();
    println!("c{slots}: {} answers of {} scenes in {:?}", played.len(), takes.len(), since.elapsed());
    let (outcomes, prompt_tokens): (Vec<_>, Vec<_>) = played.into_iter().unzip();
    stage.has_counted(&outcomes);
    let st = stage.rig.engine.stats();
    assert_eq!(st.prompt_tokens, prompt_tokens.iter().sum::<u64>());
    assert!(st.redrawn > 0, "some answers were held to something, and the model would have said something else");
    let _ = stop.send(());
    Arc::into_inner(stage).unwrap().leaves_nothing_behind(server).await;
}

/// Runs a scenario with 4, 8 and 16 slots, each as a test of its own.
macro_rules! at_c4_c8_and_c16 {
    ($($scenario:ident),*) => {$(
        mod $scenario {
            #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
            async fn at_c4() {
                super::$scenario(4).await;
            }
            #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
            async fn at_c8() {
                super::$scenario(8).await;
            }
            #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
            async fn at_c16() {
                super::$scenario(16).await;
            }
        }
    )*};
}
at_c4_c8_and_c16!(
    everybody_gets_their_own_answer,
    those_who_leave_take_nothing_along,
    who_leaves_is_noticed_at_once,
    a_drain_lets_every_stream_finish,
    a_drain_without_time_tells_every_stream,
    a_server_that_closes_answers_what_it_was_asked,
    what_is_refused_harms_nobody
);

// ---------------------------------------------------------------------------------------------
// What no client should send.
// ---------------------------------------------------------------------------------------------

/// A request that is refused, and how.
struct Bad {
    /// All of it, as it goes over the wire.
    request: Vec<u8>,
    status: u16,
    /// The code of the error and the field it names. What is no HTTP gets a status and nothing else.
    says: Option<(&'static str, Option<&'static str>)>,
    /// What comes after it cannot be told from it, so the connection ends.
    ends: bool,
}

const BODY_LIMIT: usize = 1 << 20;

fn post(path: &str, body: &[u8]) -> Vec<u8> {
    [format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n", body.len()).as_bytes(), body].concat()
}

/// The tables here are texts, one value after the other.
fn values(table: &str) -> impl Iterator<Item = &str> {
    table.split(" | ").map(str::trim)
}

/// Bodies that are no JSON object.
fn no_objects() -> Vec<Vec<u8>> {
    let texts = r#"{ | } | {}} | [] | [{}] | null | 7 | "model" | {"model"} | {"model": } | {"model": "spark",} | {'model': 'spark'} | {model: 1} | {"a": 1} {}
        | {"a": 01} | {"a": +1} | {"a": .5} | {"a": 1.} | {"a": 1e} | {"a": 0x1} | {"a": -} | {"a": tru} | {"a": True} | {"a": 1} // one
        | {"a": "\x"} | {"a": "\u12"} | {"a": " | {"a": "\"#;
    let mut all: Vec<Vec<u8>> = values(texts).chain(["", " ", "\u{feff}{}", "{\"a\": \"\n\"}", "{\0}\0"]).map(|text| text.as_bytes().to_vec()).collect();
    // Deeper than anybody goes, a number of 5,000 digits, and what is no UTF-8.
    all.extend(["[", "{\"a\":", "[{\"a\":"].map(|open| open.repeat(100_000).into_bytes()));
    all.push(format!("{{\"a\": {}}}", "9".repeat(5_000)).into_bytes());
    all.extend([&b"{\"a\": \"\xff\"}"[..], b"{\"a\": \"\xc3\"}", b"{\"a\": \"\xed\xa0\x80\"}", &[0; 1_000]].map(<[u8]>::to_vec));
    all
}

/// What a field cannot be. The error is an `invalid_value` that names it, on every endpoint that has it.
const IMPOSSIBLE: &[(&[Endpoint], &str, &str)] = &[
    (ALL, "model", r#"null | 7 | ["spark"]"#),
    (ALL, "temperature", r#"-0.1 | 2.001 | 1e999 | NaN | -Infinity | "1" | true | [1]"#),
    (ALL, "top_p", r#"0 | -0.5 | 1.01 | "1""#),
    (ALL, "top_k", r#"-1 | 1.5 | "4""#),
    (ALL, "min_p", "1 | -0.1"),
    (ALL, "seed", r#"0.5 | "7" | 1e999"#),
    (ALL, "presence_penalty", "2.1 | NaN"),
    (ALL, "frequency_penalty", "-2.1 | {}"),
    (ALL, "repetition_penalty", "0 | -1 | 1e999"),
    (ALL, "stream", r#""true" | 1 | []"#),
    (ALL, "stream_options", "true | []"),
    (ALL, "x_mtp_k", r#"3 | -1 | "1""#),
    (ALL, "x_cache", r#""always" | true"#),
    // Four at most, and none that is always there.
    (ALL, "stop", r#""" | ["a", ""] | ["a", "b", "c", "d", "e"] | [null] | [["a"]] | 7 | {}"#),
    (ALL, "logit_bias", r#"[] | {"x": 1} | {"-1": 1} | {"4294967296": 1} | {"1.0": 1} | {"5": 100.1} | {"5": "1"} | {"5": null} | {"5": NaN}"#),
    (&[Chat, Completions], "n", r#"0 | -1 | 129 | 1.5 | "2" | 99999999999999999999999999999999999999999999999999"#),
    (&[Chat, Completions], "max_tokens", r#"0 | -1 | 0.5 | "16" | 1e999 | [16]"#),
    (&[Chat], "max_completion_tokens", r#"0 | -1 | 0.5 | "16""#),
    (&[Responses], "max_output_tokens", r#"0 | -1 | 0.5 | "16" | 1e999 | [16]"#),
    (&[Chat], "messages", r#""hi""#),
    (&[Chat], "messages", MESSAGES),
    (&[Responses], "input", MESSAGES),
    (&[Completions], "prompt", r#"null | [] | {} | 7 | [[]] | [null] | ["a", 7] | [7, "a"] | [-1] | [1.5] | [4294967296]"#),
    (CONVERSATIONS, "parallel_tool_calls", r#""no" | 0"#),
    (CONVERSATIONS, "tool_choice", r#""sometimes" | 7 | "required" | {"type": "function"} | {}"#),
    (CONVERSATIONS, "tools", r#"{} | "now" | [7] | [null] | [{}] | [{"type": "function"}]"#),
];
const MESSAGES: &str =
    r#"null | [] | {} | 7 | [7] | [null] | [{}] | [{"role": "user"}] | [{"role": "robot", "content": "hi"}] | [{"role": "user", "content": 7}]"#;

/// `parameters` of a tool that are no JSON Schema.
const NO_SCHEMAS: &str = r#"7 | "object" | [] | {"type": "thing"} | {"type": []} | {"type": ["string", 7]} | {"properties": ["city"]} | {"properties": {"city": 7}}
    | {"required": "city"} | {"required": ["a", "a"]} | {"enum": {}} | {"minimum": "1"} | {"minLength": -1} | {"anyOf": []} | {"$ref": 7}
    | {"additionalProperties": 7} | {"items": {"items": {"items": 7}}}"#;

fn bad_requests() -> Vec<Bad> {
    let mut all = vec![];
    for path in [CHAT, "/v1/completions", "/v1/responses", "/tokenize", "/detokenize"] {
        all.extend(no_objects().iter().map(|body| Bad { request: post(path, body), status: 400, says: Some(("invalid_json", None)), ends: false }));
    }
    // A field that is there twice is what it is the last time.
    let mut field = |on: Endpoint, name: &'static str, value: &str, status: u16, code: &'static str| {
        let asks = match on {
            Chat => r#""messages": [{"role": "user", "content": "hi"}]"#,
            Completions => r#""prompt": "hi""#,
            Responses => r#""input": "hi""#,
        };
        let body = format!("{{\"model\": \"spark\", {asks}, \"{name}\": {value}}}");
        all.push(Bad { request: post(on.path(), body.as_bytes()), status, says: Some((code, Some(name))), ends: false });
    };
    for (endpoints, name, table) in IMPOSSIBLE {
        endpoints.iter().for_each(|&on| values(table).for_each(|value| field(on, name, value, 400, "invalid_value")));
    }
    for schema in values(NO_SCHEMAS) {
        field(Chat, "tools", &format!("[{{\"type\": \"function\", \"function\": {{\"name\": \"f\", \"parameters\": {schema}}}}}]"), 400, "invalid_value");
        field(Responses, "tools", &format!("[{{\"type\": \"function\", \"name\": \"f\", \"parameters\": {schema}}}]"), 400, "invalid_value");
    }
    let long = "too long ".repeat(1_000);
    let picture = r#"[{"role": "user", "content": [{"type": "image_url"}]}]"#;
    for on in [Chat, Completions, Responses] {
        field(on, "model", "\"gpt-4\"", 404, "model_not_found");
    }
    field(Chat, "messages", &format!("[{{\"role\": \"user\", \"content\": \"{long}\"}}]"), 400, "context_length_exceeded");
    field(Completions, "prompt", &format!("\"{long}\""), 400, "context_length_exceeded");
    field(Responses, "input", &format!("\"{long}\""), 400, "context_length_exceeded");
    field(Chat, "messages", picture, 400, "unsupported_content");
    field(Chat, "response_format", r#"{"type": "json_schema", "json_schema": {}}"#, 400, "invalid_value");
    // Of a format that is right, what no answer can be held to.
    let pattern = r#"{"type": "json_schema", "json_schema": {"name": "code", "schema": {"type": "string", "pattern": "^[A-Z]{3}$"}}}"#;
    field(Chat, "response_format", pattern, 400, "unsupported_parameter");
    field(Completions, "suffix", "\"end\"", 400, "unsupported_parameter");
    field(Responses, "previous_response_id", "\"resp_1\"", 400, "unsupported_parameter");

    // Bodies that are too large, with their length said beforehand and without, and one that never comes.
    let chunked = |chunks: &str| [b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n", chunks.as_bytes()].concat();
    let large = " ".repeat(BODY_LIMIT + 1);
    let mut ends =
        |request: Vec<u8>, status: u16, code: Option<&'static str>| all.push(Bad { request, status, says: code.map(|code| (code, None)), ends: true });
    for on in [Chat, Completions, Responses] {
        ends(post(on.path(), large.as_bytes()), 413, Some("request_too_large"));
    }
    ends(chunked(&format!("{:x}\r\n{large}\r\n0\r\n\r\n", large.len())), 413, Some("request_too_large"));
    ends(chunked(&format!("400\r\n{}\r\n", " ".repeat(1_024)).repeat(1_025)), 413, Some("request_too_large"));
    let head = |lines: &str| format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n{lines}\r\n\r\n{{}}").into_bytes();
    ends(head("Content-Length: 1000000000000"), 413, Some("request_too_large"));
    // Chunks that are none.
    for chunks in ["zz\r\n{}\r\n0\r\n\r\n", "ffffffffffffffffff\r\n{}", "2\r\n{}}\r\n0\r\n\r\n", "-2\r\n{}\r\n0\r\n\r\n"] {
        ends(chunked(chunks), 400, Some("invalid_json"));
    }
    // What is no HTTP.
    let lengths = "two | -2 | +2 | 2, 2 | 99999999999999999999 | 2\r\nContent-Length: 3";
    for lines in values(lengths).map(|length| format!("Content-Length: {length}")) {
        ends(head(&lines), 400, None);
    }
    for lines in ["Transfer-Encoding: gzip", "Transfer-Encoding: chunked, gzip", "A b: c", "A: b\r\n c", "A: b\0c", ": a"] {
        ends(head(lines), 400, None);
    }
    ends(head(&"A: b\r\n".repeat(200)), 431, None);
    ends(head(&format!("A: {}", "b".repeat(1 << 20))), 431, None);
    ends(format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(70_000)).into_bytes(), 414, None);
    for request in
        [&b"GARBAGE\r\n\r\n"[..], b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03", &[0; 100], b"GET /healthz HTTP/3.0\r\n\r\n", b"GET /a b HTTP/1.1\r\n\r\n"]
    {
        ends(request.to_vec(), 400, None);
    }
    // Places and ways there are not.
    let mut stays = |line: &str, status: u16, code: &'static str| {
        all.push(Bad { request: format!("{line} HTTP/1.1\r\nHost: x\r\n\r\n").into_bytes(), status, says: Some((code, None)), ends: false });
    };
    for line in ["GET /v1/chat/completions", "BREW /v1/responses", "DELETE /tokenize", "POST /healthz"] {
        stays(line, 405, "method_not_supported");
    }
    for line in ["POST /v1/chat/completions/", "POST //v1/completions", "GET /v1/../healthz", "OPTIONS *", "GET /v1/models/%ff"] {
        stays(line, 404, "not_found");
    }
    all
}

impl Bad {
    /// Sends it, and holds the answer to the table. `Err`: what is different.
    async fn is_refused(&self, client: &mut Client) -> Result<(), String> {
        // The server may have heard enough before this is sent.
        let _ = client.s.write_all(&self.request).await;
        let reply = client.reply().await;
        let says = if reply.body.is_empty() { None } else { Some(reply.json()) };
        let error = says.as_ref().map(|v| (error_code(v), v["error"]["param"].as_str()));
        let as_it_should = (reply.status, error.as_ref().map(|(code, param)| (code.as_str(), *param))) == (self.status, self.says);
        // Nothing the client did wrong is the server's fault.
        let kind = says.as_ref().is_none_or(|v| v["error"]["type"] == "invalid_request_error");
        let shown = String::from_utf8_lossy(&self.request[..self.request.len().min(400)]);
        if as_it_should && kind {
            Ok(())
        } else {
            Err(format!("{} {}\n  to {shown:?}", reply.status, reply.body))
        }
    }
}

/// All that is refused, beside requests that are in order and between them. Each client hears what was wrong
/// with its request, and the next one, over the same connection if that is of any use, is answered as if
/// nothing had been. Nothing of it reaches the engine, and none of it counts as a request.
async fn what_is_refused_harms_nobody(slots: u32) {
    let o = EngineOptions { slots, max_concurrency: slots, queue_capacity: ROOM, ..Default::default() };
    let stage = Arc::new(Stage::new(ServerConfig { max_body_bytes: BODY_LIMIT, ..server_config() }, o));
    let (addr, stop, server) = serve_rig(&stage.rig).await;
    let bad = Arc::new(bad_requests());
    let takes: Arc<Vec<_>> = Arc::new(takes().into_iter().filter(|(scene, ..)| scene.says.len() == 1).collect());
    let (clients, since) = (2 * slots as usize, Instant::now());
    let all = together((0..clients).map(|i| {
        let (stage, bad, takes) = (stage.clone(), bad.clone(), takes.clone());
        async move {
            let (mut client, mut wrong, mut played) = (Client::to(addr).await, vec![], vec![]);
            for (k, one) in bad.iter().enumerate().skip(i).step_by(clients) {
                wrong.extend(one.is_refused(&mut client).await.err());
                if one.ends {
                    // With a reset, if there is something that the server has not read.
                    let more = tokio::time::timeout(STUCK, client.s.read_buf(&mut client.raw)).await.expect("the connection stays open");
                    assert!(matches!(more, Ok(0) | Err(_)), "{:?}", String::from_utf8_lossy(&client.raw));
                    client = Client::to(addr).await;
                }
                if (k / clients) % 4 == i % 4 {
                    let (scene, on, stream) = &takes[k * 7 % takes.len()];
                    let take = stage.rehearse(scene, *on, *stream, &format!("k{k}"));
                    let usage = take.play(&mut client).await;
                    played.push((take.outcome, usage.prompt, usage.cached));
                }
            }
            (wrong, played)
        }
    }))
    .await;
    let (wrong, played): (Vec<_>, Vec<_>) = all.into_iter().unzip();
    let (wrong, played) = (wrong.concat(), played.concat());
    assert!(wrong.is_empty(), "{} of {} are not refused as they should be:\n{}", wrong.len(), bad.len(), wrong.join("\n"));
    println!("c{slots}: {} refused beside {} answers, in {:?}", bad.len(), played.len(), since.elapsed());
    stage.has_counted(&played.iter().map(|(outcome, ..)| *outcome).collect::<Vec<_>>());
    let (st, sum) = (stage.rig.engine.stats(), |of: fn(&(Outcome, u64, u64)) -> u64| played.iter().map(of).sum::<u64>());
    assert_eq!((st.submitted, st.prompt_tokens, st.cached_tokens), (played.len() as u64, sum(|p| p.1), sum(|p| p.2)));
    assert!(st.cached_tokens > 0, "the prompts with tools have a beginning in common");
    let _ = stop.send(());
    Arc::into_inner(stage).unwrap().leaves_nothing_behind(server).await;
}

/// Requests that ask for as much as there is, on each endpoint.
fn full_requests() -> [(&'static str, Value); 8] {
    let edit = json!({"type": "object", "properties": {"path": {"type": "string"}, "line": {"$ref": "#/definitions/n"}}, "required": ["path"], "definitions": {"n": {"type": ["integer", "null"]}}});
    let edit = json!({"name": "edit", "description": "Changes a file", "parameters": edit});
    let sampling = json!({"model": "spark", "temperature": 0.5, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "seed": 7, "stop": ["END", "\n\n"], "logit_bias": {"100": 1, "101": -100},
        "presence_penalty": 0.1, "frequency_penalty": -0.1, "repetition_penalty": 1.1, "stream_options": {"include_usage": true}, "user": "u", "metadata": {"a": "b"}, "x_cache": "bypass"});
    let arguments = "{\"path\": \"a.rs\", \"line\": 7}";
    let messages = json!([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Mend "}, {"type": "text", "text": "it."}]},
        {"role": "assistant", "content": null, "reasoning": "Hm.", "tool_calls": [{"id": "a1B2c3D4e", "type": "function", "function": {"name": "edit", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "a1B2c3D4e", "content": "done"},
        {"role": "user", "content": "Thanks"}]);
    let items = json!([
        {"role": "user", "content": [{"type": "input_text", "text": "Mend it."}]},
        {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "Hm."}]},
        {"type": "function_call", "call_id": "a1B2c3D4e", "name": "edit", "arguments": arguments},
        {"type": "function_call_output", "call_id": "a1B2c3D4e", "output": "done"},
        {"type": "message", "role": "user", "content": "Thanks"}]);
    let more = |more: Value| with(sampling.clone(), more);
    let chat = more(
        json!({"messages": messages, "tools": [{"type": "function", "function": edit}], "tool_choice": "auto", "parallel_tool_calls": true, "max_tokens": 400, "n": 2,
        "logprobs": true, "top_logprobs": 2, "reasoning_effort": "low", "response_format": {"type": "text"}, "prediction": {"type": "content", "content": "Fine."}}),
    );
    let completion = json!({"prompt": ["Once upon", "a time"], "max_tokens": 400, "n": 2, "best_of": 3, "echo": false, "logprobs": 2, "suffix": "", "add_special_tokens": true});
    let response = json!({"input": items, "instructions": "Be brief.", "tools": [with(json!({"type": "function", "strict": true}), edit)], "tool_choice": {"type": "function", "name": "edit"},
        "parallel_tool_calls": false, "max_output_tokens": 400, "max_tool_calls": 3, "reasoning": {"effort": "low", "summary": "auto"}, "text": {"format": {"type": "text"}, "verbosity": "low"},
        "include": ["message.output_text.logprobs"], "top_logprobs": 2, "truncation": "disabled", "store": false, "background": false});
    [
        (CHAT, chat.clone()),
        (CHAT, with(chat.clone(), json!({"stream": true, "n": 1, "tool_choice": "required"}))),
        ("/v1/completions", more(completion.clone())),
        ("/v1/completions", with(more(completion), json!({"stream": true, "best_of": null, "logprobs": null, "echo": true}))),
        ("/v1/responses", more(response.clone())),
        ("/v1/responses", with(more(response), json!({"stream": true, "tool_choice": "auto", "stop": "see"}))),
        ("/tokenize", with(chat, json!({"return_token_strs": true}))),
        ("/detokenize", json!({"model": "spark", "tokens": [20, 21, 2, 22]})),
    ]
}

/// What somebody could put anywhere. serde_json has no words for some of it.
const ODD: &str = r##"null | true | false | 0 | 1 | -1 | 2 | 128 | 129 | 0.5 | 1e999 | -1e999 | 1e-400 | NaN | 4294967296 | 18446744073709551616 | -9223372036854775809
    | 99999999999999999999999999999999999999999999 | "" | " " | "a" | "\u0000" | "\ud800" | "\ud83e\udd80" | "END" | "</s>" | "[TOOL_CALLS]" | "[THINK]"
    | "function" | "assistant" | "tool" | "edit" | [] | {} | [[]] | [null] | [{}] | {"": {}} | {"type": "text"} | {"$ref": "#"}"##;

/// The places in a JSON value, all but the whole.
fn places(v: &Value, at: &str, all: &mut Vec<String>) {
    let members: Vec<(String, &Value)> = match v {
        Value::Object(o) => o.iter().map(|(k, v)| (k.replace('~', "~0").replace('/', "~1"), v)).collect(),
        Value::Array(a) => a.iter().enumerate().map(|(i, v)| (i.to_string(), v)).collect(),
        _ => vec![],
    };
    for (name, member) in members {
        let place = format!("{at}/{name}");
        places(member, &place, all);
        all.push(place);
    }
}

/// The request with something in it replaced, left out or doubled, once or twice; and some are cut off, or
/// have a few bytes too many, too few or wrong.
fn nearly(mut v: Value, dice: &mut impl FnMut(usize) -> usize) -> Vec<u8> {
    let (mut odd, all_odd) = (vec![], values(ODD).collect::<Vec<_>>());
    for _ in 0..1 + dice(2) {
        let mut all = vec![];
        places(&v, "", &mut all);
        if all.is_empty() {
            break;
        }
        let place = &all[dice(all.len())];
        let (parent, name) = place.rsplit_once('/').unwrap();
        let other = v.pointer(&all[dice(all.len())]).unwrap().clone();
        let (what, at) = (dice(6), v.pointer_mut(parent).unwrap());
        match (at, what) {
            (Value::Object(o), 0) => drop(o.remove(&name.replace("~1", "/").replace("~0", "~"))),
            (Value::Array(a), 0) => drop(a.remove(name.parse().unwrap())),
            (Value::Array(a), 1) => a.extend(std::iter::repeat_n(other, 1 + dice(130))),
            (_, 1 | 2) => *v.pointer_mut(place).unwrap() = other,
            _ => {
                *v.pointer_mut(place).unwrap() = json!(format!("odd {}.", odd.len()));
                odd.push(all_odd[dice(all_odd.len())]);
            }
        }
    }
    let mut text = v.to_string();
    for (i, odd) in odd.iter().enumerate() {
        text = text.replace(&format!("\"odd {i}.\""), odd);
    }
    let mut bytes = text.into_bytes();
    if dice(8) == 0 {
        let (from, len) = (dice(bytes.len()), dice(8));
        let to = (from + len).min(bytes.len());
        match dice(4) {
            0 => bytes.truncate(from),
            1 => drop(bytes.drain(from..to)),
            2 => bytes.extend_from_within(from..to),
            _ => bytes[from] = dice(256) as u8,
        }
    }
    bytes
}

/// Whatever a request looks like, it is answered in good form or refused with an error that says why.
async fn nearly_right_requests<T: Tokenizer>(rig: &Rig<T>, name: &str, seed: u64) {
    const EACH: usize = 180;
    let requests = full_requests();
    let (mut state, mut answered, mut slowest) = (seed, [0; 8], (Duration::ZERO, String::new()));
    let mut dice = |n: usize| (next_random(&mut state) % n as u64) as usize;
    for case in 0..EACH * requests.len() {
        let (path, body) = &requests[case % requests.len()];
        // The first of each is as it should be.
        let body = if case < requests.len() { body.to_string().into_bytes() } else { nearly(body.clone(), &mut dice) };
        let shown = format!("{name} {case}, {path}: {}", String::from_utf8_lossy(&body));
        let request = axum::http::Request::post(*path).body(axum::body::Body::from(body)).unwrap();
        let since = Instant::now();
        let (status, headers, text) = call(&rig.app, request).await;
        if since.elapsed() > slowest.0 {
            slowest = (since.elapsed(), shown.clone());
        }
        if status != StatusCode::OK {
            let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}\n{shown}"));
            assert!(matches!(status.as_u16(), 400 | 404) && v["error"]["type"] == "invalid_request_error", "{status} {text}\n{shown}");
            assert!(!error_code(&v).is_empty() && !v["error"]["message"].as_str().unwrap().is_empty(), "{text}\n{shown}");
            assert!(case >= requests.len(), "{text}\n{shown}");
            continue;
        }
        answered[case % requests.len()] += 1;
        let stream = headers.iter().any(|(name, value)| name == "content-type" && value.starts_with("text/event-stream"));
        let v = || serde_json::from_str::<Value>(&text).unwrap_or_else(|e| panic!("{e}: {text}\n{shown}"));
        let whole = match (stream, *path) {
            (false, "/tokenize") => v()["count"].as_u64() > Some(0),
            (false, "/detokenize") => v()["prompt"].is_string(),
            (false, _) => v()["usage"].is_object(),
            (true, "/v1/responses") => {
                let events = response_events(&text);
                assembled_items(&events) == *events.last().unwrap()["response"]["output"].as_array().unwrap()
            }
            (true, _) => !chunks_of(&sse_events(&text)).is_empty(),
        };
        assert!(whole, "{text}\n{shown}");
    }
    let slow: String = slowest.1.chars().take(800).collect();
    println!("{name}: of {EACH} requests each, {answered:?} are answered; the slowest in {:?}: {slow}", slowest.0);
    // If all were refused, or none, this would say nothing.
    assert!(answered.iter().all(|n| (EACH / 12..EACH * 9 / 10).contains(n)), "{answered:?}");
}

/// In each of the formats of the models, with dice that fall the same way each time.
#[tokio::test]
async fn a_request_that_is_nearly_right_is_answered_or_refused() {
    let rig = scripted(server_config());
    let call = ["[TOOL_CALLS]", "edit", "[ARGS]", "{\"path\": \"b.rs\"}"];
    rig.source.usually(rig.steps(&[&["[THINK]", "I need it.", "[/THINK]"], &["Let me see: E", "ND"], &call, &["</s>"]]));
    nearly_right_requests(&rig, "mistral", 1).await;
    for (grammar, name, seed) in [(Grammar::Qwen4, "qwen4", 2), (Grammar::MuseGlimmer, "muse", 3)] {
        let rig = native(grammar, server_config());
        rig.source.usually(rig.steps(&common::script(&answers(grammar)[1])));
        nearly_right_requests(&rig, name, seed).await;
    }
}

// ---------------------------------------------------------------------------------------------
// A server that stops.
// ---------------------------------------------------------------------------------------------

impl Stage {
    /// Lets the engine go on step by step until `seen` is. Then it stands still, in the middle of one.
    async fn steps_until<T>(&self, seen: impl Future<Output = T>) -> T {
        let mut seen = std::pin::pin!(seen);
        loop {
            let gate = self.rig.gate.clone();
            tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
            // What the last step has made is on its way to the clients.
            match tokio::time::timeout(3 * MS, &mut seen).await {
                Ok(seen) => return seen,
                Err(_) => self.rig.gate.release(),
            }
        }
    }

    /// Six clients that ask for something short: on each endpoint, for a stream and for a plain answer.
    async fn six_ask(&self, addr: SocketAddr, name: &str) -> Vec<(Client, Take)> {
        let kinds = ALL.iter().flat_map(|&on| [false, true].map(|stream| (on, stream)));
        let mut asked = vec![];
        for (i, (on, stream)) in kinds.enumerate() {
            let take = self.rehearse(&scenes()[0], on, stream, &format!("{name}{i}"));
            let mut client = Client::to(addr).await;
            client.send(on.path(), &take.body.to_string()).await;
            asked.push((client, take));
        }
        asked
    }
}

/// A server with its hands full: every slot has a stream in the middle of its answer, six requests are
/// queued, and the engine stands still.
struct Busy {
    stage: Stage,
    addr: SocketAddr,
    stop: tokio::sync::oneshot::Sender<()>,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
    streams: Vec<(Client, Take)>,
    queued: Vec<(Client, Take)>,
    /// Those with a connection that ask nothing.
    idle: Vec<Client>,
}

impl Busy {
    /// The streams say "on and " so many times.
    async fn with(slots: u32, times: usize) -> Busy {
        let o = EngineOptions { slots, max_concurrency: slots, max_context: 4096, pause_on: Some(decode_start()), ..Default::default() };
        let stage = Stage::new(server_config(), o);
        let (addr, stop, server) = serve_rig(&stage.rig).await;
        let idle = vec![Client::to(addr).await, Client::to(addr).await];
        let mut long = long_scenes(times);
        long.retain(|(scene, .., leaves)| *leaves == Leaves::At("and ") && scene.says.len() == 1);
        let streams = together((0..slots as usize).map(|i| {
            let (scene, on, stream, _) = &long[3 * i % long.len()];
            let take = stage.rehearse(scene, *on, *stream, &format!("b{i}"));
            async move {
                let mut client = Client::to(addr).await;
                client.send(take.on.path(), &take.body.to_string()).await;
                client.sees("and ").await;
                (client, take)
            }
        }));
        let depth = || (stage.rig.engine.stats().active, stage.rig.engine.stats().queued);
        // The engine stands still at the first step of the first of them, so none is over before the last is there.
        until("the engine has them all", || depth().0 + depth().1 == slots).await;
        let streams = stage.steps_until(streams).await;
        let queued = stage.six_ask(addr, "q").await;
        until("every slot is taken, and six wait", || depth() == (slots, 6)).await;
        Busy { stage, addr, stop, server, streams, queued, idle }
    }

    /// The drain begins while the engine is in the middle of its step. Whoever waits for it is told at once,
    /// and so is whoever comes: over a new connection, or over one that was there.
    async fn drain(&mut self, grace: Duration) -> tokio::task::JoinHandle<Result<(), EngineError>> {
        let engine = self.stage.rig.engine.clone();
        let drain = tokio::task::spawn_blocking(move || engine.drain(grace));
        until("the drain has begun", || self.stage.rig.engine.health() == Health::Draining).await;
        let mut refused = vec![];
        for (mut client, take) in self.queued.drain(..) {
            if take.stream {
                // It had a status already, and nothing else.
                assert_eq!(broken_off(take.on, &client.reply().await), Said::default());
                self.idle.push(client);
            } else {
                refused.push(client);
            }
        }
        refused.extend(self.stage.six_ask(self.addr, "n").await.into_iter().map(|(client, _)| client));
        let mut connected = self.idle.remove(0);
        connected.send(CHAT, "{").await;
        refused.push(connected);
        for mut client in refused {
            let reply = client.reply().await;
            assert_eq!(reply.refusal(), (503, "shutting_down".into()));
            assert!(reply.head.contains("\r\nconnection: close\r\n"), "{}", reply.head);
            client.ends().await;
        }
        let (status, _, health) = call(&self.stage.rig.app, get("/healthz")).await;
        assert_eq!((status, health.as_str()), (StatusCode::SERVICE_UNAVAILABLE, r#"{"status":"draining"}"#));
        drain
    }

    /// The drain is over, and the server closes: no connection stays open, and nothing stays behind.
    async fn close(self, outcomes: &[Outcome]) {
        assert!(self.streams.is_empty() && self.queued.is_empty());
        let _ = self.stop.send(());
        for client in self.idle {
            client.ends().await;
        }
        self.stage.has_counted(outcomes);
        self.stage.leaves_nothing_behind(self.server).await;
    }
}

/// Reads the answer to its end, which is as it should be.
async fn hears_it_all((mut client, take): (Client, Take)) -> Client {
    let (says, usage) = heard(take.on, take.stream, take.wants.len(), &client.reply().await);
    assert_eq!(says, take.wants);
    assert_eq!((usage.completion, usage.reasoning), (take.completion, take.reasoning));
    client
}

/// With time enough, every stream that has begun comes to its end, word for word.
async fn a_drain_lets_every_stream_finish(slots: u32) {
    let mut busy = Busy::with(slots, 30).await;
    let mut outcomes = [vec![Outcome::Cancelled; 6], vec![Outcome::Rejected; 7]].concat();
    outcomes.extend(busy.streams.iter().map(|(_, take)| take.outcome));
    let drain = busy.drain(STUCK).await;
    busy.stage.rig.gate.open();
    busy.idle.extend(together(busy.streams.drain(..).map(hears_it_all)).await);
    drain.await.unwrap().unwrap();
    busy.close(&outcomes).await;
}

/// Without any, every stream is broken off where it is. Its client has all that was said until then, is told
/// why there is no more, and could go on with the same connection.
async fn a_drain_without_time_tells_every_stream(slots: u32) {
    let mut busy = Busy::with(slots, 1_500).await;
    let drain = busy.drain(Duration::ZERO).await;
    busy.stage.rig.gate.open();
    let told = busy.streams.drain(..).map(|(mut client, take)| async move {
        let says = broken_off(take.on, &client.reply().await);
        assert!(says != Said::default() && says.begins(&take.wants[0]), "{says:?}");
        client
    });
    busy.idle.extend(together(told).await);
    drain.await.unwrap().unwrap();
    busy.close(&[vec![Outcome::Cancelled; slots as usize + 6], vec![Outcome::Rejected; 7]].concat()).await;
}

/// A server that closes without a drain lets nobody in any more, and answers all it has been asked.
async fn a_server_that_closes_answers_what_it_was_asked(slots: u32) {
    let Busy { stage, addr, stop, server, streams, queued, idle } = Busy::with(slots, 30).await;
    let _ = stop.send(());
    for client in idle {
        client.ends().await;
    }
    while TcpStream::connect(addr).await.is_ok() {
        tokio::time::sleep(MS).await;
    }
    assert!(!server.is_finished(), "whoever ends with the server would take the answers along");
    stage.rig.gate.open();
    let asked: Vec<_> = streams.into_iter().chain(queued).collect();
    let outcomes: Vec<_> = asked.iter().map(|(_, take)| take.outcome).collect();
    for client in together(asked.into_iter().map(hears_it_all)).await {
        client.ends().await;
    }
    stage.has_counted(&outcomes);
    stage.leaves_nothing_behind(server).await;
}

/// Whoever leaves is noticed at once, and not when the next word finds nobody: here the engine stands still.
/// The places in its queue are there for others at once, and the slots when it goes on.
async fn who_leaves_is_noticed_at_once(slots: u32) {
    let mut busy = Busy::with(slots, 30).await;
    let (engine, state) = (busy.stage.rig.engine.clone(), busy.stage.rig.state.clone());
    let mut gone = 0;
    for way in WAYS {
        gone += 6;
        together(busy.queued.drain(..).map(|(client, _)| client.leaves(way))).await;
        until("they are counted", || state.metrics().outcome(Outcome::Cancelled) == gone).await;
        until("nobody waits any more", || engine.stats().queued == 0).await;
        busy.queued = busy.stage.six_ask(busy.addr, &format!("{way:?}")).await;
        until("the next six wait", || engine.stats().queued == 6).await;
    }
    gone += slots as u64;
    together(busy.streams.drain(..).zip(WAYS.into_iter().cycle()).map(|((client, _), way)| client.leaves(way))).await;
    until("the streams are counted", || state.metrics().outcome(Outcome::Cancelled) == gone).await;
    busy.stage.rig.gate.open();
    let mut outcomes = vec![Outcome::Cancelled; gone as usize];
    outcomes.extend(busy.queued.iter().map(|(_, take)| take.outcome));
    busy.idle.extend(together(busy.queued.drain(..).map(hears_it_all)).await);
    drop((engine, state));
    busy.close(&outcomes).await;
}

// ---------------------------------------------------------------------------------------------
// Clients that leave.
// ---------------------------------------------------------------------------------------------

/// How far a client waits before it leaves.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Leaves {
    /// It does not wait at all: the server may find it gone before it has read the request.
    AtOnce,
    /// Until the engine may have it, or have it in its queue. There is nothing to see of a plain answer.
    Soon,
    /// Until it has seen this.
    At(&'static str),
}

/// How it leaves.
#[derive(Debug, Clone, Copy)]
enum Way {
    Closes,
    /// The connection is reset, as when a process is killed.
    Resets,
    /// It says that it will say nothing more, and waits for the server to close the connection.
    HangsUp,
    /// With half of its next request sent, so that hyper has something to read and does not see it go.
    AmidARequest,
}

const WAYS: [Way; 4] = [Way::Closes, Way::Resets, Way::HangsUp, Way::AmidARequest];

impl Client {
    async fn leaves(mut self, way: Way) {
        match way {
            Way::Closes => {}
            Way::Resets => self.s.set_zero_linger().unwrap(),
            Way::HangsUp => {
                self.s.shutdown().await.unwrap();
                while self.hears_more().await {}
            }
            Way::AmidARequest => self.s.write_all(b"POST /v1/chat/completions HTT").await.unwrap(),
        }
    }
}

/// All the ways to be in the middle of something: answers that say "on and " so many times, and how much of
/// each a client sees before it leaves.
fn long_scenes(times: usize) -> Vec<(Scene, Endpoint, bool, Leaves)> {
    let on = "on and ".repeat(times);
    let says = |before: &str, after: &str| -> &'static str { format!("{before}{}{after}", "on |and ".repeat(times)).leak() };
    let budget = |more: Value| with(json!({"max_tokens": 3_000}), more);
    let text = || (says("~: ", "on.|</s>"), said(&format!("~: {on}on."), "stop"));
    // A stop string that is begun again and again, and comes at last.
    let stopped = || (says("~: ", "on, |or^ else.|</s>"), said(&format!("~: {}", &on[7..]), "stop"));
    let thinks = || (says("[THINK]", "on.[/THINK]~ it |is.|</s>"), said("~ it is.", "stop").thinking(&format!("{on}on.")));
    let calls = || {
        let arguments = format!("{{\"city\": \"{on}on\"}}");
        (says("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"", "on\"}|</s>"), said("", "tool_calls").calling("get_weather", &arguments))
    };
    let amid = Leaves::At("and ");
    let mut all = vec![];
    for on in [Chat, Completions, Responses] {
        // Streams, in the middle of the words and with only the head seen; plain answers, before and after
        // the engine has begun with them.
        all.push((scene(ALL, budget(json!({"stop": "on and on, or"})), [stopped()]), on, true, amid));
        for (stream, leaves) in [(true, amid), (true, Leaves::At("\r\n\r\n")), (false, Leaves::AtOnce), (false, Leaves::Soon)] {
            all.push((scene(ALL, budget(json!({})), [text()]), on, stream, leaves));
        }
    }
    for on in [Chat, Responses] {
        all.push((scene(CONVERSATIONS, budget(tools(json!({}))), [calls()]), on, true, amid));
        all.push((scene(CONVERSATIONS, budget(json!({})), [thinks()]), on, true, amid));
    }
    // Some choices are on their way, others wait: for the first one, or for a slot.
    for n in [3, 40] {
        let many = || Scene { says: (0..n).map(|_| text()).collect(), ..scene(ALL, budget(json!({"n": n})), []) };
        all.push((many(), Chat, true, amid));
        all.push((many(), Completions, false, Leaves::Soon));
    }
    all
}

/// Half of the clients leave again and again, at every stage of an answer that would last for seconds, on
/// every endpoint and in every way. The others get theirs, word for word, and of those who left nothing
/// stays: no slot, no place in the queue, no task, no words.
async fn those_who_leave_take_nothing_along(slots: u32) {
    let o = EngineOptions { slots, max_concurrency: slots, queue_capacity: ROOM, max_context: 4096, ..Default::default() };
    let stage = Arc::new(Stage::new(server_config(), o));
    let (addr, stop, server) = serve_rig(&stage.rig).await;
    let (takes, long) = (Arc::new(takes()), Arc::new(long_scenes(1_500)));
    let (gone, since) = (Arc::new(AtomicBool::new(false)), Instant::now());
    let stay = together((0..slots as usize).map(|i| {
        let (stage, takes, gone) = (stage.clone(), takes.clone(), gone.clone());
        async move {
            let (mut client, mut outcomes) = (Client::to(addr).await, vec![]);
            for k in 0.. {
                if gone.load(Ordering::SeqCst) {
                    break;
                }
                let (scene, on, stream) = &takes[(i * 37 + k * 11) % takes.len()];
                let take = stage.rehearse(scene, *on, *stream, &format!("s{i}r{k}"));
                take.play(&mut client).await;
                outcomes.push(take.outcome);
            }
            outcomes
        }
    }));
    // Each scene in each way.
    let leaving = (0..slots as usize).map(|i| {
        let (stage, long) = (stage.clone(), long.clone());
        async move {
            let (mut left, mut seen) = (0, 0);
            for (k, at) in (i..4 * long.len()).step_by(slots as usize).enumerate() {
                let (scene, on, stream, leaves) = &long[at % long.len()];
                let take = stage.rehearse(scene, *on, *stream, &format!("l{i}r{k}"));
                let mut client = Client::to(addr).await;
                client.send(on.path(), &take.body.to_string()).await;
                match leaves {
                    Leaves::AtOnce => {}
                    Leaves::Soon => tokio::time::sleep(at as u32 % 7 * MS).await,
                    Leaves::At(mark) => {
                        client.sees(mark).await;
                        assert!(client.raw.starts_with(b"HTTP/1.1 200 "), "{}", String::from_utf8_lossy(&client.raw));
                        seen += 1;
                    }
                }
                left += 1;
                client.leaves(WAYS[(at + at / long.len()) % 4]).await;
            }
            (left, seen)
        }
    });
    let left = together(leaving).await;
    gone.store(true, Ordering::SeqCst);
    let stayed = stay.await.concat();
    let (left, seen) = left.into_iter().fold((0, 0), |sum, one| (sum.0 + one.0, sum.1 + one.1));
    println!("c{slots}: {} answers for those who stayed, {left} left, {seen} of them amid an answer, in {:?}", stayed.len(), since.elapsed());
    let m = stage.rig.state.metrics();
    until("those who left are counted", || m.outcome(Outcome::Cancelled) >= seen).await;
    // No answer came to its end but those of the clients that stayed.
    for outcome in [Outcome::Stop, Outcome::Length, Outcome::ToolCalls, Outcome::Failed, Outcome::Rejected] {
        assert_eq!(m.outcome(outcome), stayed.iter().filter(|o| **o == outcome).count() as u64, "{outcome:?}");
    }
    assert!((seen..=left).contains(&m.outcome(Outcome::Cancelled)), "{} cancelled", m.outcome(Outcome::Cancelled));
    let _ = stop.send(());
    Arc::into_inner(stage).unwrap().leaves_nothing_behind(server).await;
}

fn hi() -> Value {
    json!([{"role": "user", "content": "hi"}])
}

/// The tiny model says `a`, over and over.
fn only_a() -> Value {
    json!({ (N_SPECIAL + b'a' as usize).to_string(): 100 })
}

// ---------------------------------------------------------------------------------------------
// Places in the engine.
// ---------------------------------------------------------------------------------------------

/// The defaults of `serve`, eight slots and a queue of eight, are enough for sixteen clients with one
/// request each at a time, also if it is the server that ends their answers: the place of the last answer
/// may still be on its way back from the engine when its client comes with the next request.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sixteen_clients_fit_the_defaults_whoever_ends_their_answers() {
    const EACH: usize = 40;
    let rig = real(server_config(), EngineOptions { slots: 8, max_concurrency: 8, queue_capacity: 8, ..Default::default() });
    let ends = [json!({"stop": "aaa"}), json!({"stop": ["b", "aa"], "stream": true}), json!({"max_tokens": 4}), json!({"stop": "aaaa", "stream": true})];
    let clients: Vec<_> = (0..16)
        .map(|i| {
            let mut ask = json!({"messages": hi(), "temperature": 0, "max_tokens": 12, "logit_bias": only_a()});
            ask.as_object_mut().unwrap().extend(ends[i % ends.len()].as_object().unwrap().clone());
            let (app, body) = (rig.app.clone(), body(ask));
            tokio::spawn(async move {
                for turn in 0..EACH {
                    let (status, _, text) = call(&app, chat(&body)).await;
                    assert_eq!(status, StatusCode::OK, "client {i}, request {turn}: {text}");
                }
            })
        })
        .collect();
    for client in clients {
        client.await.unwrap();
    }
    let m = rig.state.metrics();
    assert_eq!((m.outcome(Outcome::Stop), m.outcome(Outcome::Length), m.outcome(Outcome::Rejected)), (12 * EACH as u64, 4 * EACH as u64, 0));
    until("every slot is free", || rig.engine.stats().active == 0).await;
}

/// The same step by step. A place on its way back is as good as free, for one request: that waits for it,
/// and the next is told that the queue is full. Whoever leaves while it waits leaves the place to others.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_place_on_its_way_back_is_free_for_one_request() {
    let rig = real(server_config(), EngineOptions { slots: 1, max_concurrency: 1, queue_capacity: 1, pause_on: Some(decode_start()), ..Default::default() });
    let ask = || {
        let (app, body) = (rig.app.clone(), body(json!({"messages": hi(), "temperature": 0, "max_tokens": 12, "logit_bias": only_a()})));
        tokio::spawn(async move { call(&app, chat(&body)).await.0 })
    };
    let first = ask();
    let gate = rig.gate.clone();
    tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
    let queued = ask();
    until("the queue is full", || rig.engine.stats().queued == 1).await;
    assert_eq!(ask().await.unwrap(), StatusCode::TOO_MANY_REQUESTS, "nothing is on its way back");

    // The first client leaves. The engine is in the middle of a step, and does not know.
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    let before = rig.engine.stats().rejected_queue_full;
    let leaves = ask();
    // The engine has no place for it, so it takes the one on its way back. Whoever asks before that would get it.
    until("it waits for the place", || rig.engine.stats().rejected_queue_full > before).await;
    tokio::time::sleep(50 * MS).await;
    assert!(!leaves.is_finished(), "refused, for a place that is as good as free");
    assert_eq!(ask().await.unwrap(), StatusCode::TOO_MANY_REQUESTS, "there is no second one");
    leaves.abort();
    assert!(leaves.await.unwrap_err().is_cancelled());
    let waits = ask();
    tokio::time::sleep(50 * MS).await;
    assert!(!waits.is_finished(), "refused, although nobody waits for the place any more");
    rig.gate.open();
    assert_eq!((queued.await.unwrap(), waits.await.unwrap()), (StatusCode::OK, StatusCode::OK));

    // The one that left while it waited was never the engine's.
    let (m, st) = (rig.state.metrics(), rig.engine.stats());
    assert_eq!([Outcome::Length, Outcome::Rejected, Outcome::Cancelled].map(|o| m.outcome(o)), [2, 3, 1]);
    assert_eq!((st.completed, st.cancelled), (2, 1));
}

/// Two requests for many choices, which would take every slot and every place in the queue, on the defaults
/// of `serve`. Their choices can wait; the requests of others are not refused for them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_choices_of_a_few_leave_room_for_the_requests_of_others() {
    let o = EngineOptions { slots: 8, max_concurrency: 8, queue_capacity: 8, max_context: 4096, ..Default::default() };
    let rig = real(server_config(), o);
    let ask = |n: usize, tokens: usize| {
        let body = body(json!({"messages": hi(), "temperature": 0, "max_tokens": tokens, "n": n, "logit_bias": only_a()}));
        let app = rig.app.clone();
        tokio::spawn(async move { call(&app, chat(&body)).await })
    };
    let many = [ask(24, 100), ask(24, 100)];
    until("every slot is taken", || rig.engine.stats().active == 8).await;
    tokio::time::sleep(100 * MS).await;
    let others: Vec<_> = (0..3).map(|_| ask(1, 4)).collect();
    for other in others {
        let (status, _, text) = other.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{text}; {:?}", rig.engine.stats());
    }
    for one in many {
        let (status, _, text) = one.await.unwrap();
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!((status, v["choices"].as_array().map(Vec::len), &v["usage"]["completion_tokens"]), (StatusCode::OK, Some(24), &json!(2_400)));
    }
}

//! `POST /v1/chat/completions` (API_AND_CLI.md §6.1–§6.5): the request is validated and rendered,
//! the engine generates token ids, and the output parser's pieces become one JSON body or a
//! stream of SSE events. Both answers are built from the same [`Run`].
use std::pin::pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::rejection::BytesRejection;
use axum::extract::{ConnectInfo, Extension, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use sparkplug_core::engine::{Event, FinishReason, GenerateRequest, Generation, TokenLogprobs};
use sparkplug_core::ids::TokenId;
use sparkplug_core::{EngineError, Health, Rejected, SamplingParams, Tokenizer};

use crate::conn::Conn;
use crate::errors::ApiError;
use crate::json::Json;
use crate::metrics::{Outcome, Rates};
use crate::outbox::{outbox, Gone, Outbox};
use crate::parser::{push_piece, random_alphanumeric, Flow, Parser, Piece, State as ParserState};
use crate::prompt::{control_token_name, Prompt, Start};
use crate::schema::{ChatRequest, Limits};
use crate::stop::StopMatcher;
use crate::template::ToolChoice;
use crate::{AppState, ReasoningField, StreamGranularity};

/// A fresh 64-bit value: request ids, tool-call ids, and the sampling seed of a request that
/// gives none.
pub(crate) fn fresh_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
    h.finish()
}

pub(crate) fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// `spk-` and the first 8 hex digits of the artifact UUID.
pub(crate) fn system_fingerprint(artifact_uuid: &str) -> String {
    let hex: String = artifact_uuid.chars().filter(char::is_ascii_hexdigit).take(8).collect();
    format!("spk-{}", hex.to_ascii_lowercase())
}

/// A tool call of the response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolCallOut {
    pub id: String,
    pub name: String,
    /// Verbatim, valid JSON or not.
    pub arguments: String,
}

/// The assistant message so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct MessageOut {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCallOut>,
}

/// Why the server stopped reading before the engine finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cut {
    StopString,
    /// A `[TOOL_CALLS]` beyond the calls the request allows.
    ToolCall,
}

impl Cut {
    fn name(self) -> &'static str {
        match self {
            Cut::StopString => "stop_string",
            Cut::ToolCall => "tool_call",
        }
    }
}

/// How many tool calls the answer may have: none with `tool_choice: "none"`, which is also what a
/// request without tools means, and one with `parallel_tool_calls: false` (§6.5).
fn max_tool_calls(req: &ChatRequest) -> usize {
    let tools = req.prompt.tools.as_deref().unwrap_or_default();
    if tools.is_empty() || req.prompt.tool_choice == ToolChoice::None {
        0
    } else if req.parallel_tool_calls {
        usize::MAX
    } else {
        1
    }
}

/// One response being assembled: tokens go through the output parser, content through the stop
/// strings, and every token is accounted for.
pub(crate) struct Turn {
    parser: Parser,
    stop: StopMatcher,
    tok: Arc<dyn Tokenizer>,
    want_logprobs: bool,
    per_token: bool,
    /// Tokens read from the engine: `completion_tokens`.
    pub consumed: u32,
    pub cut: Option<Cut>,
    pub message: MessageOut,
    /// The log-probabilities of the tokens consumed since they were last taken, when the request
    /// asked for them: one entry per token, written out, with commas between.
    logprobs: String,
    logprobs_pending: usize,
}

impl Turn {
    /// The turn and the pieces known before the first token (a tool call forced by name).
    pub(crate) fn new(s: &AppState, req: &ChatRequest, start: &Start, seed: u64) -> (Turn, Vec<Piece>) {
        let tok = s.tokenizer().clone();
        let (parser, first) = Parser::new(s.specials().clone(), tok.decode_stream(), start, max_tool_calls(req), seed);
        let mut turn = Turn {
            parser,
            stop: StopMatcher::new(&req.stop),
            tok,
            want_logprobs: req.logprobs.is_some(),
            per_token: s.config().stream_granularity == StreamGranularity::Token,
            consumed: 0,
            cut: None,
            message: MessageOut::default(),
            logprobs: String::new(),
            logprobs_pending: 0,
        };
        let mut out = vec![];
        first.into_iter().for_each(|p| turn.emit(p, &mut out));
        (turn, out)
    }

    pub(crate) fn reasoning_tokens(&self) -> u32 {
        self.parser.reasoning_tokens()
    }

    /// Records a piece in the message and hands it on.
    fn emit(&mut self, piece: Piece, out: &mut Vec<Piece>) {
        match &piece {
            Piece::Content(t) => self.message.content.push_str(t),
            Piece::Reasoning(t) => self.message.reasoning.push_str(t),
            Piece::ToolCall { id, name, .. } => self.message.tool_calls.push(ToolCallOut { id: id.clone(), name: name.clone(), arguments: String::new() }),
            Piece::ToolArgs { index, text } => {
                if let Some(call) = self.message.tool_calls.get_mut(*index) {
                    call.arguments.push_str(text);
                }
            }
        }
        push_piece(out, piece);
    }

    /// Sends the parser's pieces on: content goes through the stop strings, and text they hold
    /// back is released as soon as the output is no longer content.
    fn route(&mut self, parsed: &mut Vec<Piece>, out: &mut Vec<Piece>) {
        for piece in parsed.drain(..) {
            match piece {
                Piece::Content(text) => {
                    let (text, hit) = self.stop.push(&text);
                    self.emit(Piece::Content(text), out);
                    if hit {
                        self.cut = Some(Cut::StopString);
                        return;
                    }
                }
                other => {
                    let held = self.stop.flush();
                    self.emit(Piece::Content(held), out);
                    self.emit(other, out);
                }
            }
        }
        if self.parser.state() != ParserState::Content {
            let held = self.stop.flush();
            self.emit(Piece::Content(held), out);
        }
    }

    /// Feeds the tokens of one step. `out` receives what to send: one piece per kind for the
    /// step, or the pieces of each token with `--stream-granularity token`.
    pub(crate) fn feed(&mut self, ids: &[TokenId], logprobs: Option<&[TokenLogprobs]>, out: &mut Vec<Piece>) {
        let (mut parsed, mut step) = (vec![], vec![]);
        for (i, &id) in ids.iter().enumerate() {
            if self.cut.is_some() || self.parser.state() == ParserState::End {
                break;
            }
            self.consumed += 1;
            if let (true, Some(lp)) = (self.want_logprobs, logprobs.and_then(|l| l.get(i))) {
                let entry = self.logprob_entry(lp);
                if self.logprobs_pending > 0 {
                    self.logprobs.push(',');
                }
                entry.write(&mut self.logprobs);
                self.logprobs_pending += 1;
            }
            let flow = self.parser.push(id, &mut parsed);
            let mut pieces = vec![];
            self.route(&mut parsed, &mut pieces);
            if flow == Flow::Enough && self.cut.is_none() {
                self.cut = Some(Cut::ToolCall);
            }
            if self.per_token {
                out.append(&mut pieces);
            } else {
                pieces.into_iter().for_each(|p| push_piece(&mut step, p));
            }
        }
        out.append(&mut step);
    }

    /// The engine finished. `complete`: by itself (an end token), not because a budget ran out.
    pub(crate) fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) {
        let mut parsed = vec![];
        self.parser.finish(complete, &mut parsed);
        self.route(&mut parsed, out);
    }

    /// `tool_calls` if a call was parsed, else what ended the generation.
    pub(crate) fn finish_reason(&self, engine: Option<FinishReason>) -> &'static str {
        if !self.message.tool_calls.is_empty() {
            "tool_calls"
        } else if engine == Some(FinishReason::Length) {
            "length"
        } else {
            "stop"
        }
    }

    /// Tool calls whose arguments are not valid JSON.
    pub(crate) fn invalid_json_calls(&self) -> u64 {
        self.message.tool_calls.iter().filter(|c| serde_json::from_str::<serde::de::IgnoredAny>(&c.arguments).is_err()).count() as u64
    }

    /// Hands over the entries of the tokens since the last call; `None` if none were asked for.
    fn take_logprobs(&mut self) -> Option<Json> {
        if !self.want_logprobs {
            return None;
        }
        self.logprobs_pending = 0;
        let entries = std::mem::take(&mut self.logprobs);
        Some(Json::object([("content", Json::Written(format!("[{entries}]")))]))
    }

    /// `{"token", "logprob", "bytes"}` of a token: a regular token is its bytes, a special token
    /// its name.
    fn token_json(&self, id: TokenId, logprob: f32) -> Json {
        let (text, bytes) = if self.tok.is_special(id) {
            (control_token_name(self.tok.as_ref(), id).map_or_else(|| format!("<special_{id}>"), str::to_owned), Json::Null)
        } else {
            let bytes = self.tok.token_bytes(id);
            (String::from_utf8_lossy(&bytes).into_owned(), Json::Array(bytes.iter().map(|&b| Json::from(b as u32)).collect()))
        };
        // A token the sampler had ruled out has no finite log-probability; OpenAI reports -9999.0.
        let logprob = if logprob.is_finite() { logprob as f64 } else { -9999.0 };
        Json::object([("token", text.into()), ("logprob", logprob.into()), ("bytes", bytes)])
    }

    fn logprob_entry(&self, lp: &TokenLogprobs) -> Json {
        let mut entry = self.token_json(lp.token, lp.logprob);
        entry.insert("top_logprobs", Json::Array(lp.top.iter().map(|&(id, logprob)| self.token_json(id, logprob)).collect()));
        entry
    }
}

/// What every response object of a request repeats.
#[derive(Debug, Clone)]
pub(crate) struct Meta {
    pub id: String,
    pub created: u64,
    pub model: String,
    pub fingerprint: String,
}

impl Meta {
    fn envelope(&self, object: &str) -> Json {
        Json::object([
            ("id", self.id.as_str().into()),
            ("object", object.into()),
            ("created", self.created.into()),
            ("model", self.model.as_str().into()),
            ("system_fingerprint", self.fingerprint.as_str().into()),
        ])
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct UsageOut {
    pub prompt: u32,
    pub completion: u32,
    pub cached: u32,
    pub reasoning: u32,
}

impl UsageOut {
    fn json(&self) -> Json {
        Json::object([
            ("prompt_tokens", self.prompt.into()),
            ("completion_tokens", self.completion.into()),
            ("total_tokens", (self.prompt as u64 + self.completion as u64).into()),
            ("prompt_tokens_details", Json::object([("cached_tokens", self.cached.into())])),
            ("completion_tokens_details", Json::object([("reasoning_tokens", self.reasoning.into())])),
        ])
    }
}

fn tool_call_json(index: Option<usize>, c: &ToolCallOut) -> Json {
    let mut call = Json::Object(vec![]);
    if let Some(i) = index {
        call.insert("index", i.into());
    }
    call.insert("id", c.id.as_str().into());
    call.insert("type", "function".into());
    call.insert("function", Json::object([("name", c.name.as_str().into()), ("arguments", c.arguments.as_str().into())]));
    call
}

/// The non-streaming body (§6.2).
fn completion_json(meta: &Meta, turn: &mut Turn, finish: &str, usage: &UsageOut, field: ReasoningField) -> Json {
    let logprobs = Json::from(turn.take_logprobs());
    let m = &turn.message;
    let mut message = Json::object([("role", "assistant".into())]);
    // `null` when the model only called tools.
    message.insert("content", if m.content.is_empty() && !m.tool_calls.is_empty() { Json::Null } else { m.content.as_str().into() });
    if !m.reasoning.is_empty() {
        for name in field.names() {
            message.insert(name, m.reasoning.as_str().into());
        }
    }
    if !m.tool_calls.is_empty() {
        message.insert("tool_calls", Json::Array(m.tool_calls.iter().map(|c| tool_call_json(None, c)).collect()));
    }
    let choice = Json::object([("index", 0u32.into()), ("message", message), ("logprobs", logprobs), ("finish_reason", finish.into())]);
    let mut body = meta.envelope("chat.completion");
    body.insert("choices", vec![choice].into());
    body.insert("usage", usage.json());
    body
}

/// One `chat.completion.chunk` (§6.3).
fn chunk_json(meta: &Meta, delta: Json, logprobs: Option<Json>, finish: Option<&str>) -> Json {
    let mut choice = Json::object([("index", 0u32.into()), ("delta", delta)]);
    if let Some(lp) = logprobs {
        choice.insert("logprobs", lp);
    }
    choice.insert("finish_reason", finish.into());
    let mut body = meta.envelope("chat.completion.chunk");
    body.insert("choices", vec![choice].into());
    body
}

/// The delta of a piece.
fn delta_json(piece: &Piece, field: ReasoningField) -> Json {
    match piece {
        Piece::Content(text) => Json::object([("content", text.as_str().into())]),
        Piece::Reasoning(text) => Json::Object(field.names().iter().map(|name| (name.to_string(), text.as_str().into())).collect()),
        Piece::ToolCall { index, id, name } => {
            let call = ToolCallOut { id: id.clone(), name: name.clone(), arguments: String::new() };
            Json::object([("tool_calls", vec![tool_call_json(Some(*index), &call)].into())])
        }
        Piece::ToolArgs { index, text } => {
            let call = Json::object([("index", (*index).into()), ("function", Json::object([("arguments", text.as_str().into())]))]);
            Json::object([("tool_calls", vec![call].into())])
        }
    }
}

fn sse(json: &Json) -> Bytes {
    Bytes::from(format!("data: {}\n\n", json.compact()))
}

/// Log-probabilities travel with the text of their tokens. After this many tokens without any (the
/// name of a tool call that does not end) they get a chunk of their own.
const SILENT_LOGPROBS: usize = 64;

const SSE_DONE: &[u8] = b"data: [DONE]\n\n";
const SSE_KEEP_ALIVE: &[u8] = b": keep-alive\n\n";

/// How a run ended.
struct Finished {
    finish: &'static str,
    usage: UsageOut,
}

/// A submitted request: the engine's events in, pieces out, and the accounting.
struct Run {
    s: AppState,
    meta: Meta,
    turn: Turn,
    /// Dropped (which cancels the request) once the answer is complete.
    generation: Option<Generation>,
    stream: bool,
    /// `stream_options.include_usage`.
    include_usage: bool,
    prompt_tokens: u32,
    cached_tokens: u32,
    queue_wait: Duration,
    t_submit: Instant,
    t_first: Option<Instant>,
    /// Set once the request was counted; a run dropped before that was cancelled by the client.
    counted: bool,
}

impl Run {
    fn started(&self) -> bool {
        self.t_first.is_some()
    }

    async fn next_event(&mut self) -> Option<Event> {
        match self.generation.as_mut() {
            Some(g) => g.events.recv().await,
            None => None,
        }
    }

    /// Advances with one engine event. `Some` ends the run.
    fn on_event(&mut self, event: Option<Event>, out: &mut Vec<Piece>) -> Option<Result<Finished, ApiError>> {
        match event {
            Some(Event::Started { prompt_tokens, cached_tokens, queue_wait }) => {
                (self.prompt_tokens, self.cached_tokens, self.queue_wait) = (prompt_tokens, cached_tokens, queue_wait);
                self.t_first = Some(Instant::now());
                None
            }
            Some(Event::Tokens { ids, logprobs }) => {
                self.turn.feed(&ids, logprobs.as_deref(), out);
                // A stop string, or a tool call too many: the answer is complete, the engine need not go on.
                self.turn.cut.is_some().then(|| Ok(self.complete(None)))
            }
            Some(Event::Finished { reason: FinishReason::Cancelled, .. }) => Some(Err(self.fail(Outcome::Cancelled, ApiError::shutting_down()))),
            Some(Event::Finished { reason, .. }) => {
                self.turn.finish(reason == FinishReason::Stop, out);
                Some(Ok(self.complete(Some(reason))))
            }
            Some(Event::Failed(e)) => {
                let error = match e {
                    EngineError::Device(m) => ApiError::device_fault(m),
                    EngineError::Stopped => ApiError::shutting_down(),
                    other => ApiError::internal(other.to_string()),
                };
                Some(Err(self.fail(Outcome::Failed, error)))
            }
            // Every request the engine takes ends with an event; one it failed misses it only if its
            // reader was a channel's length behind.
            None => {
                let error = match self.s.engine().health() {
                    Health::Failed => ApiError::engine_failed(),
                    _ => ApiError::internal("the engine dropped the request"),
                };
                Some(Err(self.fail(Outcome::Failed, error)))
            }
        }
    }

    /// The answer is complete: counts it, measures it, logs it.
    fn complete(&mut self, engine: Option<FinishReason>) -> Finished {
        self.generation = None;
        let now = Instant::now();
        let finish = self.turn.finish_reason(engine);
        let usage =
            UsageOut { prompt: self.prompt_tokens, completion: self.turn.consumed, cached: self.cached_tokens, reasoning: self.turn.reasoning_tokens() };
        let total = now - self.t_submit;
        let first = self.t_first.unwrap_or(now);
        let rates = Rates {
            request: total.saturating_sub(self.queue_wait),
            prefill: Some((usage.prompt.saturating_sub(usage.cached), (first - self.t_submit).saturating_sub(self.queue_wait))),
            decode: (usage.completion > 1).then(|| (usage.completion - 1, now - first)),
        };
        let invalid_json = self.turn.invalid_json_calls();
        let m = self.s.metrics();
        m.count(match finish {
            "tool_calls" => Outcome::ToolCalls,
            "length" => Outcome::Length,
            _ => Outcome::Stop,
        });
        m.observe(&rates);
        m.invalid_tool_call_json(invalid_json);
        self.counted = true;
        tracing::info!(
            target: "sparkplug::request",
            id = %self.meta.id,
            model = %self.meta.model,
            stream = self.stream,
            finish_reason = finish,
            prompt_tokens = usage.prompt,
            cached_tokens = usage.cached,
            completion_tokens = usage.completion,
            reasoning_tokens = usage.reasoning,
            tool_calls = self.turn.message.tool_calls.len(),
            tool_calls_invalid_json = invalid_json,
            cut = self.turn.cut.map(Cut::name),
            queue_wait_ms = self.queue_wait.as_secs_f64() * 1e3,
            ttft_ms = (first - self.t_submit).as_secs_f64() * 1e3,
            total_ms = total.as_secs_f64() * 1e3,
            "chat completion"
        );
        Finished { finish, usage }
    }

    /// The request ended without an answer.
    fn fail(&mut self, outcome: Outcome, error: ApiError) -> ApiError {
        self.generation = None;
        self.s.metrics().count(outcome);
        self.counted = true;
        tracing::warn!(
            target: "sparkplug::request",
            id = %self.meta.id,
            model = %self.meta.model,
            stream = self.stream,
            outcome = outcome.name(),
            code = error.code,
            completion_tokens = self.turn.consumed,
            total_ms = self.t_submit.elapsed().as_secs_f64() * 1e3,
            "chat completion failed: {}",
            error.message
        );
        error
    }

    /// Nobody is there for the answer any more: gives the slot back, unless the run is over anyway.
    fn cancel(&mut self, why: Gone) {
        if self.counted {
            return;
        }
        // Dropping the generation cancels the request in the engine.
        self.generation = None;
        self.s.metrics().count(Outcome::Cancelled);
        self.counted = true;
        tracing::info!(
            target: "sparkplug::request",
            id = %self.meta.id,
            model = %self.meta.model,
            stream = self.stream,
            outcome = "cancelled",
            completion_tokens = self.turn.consumed,
            total_ms = self.t_submit.elapsed().as_secs_f64() * 1e3,
            "chat completion cancelled: {why}"
        );
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        // Dropped mid-flight: the client went away (the handler's future, or the stream's reader).
        self.cancel(Gone::Left);
    }
}

/// Whether the server takes a request now. One that it does not take is counted like one the engine
/// refuses.
fn accepting(s: &AppState) -> Result<(), ApiError> {
    let error = match s.engine().health() {
        Health::Ready | Health::Busy => return Ok(()),
        Health::Starting => ApiError::not_ready(),
        Health::Draining | Health::Stopped => ApiError::shutting_down(),
        Health::Failed => ApiError::engine_failed(),
    };
    s.metrics().count(Outcome::Rejected);
    tracing::warn!(target: "sparkplug::request", outcome = "rejected", code = error.code, "chat completion rejected");
    Err(error)
}

/// A request that was read: what the engine is asked for, and what its answer depends on.
struct Asked {
    req: ChatRequest,
    start: Start,
    generate: GenerateRequest,
}

/// Bodies up to this size are read by the worker of the runtime that received them. A larger one
/// can take up to a second, during which that worker would serve no stream and no health check.
const READ_IN_PLACE: usize = 16 << 10;

/// Reads a request's body, away from the runtime's workers if it is large.
async fn read(s: &AppState, body: Bytes) -> Result<Asked, ApiError> {
    if body.len() <= READ_IN_PLACE {
        return ask(s, &body);
    }
    // The permit goes along: whoever reads needs it until the end, also when nobody waits any more.
    let permit = s.large_bodies().clone().acquire_owned().await.expect("never closed");
    let s = s.clone();
    let read = tokio::task::spawn_blocking(move || {
        let asked = ask(&s, &body);
        drop((body, permit));
        asked
    });
    read.await.unwrap_or_else(|e| Err(ApiError::internal(format!("reading the request: {e}"))))
}

/// Validates the body, lays the prompt out and tokenises it.
fn ask(s: &AppState, body: &[u8]) -> Result<Asked, ApiError> {
    let (cfg, info) = (s.config(), s.engine().info());
    let mut req = ChatRequest::parse(body, &Limits { served: &cfg.served_model_names, strict: cfg.strict_requests, vocab_size: info.vocab_size })?;
    let Prompt { tokens, start } = s.renderer().render(s.tokenizer().as_ref(), &mut req.prompt, req.reasoning_effort, info.max_context)?;
    req.prompt.messages.clear(); // The tokens are all that is needed of them.
    let remaining = info.max_context - tokens.len() as u32;
    let mut generate = GenerateRequest::greedy(tokens, req.max_tokens.map_or(remaining, |n| n.min(remaining)));
    generate.sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(cfg.default_temperature),
        top_p: req.top_p.unwrap_or(cfg.default_top_p),
        top_k: req.top_k.unwrap_or(0),
        min_p: req.min_p.unwrap_or(cfg.default_min_p),
        seed: req.seed.unwrap_or_else(fresh_seed),
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        repetition_penalty: req.repetition_penalty,
        logit_bias: req.logit_bias.clone(),
    };
    generate.stop_token_ids = s.specials().ends.iter().copied().collect();
    (generate.k, generate.logprobs, generate.cache) = (req.mtp_k, req.logprobs, req.cache);
    Ok(Asked { req, start, generate })
}

/// Submits a request; `Err` is the response of one that never ran.
fn start(s: &AppState, Asked { req, start, generate }: Asked) -> Result<(Run, Vec<Piece>), ApiError> {
    let (e, cfg) = (s.engine(), s.config());
    let prompt_tokens = generate.prompt.len() as u32;
    let mut ids = fresh_seed();
    let meta = Meta {
        id: format!("chatcmpl-{}", random_alphanumeric(&mut ids, 22)),
        created: unix_now(),
        model: req.model.clone(),
        fingerprint: system_fingerprint(&cfg.artifact_uuid),
    };
    let t_submit = Instant::now();
    let generation = s.source().submit(generate).map_err(|r| {
        let error = match r {
            Rejected::QueueFull => ApiError::queue_full(),
            // It failed after the look above, or a drain began.
            Rejected::NotAccepting if e.health() == Health::Failed => ApiError::engine_failed(),
            Rejected::NotAccepting => ApiError::shutting_down(),
            Rejected::TooLong { prompt, max_context } => return ApiError::context_length_exceeded("messages", prompt, max_context),
            Rejected::Invalid(m) => return ApiError { param: None, ..ApiError::invalid_value("", m) },
        };
        s.metrics().count(Outcome::Rejected);
        tracing::warn!(target: "sparkplug::request", id = %meta.id, model = %meta.model, outcome = "rejected", code = error.code, "chat completion rejected");
        error
    })?;
    let (turn, first) = Turn::new(s, &req, &start, ids);
    let run = Run {
        s: s.clone(),
        meta,
        turn,
        generation: Some(generation),
        stream: req.stream,
        include_usage: req.include_usage,
        prompt_tokens,
        cached_tokens: 0,
        queue_wait: Duration::ZERO,
        t_submit,
        t_first: None,
        counted: false,
    };
    Ok((run, first))
}

/// Resolves once the client of `conn` has left; never without a connection to watch.
async fn left(conn: Option<&Conn>) {
    match conn {
        Some(conn) => conn.left().await,
        None => std::future::pending().await,
    }
}

pub(crate) async fn chat_completions(State(s): State<AppState>, conn: Option<Extension<ConnectInfo<Conn>>>, body: Result<Bytes, BytesRejection>) -> Response {
    let conn = conn.map(|Extension(ConnectInfo(conn))| conn);
    let body = match body {
        Ok(b) => b,
        Err(e) if e.status() == StatusCode::PAYLOAD_TOO_LARGE => return ApiError::request_too_large(s.config().max_body_bytes).into_response(),
        Err(e) => return ApiError::invalid_json(e.body_text()).into_response(),
    };
    let started = match accepting(&s) {
        Ok(()) => read(&s, body).await.and_then(|asked| start(&s, asked)),
        Err(e) => Err(e),
    };
    let (run, first) = match started {
        Ok(started) => started,
        Err(e) => return e.into_response(),
    };
    if run.stream {
        streaming(run, first, conn)
    } else {
        blocking(run, conn).await
    }
}

/// `stream: false`: one JSON body when the generation ends. If the client disconnects, hyper drops
/// this future, and the run with it, or this notices by itself (see [`crate::conn`]).
async fn blocking(mut run: Run, conn: Option<Conn>) -> Response {
    let mut left = pin!(left(conn.as_ref()));
    let mut pieces = vec![];
    let finished = loop {
        let event = tokio::select! {
            event = run.next_event() => event,
            // The status nginx logs for this; nobody is there to read it.
            _ = &mut left => return StatusCode::from_u16(499).expect("a valid status").into_response(),
        };
        pieces.clear();
        if let Some(end) = run.on_event(event, &mut pieces) {
            break end;
        }
    };
    match finished {
        Ok(f) => {
            let field = run.s.config().reasoning_field;
            let body = completion_json(&run.meta, &mut run.turn, f.finish, &f.usage, field);
            ([(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))], body.compact()).into_response()
        }
        Err(e) => e.into_response(),
    }
}

/// `stream: true`: the response starts at once; a task drives the request and writes the events.
fn streaming(run: Run, first: Vec<Piece>, conn: Option<Conn>) -> Response {
    let cfg = run.s.config();
    let (out, frames) = outbox(cfg.max_stream_backlog_bytes, cfg.client_timeout);
    tokio::spawn(drive_stream(run, first, out, conn));
    let headers = [
        (header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream; charset=utf-8")),
        (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        (header::HeaderName::from_static("x-accel-buffering"), HeaderValue::from_static("no")),
    ];
    (headers, Body::from_stream(frames)).into_response()
}

/// Runs a stream to its end, or until its client is gone.
async fn drive_stream(mut run: Run, first: Vec<Piece>, mut out: Outbox, conn: Option<Conn>) {
    let Err(mut gone) = deliver(&mut run, first, &mut out, conn.as_ref()).await else { return };
    // The kernel gives a client up after the same time as the outbox, and at the pace of a model before
    // it: it counts from when the client had no room, the outbox from when the kernel had none either.
    if let (Gone::Left, Some(limit)) = (gone, run.s.config().client_timeout) {
        if conn.as_ref().is_some_and(Conn::timed_out) {
            gone = Gone::Silent(limit);
        }
    }
    let generated = run.counted;
    run.cancel(gone);
    if gone != Gone::Left {
        // It is still there. What it left unread is worth nothing now, and would keep the
        // connection, and what the kernel holds for it, for as long as it likes.
        run.s.metrics().stream_stalled();
        if generated {
            tracing::info!(id = %run.meta.id, "the answer was complete, its stream is broken off: {gone}");
        }
        out.break_off();
        if let Some(conn) = conn {
            conn.abort();
        }
    }
}

async fn deliver(run: &mut Run, first: Vec<Piece>, out: &mut Outbox, conn: Option<&Conn>) -> Result<(), Gone> {
    let mut left = pin!(left(conn));
    let cfg = run.s.config().clone();
    let field = cfg.reasoning_field;
    let telemetry = run.s.engine().telemetry().clone();
    let mut keep_alive = tokio::time::interval_at(tokio::time::Instant::now() + cfg.keep_alive, cfg.keep_alive);
    keep_alive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut first = Some(first);
    let mut last_delta: Option<Instant> = None;
    let mut pieces = vec![];
    // The engine's events are taken as they come, whatever the client does with them.
    loop {
        let waiting = !run.started();
        let event = tokio::select! {
            event = run.next_event() => event,
            gone = out.gone() => return Err(gone),
            _ = &mut left => return Err(Gone::Left),
            _ = keep_alive.tick(), if waiting => {
                // Not for a client that has not taken the last ones.
                if out.is_clear() {
                    out.push(Bytes::from_static(SSE_KEEP_ALIVE))?;
                }
                continue;
            }
        };
        pieces.clear();
        let end = run.on_event(event, &mut pieces);
        if waiting && run.started() {
            // The role chunk: prefill has produced the first token.
            let role = Json::object([("role", "assistant".into()), ("content", "".into())]);
            out.push(sse(&chunk_json(&run.meta, role, None, None)))?;
            pieces.splice(0..0, first.take().unwrap_or_default());
        }
        if !pieces.is_empty() {
            let now = Instant::now();
            if let (Some(prev), true) = (last_delta, telemetry.enabled()) {
                telemetry.sse_gap.observe((now - prev).as_micros() as u64);
            }
            last_delta = Some(now);
        }
        for (i, piece) in pieces.iter().enumerate() {
            let logprobs = if i == 0 { run.turn.take_logprobs() } else { None };
            out.push(sse(&chunk_json(&run.meta, delta_json(piece, field), logprobs, None)))?;
        }
        if end.is_none() && run.turn.logprobs_pending >= SILENT_LOGPROBS {
            let logprobs = run.turn.take_logprobs();
            out.push(sse(&chunk_json(&run.meta, Json::Object(vec![]), logprobs, None)))?;
        }
        match end {
            None => continue,
            Some(Ok(f)) => {
                // Log-probabilities of tokens that produced no text (the EOS) travel with the last chunk.
                let logprobs = if run.turn.logprobs_pending > 0 { run.turn.take_logprobs() } else { None };
                out.push(sse(&chunk_json(&run.meta, Json::Object(vec![]), logprobs, Some(f.finish))))?;
                if run.include_usage {
                    let mut usage = run.meta.envelope("chat.completion.chunk");
                    usage.insert("choices", Json::Array(vec![]));
                    usage.insert("usage", f.usage.json());
                    out.push(sse(&usage))?;
                }
                out.push(Bytes::from_static(SSE_DONE))?;
            }
            // An error after the stream began: the error event, then the end without [DONE].
            Some(Err(e)) => out.push(Bytes::from(format!("data: {}\n\n", e.body())))?,
        }
        // The request is over and its slot free; the client still gets what it has not taken yet.
        return tokio::select! {
            cleared = out.clear() => cleared,
            _ = &mut left => Err(Gone::Left),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fingerprint_is_spk_and_eight_hex_digits_of_the_uuid() {
        assert_eq!(system_fingerprint("3f9a1c2e-77aa-4b1c-9d2e-000000000000"), "spk-3f9a1c2e");
        assert_eq!(system_fingerprint("3F9A1C2E77AA"), "spk-3f9a1c2e");
        assert_eq!(system_fingerprint(""), "spk-");
    }

    #[test]
    fn seeds_differ_from_call_to_call() {
        let seeds: std::collections::HashSet<u64> = (0..64).map(|_| fresh_seed()).collect();
        assert_eq!(seeds.len(), 64);
    }

    #[test]
    fn usage_adds_up_and_carries_the_details() {
        let u = UsageOut { prompt: 5_633, completion: 256, cached: 5_632, reasoning: 120 };
        assert_eq!(
            u.json().compact(),
            r#"{"prompt_tokens":5633,"completion_tokens":256,"total_tokens":5889,"prompt_tokens_details":{"cached_tokens":5632},"completion_tokens_details":{"reasoning_tokens":120}}"#
        );
    }

    #[test]
    fn deltas_have_the_shapes_of_the_contract() {
        let both = ReasoningField::Both;
        assert_eq!(delta_json(&Piece::Content("The roofline".into()), both).compact(), r#"{"content":"The roofline"}"#);
        assert_eq!(delta_json(&Piece::Reasoning("Let me".into()), ReasoningField::Reasoning).compact(), r#"{"reasoning":"Let me"}"#);
        assert_eq!(delta_json(&Piece::Reasoning("Let me".into()), ReasoningField::ReasoningContent).compact(), r#"{"reasoning_content":"Let me"}"#);
        assert_eq!(delta_json(&Piece::Reasoning("Let me".into()), both).compact(), r#"{"reasoning":"Let me","reasoning_content":"Let me"}"#);
        let call = Piece::ToolCall { index: 0, id: "a1B2c3D4e".into(), name: "get_weather".into() };
        assert_eq!(
            delta_json(&call, both).compact(),
            r#"{"tool_calls":[{"index":0,"id":"a1B2c3D4e","type":"function","function":{"name":"get_weather","arguments":""}}]}"#
        );
        let args = Piece::ToolArgs { index: 0, text: "{\"city\": \"Par".into() };
        assert_eq!(delta_json(&args, both).compact(), r#"{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\": \"Par"}}]}"#);
        let meta = Meta { id: "chatcmpl-x".into(), created: 7, model: "m".into(), fingerprint: "spk-00000000".into() };
        assert_eq!(
            String::from_utf8(sse(&chunk_json(&meta, Json::Object(vec![]), None, Some("tool_calls"))).to_vec()).unwrap(),
            "data: {\"id\":\"chatcmpl-x\",\"object\":\"chat.completion.chunk\",\"created\":7,\"model\":\"m\",\"system_fingerprint\":\"spk-00000000\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"
        );
        let role = chunk_json(&meta, Json::object([("role", "assistant".into()), ("content", "".into())]), None, None);
        assert!(role.compact().ends_with(r#""choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"#), "{}", role.compact());
    }
}

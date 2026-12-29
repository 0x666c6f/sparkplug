//! `POST /v1/chat/completions` (API_AND_CLI.md §6.1–§6.5), and what it has in common with the other
//! endpoints that generate:
//!
//! - [`Turn`]: the tokens of one choice, read by the output parser and the stop strings;
//! - [`Run`]: one HTTP request — its choices, their generations in the engine, the accounting;
//! - [`Shape`]: how an endpoint writes the answer, as one JSON body or as a stream of SSE events;
//! - [`answer`]: from the body of a request to its response.
use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{FromRequest, Request};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use sparkplug_core::engine::{Dictation, Event, FinishReason, GenerateRequest, Generation, Predicted, TokenLogprobs};
use sparkplug_core::ids::TokenId;
use sparkplug_core::picture::run_tokens;
use sparkplug_core::telemetry::TraceContext;
use sparkplug_core::{CachePolicy, EngineError, Health, Rejected, Tokenizer};
use tokio::sync::Semaphore;
use tokio::time::{Interval, MissedTickBehavior};

use crate::conn::{self, Conn};
use crate::errors::ApiError;
use crate::guard;
use crate::inbox::{Held, Lost};
use crate::json::Json;
use crate::metrics::{Outcome, Rates};
use crate::outbox::{outbox, Gone, Outbox};
use crate::panics::{bug, caught};
use crate::parser::{next_random, push_piece, random_alphanumeric, Flow, Markup, Piece, Reader};
use crate::places::Further;
use crate::prompt::{token_text, Conversation, Prompt, Start};
use crate::response_format::{dead_end, hold, is_dead_end, is_held};
use crate::schema::{ChatRequest, Common};
use crate::stop::StopMatcher;
use crate::{AppState, ReasoningField, StreamGranularity, CALLER};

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

/// The sampling seed of the `i`-th choice of a prompt. The first has the request's own: it is the
/// answer the request would get with `n: 1`.
fn seed_of_choice(seed: u64, i: usize) -> u64 {
    if i == 0 {
        return seed;
    }
    let mut state = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    next_random(&mut state)
}

pub(crate) fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// `spk-` and the first 8 hex digits of the artifact UUID.
pub(crate) fn system_fingerprint(artifact_uuid: &str) -> String {
    let hex: String = artifact_uuid.chars().filter(char::is_ascii_hexdigit).take(8).collect();
    format!("spk-{}", hex.to_ascii_lowercase())
}

// ---------------------------------------------------------------------------------------------
// One choice: tokens in, pieces out.
// ---------------------------------------------------------------------------------------------

/// A tool call of the response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolCallOut {
    pub id: String,
    pub name: String,
    /// Verbatim, valid JSON or not.
    pub arguments: String,
}

/// A part of the answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Item {
    Content(String),
    Reasoning(String),
    Call(ToolCallOut),
}

/// Why the server stopped reading before the engine finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cut {
    StopString,
    /// A tool call beyond the calls the request allows.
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

/// How the log-probabilities of an answer's tokens are listed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Listing {
    /// An object for every token: what it is, how likely it was, what else was.
    Tokens,
    /// The same, for the tokens of the texts only, and by text: the form of `/v1/responses`.
    Texts,
    /// Every token as a row of four columns: the form of `/v1/completions`.
    Columns,
}

/// How the output of a request is read.
#[derive(Debug, Clone)]
pub(crate) struct Reading {
    pub markup: Markup,
    /// Where the prompt left off.
    pub start: Start,
    /// How many tool calls the answer may have.
    pub max_calls: usize,
    /// The answer is held to a format, or to the parameters of its tools ([`response_format::is_held`]).
    pub held: bool,
    pub stop: Arc<[String]>,
    /// What becomes of the log-probabilities of the tokens, if they are asked for.
    pub logprobs: Option<Listing>,
}

/// The log-probabilities of the tokens of one text of an answer.
struct TextLogprobs {
    /// Which item of the answer the text is.
    item: usize,
    /// All of them, written out with commas between.
    entries: String,
    /// How much of that was handed over.
    sent: usize,
}

/// One response being assembled: tokens go through the output parser, content through the stop
/// strings, and every token is accounted for.
pub(crate) struct Turn {
    parser: Box<dyn Reader>,
    stop: StopMatcher,
    tok: Arc<dyn Tokenizer>,
    per_token: bool,
    /// Tokens read from the engine: `completion_tokens`.
    pub consumed: u32,
    pub cut: Option<Cut>,
    /// Every token of the budget comes and counts, though the answer be over (`ignore_eos`).
    to_the_end: bool,
    /// The answer is held to a format, or to the names or the parameters of its tools.
    held: bool,
    /// The answer so far, in the order it was generated.
    pub items: Vec<Item>,
    listing: Option<Listing>,
    /// The log-probabilities listed since they were last taken, as arrays still to be closed.
    /// The objects in the first of these, or a column in each.
    logprobs: [String; 4],
    logprobs_pending: usize,
    /// With [`Listing::Texts`]: those of each text of the answer, in order.
    text_logprobs: Vec<TextLogprobs>,
    /// Characters of the text before the next token (`text_offset`).
    offset: usize,
    /// [`Asked::listed`] for the prompt of this answer. Empty: its tokens are not listed.
    prompt: Arc<[u32]>,
    /// How many of them were.
    listed: usize,
    /// The log-probabilities of all tokens consumed, added up, as far as the engine reports them.
    likelihood: f64,
}

impl Turn {
    /// The turn and the pieces known before the first token (a tool call forced by name).
    fn new(s: &AppState, reading: &Reading, prompt: &GenerateRequest, seed: u64) -> (Turn, Vec<Piece>) {
        let tok = s.tokenizer().clone();
        let to_the_end = prompt.ignore_eos;
        let mut specials = s.specials().clone();
        if to_the_end {
            specials.ends.clear();
        }
        let (parser, first) = reading.markup.reader(tok.as_ref(), &specials, &reading.start, reading.max_calls, seed);
        let mut turn = Turn {
            parser,
            stop: StopMatcher::new(reading.stop.clone()),
            tok,
            per_token: s.config().stream_granularity == StreamGranularity::Token,
            consumed: 0,
            cut: None,
            to_the_end,
            held: reading.held,
            items: vec![],
            listing: reading.logprobs,
            logprobs: Default::default(),
            logprobs_pending: 0,
            text_logprobs: vec![],
            offset: 0,
            prompt: Default::default(),
            listed: 0,
            likelihood: 0.0,
        };
        let mut out = vec![];
        first.into_iter().for_each(|p| turn.emit(p, &mut out));
        (turn, out)
    }

    /// Lists the tokens of the prompt before those of the answer. Nothing says how likely the `first` is; the
    /// others come from the engine ([`say`]).
    fn list_prompt(&mut self, first: TokenId, prompt: Arc<[u32]>) {
        self.write_row([0usize.into(), Json::Null, self.token_name(first).into(), Json::Null]);
        self.prompt = prompt;
        self.next_of_prompt();
    }

    /// The next token to list is the one behind.
    fn next_of_prompt(&mut self) {
        self.listed += 1;
        self.offset = self.prompt[self.listed] as usize;
    }

    /// Whether the next token is one of the prompt. The last entry is where the answer begins.
    fn lists_the_prompt(&self) -> bool {
        self.listed + 1 < self.prompt.len()
    }

    pub fn reasoning_tokens(&self) -> u32 {
        self.parser.reasoning_tokens()
    }

    /// Whether the answer ends in a thought that the model has closed.
    pub fn ends_in_a_closed_thought(&self) -> bool {
        matches!(self.items.last(), Some(Item::Reasoning(_))) && self.parser.thought_closed()
    }

    /// Everything of the answer that is content, in one text.
    pub fn content(&self) -> String {
        self.items.iter().map(|item| if let Item::Content(t) = item { t.as_str() } else { "" }).collect()
    }

    fn reasoning(&self) -> String {
        self.items.iter().map(|item| if let Item::Reasoning(t) = item { t.as_str() } else { "" }).collect()
    }

    /// The stop string that ended the answer, if one did.
    pub fn stop_string(&self) -> Option<&str> {
        self.stop.matched()
    }

    pub fn tool_calls(&self) -> impl Iterator<Item = &ToolCallOut> {
        self.items.iter().filter_map(|item| if let Item::Call(c) = item { Some(c) } else { None })
    }

    /// Records a piece of the answer and hands it on.
    fn emit(&mut self, piece: Piece, out: &mut Vec<Piece>) {
        match (&piece, self.items.last_mut()) {
            (Piece::Content(t), Some(Item::Content(all))) | (Piece::Reasoning(t), Some(Item::Reasoning(all))) => all.push_str(t),
            (Piece::Content(t) | Piece::Reasoning(t), _) if t.is_empty() => {}
            (Piece::Content(t), _) => self.items.push(Item::Content(t.clone())),
            (Piece::Reasoning(t), _) => self.items.push(Item::Reasoning(t.clone())),
            (Piece::ToolCall { id, name, .. }, _) => {
                self.items.push(Item::Call(ToolCallOut { id: id.clone(), name: name.clone(), arguments: String::new() }));
            }
            // Arguments belong to the call announced last.
            (Piece::ToolArgs { text, .. }, Some(Item::Call(call))) => call.arguments.push_str(text),
            (Piece::ToolArgs { .. }, _) => {}
        }
        push_piece(out, piece);
    }

    /// Sends the parser's pieces on: content goes through the stop strings, and text they hold
    /// back is released as soon as the output is no longer content.
    fn route(&mut self, parsed: &mut Vec<Piece>, out: &mut Vec<Piece>) {
        if self.stop.is_empty() {
            for piece in parsed.drain(..) {
                self.emit(piece, out);
            }
            return;
        }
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
        if !self.parser.in_content() {
            let held = self.stop.flush();
            self.emit(Piece::Content(held), out);
        }
    }

    /// Feeds the tokens of one step. `out` receives what to send: one piece per kind for the
    /// step, or the pieces of each token with `--stream-granularity token`.
    fn feed(&mut self, ids: &[TokenId], logprobs: Option<&[TokenLogprobs]>, out: &mut Vec<Piece>) {
        let (mut parsed, mut step) = (vec![], vec![]);
        for (i, &id) in ids.iter().enumerate() {
            if self.cut.is_some() || self.parser.over() && !self.to_the_end {
                break;
            }
            let logprobs = logprobs.and_then(|l| l.get(i));
            if self.lists_the_prompt() {
                logprobs.into_iter().for_each(|lp| self.list(lp));
                self.next_of_prompt();
                continue;
            }
            self.consumed += 1;
            if let Some(lp) = logprobs {
                self.likelihood += reported(lp.logprob);
                self.list(lp);
            }
            let flow = self.parser.push(id, &mut parsed);
            if self.listing == Some(Listing::Columns) {
                self.offset += parsed.iter().map(|p| if let Piece::Content(text) = p { text.chars().count() } else { 0 }).sum::<usize>();
            }
            self.route(&mut parsed, &mut step);
            if flow == Flow::Enough && self.cut.is_none() && !self.to_the_end {
                self.cut = Some(Cut::ToolCall);
            }
            if self.per_token {
                // Keep the boundary between tokens and reuse the buffer for the next one.
                out.append(&mut step);
            }
        }
        out.append(&mut step);
    }

    /// The engine finished. `complete`: by itself (an end token), not because a budget ran out.
    fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) {
        let mut parsed = vec![];
        self.parser.finish(complete, &mut parsed);
        self.route(&mut parsed, out);
    }

    /// `tool_calls` if a call was parsed, else what ended the generation. Of an answer that is held to
    /// something `tool_calls` says that every call is complete, so there a budget that ran out goes first.
    fn finish_reason(&self, engine: Option<FinishReason>) -> &'static str {
        let ran_out = engine == Some(FinishReason::Length);
        if self.tool_calls().next().is_some() && !(self.held && ran_out) {
            "tool_calls"
        } else if ran_out {
            "length"
        } else {
            "stop"
        }
    }

    /// Tool calls whose arguments are not valid JSON.
    fn invalid_json_calls(&self) -> u64 {
        self.tool_calls().filter(|c| serde_json::from_str::<serde::de::IgnoredAny>(&c.arguments).is_err()).count() as u64
    }

    /// How likely the answer was, token for token, if the engine was asked to say.
    pub fn mean_logprob(&self) -> f64 {
        self.likelihood / self.consumed.max(1) as f64
    }

    /// Lists the log-probabilities of a token that is about to be read, if they were asked for.
    fn list(&mut self, lp: &TokenLogprobs) {
        match self.listing {
            None => {}
            Some(Listing::Texts) => self.list_text(lp),
            Some(Listing::Tokens) => self.write_row([self.logprob_entry(lp)]),
            Some(Listing::Columns) => self.write_row(self.logprob_row(lp)),
        }
    }

    fn write_row(&mut self, row: impl IntoIterator<Item = Json>) {
        for (written, entry) in self.logprobs.iter_mut().zip(row) {
            written.push(if written.is_empty() { '[' } else { ',' });
            entry.write(written);
        }
        self.logprobs_pending += 1;
    }

    /// Lists a token with the text it goes on with, or the one that begins with it.
    fn list_text(&mut self, lp: &TokenLogprobs) {
        if !self.parser.in_content() || self.tok.is_special(lp.token) {
            return;
        }
        let item = self.items.len() - usize::from(matches!(self.items.last(), Some(Item::Content(_))));
        let entry = self.logprob_entry(lp);
        match self.text_logprobs.last_mut() {
            Some(text) if text.item == item => {
                text.entries.push(',');
                entry.write(&mut text.entries);
            }
            _ => self.text_logprobs.push(TextLogprobs { item, entries: entry.compact(), sent: 0 }),
        }
    }

    /// The log-probabilities of the text that is item `item` of the answer: a list, empty if nobody asked.
    pub fn text_logprobs(&self, item: usize) -> Json {
        let text = self.text_logprobs.binary_search_by_key(&item, |text| text.item);
        Json::Written(format!("[{}]", text.map_or("", |at| &self.text_logprobs[at].entries)))
    }

    /// Those that have come since the last call.
    pub fn new_text_logprobs(&mut self, item: usize) -> Json {
        let Ok(at) = self.text_logprobs.binary_search_by_key(&item, |text| text.item) else { return Json::Array(vec![]) };
        let text = &mut self.text_logprobs[at];
        let new = &text.entries[std::mem::replace(&mut text.sent, text.entries.len())..];
        Json::Written(format!("[{}]", new.strip_prefix(',').unwrap_or(new)))
    }

    /// Hands over what was listed since the last call, empty or not; `None` if nothing was asked for, or
    /// if it is kept by text.
    pub fn take_logprobs(&mut self) -> Option<Json> {
        self.logprobs_pending = 0;
        let [first, second, third, fourth] = std::mem::take(&mut self.logprobs);
        let list = |mut entries: String| {
            if entries.is_empty() {
                return Json::Array(vec![]);
            }
            entries.reserve_exact(1);
            entries.push(']');
            Json::Written(entries)
        };
        match self.listing? {
            Listing::Texts => None,
            Listing::Tokens => Some(Json::object([("content", list(first))])),
            Listing::Columns => {
                Some(Json::object([("text_offset", list(first)), ("token_logprobs", list(second)), ("tokens", list(third)), ("top_logprobs", list(fourth))]))
            }
        }
    }

    /// `{"token", "logprob", "bytes"}` of a token. A special token has no bytes, which `/v1/responses` has
    /// no `null` for.
    fn token_json(&self, id: TokenId, logprob: f32) -> Json {
        let text = token_text(self.tok.as_ref(), id);
        let bytes = match self.tok.is_special(id) {
            true if self.listing == Some(Listing::Texts) => Json::Array(vec![]),
            true => Json::Null,
            false => Json::Array(self.tok.token_bytes(id).iter().map(|&b| Json::from(b as u32)).collect()),
        };
        Json::object([("token", text.into()), ("logprob", reported(logprob).into()), ("bytes", bytes)])
    }

    fn logprob_entry(&self, lp: &TokenLogprobs) -> Json {
        let mut entry = self.token_json(lp.token, lp.logprob);
        entry.insert("top_logprobs", Json::Array(lp.top.iter().map(|&(id, logprob)| self.token_json(id, logprob)).collect()));
        entry
    }

    /// `text_offset`, `token_logprobs`, `tokens` and `top_logprobs` of a token. The last is an object with
    /// the most likely tokens and this one.
    fn logprob_row(&self, lp: &TokenLogprobs) -> [Json; 4] {
        let mut top: Vec<(String, Json)> = vec![];
        for &(id, logprob) in lp.top.iter().chain([&(lp.token, lp.logprob)]) {
            let name = self.token_name(id);
            // Two tokens can have one name; the more likely one comes first.
            if !top.iter().any(|(known, _)| *known == name) {
                top.push((name, reported(logprob).into()));
            }
        }
        [self.offset.into(), reported(lp.logprob).into(), self.token_name(lp.token).into(), Json::Object(top)]
    }

    /// A token as a key: one that is no text by itself is `bytes:\xc3`.
    fn token_name(&self, id: TokenId) -> String {
        match String::from_utf8(self.tok.token_bytes(id)) {
            Ok(text) if !self.tok.is_special(id) => text,
            Ok(_) => token_text(self.tok.as_ref(), id),
            Err(e) => e.as_bytes().iter().fold("bytes:".to_owned(), |name, byte| format!("{name}\\x{byte:02x}")),
        }
    }
}

/// A token the sampler had ruled out has no finite log-probability; OpenAI reports -9999.0.
fn reported(logprob: f32) -> f64 {
    if logprob.is_finite() {
        logprob as f64
    } else {
        -9999.0
    }
}

// ---------------------------------------------------------------------------------------------
// One request: its choices, and the accounting.
// ---------------------------------------------------------------------------------------------

/// What every response object of a request repeats.
#[derive(Debug, Clone)]
pub(crate) struct Meta {
    pub id: String,
    pub created: u64,
    pub model: String,
    pub fingerprint: String,
    /// The trace of the caller, for the request log.
    pub trace_id: Option<String>,
}

impl Meta {
    pub fn envelope(&self, object: &str) -> Json {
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
    /// The tokens of the prediction that the answer has, which `completion` counts, and the others, which it
    /// does not.
    pub prediction: Predicted,
    /// The tokens of the prompt that are pictures.
    pub pictures: u32,
}

impl UsageOut {
    pub fn json(&self) -> Json {
        let details = Json::object([
            ("reasoning_tokens", self.reasoning.into()),
            ("accepted_prediction_tokens", self.prediction.accepted.into()),
            ("rejected_prediction_tokens", self.prediction.rejected.into()),
        ]);
        let mut prompt = Json::object([("cached_tokens", self.cached.into())]);
        if self.pictures > 0 {
            prompt.insert("image_tokens", self.pictures.into());
        }
        Json::object([
            ("prompt_tokens", self.prompt.into()),
            ("completion_tokens", self.completion.into()),
            ("total_tokens", (self.prompt as u64 + self.completion as u64).into()),
            ("prompt_tokens_details", prompt),
            ("completion_tokens_details", details),
        ])
    }
}

/// How an endpoint writes its answers. Of a stream, each call appends the frames of what has
/// happened.
pub(crate) trait Shape: Send + Sync + 'static {
    /// What the log calls a request.
    const NAME: &'static str;
    /// What the ids of its answers begin with.
    const ID: &'static str;
    /// The field the prompt comes from.
    const PROMPT: &'static str;

    /// The answer in one piece.
    fn body(&mut self, run: &mut Run) -> Json;

    /// An error of a request that has begun, in the words of this endpoint: whoever finds it knows those of a chat.
    fn in_its_words(error: ApiError) -> ApiError {
        error
    }

    /// What a stream says while its request waits for a slot, or for its prompt to be read.
    const KEEP_ALIVE: &'static [u8] = SSE_KEEP_ALIVE;

    /// The stream is open; nothing is generated yet.
    fn open(&mut self, _run: &mut Run, _out: &mut Vec<Bytes>) {}
    /// The first token of choice `i` is on the way.
    fn begin(&mut self, _run: &mut Run, _i: usize, _out: &mut Vec<Bytes>) {}
    /// What a step brought for choice `i`: maybe nothing to read.
    fn pieces(&mut self, run: &mut Run, i: usize, pieces: &[Piece], out: &mut Vec<Bytes>);
    /// Choice `i` is complete.
    fn end(&mut self, run: &mut Run, i: usize, out: &mut Vec<Bytes>);
    /// All of them are.
    fn close(&mut self, run: &mut Run, out: &mut Vec<Bytes>);
    /// The request failed. Nothing follows.
    fn fail(&mut self, _run: &mut Run, error: &ApiError, out: &mut Vec<Bytes>) {
        out.push(Bytes::from(format!("data: {}\n\n", error.body())));
    }
}

/// A request that was read: what the engine is asked for, and how the answer is read and written.
pub(crate) struct Asked<S> {
    pub shape: S,
    pub model: String,
    pub stream: bool,
    /// One request to the engine per prompt, with the seed of its first choice.
    pub prompts: Vec<GenerateRequest>,
    /// Per prompt, if its tokens are to be listed before those of the answer: where each begins in the text
    /// that the answer begins with, in characters, and behind the last where the answer itself does.
    pub listed: Vec<Arc<[u32]>>,
    /// The `logit_bias` of all of them, which they get as they are submitted: it can be as long as the
    /// vocabulary, and they are up to two thousand.
    pub logit_bias: Vec<(TokenId, f32)>,
    /// Choices per prompt.
    pub n: usize,
    /// What the client says the answer probably is, as tokens. Empty: nothing.
    pub prediction: Vec<TokenId>,
    pub reading: Reading,
    /// A choice that ends before all tokens of its prompt are `listed` is an error, not a short answer.
    pub whole_listing: bool,
}

/// Where a choice is.
enum Stage {
    /// The engine has not been asked for it yet.
    Waiting,
    /// With what a further choice holds until the engine has begun with it.
    Generating(Generation, Option<Further>),
    Over,
}

impl Stage {
    /// The choice is complete, or not wanted any more. The generation, if there was one.
    fn end(&mut self) -> Option<Generation> {
        match std::mem::replace(self, Stage::Over) {
            Stage::Generating(generation, _) => Some(generation),
            _ => None,
        }
    }
}

/// One choice of an answer.
pub(crate) struct Choice {
    pub turn: Turn,
    /// The pieces known before the first token.
    first: Vec<Piece>,
    stage: Stage,
    /// Whether its prompt was read: the first token is there.
    begun: bool,
    prompt_tokens: u32,
    /// Those of them that are pictures.
    picture_tokens: u32,
    cached_tokens: u32,
    /// What came of the request's prediction. The engine says so with its last event.
    prediction: Predicted,
    /// `finish_reason`, once it is complete.
    pub finish: Option<&'static str>,
    /// Whether it ends where its budget, or the context, did.
    pub cut_short: bool,
    /// When its last delta was sent.
    last_delta: Option<Instant>,
}

/// Log-probabilities travel with the text of their tokens. After this many tokens without any (the
/// name of a tool call that does not end) they get a chunk of their own.
const SILENT_LOGPROBS: usize = 64;

impl Choice {
    /// Log-probabilities that have waited for a text long enough. At the end of the answer they go with that.
    pub fn overdue_logprobs(&mut self) -> Option<Json> {
        (self.finish.is_none() && self.turn.logprobs_pending >= SILENT_LOGPROBS).then(|| self.turn.take_logprobs())?
    }

    /// Those of the tokens that brought no text any more: the end token, a stop string.
    pub fn last_logprobs(&mut self) -> Option<Json> {
        (self.turn.logprobs_pending > 0).then(|| self.turn.take_logprobs())?
    }
}

/// What an event was for the choice it came from.
enum Step {
    /// Its first token is on the way.
    Begun,
    Went,
    /// It is complete. `last`: and so is the answer, which has been counted, measured and logged.
    Ended {
        last: bool,
    },
}

/// How long until the engine is asked again whether it takes a further choice.
const ASK_AGAIN: Duration = Duration::from_millis(50);

/// How long a request waits for a place that is on its way back ([`crate::places`]): longer than any tick
/// of an engine that works.
const LONGEST_TICK: Duration = Duration::from_secs(10);

/// One HTTP request: the engine's events in, the pieces of its choices out, and the accounting.
///
/// The choices of a prompt share one evaluation of it. The first goes to the engine alone; when its
/// first token is there, the state of the prompt is in its slot, and the others go on from a copy of
/// that. A request has no more generations in the engine at a time than the engine runs side by side, and
/// those of all requests wait in one half of its queue at most: the queue is for other requests too.
pub(crate) struct Run {
    pub s: AppState,
    pub meta: Meta,
    /// [`Shape::NAME`].
    name: &'static str,
    stream: bool,
    /// Per prompt, until its last choice is in the engine.
    prompts: Vec<Option<GenerateRequest>>,
    /// [`Asked::whole_listing`].
    whole_listing: bool,
    /// [`Asked::logit_bias`].
    logit_bias: Vec<(TokenId, f32)>,
    prediction: Vec<TokenId>,
    /// Choices per prompt.
    pub n: usize,
    /// `n` per prompt, prompt by prompt.
    pub choices: Vec<Choice>,
    /// Whether the choices of a prompt go on from the first one's state. A request that leaves
    /// nothing in the cache has none to go on from.
    shared: bool,
    /// The most generations at a time.
    places: usize,
    /// The choices that are generating.
    live: Vec<usize>,
    /// Which of them is asked first for its next event.
    turn_of: usize,
    /// Choices the engine has not been asked for yet.
    waiting: usize,
    /// The engine had no room for a further choice; when to ask again.
    ask_again: Option<Instant>,
    queue_wait: Duration,
    /// By when it must have a slot ([`crate::ServerConfig::queue_timeout`]). `None` once it has begun.
    slot_by: Option<Instant>,
    t_submit: Instant,
    t_first: Option<Instant>,
    /// Set once the request was counted; a run dropped before that was cancelled by the client.
    counted: bool,
}

impl Run {
    /// Whether the client gets tokens now, or waits for the first ones.
    fn generating(&self) -> bool {
        self.live.iter().any(|&i| self.choices[i].begun)
    }

    /// Asks the engine for choice `i`; with leave for all but the first.
    fn submit(&mut self, i: usize, further: Option<Further>) -> Result<(), Rejected> {
        let (at, nth) = (i / self.n, i % self.n);
        let prompt = &mut self.prompts[at];
        // A copy: if the engine refuses it, it is asked again.
        let mut request = prompt.clone().expect("kept for the choices that wait");
        request.sampling.seed = seed_of_choice(request.sampling.seed, nth);
        request.sampling.logit_bias.clone_from(&self.logit_bias);
        let generation = match &self.prediction[..] {
            [] => self.s.source().submit(request)?,
            prediction => self.s.source().submit_predicted(request, prediction)?,
        };
        if nth + 1 == self.n {
            *prompt = None;
        }
        self.choices[i].stage = Stage::Generating(generation, further);
        self.live.push(i);
        self.waiting -= 1;
        if self.waiting == 0 {
            // No choice can need another attempt. Release the buffers while the engine runs.
            self.prompts = Vec::new();
            self.logit_bias = Vec::new();
            self.prediction = Vec::new();
        }
        Ok(())
    }

    /// The choice to ask the engine for next. The first one of a prompt can always go, the others once
    /// it has begun; before the next prompt, whose slot could be the one that holds the state.
    fn next_choice(&self) -> Option<usize> {
        let can_go = |i: usize| i % self.n == 0 || !self.shared || self.choices[i - i % self.n].begun;
        (0..self.choices.len()).find(|&i| matches!(self.choices[i].stage, Stage::Waiting) && can_go(i))
    }

    /// Asks the engine for as many of the waiting choices as can go now. `Some`: it takes none any
    /// more, which is the last event of the choice it refused.
    fn ask_for_more(&mut self) -> Option<(usize, Option<Event>)> {
        while self.waiting > 0 && self.live.len() < self.places && self.ask_again.is_none() {
            let i = self.next_choice()?;
            let (asked, no_memory) = match self.s.further() {
                None => (Err(Rejected::QueueFull), None),
                leave => guard::further(|| self.submit(i, leave)),
            };
            if let Some(short) = no_memory {
                return Some((i, Some(Event::Failed(EngineError::OutOfMemory(short.to_string())))));
            }
            match asked {
                Ok(()) => {}
                Err(Rejected::QueueFull) => self.ask_again = Some(Instant::now() + ASK_AGAIN),
                Err(Rejected::NotAccepting) if self.s.guard().health() == Health::Failed => return Some((i, None)),
                Err(Rejected::NotAccepting) => return Some((i, Some(Event::Failed(EngineError::Stopped)))),
                // It took the first choice of the prompt, which differs in the seed only.
                Err(refused) => {
                    tracing::error!(id = %self.meta.id, "the engine does not take choice {i}: {refused}");
                    return Some((i, None));
                }
            }
        }
        None
    }

    /// The next event of any choice, and which one's it is. `Err`: the request has failed without one. May
    /// be dropped and called again at any point.
    async fn next_event(&mut self) -> Result<(usize, Option<Event>), ApiError> {
        loop {
            if let Some(refused) = self.ask_for_more() {
                return Ok(refused);
            }
            let (ask_again, slot_by) = (self.ask_again, self.slot_by);
            let at = |time: Option<Instant>| tokio::time::sleep_until(time.unwrap_or_else(Instant::now).into());
            tokio::select! {
                next = std::future::poll_fn(|cx| self.poll_event(cx)) => return Ok(next),
                _ = at(ask_again), if ask_again.is_some() => self.ask_again = None,
                _ = at(slot_by), if slot_by.is_some() => {
                    if self.waits_for_a_slot() {
                        // The client waits still, and it is the server that ends this: like a queue that is full.
                        return Err(self.fail(Outcome::Rejected, ApiError::queue_timeout()));
                    }
                    // Out of the queue is not yet in a slot (`--kv-pool`): it may be found short of pages from now until it begins.
                    self.slot_by = Some(Instant::now() + ASK_AGAIN);
                }
            }
        }
    }

    /// Whether every one of the generations waits for others to end. The engine's first event comes later than
    /// the slot, when the prompt has been read.
    fn waits_for_a_slot(&self) -> bool {
        self.live.iter().all(|&i| match &self.choices[i].stage {
            Stage::Generating(generation, _) => self.s.engine().is_queued(generation.id),
            _ => true,
        })
    }

    /// The choices take turns, so that none waits for another that has always something to say.
    fn poll_event(&mut self, cx: &mut Context<'_>) -> Poll<(usize, Option<Event>)> {
        for k in 0..self.live.len() {
            let at = (self.turn_of + k) % self.live.len();
            let i = self.live[at];
            let Stage::Generating(generation, _) = &mut self.choices[i].stage else { continue };
            if let Poll::Ready(event) = generation.events.poll_recv(cx) {
                self.turn_of = at + 1;
                return Poll::Ready((i, event));
            }
        }
        Poll::Pending
    }

    /// Advances choice `i` with an event of its generation. `Err`: the request has failed.
    fn on_event(&mut self, i: usize, event: Option<Event>, out: &mut Vec<Piece>) -> Result<Step, ApiError> {
        match event {
            Some(Event::Started { prompt_tokens, cached_tokens, queue_wait }) => {
                let choice = &mut self.choices[i];
                (choice.cached_tokens, choice.begun) = (cached_tokens, true);
                // One whose tokens are said is a prompt of one token to the engine.
                if choice.turn.prompt.is_empty() {
                    choice.prompt_tokens = prompt_tokens;
                }
                if let Stage::Generating(_, further) = &mut choice.stage {
                    *further = None;
                }
                out.append(&mut choice.first);
                if self.t_first.is_none() {
                    (self.t_first, self.slot_by) = (Some(Instant::now()), None);
                    self.queue_wait += queue_wait;
                }
                Ok(Step::Begun)
            }
            Some(Event::Tokens { ids, logprobs }) => {
                let turn = &mut self.choices[i].turn;
                turn.feed(&ids, logprobs.as_deref(), out);
                // A stop string, or a tool call too many: the choice is complete, the engine need not go on.
                Ok(if turn.cut.is_some() { self.end(i, None) } else { Step::Went })
            }
            Some(Event::Finished { reason: FinishReason::Cancelled, .. }) => Err(self.fail(Outcome::Cancelled, ApiError::shutting_down())),
            Some(Event::Finished { reason, .. }) if self.whole_listing && self.choices[i].turn.lists_the_prompt() => {
                // Other requests have the pages of a shared pool (`--kv-pool`), and will give them back.
                let short = reason == FinishReason::Length && self.s.engine().stats().kv_pages.total > 0;
                let (outcome, error) = if short {
                    (Outcome::Rejected, ApiError::memory_full("the KV pool has no page left for the rest of the prompt"))
                } else {
                    (Outcome::Failed, ApiError::internal("the answer ended before the end of its prompt"))
                };
                Err(self.fail(outcome, error))
            }
            Some(Event::Finished { reason, usage, .. }) => {
                let choice = &mut self.choices[i];
                choice.prediction = Predicted { accepted: usage.accepted_prediction_tokens, rejected: usage.rejected_prediction_tokens };
                choice.turn.finish(reason == FinishReason::Stop, out);
                Ok(self.end(i, Some(reason)))
            }
            Some(Event::Failed(e)) => {
                let (outcome, error) = match e {
                    EngineError::Device(m) => (Outcome::Failed, ApiError::device_fault(m)),
                    EngineError::Numeric(m) => (Outcome::Failed, ApiError::numeric_fault(m)),
                    // No fault either: the machine had no memory for this one's state (`--on-demand-kv`). It is
                    // refused, though it has begun, and the engine goes on with the others.
                    EngineError::OutOfMemory(why) => (Outcome::Rejected, ApiError::memory_full(why)),
                    // The request's own: what its conversation had in the caches is gone, and that is too much to make again.
                    EngineError::TooManyPictures { new, most } => {
                        (Outcome::Rejected, ApiError { param: None, ..ApiError::invalid_value("", crate::pictures::too_many_new(new, most)) })
                    }
                    // No fault: it drains, and does not take a further choice.
                    EngineError::Stopped => (Outcome::Cancelled, ApiError::shutting_down()),
                    // Nor is this, or the request's own: it is refused, though it has begun.
                    EngineError::Config(why) if is_dead_end(&why) => (Outcome::Rejected, dead_end()),
                    other => (Outcome::Failed, ApiError::internal(other.to_string())),
                };
                Err(self.fail(outcome, error))
            }
            // Every request the engine takes ends with an event; one it failed misses it only if its
            // reader was a channel's length behind.
            None => {
                let error = match self.s.guard().health() {
                    Health::Failed => ApiError::engine_failed(),
                    _ => ApiError::internal("the engine dropped the request"),
                };
                Err(self.fail(Outcome::Failed, error))
            }
        }
    }

    /// Choice `i` is complete, and with the last one the answer.
    fn end(&mut self, i: usize, engine: Option<FinishReason>) -> Step {
        let choice = &mut self.choices[i];
        if let (Some(generation), None) = (choice.stage.end(), engine) {
            self.s.give_up(generation);
        }
        choice.finish = Some(choice.turn.finish_reason(engine));
        choice.cut_short = engine == Some(FinishReason::Length);
        self.live.retain(|&live| live != i);
        // There is room in the engine now.
        self.ask_again = None;
        let last = self.live.is_empty() && self.waiting == 0;
        if last {
            self.complete();
        }
        Step::Ended { last }
    }

    /// A prompt is read once, whatever the number of its choices.
    pub fn usage(&self) -> UsageOut {
        let prompts = || self.choices.iter().step_by(self.n);
        let turns = || self.choices.iter().map(|c| &c.turn);
        let predictions = || self.choices.iter().map(|c| c.prediction);
        UsageOut {
            prompt: prompts().map(|c| c.prompt_tokens).sum(),
            cached: prompts().map(|c| c.cached_tokens).sum(),
            completion: turns().map(|t| t.consumed).sum(),
            reasoning: turns().map(Turn::reasoning_tokens).sum(),
            prediction: Predicted { accepted: predictions().map(|p| p.accepted).sum(), rejected: predictions().map(|p| p.rejected).sum() },
            pictures: prompts().map(|c| c.picture_tokens).sum(),
        }
    }

    /// The answer is complete: counts it, measures it, logs it.
    fn complete(&mut self) {
        let now = Instant::now();
        // Of several choices: the one that says the most about the request.
        let finish = ["tool_calls", "length"].into_iter().find(|&f| self.choices.iter().any(|c| c.finish == Some(f))).unwrap_or("stop");
        let usage = self.usage();
        let total = now - self.t_submit;
        let first = self.t_first.unwrap_or(now);
        let later = usage.completion.saturating_sub(self.choices.len() as u32);
        let turns = || self.choices.iter().map(|c| &c.turn);
        // A prompt whose tokens were said was not read, and took the time of an answer.
        let read = turns().all(|turn| turn.prompt.is_empty());
        let rates = Rates {
            request: total.saturating_sub(self.queue_wait),
            // Prompts read side by side share the time to the first token.
            prefill: (read && self.choices.len() == self.n)
                .then(|| (usage.prompt.saturating_sub(usage.cached), (first - self.t_submit).saturating_sub(self.queue_wait))),
            decode: (read && later > 0).then(|| (later, now - first)),
        };
        let invalid_json = turns().map(Turn::invalid_json_calls).sum();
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
            trace_id = self.meta.trace_id,
            model = %self.meta.model,
            stream = self.stream,
            choices = self.choices.len(),
            finish_reason = finish,
            prompt_tokens = usage.prompt,
            cached_tokens = usage.cached,
            completion_tokens = usage.completion,
            reasoning_tokens = usage.reasoning,
            tool_calls = turns().map(|t| t.tool_calls().count()).sum::<usize>(),
            tool_calls_invalid_json = invalid_json,
            cut = turns().find_map(|t| t.cut).map(Cut::name),
            queue_wait_ms = self.queue_wait.as_secs_f64() * 1e3,
            ttft_ms = (first - self.t_submit).as_secs_f64() * 1e3,
            total_ms = total.as_secs_f64() * 1e3,
            "{}",
            self.name
        );
    }

    fn consumed(&self) -> u32 {
        self.choices.iter().map(|c| c.turn.consumed).sum()
    }

    /// Gives the slots back, and takes no more.
    fn let_go(&mut self) {
        self.live.clear();
        self.choices.iter_mut().filter_map(|c| c.stage.end()).for_each(|generation| self.s.give_up(generation));
        self.waiting = 0;
        self.counted = true;
    }

    /// The request ended without an answer, or with one that did not get out.
    fn fail(&mut self, outcome: Outcome, error: ApiError) -> ApiError {
        let counted = self.counted;
        self.let_go();
        if !counted {
            self.s.metrics().count(outcome);
        }
        tracing::warn!(
            target: "sparkplug::request",
            id = %self.meta.id,
            trace_id = self.meta.trace_id,
            model = %self.meta.model,
            stream = self.stream,
            outcome = outcome.name(),
            code = error.code,
            completion_tokens = self.consumed(),
            total_ms = self.t_submit.elapsed().as_secs_f64() * 1e3,
            "{} failed: {}",
            self.name,
            error.message
        );
        error
    }

    /// Nobody is there for the answer any more: gives the slots back, unless the run is over anyway.
    fn cancel(&mut self, why: Gone) {
        if self.counted {
            return;
        }
        // One that still waits for a place is one the engine has refused.
        let outcome = if self.waiting < self.choices.len() { Outcome::Cancelled } else { Outcome::Rejected };
        self.let_go();
        self.s.metrics().count(outcome);
        tracing::info!(
            target: "sparkplug::request",
            id = %self.meta.id,
            trace_id = self.meta.trace_id,
            model = %self.meta.model,
            stream = self.stream,
            outcome = outcome.name(),
            completion_tokens = self.consumed(),
            total_ms = self.t_submit.elapsed().as_secs_f64() * 1e3,
            "{} {}: {why}",
            self.name,
            outcome.name()
        );
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        if std::thread::panicking() && !self.counted {
            self.fail(Outcome::Failed, ApiError::internal("a bug; the panic is in the log"));
        }
        // Dropped mid-flight: the client went away (the handler's future, or the stream's reader).
        self.cancel(Gone::Left);
    }
}

// ---------------------------------------------------------------------------------------------
// From a request to its response.
// ---------------------------------------------------------------------------------------------

/// Whether the server takes a request now, as far as it can tell before it has read it. That the queue is
/// full it says only of a `large` one: any other is as soon read. One that it does not take is counted
/// like one the engine refuses.
///
/// It is the guard that knows, here and wherever a request is refused: an engine that hangs, or gives wrong
/// answers, does not say so of itself.
fn accepting(s: &AppState, name: &str, large: bool) -> Result<(), ApiError> {
    let error = match s.guard().health() {
        Health::Ready | Health::Busy if large && s.is_full() => ApiError::queue_full(),
        Health::Ready | Health::Busy => return Ok(()),
        Health::Starting => ApiError::not_ready(),
        Health::Draining | Health::Stopped => ApiError::shutting_down(),
        Health::Failed => ApiError::engine_failed(),
    };
    s.metrics().count(Outcome::Rejected);
    tracing::warn!(target: "sparkplug::request", outcome = "rejected", code = error.code, "{name} rejected");
    Err(error)
}

/// A request with a body, all of which is there.
pub(crate) struct Received {
    pub s: AppState,
    pub conn: Option<Conn>,
    pub body: Held,
}

impl FromRequest<AppState> for Received {
    type Rejection = Response;

    async fn from_request(req: Request, s: &AppState) -> Result<Received, Response> {
        let conn = conn::of(&req);
        // The size limit applies before any JSON is read. A client can retry with a shorter history.
        let compact = req.headers().get_all("x-sparkplug-size-errors").iter().eq(["compact"])
            && matches!(req.uri().path(), "/v1/chat/completions" | "/v1/responses" | "/v1/messages");
        let body = s.inbox().receive(req.into_body(), left(conn.as_ref())).await.map_err(|lost| match lost {
            Lost::TooLarge => {
                let mut error = ApiError::request_too_large(s.config().max_body_bytes);
                if compact {
                    error.message.insert_str(0, "Input too large. ");
                }
                error.into_response()
            }
            Lost::Late => ApiError::request_timeout().into_response(),
            Lost::Broken(_) if conn.as_ref().is_some_and(Conn::late) => ApiError::request_timeout().into_response(),
            // Where it ends nobody knows, nor where another request would begin.
            Lost::Broken(e) => ([(header::CONNECTION, "close")], ApiError::invalid_json(format!("the body cannot be read: {e}"))).into_response(),
            Lost::Left => nobody_there(),
        })?;
        if let Some(conn) = &conn {
            conn.arrived();
        }
        Ok(Received { s: s.clone(), conn, body })
    }
}

/// Bodies up to this size are read by the worker of the runtime that received them. A larger one
/// can take up to a second, during which that worker would serve no stream and no health check.
const READ_IN_PLACE: usize = 16 << 10;

tokio::task_local! {
    /// Set only while an opted-in blocking reader holds its own permit.
    pub(crate) static ENCODE_READERS: Arc<Semaphore>;
}

/// Reads a request's body, away from the runtime's workers if it is large, and then only if it is
/// `still_wanted` when its turn has come.
pub(crate) async fn read<T: Send + 'static>(
    s: &AppState,
    body: Held,
    still_wanted: impl FnOnce() -> Result<(), ApiError>,
    ask: impl FnOnce(&AppState, &[u8]) -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    // A picture of a few bytes can have millions of pixels, and its type may be spelt with an escape.
    let small = |body: &[u8]| s.limits().pictures.is_none() || !body.windows(5).any(|w| w == b"image" || w.starts_with(b"\\u"));
    if body.len() <= READ_IN_PLACE && small(&body) {
        return ask(s, &body);
    }
    // The permit goes along: whoever reads needs it until the end, also when nobody waits any more.
    let permit = s.large_bodies().clone().acquire_owned().await.expect("never closed");
    still_wanted()?;
    let s = s.clone();
    let read = tokio::task::spawn_blocking(move || {
        let asked = if s.config().parallel_encode { ENCODE_READERS.sync_scope(s.large_bodies().clone(), || ask(&s, &body)) } else { ask(&s, &body) };
        drop((body, permit));
        asked
    });
    read.await.unwrap_or_else(|e| Err(e.try_into_panic().map_or_else(|e| ApiError::internal(format!("reading the request: {e}")), bug)))
}

/// Has the model say a prompt, token by token, instead of reading it: that is how each of its tokens gets a
/// log-probability. The answer goes on behind it.
fn say(request: &mut GenerateRequest) {
    if request.prompt.len() == 1 {
        return;
    }
    let rest = &request.prompt[1..];
    request.dictated = rest.len() as u32;
    request.max_new_tokens += request.dictated;
    request.constraint = Some(Box::new(Dictation::of(rest)));
    request.prompt.truncate(1);
}

/// Submits a request; `Err` is the response of one that never ran. `caller` is the span of the
/// client's trace that made the request.
async fn start<S: Shape>(s: &AppState, caller: Option<TraceContext>, asked: Asked<S>) -> Result<(Run, S), ApiError> {
    let Asked { shape, model, stream, mut prompts, listed, logit_bias, n, prediction, reading, whole_listing } = asked;
    prompts.iter_mut().for_each(|p| p.trace = caller);
    let mut ids = fresh_seed();
    let meta = Meta {
        id: format!("{}{}", S::ID, random_alphanumeric(&mut ids, 22)),
        created: unix_now(),
        model,
        fingerprint: system_fingerprint(&s.config().artifact_uuid),
        trace_id: caller.map(|c| format!("{:032x}", c.trace_id)),
    };
    let choice = |at: usize, seed: u64| {
        let (mut turn, first) = Turn::new(s, &reading, &prompts[at], seed);
        let prompt = &prompts[at].prompt;
        if let Some(listed) = listed.get(at) {
            turn.list_prompt(prompt[0], listed.clone());
        }
        let prompt_tokens = prompt.len() as u32;
        let spec = s.engine().info().pictures;
        let picture_tokens = spec.map_or(0, |spec| prompts[at].pictures.iter().map(|p| run_tokens(spec.shape(&p.image)) as u32).sum());
        let prediction = Predicted::default();
        Choice {
            turn,
            first,
            stage: Stage::Waiting,
            begun: false,
            prompt_tokens,
            picture_tokens,
            cached_tokens: 0,
            prediction,
            finish: None,
            cut_short: false,
            last_delta: None,
        }
    };
    let choices: Vec<Choice> = (0..prompts.len() * n).map(|i| choice(i / n, next_random(&mut ids))).collect();
    if !listed.is_empty() {
        prompts.iter_mut().for_each(say);
    }
    let t_submit = Instant::now();
    let mut run = Run {
        s: s.clone(),
        meta,
        name: S::NAME,
        stream,
        shared: prompts.iter().all(|p| p.cache == CachePolicy::UseAndStore),
        prompts: prompts.into_iter().map(Some).collect(),
        whole_listing,
        logit_bias,
        prediction,
        n,
        waiting: choices.len(),
        choices,
        places: s.engine().config().max_concurrency.max(1) as usize,
        live: vec![],
        turn_of: 0,
        ask_again: None,
        queue_wait: Duration::ZERO,
        slot_by: s.config().queue_timeout.and_then(|limit| t_submit.checked_add(limit)),
        t_submit,
        t_first: None,
        counted: false,
    };
    // Whether the engine takes the request is decided by its first choice.
    let patience = s.config().queue_timeout.map_or(LONGEST_TICK, |limit| limit.min(LONGEST_TICK));
    let admitted = tokio::time::timeout(patience, s.places().admit(|| run.submit(0, None))).await;
    // Nearly nothing, unless it waited for a place.
    run.queue_wait = run.t_submit.elapsed();
    admitted.unwrap_or(Err(Rejected::QueueFull)).map_err(|r| {
        run.let_go();
        let error = match r {
            Rejected::QueueFull => ApiError::queue_full(),
            // It failed after the look above, or a drain began.
            Rejected::NotAccepting if s.guard().health() == Health::Failed => ApiError::engine_failed(),
            Rejected::NotAccepting => ApiError::shutting_down(),
            Rejected::TooLong { prompt, max_context } => return ApiError::context_length_exceeded(S::PROMPT, prompt, max_context),
            Rejected::Invalid(m) => return ApiError { param: None, ..ApiError::invalid_value("", m) },
        };
        s.metrics().count(Outcome::Rejected);
        tracing::warn!(target: "sparkplug::request", id = %run.meta.id, trace_id = run.meta.trace_id, model = %run.meta.model, outcome = "rejected", code = error.code, "{} rejected", S::NAME);
        error
    })?;
    Ok((run, shape))
}

/// Resolves once the client of `conn` has left; never without a connection to watch.
async fn left(conn: Option<&Conn>) {
    match conn {
        Some(conn) => conn.left().await,
        None => std::future::pending().await,
    }
}

/// The answer to a client that has left: the status nginx logs for this. Nobody is there to read it.
fn nobody_there() -> Response {
    StatusCode::from_u16(499).expect("a valid status").into_response()
}

/// Answers a request, unless its client leaves before that. hyper drops the handler of one that has left,
/// where it notices; here the others are (see [`crate::conn`]).
pub(crate) async fn unless_left(conn: Option<&Conn>, answer: impl Future<Output = Result<Response, ApiError>>) -> Response {
    tokio::select! {
        biased;
        answer = answer => answer.unwrap_or_else(IntoResponse::into_response),
        _ = left(conn) => nobody_there(),
    }
}

/// Answers a request. `ask` reads its body: validates it, lays the prompts out and tokenises them.
pub(crate) async fn answer<S: Shape>(
    Received { s, conn, body }: Received,
    ask: impl FnOnce(&AppState, &[u8]) -> Result<Asked<S>, ApiError> + Send + 'static,
) -> Response {
    let caller = CALLER.try_with(|caller| *caller).unwrap_or_default();
    let answer = async {
        accepting(&s, S::NAME, false)?;
        let asked = read(&s, body, || accepting(&s, S::NAME, true), ask).await?;
        let (run, shape) = start(&s, caller, asked).await?;
        if run.stream {
            Ok(streaming(run, shape, conn.clone()))
        } else {
            blocking(run, shape).await
        }
    };
    unless_left(conn.as_ref(), answer).await
}

pub(crate) fn json_response(body: &Json) -> Response {
    ([(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))], body.compact()).into_response()
}

/// `stream: false`: one JSON body when the last choice is complete. If the client disconnects, this future
/// is dropped, and the run with it.
async fn blocking<S: Shape>(mut run: Run, mut shape: S) -> Result<Response, ApiError> {
    let mut pieces = vec![];
    loop {
        let (i, event) = run.next_event().await.map_err(S::in_its_words)?;
        pieces.clear();
        if let Step::Ended { last: true } = run.on_event(i, event, &mut pieces).map_err(S::in_its_words)? {
            return Ok(json_response(&shape.body(&mut run)));
        }
    }
}

/// `stream: true`: the response starts at once; a task drives the request and writes the events.
fn streaming<S: Shape>(run: Run, shape: S, conn: Option<Conn>) -> Response {
    let cfg = run.s.config();
    let (out, frames) = outbox(cfg.max_stream_backlog_bytes, cfg.client_timeout);
    tokio::spawn(drive_stream(run, shape, out, conn));
    let headers = [
        (header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream; charset=utf-8")),
        (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        (header::HeaderName::from_static("x-accel-buffering"), HeaderValue::from_static("no")),
    ];
    (headers, Body::from_stream(frames)).into_response()
}

/// Runs a stream to its end, or until its client is gone.
async fn drive_stream<S: Shape>(mut run: Run, mut shape: S, mut out: Outbox, conn: Option<Conn>) {
    let delivered = match caught(deliver(&mut run, &mut shape, &mut out, conn.as_ref())).await {
        Ok(delivered) => delivered,
        // What was sent stands, and the client is told that no more comes.
        Err(bug) => {
            let error = run.fail(Outcome::Failed, bug);
            let mut frames = vec![];
            shape.fail(&mut run, &error, &mut frames);
            hand_over(&mut out, frames, conn.as_ref()).await
        }
    };
    let Err(mut gone) = delivered else { return out.finish() };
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
        drop(out);
        if let Some(conn) = conn {
            conn.abort();
        }
    }
}

const SSE_KEEP_ALIVE: &[u8] = b": keep-alive\n\n";

/// The ticks of an interval, the first when it is over once. `None` if there are none: it is nothing, or longer
/// than the clock goes.
fn every(interval: Duration) -> Option<Interval> {
    let first = tokio::time::Instant::now().checked_add(interval).filter(|_| !interval.is_zero())?;
    let mut ticks = tokio::time::interval_at(first, interval);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    Some(ticks)
}

async fn tick(ticks: &mut Option<Interval>) {
    match ticks {
        Some(ticks) => {
            ticks.tick().await;
        }
        None => std::future::pending().await,
    }
}

async fn deliver<S: Shape>(run: &mut Run, shape: &mut S, out: &mut Outbox, conn: Option<&Conn>) -> Result<(), Gone> {
    let mut left = pin!(left(conn));
    let mut keep_alive = every(run.s.config().keep_alive);
    let telemetry = run.s.engine().telemetry().clone();
    let (mut pieces, mut frames) = (vec![], vec![]);
    shape.open(run, &mut frames);
    // The engine's events are taken as they come, whatever the client does with them.
    loop {
        for frame in frames.drain(..) {
            out.push(frame)?;
        }
        let waiting = !run.generating();
        let next = tokio::select! {
            next = run.next_event() => next,
            gone = out.gone() => return Err(gone),
            _ = &mut left => return Err(Gone::Left),
            () = tick(&mut keep_alive), if waiting => {
                // Not for a client that has not taken the last ones.
                if out.is_clear() {
                    out.push(Bytes::from_static(S::KEEP_ALIVE))?;
                }
                continue;
            }
        };
        pieces.clear();
        let (i, step) = match next {
            Ok((i, event)) => (i, run.on_event(i, event, &mut pieces)),
            Err(e) => (0, Err(e)),
        };
        if let Ok(Step::Begun) = step {
            shape.begin(run, i, &mut frames);
        }
        if !pieces.is_empty() {
            let last_delta = run.choices[i].last_delta.replace(Instant::now());
            if let (Some(last), true) = (last_delta, telemetry.enabled()) {
                telemetry.sse_gap.observe(last.elapsed().as_micros() as u64);
            }
        }
        match step {
            Ok(step) => {
                shape.pieces(run, i, &pieces, &mut frames);
                let Step::Ended { last } = step else { continue };
                shape.end(run, i, &mut frames);
                if !last {
                    continue;
                }
                shape.close(run, &mut frames);
            }
            Err(e) => shape.fail(run, &S::in_its_words(e), &mut frames),
        }
        return hand_over(out, frames, conn).await;
    }
}

/// Hands over the end of a stream. The request is over and its slots free; the client still gets what it
/// has not taken yet.
async fn hand_over(out: &mut Outbox, frames: Vec<Bytes>, conn: Option<&Conn>) -> Result<(), Gone> {
    for frame in frames {
        out.push_last(frame)?;
    }
    tokio::select! {
        cleared = out.clear() => cleared,
        _ = left(conn) => Err(Gone::Left),
    }
}

pub(crate) fn sse(json: &Json) -> Bytes {
    frame(None, json)
}

/// Write into the frame itself. Only the bytes on the wire count against the stream backlog.
pub(crate) fn frame(event: Option<&str>, json: &Json) -> Bytes {
    let mut out = String::with_capacity(256);
    if let Some(name) = event {
        out.push_str("event: ");
        out.push_str(name);
        out.push('\n');
    }
    out.push_str("data: ");
    json.write(&mut out);
    out.push_str("\n\n");
    Bytes::from(out.into_bytes().into_boxed_slice())
}

pub(crate) const SSE_DONE: &[u8] = b"data: [DONE]\n\n";

// ---------------------------------------------------------------------------------------------
// Chat completions.
// ---------------------------------------------------------------------------------------------

/// How many tool calls the answer may have: none with `tool_choice: "none"`, which is also what a
/// request without tools means, and one with `parallel_tool_calls: false` (§6.5).
pub(crate) fn max_tool_calls(prompt: &Conversation, parallel: bool) -> usize {
    if !prompt.has_tools() {
        0
    } else if parallel {
        usize::MAX
    } else {
        1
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

/// A choice of the non-streaming body (§6.2).
fn choice_json(index: usize, choice: &mut Choice, chat: &Chat) -> Json {
    let logprobs = Json::from(choice.turn.take_logprobs());
    let turn = &choice.turn;
    let (content, reasoning) = (turn.content(), turn.reasoning());
    let calls: Vec<Json> = turn.tool_calls().map(|c| tool_call_json(None, c)).collect();
    let mut message = Json::object([("role", "assistant".into())]);
    // `null` when the model only called tools.
    message.insert("content", if content.is_empty() && !calls.is_empty() { Json::Null } else { content.into() });
    if !reasoning.is_empty() {
        for name in chat.field.names() {
            message.insert(name, reasoning.as_str().into());
        }
    }
    if !calls.is_empty() {
        message.insert("tool_calls", calls.into());
    }
    Json::object([("index", index.into()), ("message", message), ("logprobs", logprobs), ("finish_reason", chat.finish(choice).into())])
}

/// All choices of a streaming chat share the same envelope. Encode it once, leaving the
/// object open for the choice that follows.
fn chunk_prefix(meta: &Meta) -> String {
    let mut prefix = String::from("data: ");
    meta.envelope("chat.completion.chunk").write(&mut prefix);
    prefix.pop();
    prefix.push_str(r#","choices":[{"index":"#);
    prefix
}

/// One `chat.completion.chunk` (§6.3).
fn chunk(prefix: &str, index: usize, delta: Json, logprobs: Option<Json>, finish: Option<&str>) -> Bytes {
    let mut out = String::with_capacity(prefix.len() + 80);
    out.push_str(prefix);
    Json::from(index).write(&mut out);
    out.push_str(r#","delta":"#);
    delta.write(&mut out);
    if let Some(lp) = logprobs {
        out.push_str(r#","logprobs":"#);
        lp.write(&mut out);
    }
    out.push_str(r#","finish_reason":"#);
    Json::from(finish).write(&mut out);
    out.push_str("}]}\n\n");
    Bytes::from(out.into_bytes().into_boxed_slice())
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

/// The last chunk but `[DONE]`, for a stream that asked for it: what all choices took.
pub(crate) fn usage_chunk(run: &Run, object: &str) -> Bytes {
    let mut usage = run.meta.envelope(object);
    usage.insert("choices", Json::Array(vec![]));
    usage.insert("usage", run.usage().json());
    sse(&usage)
}

/// The answers of chat completions (§6.2, §6.3).
pub(crate) struct Chat {
    chunk_prefix: String,
    /// The next index to introduce, when the client needs a contiguous list of choices.
    next_role: Option<usize>,
    field: ReasoningField,
    /// `stream_options.include_usage`.
    include_usage: bool,
    require_complete_batch: bool,
}

impl Chat {
    /// A client may retry all calls together, even if the arguments so far are valid JSON.
    fn finish(&self, choice: &Choice) -> Option<&'static str> {
        if self.require_complete_batch && choice.cut_short && (choice.turn.parser.cut_in_later_call() || choice.turn.tool_calls().nth(1).is_some()) {
            Some("length")
        } else {
            choice.finish
        }
    }
}

impl Shape for Chat {
    const NAME: &'static str = "chat completion";
    const ID: &'static str = "chatcmpl-";
    const PROMPT: &'static str = "messages";

    fn body(&mut self, run: &mut Run) -> Json {
        let mut body = run.meta.envelope("chat.completion");
        body.insert("choices", Json::Array(run.choices.iter_mut().enumerate().map(|(i, c)| choice_json(i, c, self)).collect()));
        body.insert("usage", run.usage().json());
        body
    }

    fn open(&mut self, run: &mut Run, _out: &mut Vec<Bytes>) {
        self.chunk_prefix = chunk_prefix(&run.meta);
    }

    /// The OpenAI Python stream helper appends each new choice to a list, then looks it up by index.
    /// Introduce any missing roles before this choice, without delaying its first token.
    fn begin(&mut self, _run: &mut Run, i: usize, out: &mut Vec<Bytes>) {
        for index in self.next_role.unwrap_or(i)..=i {
            let role = Json::object([("role", "assistant".into()), ("content", "".into())]);
            out.push(chunk(&self.chunk_prefix, index, role, None, None));
        }
        if let Some(next) = &mut self.next_role {
            *next = (*next).max(i + 1);
        }
    }

    fn pieces(&mut self, run: &mut Run, i: usize, pieces: &[Piece], out: &mut Vec<Bytes>) {
        let choice = &mut run.choices[i];
        for (at, piece) in pieces.iter().enumerate() {
            let logprobs = if at == 0 { choice.turn.take_logprobs() } else { None };
            out.push(chunk(&self.chunk_prefix, i, delta_json(piece, self.field), logprobs, None));
        }
        if let Some(logprobs) = choice.overdue_logprobs() {
            out.push(chunk(&self.chunk_prefix, i, Json::Object(vec![]), Some(logprobs), None));
        }
    }

    fn end(&mut self, run: &mut Run, i: usize, out: &mut Vec<Bytes>) {
        let choice = &mut run.choices[i];
        // Log-probabilities of tokens that produced no text (the EOS) travel with the last chunk.
        let logprobs = choice.last_logprobs();
        out.push(chunk(&self.chunk_prefix, i, Json::Object(vec![]), logprobs, self.finish(choice)));
    }

    fn close(&mut self, run: &mut Run, out: &mut Vec<Bytes>) {
        if self.include_usage {
            out.push(usage_chunk(run, "chat.completion.chunk"));
        }
        out.push(Bytes::from_static(SSE_DONE));
    }
}

/// Validates the body, lays the prompt out and tokenises it.
fn ask(s: &AppState, body: &[u8], require_complete_batch: bool) -> Result<Asked<Chat>, ApiError> {
    let (cfg, info) = (s.config(), s.engine().info());
    let mut req = ChatRequest::parse(body, &s.limits())?;
    let mut prompt = s.renderer().render_with_updates(s.tokenizer().as_ref(), &mut req.prompt, info.max_context, s.config().instruction_updates)?;
    let max_calls = max_tool_calls(&req.prompt, req.parallel_tool_calls);
    let constraint = hold(s, &req.common, &req.prompt, &mut prompt, max_calls, req.named_tool_only)?;
    let Prompt { tokens, pictures, start, markup } = prompt;
    // Forced calls start in a tool state. Strict tools already report a cutoff as `length`.
    let require_complete_batch = require_complete_batch && matches!(start, Start::Content | Start::Reasoning);
    let shape = Chat {
        chunk_prefix: String::new(),
        next_role: cfg.ordered_choice_roles.then_some(0),
        field: cfg.reasoning_field,
        include_usage: req.include_usage,
        require_complete_batch,
    };
    let prompts = vec![GenerateRequest { constraint, pictures, ..s.generate(tokens, req.max_tokens, req.logprobs, &req.common) }];
    // More than an answer can have is nothing to hold in memory.
    let prediction = s.renderer().hint(s.tokenizer().as_ref(), &req.prediction, info.max_context as usize);
    let Common { model, stream, stop, logit_bias, .. } = req.common;
    let reading = Reading { markup, start, max_calls, held: is_held(&req.prompt), stop: stop.into(), logprobs: req.logprobs.map(|_| Listing::Tokens) };
    Ok(Asked { shape, model, stream, prompts, listed: vec![], logit_bias, n: req.n, prediction, reading, whole_listing: false })
}

pub(crate) async fn chat_completions(headers: HeaderMap, received: Received) -> Response {
    let ask: fn(&AppState, &[u8]) -> _ = match headers.get_all("x-sparkplug-require-complete-batch").iter().eq(["true"]) {
        true => |s, body| ask(s, body, true),
        false => |s, body| ask(s, body, false),
    };
    answer(received, ask).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn parallel_encode_reader_scope_and_cancelled_reader_keep_permits() {
        use std::{future::pending, sync::mpsc};
        use tokio::sync::oneshot;
        use tokio::time::timeout;

        use crate::test_rig::{scripted, server_config, STUCK};
        use crate::{ServerConfig, LARGE_BODIES};

        let rig = scripted(ServerConfig { parallel_encode: true, ..server_config() });
        let s = &rig.state;
        let make_body = |size| async move { s.inbox().receive(Body::from("x".repeat(size)), pending()).await.unwrap() };
        let inline = read(s, make_body(READ_IN_PLACE).await, || Ok(()), |_, _| Ok(ENCODE_READERS.try_with(|_| ()).is_err())).await;
        assert!(inline.unwrap());

        let start = || {
            let s = s.clone();
            let (entered, ready) = oneshot::channel();
            let (release, held) = mpsc::channel();
            let task = tokio::spawn(async move {
                let body = s.inbox().receive(Body::from("x".repeat(READ_IN_PLACE + 1)), pending()).await.unwrap();
                read(
                    &s,
                    body,
                    || Ok(()),
                    move |s, _| {
                        let scoped = ENCODE_READERS.try_with(|readers| Arc::ptr_eq(readers, s.large_bodies())).unwrap_or(false);
                        let _ = entered.send(scoped);
                        // Disconnection also releases the closure when an assertion fails.
                        let _ = held.recv_timeout(STUCK);
                        Ok(())
                    },
                )
                .await
            });
            (task, ready, release)
        };

        // Four actual blocking readers are inside their scopes. A fifth can enter only after
        // a closure exits, even when an admitted reader's HTTP task is gone.
        let mut active = Vec::new();
        for _ in 0..LARGE_BODIES {
            let (task, ready, release) = start();
            assert!(timeout(STUCK, ready).await.unwrap().unwrap());
            active.push((task, release));
        }
        let readers = s.large_bodies();
        assert_eq!(readers.available_permits(), 0);
        let (next, mut ready, release_next) = start();
        let (cancelled, release_cancelled) = active.pop().unwrap();
        cancelled.abort();
        assert!(cancelled.await.unwrap_err().is_cancelled());
        assert_eq!(readers.available_permits(), 0);
        assert!(matches!(ready.try_recv(), Err(oneshot::error::TryRecvError::Empty)));
        release_cancelled.send(()).unwrap();
        assert!(timeout(STUCK, ready).await.unwrap().unwrap());
        assert_eq!(readers.available_permits(), 0);

        active.push((next, release_next));
        for (task, release) in active {
            release.send(()).unwrap();
            timeout(STUCK, task).await.unwrap().unwrap().unwrap();
        }
        assert_eq!(readers.available_permits(), LARGE_BODIES);
    }

    #[test]
    fn listing_a_single_token_leaves_the_answer_free() {
        let mut request = GenerateRequest::greedy(vec![300], 40);
        request.ignore_eos = true;
        say(&mut request);
        assert!(request.constraint.is_none());
        assert_eq!((request.prompt, request.dictated, request.max_new_tokens), (vec![300], 0, 40));
    }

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
        let u = UsageOut { prompt: 5_633, completion: 256, cached: 5_632, reasoning: 120, prediction: Predicted { accepted: 96, rejected: 7 }, pictures: 0 };
        assert_eq!(
            u.json().compact(),
            r#"{"prompt_tokens":5633,"completion_tokens":256,"total_tokens":5889,"prompt_tokens_details":{"cached_tokens":5632},"completion_tokens_details":{"reasoning_tokens":120,"accepted_prediction_tokens":96,"rejected_prediction_tokens":7}}"#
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
        let meta = Meta { id: "chatcmpl-x".into(), created: 7, model: "m".into(), fingerprint: "spk-00000000".into(), trace_id: None };
        let prefix = chunk_prefix(&meta);
        assert_eq!(
            std::str::from_utf8(&chunk(&prefix, 0, Json::Object(vec![]), None, Some("tool_calls"))).unwrap(),
            "data: {\"id\":\"chatcmpl-x\",\"object\":\"chat.completion.chunk\",\"created\":7,\"model\":\"m\",\"system_fingerprint\":\"spk-00000000\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"
        );
        let role = chunk(&prefix, 3, Json::object([("role", "assistant".into()), ("content", "".into())]), None, None);
        let role = std::str::from_utf8(&role).unwrap();
        assert!(role.ends_with(concat!(r#""choices":[{"index":3,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"#, "\n\n")), "{role}");
        let scored = chunk(&prefix, 12, Json::Object(vec![]), Some(Json::Null), None);
        assert!(scored.ends_with(b"\"choices\":[{\"index\":12,\"delta\":{},\"logprobs\":null,\"finish_reason\":null}]}\n\n"));
    }
}

//! `POST /v1/messages` and `POST /v1/messages/count_tokens`: Anthropic's Messages API, which Claude Code and
//! the Anthropic SDKs speak (API_AND_CLI.md §6.14).
//!
//! The conversation is that of a chat, so the request becomes one ([`chat`]): the same prompt, the same checks,
//! the same reading of the answer, the same cache. This module's own is the way in and the way out:
//!
//! - [`gate`]: the key in either of the two headers, the `anthropic-version` header, and every error in the
//!   envelope of this API, whoever in the server refuses the request;
//! - [`History`]: content blocks in, the messages of a chat out. A block that nothing here can be done with is
//!   refused by its type, never left out;
//! - [`CacheControlHints`]: what the request says about the prompt cache;
//! - [`Messages`]: the answer as content blocks, in one piece or as named events.
//!
//! The server keeps nothing between requests and runs no tools: a tool is one of the client's.
use std::collections::{hash_map::Entry, HashMap};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::Router;
use sparkplug_core::engine::GenerateRequest;
use sparkplug_core::{CacheKey, CachePolicy, CacheRetention, ChatDialect};

use crate::chat::{answer, json_response, max_tool_calls, read, unless_left, Asked, Item, Reading, Received, Run, Shape, UsageOut};
use crate::errors::ApiError;
use crate::json::Json;
use crate::panics::caught;
use crate::parser::Piece;
use crate::prompt::{Conversation, Prompt};
use crate::response_format::{hold, is_held};
use crate::schema::{article, conversation, unanswered, Common, Fields, Limits, COMMON_FIELDS, NATIVE_FIELDS};
use crate::template::pyjson::{self, object, string, Value};
use crate::template::{is_media, Grammar, ToolChoice};
use crate::{guard, AppState};

/// What the endpoint has besides the fields of all of them.
const MESSAGE_FIELDS: &[&str] = &[
    "messages",
    "system",
    "max_tokens",
    "stop_sequences",
    "tools",
    "tool_choice",
    "x_named_tool_only",
    "thinking",
    "cache_control",
    "output_config",
    "x_exact_schema_numbers",
    "mcp_servers",
    "container",
    "thread",
];

/// Beta names may share a header or come in separate headers.
fn beta(headers: &HeaderMap, name: &str) -> bool {
    headers.get_all("anthropic-beta").iter().filter_map(|h| h.to_str().ok()).any(|list| list.split(',').any(|item| item.trim() == name))
}

/// Changing effort can change the answer. Require a single explicit opt-in as well as the beta.
fn turn_effort(headers: &HeaderMap) -> bool {
    let mut flags = headers.get_all("x-sparkplug-turn-effort").iter();
    flags.next().is_some_and(|v| v == "true") && flags.next().is_none() && beta(headers, "mid-conversation-output-config-2026-07-01")
}

/// The versions of the API that a request can name in `anthropic-version`. The server answers both in the same way:
/// what the later one refuses in a request, it does not refuse (`temperature`, `top_p`, `top_k`), or refuses in both
/// (documents, and citations on what the user says).
const VERSIONS: [&str; 2] = ["2023-06-01", "2026-10-21"];

/// The `signature` of a thinking block. Anthropic signs what its models thought, and takes back only what it
/// signed. Here reasoning is text like any other, sent back as it was written or not at all: nothing is signed, and
/// nothing is checked when it comes back. A client still expects the field, and some drop a block without one.
const SIGNATURE: &str = "sparkplug-unsigned";

/// The one member of the `input` of a call whose arguments, as the model wrote them, are no JSON object. An answer
/// in one piece has no other place for them, and `{}` would be a call that a client runs.
const INVALID_INPUT: &str = "_invalid_json";

// ---------------------------------------------------------------------------------------------
// The way in: the key, the version, and errors in the form of this API.
// ---------------------------------------------------------------------------------------------

/// The routes of the Messages API. `--api-key` holds for them as for the others, in either header.
pub(crate) fn routes(state: &AppState) -> Router<AppState> {
    let answers = Router::new().route("/v1/messages", post(messages)).route_layer(middleware::from_fn_with_state(state.clone(), guard::ask));
    Router::new()
        .merge(answers)
        .route("/v1/messages/count_tokens", post(count_tokens))
        // Before the layers, so that this answer too is for those who have the key, and in the envelope.
        .method_not_allowed_fallback(crate::method_not_allowed)
        .layer(middleware::from_fn(crate::note_caller))
        .layer(middleware::from_fn_with_state(state.clone(), gate))
}

/// Lets a request in that has the key and names a version, and puts whatever refuses it later into the
/// envelope of this API.
async fn gate(State(s): State<AppState>, headers: HeaderMap, req: Request, next: Next) -> Response {
    let answer = match admitted(&s, &headers) {
        Ok(()) => caught(next.run(req)).await.unwrap_or_else(IntoResponse::into_response),
        Err(refused) => refused.into_response(),
    };
    in_envelope(answer)
}

/// The key, if the server has one, comes as `x-api-key: KEY` or as `Authorization: Bearer KEY`: the SDKs have sent
/// the first for years and send the second now.
fn admitted(s: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    if let Some(key) = &s.config().api_key {
        let sent = [headers.get("x-api-key").and_then(|value| value.to_str().ok()), crate::bearer(headers)];
        // Both are compared, whichever is right.
        if !sent.into_iter().flatten().fold(false, |right, sent| right | crate::constant_time_eq(sent.as_bytes(), key.as_bytes())) {
            let message = "missing or invalid API key: it goes into the `x-api-key` header, or into `Authorization` as a bearer token";
            return Err(ApiError { message: message.into(), ..ApiError::invalid_api_key() });
        }
    }
    let speaks = || format!("this server speaks {}", VERSIONS.join(" and "));
    match headers.get("anthropic-version").map(HeaderValue::to_str) {
        Some(Ok(version)) if VERSIONS.contains(&version) => Ok(()),
        None => Err(ApiError::invalid_value("anthropic-version", format!("the `anthropic-version` header is required; {}", speaks()))),
        Some(Ok(version)) => {
            Err(ApiError::invalid_value("anthropic-version", format!("`anthropic-version: {version}` is no version of the API; {}", speaks())))
        }
        Some(Err(_)) => Err(ApiError::invalid_value("anthropic-version", format!("the `anthropic-version` header is no text; {}", speaks()))),
    }
}

/// The status and the `error.type` of this API for an error of the server.
///
/// A queue that is full stays a 429 with its `Retry-After`. A server that is starting, draining, or has kept the
/// request waiting too long says 503 to the others and 529 `overloaded_error` here: that is the word of this API
/// for "not now", and its clients wait and ask again.
fn said(status: StatusCode) -> (StatusCode, &'static str) {
    match status.as_u16() {
        401 => (status, "authentication_error"),
        403 => (status, "permission_error"),
        404 => (status, "not_found_error"),
        413 => (status, "request_too_large"),
        429 => (status, "rate_limit_error"),
        503 | 529 => (StatusCode::from_u16(529).expect("a valid status"), "overloaded_error"),
        500..=599 => (status, "api_error"),
        // What is wrong with the request, the method (405) and the time it took to arrive (408) included.
        _ => (status, "invalid_request_error"),
    }
}

/// A prompt that is too long, in the words of Anthropic's error. The code of an error has no place in this API, so
/// clients read the message: Claude Code knows this one, sums its conversation up and asks again.
fn too_long(error: &ApiError) -> Option<String> {
    let lengths = (error.code == "context_length_exceeded").then_some(&error.message)?;
    let (prompt, limit) = lengths.strip_prefix("prompt is ")?.split_once(" tokens; the context limit is ")?;
    Some(format!("prompt is too long: {prompt} tokens > {limit} maximum"))
}

/// `{"type": "error", "error": {"type", "message"}}`: the body of an error, and the data of an `error` event.
fn error_json(error: &ApiError) -> Json {
    let (_, kind) = said(error.status);
    let message = too_long(error).unwrap_or_else(|| error.message.clone());
    Json::object([("type", "error".into()), ("error", Json::object([("type", kind.into()), ("message", message.into())]))])
}

/// An answer as it is, unless it is an error of the server: that keeps its headers and gets the body of this API.
fn in_envelope(answer: Response) -> Response {
    let Some(error) = answer.extensions().get::<ApiError>().cloned() else { return answer };
    let (mut parts, _) = answer.into_parts();
    parts.status = said(error.status).0;
    parts.headers.remove(header::CONTENT_LENGTH);
    parts.headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    Response::from_parts(parts, Body::from(error_json(&error).compact()))
}

// ---------------------------------------------------------------------------------------------
// The prompt cache.
// ---------------------------------------------------------------------------------------------

/// How long a request asks for a part of its prompt to be kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Ttl {
    /// `"5m"`, and what a `cache_control` without a `ttl` means.
    FiveMinutes,
    /// `"1h"`.
    OneHour,
}

/// What the `cache_control` fields of a request say, all of them: read and checked, and gathered in one place.
///
/// Sparkplug's prefix cache needs none of it to work. Every request leaves the state of its prompt in its slot
/// unless it says otherwise (`x_cache`), and the next one goes on from the longest prefix that any slot has. So a
/// client that marks nothing still reads from the cache, and `cache_read_input_tokens` says so. The hints change
/// two things. What a prompt had beyond the cache is reported as written to it (`cache_creation_input_tokens`)
/// only for a request that asked for that; for any other it is `input_tokens`. And the state of the request is kept
/// in preference to that of others for as long as it asks ([`apply_cache_control_hints`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CacheControlHints {
    /// `cache_control` at the top of the request: all of the prompt is worth keeping, wherever it ends.
    pub automatic: Option<Ttl>,
    /// How many blocks, tools and system texts have a `cache_control` of their own. Where they stand in the prompt
    /// is not kept: the cache has no breakpoints, a slot holds the whole prompt.
    pub breakpoints: u32,
    /// The longest time that any of them asks for, the one at the top included.
    pub longest: Option<Ttl>,
}

impl CacheControlHints {
    /// Whether the request asks for anything to be kept.
    pub fn any(&self) -> bool {
        self.longest.is_some()
    }

    /// Reads the `cache_control` of `part`, if it has one: `{"type": "ephemeral"}`, with a `ttl` of `"5m"` or `"1h"`.
    fn note(&mut self, part: &Part) -> Result<(), ApiError> {
        let Some(control) = part.fields.get("cache_control") else { return Ok(()) };
        let at = if part.at.is_empty() { "cache_control".to_owned() } else { format!("{}.cache_control", part.at) };
        let invalid = |message: String| Err(ApiError::invalid_value("cache_control", message));
        if control.as_object().is_none() {
            return invalid(format!("`{at}` must be an object, not {}", article(control)));
        }
        if member(control, "type").and_then(Value::as_str) != Some("ephemeral") {
            return invalid(format!("`{at}.type` must be \"ephemeral\""));
        }
        let ttl = match member(control, "ttl").map(|ttl| ttl.as_str()) {
            None | Some(Some("5m")) => Ttl::FiveMinutes,
            Some(Some("1h")) => Ttl::OneHour,
            Some(_) => return invalid(format!("`{at}.ttl` must be \"5m\" or \"1h\"")),
        };
        match part.at.is_empty() {
            true => self.automatic = Some(ttl),
            false => self.breakpoints += 1,
        }
        self.longest = self.longest.max(Some(ttl));
        Ok(())
    }
}

/// The header by which Claude Code names the sub-agent that a request is from. Its gateway guide has it as "present
/// only on requests from an agent Claude Code spawned inside the session": the main conversation has none.
const AGENT_ID: &str = "x-claude-code-agent-id";

/// Who a request is from, as far as that decides what is worth keeping of it.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Caller<'a> {
    /// `metadata.user_id`.
    pub user_id: Option<&'a str>,
    /// It has the header [`AGENT_ID`].
    pub sub_agent: bool,
}

/// Apply the same retention hints to grammar lookup and the engine's request.
///
/// - [`CacheControlHints::longest`] is how long the state of the request is kept in preference to that of others,
///   once it has ended. The pool cuts it to `--cache-retention-max`. The priority stays the normal one, and a
///   request that marks nothing asks for nothing.
/// - `metadata.user_id` is the group whose requests share one allowance. By itself it asks for nothing.
/// - The marks of a sub-agent keep nothing. Claude Code marks every request alike, and if all of them counted, the
///   conversation that waits for its sub-agents would be the first to go again, as the one used longest ago. The
///   state of a sub-agent goes by its last use, like that of a request without marks, which is also what lets one
///   that waits for a tool of its own outlive those that have ended.
///
/// What the request says in the server's own fields (`x_cache_ttl_s`, `prompt_cache_key` and the others) is more
/// exact and stays. Its `x_cache` still decides whether anything is stored at all.
pub(crate) fn apply_cache_control_hints(hints: &CacheControlHints, caller: Caller<'_>, kept: &mut CacheRetention) {
    kept.key = kept.key.or_else(|| caller.user_id.map(|id| CacheKey::of(id.as_bytes())));
    let asked = hints.longest.filter(|_| !caller.sub_agent).map(|ttl| match ttl {
        Ttl::FiveMinutes => Duration::from_secs(300),
        Ttl::OneHour => Duration::from_secs(3_600),
    });
    kept.ttl = kept.ttl.or(asked);
}

// ---------------------------------------------------------------------------------------------
// The conversation: content blocks in, the messages of a chat out.
// ---------------------------------------------------------------------------------------------

/// A text as a part of the content of a chat message.
fn text_part(text: String) -> Value {
    object([("type", string("text")), ("text", Value::Str(text))])
}

/// The picture of an `image` block as a part of the content of a chat message. Its `media_type` is not looked at: the
/// file says what it is.
fn picture_part(block: &mut Part) -> Result<Value, ApiError> {
    let source = block.fields.take("source").ok_or_else(|| block.wrong("source", "is required"))?;
    let mut source = Part::of(format!("{}.source", block.at), source)?;
    match source.kind()?.as_str() {
        "base64" => Ok(object([("type", string("image")), ("image", Value::Str(source.text("data")?))])),
        kind => {
            let message = format!("`{}` is of type {kind:?}: a picture has to come with the request, in base64; this server fetches nothing", source.at);
            Err(ApiError::unsupported_content(field_of(&source.at), message))
        }
    }
}

/// A member of an object, unless it is `null`.
fn member<'a>(of: &'a Value, name: &str) -> Option<&'a Value> {
    of.get(name).filter(|value| !value.is_null())
}

/// The field of the request that a place is in: `messages` for `messages[2].content[0]`.
fn field_of(at: &str) -> &str {
    at.split(['[', '.']).next().unwrap_or(at)
}

/// An object of the request, and where it stands: `messages[2].content[0]`. Nowhere: the request itself.
struct Part {
    at: String,
    fields: Fields,
}

impl Part {
    fn of(at: String, value: Value) -> Result<Part, ApiError> {
        match value {
            Value::Object(members) => Ok(Part { at, fields: Fields::of(members) }),
            other => Err(ApiError::invalid_value(field_of(&at), format!("`{at}` must be an object, not {}", article(&other)))),
        }
    }

    /// An error about a member of it.
    fn wrong(&self, name: &str, what: impl std::fmt::Display) -> ApiError {
        ApiError::invalid_value(field_of(&self.at), format!("`{}.{name}` {what}", self.at))
    }

    fn string(&self, name: &str) -> Result<Option<&str>, ApiError> {
        match self.fields.get(name) {
            None => Ok(None),
            Some(Value::Str(text)) => Ok(Some(text)),
            Some(other) => Err(self.wrong(name, format!("must be a string, not {}", article(other)))),
        }
    }

    /// A text it cannot be without, moved out: a conversation is not copied.
    fn text(&mut self, name: &str) -> Result<String, ApiError> {
        match self.fields.take(name) {
            Some(Value::Str(text)) => Ok(text),
            Some(other) => Err(self.wrong(name, format!("must be a string, not {}", article(&other)))),
            None => Err(self.wrong(name, "is required")),
        }
    }

    fn boolean(&self, name: &str) -> Result<Option<bool>, ApiError> {
        match self.fields.get(name) {
            None => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(other) => Err(self.wrong(name, format!("must be a boolean, not {}", article(other)))),
        }
    }

    /// Its `type`.
    fn kind(&self) -> Result<String, ApiError> {
        self.string("type")?.map(str::to_owned).ok_or_else(|| self.wrong("type", "is required"))
    }

    /// The text of a `text` block. One with citations is refused: nothing here could keep them with what they
    /// are about.
    fn text_block(&mut self) -> Result<String, ApiError> {
        match self.fields.get("citations") {
            None => {}
            Some(Value::Array(none)) if none.is_empty() => {}
            Some(_) => {
                let message = format!("`{}.citations`: citations are not supported; send the text without them", self.at);
                return Err(ApiError::unsupported_content(field_of(&self.at), message));
            }
        }
        self.text("text")
    }

    /// The refusal of a block that the `role` cannot have here, or that nobody can.
    fn unserved(&self, kind: &str, role: &str) -> ApiError {
        let refused = |why: &str| ApiError::unsupported_content(field_of(&self.at), format!("`{}` is of type {kind:?}: {why}", self.at));
        match kind {
            "document" | "container_upload" => refused("the model is served for text only"),
            kind if is_media(kind) => refused("the model is served for text only"),
            "redacted_thinking" => refused("reasoning that only its author can read is nothing this model can go on from; leave the block out"),
            "server_tool_use" | "mcp_tool_use" | "mcp_tool_result" | "search_result" | "tool_reference" => {
                refused("it belongs to a tool that Anthropic's servers run, and this server runs no tools")
            }
            kind if kind != "tool_result" && kind.ends_with("_tool_result") => {
                refused("it belongs to a tool that Anthropic's servers run, and this server runs no tools")
            }
            "text" | "thinking" | "tool_use" | "tool_result" => {
                ApiError::invalid_value(field_of(&self.at), format!("`{}` is of type {kind:?}, which {role} cannot have", self.at))
            }
            _ => ApiError::invalid_value(field_of(&self.at), format!("`{}` is of type {kind:?}, which is no content block that this server knows", self.at)),
        }
    }
}

/// What the assistant did in one go: it thought, it spoke, it called tools. Here that is a block for each, in a
/// chat one message.
#[derive(Default)]
struct Said {
    reasoning: String,
    texts: Vec<Value>,
    calls: Vec<Value>,
}

/// Pi includes this deferred tool even before the first change. It never names a callable function.
const PLACEHOLDER: &str = "__pi_deferred_placeholder__";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Definition {
    Header,
    Deferred,
    Result,
    Addition,
}

/// The definition stays where the client introduced it, even after the name leaves the active set.
#[derive(Clone, Copy)]
struct ToolState {
    definition: Definition,
    removed: bool,
}

/// A tool of the request, as a chat has it.
struct Declared {
    name: String,
    tool: Value,
    state: ToolState,
}

impl Declared {
    /// Its definition as Mistral's template writes those at the top of the prompt.
    fn definition(&self) -> String {
        let function = self.tool.get("function");
        let member = |name: &str| function.and_then(|function| function.get(name)).cloned();
        let description = member("description").unwrap_or_else(|| string(""));
        let parameters = member("parameters").unwrap_or(Value::Object(vec![]));
        let function = object([("name", string(&self.name)), ("description", description), ("parameters", parameters)]);
        pyjson::dumps(&object([("type", string("function")), ("function", function)]))
    }
}

struct ReplayedCall {
    /// The declaration index at call time. A later addition with the same name has a different index.
    revision: Option<usize>,
    returned: bool,
}

#[derive(Default)]
struct ToolChanges {
    /// Current declarations, including unloaded deferred tools. The Pi placeholder is never entered.
    by_name: HashMap<String, usize>,
    calls: HashMap<String, ReplayedCall>,
    pending: usize,
}

/// The messages of a chat that `system` and `messages` are, and what their blocks say about the cache.
#[derive(Default)]
struct History {
    done: Vec<Value>,
    cache: CacheControlHints,
    tools: Vec<Declared>,
    changes: Option<ToolChanges>,
    /// The model is served with its image encoder.
    pictures: bool,
    /// The `id` of each `tool_use`, and which of the messages it is in.
    asked: Vec<(String, usize)>,
}

impl History {
    /// Refuses a conversation in which a `tool_use` has no `tool_result`, as Anthropic does and in the words of its error:
    /// Claude Code tells its user what to do about this one. A `tool_use` at the very end has an error of its own.
    fn answered(&self) -> Result<(), ApiError> {
        let missing = unanswered(&self.done);
        let last = self.done.last().and_then(|message| message.get("role")?.as_str());
        let Some(first) = missing.first().filter(|_| last != Some("assistant")) else { return Ok(()) };
        let i = self.asked.iter().rev().find(|(id, _)| id == first).map_or(0, |(_, i)| *i);
        let rule = "Each `tool_use` block must have a corresponding `tool_result` block in the next message.";
        let message = format!("`messages[{i}]`: `tool_use` ids were found without `tool_result` blocks immediately after: {}. {rule}", missing.join(", "));
        Err(ApiError::invalid_value("messages", message))
    }

    fn push(&mut self, role: &str, content: Value) {
        self.done.push(object([("role", string(role)), ("content", content)]));
    }

    /// `system`: a text, or blocks of text, which follow one another as the parts of a chat message do.
    fn system(&mut self, system: Value) -> Result<(), ApiError> {
        let content = match system {
            Value::Str(text) if text.is_empty() => return Ok(()),
            text @ Value::Str(_) => text,
            Value::Array(blocks) if blocks.is_empty() => return Ok(()),
            Value::Array(blocks) => Value::Array(self.parts("system", blocks, false, "the system prompt is text")?),
            other => return Err(ApiError::invalid_value("system", format!("`system` must be a string or an array of text blocks, not {}", article(&other)))),
        };
        self.push("system", content);
        Ok(())
    }

    /// Blocks that all have to be texts, or `pictures`: those of `system`, and of what a tool gave back.
    fn parts(&mut self, at: &str, blocks: Vec<Value>, pictures: bool, only: &str) -> Result<Vec<Value>, ApiError> {
        let mut parts = Vec::with_capacity(blocks.len());
        for (j, block) in blocks.into_iter().enumerate() {
            let mut part = Part::of(format!("{at}[{j}]"), block)?;
            self.cache.note(&part)?;
            match part.kind()?.as_str() {
                "text" => parts.push(text_part(part.text_block()?)),
                "image" if pictures => parts.push(picture_part(&mut part)?),
                kind if is_media(kind) || kind == "document" => return Err(part.unserved(kind, "")),
                kind => return Err(ApiError::invalid_value(field_of(at), format!("`{}` is of type {kind:?}: {only}", part.at))),
            }
        }
        Ok(parts)
    }

    /// The blocks of a result with the definition of a tool in the place of each `tool_reference` to it. That is how a
    /// client with a tool that searches for tools gives the model those it has found, and why the top of the prompt,
    /// with all that the cache has of it, stays as it was.
    fn looked_up(&mut self, at: &str, mut blocks: Vec<Value>, loaded: &mut Vec<usize>) -> Result<Vec<Value>, ApiError> {
        let count = blocks.len();
        for (j, block) in blocks.iter_mut().enumerate() {
            if block.get("type").and_then(Value::as_str) != Some("tool_reference") {
                continue;
            }
            let mut part = Part::of(format!("{at}[{j}]"), std::mem::replace(block, Value::Null))?;
            self.cache.note(&part)?;
            let name = part.text("tool_name")?;
            // In the words of Anthropic's error, which a client may know.
            let missing = || ApiError::invalid_value("messages", format!("`{}`: Tool reference '{name}' not found in available tools", part.at));
            let index = match &self.changes {
                Some(changes) => changes.by_name.get(&name).copied(),
                None => self.tools.iter().position(|tool| tool.name == name),
            }
            .ok_or_else(missing)?;
            let tool = &self.tools[index];
            if tool.state.definition == Definition::Deferred {
                loaded.push(index);
            }
            *block = text_part(tool.definition() + if j + 1 < count { "\n" } else { "" });
        }
        Ok(blocks)
    }

    /// What a tool gave back: one text, or texts and pictures in their order. A result that is an error says so: a chat
    /// has no other place for that.
    fn result(&mut self, part: &mut Part, id: &str) -> Result<Value, ApiError> {
        let failed = part.boolean("is_error")?.unwrap_or(false);
        if let Some(changes) = &self.changes {
            let call = changes.calls.get(id).ok_or_else(|| part.wrong("tool_use_id", "does not match a pending tool call"))?;
            if call.returned {
                return Err(part.wrong("tool_use_id", "duplicates a result already returned"));
            }
            let last = self.done.last().and_then(|message| message.get("role")?.as_str());
            if !matches!(last, Some("assistant" | "tool")) {
                return Err(part.wrong("tool_use_id", "must follow the assistant call and its other results"));
            }
            if !failed && call.revision.is_none() {
                return Err(part.wrong("tool_use_id", "cannot report success for a tool that was inactive when called"));
            }
            let has_reference = || {
                part.fields
                    .get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|blocks| blocks.iter().any(|block| block.get("type").and_then(Value::as_str) == Some("tool_reference")))
            };
            if failed && has_reference() {
                return Err(part.wrong("content", "a failed tool result cannot contain a tool_reference"));
            }
        }
        let content = self.result_content(part, failed)?;
        if let Some(changes) = &mut self.changes {
            changes.calls.get_mut(id).expect("a validated pending call").returned = true;
            changes.pending -= 1;
        }
        Ok(content)
    }

    fn result_content(&mut self, part: &mut Part, failed: bool) -> Result<Value, ApiError> {
        let mut parts = match part.fields.take("content") {
            None => vec![],
            Some(text @ Value::Str(_)) if !failed => return Ok(text),
            Some(Value::Str(text)) => vec![text_part(text)],
            Some(Value::Array(blocks)) => {
                let at = format!("{}.content", part.at);
                let mut loaded = vec![];
                let blocks = self.looked_up(&at, blocks, &mut loaded)?;
                let parts = self.parts(&at, blocks, self.pictures, "the result of a tool is text")?;
                for index in loaded {
                    self.tools[index].state.definition = Definition::Result;
                }
                parts
            }
            Some(other) => return Err(part.wrong("content", format!("must be a string or an array of text blocks, not {}", article(&other)))),
        };
        let mut text: String = parts.iter().filter_map(|part| part.get("text")?.as_str()).collect();
        if failed && !text.trim_start().starts_with("Error") {
            let says = if text.is_empty() { "Error" } else { "Error: " };
            text.insert_str(0, says);
            parts.insert(0, text_part(says.to_owned()));
        }
        Ok(if parts.iter().any(|part| part.get("text").is_none()) { Value::Array(parts) } else { Value::Str(text) })
    }

    /// A message of the user: the results of the tools that the assistant called, and what the user says.
    fn user(&mut self, at: &str, content: Value) -> Result<(), ApiError> {
        let blocks = match content {
            text @ Value::Str(_) => {
                self.push("user", text);
                return Ok(());
            }
            Value::Array(blocks) if !blocks.is_empty() => blocks,
            Value::Array(_) => return Err(ApiError::invalid_value("messages", format!("`{at}` must not be empty"))),
            other => {
                return Err(ApiError::invalid_value("messages", format!("`{at}` must be a string or an array of content blocks, not {}", article(&other))))
            }
        };
        let mut texts = vec![];
        for (j, block) in blocks.into_iter().enumerate() {
            let mut part = Part::of(format!("{at}[{j}]"), block)?;
            self.cache.note(&part)?;
            match part.kind()?.as_str() {
                "text" => texts.push(text_part(part.text_block()?)),
                "image" if self.pictures => texts.push(picture_part(&mut part)?),
                // As at Anthropic. In a chat they are messages of their own, right behind the calls.
                "tool_result" if !texts.is_empty() => {
                    let message = format!("`{}` comes after a text: the results of tools are the first blocks of a message", part.at);
                    return Err(ApiError::invalid_value("messages", message));
                }
                "tool_result" => {
                    let id = part.text("tool_use_id")?;
                    let content = self.result(&mut part, &id)?;
                    self.done.push(object([("role", string("tool")), ("tool_call_id", Value::Str(id)), ("content", content)]));
                }
                kind => return Err(part.unserved(kind, "the user")),
            }
        }
        if !texts.is_empty() {
            self.push("user", Value::Array(texts));
        }
        Ok(())
    }

    /// A change in a system message after the complete preceding batch of results.
    fn change(&mut self, block: &mut Part, kind: &str) -> Result<String, ApiError> {
        let changes = self.changes.as_mut().expect("tool changes are enabled");
        if changes.pending != 0 {
            return Err(block.wrong("type", "cannot change tools while calls await results"));
        }
        if self.tools.is_empty() {
            return Err(block.wrong("type", "tool changes require an initial active tool"));
        }
        let value = block.fields.take("tool").ok_or_else(|| block.wrong("tool", "is required"))?;
        let mut target = Part::of(format!("{}.tool", block.at), value)?;
        match (kind, target.kind()?.as_str()) {
            ("tool_addition", "tool_definition") if target.fields.get("name").is_none() => {
                let definition = target.fields.take("definition").ok_or_else(|| target.wrong("definition", "is required"))?;
                let mut new = tool(format!("{}.definition", target.at), definition, &mut self.cache)?;
                if new.state.definition == Definition::Deferred || new.name == PLACEHOLDER {
                    return Err(target.wrong("definition", "must be an available client tool"));
                }
                if changes.by_name.contains_key(&new.name) {
                    return Err(target.wrong("definition", format!("duplicates the tool {:?}", new.name)));
                }
                changes.by_name.insert(new.name.clone(), self.tools.len());
                let text = format!("Tool added: {}", new.definition());
                new.state.definition = Definition::Addition;
                self.tools.push(new);
                Ok(text)
            }
            ("tool_removal", "tool_reference") if target.fields.get("definition").is_none() => {
                let name = target.text("name")?;
                let missing = || target.wrong("name", format!("does not name an active tool: {name:?}"));
                let index = *changes.by_name.get(&name).ok_or_else(&missing)?;
                let state = &mut self.tools[index].state;
                if state.definition == Definition::Deferred {
                    return Err(missing());
                }
                changes.by_name.remove(&name);
                state.removed = true;
                Ok(format!("Tool removed: {name}"))
            }
            _ => Err(block.wrong("tool", "must add a tool_definition by value or remove a tool_reference by name")),
        }
    }

    fn instruction_blocks(&mut self, at: &str, blocks: Vec<Value>) -> Result<String, ApiError> {
        let mut text = String::new();
        let mut after_change = false;
        for (i, value) in blocks.into_iter().enumerate() {
            let mut block = Part::of(format!("{at}[{i}]"), value)?;
            self.cache.note(&block)?;
            let kind = block.kind()?;
            let change = matches!(kind.as_str(), "tool_addition" | "tool_removal");
            let part = match kind.as_str() {
                "text" => block.text_block()?,
                _ if change => self.change(&mut block, &kind)?,
                _ => return Err(block.unserved(&kind, "a system message")),
            };
            if (change || after_change) && !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&part);
            after_change = change;
        }
        Ok(text)
    }

    /// An instruction in the middle of the conversation, a `system` message among the others: Claude Code sends its
    /// environment that way, and what changes on the way. A model with a chat format of its own is told as it is.
    /// Mistral's has no system message behind the results of tools, so there it is a text of the user's side, in the
    /// marks that Claude Code itself puts around such a text.
    fn instruction(&mut self, at: &str, content: Value, native: bool) -> Result<(), ApiError> {
        let text = match content {
            Value::Str(text) => text,
            Value::Array(blocks) if self.changes.is_some() => self.instruction_blocks(at, blocks)?,
            Value::Array(blocks) => {
                let texts = self.parts(at, blocks, false, "an instruction is text")?;
                texts.iter().filter_map(|part| part.get("text")?.as_str()).collect()
            }
            other => return Err(ApiError::invalid_value("messages", format!("`{at}` must be a string or an array of text blocks, not {}", article(&other)))),
        };
        match native {
            _ if text.is_empty() => {}
            true => self.push("system", Value::Str(text)),
            false => self.push("user", Value::Str(format!("<system-reminder>\n{text}\n</system-reminder>"))),
        }
        Ok(())
    }

    /// A message of the assistant, as the server answered it. `last`: the answer is to be the rest of it.
    fn assistant(&mut self, at: &str, content: Value, last: bool) -> Result<(), ApiError> {
        let mut said = Said::default();
        let blocks = match content {
            Value::Str(text) => {
                said.texts.push(text_part(text));
                vec![]
            }
            Value::Array(blocks) => blocks,
            other => {
                return Err(ApiError::invalid_value("messages", format!("`{at}` must be a string or an array of content blocks, not {}", article(&other))))
            }
        };
        for (j, block) in blocks.into_iter().enumerate() {
            let mut part = Part::of(format!("{at}[{j}]"), block)?;
            self.cache.note(&part)?;
            match part.kind()?.as_str() {
                "thinking" => {
                    part.string("signature")?;
                    let thought = part.text("thinking")?;
                    // One that says nothing: its author kept the text, or there was none.
                    if thought.is_empty() {
                        continue;
                    }
                    // Whatever it has said and called, it did before it thought again.
                    if !said.texts.is_empty() || !said.calls.is_empty() {
                        self.say(std::mem::take(&mut said), false);
                    }
                    if said.reasoning.is_empty() {
                        said.reasoning = thought;
                    } else {
                        said.reasoning.reserve(2 + thought.len());
                        said.reasoning.push_str("\n\n");
                        said.reasoning.push_str(&thought);
                    }
                }
                "text" => said.texts.push(text_part(part.text_block()?)),
                "tool_use" => {
                    let (id, name) = (part.text("id")?, part.text("name")?);
                    let arguments = match part.fields.take("input") {
                        Some(input @ Value::Object(_)) => pyjson::dumps(&input),
                        Some(other) => return Err(part.wrong("input", format!("must be an object, not {}", article(&other)))),
                        None => return Err(part.wrong("input", "is required")),
                    };
                    if let Some(changes) = &mut self.changes {
                        if id.is_empty() || id == "null" {
                            return Err(part.wrong("id", "must be a nonempty tool call ID other than null"));
                        }
                        let revision = changes.by_name.get(&name).copied().filter(|&i| self.tools[i].state.definition != Definition::Deferred);
                        match changes.calls.entry(id.clone()) {
                            Entry::Vacant(slot) => slot.insert(ReplayedCall { revision, returned: false }),
                            Entry::Occupied(_) => return Err(part.wrong("id", "duplicates a tool call ID")),
                        };
                        changes.pending += 1;
                    }
                    let function = object([("name", Value::Str(name)), ("arguments", Value::Str(arguments))]);
                    said.calls.push(object([("id", Value::Str(id)), ("type", string("function")), ("function", function)]));
                }
                kind => return Err(part.unserved(kind, "the assistant")),
            }
        }
        if last && !said.calls.is_empty() {
            let message = format!("`{at}` ends the conversation with a `tool_use`: what the model answers is its `tool_result`");
            return Err(ApiError::invalid_value("messages", message));
        }
        self.say(said, last);
        Ok(())
    }

    /// Makes what the assistant did a message. `goes_on`: the answer is to be the rest of it.
    fn say(&mut self, said: Said, goes_on: bool) {
        let Said { reasoning, texts, calls } = said;
        let mut message = vec![("role", string("assistant"))];
        if !reasoning.is_empty() {
            message.push(("reasoning_content", Value::Str(reasoning)));
        }
        match texts.is_empty() {
            false => message.push(("content", Value::Array(texts))),
            // A turn in which it said nothing is one all the same.
            true if calls.is_empty() && message.len() == 1 => message.push(("content", string(""))),
            true => {}
        }
        if !calls.is_empty() {
            message.push(("tool_calls", Value::Array(calls)));
        }
        if goes_on {
            message.push(("prefix", Value::Bool(true)));
        }
        self.done.push(Value::Object(message.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()));
    }

    /// `native`: the model has a chat format of its own, in which no message is continued.
    fn message(&mut self, i: usize, message: Value, last: bool, native: bool) -> Result<(), ApiError> {
        let mut part = Part::of(format!("messages[{i}]"), message)?;
        let role = part.string("role")?.map(str::to_owned);
        let content = part.fields.take("content").ok_or_else(|| part.wrong("content", "is required"))?;
        let at = format!("{}.content", part.at);
        match role.as_deref() {
            Some("user") => self.user(&at, content),
            Some("assistant") if last && native => {
                let message =
                    "the conversation ends with a message of the assistant, and the chat format of this model has no message that the model continues";
                Err(ApiError::unsupported_parameter("messages", message))
            }
            Some("assistant") => {
                let previous = self.done.last().and_then(|message| message.get("role")?.as_str());
                if self.changes.as_ref().is_some_and(|changes| changes.pending != 0) && previous != Some("assistant") {
                    return Err(part.wrong("role", "cannot start another assistant turn while calls await results"));
                }
                let before = self.done.len();
                self.assistant(&at, content, last)?;
                let calls = self.done[before..].iter().filter_map(|said| said.get("tool_calls")?.as_array()).flatten();
                self.asked.extend(calls.filter_map(|call| Some((call.get("id")?.as_str()?.to_owned(), i))));
                Ok(())
            }
            Some("system") if i > 0 => self.instruction(&at, content, native),
            Some("system") => Err(part.wrong("role", "is \"system\": what a conversation begins with is the `system` of the request")),
            _ => Err(part.wrong("role", "must be \"user\" or \"assistant\"")),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The rest of the request.
// ---------------------------------------------------------------------------------------------

/// A tool of the client, as a chat has it. One that Anthropic defines, or runs, is refused by its type.
fn tool(at: String, tool: Value, cache: &mut CacheControlHints) -> Result<Declared, ApiError> {
    let mut part = Part::of(at, tool)?;
    match part.string("type")? {
        None | Some("custom") => {}
        Some(kind) => {
            let message = format!(
                "`{}` is of type {kind:?}: the server runs no tools itself and has none that Anthropic defines; a tool of the client has a `name` and an `input_schema`",
                part.at
            );
            return Err(ApiError::unsupported_parameter(field_of(&part.at), message));
        }
    }
    cache.note(&part)?;
    let name = part.text("name")?;
    if name.trim().is_empty() {
        return Err(part.wrong("name", "must not be empty"));
    }
    let deferred = part.boolean("defer_loading")?.unwrap_or(false);
    let mut function = vec![("name".to_owned(), string(&name))];
    part.string("description")?;
    function.extend(part.fields.take("description").map(|description| ("description".to_owned(), description)));
    match part.fields.take("input_schema") {
        Some(schema @ Value::Object(_)) => function.push(("parameters".to_owned(), schema)),
        Some(other) => return Err(part.wrong("input_schema", format!("must be an object, not {}", article(&other)))),
        None => return Err(part.wrong("input_schema", "is required")),
    }
    function.extend(part.boolean("strict")?.map(|strict| ("strict".to_owned(), Value::Bool(strict))));
    let definition = if deferred { Definition::Deferred } else { Definition::Header };
    let state = ToolState { definition, removed: false };
    Ok(Declared { name, tool: object([("type", string("function")), ("function", Value::Object(function))]), state })
}

/// `tools`, all of them. One at least is there from the beginning, as at Anthropic: the one that finds the others.
fn tools(body: &mut Fields, history: &mut History) -> Result<Option<Vec<Declared>>, ApiError> {
    let list = match body.take("tools") {
        None => return Ok(None),
        Some(Value::Array(list)) => list,
        Some(other) => return Err(ApiError::invalid_value("tools", format!("`tools` must be an array, not {}", article(&other)))),
    };
    let tools = list.into_iter().enumerate().map(|(i, t)| tool(format!("tools[{i}]"), t, &mut history.cache)).collect::<Result<Vec<_>, _>>()?;
    let mut known = HashMap::new();
    for (i, tool) in tools.iter().enumerate() {
        if let Some(other) = known.insert(tool.name.as_str(), i) {
            let message =
                format!("`tools[{other}]` and `tools[{i}]` are both called {:?}: tool names must be unique, or a call would not say which it is of", tool.name);
            return Err(ApiError::invalid_value("tools", message));
        }
    }
    if let Some(changes) = &mut history.changes {
        if let Some(i) = known.remove(PLACEHOLDER) {
            if tools[i].state.definition != Definition::Deferred {
                return Err(ApiError::invalid_value("tools", "the Pi placeholder must be deferred"));
            }
            if known.is_empty() {
                return Err(ApiError::invalid_value("tools", "the Pi placeholder needs an initial active tool"));
            }
        }
        changes.by_name = known.into_iter().map(|(name, i)| (name.to_owned(), i)).collect();
    }
    if !tools.is_empty() && tools.iter().all(|tool| tool.state.definition == Definition::Deferred) {
        return Err(ApiError::invalid_value("tools", "at least one tool must have defer_loading=false: all tools cannot be deferred"));
    }
    Ok(Some(tools))
}

/// `tool_choice` as a chat has it, and whether the answer may have several calls.
fn tool_choice(body: &mut Fields) -> Result<(Option<Value>, bool), ApiError> {
    let Some(choice) = body.take("tool_choice") else { return Ok((None, true)) };
    let mut part = Part::of("tool_choice".to_owned(), choice)?;
    let parallel = !part.boolean("disable_parallel_tool_use")?.unwrap_or(false);
    let of_a_chat = match part.kind()?.as_str() {
        "auto" => string("auto"),
        "any" => string("required"),
        "none" => string("none"),
        "tool" => object([("type", string("function")), ("function", object([("name", Value::Str(part.text("name")?))]))]),
        _ => return Err(part.wrong("type", "must be \"auto\", \"any\", \"tool\" or \"none\"")),
    };
    Ok((Some(of_a_chat), parallel))
}

/// A field that is an object, if the request has it.
fn section(body: &Fields, name: &str) -> Result<Option<Part>, ApiError> {
    body.get(name).map(|value| Part::of(name.to_owned(), value.clone())).transpose()
}

/// How much a request wants the model to think, in the words of this API. Not at all is the least.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Effort {
    Off,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl Effort {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    /// The nearest `reasoning_effort` that the model's chat format has: each of them knows others.
    fn of_a_chat(self, grammar: Option<Grammar>) -> &'static str {
        match (grammar, self) {
            // It always thinks: the least it can.
            (Some(Grammar::MuseGlimmer), Effort::Off) => "low",
            (_, Effort::Off) => "none",
            (_, Effort::Low) => "low",
            (Some(Grammar::MuseGlimmer), Effort::Medium) => "medium",
            (_, Effort::Medium) => "low",
            (_, Effort::High) => "high",
            (None, Effort::XHigh | Effort::Max) => "max",
            (Some(_), Effort::XHigh | Effort::Max) => "xhigh",
        }
    }
}

/// A user message consisting entirely of tool results continues the previous turn.
fn fresh_input(message: &Value) -> bool {
    if message.get("role").and_then(Value::as_str) != Some("user") {
        return false;
    }
    match message.get("content") {
        Some(Value::Str(text)) => !text.is_empty(),
        Some(Value::Array(blocks)) => blocks.iter().any(|block| block.get("type").and_then(Value::as_str) != Some("tool_result")),
        _ => false,
    }
}

/// A change directly after fresh input applies to that turn. Else it waits for the next fresh input.
/// Thus only changes up to and including the position just after the last such input can affect this reply.
fn active_effort(messages: &mut Vec<Value>) -> Result<Option<Effort>, ApiError> {
    let through = messages.iter().rposition(fresh_input).map_or(0, |i| i + 1);
    let mut active = None;
    let mut end = 0;
    for (i, message) in messages.iter().enumerate() {
        let Some(config) = member(message, "output_config") else {
            end = i + 1;
            continue;
        };
        let invalid = || ApiError::invalid_value("messages", format!("`messages[{i}].output_config` requires an empty system message with only an effort"));
        if i == 0
            || message.get("role").and_then(Value::as_str) != Some("system")
            || !matches!(message.get("content"), Some(Value::Array(blocks)) if blocks.is_empty())
            || !matches!(config.as_object(), Some([_]))
        {
            return Err(invalid());
        }
        let level = config.get("effort").and_then(Value::as_str).and_then(Effort::parse).ok_or_else(invalid)?;
        if i <= through {
            active = Some(level);
        }
    }
    // A trailing marker must not turn an assistant prefix into a completed answer.
    messages.truncate(end);
    Ok(active)
}

/// How much to think: `thinking` and `output_config.effort`. `None`: the server's default
/// (`--default-reasoning-effort`), or that of the model's own chat format.
///
/// - no `thinking`, or `disabled`: not at all. A request that does not ask for thinking gets no thinking blocks, as
///   at Anthropic, whatever the server's default is;
/// - `adaptive`: the effort that `output_config.effort` names, else the default;
/// - `enabled`: the same, and without an effort one by the budget. The model has efforts and no budget of tokens to
///   think with: below 4,096 tokens it is `low`, below 32,768 `high`, from there `max`.
///
/// `budget` is `max_tokens`, where the request has one: a budget to think with is smaller.
fn effort(body: &Fields, config: Option<&Part>, budget: Option<u32>) -> Result<Option<Effort>, ApiError> {
    let asked = match config {
        None => None,
        Some(config) => match config.string("effort")? {
            None => None,
            Some(name) => Some(Effort::parse(name).ok_or_else(|| config.wrong("effort", r#"must be "low", "medium", "high", "xhigh" or "max""#))?),
        },
    };
    let Some(thinking) = section(body, "thinking")? else { return Ok(Some(Effort::Off)) };
    match thinking.kind()?.as_str() {
        "disabled" => Ok(Some(Effort::Off)),
        "adaptive" => Ok(asked),
        "enabled" => {
            let tokens = match thinking.fields.int("budget_tokens") {
                Ok(Some(tokens)) => tokens,
                Ok(None) => return Err(thinking.wrong("budget_tokens", "is required with the type \"enabled\"")),
                Err(_) => return Err(thinking.wrong("budget_tokens", "must be an integer")),
            };
            if tokens < 1024 {
                return Err(thinking.wrong("budget_tokens", "must be at least 1024"));
            }
            if budget.is_some_and(|budget| tokens >= i128::from(budget)) {
                return Err(thinking.wrong("budget_tokens", "must be less than `max_tokens`"));
            }
            Ok(Some(asked.unwrap_or(match tokens {
                ..4_096 => Effort::Low,
                4_096..32_768 => Effort::High,
                _ => Effort::Max,
            })))
        }
        _ => Err(thinking.wrong("type", "must be \"enabled\", \"adaptive\" or \"disabled\"")),
    }
}

/// `output_config.format` as the `response_format` of a chat. This API has one form of it: a schema that the
/// answer, a text, conforms to.
fn format(config: Option<Part>) -> Result<Option<Value>, ApiError> {
    let Some(mut config) = config else { return Ok(None) };
    let Some(format) = config.fields.take("format") else { return Ok(None) };
    let mut format = Part::of("output_config.format".to_owned(), format)?;
    if format.kind()? != "json_schema" {
        return Err(format.wrong("type", "must be \"json_schema\""));
    }
    let schema = format.fields.take("schema").ok_or_else(|| format.wrong("schema", "is required"))?;
    let held = object([("name", string("output")), ("schema", schema), ("strict", Value::Bool(true))]);
    Ok(Some(object([("type", string("json_schema")), ("json_schema", held)])))
}

/// Read the effort and move the schema into the chat without copying the configuration.
fn output_config(body: &mut Fields, budget: Option<u32>) -> Result<(Option<Effort>, Option<Value>), ApiError> {
    let config = body.take("output_config").map(|value| Part::of("output_config".to_owned(), value)).transpose()?;
    Ok((effort(body, config.as_ref(), budget)?, format(config)?))
}

/// The most `stop_sequences` of a request: every one of them is looked for at every token.
const MAX_STOP_SEQUENCES: usize = 1_024;

/// `stop_sequences`: none of them empty.
fn stop_sequences(body: &Fields) -> Result<Vec<String>, ApiError> {
    let invalid = || ApiError::invalid_value("stop_sequences", "`stop_sequences` must be an array of strings, none of them empty");
    match body.get("stop_sequences") {
        None => Ok(vec![]),
        Some(Value::Array(list)) if list.len() > MAX_STOP_SEQUENCES => {
            let message = format!("`stop_sequences` must have at most {MAX_STOP_SEQUENCES} strings, not {}", list.len());
            Err(ApiError::invalid_value("stop_sequences", message))
        }
        Some(Value::Array(list)) => list.iter().map(|stop| stop.as_str().filter(|stop| !stop.is_empty()).map(str::to_owned).ok_or_else(invalid)).collect(),
        Some(_) => Err(invalid()),
    }
}

/// `metadata`: an object, whose `user_id` is a string. Returns that: whose state it is in the prefix cache.
fn metadata(body: &Fields) -> Result<Option<String>, ApiError> {
    let Some(metadata) = section(body, "metadata")? else { return Ok(None) };
    Ok(metadata.string("user_id")?.map(str::to_owned))
}

/// Refuses what would need a server that is not this one, and the name another API has for a field of this one.
fn served(body: &Fields) -> Result<(), ApiError> {
    for (field, why) in [
        ("stop", "this endpoint has `stop_sequences`"),
        ("mcp_servers", "the server connects to no MCP servers; their tools can be tools of the client"),
        ("container", "the server runs no code and has no containers"),
        ("thread", "conversations are not kept; send all of it as `messages`"),
    ] {
        if body.get(field).is_some_and(|value| value.as_array().is_none_or(|list| !list.is_empty())) {
            return Err(ApiError::unsupported_parameter(field, format!("`{field}` is not supported: {why}")));
        }
    }
    Ok(())
}

/// An error about the chat a request was turned into, in the words of the request.
fn renamed(mut e: ApiError) -> ApiError {
    for (of_the_chat, own) in [
        ("`tool_choice: \"required\"`", "a `tool_choice` of type \"any\""),
        ("`reasoning_effort`", "`thinking`"),
        ("`response_format`", "`output_config.format`"),
        ("`stop`", "`stop_sequences`"),
        // As Anthropic says it: Claude Code knows both, and tells its user what to do.
        (
            "Unexpected tool call id in tool results",
            "unexpected `tool_use_id` found in `tool_result` blocks: each `tool_result` block must have a corresponding `tool_use` block in the previous message",
        ),
        ("Duplicate tool call id in assistant message", "`tool_use` ids must be unique"),
    ] {
        e.message = e.message.replace(of_the_chat, own);
    }
    // The members of a format, which have no object of their own here.
    e.message = e.message.replace("response_format.json_schema", "output_config.format");
    e
}

/// The conversation of a request as the fields of a chat.
struct Chat {
    fields: Fields,
    /// Whether the answer may have several calls.
    parallel: bool,
    cache: CacheControlHints,
    /// In declaration order, so a later addition can reuse a withdrawn name.
    tools: Vec<ToolState>,
}

impl Chat {
    /// Validate and render every declaration in its original place. Only active tools reach the answer grammar.
    fn render(&mut self, s: &AppState, limits: &Limits<'_>, context: u32) -> Result<(Conversation, Prompt), ApiError> {
        let mut conversation = conversation(&mut self.fields, limits).map_err(renamed)?;
        if let Conversation::Mistral { request, .. } = &mut conversation {
            let tools = request.tools.as_deref_mut().unwrap_or_default();
            for (tool, state) in tools.iter_mut().zip(&self.tools) {
                tool.deferred = state.definition != Definition::Header;
            }
            match &request.tool_choice {
                ToolChoice::Required if self.tools.iter().all(|state| state.removed) => {
                    return Err(ApiError::invalid_value("tool_choice", "a call needs an active tool"));
                }
                ToolChoice::Named(name) if !tools.iter().zip(&self.tools).any(|(tool, state)| &tool.name == name && !state.removed) => {
                    return Err(ApiError::invalid_value("tool_choice", format!("tool {name:?} was removed")));
                }
                // The template would hide the initial list but leave the additions visible.
                ToolChoice::None if self.tools.iter().any(|state| state.removed || state.definition == Definition::Addition) => {
                    return Err(ApiError::invalid_value("tool_choice", "cannot hide tools with mid-conversation changes"));
                }
                _ => {}
            }
        }
        let prompt = s.renderer().render(s.tokenizer().as_ref(), &mut conversation, context).map_err(renamed)?;
        if let Conversation::Mistral { request, .. } = &mut conversation {
            if self.tools.iter().any(|state| state.removed) {
                let tools = request.tools.take().into_iter().flatten().zip(&self.tools);
                request.tools = Some(tools.filter_map(|(tool, state)| (!state.removed).then_some(tool)).collect());
            }
        }
        Ok((conversation, prompt))
    }
}

/// Reads all of a request that decides its prompt. `budget` is its `max_tokens`, if it has to have one.
fn chat(body: &mut Fields, budget: Option<u32>, limits: &Limits<'_>, per_turn: bool, changes: bool) -> Result<Chat, ApiError> {
    let mut history = History { pictures: limits.pictures.is_some(), changes: changes.then(ToolChanges::default), ..History::default() };
    // The request's own, which is nowhere in it.
    let top = Part {
        at: String::new(),
        fields: Fields::of(body.get("cache_control").map(|control| ("cache_control".to_owned(), control.clone())).into_iter().collect()),
    };
    history.cache.note(&top)?;
    // Before the conversation, which can refer to them.
    let declared = tools(body, &mut history)?;
    let has_tools = declared.is_some();
    history.tools = declared.unwrap_or_default();
    if let Some(system) = body.take("system") {
        history.system(system)?;
    }
    let mut messages = match body.take("messages") {
        Some(Value::Array(list)) if !list.is_empty() => list,
        Some(Value::Array(_)) => return Err(ApiError::invalid_value("messages", "`messages` must not be empty")),
        Some(other) => return Err(ApiError::invalid_value("messages", format!("`messages` must be an array, not {}", article(&other)))),
        None => return Err(ApiError::invalid_value("messages", "`messages` is required")),
    };
    let native = limits.grammar.is_some();
    let turn = if per_turn && !native && body.get("thinking").and_then(|v| v.get("type")).and_then(Value::as_str) == Some("adaptive") {
        active_effort(&mut messages)?
    } else {
        None
    };
    let count = messages.len();
    for (i, message) in messages.into_iter().enumerate() {
        history.message(i, message, i + 1 == count, native)?;
    }
    if !native {
        history.answered()?;
    }
    let History { done, cache, mut tools, .. } = history;
    let mut fields = vec![("messages", Value::Array(done))];
    // The other formats read a call by what is declared, all of it at the top.
    if !native {
        tools.retain(|tool| tool.state.definition != Definition::Deferred);
    }
    let states = tools.iter().map(|tool| tool.state).collect();
    if has_tools {
        fields.push(("tools", Value::Array(tools.into_iter().map(|tool| tool.tool).collect())));
    }
    let (choice, parallel) = tool_choice(body)?;
    fields.extend(choice.map(|choice| ("tool_choice", choice)));
    let (effort, format) = output_config(body, budget)?;
    fields.extend(turn.or(effort).map(|effort| ("reasoning_effort", string(effort.of_a_chat(limits.grammar)))));
    fields.extend(format.map(|format| ("response_format", format)));
    if native {
        fields.extend(body.take("chat_template_kwargs").map(|kwargs| ("chat_template_kwargs", kwargs)));
    }
    let fields = Fields::of(fields.into_iter().map(|(name, value)| (name.to_owned(), value)).collect());
    Ok(Chat { fields, parallel, cache, tools: states })
}

// ---------------------------------------------------------------------------------------------
// The answer.
// ---------------------------------------------------------------------------------------------

/// What kind of block an answer is in the middle of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    Thinking,
    Text,
    ToolUse,
}

/// The arguments of a call as the `input` of a `tool_use` block, which is an object.
fn input_json(arguments: &str) -> Json {
    // As the model wrote them, which is what a stream sends: read and written again, a number that no float has would be
    // another one here, or `null`.
    let is_json = || serde_json::from_str::<serde::de::IgnoredAny>(arguments).is_ok();
    match arguments.trim_start().starts_with('{') && is_json() {
        true => Json::Written(arguments.trim().to_owned()),
        // A tool without parameters, called without a word.
        _ if arguments.trim().is_empty() => Json::Object(vec![]),
        _ => Json::object([(INVALID_INPUT, arguments.into())]),
    }
}

/// A part of the answer as a content block.
fn block_json(item: &Item) -> Json {
    match item {
        Item::Reasoning(text) => Json::object([("type", "thinking".into()), ("thinking", text.as_str().into()), ("signature", SIGNATURE.into())]),
        Item::Content(text) => Json::object([("type", "text".into()), ("text", text.as_str().into())]),
        Item::Call(call) => Json::object([
            ("type", "tool_use".into()),
            ("id", call.id.as_str().into()),
            ("name", call.name.as_str().into()),
            ("input", input_json(&call.arguments)),
        ]),
    }
}

/// Writes an event. Its name is there twice: as SSE has it, and in the data.
fn event<const N: usize>(name: &str, fields: [(&str, Json); N], out: &mut Vec<Bytes>) {
    let mut data = Json::object([("type", name.into())]);
    fields.into_iter().for_each(|(field, value)| data.insert(field, value));
    out.push(crate::chat::frame(Some(name), &data));
}

/// The one answer of a message.
struct Messages {
    /// Whether what the prompt has beyond the cache counts as written to it: the request asked for that
    /// ([`CacheControlHints::any`]), and leaves its prompt in the cache.
    writes: bool,
    /// The requested `max_tokens`, before limiting it to the room behind the prompt.
    budget: u32,
    /// Whether `max_tokens` is more than the context has room for behind the prompt.
    to_the_end: bool,
    /// Include the parser's thinking count in the final usage.
    count_thinking: bool,
    /// Blocks of the stream that have begun.
    begun: usize,
    /// What the last of them is, while it is open.
    open: Option<Block>,
    /// The arguments of the last call as long as they are blanks: alone these are no JSON to a client, and in one
    /// piece they are `{}`. They go out with what comes behind them.
    blanks: Option<String>,
}

impl Messages {
    /// A matched stop sequence comes first. A length stop takes precedence over calls, since the last may be incomplete.
    fn stop_json(&self, run: &Run) -> [(&'static str, Json); 2] {
        let choice = &run.choices[0];
        let (reason, sequence) = match choice.turn.stop_string() {
            Some(stop) => ("stop_sequence", Some(stop)),
            None if choice.cut_short => {
                // Even a budget that fits can outlast the pages of a shared pool. Only the pool's size is stable:
                // another request may have returned pages by the time we read the last event.
                let context = self.to_the_end || (choice.turn.consumed < self.budget && run.s.engine().stats().kv_pages.total > 0);
                (if context { "model_context_window_exceeded" } else { "max_tokens" }, None)
            }
            None if choice.turn.tool_calls().next().is_some() => ("tool_use", None),
            None => ("end_turn", None),
        };
        [("stop_reason", reason.into()), ("stop_sequence", sequence.map_or(Json::Null, Json::from))]
    }

    /// `usage`. The three counts of the prompt add up to its tokens: what came from the cache, and the rest either
    /// as written to it or as plain input.
    fn usage(&self, usage: &UsageOut, output: u32) -> Json {
        let beyond = usage.prompt.saturating_sub(usage.cached);
        let (input, written) = if self.writes { (0, beyond) } else { (beyond, 0) };
        Json::object([
            ("input_tokens", input.into()),
            ("cache_creation_input_tokens", written.into()),
            ("cache_read_input_tokens", usage.cached.min(usage.prompt).into()),
            ("output_tokens", output.into()),
        ])
    }

    /// Thinking is already part of the output total, including the delimiters the model wrote.
    fn output_details(&self, counts: &mut Json, usage: &UsageOut) {
        if self.count_thinking {
            counts.insert("output_tokens_details", Json::object([("thinking_tokens", usage.reasoning.into())]));
        }
    }

    /// The message: as it begins, with no content and nothing said of its end, or whole.
    fn message(&self, run: &Run, whole: bool) -> Json {
        let choice = &run.choices[0];
        let usage = run.usage();
        let mut message = Json::object([("id", run.meta.id.as_str().into()), ("type", "message".into()), ("role", "assistant".into())]);
        message.insert("model", run.meta.model.as_str().into());
        message.insert("content", if whole { choice.turn.items.iter().map(block_json).collect::<Vec<_>>().into() } else { Json::Array(vec![]) });
        let stop = if whole { self.stop_json(run) } else { [("stop_reason", Json::Null), ("stop_sequence", Json::Null)] };
        stop.into_iter().for_each(|(name, value)| message.insert(name, value));
        let mut counts = self.usage(&usage, if whole { usage.completion } else { 0 });
        if whole {
            self.output_details(&mut counts, &usage);
        }
        message.insert("usage", counts);
        message
    }

    /// Ends the block that is open, if one is. A thinking block gets its signature first.
    fn stop_block(&mut self, out: &mut Vec<Bytes>) {
        let Some(block) = self.open.take() else { return };
        let index = self.begun - 1;
        if block == Block::Thinking {
            let delta = Json::object([("type", "signature_delta".into()), ("signature", SIGNATURE.into())]);
            event("content_block_delta", [("index", index.into()), ("delta", delta)], out);
        }
        event("content_block_stop", [("index", index.into())], out);
    }

    /// Begins a block, which is empty, behind the one before.
    fn start_block(&mut self, block: Block, content: Json, out: &mut Vec<Bytes>) {
        self.stop_block(out);
        event("content_block_start", [("index", self.begun.into()), ("content_block", content)], out);
        (self.begun, self.open) = (self.begun + 1, Some(block));
    }
}

impl Shape for Messages {
    const NAME: &'static str = "message";
    const ID: &'static str = "msg_";
    const PROMPT: &'static str = "messages";
    const KEEP_ALIVE: &'static [u8] = b"event: ping\ndata: {\"type\":\"ping\"}\n\n";

    fn in_its_words(error: ApiError) -> ApiError {
        renamed(error)
    }

    fn body(&mut self, run: &mut Run) -> Json {
        self.message(run, true)
    }

    /// The prompt is read: what of it came from the cache is known, and the message begins with that.
    fn begin(&mut self, run: &mut Run, _i: usize, out: &mut Vec<Bytes>) {
        event("message_start", [("message", self.message(run, false))], out);
    }

    fn pieces(&mut self, _run: &mut Run, _i: usize, pieces: &[Piece], out: &mut Vec<Bytes>) {
        for piece in pieces {
            // A block ends where another kind of piece comes, or another call: the turn makes its items by the
            // same rule.
            let led;
            let (block, kind, field, text) = match piece {
                Piece::Reasoning(text) => (Block::Thinking, "thinking_delta", "thinking", text),
                Piece::Content(text) => (Block::Text, "text_delta", "text", text),
                Piece::ToolArgs { text, .. } if self.open == Some(Block::ToolUse) => {
                    let mut text = text;
                    if let Some(blanks) = self.blanks.take() {
                        led = blanks + text;
                        if led.trim().is_empty() {
                            self.blanks = Some(led);
                            continue;
                        }
                        text = &led;
                    }
                    (Block::ToolUse, "input_json_delta", "partial_json", text)
                }
                // Arguments belong to the call announced last.
                Piece::ToolArgs { .. } => continue,
                Piece::ToolCall { id, name, .. } => {
                    let call = [("type", "tool_use".into()), ("id", id.as_str().into()), ("name", name.as_str().into()), ("input", Json::Object(vec![]))];
                    self.start_block(Block::ToolUse, Json::object(call), out);
                    self.blanks = Some(String::new());
                    continue;
                }
            };
            if self.open != Some(block) {
                let name = if block == Block::Thinking { "thinking" } else { "text" };
                self.start_block(block, Json::object([("type", name.into()), (name, "".into())]), out);
            }
            let delta = Json::object([("type", kind.into()), (field, text.as_str().into())]);
            event("content_block_delta", [("index", (self.begun - 1).into()), ("delta", delta)], out);
        }
    }

    fn end(&mut self, _run: &mut Run, _i: usize, out: &mut Vec<Bytes>) {
        self.stop_block(out);
    }

    fn close(&mut self, run: &mut Run, out: &mut Vec<Bytes>) {
        let totals = run.usage();
        let mut usage = Json::object([("output_tokens", totals.completion.into())]);
        self.output_details(&mut usage, &totals);
        event("message_delta", [("delta", Json::object(self.stop_json(run))), ("usage", usage)], out);
        event("message_stop", [], out);
    }

    fn fail(&mut self, _run: &mut Run, error: &ApiError, out: &mut Vec<Bytes>) {
        out.push(crate::chat::frame(Some("error"), &error_json(error)));
    }
}

// ---------------------------------------------------------------------------------------------
// From a request to its response.
// ---------------------------------------------------------------------------------------------

fn ask(s: &AppState, body: &[u8], sub_agent: bool, count_thinking: bool, per_turn: bool, changes: bool) -> Result<Asked<Messages>, ApiError> {
    let limits = s.limits();
    let mut body = Fields::read_with_schema(body)?;
    served(&body)?;
    let mut common = Common::read(&body, &limits, &[MESSAGE_FIELDS, limits.grammar.map_or(&[], |_| NATIVE_FIELDS)])?;
    let budget = body.budget("max_tokens")?.ok_or_else(|| ApiError::invalid_value("max_tokens", "`max_tokens` is required"))?;
    common.stop = stop_sequences(&body)?;
    let user_id = metadata(&body)?;
    let named_only = body.boolean("x_named_tool_only")?.unwrap_or(false);
    let mut chat = chat(&mut body, Some(budget), &limits, per_turn, changes)?;

    let (prompt, mut rendered) = chat.render(s, &limits, s.engine().info().max_context)?;
    let Chat { parallel, cache, .. } = chat;
    apply_cache_control_hints(&cache, Caller { user_id: user_id.as_deref(), sub_agent }, &mut common.retention);
    let max_calls = max_tool_calls(&prompt, parallel);
    let constraint = hold(s, &common, &prompt, &mut rendered, max_calls, named_only).map_err(renamed)?;
    let Prompt { tokens, pictures, start, markup } = rendered;

    let to_the_end = budget > s.engine().info().max_context - tokens.len() as u32;
    let mut generate = GenerateRequest { constraint, pictures, ..s.generate(tokens, Some(budget), None, &common) };
    generate.fork_parent = sub_agent && s.config().fork_sub_agents;
    let writes = cache.any() && common.cache == CachePolicy::UseAndStore;
    let shape = Messages { writes, budget, to_the_end, count_thinking, begun: 0, open: None, blanks: None };
    let Common { model, stream, stop, logit_bias, .. } = common;
    let reading = Reading { markup, start, max_calls, held: is_held(&prompt), stop: stop.into(), logprobs: None };
    Ok(Asked { shape, model, stream, prompts: vec![generate], listed: vec![], logit_bias, n: 1, prediction: vec![], reading, whole_listing: false })
}

/// A provider must opt in explicitly. A beta header alone is not a request to change the prompt.
fn tool_changes(s: &AppState, headers: &HeaderMap) -> bool {
    let mut values = headers.get_all("x-sparkplug-tool-changes").iter();
    values.next().is_some_and(|v| v == "true") && values.next().is_none() && s.config().format.is_none() && s.config().dialect == ChatDialect::MistralV15
}

async fn messages(headers: HeaderMap, received: Received) -> Response {
    let sub_agent = headers.contains_key(AGENT_ID);
    let count_thinking = beta(&headers, "thinking-token-count-2026-05-13");
    let per_turn = turn_effort(&headers);
    let changes = tool_changes(&received.s, &headers);
    answer(received, move |s, body| ask(s, body, sub_agent, count_thinking, per_turn, changes)).await
}

/// How many tokens the prompt of a request is: laid out and tokenised as `/v1/messages` does it, by the same code,
/// and however long. The engine is not asked for anything.
fn count(s: &AppState, body: &[u8], per_turn: bool, changes: bool) -> Result<Json, ApiError> {
    let limits = s.limits();
    let mut body = Fields::read(body)?;
    served(&body)?;
    body.model(&limits)?.ok_or_else(|| ApiError::invalid_value("model", "`model` is required"))?;
    // A request for an answer may be sent here as it is.
    body.only(&limits, &[MESSAGE_FIELDS, COMMON_FIELDS, limits.grammar.map_or(&[], |_| NATIVE_FIELDS)])?;
    let (_, Prompt { tokens, .. }) = chat(&mut body, None, &limits, per_turn, changes)?.render(s, &limits, u32::MAX)?;
    Ok(Json::object([("input_tokens", tokens.len().into())]))
}

async fn count_tokens(headers: HeaderMap, Received { s, conn, body }: Received) -> Response {
    let per_turn = turn_effort(&headers);
    let changes = tool_changes(&s, &headers);
    let count = move |s: &AppState, body: &[u8]| count(s, body, per_turn, changes);
    unless_left(conn.as_ref(), async { Ok(json_response(&read(&s, body, || Ok(()), count).await?)) }).await
}

#[cfg(test)]
mod tests {
    use sparkplug_core::CachePriority;

    use super::*;

    fn fields(body: &str) -> Fields {
        Fields::read(body.as_bytes()).unwrap()
    }

    fn limits(served: &[String]) -> Limits<'_> {
        Limits { served, strict: false, vocab_size: 512, grammar: None, pictures: None, openai_effort_aliases: false }
    }

    /// The fields of the chat that a request becomes, written out.
    fn as_chat(body: &str) -> Result<String, String> {
        let served = vec!["m".to_owned()];
        let chat = chat(&mut fields(body), Some(64_000), &limits(&served), false, false).map_err(|e| e.message)?;
        Ok(pyjson::dumps(&Value::Object(
            ["messages", "tools", "tool_choice", "reasoning_effort", "response_format"]
                .iter()
                .filter_map(|name| Some((name.to_string(), chat.fields.get(name)?.clone())))
                .collect(),
        )))
    }

    #[test]
    fn every_status_has_its_type_and_the_ones_that_mean_not_now_are_overloaded() {
        let types = [
            (400, 400, "invalid_request_error"),
            (401, 401, "authentication_error"),
            (403, 403, "permission_error"),
            (404, 404, "not_found_error"),
            (405, 405, "invalid_request_error"),
            (408, 408, "invalid_request_error"),
            (413, 413, "request_too_large"),
            (429, 429, "rate_limit_error"),
            (500, 500, "api_error"),
            (503, 529, "overloaded_error"),
            (529, 529, "overloaded_error"),
        ];
        for (status, becomes, kind) in types {
            let (became, said) = said(StatusCode::from_u16(status).unwrap());
            assert_eq!((became.as_u16(), said), (becomes, kind), "{status}");
        }
        let e = ApiError::queue_timeout();
        assert_eq!(error_json(&e).compact(), format!(r#"{{"type":"error","error":{{"type":"overloaded_error","message":"{}"}}}}"#, e.message));
    }

    #[test]
    fn an_error_of_the_server_keeps_its_headers_and_gets_the_envelope() {
        let answer = in_envelope(ApiError::queue_full().into_response());
        assert_eq!(answer.status().as_u16(), 429);
        assert_eq!(answer.headers().get(header::RETRY_AFTER).unwrap(), "1");
        assert_eq!(answer.headers().get(header::CONTENT_TYPE).unwrap(), "application/json");
        // Anything else is nobody's error.
        let other = in_envelope((StatusCode::IM_A_TEAPOT, "tea").into_response());
        assert_eq!(other.status().as_u16(), 418);
    }

    #[test]
    fn blocks_become_the_messages_of_a_chat() {
        let body = r#"{"system": [{"type": "text", "text": "Be brief."}, {"type": "text", "text": " Be kind."}], "messages": [
            {"role": "user", "content": "Weather in Paris and Rome?"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Two calls.", "signature": "x"},
                {"type": "text", "text": "Let me look."},
                {"type": "tool_use", "id": "a1B2c3D4e", "name": "get_weather", "input": {"city": "Paris"}},
                {"type": "tool_use", "id": "f5G6h7I8j", "name": "get_weather", "input": {"city": "Rome", "n": 1.50}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a1B2c3D4e", "content": "18°C"},
                {"type": "tool_result", "tool_use_id": "f5G6h7I8j", "is_error": true, "content": [{"type": "text", "text": "no "}, {"type": "text", "text": "such city"}]},
                {"type": "text", "text": "Go on."}]}]}"#;
        assert_eq!(
            as_chat(body).unwrap(),
            r#"{"messages": [{"role": "system", "content": [{"type": "text", "text": "Be brief."}, {"type": "text", "text": " Be kind."}]}, "#.to_owned()
                + r#"{"role": "user", "content": "Weather in Paris and Rome?"}, "#
                + r#"{"role": "assistant", "reasoning_content": "Two calls.", "content": [{"type": "text", "text": "Let me look."}], "tool_calls": ["#
                + r#"{"id": "a1B2c3D4e", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}, "#
                + r#"{"id": "f5G6h7I8j", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\", \"n\": 1.5}"}}]}, "#
                + r#"{"role": "tool", "tool_call_id": "a1B2c3D4e", "content": "18°C"}, "#
                + r#"{"role": "tool", "tool_call_id": "f5G6h7I8j", "content": "Error: no such city"}, "#
                + r#"{"role": "user", "content": [{"type": "text", "text": "Go on."}]}], "reasoning_effort": "none"}"#
        );
    }

    #[test]
    fn an_assistant_that_thought_again_begins_a_new_message_and_a_last_one_is_continued() {
        let body = r#"{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "a"}, {"type": "thinking", "thinking": ""}, {"type": "thinking", "thinking": "b"},
            {"type": "text", "text": "one"}, {"type": "thinking", "thinking": "c"}, {"type": "text", "text": "two"}]}]}"#;
        let chat = as_chat(body).unwrap();
        assert!(
            chat.contains(
                r#"{"role": "assistant", "reasoning_content": "a\n\nb", "content": [{"type": "text", "text": "one"}]}, {"role": "assistant", "reasoning_content": "c", "content": [{"type": "text", "text": "two"}], "prefix": true}"#
            ),
            "{chat}"
        );
        // A turn without a word is a turn.
        let silent = as_chat(r#"{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": []}, {"role": "user", "content": "?"}]}"#);
        assert!(silent.unwrap().contains(r#"{"role": "assistant", "content": ""}"#));
        let error = as_chat(
            r#"{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "i", "name": "f", "input": {}}]}]}"#,
        );
        assert!(error.unwrap_err().contains("ends the conversation with a `tool_use`"));
    }

    #[test]
    fn an_error_result_says_so_once() {
        let result = |fields: &str| {
            let body = format!(
                r#"{{"messages": [{{"role": "user", "content": "q"}}, {{"role": "assistant", "content": [{{"type": "tool_use", "id": "i", "name": "f", "input": {{}}}}]}},
                    {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "i"{fields}}}]}}]}}"#
            );
            let chat = as_chat(&body).unwrap();
            chat.split(r#""tool_call_id": "i", "content": "#).nth(1).unwrap().split('}').next().unwrap().to_owned()
        };
        assert_eq!(result(""), r#""""#);
        assert_eq!(result(r#", "content": "ok", "is_error": false"#), r#""ok""#);
        assert_eq!(result(r#", "is_error": true"#), r#""Error""#);
        assert_eq!(result(r#", "is_error": true, "content": "no such file""#), r#""Error: no such file""#);
        assert_eq!(result(r#", "is_error": true, "content": "Error: no such file""#), r#""Error: no such file""#);
    }

    #[test]
    fn thinking_becomes_an_effort() {
        use Effort::*;
        let effort = |fields: &str, budget: Option<u32>| {
            output_config(&mut self::fields(&format!("{{{fields}}}")), budget).map(|(effort, _)| effort).map_err(|e| e.message)
        };
        assert_eq!(effort("", Some(100)), Ok(Some(Off)));
        assert_eq!(effort(r#""thinking": {"type": "disabled"}, "output_config": {"effort": "max"}"#, Some(100)), Ok(Some(Off)));
        assert_eq!(effort(r#""thinking": {"type": "adaptive"}"#, Some(100)), Ok(None), "the server's default");
        for (asked, is) in [("low", Low), ("medium", Medium), ("high", High), ("xhigh", XHigh), ("max", Max)] {
            let config = format!(r#""output_config": {{"effort": "{asked}"}}"#);
            assert_eq!(effort(&format!(r#""thinking": {{"type": "adaptive", "display": "summarized"}}, {config}"#), None), Ok(Some(is)), "{asked}");
            assert_eq!(effort(&format!(r#""thinking": {{"type": "enabled", "budget_tokens": 2000}}, {config}"#), None), Ok(Some(is)), "{asked}");
            assert_eq!(effort(&config, None), Ok(Some(Off)), "nobody asked for thinking");
        }
        for (tokens, is) in [(1024, Low), (4095, Low), (4096, High), (31_999, High), (32_768, Max), (100_000, Max)] {
            assert_eq!(effort(&format!(r#""thinking": {{"type": "enabled", "budget_tokens": {tokens}}}"#), Some(200_000)), Ok(Some(is)), "{tokens}");
        }
        // Without a budget of the answer there is nothing to be smaller than.
        assert_eq!(effort(r#""thinking": {"type": "enabled", "budget_tokens": 5000}"#, None), Ok(Some(High)));
        // Each format has the nearest that it knows.
        let all = |grammar| [Off, Low, Medium, High, XHigh, Max].map(|effort| effort.of_a_chat(grammar));
        assert_eq!(all(None), ["none", "low", "low", "high", "max", "max"]);
        assert_eq!(all(Some(Grammar::Qwen4)), ["none", "low", "low", "high", "xhigh", "xhigh"]);
        assert_eq!(all(Some(Grammar::MuseGlimmer)), ["low", "low", "medium", "high", "xhigh", "xhigh"]);
        for (bad, says) in [
            (r#""thinking": "on""#, "`thinking` must be an object, not a string"),
            (r#""thinking": {}, "output_config": {"format": false}"#, "`thinking.type` is required"),
            (r#""thinking": {}"#, "`thinking.type` is required"),
            (r#""thinking": {"type": "on"}"#, "`thinking.type` must be \"enabled\", \"adaptive\" or \"disabled\""),
            (r#""thinking": {"type": "enabled"}"#, "`thinking.budget_tokens` is required with the type \"enabled\""),
            (r#""thinking": {"type": "enabled", "budget_tokens": "many"}"#, "`thinking.budget_tokens` must be an integer"),
            (r#""thinking": {"type": "enabled", "budget_tokens": 1023}"#, "`thinking.budget_tokens` must be at least 1024"),
            (r#""thinking": {"type": "enabled", "budget_tokens": 4000}"#, "`thinking.budget_tokens` must be less than `max_tokens`"),
            (r#""output_config": {"effort": "some"}"#, "`output_config.effort` must be \"low\", \"medium\", \"high\", \"xhigh\" or \"max\""),
            (r#""output_config": 3"#, "`output_config` must be an object, not a number"),
        ] {
            assert_eq!(effort(bad, Some(4000)), Err(says.to_owned()), "{bad}");
        }
    }

    #[test]
    fn cache_control_is_read_wherever_it_stands() {
        let hints = |body: &str| {
            let served = vec!["m".to_owned()];
            chat(&mut fields(body), None, &limits(&served), false, false).map(|chat| chat.cache).map_err(|e| e.message)
        };
        let user = r#""messages": [{"role": "user", "content": "q"}]"#;
        assert_eq!(hints(&format!("{{{user}}}")), Ok(CacheControlHints::default()));
        assert!(!CacheControlHints::default().any());
        let top = hints(&format!(r#"{{{user}, "cache_control": {{"type": "ephemeral"}}}}"#)).unwrap();
        assert_eq!(top, CacheControlHints { automatic: Some(Ttl::FiveMinutes), breakpoints: 0, longest: Some(Ttl::FiveMinutes) });
        assert!(top.any());
        let everywhere = r#"{"cache_control": {"type": "ephemeral", "ttl": "5m"},
            "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            "tools": [{"name": "f", "input_schema": {}, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": null}}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "i", "name": "f", "input": {}, "cache_control": {"type": "ephemeral"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "i", "cache_control": {"type": "ephemeral"},
                    "content": [{"type": "text", "text": "r", "cache_control": {"type": "ephemeral"}}]}]}]}"#;
        assert_eq!(hints(everywhere), Ok(CacheControlHints { automatic: Some(Ttl::FiveMinutes), breakpoints: 6, longest: Some(Ttl::OneHour) }));
        for (bad, says) in [
            (r#""cache_control": "ephemeral""#.to_owned(), "`cache_control` must be an object, not a string"),
            (r#""cache_control": {}"#.to_owned(), "`cache_control.type` must be \"ephemeral\""),
            (r#""cache_control": {"type": "persistent"}"#.to_owned(), "`cache_control.type` must be \"ephemeral\""),
            (r#""cache_control": {"type": "ephemeral", "ttl": "2h"}"#.to_owned(), "`cache_control.ttl` must be \"5m\" or \"1h\""),
            (r#""cache_control": {"type": "ephemeral", "ttl": 300}"#.to_owned(), "`cache_control.ttl` must be \"5m\" or \"1h\""),
            (
                r#""system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1d"}}]"#.to_owned(),
                "`system[0].cache_control.ttl` must be \"5m\" or \"1h\"",
            ),
            (
                r#""tools": [{"name": "f", "input_schema": {}, "cache_control": {"type": "forever"}}]"#.to_owned(),
                "`tools[0].cache_control.type` must be \"ephemeral\"",
            ),
        ] {
            assert_eq!(hints(&format!("{{{user}, {bad}}}")), Err(says.to_owned()), "{bad}");
        }
        let block = r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "10m"}}]}]}"#;
        assert_eq!(hints(block), Err("`messages[0].content[0].cache_control.ttl` must be \"5m\" or \"1h\"".to_owned()));
    }

    #[test]
    fn a_mark_is_a_lifetime_and_what_the_request_says_itself_is_more_exact() {
        let secs = |n| Some(Duration::from_secs(n));
        let marked = |longest| CacheControlHints { longest, ..Default::default() };
        let applied = |hints: &CacheControlHints, caller: Caller<'_>, mut own: CacheRetention| {
            apply_cache_control_hints(hints, caller, &mut own);
            own
        };
        let (main, sub) = (Caller::default(), Caller { sub_agent: true, ..Default::default() });
        let none = CacheRetention::default();
        assert_eq!(applied(&marked(None), main, none), none, "no mark, no hint");
        assert_eq!(applied(&marked(Some(Ttl::FiveMinutes)), main, none), CacheRetention { ttl: secs(300), ..none });
        assert_eq!(applied(&marked(Some(Ttl::OneHour)), main, none), CacheRetention { ttl: secs(3_600), ..none });
        assert_eq!(applied(&marked(Some(Ttl::OneHour)), sub, none), none, "the marks of a sub-agent keep nothing");
        // Whose it is: a bound, which asks for nothing.
        let named = Caller { user_id: Some("u"), ..main };
        let key = Some(CacheKey::of(b"u"));
        let unmarked = applied(&marked(None), named, none);
        assert_eq!((unmarked, unmarked.asks()), (CacheRetention { key, ..none }, false));
        assert_eq!(applied(&marked(Some(Ttl::FiveMinutes)), named, none), CacheRetention { key, ttl: secs(300), ..none });
        // The server's own fields win, for a sub-agent too.
        let own = CacheRetention { key: Some(CacheKey::of(b"k")), priority: CachePriority::High, ttl: secs(60) };
        assert_eq!(applied(&marked(Some(Ttl::OneHour)), named, own), own);
        assert_eq!(applied(&marked(Some(Ttl::OneHour)), sub, own), own);
        let nothing = CacheRetention { ttl: secs(0), ..none };
        assert!(!applied(&marked(Some(Ttl::OneHour)), main, nothing).asks(), "`x_cache_ttl_s: 0` takes the mark back");
    }

    #[test]
    fn the_arguments_of_a_call_are_an_object_or_said_to_be_none() {
        assert_eq!(input_json(r#"{"b": 2, "a": [1.5, "x"]}"#).compact(), r#"{"b": 2, "a": [1.5, "x"]}"#);
        assert_eq!(input_json("").compact(), "{}");
        assert_eq!(input_json(" \n").compact(), "{}");
        assert_eq!(input_json(r#"{"city": "Par"#).compact(), r#"{"_invalid_json":"{\"city\": \"Par"}"#);
        assert_eq!(input_json("[1]").compact(), r#"{"_invalid_json":"[1]"}"#);
        // No number of JSON's, which would be `null` here: a client would run the call with that.
        for not_json in [r#"{"x": NaN}"#, r#"{"x": -Infinity}"#] {
            assert_eq!(input_json(not_json).get(INVALID_INPUT).map(Json::compact), Some(Json::from(not_json).compact()));
        }
        // And one that is too large for a float, which is JSON all the same: the client reads it as the stream's.
        assert_eq!(input_json(r#"{"x": 1e999}"#).compact(), r#"{"x": 1e999}"#);
        let deep = format!("{{\"x\": {}1{}}}", "[".repeat(300), "]".repeat(300));
        assert_eq!(input_json(&deep).compact(), deep);
    }
}

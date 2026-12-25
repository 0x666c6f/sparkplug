//! `POST /v1/responses`: OpenAI's newer endpoint for conversations. What goes in is a list of items instead
//! of messages; what comes out is one too, and a stream says of each item when it begins, how it goes on
//! and what it has become.
//!
//! The conversation is that of a chat, so the request becomes one ([`chat`]): the same prompt, the same
//! checks, the same reading of the answer. Only how the answer is written is this module's own
//! ([`Responses`]). The server keeps nothing between requests: whoever goes on with a conversation sends all
//! of it, and what would need an earlier response is refused, as are tools that the server would have to run.
use std::collections::HashMap;

use axum::body::Bytes;
use axum::response::Response;
use sparkplug_core::engine::GenerateRequest;

use crate::chat::{answer, fresh_seed, max_tool_calls, unix_now, Asked, Choice, Item, Listing, Reading, Received, Run, Shape, Turn, UsageOut};
use crate::errors::ApiError;
use crate::json::Json;
use crate::parser::{random_alphanumeric, Piece};
use crate::prompt::Prompt;
use crate::response_format::{hold, is_held};
use crate::schema::{article, conversation, unanswered, Common, Fields, NATIVE_FIELDS};
use crate::template::is_media;
use crate::template::pyjson::{object, string, Value};
use crate::AppState;

/// What the endpoint has besides the fields of all of them.
const RESPONSE_FIELDS: &[&str] = &[
    "input",
    "instructions",
    "max_output_tokens",
    "max_tool_calls",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "x_named_tool_only",
    "reasoning",
    "text",
    "x_exact_schema_numbers",
    "x_resume_items",
    "include",
    "top_logprobs",
    "truncation",
    "previous_response_id",
    "conversation",
    "prompt",
    "background",
    "service_tier",
    "safety_identifier",
];

/// What `include` can ask for. Only the log-probabilities are something this server has; the rest is
/// about tools it does not run, and about reasoning that others hide and this one shows.
const INCLUDABLE: &[&str] = &[
    LOGPROBS,
    "reasoning.encrypted_content",
    "file_search_call.results",
    "web_search_call.results",
    "web_search_call.action.sources",
    "code_interpreter_call.outputs",
    "computer_call_output.output.image_url",
    "message.input_image.image_url",
];
const LOGPROBS: &str = "message.output_text.logprobs";

// ---------------------------------------------------------------------------------------------
// The answer.
// ---------------------------------------------------------------------------------------------

/// Where a response is, or an item of it. Only a response fails: its last item is then incomplete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    InProgress,
    Completed,
    Incomplete,
    Failed,
}

impl Status {
    /// What an answer that is over has become.
    fn of(choice: &Choice) -> Status {
        if choice.cut_short {
            Status::Incomplete
        } else {
            Status::Completed
        }
    }

    fn name(self) -> &'static str {
        match self {
            Status::InProgress => "in_progress",
            Status::Completed => "completed",
            Status::Incomplete => "incomplete",
            Status::Failed => "failed",
        }
    }
}

/// The text of an item, which is the only part of its content; a call has none. `empty`: as it begins.
fn part_json(turn: &Turn, at: usize, empty: bool) -> Option<Json> {
    let so_far = |text: &str| Json::from(if empty { "" } else { text });
    match &turn.items[at] {
        Item::Content(text) => {
            let logprobs = if empty { Json::Array(vec![]) } else { turn.text_logprobs(at) };
            Some(Json::object([("type", "output_text".into()), ("text", so_far(text)), ("annotations", Json::Array(vec![])), ("logprobs", logprobs)]))
        }
        Item::Reasoning(text) => Some(Json::object([("type", "reasoning_text".into()), ("text", so_far(text))])),
        Item::Call(_) => None,
    }
}

/// A function of a `namespace`: what the model calls it, and what the client does.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Spaced {
    flat: String,
    namespace: String,
    name: String,
}

impl Spaced {
    /// A chat has no namespaces, so there the name has both parts, whatever the other tools are called: which name a
    /// tool has does not change when another one comes. Clients name the tools of their MCP servers in this way.
    fn new(namespace: &str, name: &str) -> Spaced {
        Spaced { flat: format!("{namespace}__{name}"), namespace: namespace.to_owned(), name: name.to_owned() }
    }
}

/// An item with all that is in it. One in progress has just begun, and is empty.
fn item_json(id: &str, turn: &Turn, at: usize, status: Status, spaced: &[Spaced]) -> Json {
    let empty = status == Status::InProgress;
    let content = || Json::Array(if empty { vec![] } else { part_json(turn, at, false).into_iter().collect() });
    let mut json = Json::object([("id", id.into())]);
    let mut say = |name, value| json.insert(name, value);
    match &turn.items[at] {
        Item::Content(_) => {
            say("type", "message".into());
            say("status", status.name().into());
            say("role", "assistant".into());
            say("content", content());
        }
        Item::Reasoning(_) => {
            say("type", "reasoning".into());
            say("status", status.name().into());
            say("summary", Json::Array(vec![]));
            say("content", content());
        }
        Item::Call(call) => {
            say("type", "function_call".into());
            say("status", status.name().into());
            say("call_id", call.id.as_str().into());
            match spaced.iter().find(|tool| tool.flat == call.name) {
                None => say("name", call.name.as_str().into()),
                Some(tool) => {
                    say("name", tool.name.as_str().into());
                    say("namespace", tool.namespace.as_str().into());
                }
            }
            say("arguments", if empty { "" } else { call.arguments.as_str() }.into());
        }
    }
    json
}

fn usage_json(usage: &UsageOut) -> Json {
    Json::object([
        ("input_tokens", usage.prompt.into()),
        ("input_tokens_details", Json::object([("cached_tokens", usage.cached.into())])),
        ("output_tokens", usage.completion.into()),
        ("output_tokens_details", Json::object([("reasoning_tokens", usage.reasoning.into())])),
        ("total_tokens", (usage.prompt as u64 + usage.completion as u64).into()),
    ])
}

/// The one answer of a response.
struct Responses {
    /// What the response repeats of the request.
    echo: Vec<(&'static str, Json)>,
    /// The functions that the client has in namespaces.
    spaced: Vec<Spaced>,
    /// `x_resume_items`: the items are sent back to go on from where the answer was cut.
    resumable: bool,
    /// The ids of the items that have begun, in the order of the answer.
    ids: Vec<String>,
    /// What the next id is drawn from.
    seed: u64,
    /// Events of the stream so far: the number of the next one.
    events: u64,
}

impl Responses {
    /// The response as it is now, and why if it has failed.
    fn response(&self, run: &Run, status: Status, output: Vec<Json>, error: Option<&ApiError>) -> Json {
        let over = matches!(status, Status::Completed | Status::Incomplete);
        // The one word of this API for a fault of the server; but what is refused, for now or for good, is none. The client
        // that would come back in five seconds has only this to go by: a stream has begun with 200.
        let code = |e: &ApiError| if e.status.is_client_error() { e.code } else { "server_error" };
        let error = error.map(|e| Json::object([("code", code(e).into()), ("message", e.message.as_str().into())]));
        // The end of the context is reported as that of the budget: there is no word of its own for it.
        let details = (status == Status::Incomplete).then(|| Json::object([("reason", "max_output_tokens".into())]));
        let mut response = Json::object([
            ("id", run.meta.id.as_str().into()),
            ("object", "response".into()),
            ("created_at", run.meta.created.into()),
            ("completed_at", (status == Status::Completed).then(unix_now).into()),
            ("status", status.name().into()),
            ("error", error.into()),
            ("incomplete_details", details.into()),
            ("model", run.meta.model.as_str().into()),
            ("output", output.into()),
            ("usage", over.then(|| usage_json(&run.usage())).into()),
        ]);
        self.echo.iter().for_each(|(name, value)| response.insert(name, value.clone()));
        response
    }

    /// What the last item of an answer that is over has become.
    fn last_status(&self, choice: &Choice) -> Status {
        if self.resumable && choice.turn.ends_in_a_closed_thought() {
            Status::Completed
        } else {
            Status::of(choice)
        }
    }

    /// The items that have begun. All but the last are complete; that has `status`.
    fn output(&self, turn: &Turn, status: Status) -> Vec<Json> {
        let last = self.ids.len().saturating_sub(1);
        let item = |(at, id): (usize, &String)| item_json(id, turn, at, if at == last { status } else { Status::Completed }, &self.spaced);
        self.ids.iter().enumerate().map(item).collect()
    }

    /// The next item of the answer begins, and gets its id.
    fn begin_item(&mut self, item: &Item) {
        let prefix = match item {
            Item::Content(_) => "msg_",
            Item::Reasoning(_) => "rs_",
            Item::Call(_) => "fc_",
        };
        self.ids.push(format!("{prefix}{}", random_alphanumeric(&mut self.seed, 22)));
    }

    /// Writes an event. Its name is there twice: as SSE has it, and in the data.
    fn event<'a>(&mut self, name: &str, fields: impl IntoIterator<Item = (&'a str, Json)>, out: &mut Vec<Bytes>) {
        let mut data = Json::object([("type", name.into()), ("sequence_number", self.events.into())]);
        fields.into_iter().for_each(|(field, value)| data.insert(field, value));
        self.events += 1;
        out.push(crate::chat::frame(Some(name), &data));
    }

    /// Writes an event about what is in the item that began last.
    fn item_event<'a>(&mut self, name: &str, turn: &Turn, fields: impl IntoIterator<Item = (&'a str, Json)>, out: &mut Vec<Bytes>) {
        let at = self.ids.len() - 1;
        let place = [("item_id", self.ids[at].as_str().into()), ("output_index", at.into())];
        // Of a content it is the first part, and the only one.
        let part = (!matches!(turn.items[at], Item::Call(_))).then(|| ("content_index", 0usize.into()));
        self.event(name, place.into_iter().chain(part).chain(fields), out);
    }

    fn open_item(&mut self, turn: &Turn, out: &mut Vec<Bytes>) {
        let at = self.ids.len();
        self.begin_item(&turn.items[at]);
        let item = item_json(&self.ids[at], turn, at, Status::InProgress, &self.spaced);
        self.event("response.output_item.added", [("output_index", at.into()), ("item", item)], out);
        if let Some(part) = part_json(turn, at, true) {
            self.item_event("response.content_part.added", turn, [("part", part)], out);
        }
    }

    /// Closes the item that began last, if any has: says once more all that is in it.
    fn close_item(&mut self, turn: &Turn, status: Status, out: &mut Vec<Bytes>) {
        let Some(at) = self.ids.len().checked_sub(1) else { return };
        match &turn.items[at] {
            Item::Content(text) => {
                self.item_event("response.output_text.done", turn, [("text", text.as_str().into()), ("logprobs", turn.text_logprobs(at))], out)
            }
            Item::Reasoning(text) => self.item_event("response.reasoning_text.done", turn, [("text", text.as_str().into())], out),
            Item::Call(call) => {
                let name = self.spaced.iter().find(|tool| tool.flat == call.name).map_or(&call.name, |tool| &tool.name);
                let fields = [("name", name.as_str().into()), ("arguments", call.arguments.as_str().into())];
                self.item_event("response.function_call_arguments.done", turn, fields, out);
            }
        }
        if let Some(part) = part_json(turn, at, false) {
            self.item_event("response.content_part.done", turn, [("part", part)], out);
        }
        let item = item_json(&self.ids[at], turn, at, status, &self.spaced);
        self.event("response.output_item.done", [("output_index", at.into()), ("item", item)], out);
    }
}

impl Shape for Responses {
    const NAME: &'static str = "response";
    const ID: &'static str = "resp_";
    const PROMPT: &'static str = "input";

    fn in_its_words(error: ApiError) -> ApiError {
        renamed(error)
    }

    fn body(&mut self, run: &mut Run) -> Json {
        let choice = &run.choices[0];
        choice.turn.items.iter().for_each(|item| self.begin_item(item));
        let status = Status::of(choice);
        self.response(run, status, self.output(&choice.turn, self.last_status(choice)), None)
    }

    fn open(&mut self, run: &mut Run, out: &mut Vec<Bytes>) {
        // Both events carry the same response, including the tools and their schemas.
        let response = Json::Written(self.response(run, Status::InProgress, vec![], None).compact());
        self.event("response.created", [("response", response.clone())], out);
        self.event("response.in_progress", [("response", response)], out);
    }

    fn pieces(&mut self, run: &mut Run, i: usize, pieces: &[Piece], out: &mut Vec<Bytes>) {
        let turn = &mut run.choices[i].turn;
        for piece in pieces {
            // The turn has made its items of these pieces, by the same rule: an item ends where another
            // kind of piece comes, or another call.
            let goes_on = matches!(
                (piece, self.ids.len().checked_sub(1).map(|at| &turn.items[at])),
                (Piece::Content(_), Some(Item::Content(_))) | (Piece::Reasoning(_), Some(Item::Reasoning(_))) | (Piece::ToolArgs { .. }, Some(Item::Call(_)))
            );
            if !goes_on {
                self.close_item(turn, Status::Completed, out);
                self.open_item(turn, out);
            }
            let (name, delta) = match piece {
                Piece::Content(text) => ("response.output_text.delta", text),
                Piece::Reasoning(text) => ("response.reasoning_text.delta", text),
                Piece::ToolArgs { text, .. } => ("response.function_call_arguments.delta", text),
                // The item has said it.
                Piece::ToolCall { .. } => continue,
            };
            let logprobs = matches!(piece, Piece::Content(_)).then(|| ("logprobs", turn.new_text_logprobs(self.ids.len() - 1)));
            self.item_event(name, turn, [("delta", delta.as_str().into())].into_iter().chain(logprobs), out);
        }
    }

    fn end(&mut self, run: &mut Run, i: usize, out: &mut Vec<Bytes>) {
        let choice = &run.choices[i];
        self.close_item(&choice.turn, self.last_status(choice), out);
    }

    fn close(&mut self, run: &mut Run, out: &mut Vec<Bytes>) {
        let choice = &run.choices[0];
        let status = Status::of(choice);
        let response = self.response(run, status, self.output(&choice.turn, self.last_status(choice)), None);
        self.event(&format!("response.{}", status.name()), [("response", response)], out);
    }

    fn fail(&mut self, run: &mut Run, error: &ApiError, out: &mut Vec<Bytes>) {
        let response = self.response(run, Status::Failed, self.output(&run.choices[0].turn, Status::Incomplete), Some(error));
        self.event("response.failed", [("response", response)], out);
    }
}

// ---------------------------------------------------------------------------------------------
// The conversation: items in, the messages of a chat out.
// ---------------------------------------------------------------------------------------------

fn invalid<T>(message: impl Into<String>) -> Result<T, ApiError> {
    Err(ApiError::invalid_value("input", message))
}

/// The text of a part of a content.
fn text_of(place: &str, part: Value) -> Result<Value, ApiError> {
    let Value::Object(members) = part else { return invalid(format!("`{place}` must be an object, not {}", article(&part))) };
    let mut part = Fields::of(members);
    let field = match part.get("type").and_then(Value::as_str) {
        Some("input_text" | "output_text" | "text" | "reasoning_text" | "summary_text") => "text",
        Some("refusal") => "refusal",
        Some(kind) if is_media(kind) => {
            return Err(ApiError::unsupported_content("input", format!("`{place}` is of type {kind:?}: the model is served for text only")));
        }
        Some(kind) => return invalid(format!("`{place}` is of type {kind:?}, which is no part of a content")),
        None => return invalid(format!("`{place}` needs a `type`")),
    };
    match part.take(field) {
        Some(text @ Value::Str(_)) => Ok(text),
        _ => invalid(format!("`{place}.{field}` must be a string")),
    }
}

/// A field that is a list of parts, as their texts.
fn texts(name: &str, parts: Vec<Value>) -> Result<Vec<Value>, ApiError> {
    parts.into_iter().enumerate().map(|(i, part)| text_of(&format!("{name}[{i}]"), part)).collect()
}

/// A picture as a part of the content of a chat message. Its `detail` says nothing to an encoder that has one way to
/// look.
fn picture(place: &str, part: Value) -> Result<Value, ApiError> {
    let Value::Object(members) = part else { return invalid(format!("`{place}` must be an object, not {}", article(&part))) };
    let mut part = Fields::of(members);
    match (part.take("image_url"), part.get("file_id")) {
        (Some(url @ Value::Str(_)), _) => Ok(object([("type", string("image_url")), ("image_url", url)])),
        (None, Some(_)) => {
            let message = format!("`{place}` has a `file_id`: a picture has to come with the request, as a `data:` URL in base64; this server keeps no files");
            Err(ApiError::unsupported_content("input", message))
        }
        _ => invalid(format!("`{place}.image_url` must be a string")),
    }
}

/// A content: a text, or a list of parts, as a message of a chat has them. `pictures`: some of them may be one.
fn content(item: &mut Fields, name: &str, pictures: bool) -> Result<Value, ApiError> {
    match item.take(name) {
        Some(text @ Value::Str(_)) => Ok(text),
        Some(Value::Array(parts)) => {
            let part = |(i, part): (usize, Value)| {
                let place = format!("{name}[{i}]");
                match part.get("type").and_then(Value::as_str) {
                    Some("input_image") if pictures => picture(&place, part),
                    _ => Ok(object([("type", string("text")), ("text", text_of(&place, part)?)])),
                }
            };
            Ok(Value::Array(parts.into_iter().enumerate().map(part).collect::<Result<_, _>>()?))
        }
        Some(other) => invalid(format!("`{name}` must be a string or an array of parts, not {}", article(&other))),
        None => invalid(format!("`{name}` is required")),
    }
}

/// A string an item cannot be without.
fn required(item: &Fields, name: &str) -> Result<Value, ApiError> {
    item.string(name)?.map_or_else(|| invalid(format!("`{name}` is required")), |text| Ok(string(text)))
}

/// What a chat calls the function of an item.
fn called(item: &Fields) -> Result<Value, ApiError> {
    Ok(match (required(item, "name")?, item.string("namespace")?) {
        (Value::Str(name), Some(namespace)) => string(&Spaced::new(namespace, &name).flat),
        (name, _) => name,
    })
}

/// The text of a reasoning item: what was thought, or what others give for it.
fn reasoning(item: &mut Fields) -> Result<String, ApiError> {
    for name in ["content", "summary"] {
        match item.take(name) {
            None => {}
            Some(Value::Array(parts)) if parts.is_empty() => {}
            Some(Value::Array(parts)) => {
                let mut parts = texts(name, parts)?;
                if let [Value::Str(text)] = parts.as_mut_slice() {
                    return Ok(std::mem::take(text));
                }
                return Ok(parts.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("\n\n"));
            }
            Some(other) => return invalid(format!("`{name}` must be an array of parts, not {}", article(&other))),
        }
    }
    Ok(String::new())
}

/// Two contents of a message as one, with nothing between their texts.
fn joined(before: Value, behind: Value) -> Value {
    let parts = |content| match content {
        Value::Array(parts) => parts,
        text => vec![object([("type", string("text")), ("text", text)])],
    };
    let mut all = parts(before);
    all.extend(parts(behind));
    Value::Array(all)
}

/// What the assistant did in one go: it thought, it spoke, it called functions. In a chat that is one
/// message, here an item for each.
#[derive(Default)]
struct AssistantTurn {
    reasoning: Option<String>,
    content: Option<Value>,
    calls: Vec<Value>,
}

/// The messages that the items of `input` are.
#[derive(Default)]
struct Messages {
    done: Vec<Value>,
    /// What the assistant is at, if the last items were its.
    turn: AssistantTurn,
    /// Whether the last item is one the assistant did not get to the end of.
    unfinished: bool,
    /// The model is served with its image encoder.
    pictures: bool,
    /// `x_resume_items`: behind an item the assistant did not get to the end of, the next one of its kind is the rest of it.
    joins: bool,
}

impl Messages {
    fn push(&mut self, role: &str, content: Value) {
        self.end_turn(false);
        self.done.push(object([("role", string(role)), ("content", content)]));
    }

    /// Whether the last items are what the assistant thought or said, with no call among them.
    fn ends_in_its_words(&self) -> bool {
        self.turn.calls.is_empty() && (self.turn.reasoning.is_some() || self.turn.content.is_some())
    }

    /// Makes the assistant's last items a message. `goes_on`: the answer is to be the rest of it.
    fn end_turn(&mut self, goes_on: bool) {
        let AssistantTurn { reasoning, content, calls } = std::mem::take(&mut self.turn);
        if reasoning.is_none() && content.is_none() && calls.is_empty() {
            return;
        }
        let mut message = vec![("role", string("assistant"))];
        match (reasoning, content) {
            // The budget was over, the reasoning is not.
            (Some(text), None) if goes_on && self.unfinished => {
                let open = object([("type", string("thinking")), ("thinking", Value::Str(text)), ("closed", Value::Bool(false))]);
                message.push(("content", Value::Array(vec![open])));
            }
            (reasoning, content) => {
                message.extend(reasoning.map(|text| ("reasoning_content", Value::Str(text))));
                message.extend(content.map(|content| ("content", content)));
            }
        }
        if !calls.is_empty() {
            message.push(("tool_calls", Value::Array(calls)));
        }
        if goes_on {
            message.push(("prefix", Value::Bool(true)));
        }
        self.done.push(Value::Object(message.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()));
    }

    fn item(&mut self, mut item: Fields, updates: bool) -> Result<(), ApiError> {
        let interrupted = std::mem::take(&mut self.unfinished);
        let joins = interrupted && self.joins && self.turn.calls.is_empty();
        let unfinished = matches!(item.string("status")?, Some("in_progress" | "incomplete"));
        let kind = item.string("type")?.map(str::to_owned);
        match kind.as_deref() {
            None if item.get("role").is_none() => return invalid("an item needs a `type`, or a `role` if it is a message"),
            None | Some("message") => {
                let role = item.string("role")?.unwrap_or_default().to_owned();
                match role.as_str() {
                    "system" | "developer" if updates && interrupted => return invalid("An instruction update cannot interrupt an unfinished answer"),
                    "user" | "system" | "developer" => {
                        let pictures = self.pictures && role == "user";
                        self.push(&role, content(&mut item, "content", pictures)?);
                    }
                    "assistant" => {
                        let mut said = content(&mut item, "content", false)?;
                        match self.turn.content.take_if(|_| joins) {
                            Some(before) => said = joined(before, said),
                            None if self.turn.content.is_some() || !self.turn.calls.is_empty() => self.end_turn(false),
                            None => {}
                        }
                        self.turn.content = Some(said);
                        self.unfinished = unfinished;
                    }
                    _ => return invalid("the `role` of a message must be \"user\", \"assistant\", \"system\" or \"developer\""),
                }
            }
            Some("reasoning") => {
                let mut text = reasoning(&mut item)?;
                // One that only its author can read (`encrypted_content`) says nothing here.
                if !text.is_empty() {
                    if let Some(before) = self.turn.reasoning.take_if(|_| joins && self.turn.content.is_none()) {
                        text.insert_str(0, &before);
                    }
                    // Whatever the assistant has said and called, it did before it thought again.
                    self.end_turn(false);
                    (self.turn.reasoning, self.unfinished) = (Some(text), unfinished);
                }
            }
            Some("function_call") => {
                let function = object([("name", called(&item)?), ("arguments", required(&item, "arguments")?)]);
                self.turn.calls.push(object([("id", required(&item, "call_id")?), ("type", string("function")), ("function", function)]));
            }
            Some("function_call_output") => {
                let id = match item.string("call_id")? {
                    Some(id) => string(id),
                    // The client ran a function that nobody called, and names it. A chat has results of calls only, so
                    // there is one, without arguments: what a function says is not to look like the user's words.
                    None if item.get("name").is_some() => {
                        let function = object([("name", called(&item)?), ("arguments", string("{}"))]);
                        let id = string(&format!("uncalled-{}", self.done.len()));
                        self.turn.calls.push(object([("id", id.clone()), ("type", string("function")), ("function", function)]));
                        id
                    }
                    None => return invalid("`call_id` is required, or the `name` of a function that ran without a call"),
                };
                let output = content(&mut item, "output", self.pictures)?;
                self.end_turn(false);
                self.done.push(object([("role", string("tool")), ("tool_call_id", id), ("content", output)]));
            }
            Some("item_reference") => {
                return Err(ApiError::unsupported_parameter("input", "an `item_reference` is not supported: the server keeps no items; send the item itself"))
            }
            Some(kind) => return Err(ApiError::unsupported_parameter("input", format!("an item of type {kind:?} is not supported"))),
        }
        Ok(())
    }
}

/// `instructions` and `input` as the messages of a chat.
fn messages(body: &mut Fields, pictures: bool, updates: bool) -> Result<Messages, ApiError> {
    let mut messages = Messages { pictures, joins: body.boolean("x_resume_items")?.unwrap_or(false), ..Messages::default() };
    if let Some(text) = body.string("instructions")?.filter(|text| !text.is_empty()) {
        messages.push("system", string(text));
    }
    match body.take("input") {
        Some(text @ Value::Str(_)) => messages.push("user", text),
        Some(Value::Array(items)) if !items.is_empty() => {
            for (i, item) in items.into_iter().enumerate() {
                let Value::Object(members) = item else { return invalid(format!("`input[{i}]` must be an object, not {}", article(&item))) };
                let at = |e: ApiError| ApiError { param: Some("input".to_owned()), message: format!("`input[{i}]`: {}", e.message), ..e };
                messages.item(Fields::of(members), updates).map_err(at)?;
            }
        }
        Some(Value::Array(_)) => return invalid("`input` must not be empty"),
        Some(other) => return invalid(format!("`input` must be a string or an array of items, not {}", article(&other))),
        None => return invalid("`input` is required"),
    }
    Ok(messages)
}

// ---------------------------------------------------------------------------------------------
// The rest of the request.
// ---------------------------------------------------------------------------------------------

/// A function at `at` in `tools`, as a chat has it and as the response repeats it.
/// The flat name and the namespace description belong to the chat alone.
fn tool(at: &str, tool: &Value, flat: Option<&str>, intro: Option<&str>) -> Result<(Value, Json), ApiError> {
    let invalid = |message: String| Err(ApiError::invalid_value("tools", message));
    match tool.get("type").and_then(Value::as_str) {
        Some("function") => {}
        Some(other) => {
            let message = format!("`{at}` is of type {other:?}: the server runs no tools itself, and the client's are of type \"function\"");
            return Err(ApiError::unsupported_parameter("tools", message));
        }
        None => return invalid(format!("`{at}` must be an object with a `type`")),
    }
    let member = |name: &str| tool.get(name).filter(|value| !value.is_null());
    if member("name").and_then(Value::as_str).is_none_or(|name| name.trim().is_empty()) {
        return invalid(format!("`{at}.name` must be a string that is not empty"));
    }
    if member("strict").is_some_and(|strict| !matches!(strict, Value::Bool(_))) {
        return invalid(format!("`{at}.strict` must be a boolean"));
    }
    let members = ["name", "description", "parameters", "strict"];
    let function = members.into_iter().filter_map(|name| {
        let value = match (name, flat, intro, member(name)) {
            ("name", Some(flat), _, _) => string(flat),
            ("description", _, Some(intro), Some(Value::Str(text))) => Value::Str(format!("{intro}\n\n{text}")),
            ("description", _, Some(intro), None) => string(intro),
            (_, _, _, value) => value?.clone(),
        };
        Some((name.to_owned(), value))
    });
    let of_a_chat = object([("type", string("function")), ("function", Value::Object(function.collect()))]);
    let mut echo = Json::object([("type", "function".into())]);
    members.into_iter().for_each(|name| echo.insert(name, member(name).into()));
    Ok((of_a_chat, echo))
}

/// The functions of a `namespace` at `at` in `tools`, each as a chat has it and what it is called there, and how the
/// response repeats the namespace. A chat has no place for what is said of all of them, so the first has it in front of
/// its own description.
fn namespace(at: &str, space: &Value) -> Result<(Vec<(Value, Spaced)>, Json), ApiError> {
    let invalid = |name: &str, what: &str| ApiError::invalid_value("tools", format!("`{at}.{name}` must be {what}"));
    let own = space.get("name").and_then(Value::as_str).filter(|name| !name.trim().is_empty());
    let own = own.ok_or_else(|| invalid("name", "a string that is not empty"))?;
    let mut of_all = match space.get("description") {
        None | Some(Value::Null) => None,
        Some(Value::Str(text)) => Some(text.as_str()).filter(|text| !text.is_empty()),
        Some(_) => return Err(invalid("description", "a string")),
    };
    let list = space.get("tools").and_then(Value::as_array).ok_or_else(|| invalid("tools", "an array of functions"))?;
    let mut echo = vec![];
    let function = |(j, function): (usize, &Value)| {
        let spaced = Spaced::new(own, function.get("name").and_then(Value::as_str).unwrap_or_default());
        let (chat, repeated) = tool(&format!("{at}.tools[{j}]"), function, Some(&spaced.flat), of_all.take())?;
        echo.push(repeated);
        Ok((chat, spaced))
    };
    let functions = list.iter().enumerate().map(function).collect::<Result<_, ApiError>>()?;
    let members = [("type", "namespace".into()), ("name", own.into()), ("description", space.get("description").into()), ("tools", Json::Array(echo))];
    Ok((functions, Json::object(members)))
}

/// The tools so far by what the model calls them: where each is, and how the client knows it if it is in a namespace.
type Known = HashMap<String, (String, Option<Spaced>)>;

/// Refuses the function at `at` if the model would know another one by the same name, but the client does not: a call would
/// come back as one of the wrong function.
fn told_apart(known: &mut Known, at: String, flat: &str, spaced: Option<&Spaced>) -> Result<(), ApiError> {
    let Some((other_at, other)) = known.get(flat) else {
        known.insert(flat.to_owned(), (at, spaced.cloned()));
        return Ok(());
    };
    if other.as_ref() == spaced {
        return Ok(());
    }
    let of = |spaced: Option<&Spaced>| match spaced {
        Some(tool) => format!("the function {:?} of the namespace {:?}", tool.name, tool.namespace),
        None => format!("the function {flat:?}"),
    };
    let message = format!(
        "`{other_at}` is {}, and `{at}` is {}: the model knows both as {flat:?}, so a call would not say which it is of; rename one of them",
        of(other.as_ref()),
        of(spaced)
    );
    Err(ApiError::invalid_value("tools", message))
}

/// `tools`: how a chat has them, how the response repeats them, and those that are in a namespace.
fn tools(body: &mut Fields) -> Result<(Value, Json, Vec<Spaced>), ApiError> {
    let list = match body.take("tools") {
        None => return Ok((Value::Null, Json::Array(vec![]), vec![])),
        Some(Value::Array(list)) => list,
        Some(other) => return Err(ApiError::invalid_value("tools", format!("`tools` must be an array, not {}", article(&other)))),
    };
    let (mut of_a_chat, mut echo, mut spaced, mut known) = (vec![], vec![], vec![], Known::new());
    for (i, t) in list.iter().enumerate() {
        let at = format!("tools[{i}]");
        if t.get("type").and_then(Value::as_str) == Some("namespace") {
            let (functions, repeated) = namespace(&at, t)?;
            let (functions, names): (Vec<_>, Vec<_>) = functions.into_iter().unzip();
            for (j, tool) in names.iter().enumerate() {
                told_apart(&mut known, format!("{at}.tools[{j}]"), &tool.flat, Some(tool))?;
            }
            of_a_chat.extend(functions);
            spaced.extend(names);
            echo.push(repeated);
        } else {
            let (function, repeated) = tool(&at, t, None, None)?;
            told_apart(&mut known, at, t.get("name").and_then(Value::as_str).unwrap_or_default(), None)?;
            of_a_chat.push(function);
            echo.push(repeated);
        }
    }
    Ok((Value::Array(of_a_chat), Json::Array(echo), spaced))
}

/// `tool_choice`, in the same two forms. Which words and names there are is for the chat to say.
fn tool_choice(body: &mut Fields) -> Result<(Value, Json), ApiError> {
    let Some(choice) = body.take("tool_choice") else { return Ok((Value::Null, "auto".into())) };
    if choice.as_object().is_none() {
        let echo = Json::from(&choice);
        return Ok((choice, echo));
    }
    match (choice.get("type").and_then(Value::as_str), choice.get("name")) {
        (Some("function"), Some(name @ Value::Str(_))) => {
            let of_a_chat = object([("type", string("function")), ("function", object([("name", name.clone())]))]);
            Ok((of_a_chat, Json::object([("type", "function".into()), ("name", name.into())])))
        }
        (Some("function"), _) => Err(ApiError::invalid_value("tool_choice", "`tool_choice.name` must be the name of a function")),
        (Some(kind), _) => Err(ApiError::unsupported_parameter("tool_choice", format!("a `tool_choice` of type {kind:?} is not supported"))),
        (None, _) => Err(ApiError::invalid_value("tool_choice", "`tool_choice` must be \"auto\", \"none\", \"required\" or an object with a `type`")),
    }
}

/// A member of a field that is an object: `reasoning.effort`.
fn member<'a>(body: &'a Fields, field: &str, name: &str) -> Result<Option<&'a Value>, ApiError> {
    match body.get(field) {
        None => Ok(None),
        Some(object @ Value::Object(_)) => Ok(object.get(name).filter(|value| !value.is_null())),
        Some(other) => Err(ApiError::invalid_value(field, format!("`{field}` must be an object, not {}", article(other)))),
    }
}

/// [`member`], if it is one of a few words.
fn word<'a>(body: &'a Fields, field: &str, name: &str, words: &[&str]) -> Result<Option<&'a str>, ApiError> {
    match member(body, field, name)? {
        None => Ok(None),
        Some(Value::Str(word)) if words.contains(&word.as_str()) => Ok(Some(word)),
        Some(_) => Err(ApiError::invalid_value(&format!("{field}.{name}"), format!("`{field}.{name}` must be one of {}", words.join(", ")))),
    }
}

/// `text.format` as a chat has it: what belongs to a schema stands in an object of its own there.
fn format(body: &Fields) -> Result<Option<Value>, ApiError> {
    let Some(format) = member(body, "text", "format")? else { return Ok(None) };
    match format.as_object() {
        Some(members) if format.get("type").and_then(Value::as_str) == Some("json_schema") => {
            let schema = members.iter().filter(|(name, _)| name != "type").cloned().collect();
            Ok(Some(object([("type", string("json_schema")), ("json_schema", Value::Object(schema))])))
        }
        _ => Ok(Some(format.clone())),
    }
}

/// Refuses what would need a server that remembers earlier responses.
fn served(body: &Fields) -> Result<(), ApiError> {
    for (field, instead) in [
        ("previous_response_id", "responses are not kept; send the whole conversation as `input`"),
        ("conversation", "conversations are not kept; send all of it as `input`"),
        ("prompt", "no prompts are kept; send `instructions` and `input`"),
    ] {
        if body.get(field).is_some() {
            return Err(ApiError::unsupported_parameter(field, format!("`{field}` is not supported: {instead}")));
        }
    }
    if body.boolean("background")? == Some(true) {
        return Err(ApiError::unsupported_parameter("background", "`background: true` is not supported: responses are not kept for later"));
    }
    match body.string("truncation")? {
        None | Some("disabled") => {}
        Some("auto") => {
            return Err(ApiError::unsupported_parameter("truncation", "`truncation: \"auto\"` is not supported: a conversation that is too long is refused"))
        }
        Some(_) => return Err(ApiError::invalid_value("truncation", "`truncation` must be \"disabled\"")),
    }
    Ok(())
}

/// How many alternatives per token `include` and `top_logprobs` ask for, if for any log-probabilities.
fn logprobs(body: &Fields) -> Result<Option<u8>, ApiError> {
    let invalid = || ApiError::invalid_value("include", format!("`include` must be an array of these: {}", INCLUDABLE.join(", ")));
    let most = body.alternatives("top_logprobs")?.unwrap_or(0);
    let Some(include) = body.get("include") else { return Ok(None) };
    let wanted = include.as_array().ok_or_else(invalid)?;
    if !wanted.iter().all(|name| name.as_str().is_some_and(|name| INCLUDABLE.contains(&name))) {
        return Err(invalid());
    }
    Ok(wanted.iter().any(|name| name.as_str() == Some(LOGPROBS)).then_some(most))
}

/// What the response repeats of the fields that are neither the conversation nor the sampling.
fn echo(body: &Fields) -> Result<Vec<(&'static str, Json)>, ApiError> {
    let metadata = match body.get("metadata") {
        None => Json::Object(vec![]),
        Some(metadata @ Value::Object(_)) => metadata.into(),
        Some(other) => return Err(ApiError::invalid_value("metadata", format!("`metadata` must be an object, not {}", article(other)))),
    };
    let summaries = ["auto", "concise", "detailed"];
    word(body, "reasoning", "generate_summary", &summaries)?;
    let reasoning =
        Json::object([("effort", member(body, "reasoning", "effort")?.into()), ("summary", word(body, "reasoning", "summary", &summaries)?.into())]);
    let sent = member(body, "text", "format")?;
    let kind = sent.and_then(|format| format.get("type")?.as_str()).unwrap_or("text");
    let mut format = Json::object([("type", kind.into())]);
    for name in ["name", "description", "schema", "strict"] {
        if let Some(value) = sent.filter(|_| kind == "json_schema").and_then(|format| format.get(name)) {
            format.insert(name, value.into());
        }
    }
    let mut text = Json::object([("format", format)]);
    if let Some(verbosity) = word(body, "text", "verbosity", &["low", "medium", "high"])? {
        text.insert("verbosity", verbosity.into());
    }
    body.string("service_tier")?;
    Ok(vec![
        ("instructions", body.string("instructions")?.into()),
        ("max_output_tokens", body.budget("max_output_tokens")?.into()),
        ("max_tool_calls", body.budget("max_tool_calls")?.into()),
        ("reasoning", reasoning),
        ("text", text),
        ("parallel_tool_calls", body.boolean("parallel_tool_calls")?.unwrap_or(true).into()),
        ("top_logprobs", u32::from(body.alternatives("top_logprobs")?.unwrap_or(0)).into()),
        ("truncation", "disabled".into()),
        ("previous_response_id", Json::Null),
        ("background", false.into()),
        // Whatever was asked for.
        ("store", false.into()),
        ("service_tier", "default".into()),
        ("metadata", metadata),
        ("user", body.string("user")?.into()),
        ("safety_identifier", body.string("safety_identifier")?.into()),
        ("prompt_cache_key", body.string("prompt_cache_key")?.into()),
    ])
}

/// An error about the chat a request was turned into, in the words of the request.
fn renamed(mut e: ApiError) -> ApiError {
    for (of_the_chat, own) in [("messages", "input"), ("reasoning_effort", "reasoning.effort"), ("response_format", "text.format")] {
        if e.param.as_deref() == Some(of_the_chat) {
            e.param = Some(own.to_owned());
        }
        e.message = e.message.replace(&format!("`{of_the_chat}`"), &format!("`{own}`"));
    }
    // The members of a format, which have no object of their own here.
    e.message = e.message.replace("response_format.json_schema", "text.format").replace("response_format.", "text.format.");
    e
}

/// A number as it was sent, not as an `f32` is nearest to it.
fn shortest(x: f32) -> Json {
    x.to_string().parse::<f64>().unwrap_or(f64::from(x)).into()
}

fn ask(s: &AppState, body: &[u8]) -> Result<Asked<Responses>, ApiError> {
    let limits = s.limits();
    let mut body = Fields::read_with_schema(body)?;
    let common = Common::read(&body, &limits, &[RESPONSE_FIELDS, limits.grammar.map_or(&[], |_| NATIVE_FIELDS)])?;
    // What it takes is always said; the field only has to be what it should be.
    body.include_usage()?;
    served(&body)?;
    let mut echo = echo(&body)?;
    let logprobs = logprobs(&body)?;
    let budget = body.budget("max_output_tokens")?;
    let parallel = body.boolean("parallel_tool_calls")?.unwrap_or(true);
    let named_only = body.boolean("x_named_tool_only")?.unwrap_or(false);
    let resumable = body.boolean("x_resume_items")?.unwrap_or(false);

    // The chat.
    let mut fields = vec![];
    let mut messages = messages(&mut body, limits.pictures.is_some(), limits.grammar.is_none() && s.config().instruction_updates)?;
    if messages.unfinished && limits.grammar.is_some() {
        let message = "the last item is not complete, and the chat format of this model has no message that the model continues";
        return Err(ApiError::unsupported_parameter("input", message));
    }
    // Codex keeps the items of an answer that it has whole. If the stream broke off behind them it asks for the rest, with
    // them at the end.
    let goes_on = messages.unfinished || limits.grammar.is_none() && messages.ends_in_its_words();
    messages.end_turn(goes_on);
    if let Some(id) = unanswered(&messages.done).first().filter(|_| limits.grammar.is_none()) {
        return invalid(format!("No tool output found for function call {id}."));
    }
    fields.push(("messages", Value::Array(messages.done)));
    let (functions, sent, spaced) = tools(&mut body)?;
    for (name, (of_a_chat, repeated)) in [("tools", (functions, sent)), ("tool_choice", tool_choice(&mut body)?)] {
        fields.push((name, of_a_chat));
        echo.push((name, repeated));
    }
    fields.extend(format(&body)?.map(|format| ("response_format", format)));
    fields.extend(member(&body, "reasoning", "effort")?.map(|effort| ("reasoning_effort", effort.clone())));
    fields.extend(body.take("chat_template_kwargs").map(|kwargs| ("chat_template_kwargs", kwargs)));
    let mut chat = Fields::of(fields.into_iter().map(|(name, value)| (name.to_owned(), value)).collect());
    let mut prompt = conversation(&mut chat, &limits).map_err(renamed)?;
    let max_calls = max_tool_calls(&prompt, parallel);
    let mut rendered = s
        .renderer()
        .render_with_updates(s.tokenizer().as_ref(), &mut prompt, s.engine().info().max_context, s.config().instruction_updates)
        .map_err(renamed)?;
    let constraint = hold(s, &common, &prompt, &mut rendered, max_calls, named_only).map_err(renamed)?;
    let Prompt { tokens, pictures, start, markup } = rendered;

    let generate = GenerateRequest { constraint, pictures, ..s.generate(tokens, budget, logprobs, &common) };
    let p = &generate.sampling;
    for (name, value) in
        [("temperature", p.temperature), ("top_p", p.top_p), ("presence_penalty", p.presence_penalty), ("frequency_penalty", p.frequency_penalty)]
    {
        echo.push((name, shortest(value)));
    }
    let shape = Responses { echo, spaced, resumable, ids: vec![], seed: fresh_seed(), events: 0 };
    let Common { model, stream, stop, logit_bias, .. } = common;
    let reading = Reading { markup, start, max_calls, held: is_held(&prompt), stop: stop.into(), logprobs: logprobs.map(|_| Listing::Texts) };
    Ok(Asked { shape, model, stream, prompts: vec![generate], listed: vec![], logit_bias, n: 1, prediction: vec![], reading, whole_listing: false })
}

pub(crate) async fn responses(received: Received) -> Response {
    answer(received, ask).await
}

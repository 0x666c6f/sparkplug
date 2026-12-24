//! A chat request as `mistral_common` models it after `ChatCompletionRequest.from_openai`.
//!
//! Reading a request mirrors the conversions and the pydantic models of `mistral_common` 2.0.0rc1
//! (`protocol/instruct/{request,messages,chunk,tool_calls,converters}.py`), in the same order, so
//! that a request the reference rejects is rejected here with the same kind of error:
//!
//! 1. every message is converted, in order (role, content, parts, tool calls, reasoning fields);
//! 2. `continue_final_message` marks the last message as a prefix, or fails;
//! 3. every tool is converted;
//! 4. `reasoning_effort`, `tool_choice` and `response_format` are checked.
//!
//! Unknown fields are ignored, as `from_openai` ignores them. Three points differ from it on purpose
//! and are listed in `docs/M3_SERVER_NOTES.md` §3.3: a message-level `"prefix": true` is honoured
//! (API_AND_CLI.md §6.4; `from_openai` drops it, the native model reads it); audio parts are refused as
//! [`ErrorKind::Unsupported`], and so are image parts unless the server has its image encoder open
//! ([`Pictures`]); booleans must be JSON booleans (pydantic also takes `1` and `"true"`).
use super::pyjson::{self, Value};
use super::schema;
use super::{ErrorKind, TemplateError};
use crate::pictures::{PicturePart, Pictures};

type Result<T> = std::result::Result<T, TemplateError>;

fn fail<T>(kind: ErrorKind, message: impl Into<String>) -> Result<T> {
    Err(TemplateError { kind, message: message.into() })
}

/// One part of a message's content.
#[derive(Debug, Clone, PartialEq)]
pub enum Chunk {
    Text(String),
    /// Reasoning text; `closed: false` leaves the `[/THINK]` marker out.
    Think {
        thinking: String,
        closed: bool,
    },
    /// Only in a message of the user and in the result of a tool.
    Picture(PicturePart),
}

/// A message's content: a string or a list of parts.
#[derive(Debug, Clone, PartialEq)]
pub enum Content {
    Text(String),
    Chunks(Vec<Chunk>),
}

impl Content {
    /// Python's truthiness: an empty string and an empty list are both "no content".
    pub fn is_empty(&self) -> bool {
        match self {
            Content::Text(s) => s.is_empty(),
            Content::Chunks(c) => c.is_empty(),
        }
    }

    pub(super) fn has_think(&self) -> bool {
        matches!(self, Content::Chunks(c) if c.iter().any(|c| matches!(c, Chunk::Think { .. })))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// `"null"` when the request gave none, which v13 and later reject.
    pub id: String,
    pub name: String,
    /// The arguments as the client sent them (an object is serialised first).
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    System { content: Content },
    User { content: Content },
    Assistant { content: Option<Content>, tool_calls: Option<Vec<ToolCall>>, prefix: bool },
    Tool { content: Content, tool_call_id: Option<String>, name: Option<String> },
}

impl Message {
    pub fn role(&self) -> &'static str {
        match self {
            Message::System { .. } => "system",
            Message::User { .. } => "user",
            Message::Assistant { .. } => "assistant",
            Message::Tool { .. } => "tool",
        }
    }
}

/// A function tool.
#[derive(Debug, Clone, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: String,
    /// Always an object; rendered with the key order of the request.
    pub parameters: Value,
    /// The arguments of a call always conform to `parameters`. Not part of the prompt.
    pub strict: bool,
    /// It is not shown with the others: the conversation has its definition where it was looked up. No field of a
    /// request says so by itself.
    pub deferred: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ToolChoice {
    /// The model decides. Also the meaning of an absent or null `tool_choice`.
    #[default]
    Auto,
    /// Tools are not rendered.
    None,
    /// `"required"` (or the older `"any"`): the prompt ends with `[TOOL_CALLS]`.
    Required,
    /// The prompt ends with `[TOOL_CALLS] name [ARGS]`.
    Named(String),
}

#[derive(Debug, Clone, PartialEq, Default)]
pub enum ResponseFormat {
    #[default]
    Text,
    /// Any JSON object or array.
    JsonObject,
    /// The schema of a `json_schema` response format, and whether it is said to be `strict`.
    JsonSchema { schema: Value, strict: bool },
}

impl ResponseFormat {
    /// `ResponseFormat.get_schema(SchemaRenderingMode.model_settings)`.
    pub(super) fn settings_schema(&self) -> Option<Value> {
        match self {
            ResponseFormat::Text => None,
            ResponseFormat::JsonObject => Some(pyjson::parse(r#"{"anyOf": [{"type": "object"}, {"type": "array"}]}"#).expect("constant")),
            ResponseFormat::JsonSchema { schema, .. } => Some(schema.clone()),
        }
    }
}

/// The fields of a chat-completions request that decide the prompt.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    pub tools: Option<Vec<Tool>>,
    pub tool_choice: ToolChoice,
    /// One of `mistral_common`'s `ReasoningEffort` names; which of them a model accepts is the
    /// tokenizer's decision ([`super::SettingsBuilder`]).
    pub reasoning_effort: Option<String>,
    pub response_format: ResponseFormat,
}

/// `mistral_common.protocol.instruct.request.ReasoningEffort`.
const REASONING_EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

impl ChatRequest {
    /// A system prompt (optional) and one user message.
    pub fn single_turn(system: Option<&str>, user: &str) -> Self {
        let mut messages = Vec::new();
        if let Some(s) = system {
            messages.push(Message::System { content: Content::Text(s.to_owned()) });
        }
        messages.push(Message::User { content: Content::Text(user.to_owned()) });
        ChatRequest { messages, ..Default::default() }
    }

    /// Reads the body of a `POST /v1/chat/completions`.
    pub fn from_json(body: &str) -> Result<Self> {
        match pyjson::parse(body) {
            Ok(v) => Self::from_value(&v),
            Err(e) => fail(ErrorKind::Malformed, format!("the request is not JSON: {e}")),
        }
    }

    pub fn from_value(request: &Value) -> Result<Self> {
        Self::with_pictures(request, None)
    }

    /// As [`ChatRequest::from_value`], for a model that is served with its image encoder: `pictures` reads those that
    /// the messages of the user and the results of tools have.
    pub(crate) fn with_pictures(request: &Value, pictures: Option<&Pictures>) -> Result<Self> {
        if request.as_object().is_none() {
            return fail(ErrorKind::Malformed, "the request must be an object");
        }
        let Some(raw_messages) = request.get("messages").and_then(Value::as_array) else {
            return fail(ErrorKind::Malformed, "messages must be a list");
        };
        pictures.map_or(Ok(()), |p| p.count(raw_messages))?;
        let mut messages = raw_messages.iter().map(|m| message(m, pictures)).collect::<Result<Vec<_>>>()?;

        match request.get("continue_final_message") {
            None | Some(Value::Bool(false)) => {}
            Some(Value::Bool(true)) => match messages.last_mut() {
                Some(Message::Assistant { prefix, .. }) => *prefix = true,
                _ => return fail(ErrorKind::InvalidMessageStructure, "continue_final_message=True requires final message to be an assistant."),
            },
            Some(other) => return fail(ErrorKind::Malformed, format!("continue_final_message must be a boolean, got {}", other.type_name())),
        }

        let tools = match request.get("tools") {
            None | Some(Value::Null) => None,
            Some(Value::Array(items)) => Some(items.iter().map(tool).collect::<Result<Vec<_>>>()?),
            Some(other) => return fail(ErrorKind::Malformed, format!("tools must be a list, got {}", other.type_name())),
        };

        let reasoning_effort = match request.get("reasoning_effort") {
            None | Some(Value::Null) => None,
            Some(Value::Str(s)) if REASONING_EFFORTS.contains(&s.as_str()) => Some(s.clone()),
            Some(_) => return fail(ErrorKind::Malformed, format!("reasoning_effort must be one of {REASONING_EFFORTS:?}")),
        };
        let tool_choice = match request.get("tool_choice") {
            None | Some(Value::Null) => ToolChoice::Auto,
            Some(Value::Str(s)) => match s.as_str() {
                "auto" => ToolChoice::Auto,
                "none" => ToolChoice::None,
                "required" | "any" => ToolChoice::Required,
                other => return fail(ErrorKind::Malformed, format!("tool_choice {other:?} is not auto, none, required or a named function")),
            },
            Some(choice @ Value::Object(_)) => {
                function_type(choice, "tool_choice")?;
                match choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) {
                    Some(name) => ToolChoice::Named(name.to_owned()),
                    None => return fail(ErrorKind::Malformed, "tool_choice.function.name must be a string"),
                }
            }
            Some(other) => return fail(ErrorKind::Malformed, format!("tool_choice must be a string or an object, got {}", other.type_name())),
        };
        let response_format = match request.get("response_format") {
            None | Some(Value::Null) => ResponseFormat::Text,
            Some(format @ Value::Object(_)) => response_format(format)?,
            Some(other) => return fail(ErrorKind::Malformed, format!("response_format must be an object, got {}", other.type_name())),
        };
        Ok(ChatRequest { messages, tools, tool_choice, reasoning_effort, response_format })
    }
}

/// `type` of a tool, a tool call or a named tool choice: absent means `function`, anything else is refused.
fn function_type(v: &Value, what: &str) -> Result<()> {
    match v.get("type") {
        None => Ok(()),
        Some(Value::Str(s)) if s == "function" => Ok(()),
        Some(_) => fail(ErrorKind::Malformed, format!("{what}.type must be \"function\"")),
    }
}

fn message(m: &Value, pictures: Option<&Pictures>) -> Result<Message> {
    if m.as_object().is_none() {
        return fail(ErrorKind::Malformed, format!("a message must be an object, got {}", m.type_name()));
    }
    match m.get("role").and_then(Value::as_str) {
        Some("user") => {
            let Some(raw) = m.get("content") else { return fail(ErrorKind::InvalidRequest, "content must be provided for user messages.") };
            let content = required_content(raw, "user", pictures)?;
            no_think(&content, "user")?;
            Ok(Message::User { content })
        }
        // OpenAI's `developer` role is a system message.
        Some("system" | "developer") => {
            let Some(raw) = m.get("content") else { return fail(ErrorKind::InvalidRequest, "content must be provided for system messages.") };
            Ok(Message::System { content: required_content(raw, "system", None)? })
        }
        Some("assistant") => assistant(m),
        Some("tool") => {
            let Some(id) = m.get("tool_call_id") else { return fail(ErrorKind::InvalidRequest, "tool_call_id must be provided for tool messages.") };
            let Some(raw) = m.get("content") else { return fail(ErrorKind::InvalidRequest, "content must be provided for tool messages.") };
            let content = required_content(raw, "tool", pictures)?;
            no_think(&content, "tool")?;
            let tool_call_id = optional_string(id, "tool_call_id")?;
            let name = optional_string(m.get("name").unwrap_or(&Value::Null), "name")?;
            Ok(Message::Tool { content, tool_call_id, name })
        }
        _ => fail(ErrorKind::Malformed, format!("Unknown message role: {}", m.get("role").map(pyjson::dumps).unwrap_or_else(|| "None".into()))),
    }
}

fn optional_string(v: &Value, what: &str) -> Result<Option<String>> {
    match v {
        Value::Null => Ok(None),
        Value::Str(s) => Ok(Some(s.clone())),
        other => fail(ErrorKind::Malformed, format!("{what} must be a string, got {}", other.type_name())),
    }
}

fn no_think(content: &Content, role: &str) -> Result<()> {
    if content.has_think() {
        return fail(ErrorKind::Malformed, format!("ThinkChunk cannot be used in {role} message."));
    }
    Ok(())
}

/// Content of a user, system or tool message: a string or a list of parts, never null.
fn required_content(raw: &Value, role: &str, pictures: Option<&Pictures>) -> Result<Content> {
    match content(raw, pictures)? {
        Some(c) => Ok(c),
        None => fail(ErrorKind::Malformed, format!("the content of a {role} message must be a string or a list of parts")),
    }
}

fn content(raw: &Value, pictures: Option<&Pictures>) -> Result<Option<Content>> {
    match raw {
        Value::Null => Ok(None),
        Value::Str(s) => Ok(Some(Content::Text(s.clone()))),
        Value::Array(parts) => Ok(Some(Content::Chunks(parts.iter().map(|part| chunk(part, pictures)).collect::<Result<Vec<_>>>()?))),
        other => fail(ErrorKind::Malformed, format!("Unknown content type: {}", other.type_name())),
    }
}

fn chunk(part: &Value, pictures: Option<&Pictures>) -> Result<Chunk> {
    if part.as_object().is_none() {
        return fail(ErrorKind::InvalidRequest, format!("Content chunk must be a mapping, got {}.", part.type_name()));
    }
    let kind = match part.get("type") {
        None | Some(Value::Null) => return fail(ErrorKind::Malformed, "Content chunk must have a type field."),
        Some(Value::Str(s)) => s.as_str(),
        Some(other) => return fail(ErrorKind::Malformed, format!("{} is not a valid content chunk type", pyjson::dumps(other))),
    };
    match kind {
        "text" => match part.get("text") {
            Some(Value::Str(s)) => Ok(Chunk::Text(s.clone())),
            _ => fail(ErrorKind::Malformed, "a text chunk needs a string `text`"),
        },
        "thinking" => {
            let Some(Value::Str(thinking)) = part.get("thinking") else { return fail(ErrorKind::Malformed, "a thinking chunk needs a string `thinking`") };
            let closed = match part.get("closed") {
                None => true,
                Some(Value::Bool(b)) => *b,
                Some(_) => return fail(ErrorKind::Malformed, "`closed` of a thinking chunk must be a boolean"),
            };
            Ok(Chunk::Think { thinking: thinking.clone(), closed })
        }
        "image_url" | "image" if pictures.is_some() => pictures.map_or_else(|| fail(ErrorKind::Unsupported, kind), |p| p.read(part)).map(Chunk::Picture),
        "image_url" | "image" | "input_audio" | "audio_url" | "audio" | "file" => {
            fail(ErrorKind::Unsupported, format!("{kind} content parts are not served: text only"))
        }
        other => fail(ErrorKind::Malformed, format!("'{other}' is not a valid content chunk type")),
    }
}

fn assistant(m: &Value) -> Result<Message> {
    let tool_calls = match m.get("tool_calls") {
        None | Some(Value::Null) => None,
        Some(Value::Array(calls)) => Some(calls.iter().map(tool_call).collect::<Result<Vec<_>>>()?),
        Some(other) => return fail(ErrorKind::Malformed, format!("tool_calls must be a list, got {}", other.type_name())),
    };
    let mut content = content(m.get("content").unwrap_or(&Value::Null), None)?;

    // `reasoning` (vLLM) and `reasoning_content` (SGLang) are the same field; an empty one is absent.
    let field = |name: &str| match m.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Str(s)) => Ok(Some(s.as_str())),
        Some(other) => fail(ErrorKind::Malformed, format!("{name} must be a string, got {}", other.type_name())),
    };
    let thinking = match (field("reasoning_content")?, field("reasoning")?) {
        (None, r) => r,
        (rc, None) => rc,
        (Some(rc), Some(r)) if rc == r => Some(r),
        _ => return fail(ErrorKind::Malformed, "`reasoning_content` and `reasoning` should be equal."),
    };
    if let Some(thinking) = thinking.filter(|t| !t.is_empty()) {
        if content.as_ref().is_some_and(Content::has_think) {
            return fail(
                ErrorKind::InvalidAssistantMessage,
                "Message cannot have both thinking chunks in `content` and a top-level `reasoning` or `reasoning_content` field.",
            );
        }
        let think = Chunk::Think { thinking: thinking.to_owned(), closed: true };
        content = Some(Content::Chunks(match content {
            None => vec![think],
            Some(Content::Text(text)) => vec![think, Chunk::Text(text)],
            Some(Content::Chunks(mut chunks)) => {
                chunks.insert(0, think);
                chunks
            }
        }));
    }
    let prefix = match m.get("prefix") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(other) => return fail(ErrorKind::Malformed, format!("prefix must be a boolean, got {}", other.type_name())),
    };
    Ok(Message::Assistant { content, tool_calls, prefix })
}

fn tool_call(call: &Value) -> Result<ToolCall> {
    if call.as_object().is_none() {
        return fail(ErrorKind::Malformed, format!("a tool call must be an object, got {}", call.type_name()));
    }
    let id = match call.get("id") {
        None => "null".to_owned(),
        Some(Value::Str(s)) => s.clone(),
        Some(other) => return fail(ErrorKind::Malformed, format!("the id of a tool call must be a string, got {}", other.type_name())),
    };
    function_type(call, "tool call")?;
    let Some(function @ Value::Object(_)) = call.get("function") else { return fail(ErrorKind::Malformed, "a tool call needs a `function` object") };
    let Some(Value::Str(name)) = function.get("name") else { return fail(ErrorKind::Malformed, "the function of a tool call needs a string `name`") };
    let arguments = match function.get("arguments") {
        None => return fail(ErrorKind::Malformed, "the function of a tool call needs `arguments`"),
        Some(Value::Null) => "{}".to_owned(),
        Some(Value::Str(s)) => s.clone(),
        Some(object @ Value::Object(_)) => pyjson::dumps(object),
        Some(other) => return fail(ErrorKind::Malformed, format!("arguments must be a string or an object, got {}", other.type_name())),
    };
    Ok(ToolCall { id, name: name.clone(), arguments })
}

fn tool(t: &Value) -> Result<Tool> {
    if t.as_object().is_none() {
        return fail(ErrorKind::Malformed, format!("a tool must be an object, got {}", t.type_name()));
    }
    let Some(function @ Value::Object(_)) = t.get("function") else { return fail(ErrorKind::Malformed, "a tool needs a `function` object") };
    let Some(Value::Str(name)) = function.get("name") else { return fail(ErrorKind::Malformed, "the function of a tool needs a string `name`") };
    let description = match function.get("description") {
        None | Some(Value::Null) => String::new(),
        Some(Value::Str(s)) => s.clone(),
        Some(other) => return fail(ErrorKind::Malformed, format!("the description of a tool must be a string, got {}", other.type_name())),
    };
    let parameters = match function.get("parameters") {
        None | Some(Value::Null) => Value::Object(Vec::new()),
        Some(object @ Value::Object(_)) => object.clone(),
        Some(other) => return fail(ErrorKind::Malformed, format!("the parameters of a tool must be an object, got {}", other.type_name())),
    };
    let strict = strict(function)?;
    function_type(t, "tool")?;
    Ok(Tool { name: name.clone(), description, parameters, strict, deferred: false })
}

/// Whether the function of a tool is `strict`.
pub(super) fn strict(function: &Value) -> Result<bool> {
    match function.get("strict") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(strict)) => Ok(*strict),
        Some(other) => fail(ErrorKind::Malformed, format!("strict must be a boolean, got {}", other.type_name())),
    }
}

/// Reads a `response_format`. Without a type it is a text.
pub(crate) fn response_format(format: &Value) -> Result<ResponseFormat> {
    let kind = match format.get("type") {
        None => "text",
        Some(Value::Str(s)) if matches!(s.as_str(), "text" | "json_object" | "json_schema") => s.as_str(),
        Some(_) => return fail(ErrorKind::Malformed, "response_format.type must be text, json_object or json_schema"),
    };
    // The `JsonSchema` model is validated whenever the field is present, whatever the type.
    let schema = match format.get("json_schema") {
        None | Some(Value::Null) => None,
        Some(js @ Value::Object(_)) => {
            if !matches!(js.get("name"), Some(Value::Str(_))) {
                return fail(ErrorKind::Malformed, "response_format.json_schema.name must be a string");
            }
            if !matches!(js.get("description"), None | Some(Value::Null | Value::Str(_))) {
                return fail(ErrorKind::Malformed, "response_format.json_schema.description must be a string");
            }
            if !matches!(js.get("strict"), None | Some(Value::Null | Value::Bool(_))) {
                return fail(ErrorKind::Malformed, "response_format.json_schema.strict must be a boolean");
            }
            let Some(custom @ Value::Object(_)) = js.get("schema").or_else(|| js.get("custom_schema")) else {
                return fail(ErrorKind::Malformed, "response_format.json_schema.schema must be an object");
            };
            if let Err(fault) = schema::check(custom) {
                return fail(ErrorKind::Malformed, format!("response_format.json_schema.schema is not a valid Draft 7 JSON Schema: {fault}"));
            }
            Some(ResponseFormat::JsonSchema { schema: custom.clone(), strict: js.get("strict") == Some(&Value::Bool(true)) })
        }
        Some(other) => return fail(ErrorKind::Malformed, format!("response_format.json_schema must be an object, got {}", other.type_name())),
    };
    match (kind, schema) {
        ("json_schema", Some(schema)) => Ok(schema),
        ("json_schema", None) => fail(ErrorKind::Malformed, "Response format `json_schema` must define the schema"),
        ("json_object", _) => Ok(ResponseFormat::JsonObject),
        _ => Ok(ResponseFormat::Text),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(body: &str) -> Result<ChatRequest> {
        ChatRequest::from_json(body)
    }

    fn kind(body: &str) -> ErrorKind {
        read(body).unwrap_err().kind
    }

    #[test]
    fn a_message_level_prefix_is_honoured() {
        let flag = read(r#"{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a", "prefix": true}]}"#).unwrap();
        let field = read(r#"{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}], "continue_final_message": true}"#).unwrap();
        assert!(matches!(flag.messages[1], Message::Assistant { prefix: true, .. }));
        assert_eq!(flag, field);
        let neither =
            read(r#"{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a", "prefix": null}], "continue_final_message": false}"#)
                .unwrap();
        assert!(matches!(neither.messages[1], Message::Assistant { prefix: false, .. }));
        assert_eq!(kind(r#"{"messages": [{"role": "user", "content": "u"}], "continue_final_message": true}"#), ErrorKind::InvalidMessageStructure);
    }

    #[test]
    fn media_parts_are_unsupported_rather_than_malformed() {
        for part in ["image_url", "image", "input_audio", "audio_url", "audio", "file"] {
            let body = format!(r#"{{"messages": [{{"role": "user", "content": [{{"type": "text", "text": "look"}}, {{"type": "{part}"}}]}}]}}"#);
            assert_eq!(kind(&body), ErrorKind::Unsupported, "{part}");
        }
        assert_eq!(kind(r#"{"messages": [{"role": "user", "content": [{"type": "hologram"}]}]}"#), ErrorKind::Malformed);
    }

    #[test]
    fn booleans_are_json_booleans() {
        // pydantic would take 1 and "true" for a boolean; a JSON API should not.
        assert_eq!(kind(r#"{"messages": [{"role": "user", "content": "u"}], "continue_final_message": 0}"#), ErrorKind::Malformed);
        assert_eq!(kind(r#"{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a", "prefix": "true"}]}"#), ErrorKind::Malformed);
        assert_eq!(
            kind(r#"{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": [{"type": "thinking", "thinking": "r", "closed": 1}]}]}"#),
            ErrorKind::Malformed
        );
    }

    #[test]
    fn the_conversions_of_from_openai() {
        let r = read(
            r#"{"model": "m", "stream": true, "messages": [
                {"role": "developer", "content": "rules"},
                {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "name": "ignored"},
                {"role": "assistant", "reasoning": "why", "content": "x", "tool_calls": [
                    {"function": {"name": "f", "arguments": null}},
                    {"id": "c2", "type": "function", "function": {"name": "g", "arguments": {"k": 1.0}}}]},
                {"role": "tool", "tool_call_id": "c2", "content": "r", "name": "g"}],
              "tools": [{"function": {"name": "f"}}], "reasoning_effort": "low", "tool_choice": "any", "response_format": {"type": "json_object"}}"#,
        )
        .unwrap();
        assert_eq!(r.messages[0], Message::System { content: Content::Text("rules".into()) });
        assert_eq!(r.messages[1], Message::User { content: Content::Chunks(vec![Chunk::Text("a".into()), Chunk::Text("b".into())]) });
        let Message::Assistant { content, tool_calls, prefix } = &r.messages[2] else { panic!("an assistant message") };
        assert_eq!(content, &Some(Content::Chunks(vec![Chunk::Think { thinking: "why".into(), closed: true }, Chunk::Text("x".into())])));
        let calls = tool_calls.as_ref().unwrap();
        assert_eq!(calls[0], ToolCall { id: "null".into(), name: "f".into(), arguments: "{}".into() });
        assert_eq!(calls[1], ToolCall { id: "c2".into(), name: "g".into(), arguments: "{\"k\": 1.0}".into() });
        assert!(!prefix);
        assert_eq!(r.messages[3], Message::Tool { content: Content::Text("r".into()), tool_call_id: Some("c2".into()), name: Some("g".into()) });
        assert_eq!(
            r.tools,
            Some(vec![Tool { name: "f".into(), description: String::new(), parameters: Value::Object(Vec::new()), strict: false, deferred: false }])
        );
        assert_eq!((r.reasoning_effort.as_deref(), &r.tool_choice, &r.response_format), (Some("low"), &ToolChoice::Required, &ResponseFormat::JsonObject));
    }

    #[test]
    fn the_two_reasoning_fields_are_one() {
        let both = |a: &str, b: &str| {
            format!(
                r#"{{"messages": [{{"role": "user", "content": "u"}}, {{"role": "assistant", "content": "x", "reasoning": {a}, "reasoning_content": {b}}}]}}"#
            )
        };
        assert!(read(&both("\"r\"", "\"r\"")).is_ok());
        assert!(read(&both("\"r\"", "null")).is_ok());
        assert_eq!(kind(&both("\"r\"", "\"s\"")), ErrorKind::Malformed);
        // An empty field is no field: the content stays a plain string.
        let empty = read(&both("\"\"", "null")).unwrap();
        assert!(matches!(&empty.messages[1], Message::Assistant { content: Some(Content::Text(t)), .. } if t == "x"));
        let twice =
            r#"{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "reasoning": "r", "content": [{"type": "thinking", "thinking": "t"}]}]}"#;
        assert_eq!(kind(twice), ErrorKind::InvalidAssistantMessage);
    }

    #[test]
    fn missing_fields_are_told_from_wrong_ones() {
        assert_eq!(kind(r#"{"messages": [{"role": "user"}]}"#), ErrorKind::InvalidRequest);
        assert_eq!(kind(r#"{"messages": [{"role": "user", "content": null}]}"#), ErrorKind::Malformed);
        assert_eq!(kind(r#"{"messages": [{"role": "tool", "content": "r"}]}"#), ErrorKind::InvalidRequest);
        assert_eq!(kind(r#"{"messages": [{"role": "narrator", "content": "x"}]}"#), ErrorKind::Malformed);
        assert_eq!(kind(r#"{"messages": "hello"}"#), ErrorKind::Malformed);
        assert_eq!(kind(r#"{"messages": [{"role": "user", "content": "u"}], "reasoning_effort": "extreme"}"#), ErrorKind::Malformed);
    }
}

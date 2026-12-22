//! The chat formats of the stock models that do not speak Mistral's (`sparkplug_core::ChatDialect`):
//! Muse-Glimmer's and Qwen4's, for text.
//!
//! A [`Request`] is what an OpenAI-compatible client sends, as far as a prompt is made of it. A
//! [`ChatFormat`] renders it to a [`Prompt`]: control tokens by name, and texts that are tokenised one
//! by one. So nothing a user writes becomes a control token, whatever it spells.
//!
//! The arbiters are the models' own renderers: Muse-Glimmer's `chat_template.jinja` run by transformers,
//! and `encoding_qwen4.py`. `tests/chat.rs` compares texts and ids with theirs. What this version does not
//! render (media, for which the artifacts have no weights, and a few extensions of the templates) is
//! refused by name and never left out in silence.
pub mod json;
mod muse;
mod qwen4;

use std::fmt;

use serde_json::Value;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_core::TokenId;

use json::Json;

/// Why a request has no prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatError(pub String);

impl fmt::Display for ChatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ChatError {}

fn fail<T>(why: impl Into<String>) -> Result<T, ChatError> {
    Err(ChatError(why.into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    MuseGlimmer,
    Qwen4,
}

impl ChatFormat {
    /// The format of an artifact's model, by its parameters. `None` for the models of
    /// `sparkplug_core::ChatDialect`.
    pub fn of(store: &dyn WeightStore) -> Option<ChatFormat> {
        let p: Value = serde_json::from_slice(store.metadata(MetaKind::Params)?).ok()?;
        match (p["block"]["kind"].as_str(), p["sparkplug_arch"].as_str()) {
            (Some(crate::convert::muse::KIND), _) => Some(ChatFormat::MuseGlimmer),
            (_, Some("qwen4_moe" | "tiny_qwen4")) => Some(ChatFormat::Qwen4),
            _ => None,
        }
    }

    pub fn render(self, r: &Request) -> Result<Prompt, ChatError> {
        if r.messages.is_empty() {
            return fail("a request without messages");
        }
        match self {
            ChatFormat::MuseGlimmer => muse::render(r),
            ChatFormat::Qwen4 => qwen4::render(r),
        }
    }
}

/// The part of a chat-completion request that a prompt is made of.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Request {
    /// As in OpenAI's API; an assistant message may have a `reasoning_content` (or `reasoning`).
    pub messages: Vec<Json>,
    pub tools: Vec<Json>,
    /// Muse-Glimmer's system message quotes a JSON schema given here. Qwen4's format has no place for one.
    pub response_format: Option<Json>,
    /// The model's default without one: `xhigh` for Muse-Glimmer, `high` for Qwen4.
    pub reasoning_effort: Option<String>,
    /// Qwen4 only: `false` is the effort `off`.
    pub enable_thinking: Option<bool>,
    /// Qwen4 only: `false` leaves out the reasoning of the turns before the last user message.
    pub preserve_thinking: Option<bool>,
    /// The date (`2026-12-22`) that Muse-Glimmer's system message names, if any. transformers names
    /// today's unless it is told another.
    pub current_date: Option<String>,
    /// Whether the prompt goes on to where the model's next turn starts.
    pub add_generation_prompt: bool,
}

impl Request {
    /// Reads a chat-completion request, whose answer comes next. The fields that OpenAI's API does not
    /// have are looked for in `chat_template_kwargs`, where vLLM takes them; one that is not known there
    /// is refused, since it would change the prompt of a server that knows it.
    pub fn from_json(text: &str) -> Result<Request, ChatError> {
        let v = Json::parse(text).map_err(|e| ChatError(format!("the request is not JSON: {e}")))?;
        let mut r = Request { add_generation_prompt: true, ..Request::default() };
        let list = |key: &str| match v.get(key) {
            None | Some(Json::Null) => Ok(Vec::new()),
            Some(Json::List(l)) => Ok(l.clone()),
            Some(_) => fail(format!("`{key}` is not a list")),
        };
        (r.messages, r.tools) = (list("messages")?, list("tools")?);
        r.response_format = v.get("response_format").cloned();
        let extra = match v.get("chat_template_kwargs") {
            None | Some(Json::Null) => &[][..],
            Some(Json::Object(members)) => members,
            Some(_) => return fail("`chat_template_kwargs` is not an object"),
        };
        let effort = v.get("reasoning_effort").map(|e| ("reasoning_effort", e));
        for (key, value) in effort.into_iter().chain(extra.iter().map(|(k, v)| (k.as_str(), v))) {
            match (key, value) {
                (_, Json::Null) => {}
                ("reasoning_effort", Json::Str(s)) => r.reasoning_effort = Some(s.clone()),
                ("current_date", Json::Str(s)) => r.current_date = Some(s.clone()),
                ("enable_thinking", Json::Bool(b)) => r.enable_thinking = Some(*b),
                ("preserve_thinking", Json::Bool(b)) => r.preserve_thinking = Some(*b),
                ("add_generation_prompt", Json::Bool(b)) => r.add_generation_prompt = *b,
                _ => return fail(format!("`{key}` {} is not known here", value.dump())),
            }
        }
        Ok(r)
    }
}

/// One piece of a prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Segment {
    /// A control token, by name.
    Control(&'static str),
    /// A text that is tokenised alone. Never empty.
    Text(String),
}

/// A prompt, before the vocabulary turns it into ids.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Prompt {
    pub segments: Vec<Segment>,
}

impl Prompt {
    fn control(&mut self, name: &'static str) {
        self.segments.push(Segment::Control(name));
    }

    /// A text of its own: no token spans it and what is before or after it.
    fn text(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.is_empty() {
            self.segments.push(Segment::Text(text));
        }
    }

    /// More of the text before it, if that is one.
    fn more(&mut self, text: &str) {
        match self.segments.last_mut() {
            Some(Segment::Text(t)) => t.push_str(text),
            _ => self.text(text),
        }
    }

    /// The ids. An error names a control token that the tokenizer does not have.
    pub fn tokens(&self, tokenizer: &dyn Tokenizer) -> Result<Vec<TokenId>, ChatError> {
        let mut ids = Vec::new();
        for s in &self.segments {
            match s {
                Segment::Control(name) => ids.push(tokenizer.special(name).ok_or_else(|| ChatError(format!("the tokenizer has no {name}")))?),
                Segment::Text(text) => tokenizer.encode(text, &mut ids),
            }
        }
        Ok(ids)
    }
}

/// The prompt as one text, control tokens by name.
impl fmt::Display for Prompt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.segments.iter().try_for_each(|s| match s {
            Segment::Control(name) => f.write_str(name),
            Segment::Text(text) => f.write_str(text),
        })
    }
}

/// The role of a message.
fn role(m: &Json) -> Result<&str, ChatError> {
    m.get("role").and_then(Json::as_str).ok_or_else(|| ChatError(format!("a message without a role: {}", m.dump())))
}

/// The texts of a message's content: one for a string, one per part of a list. `kinds` are the types of
/// a text part; any other part is refused.
fn texts<'a>(m: &'a Json, kinds: &[&str]) -> Result<Vec<&'a str>, ChatError> {
    let parts = match m.get("content") {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(Json::Str(s)) => return Ok(vec![s]),
        Some(Json::List(parts)) => parts,
        Some(v) => return fail(format!("a content that is neither a text nor a list of parts: {}", v.dump())),
    };
    let text = |p: &'a Json| match (p, p.get("type").and_then(Json::as_str)) {
        (Json::Str(s), _) => Ok(s.as_str()),
        (_, Some(t)) if kinds.contains(&t) => p.get("text").and_then(Json::as_str).ok_or_else(|| ChatError(format!("a {t} part without a text"))),
        (_, Some(t)) => fail(format!("a content part of type {t}: the artifact holds the text model alone")),
        _ => fail(format!("a content part without a type: {}", p.dump())),
    };
    parts.iter().map(text).collect()
}

/// The name and the arguments of a tool call: `{"function": {…}}`, or the function itself.
fn call(c: &Json) -> Result<(&str, Option<&Json>), ChatError> {
    let f = c.get("function").filter(|f| matches!(f, Json::Object(_))).unwrap_or(c);
    match f.get("name").and_then(Json::as_str) {
        Some(name) => Ok((name, f.get("arguments"))),
        None => fail(format!("a tool call without a name: {}", c.dump())),
    }
}

/// A list member of a message, empty if it is missing or null.
fn list<'a>(m: &'a Json, key: &str) -> Result<&'a [Json], ChatError> {
    match m.get(key) {
        None | Some(Json::Null) => Ok(&[]),
        Some(Json::List(l)) => Ok(l),
        Some(v) => fail(format!("`{key}` is not a list: {}", v.dump())),
    }
}

//! Prompt rendering: the Tekken v15 chat template of API_AND_CLI.md §6.4.
//!
//! The grammar in the documentation is a transcription; the binding definition is what
//! `mistral_common` renders (T-TOK, SPEC §9.3). This module follows `mistral_common` 2.0.0rc1 step
//! by step, and `tests/ttok.rs` holds it to the golden corpus in `tests/golden/ttok/`:
//!
//! 1. [`ChatRequest::from_json`] reads a request as `ChatCompletionRequest.from_openai` does;
//! 2. neighbouring messages of one role are merged, tool-call arguments re-serialised, tool results
//!    put in call order (`InstructRequestNormalizerV15`);
//! 3. the model settings are built from the tokenizer's settings builder ([`SettingsBuilder`]);
//! 4. the conversation and the tools are validated (`MistralRequestValidatorV15`, `test` mode);
//! 5. the prompt is laid out as control tokens and text ([`Rendered`]), as
//!    `InstructTokenizerV15.encode_instruct` does;
//! 6. `tool_choice` is applied. `mistral_common` ignores it; the rule is sparkplug's (§6.5).
//!
//! A [`Rendered`] prompt is independent of the vocabulary: [`Rendered::tokens`] turns it into ids
//! with any [`Tokenizer`]. Every text segment is tokenised on its own, so a merge never crosses a
//! control token or the boundary between two segments.
//!
//! Known, deliberate differences from the reference are listed in `docs/M3_SERVER_NOTES.md` §3.3.
//!
//! Models that do not speak Mistral's dialect are served through [`ChatFormat`]: their prompts are laid
//! out by a renderer the server is given, their answers are read here.
mod calls;
mod format;
mod muse;
mod normalize;
pub mod pyjson;
mod qwen4;
mod request;
mod schema;

use std::fmt;

use sparkplug_core::ids::TokenId;
use sparkplug_core::picture::{run_tokens, Picture};
use sparkplug_core::tokenizer::Tokenizer;

pub use calls::Signatures;
pub(crate) use format::is_media;
pub use format::{ChatFormat, Grammar, Request as NativeRequest};
pub(crate) use request::response_format;
pub use request::{ChatRequest, Chunk, Content, Message, ResponseFormat, Tool, ToolCall, ToolChoice};

use normalize::Agg;
use pyjson::Value;

pub use crate::pictures::{read_picture, PicturePart};

/// Why a request cannot be rendered. Apart from the last four, each kind is one exception class of
/// `mistral_common`, so that a rejection can be compared with the reference's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// The request does not have the shape of a chat request: pydantic's `ValidationError`, or the
    /// `ValueError` of `from_openai` (unknown role, unknown content type).
    Malformed,
    /// `InvalidRequestException`: a required field is missing, or a model setting is refused.
    InvalidRequest,
    /// `InvalidMessageStructureException`: the order of the messages, or tool calls and results that do not pair.
    InvalidMessageStructure,
    /// `InvalidSystemPromptException`.
    InvalidSystemPrompt,
    /// `InvalidAssistantMessageException`.
    InvalidAssistantMessage,
    /// `InvalidToolMessageException`.
    InvalidToolMessage,
    /// `InvalidFunctionCallException`: a tool call without a usable id or name.
    InvalidFunctionCall,
    /// `InvalidToolException`: a tool whose name is not `[a-zA-Z0-9_-]{1,64}`.
    InvalidTool,
    /// `InvalidToolSchemaException`: tool parameters that are not a Draft 7 JSON Schema.
    InvalidToolSchema,
    /// Well formed, but not served: an image or audio part, arguments nested too deeply.
    Unsupported,
    /// Well formed, but nothing the chat format of the model has.
    Unserved,
    /// Well formed and served, but not now: other requests have the memory it needs.
    Busy,
    /// The tokenizer lacks a control token the prompt needs.
    Tokenizer,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateError {
    pub kind: ErrorKind,
    pub message: String,
}

impl fmt::Display for TemplateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TemplateError {}

type Result<T> = std::result::Result<T, TemplateError>;

fn fail<T>(kind: ErrorKind, message: impl Into<String>) -> Result<T> {
    Err(TemplateError { kind, message: message.into() })
}

/// One piece of a rendered prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Segment {
    /// A control token, by name (`<s>`, `[INST]`, …).
    Special(&'static str),
    /// Text that is tokenised on its own. Never empty.
    Text(String),
    /// A picture: a run of `[IMG]`, `[IMG_BREAK]` and `[IMG_END]`.
    Picture(PicturePart),
}

/// A prompt before tokenisation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Rendered {
    pub segments: Vec<Segment>,
}

impl Rendered {
    fn special(&mut self, name: &'static str) {
        self.segments.push(Segment::Special(name));
    }

    /// Encoding the empty string yields no token, so an empty text leaves no segment.
    fn text(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.is_empty() {
            self.segments.push(Segment::Text(text));
        }
    }

    /// More of the text before it, if that is one: they are tokenised together.
    fn more(&mut self, text: &str) {
        match self.segments.last_mut() {
            Some(Segment::Text(before)) => before.push_str(text),
            _ => self.text(text),
        }
    }

    fn wrapped(&mut self, open: &'static str, text: impl Into<String>, close: &'static str) {
        self.special(open);
        self.text(text);
        self.special(close);
    }

    /// The fewest tokens the prompt can be, if none stands for more than `longest` bytes of text.
    pub fn at_least(&self, longest: usize) -> usize {
        let tokens = |segment: &Segment| match segment {
            Segment::Special(_) => 1,
            Segment::Text(text) => text.len().div_ceil(longest),
            Segment::Picture(p) => run_tokens((p.rows, p.columns)),
        };
        self.segments.iter().map(tokens).sum()
    }

    /// The token ids of the prompt. Fails if the tokenizer lacks one of the control tokens.
    pub fn tokens(&self, tokenizer: &dyn Tokenizer) -> Result<Vec<TokenId>> {
        Self::encode(&self.segments, tokenizer)
    }

    fn encode(segments: &[Segment], tokenizer: &dyn Tokenizer) -> Result<Vec<TokenId>> {
        let special = |name: &str| match tokenizer.special(name) {
            Some(id) => Ok(id),
            None => fail(ErrorKind::Tokenizer, format!("the tokenizer has no {name} token")),
        };
        let mut ids = Vec::new();
        for segment in segments {
            match segment {
                Segment::Special(name) => ids.push(special(name)?),
                Segment::Text(text) => tokenizer.encode(text, &mut ids),
                Segment::Picture(p) => {
                    ids.extend(p.run([special("[IMG]")?, special("[IMG_BREAK]")?, special("[IMG_END]")?]));
                }
            }
        }
        Ok(ids)
    }

    /// Only cut between final segments. In particular, text joined by `more` must stay together.
    fn balanced_cut(&self) -> Option<usize> {
        let bytes = |segment: &Segment| match segment {
            Segment::Text(text) => Some(text.len()),
            Segment::Special(_) => Some(0),
            Segment::Picture(_) => None,
        };
        let total = self.segments.iter().map(bytes).sum::<Option<usize>>()?;
        // Each side needs enough work to pay for a thread, even if the helper gets a slower core.
        let minimum = (64 << 10).max(total.div_ceil(3));
        if total < 2 * minimum {
            return None;
        }
        let (mut left, mut best, mut cut) = (0, 0, 0);
        for (i, segment) in self.segments.iter().enumerate() {
            left += bytes(segment)?;
            let right = total - left;
            if left.min(right) > best {
                best = left.min(right);
                cut = i + 1;
            }
            if left >= right {
                break;
            }
        }
        (best >= minimum).then_some(cut)
    }

    /// Only help a lone reader. Never wait for a permit or queue work on the same blocking pool.
    pub(crate) fn parallel_tokens(&self, tokenizer: &dyn Tokenizer, readers: &tokio::sync::Semaphore) -> Option<Result<Vec<TokenId>>> {
        if !tokenizer.independent_segments() {
            return None;
        }
        let (head, tail) = self.segments.split_at(self.balanced_cut()?);
        // Claim the idle permits atomically. Keep only the helper's permit before starting work.
        let mut spare = readers.try_acquire_many((crate::LARGE_BODIES - 1) as u32).ok()?;
        let _helper = spare.split(1)?;
        drop(spare);
        std::thread::scope(|scope| {
            let other = std::thread::Builder::new().spawn_scoped(scope, || Self::encode(tail, tokenizer)).ok()?;
            let first = Self::encode(head, tokenizer);
            let second = other.join();
            // Serial encoding would never reach the tail after a head error.
            Some(first.and_then(|mut ids| {
                ids.extend(second.unwrap_or_else(|panic| std::panic::resume_unwind(panic))?);
                Ok(ids)
            }))
        })
    }

    /// The pictures of the prompt, and where in `tokens`, which are its own, the run of each begins.
    pub fn pictures(&self, tokenizer: &dyn Tokenizer, tokens: &[TokenId]) -> Vec<Picture> {
        let mut pictures = vec![];
        let mut from = 0;
        for segment in &self.segments {
            let Segment::Picture(p) = segment else { continue };
            // No text has the token, so the next one is the next picture's.
            let Some(image) = tokenizer.special("[IMG]") else { break };
            let Some(at) = tokens[from..].iter().position(|&id| id == image) else { break };
            pictures.push(Picture { at: from + at, image: p.image.clone() });
            from += at + run_tokens((p.rows, p.columns));
        }
        pictures
    }
}

/// The prompt as text, control tokens by name. For logs and test failures: a text that happens to
/// spell a control token cannot be told from the token here.
impl fmt::Display for Rendered {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for segment in &self.segments {
            match segment {
                Segment::Special(name) => f.write_str(name)?,
                Segment::Text(text) => f.write_str(text)?,
                Segment::Picture(p) => write!(f, "[IMG {}x{}]", p.columns, p.rows)?,
            }
        }
        Ok(())
    }
}

/// The `reasoning_effort` entry of a tokenizer's `model_settings_builder`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffortBuilder {
    /// The effort of a request that names none. It is rendered like any other.
    pub default: String,
    /// The efforts the model was trained with; any other is refused.
    pub values: Vec<String>,
}

/// What a tokenizer file says about the `[MODEL_SETTINGS]` block (`model_settings_builder` in
/// `tekken.json`): which settings exist for the model and which values they take.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SettingsBuilder {
    /// `None`: the model has no reasoning effort; a request's `reasoning_effort` is then ignored.
    pub reasoning_effort: Option<EffortBuilder>,
    /// The schema of a JSON `response_format` is rendered as the `json_schema` setting.
    pub json_schema: bool,
}

impl SettingsBuilder {
    /// A tokenizer without model settings: no `[MODEL_SETTINGS]` block is ever rendered.
    pub fn none() -> Self {
        Self::default()
    }

    /// The builder in NemoChonk-Nano's `tekken.json`: efforts `low`, `high` (default) and `max`,
    /// and a `json_schema` setting.
    pub fn nemochonk() -> Self {
        let effort = EffortBuilder { default: "high".into(), values: vec!["low".into(), "high".into(), "max".into()] };
        SettingsBuilder { reasoning_effort: Some(effort), json_schema: true }
    }

    /// Reads the `model_settings_builder` object of a `tekken.json` (`null` or absent: no settings).
    pub fn from_value(builder: Option<&Value>) -> Result<Self> {
        let Some(builder) = builder.filter(|b| !b.is_null()) else { return Ok(Self::none()) };
        if builder.as_object().is_none() {
            return fail(ErrorKind::Tokenizer, "model_settings_builder must be an object");
        }
        let reasoning_effort = match builder.get("reasoning_effort").filter(|e| !e.is_null()) {
            None => None,
            Some(effort) => {
                let strings = |v: &Value| v.as_array().map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect::<Vec<_>>());
                let (Some(default), Some(values)) = (effort.get("default").and_then(Value::as_str), effort.get("values").and_then(strings)) else {
                    return fail(ErrorKind::Tokenizer, "model_settings_builder.reasoning_effort needs a default and a list of values");
                };
                if !values.iter().any(|v| v == default) {
                    return fail(ErrorKind::Tokenizer, format!("the default reasoning effort {default:?} is not among {values:?}"));
                }
                Some(EffortBuilder { default: default.to_owned(), values })
            }
        };
        let json_schema = builder.get("json_schema").is_some_and(|s| !s.is_null());
        Ok(SettingsBuilder { reasoning_effort, json_schema })
    }
}

/// The Tekken v15 chat template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MistralV15 {
    pub settings: SettingsBuilder,
    /// sparkplug's extension (API_AND_CLI.md §6.1): `reasoning_effort: "none"` is accepted and
    /// leaves the effort out of the settings (and the block out of the prompt when nothing else is
    /// in it). `mistral_common` has no such prompt: it refuses `none` for a model whose builder does
    /// not list it, and renders the default effort for a request that names none.
    pub effort_none: bool,
    /// sparkplug's extension (API_AND_CLI.md §6.4): what the server answered is taken back as
    /// history, whatever the client kept of it. An assistant message with neither content nor tool
    /// calls is an empty turn, the name of a call may be anything but blank, and arguments nested
    /// too deeply to be read are rendered as text, like arguments that are not JSON. And the name of a
    /// tool may have up to 128 characters. `mistral_common` refuses all four.
    pub own_answers: bool,
    /// sparkplug's extension (API_AND_CLI.md §6.4): where a request asks for the effort `none`, the reasoning of the
    /// answer is over before it begins. The prompt ends in an empty `[THINK][/THINK]`, and so does what comes before
    /// each of the earlier answers that have no reasoning: the next turn begins like this one.
    pub empty_reasoning: bool,
}

impl MistralV15 {
    /// The template exactly as `mistral_common` renders it with this settings builder.
    pub fn reference(settings: SettingsBuilder) -> Self {
        MistralV15 { settings, effort_none: false, own_answers: false, empty_reasoning: false }
    }

    /// The model settings as the JSON text of the `[MODEL_SETTINGS]` block, if there is any setting
    /// (`ModelSettingsBuilder.build_settings`, then `_encode_settings`: keys sorted, unset ones left out).
    fn settings_json(&self, request: &ChatRequest) -> Result<Option<String>> {
        let effort = match &self.settings.reasoning_effort {
            None => None,
            Some(_) if self.effort_none && request.reasoning_effort.as_deref() == Some("none") => None,
            Some(builder) => {
                let effort = request.reasoning_effort.as_deref().unwrap_or(&builder.default);
                if builder.values.is_empty() {
                    return fail(ErrorKind::InvalidRequest, "reasoning_effort not supported for this model.");
                }
                if !builder.values.iter().any(|v| v == effort) {
                    let allowed = builder.values.iter().map(|v| format!("'{v}'")).collect::<Vec<_>>().join(", ");
                    return fail(ErrorKind::InvalidRequest, format!("reasoning_effort should be one of [{allowed}]."));
                }
                Some(effort)
            }
        };
        let schema = if self.settings.json_schema { request.response_format.settings_schema() } else { None };
        if let Some(Err(fault)) = schema.as_ref().map(schema::check) {
            return fail(ErrorKind::InvalidRequest, format!("json_schema is not a valid JSON schema (must be Draft 7). {fault}"));
        }
        let mut fields = Vec::new();
        if let Some(schema) = schema {
            fields.push(("json_schema".to_owned(), schema));
        }
        if let Some(effort) = effort {
            fields.push(("reasoning_effort".to_owned(), Value::Str(effort.to_owned())));
        }
        Ok((!fields.is_empty()).then(|| pyjson::dumps(&Value::Object(fields))))
    }

    /// Lays a request out as control tokens and text, or says why it cannot be.
    pub fn render(&self, request: &ChatRequest) -> Result<Rendered> {
        self.render_with_updates(request, false)
    }

    pub(crate) fn render_with_updates(&self, request: &ChatRequest, updates: bool) -> Result<Rendered> {
        let declared: &[Tool] = request.tools.as_deref().unwrap_or(&[]);
        // `tool_choice: "none"`: the tools are checked like any others but the model is not shown them.
        let shown: Vec<&Tool> = declared.iter().filter(|tool| request.tool_choice != ToolChoice::None && !tool.deferred).collect();

        let messages = normalize::aggregate(&request.messages, self.own_answers)?;
        let settings = self.settings_json(request)?;
        normalize::validate(&messages, self.own_answers, updates)?;
        normalize::validate_tools(declared, self.own_answers)?;

        let first_user = messages.iter().position(|m| matches!(m, Agg::User { .. }));
        let empty_reasoning = self.empty_reasoning && request.reasoning_effort.as_deref() == Some("none");
        let mut out = Rendered::default();
        out.special("<s>");
        let mut last_is_assistant = false;
        for (at, message) in messages.into_iter().enumerate() {
            last_is_assistant = matches!(message, Agg::Assistant { .. });
            match message {
                Agg::System { content } => {
                    out.special("[SYSTEM_PROMPT]");
                    content_segments(&mut out, content, false);
                    out.special("[/SYSTEM_PROMPT]");
                }
                Agg::User { content } => {
                    // Tools and settings are said once, in front of the first user message.
                    if first_user == Some(at) {
                        if !shown.is_empty() {
                            out.wrapped("[AVAILABLE_TOOLS]", tools_json(&shown), "[/AVAILABLE_TOOLS]");
                        }
                        if let Some(settings) = &settings {
                            out.wrapped("[MODEL_SETTINGS]", settings.as_str(), "[/MODEL_SETTINGS]");
                        }
                    }
                    out.special("[INST]");
                    content_segments(&mut out, picture_first(content), false);
                    out.special("[/INST]");
                }
                Agg::Assistant { content, tool_calls, prefix } => {
                    if empty_reasoning && !has_reasoning(&content) {
                        out.wrapped("[THINK]", "", "[/THINK]");
                    }
                    content_segments(&mut out, content, prefix);
                    for call in tool_calls {
                        out.special("[TOOL_CALLS]");
                        out.text(call.name);
                        out.special("[ARGS]");
                        out.text(call.arguments);
                    }
                    // A prefix is left open for the model to continue.
                    if !prefix {
                        out.special("</s>");
                    }
                }
                Agg::Tool { content, .. } => {
                    out.special("[TOOL_RESULTS]");
                    content_segments(&mut out, picture_first(content), false);
                    out.special("[/TOOL_RESULTS]");
                }
            }
        }

        // An answer that the client has begun has its section already.
        if empty_reasoning && !last_is_assistant {
            out.wrapped("[THINK]", "", "[/THINK]");
        }
        // A forced call is the start of the call the model would have written by itself.
        match &request.tool_choice {
            ToolChoice::Auto | ToolChoice::None => {}
            ToolChoice::Required => {
                if declared.is_empty() {
                    return fail(ErrorKind::InvalidRequest, "tool_choice \"required\" needs at least one tool");
                }
                out.special("[TOOL_CALLS]");
            }
            ToolChoice::Named(name) => {
                if !declared.iter().any(|t| &t.name == name) {
                    return fail(ErrorKind::InvalidRequest, format!("tool_choice names {name:?}, which is not one of the tools"));
                }
                out.special("[TOOL_CALLS]");
                out.text(name.as_str());
                out.special("[ARGS]");
            }
        }
        Ok(out)
    }
}

/// A message's content: a string is one text, a list is its parts in order. Only the string of a
/// prefix loses its trailing spaces (`_encode_normal_content_assistant_message`); a list is left alone.
fn content_segments(out: &mut Rendered, content: Content, prefix: bool) {
    match content {
        Content::Text(mut text) => {
            if prefix {
                text.truncate(text.trim_end_matches(' ').len());
            }
            out.text(text);
        }
        Content::Chunks(chunks) => {
            for chunk in chunks {
                match chunk {
                    Chunk::Text(text) => out.text(text),
                    Chunk::Picture(p) => out.segments.push(Segment::Picture(p)),
                    Chunk::Think { thinking, closed } => {
                        out.special("[THINK]");
                        out.text(thinking);
                        if closed {
                            out.special("[/THINK]");
                        }
                    }
                }
            }
        }
    }
}

fn has_reasoning(content: &Content) -> bool {
    matches!(content, Content::Chunks(chunks) if chunks.iter().any(|c| matches!(c, Chunk::Think { .. })))
}

/// `_maybe_put_image_first`: a message that is text and then one picture has the picture in front.
fn picture_first(content: Content) -> Content {
    let Content::Chunks(mut chunks) = content else { return content };
    if matches!(chunks.split_last(), Some((Chunk::Picture(_), texts)) if texts.iter().all(|c| matches!(c, Chunk::Text(_)))) {
        chunks.rotate_right(1);
    }
    Content::Chunks(chunks)
}

/// `json.dumps([tool.model_dump(exclude strict) …], ensure_ascii=False)`.
fn tools_json(tools: &[&Tool]) -> String {
    let mut out = String::from("[");
    for (i, tool) in tools.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(r#"{"type": "function", "function": {"name": "#);
        pyjson::write_str(&mut out, &tool.name);
        out.push_str(r#", "description": "#);
        pyjson::write_str(&mut out, &tool.description);
        out.push_str(r#", "parameters": "#);
        pyjson::write_value(&mut out, &tool.parameters, false);
        out.push_str("}}");
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::Segment::{Special, Text};
    use super::*;
    use sparkplug_core::ByteTokenizer;

    fn reference() -> MistralV15 {
        MistralV15::reference(SettingsBuilder::nemochonk())
    }

    fn request(body: &str) -> ChatRequest {
        ChatRequest::from_json(body).unwrap()
    }

    fn text(s: &str) -> Segment {
        Text(s.to_owned())
    }

    const HIGH: &str = r#"{"reasoning_effort": "high"}"#;
    const TOOLS: &str = r#""tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "g", "description": "G."}}]"#;
    const TOOLS_JSON: &str = r#"[{"type": "function", "function": {"name": "f", "description": "", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "g", "description": "G.", "parameters": {}}}]"#;

    #[test]
    fn a_single_turn_carries_the_default_settings() {
        let r = reference().render(&ChatRequest::single_turn(Some("S"), "hi")).unwrap();
        let expected = [
            Special("<s>"),
            Special("[SYSTEM_PROMPT]"),
            text("S"),
            Special("[/SYSTEM_PROMPT]"),
            Special("[MODEL_SETTINGS]"),
            text(HIGH),
            Special("[/MODEL_SETTINGS]"),
            Special("[INST]"),
            text("hi"),
            Special("[/INST]"),
        ];
        assert_eq!(r.segments, expected);
        assert_eq!(r.to_string(), format!("<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{HIGH}[/MODEL_SETTINGS][INST]hi[/INST]"));
    }

    #[test]
    fn empty_texts_leave_no_segment() {
        let r = reference().render(&ChatRequest::single_turn(Some(""), "")).unwrap();
        assert_eq!(r.to_string(), format!("<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{HIGH}[/MODEL_SETTINGS][INST][/INST]"));
        assert!(r.segments.iter().all(|s| !matches!(s, Text(t) if t.is_empty())));
    }

    #[test]
    fn settings_follow_the_builder() {
        let mut req = ChatRequest::single_turn(None, "hi");
        let none = MistralV15::reference(SettingsBuilder::none());
        assert_eq!(none.render(&req).unwrap().to_string(), "<s>[INST]hi[/INST]");

        req.reasoning_effort = Some("max".into());
        assert_eq!(reference().render(&req).unwrap().to_string(), "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(none.render(&req).unwrap().to_string(), "<s>[INST]hi[/INST]", "without a builder the effort is ignored");

        for refused in ["none", "medium", "minimal", "xhigh", "HIGH"] {
            req.reasoning_effort = Some(refused.into());
            let e = reference().render(&req).unwrap_err();
            assert_eq!(e.kind, ErrorKind::InvalidRequest, "{refused}");
            assert_eq!(e.message, "reasoning_effort should be one of ['low', 'high', 'max'].");
        }
    }

    #[test]
    fn effort_none_is_an_extension() {
        let mut req = ChatRequest::single_turn(None, "hi");
        req.reasoning_effort = Some("none".into());
        let lenient = MistralV15 { effort_none: true, ..reference() };
        assert_eq!(lenient.render(&req).unwrap().to_string(), "<s>[INST]hi[/INST]");
        // The other settings stay.
        req.response_format = ResponseFormat::JsonObject;
        assert_eq!(
            lenient.render(&req).unwrap().to_string(),
            "<s>[MODEL_SETTINGS]{\"json_schema\": {\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}}[/MODEL_SETTINGS][INST]hi[/INST]"
        );
        // An unset effort is still the default one.
        req.reasoning_effort = None;
        req.response_format = ResponseFormat::Text;
        assert_eq!(lenient.render(&req).unwrap().to_string(), format!("<s>[MODEL_SETTINGS]{HIGH}[/MODEL_SETTINGS][INST]hi[/INST]"));
    }

    /// With `empty_reasoning` every answer of a conversation without an effort has a section: an empty one, if it has no other.
    #[test]
    fn an_answer_without_an_effort_can_have_an_empty_section() {
        let held = MistralV15 { effort_none: true, empty_reasoning: true, ..reference() };
        let ask = |effort: &str, rest: &str| {
            let tools = r#""tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]"#;
            request(&format!(r#"{{"reasoning_effort": "{effort}", {tools}, "messages": [{{"role": "user", "content": "a"}}{rest}}}"#))
        };
        let call = r#"{"role": "assistant", "tool_calls": [{"id": "abcdefghi", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}"#;
        let result = r#"{"role": "tool", "tool_call_id": "abcdefghi", "content": "1"}"#;
        let thought = r#"{"role": "assistant", "content": [{"type": "thinking", "thinking": "why"}, {"type": "text", "text": "c"}]}"#;
        let user = r#"{"role": "user", "content": "b"}"#;
        for (rest, laid_out) in [
            ("]".to_owned(), "[THINK][/THINK]"),
            (format!(r#", {call}, {result}]"#), "[THINK][/THINK][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]1[/TOOL_RESULTS][THINK][/THINK]"),
            (format!(r#", {{"role": "assistant", "content": "c"}}, {user}]"#), "[THINK][/THINK]c</s>[INST]b[/INST][THINK][/THINK]"),
            (format!(r#", {thought}, {user}]"#), "[THINK]why[/THINK]c</s>[INST]b[/INST][THINK][/THINK]"),
            (r#", {"role": "assistant", "content": "c", "prefix": true}]"#.to_owned(), "[THINK][/THINK]c"),
            (r#"], "tool_choice": "required""#.to_owned(), "[THINK][/THINK][TOOL_CALLS]"),
        ] {
            let text = |template: &MistralV15, effort: &str| template.render(&ask(effort, &rest)).unwrap().to_string();
            let (_, behind) = text(&held, "none").split_once("[INST]a[/INST]").map(|(a, b)| (a.to_owned(), b.to_owned())).unwrap();
            assert_eq!(behind, laid_out);
            // It is all that is new, and only there.
            assert_eq!(text(&held, "none").replace("[THINK][/THINK]", ""), text(&MistralV15 { empty_reasoning: false, ..held.clone() }, "none"));
            for effort in ["low", "high", "max"] {
                assert_eq!(text(&held, effort), text(&reference(), effort));
            }
        }
    }

    #[test]
    fn the_settings_builder_is_read_from_a_tekken_file() {
        let builder = pyjson::parse(
            r#"{"reasoning_effort": {"type": "enum", "accepts_none": true, "default": "high", "values": ["low", "high", "max"]}, "json_schema": {"type": "json_schema", "accepts_none": false, "default": null}}"#,
        )
        .unwrap();
        assert_eq!(SettingsBuilder::from_value(Some(&builder)).unwrap(), SettingsBuilder::nemochonk());
        assert_eq!(SettingsBuilder::from_value(None).unwrap(), SettingsBuilder::none());
        assert_eq!(SettingsBuilder::from_value(Some(&Value::Null)).unwrap(), SettingsBuilder::none());
        let bad = pyjson::parse(r#"{"reasoning_effort": {"default": "medium", "values": ["low"]}}"#).unwrap();
        assert_eq!(SettingsBuilder::from_value(Some(&bad)).unwrap_err().kind, ErrorKind::Tokenizer);
    }

    #[test]
    fn tools_are_said_once_before_the_first_user_message() {
        let body = format!(
            r#"{{"messages": [{{"role": "system", "content": "S"}}, {{"role": "user", "content": "a"}}, {{"role": "assistant", "content": "b"}}, {{"role": "user", "content": "c"}}], {TOOLS}}}"#
        );
        let r = reference().render(&request(&body)).unwrap();
        assert_eq!(
            r.to_string(),
            format!("<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{HIGH}[/MODEL_SETTINGS][INST]a[/INST]b</s>[INST]c[/INST]")
        );
    }

    #[test]
    fn tool_choice_follows_the_table_of_the_api() {
        let with = |choice: &str| request(&format!(r#"{{"messages": [{{"role": "user", "content": "a"}}], {TOOLS}, "tool_choice": {choice}}}"#));
        let shown = format!("<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{HIGH}[/MODEL_SETTINGS][INST]a[/INST]");
        let render = |choice: &str| reference().render(&with(choice)).map(|r| r.to_string());
        assert_eq!(render("\"auto\"").unwrap(), shown);
        assert_eq!(render("null").unwrap(), shown);
        assert_eq!(render("\"none\"").unwrap(), format!("<s>[MODEL_SETTINGS]{HIGH}[/MODEL_SETTINGS][INST]a[/INST]"));
        assert_eq!(render("\"required\"").unwrap(), format!("{shown}[TOOL_CALLS]"));
        assert_eq!(render("\"any\"").unwrap(), format!("{shown}[TOOL_CALLS]"));
        assert_eq!(render(r#"{"type": "function", "function": {"name": "g"}}"#).unwrap(), format!("{shown}[TOOL_CALLS]g[ARGS]"));
        assert_eq!(render(r#"{"type": "function", "function": {"name": "h"}}"#).unwrap_err().kind, ErrorKind::InvalidRequest);

        let named = reference().render(&with(r#"{"function": {"name": "g"}}"#)).unwrap();
        assert_eq!(named.segments[named.segments.len() - 3..], [Special("[TOOL_CALLS]"), text("g"), Special("[ARGS]")]);

        // A forced choice needs tools to choose from.
        let bare = request(r#"{"messages": [{"role": "user", "content": "a"}], "tool_choice": "required"}"#);
        assert_eq!(reference().render(&bare).unwrap_err().kind, ErrorKind::InvalidRequest);
        let empty = request(r#"{"messages": [{"role": "user", "content": "a"}], "tools": [], "tool_choice": "required"}"#);
        assert_eq!(reference().render(&empty).unwrap_err().kind, ErrorKind::InvalidRequest);
    }

    #[test]
    fn tool_descriptions_and_schema_values_keep_their_json_spelling() {
        let parameters = pyjson::parse(r#"{"default": 1.50, "title": "a\\b"}"#).unwrap();
        let tool = Tool { name: "f".into(), description: "é\"\n".into(), parameters, strict: true, deferred: false };
        assert_eq!(
            tools_json(&[&tool]),
            r#"[{"type": "function", "function": {"name": "f", "description": "é\"\n", "parameters": {"default": 1.5, "title": "a\\b"}}}]"#
        );
    }

    #[test]
    fn hidden_tools_are_still_checked() {
        let body =
            r#"{"messages": [{"role": "user", "content": "a"}], "tools": [{"type": "function", "function": {"name": "not a name"}}], "tool_choice": "none"}"#;
        assert_eq!(reference().render(&request(body)).unwrap_err().kind, ErrorKind::InvalidTool);
    }

    #[test]
    fn a_tool_round_trip_is_laid_out_call_by_call() {
        let body = r#"{"messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "", "reasoning_content": "why", "tool_calls": [
                {"id": "c1", "function": {"name": "f", "arguments": "{\"x\":1}"}},
                {"id": "c2", "function": {"name": "g", "arguments": {"y": [1.0, null]}}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "two"},
            {"role": "tool", "tool_call_id": "c1", "content": "one"},
            {"role": "assistant", "content": "done  ", "prefix": true}]}"#;
        let r = reference().render(&request(body)).unwrap();
        assert_eq!(
            r.to_string(),
            format!(
                "<s>[MODEL_SETTINGS]{HIGH}[/MODEL_SETTINGS][INST]a[/INST][THINK]why[/THINK][TOOL_CALLS]f[ARGS]{{\"x\": 1}}[TOOL_CALLS]g[ARGS]{{\"y\": [1.0, null]}}</s>\
                 [TOOL_RESULTS]one[/TOOL_RESULTS][TOOL_RESULTS]two[/TOOL_RESULTS]done"
            )
        );
    }

    #[test]
    fn a_spare_reader_keeps_token_and_error_order() {
        use sparkplug_format::{toktab::TokTab, Tekken};

        let mini = include_bytes!("../../../../tests/golden/ttok/tekken_mini.json");
        let tok = Tekken::from_toktab(TokTab::from_tekken_json(mini).unwrap()).unwrap();
        let readers = tokio::sync::Semaphore::new(crate::LARGE_BODIES);
        let _current = readers.try_acquire().unwrap();
        let mut chat = Rendered { segments: vec![Special("<s>"), Text("héllo [INST] ".repeat(6000)), Special("</s>"), Text("東京 12345 ".repeat(6000))] };
        assert_eq!(chat.parallel_tokens(&tok, &readers).unwrap(), chat.tokens(&tok));
        assert_eq!(readers.available_permits(), crate::LARGE_BODIES - 1);
        assert!(chat.parallel_tokens(&ByteTokenizer::default(), &readers).is_none());
        let busy = readers.try_acquire().unwrap();
        assert!(chat.parallel_tokens(&tok, &readers).is_none());
        assert_eq!(readers.available_permits(), crate::LARGE_BODIES - 2);
        drop(busy);
        chat.segments[0] = Special("[MISSING_FIRST]");
        chat.segments[2] = Special("[MISSING_LAST]");
        let err = chat.tokens(&tok).unwrap_err();
        assert!(err.message.contains("[MISSING_FIRST]"));
        assert_eq!(chat.parallel_tokens(&tok, &readers).unwrap(), Err(err));
        assert_eq!(readers.available_permits(), crate::LARGE_BODIES - 1);
    }

    #[test]
    fn a_tail_panic_cannot_replace_the_serial_head_error() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct PanicOnTail<'a> {
            inner: ByteTokenizer,
            panics: AtomicUsize,
            readers: &'a tokio::sync::Semaphore,
        }

        impl Tokenizer for PanicOnTail<'_> {
            fn independent_segments(&self) -> bool {
                true
            }
            fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
                assert_eq!(self.readers.available_permits(), crate::LARGE_BODIES - 2);
                if text.starts_with('t') {
                    self.panics.fetch_add(1, Ordering::Relaxed);
                    panic!("synthetic tail panic");
                }
                self.inner.encode(text, out);
            }
            fn special(&self, name: &str) -> Option<TokenId> {
                self.inner.special(name)
            }
            fn decode_stream(&self) -> Box<dyn sparkplug_core::StreamDecoder> {
                self.inner.decode_stream()
            }
            fn is_special(&self, id: TokenId) -> bool {
                self.inner.is_special(id)
            }
            fn vocab_size(&self) -> u32 {
                self.inner.vocab_size()
            }
            fn token_bytes(&self, id: TokenId) -> Vec<u8> {
                self.inner.token_bytes(id)
            }
        }

        let readers = tokio::sync::Semaphore::new(crate::LARGE_BODIES);
        let _current = readers.try_acquire().unwrap();
        let tok = PanicOnTail { inner: ByteTokenizer::default(), panics: AtomicUsize::new(0), readers: &readers };
        let mut chat = Rendered { segments: vec![Special("[MISSING_FIRST]"), Text("h".repeat(64 << 10)), Text("t".repeat(64 << 10))] };
        let first = chat.tokens(&tok).unwrap_err();
        assert_eq!(chat.parallel_tokens(&tok, &readers).unwrap(), Err(first));
        assert_eq!(tok.panics.load(Ordering::Relaxed), 1);
        assert_eq!(readers.available_permits(), crate::LARGE_BODIES - 1);

        chat.segments[0] = Special("<s>");
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| chat.parallel_tokens(&tok, &readers))).unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>().copied(), Some("synthetic tail panic"));
        assert_eq!(tok.panics.load(Ordering::Relaxed), 2);
        assert_eq!(readers.available_permits(), crate::LARGE_BODIES - 1);
    }

    #[test]
    fn only_large_balanced_text_prompts_split() {
        let large = Text("x".repeat(64 << 10));
        let mut chat = Rendered { segments: vec![text("a"), text("b")] };
        assert_eq!(chat.balanced_cut(), None);
        chat.segments.push(large.clone());
        assert_eq!(chat.balanced_cut(), None);
        chat.segments.push(large);
        assert_eq!(chat.balanced_cut(), Some(3));
        let image = sparkplug_core::picture::PictureInput::new(vec![0.0; 3], 1, 1).unwrap();
        chat.segments.push(Segment::Picture(PicturePart { image: image.into(), rows: 1, columns: 1 }));
        assert_eq!(chat.balanced_cut(), None);
        chat.segments.pop();
        chat.segments.push(Text("y".repeat(512 << 10)));
        assert_eq!(chat.balanced_cut(), None);
    }

    #[test]
    fn tokens_need_every_control_token() {
        let names = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]"];
        let tok = ByteTokenizer { n_special: 5, specials: names.iter().map(|s| s.to_string()).collect() };
        let bare = MistralV15::reference(SettingsBuilder::none());
        let ids = bare.render(&ChatRequest::single_turn(None, "hi")).unwrap().tokens(&tok).unwrap();
        assert_eq!(ids, vec![1, 3, 5 + u32::from(b'h'), 5 + u32::from(b'i'), 4]);
        let e = reference().render(&ChatRequest::single_turn(None, "hi")).unwrap().tokens(&tok).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Tokenizer);
        assert_eq!(e.to_string(), "the tokenizer has no [MODEL_SETTINGS] token");
    }
}

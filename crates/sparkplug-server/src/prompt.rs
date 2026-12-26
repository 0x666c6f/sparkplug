//! From a validated request to the engine's prompt (API_AND_CLI.md §6.4): the conversation is
//! laid out by the Tekken v15 template of [`crate::template`] — the renderer the T-TOK golden
//! corpus holds to `mistral_common` — or by the renderer of the model's own format
//! ([`crate::template::ChatFormat`]), and tokenised with the served tokenizer. What the server
//! adds is its own: the default reasoning effort (`--default-reasoning-effort`), the state the
//! output parser starts in (§6.5), and the §6.9 error of a request the template refuses.
use std::sync::OnceLock;

use sparkplug_core::ids::TokenId;
use sparkplug_core::picture::Picture;
use sparkplug_core::{ChatDialect, Tokenizer};

use crate::errors::ApiError;
use crate::parser::Markup;
use crate::schema::{template_error, ReasoningEffort};
use crate::template::{self, ChatFormat, Chunk, Content, ErrorKind, Grammar, Message, MistralV15, NativeRequest};
use crate::template::{Rendered, Segment, SettingsBuilder, TemplateError, ToolChoice};

/// The tokens a response ends with, by the names they have in the tokenizers of the served
/// architectures. A model can have several: a chat with Muse-Glimmer ends at `<|eot|>`, a text at
/// `<|end_of_text|>`.
pub const END_TOKENS: [&str; 5] = ["</s>", "<|eot|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>"];

/// The control tokens the output parser reacts to (§6.5), by id. A tokenizer may lack some of
/// them: the tiny fixture has no `[CALL_ID]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Specials {
    /// Every token a response ends with. The engine is given all of them: by itself it stops only
    /// at the architecture's EOS.
    pub ends: Vec<TokenId>,
    /// `[THINK]` and `[/THINK]`.
    pub think: Option<(TokenId, TokenId)>,
    pub tool_calls: Option<TokenId>,
    pub args: Option<TokenId>,
    pub call_id: Option<TokenId>,
}

impl Specials {
    /// The end tokens alone: every other token is text, or nothing.
    pub fn plain(&self) -> Specials {
        Specials { ends: self.ends.clone(), think: None, tool_calls: None, args: None, call_id: None }
    }

    /// Looks the markers up in `t`. A response ends at the tokens of `ends`, which the model says of
    /// itself, and at those of [`END_TOKENS`] the tokenizer has.
    pub fn of(t: &dyn Tokenizer, ends: &[TokenId]) -> Specials {
        let mut all: Vec<TokenId> = vec![];
        for id in ends.iter().copied().chain(END_TOKENS.iter().filter_map(|name| t.special(name))) {
            if !all.contains(&id) {
                all.push(id);
            }
        }
        Specials {
            ends: all,
            think: t.special("[THINK]").zip(t.special("[/THINK]")),
            tool_calls: t.special("[TOOL_CALLS]"),
            args: t.special("[ARGS]"),
            call_id: t.special("[CALL_ID]"),
        }
    }
}

/// The control tokens of the dialect: the ones the template writes and the ones the model answers with.
pub const CONTROL_TOKENS: [&str; 19] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "<pad>",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[ARGS]",
    "[CALL_ID]",
    "[THINK]",
    "[/THINK]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
];

/// The name of a control token, for log-probability entries (a special token has no bytes).
pub fn control_token_name(t: &dyn Tokenizer, id: TokenId) -> Option<&'static str> {
    CONTROL_TOKENS.into_iter().chain(END_TOKENS).chain(Grammar::TOKENS).find(|name| t.special(name) == Some(id))
}

/// A token as a text to read: a control token by its name, any other token as what it stands for, with
/// U+FFFD for bytes that are no character by themselves.
pub fn token_text(t: &dyn Tokenizer, id: TokenId) -> String {
    if t.is_special(id) {
        control_token_name(t, id).map_or_else(|| format!("<special_{id}>"), str::to_owned)
    } else {
        let bytes = t.token_bytes(id);
        if bytes.len() == 1 && !bytes[0].is_ascii() {
            return "\u{fffd}".to_owned();
        }
        String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
    }
}

/// Token ids as a text to read, control tokens by name. Between them, characters can go over several
/// tokens.
pub fn text_of(t: &dyn Tokenizer, ids: &[TokenId]) -> String {
    decode(t, ids, false).0
}

/// [`text_of`] and, in characters, where each token begins in it: where the first character does that has
/// bytes of it. Behind the last of them, where the text ends.
pub fn text_and_begins(t: &dyn Tokenizer, ids: &[TokenId]) -> (String, Vec<u32>) {
    decode(t, ids, true)
}

fn decode(t: &dyn Tokenizer, ids: &[TokenId], offsets: bool) -> (String, Vec<u32>) {
    let (mut text, mut decoder) = (String::new(), t.decode_stream());
    let mut begins = if offsets { Vec::with_capacity(ids.len() + 1) } else { Vec::new() };
    let mut chars = 0;
    for &id in ids {
        let new = if t.is_special(id) { decoder.finish() + &token_text(t, id) } else { decoder.push(id) };
        if offsets {
            begins.push(chars);
            chars += new.chars().count() as u32;
        }
        text.push_str(&new);
    }
    let rest = decoder.finish();
    if offsets {
        begins.push(chars + rest.chars().count() as u32);
    }
    text.push_str(&rest);
    (text, begins)
}

/// The longest name of a control token that is looked for in a text.
const LONGEST_NAME: usize = 64;

/// A text cut at the control tokens it names: pieces of text, each with the token behind it.
fn at_names<'a>(t: &dyn Tokenizer, text: &'a str) -> Vec<(&'a str, Option<TokenId>)> {
    let (mut pieces, mut from, mut at) = (vec![], 0, 0);
    while let Some(open) = text[at..].find('<').map(|i| at + i) {
        at = open + 1;
        let Some(close) = text.as_bytes()[open..].iter().take(LONGEST_NAME).position(|&b| b == b'>').map(|i| open + i + 1) else { continue };
        if let Some(id) = t.special(&text[open..close]) {
            pieces.push((&text[from..open], Some(id)));
            (from, at) = (close, close);
        }
    }
    pieces.push((&text[from..], None));
    pieces
}

/// Where the model's output begins: the state the output parser starts in (§6.5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Start {
    Content,
    /// The prompt ends inside an open `[THINK]` block (a prefix message).
    Reasoning,
    /// `tool_choice: "required"`: the prompt ends with `[TOOL_CALLS]`.
    ToolName,
    /// A named `tool_choice`: the prompt ends with `[TOOL_CALLS] T(name) [ARGS]`.
    ToolArgs {
        name: String,
    },
    /// `tool_choice: "required"` with several tools, in a format whose prompt cannot begin a call without
    /// saying of which. So the answer has to be held to it ([`crate::response_format`]).
    AnyCall,
}

impl Start {
    /// Read off the laid-out prompt: the last control token says what the model is in the middle of.
    pub fn of(rendered: &Rendered) -> Start {
        let segments = &rendered.segments;
        let Some(last) = segments.iter().rposition(|s| matches!(s, Segment::Special(_))) else { return Start::Content };
        match &segments[last] {
            Segment::Special("[THINK]") => Start::Reasoning,
            Segment::Special("[TOOL_CALLS]") => Start::ToolName,
            Segment::Special("[ARGS]") => match last.checked_sub(1).map(|before| &segments[before]) {
                Some(Segment::Text(name)) => Start::ToolArgs { name: name.clone() },
                _ => Start::ToolArgs { name: String::new() },
            },
            _ => Start::Content,
        }
    }
}

/// What the prompt of a chat is laid out from.
#[derive(Debug, Clone, PartialEq)]
pub enum Conversation {
    /// For the template of this crate. The `reasoning_effort` of `request` is left unset: the renderer
    /// fills it from `effort`, which is the client's, and the server's default.
    Mistral { request: template::ChatRequest, effort: Option<ReasoningEffort> },
    /// For the renderer of the model's own format.
    Native(NativeRequest),
}

impl Conversation {
    /// Whether the model is shown tools it may call.
    pub fn has_tools(&self) -> bool {
        match self {
            Conversation::Mistral { request, .. } => request.tool_choice != ToolChoice::None && request.tools.as_ref().is_some_and(|t| !t.is_empty()),
            Conversation::Native(request) => !request.tools.is_empty(),
        }
    }
}

/// A prompt ready for the engine.
#[derive(Debug, Clone, PartialEq)]
pub struct Prompt {
    /// BOS included.
    pub tokens: Vec<TokenId>,
    /// Those of its messages, and where they are in `tokens`.
    pub pictures: Vec<Picture>,
    pub start: Start,
    /// What the answer to it is written in.
    pub markup: Markup,
}

/// How the served model's prompts are laid out; fixed when the server starts.
#[derive(Debug, Clone)]
pub struct Renderer {
    dialect: ChatDialect,
    template: MistralV15,
    /// The model's own format, which then counts instead of the dialect.
    format: Option<ChatFormat>,
    /// The architecture's BOS, for a tokenizer that does not name `<s>` (raw dialect only).
    bos: TokenId,
    /// The effort of a request that names none; `None`: no effort is rendered for it.
    default_effort: Option<ReasoningEffort>,
    /// The most bytes one token of the vocabulary stands for; looked up for the first prompt long
    /// enough to need it.
    longest_token: OnceLock<usize>,
}

impl Renderer {
    pub fn new(tokenizer: &dyn Tokenizer, dialect: ChatDialect, bos: TokenId, default_effort: Option<ReasoningEffort>) -> Renderer {
        // An artifact does not carry its tokenizer's `model_settings_builder` (which efforts the
        // model was trained with): a tokenizer that has the `[MODEL_SETTINGS]` markers is taken to
        // have NemoChonk-Nano's, and one without them renders no settings at all.
        let has_settings = tokenizer.special("[MODEL_SETTINGS]").is_some() && tokenizer.special("[/MODEL_SETTINGS]").is_some();
        let settings = if has_settings { SettingsBuilder::nemochonk() } else { SettingsBuilder::none() };
        // `reasoning_effort: "none"` is part of the API (§6.1): it leaves the effort out. So are the
        // server's own answers in the history.
        let template = MistralV15 { settings, effort_none: true, own_answers: true, empty_reasoning: false };
        Renderer { dialect, template, format: None, bos, default_effort, longest_token: OnceLock::new() }
    }

    /// The renderer of a model with a chat format of its own, if it has one.
    pub fn with_format(self, format: Option<ChatFormat>) -> Renderer {
        Renderer { format, ..self }
    }

    /// Whether an answer to the effort `none` begins behind an empty reasoning section ([`crate::no_reasoning`]).
    pub fn with_empty_reasoning(mut self, empty_reasoning: bool) -> Renderer {
        self.template.empty_reasoning = empty_reasoning;
        self
    }

    /// Lays a conversation out and tokenises it. A prompt that leaves no room in `max_context` for one
    /// generated token is refused, and one that cannot leave any is not tokenised.
    pub fn render(&self, tokenizer: &dyn Tokenizer, conversation: &mut Conversation, max_context: u32) -> Result<Prompt, ApiError> {
        self.render_with_updates(tokenizer, conversation, max_context, false)
    }

    pub(crate) fn render_with_updates(
        &self,
        tokenizer: &dyn Tokenizer,
        conversation: &mut Conversation,
        max_context: u32,
        updates: bool,
    ) -> Result<Prompt, ApiError> {
        let prompt = match conversation {
            Conversation::Mistral { request, .. } if self.dialect == ChatDialect::Raw => self.raw(tokenizer, request, max_context)?,
            Conversation::Mistral { request, effort } => self.conversation(tokenizer, request, *effort, max_context, updates)?,
            Conversation::Native(request) => self.native(tokenizer, request, max_context)?,
        };
        check_length("messages", &prompt.tokens, max_context)?;
        Ok(prompt)
    }

    /// The token that every text of the model begins with, if there is one.
    pub fn first(&self, tokenizer: &dyn Tokenizer) -> Option<TokenId> {
        match &self.format {
            Some(format) => format.grammar.bos().and_then(|name| tokenizer.special(name)),
            None => Some(tokenizer.special("<s>").unwrap_or(self.bos)),
        }
    }

    /// Tokenises a text that is no conversation (`prompt` of `/v1/completions`), with `special` behind
    /// [the token](Self::first) that every text of the model begins with. It is held to the same limit.
    ///
    /// It is read as the model's own tokenizer reads a text. That of a model with a format of its own
    /// takes the name of a control token for the token, which is how a prompt that a client has laid out
    /// itself gets them; `mistral_common` does not, and has such a client send token ids.
    pub fn text(&self, tokenizer: &dyn Tokenizer, text: &str, special: bool, max_context: u32) -> Result<Vec<TokenId>, ApiError> {
        let mut tokens: Vec<TokenId> = self.first(tokenizer).filter(|_| special).into_iter().collect();
        let pieces = if self.format.is_some() { at_names(tokenizer, text) } else { vec![(text, None)] };
        let at_least = |longest| pieces.iter().map(|(text, control)| text.len().div_ceil(longest) + control.iter().len()).sum::<usize>();
        self.can_fit("prompt", tokenizer, max_context, |longest| tokens.len() + at_least(longest))?;
        for (text, control) in pieces {
            tokenizer.encode(text, &mut tokens);
            tokens.extend(control);
        }
        check_length("prompt", &tokens, max_context)?;
        Ok(tokens)
    }

    fn native(&self, tokenizer: &dyn Tokenizer, request: &NativeRequest, max_context: u32) -> Result<Prompt, ApiError> {
        let format = self.format.as_ref().ok_or_else(|| ApiError::internal("a request for a chat format this server has none of"))?;
        let (rendered, start) = format.render(request).map_err(|(field, e)| template_error(field, e))?;
        self.can_fit("messages", tokenizer, max_context, |longest| rendered.at_least(longest))?;
        let tokens = rendered.tokens(tokenizer).map_err(render_error)?;
        Ok(Prompt { tokens, pictures: vec![], start, markup: Markup::Native(format.grammar, request.signatures.clone()) })
    }

    fn conversation(
        &self,
        tokenizer: &dyn Tokenizer,
        request: &mut template::ChatRequest,
        effort: Option<ReasoningEffort>,
        max_context: u32,
        updates: bool,
    ) -> Result<Prompt, ApiError> {
        // The template would give a request without an effort the tokenizer's default; the server's
        // default is the one that counts, so the effort is always spelled out.
        let effort = effort.or(self.default_effort).unwrap_or(ReasoningEffort::None);
        request.reasoning_effort = Some(effort.as_str().to_owned());
        let rendered = self.template.render_with_updates(request, updates).map_err(render_error)?;
        self.can_fit("messages", tokenizer, max_context, |longest| rendered.at_least(longest))?;
        let parallel = crate::chat::ENCODE_READERS.try_with(|readers| rendered.parallel_tokens(tokenizer, readers)).ok().flatten();
        let tokens = parallel.unwrap_or_else(|| rendered.tokens(tokenizer)).map_err(render_error)?;
        let pictures = rendered.pictures(tokenizer, &tokens);
        Ok(Prompt { tokens, pictures, start: Start::of(&rendered), markup: Markup::Tekken })
    }

    /// The most bytes a token stands for.
    fn longest_token(&self, tokenizer: &dyn Tokenizer) -> usize {
        *self.longest_token.get_or_init(|| (0..tokenizer.vocab_size()).map(|id| tokenizer.token_bytes(id).len()).max().unwrap_or(0).max(1))
    }

    /// The first `most` tokens of a text that is no part of the prompt (`prediction`). Of a text that
    /// has more whatever its tokens are, no more is read than they can stand for.
    pub fn hint(&self, tokenizer: &dyn Tokenizer, text: &str, most: usize) -> Vec<TokenId> {
        let mut end = text.len();
        if end > most {
            end = end.min(most.saturating_mul(self.longest_token(tokenizer)));
            while !text.is_char_boundary(end) {
                end -= 1;
            }
        }
        let mut tokens = vec![];
        tokenizer.encode(&text[..end], &mut tokens);
        tokens.truncate(most);
        tokens
    }

    /// Tokenising takes a second for 32 MiB of text: that is not spent on a prompt whose length alone
    /// says that it is too long, whatever its tokens are. `at_least(n)`: the fewest tokens it can be
    /// if none stands for more than `n` bytes. `param` is the field it comes from.
    fn can_fit(&self, param: &str, tokenizer: &dyn Tokenizer, max_context: u32, at_least: impl Fn(usize) -> usize) -> Result<(), ApiError> {
        // No token stands for less than a byte: that many are the most it can be.
        if at_least(1) < max_context as usize {
            return Ok(());
        }
        match at_least(self.longest_token(tokenizer)) {
            n if n >= max_context as usize => Err(ApiError::context_length_exceeded_by_far(param, n, max_context)),
            _ => Ok(()),
        }
    }

    /// `ChatDialect::Raw`: `<s>` and the messages' text, one after the other.
    fn raw(&self, tokenizer: &dyn Tokenizer, request: &template::ChatRequest, max_context: u32) -> Result<Prompt, ApiError> {
        if request.tools.as_ref().is_some_and(|t| !t.is_empty()) && request.tool_choice != ToolChoice::None {
            return Err(ApiError::unsupported_parameter("tools", "this model has no chat template for tools"));
        }
        let (mut text, mut pictures) = (String::new(), false);
        let mut add = |content: &Content| match content {
            Content::Text(s) => text.push_str(s),
            Content::Chunks(chunks) => chunks.iter().for_each(|c| match c {
                Chunk::Text(s) | Chunk::Think { thinking: s, .. } => text.push_str(s),
                Chunk::Picture(_) => pictures = true,
            }),
        };
        for m in &request.messages {
            match m {
                Message::System { content } | Message::User { content } | Message::Tool { content, .. } => add(content),
                Message::Assistant { content, .. } => content.iter().for_each(&mut add),
            }
        }
        if pictures {
            return Err(ApiError::unsupported_content("messages", "this model has no chat template for pictures"));
        }
        self.can_fit("messages", tokenizer, max_context, |longest| 1 + text.len().div_ceil(longest))?;
        let mut tokens = vec![tokenizer.special("<s>").unwrap_or(self.bos)];
        tokenizer.encode(&text, &mut tokens);
        Ok(Prompt { tokens, pictures: vec![], start: Start::Content, markup: Markup::Tekken })
    }
}

/// Whether a prompt leaves room for a token.
pub(crate) fn check_length(param: &str, tokens: &[TokenId], max_context: u32) -> Result<(), ApiError> {
    if tokens.len() >= max_context as usize {
        return Err(ApiError::context_length_exceeded(param, tokens.len(), max_context));
    }
    Ok(())
}

/// A request the template refuses to lay out: its tools, or — everything else it checks at that
/// point — its conversation.
fn render_error(e: TemplateError) -> ApiError {
    let param = match e.kind {
        ErrorKind::InvalidTool | ErrorKind::InvalidToolSchema => "tools",
        _ => "messages",
    };
    template_error(param, e)
}

#[cfg(test)]
pub(crate) mod tests {
    use sparkplug_core::ByteTokenizer;

    use super::*;
    use crate::schema::{ChatRequest, Limits};

    /// The special tokens of Tekken v15 at their real ids (§6.4); bytes are tokens from 1000 on.
    pub(crate) fn tekken_like() -> ByteTokenizer {
        let mut specials: Vec<String> = (0..1000).map(|i| format!("<SPECIAL_{i}>")).collect();
        for (id, name) in [
            (0, "<unk>"),
            (1, "<s>"),
            (2, "</s>"),
            (3, "[INST]"),
            (4, "[/INST]"),
            (5, "[AVAILABLE_TOOLS]"),
            (6, "[/AVAILABLE_TOOLS]"),
            (7, "[TOOL_RESULTS]"),
            (8, "[/TOOL_RESULTS]"),
            (9, "[TOOL_CALLS]"),
            (17, "[SYSTEM_PROMPT]"),
            (18, "[/SYSTEM_PROMPT]"),
            (32, "[ARGS]"),
            (33, "[CALL_ID]"),
            (34, "[THINK]"),
            (35, "[/THINK]"),
            (36, "[MODEL_SETTINGS]"),
            (37, "[/MODEL_SETTINGS]"),
        ] {
            specials[id] = name.to_string();
        }
        ByteTokenizer { n_special: 1000, specials }
    }

    /// The tiny fixture's specials: no `[CALL_ID]`, no `[MODEL_SETTINGS]`, other ids.
    pub(crate) fn fixture_like() -> ByteTokenizer {
        let names = [
            "<unk>",
            "<s>",
            "</s>",
            "[INST]",
            "[/INST]",
            "[AVAILABLE_TOOLS]",
            "[/AVAILABLE_TOOLS]",
            "[TOOL_RESULTS]",
            "[/TOOL_RESULTS]",
            "[TOOL_CALLS]",
            "<pad>",
            "[SYSTEM_PROMPT]",
            "[/SYSTEM_PROMPT]",
            "[THINK]",
            "[/THINK]",
            "[ARGS]",
        ];
        ByteTokenizer { n_special: 16, specials: names.iter().map(|s| s.to_string()).collect() }
    }

    fn request(body: &str) -> ChatRequest {
        let served = vec!["m".to_string()];
        ChatRequest::parse(
            body.as_bytes(),
            &Limits { served: &served, strict: false, vocab_size: 1256, grammar: None, pictures: None, openai_effort_aliases: false },
        )
        .unwrap()
    }

    /// Token ids as text, control tokens by name.
    fn show(t: &ByteTokenizer, tokens: &[TokenId]) -> String {
        let mut out = String::new();
        let mut bytes = vec![];
        for &id in tokens {
            if t.is_special(id) {
                out.push_str(&String::from_utf8(std::mem::take(&mut bytes)).unwrap());
                out.push_str(&t.specials[id as usize]);
            } else {
                bytes.extend(t.token_bytes(id));
            }
        }
        out.push_str(&String::from_utf8(bytes).unwrap());
        out
    }

    fn render_with(t: &ByteTokenizer, default: Option<ReasoningEffort>, body: &str) -> Result<(String, Start), ApiError> {
        let mut req = request(body);
        let prompt = Renderer::new(t, ChatDialect::MistralV15, 1, default).render(t, &mut req.prompt, u32::MAX)?;
        Ok((show(t, &prompt.tokens), prompt.start))
    }

    fn render(body: &str) -> (String, Start) {
        render_with(&tekken_like(), Some(ReasoningEffort::High), body).unwrap()
    }

    fn refused(body: &str) -> (u16, &'static str, Option<String>) {
        let e = render_with(&tekken_like(), Some(ReasoningEffort::High), body).unwrap_err();
        (e.status.as_u16(), e.code, e.param)
    }

    const HIGH: &str = r#"[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]"#;
    const TOOLS: &str = r#""tools": [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]"#;
    const TOOLS_JSON: &str = r#"[{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]"#;

    #[test]
    fn the_parser_markers_are_looked_up_by_name() {
        let sp = Specials::of(&tekken_like(), &[2]);
        assert_eq!((sp.ends, sp.think, sp.tool_calls, sp.args, sp.call_id), (vec![2], Some((34, 35)), Some(9), Some(32), Some(33)));
        let sp = Specials::of(&fixture_like(), &[2]);
        assert_eq!((sp.ends, sp.think, sp.tool_calls, sp.args, sp.call_id), (vec![2], Some((13, 14)), Some(9), Some(15), None));
        // A tokenizer without names: the architecture's EOS, and nothing to parse.
        let sp = Specials::of(&ByteTokenizer { n_special: 3, specials: vec![] }, &[2]);
        assert_eq!(sp, Specials { ends: vec![2], think: None, tool_calls: None, args: None, call_id: None });

        let t = tekken_like();
        assert_eq!(control_token_name(&t, 9), Some("[TOOL_CALLS]"));
        assert_eq!(control_token_name(&t, 35), Some("[/THINK]"));
        assert_eq!(control_token_name(&t, 2), Some("</s>"));
        assert_eq!(control_token_name(&t, 500), None, "a reserved special token has no name here");
        assert_eq!(control_token_name(&t, 1000 + u32::from(b'a')), None);
        for name in CONTROL_TOKENS {
            if let Some(id) = t.special(name) {
                assert_eq!(control_token_name(&t, id), Some(name));
            }
        }
    }

    #[test]
    fn a_response_ends_at_every_end_token_of_the_model() {
        let with = |names: &[&str]| ByteTokenizer { n_special: names.len() as u32, specials: names.iter().map(|s| s.to_string()).collect() };
        // As in Muse-Glimmer's and Qwen4's tokenizers: what ends a text and what ends a turn. `<|eom|>`
        // ends a message, after which the turn goes on.
        let muse = with(&["<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]);
        assert_eq!(Specials::of(&muse, &[1]).ends, [1, 5], "the EOS, and the one it does not name");
        assert_eq!(Specials::of(&muse, &[1, 5]).ends, [1, 5], "each once");
        let qwen4 = with(&["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>"]);
        assert_eq!(Specials::of(&qwen4, &[2, 0]).ends, [2, 0], "in the model's order");
        assert_eq!(Specials::of(&qwen4, &[2]).ends, [2, 0]);
        // What the model says counts, whatever its tokenizer calls it.
        assert_eq!(Specials::of(&tekken_like(), &[2, 11, 12]).ends, [2, 11, 12]);
        assert_eq!(control_token_name(&muse, 5), Some("<|eot|>"));
        assert_eq!((control_token_name(&qwen4, 2), control_token_name(&qwen4, 3)), (Some("<|im_end|>"), Some("<think>")));
    }

    #[test]
    fn token_text_shows_each_token_on_its_own() {
        let t = tekken_like();
        assert_eq!(token_text(&t, 3), "[INST]");
        assert_eq!(token_text(&t, 1000 + u32::from(b'x')), "x");
        for byte in "é".bytes() {
            assert_eq!(token_text(&t, 1000 + u32::from(byte)), "\u{fffd}");
        }
    }

    #[test]
    fn the_default_effort_is_the_servers() {
        let ask = r#"{"model": "m", "messages": [{"role": "user", "content": "hi"}]}"#;
        let with = |effort: &str| ask.replace("\"messages\"", &format!("\"reasoning_effort\": \"{effort}\", \"messages\""));
        let t = tekken_like();
        let text = |default, body: &str| render_with(&t, default, body).unwrap().0;
        assert_eq!(text(Some(ReasoningEffort::High), ask), format!("<s>{HIGH}[INST]hi[/INST]"));
        assert_eq!(text(Some(ReasoningEffort::Low), ask), "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        // No default: a request that names no effort gets no settings.
        assert_eq!(text(None, ask), "<s>[INST]hi[/INST]");
        assert_eq!(text(Some(ReasoningEffort::None), ask), "<s>[INST]hi[/INST]");
        // The request's effort wins, and "none" leaves the block out.
        assert_eq!(text(Some(ReasoningEffort::High), &with("max")), "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(text(None, &with("high")), format!("<s>{HIGH}[INST]hi[/INST]"));
        assert_eq!(text(Some(ReasoningEffort::High), &with("none")), "<s>[INST]hi[/INST]");
        // A tokenizer without the markers has no settings to render, whatever is asked.
        let fixture = fixture_like();
        assert_eq!(render_with(&fixture, Some(ReasoningEffort::High), &with("max")).unwrap().0, "<s>[INST]hi[/INST]");
    }

    #[test]
    fn the_parser_starts_where_the_prompt_ends() {
        let ask = |rest: &str| format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "q"}}{rest}"#);
        let (text, start) = render(&ask("]}"));
        assert_eq!((text, start), (format!("<s>{HIGH}[INST]q[/INST]"), Start::Content));
        // A prefix is continued: no </s>, trailing spaces gone.
        let (text, start) = render(&ask(r#", {"role": "assistant", "content": "The answer is  ", "prefix": true}]}"#));
        assert_eq!((text, start), (format!("<s>{HIGH}[INST]q[/INST]The answer is"), Start::Content));
        // An open reasoning block is continued as reasoning; a closed one as content.
        let open = r#", {"role": "assistant", "prefix": true, "content": [{"type": "thinking", "thinking": "Let me", "closed": false}]}]}"#;
        assert_eq!(render(&ask(open)), (format!("<s>{HIGH}[INST]q[/INST][THINK]Let me"), Start::Reasoning));
        let closed = r#", {"role": "assistant", "prefix": true, "content": [{"type": "thinking", "thinking": "Done."}, {"type": "text", "text": "So"}]}]}"#;
        assert_eq!(render(&ask(closed)), (format!("<s>{HIGH}[INST]q[/INST][THINK]Done.[/THINK]So"), Start::Content));
        // Forced tool choices are prompt prefixes.
        let tools = format!("<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS]{HIGH}[INST]q[/INST]");
        assert_eq!(render(&ask(&format!("], {TOOLS}}}"))), (tools.clone(), Start::Content));
        assert_eq!(render(&ask(&format!(r#"], {TOOLS}, "tool_choice": "required"}}"#))), (format!("{tools}[TOOL_CALLS]"), Start::ToolName));
        let named = format!(r#"], {TOOLS}, "tool_choice": {{"type": "function", "function": {{"name": "get_weather"}}}}}}"#);
        assert_eq!(render(&ask(&named)), (format!("{tools}[TOOL_CALLS]get_weather[ARGS]"), Start::ToolArgs { name: "get_weather".into() }));
        // "none" hides the tools.
        assert_eq!(render(&ask(&format!(r#"], {TOOLS}, "tool_choice": "none"}}"#))), (format!("<s>{HIGH}[INST]q[/INST]"), Start::Content));
        // A tool call forced after an open reasoning block ends the reasoning.
        let both = format!(r#"{}, {TOOLS}, "tool_choice": "required"}}"#, open.trim_end_matches('}'));
        assert_eq!(render(&ask(&both)).1, Start::ToolName);
    }

    #[test]
    fn a_whole_conversation_on_the_fixture_tokenizer() {
        let body = r#"{"model": "m", "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Weather in "}, {"type": "text", "text": "Paris?"}]},
            {"role": "assistant", "reasoning": "I need the tool.", "content": "", "tool_calls": [
                {"id": "a1B2c3D4e", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "a1B2c3D4e", "content": "18°C"},
            {"role": "user", "content": "Thanks"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]}"#;
        let (text, start) = render_with(&fixture_like(), Some(ReasoningEffort::High), body).unwrap();
        assert_eq!(
            text,
            "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]\
             [AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}][/AVAILABLE_TOOLS]\
             [INST]Weather in Paris?[/INST][THINK]I need the tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>\
             [TOOL_RESULTS]18°C[/TOOL_RESULTS][INST]Thanks[/INST]"
        );
        assert_eq!(start, Start::Content);
    }

    #[test]
    fn what_the_template_refuses_is_an_invalid_value_of_its_field() {
        let invalid = |param: &str| (400, "invalid_value", Some(param.to_owned()));
        // A finished assistant turn cannot be continued.
        assert_eq!(refused(r#"{"model": "m", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}"#), invalid("messages"));
        // A reasoning part in a system message (§6.4).
        assert_eq!(
            refused(
                r#"{"model": "m", "messages": [{"role": "system", "content": [{"type": "thinking", "thinking": "x"}]}, {"role": "user", "content": "q"}]}"#
            ),
            invalid("messages")
        );
        // A tool result without its call.
        assert_eq!(
            refused(r#"{"model": "m", "messages": [{"role": "user", "content": "q"}, {"role": "tool", "tool_call_id": "a1B2c3D4e", "content": "r"}]}"#),
            invalid("messages")
        );
        // Tools: a name the reference refuses, parameters that are no JSON Schema.
        let tool = |function: &str| {
            format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "q"}}], "tools": [{{"type": "function", "function": {function}}}]}}"#)
        };
        assert_eq!(refused(&tool(r#"{"name": "not a name"}"#)), invalid("tools"));
        assert_eq!(refused(&tool(r#"{"name": "f", "parameters": {"type": "no-such-type"}}"#)), invalid("tools"));
        // Hidden tools are still checked.
        let hidden = tool(r#"{"name": "not a name"}"#).replace("\"tools\"", "\"tool_choice\": \"none\", \"tools\"");
        assert_eq!(refused(&hidden), invalid("tools"));
    }

    #[test]
    fn a_tokenizer_without_the_control_tokens_cannot_render_what_needs_them() {
        let names = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]"];
        let bare = ByteTokenizer { n_special: 5, specials: names.iter().map(|s| s.to_string()).collect() };
        let plain = r#"{"model": "m", "messages": [{"role": "user", "content": "hi"}]}"#;
        assert_eq!(render_with(&bare, Some(ReasoningEffort::High), plain).unwrap().0, "<s>[INST]hi[/INST]");
        let system = r#"{"model": "m", "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]}"#;
        let e = render_with(&bare, None, system).unwrap_err();
        assert_eq!((e.status.as_u16(), e.code, e.param.as_deref()), (400, "unsupported_parameter", None));
        assert!(e.message.contains("[SYSTEM_PROMPT]"), "{}", e.message);
    }

    #[test]
    fn the_raw_dialect_is_bos_and_text() {
        let t = fixture_like();
        let raw = Renderer::new(&t, ChatDialect::Raw, 1, Some(ReasoningEffort::High));
        let mut req = request(
            r#"{"model": "m", "messages": [{"role": "system", "content": "S. "}, {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                {"role": "assistant", "content": " c", "prefix": true}]}"#,
        );
        let prompt = raw.render(&t, &mut req.prompt, 1024).unwrap();
        assert_eq!((show(&t, &prompt.tokens), prompt.start), ("<s>S. ab c".to_string(), Start::Content));
        let mut tools =
            request(r#"{"model": "m", "messages": [{"role": "user", "content": "q"}], "tools": [{"type": "function", "function": {"name": "f"}}]}"#);
        let e = raw.render(&t, &mut tools.prompt, 1024).unwrap_err();
        assert_eq!((e.code, e.param.as_deref()), ("unsupported_parameter", Some("tools")));
        // A tokenizer that does not name <s>: the architecture's BOS.
        let nameless = ByteTokenizer { n_special: 3, specials: vec![] };
        let mut req = request(r#"{"model": "m", "messages": [{"role": "user", "content": "a"}]}"#);
        assert_eq!(Renderer::new(&nameless, ChatDialect::Raw, 1, None).render(&nameless, &mut req.prompt, 1024).unwrap().tokens, vec![1, 3 + u32::from(b'a')]);
    }

    /// Bytes are tokens, and so are runs of eight times the same byte.
    struct Runs(ByteTokenizer);

    impl Tokenizer for Runs {
        fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
            let mut bytes = text.as_bytes();
            while let Some(&b) = bytes.first() {
                let run = bytes.len() >= 8 && bytes[..8].iter().all(|&x| x == b);
                out.push(self.0.n_special + b as u32 + if run { 256 } else { 0 });
                bytes = &bytes[if run { 8 } else { 1 }..];
            }
        }
        fn special(&self, name: &str) -> Option<TokenId> {
            self.0.special(name)
        }
        fn decode_stream(&self) -> Box<dyn sparkplug_core::StreamDecoder> {
            self.0.decode_stream()
        }
        fn is_special(&self, id: TokenId) -> bool {
            self.0.is_special(id)
        }
        fn vocab_size(&self) -> u32 {
            self.0.vocab_size() + 256
        }
        fn token_bytes(&self, id: TokenId) -> Vec<u8> {
            match id.checked_sub(self.0.vocab_size()) {
                Some(b) => vec![b as u8; 8],
                None => self.0.token_bytes(id),
            }
        }
    }

    #[test]
    fn a_prompt_too_long_whatever_its_tokens_are_is_not_counted() {
        let t = Runs(tekken_like());
        for (dialect, around) in [(ChatDialect::MistralV15, 3), (ChatDialect::Raw, 1)] {
            let r = Renderer::new(&t, dialect, 1, None);
            let render = |text: &str| {
                let mut req = request(&format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "{text}"}}]}}"#));
                r.render(&t, &mut req.prompt, 100).map(|p| p.tokens.len()).map_err(|e| (e.code, e.message))
            };
            let refused = |n: usize, how: &str| Err(("context_length_exceeded", format!("prompt is {how}{n} tokens; the context limit is 100")));
            // The longest tokens there are: one token has to fit after the prompt, and does.
            assert_eq!(render(&"x".repeat(8 * (99 - around))), Ok(99), "{dialect:?}");
            // The same length in the shortest tokens is too long, which only tokenising tells.
            assert_eq!(render(&"xy".repeat(4 * (99 - around))), refused(8 * (99 - around) + around, ""), "{dialect:?}");
            // One byte more is too long in any tokens.
            assert_eq!(render(&"x".repeat(8 * (99 - around) + 1)), refused(100, "at least "), "{dialect:?}");
            assert_eq!(render(&"xy".repeat(4_000)), refused(1_000 + around, "at least "), "{dialect:?}");
        }
    }
}

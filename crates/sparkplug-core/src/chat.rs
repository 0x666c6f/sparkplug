//! Prompt rendering for conversations without tools (API_AND_CLI.md §6.4): `ChatDialect::render`.
//!
//! `MistralV15` reproduces what `mistral_common` 2.0.0rc1 does to a chat-completion request
//! (`MistralTokenizer.encode_chat_completion`), in its three stages:
//!
//! 1. **Normalisation.** Consecutive messages of one role are merged: user texts, and assistant
//!    texts, are joined with `"\n\n"`, empty ones skipped; system messages stay one by one. An
//!    assistant message with reasoning contributes `[THINK] reasoning [/THINK]` then its text, and
//!    the merged message is then a list of segments, which a prefix does not strip.
//! 2. **Validation.** At least one message; a lone message is a user or a system message; the last of
//!    several is not an assistant message unless it is a prefix; no system message right after an
//!    assistant message; every assistant message has content; a prefix comes last; the reasoning
//!    effort is one the tokenizer accepts.
//! 3. **Encoding.** `<s>`, then per message: `[SYSTEM_PROMPT] T(text) [/SYSTEM_PROMPT]`;
//!    `settings? [INST] T(text) [/INST]`, the settings on the first user message only;
//!    `T(text)` or its segments, then `</s>` unless the message is a prefix — whose trailing spaces
//!    are removed when it is plain text.
//!
//! The golden corpus `crates/sparkplug-format/tests/data/tok_golden_v15.json` (T-TOK, the subset
//! without tools; `tools/tok_golden.py`) is the arbiter; this module is checked against it.
use crate::arch::ChatDialect;
use crate::ids::TokenId;
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

/// One message of a request. A content given as text parts is their concatenation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    /// An assistant message's reasoning (`reasoning` or `reasoning_content` in OpenAI's format); an
    /// empty string is no reasoning.
    pub reasoning: Option<String>,
    /// The last assistant message, to be continued by the model.
    pub prefix: bool,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<String>) -> ChatMessage {
        ChatMessage { role, content: content.into(), reasoning: None, prefix: false }
    }
    pub fn system(content: impl Into<String>) -> ChatMessage {
        ChatMessage::new(Role::System, content)
    }
    pub fn user(content: impl Into<String>) -> ChatMessage {
        ChatMessage::new(Role::User, content)
    }
    pub fn assistant(content: impl Into<String>) -> ChatMessage {
        ChatMessage::new(Role::Assistant, content)
    }
}

/// What the prompt is rendered from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Conversation {
    pub messages: Vec<ChatMessage>,
    /// `None` takes the tokenizer's default, [`V15_DEFAULT_REASONING_EFFORT`].
    pub reasoning_effort: Option<String>,
}

/// The reasoning efforts the checkpoint's tokenizer accepts, and the one it applies when a request
/// sets none (`tekken.json`, `model_settings_builder.reasoning_effort`).
pub const V15_REASONING_EFFORTS: [&str; 3] = ["low", "high", "max"];
pub const V15_DEFAULT_REASONING_EFFORT: &str = "high";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderError {
    Empty,
    /// A conversation of one message that is not a user or a system message.
    LoneMessage(Role),
    /// The last of several messages is an assistant message that is not a prefix.
    EndsWithAssistant,
    /// A message whose role may not follow the one before it.
    Order {
        after: Role,
        role: Role,
    },
    /// An assistant message without content or reasoning (after merging).
    EmptyAssistant,
    PrefixNotLast,
    ReasoningEffort(String),
    /// The tokenizer lacks a special token the prompt needs.
    MissingSpecial(&'static str),
    /// `ChatDialect::Raw` renders a single user message.
    RawNeedsOneUserMessage,
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RenderError::Empty => write!(f, "the conversation must have at least one message"),
            RenderError::LoneMessage(r) => write!(f, "a conversation of one message must start with a user or a system message, not {}", r.name()),
            RenderError::EndsWithAssistant => write!(f, "the last message must be a user message, or an assistant message with \"prefix\": true"),
            RenderError::Order { after, role } => write!(f, "a {} message cannot follow an {} message", role.name(), after.name()),
            RenderError::EmptyAssistant => write!(f, "an assistant message must have content"),
            RenderError::PrefixNotLast => write!(f, "an assistant message with \"prefix\": true must be the last message"),
            RenderError::ReasoningEffort(v) => write!(f, "reasoning_effort {v:?} is not one of {}", V15_REASONING_EFFORTS.join(", ")),
            RenderError::MissingSpecial(s) => write!(f, "the tokenizer has no {s} token"),
            RenderError::RawNeedsOneUserMessage => write!(f, "a raw prompt is one user message"),
        }
    }
}

impl std::error::Error for RenderError {}

impl ChatDialect {
    /// The token ids of the prompt for `c`.
    ///
    /// A tokenizer without `[MODEL_SETTINGS]` (the tiny fixture's) gets no settings block; every
    /// other special token a prompt needs must exist.
    pub fn render(self, t: &dyn Tokenizer, c: &Conversation) -> Result<Vec<TokenId>, RenderError> {
        match self {
            ChatDialect::MistralV15 => render_v15(t, c),
            ChatDialect::Raw => match c.messages.as_slice() {
                [m] if m.role == Role::User => {
                    let mut ids = vec![special(t, "<s>")?];
                    t.encode(&m.content, &mut ids);
                    Ok(ids)
                }
                _ => Err(RenderError::RawNeedsOneUserMessage),
            },
        }
    }
}

enum Segment<'a> {
    Text(String),
    Think(&'a str),
}

enum Turn<'a> {
    System(&'a str),
    User(String),
    /// `listed`: the merged content is a list of segments (it holds reasoning), not one text.
    Assistant {
        segments: Vec<Segment<'a>>,
        listed: bool,
        prefix: bool,
    },
}

impl Turn<'_> {
    fn role(&self) -> Role {
        match self {
            Turn::System(_) => Role::System,
            Turn::User(_) => Role::User,
            Turn::Assistant { .. } => Role::Assistant,
        }
    }
}

/// Stage 1: one turn per system message and per run of user or assistant messages.
fn normalise(messages: &[ChatMessage]) -> Vec<Turn<'_>> {
    let mut turns = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let role = messages[i].role;
        let n = messages[i..].iter().take_while(|m| m.role == role).count();
        let run = &messages[i..i + n];
        i += n;
        match role {
            Role::System => turns.extend(run.iter().map(|m| Turn::System(&m.content))),
            Role::User => {
                let texts: Vec<&str> = run.iter().map(|m| m.content.as_str()).filter(|s| !s.is_empty()).collect();
                turns.push(Turn::User(texts.join("\n\n")));
            }
            Role::Assistant => {
                let (mut segments, mut text) = (Vec::new(), String::new());
                for m in run {
                    match m.reasoning.as_deref().filter(|r| !r.is_empty()) {
                        None if m.content.is_empty() => {}
                        None => {
                            if !text.is_empty() {
                                text.push_str("\n\n");
                            }
                            text.push_str(&m.content);
                        }
                        // Reasoning ends the text before it; no separator after it.
                        Some(r) => {
                            if !text.is_empty() {
                                segments.push(Segment::Text(std::mem::take(&mut text)));
                            }
                            segments.push(Segment::Think(r));
                            text.push_str(&m.content);
                        }
                    }
                }
                let listed = !segments.is_empty();
                if !text.is_empty() {
                    segments.push(Segment::Text(text));
                }
                turns.push(Turn::Assistant { segments, listed, prefix: run.iter().any(|m| m.prefix) });
            }
        }
    }
    turns
}

/// Stage 2.
fn validate(turns: &[Turn<'_>], effort: &str) -> Result<(), RenderError> {
    match turns {
        [] => return Err(RenderError::Empty),
        [only] if only.role() == Role::Assistant => return Err(RenderError::LoneMessage(only.role())),
        [_, .., Turn::Assistant { prefix: false, .. }] => return Err(RenderError::EndsWithAssistant),
        _ => {}
    }
    for w in turns.windows(2) {
        if w[0].role() == Role::Assistant && w[1].role() == Role::System {
            return Err(RenderError::Order { after: Role::Assistant, role: Role::System });
        }
    }
    for (i, turn) in turns.iter().enumerate() {
        if let Turn::Assistant { segments, prefix, .. } = turn {
            if segments.is_empty() {
                return Err(RenderError::EmptyAssistant);
            }
            if *prefix && i + 1 != turns.len() {
                return Err(RenderError::PrefixNotLast);
            }
        }
    }
    if !V15_REASONING_EFFORTS.contains(&effort) {
        return Err(RenderError::ReasoningEffort(effort.to_string()));
    }
    Ok(())
}

fn special(t: &dyn Tokenizer, name: &'static str) -> Result<TokenId, RenderError> {
    t.special(name).ok_or(RenderError::MissingSpecial(name))
}

fn render_v15(t: &dyn Tokenizer, c: &Conversation) -> Result<Vec<TokenId>, RenderError> {
    let turns = normalise(&c.messages);
    let effort = c.reasoning_effort.as_deref().unwrap_or(V15_DEFAULT_REASONING_EFFORT);
    validate(&turns, effort)?;

    // Stage 3. The settings' JSON is `json.dumps` of one key with a value of plain ASCII.
    let settings = match (t.special("[MODEL_SETTINGS]"), t.special("[/MODEL_SETTINGS]")) {
        (Some(open), Some(close)) => {
            let mut ids = vec![open];
            t.encode(&format!("{{\"reasoning_effort\": \"{effort}\"}}"), &mut ids);
            ids.push(close);
            ids
        }
        _ => Vec::new(),
    };
    let mut ids = vec![special(t, "<s>")?];
    let mut first_user = true;
    for turn in &turns {
        match turn {
            Turn::System(text) => {
                ids.push(special(t, "[SYSTEM_PROMPT]")?);
                t.encode(text, &mut ids);
                ids.push(special(t, "[/SYSTEM_PROMPT]")?);
            }
            Turn::User(text) => {
                if std::mem::take(&mut first_user) {
                    ids.extend_from_slice(&settings);
                }
                ids.push(special(t, "[INST]")?);
                t.encode(text, &mut ids);
                ids.push(special(t, "[/INST]")?);
            }
            Turn::Assistant { segments, listed, prefix } => {
                for s in segments {
                    match s {
                        // Only a prefix that is one plain text loses its trailing spaces.
                        Segment::Text(text) if *prefix && !listed => t.encode(text.trim_end_matches(' '), &mut ids),
                        Segment::Text(text) => t.encode(text, &mut ids),
                        Segment::Think(r) => {
                            ids.push(special(t, "[THINK]")?);
                            t.encode(r, &mut ids);
                            ids.push(special(t, "[/THINK]")?);
                        }
                    }
                }
                if !prefix {
                    ids.push(special(t, "</s>")?);
                }
            }
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::ByteTokenizer;

    const SPECIALS: [&str; 11] =
        ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"];

    fn tok(n: usize) -> ByteTokenizer {
        ByteTokenizer { n_special: n as u32, specials: SPECIALS[..n].iter().map(|s| s.to_string()).collect() }
    }

    /// Renders with every marker and spells the ids back: specials by name, bytes as text.
    fn show(c: &Conversation) -> Result<String, RenderError> {
        let t = tok(SPECIALS.len());
        let ids = ChatDialect::MistralV15.render(&t, c)?;
        Ok(ids.iter().map(|&i| SPECIALS.get(i as usize).map(|s| s.to_string()).unwrap_or_else(|| ((i - 11) as u8 as char).to_string())).collect())
    }

    fn conv(messages: Vec<ChatMessage>) -> Conversation {
        Conversation { messages, reasoning_effort: None }
    }

    fn with_reasoning(content: &str, reasoning: &str) -> ChatMessage {
        ChatMessage { reasoning: Some(reasoning.into()), ..ChatMessage::assistant(content) }
    }

    fn prefix(m: ChatMessage) -> ChatMessage {
        ChatMessage { prefix: true, ..m }
    }

    const S: &str = r#"[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]"#;

    #[test]
    fn settings_default_and_go_on_the_first_user_message_only() {
        let c = conv(vec![ChatMessage::system("S"), ChatMessage::user("a"), ChatMessage::assistant("b"), ChatMessage::user("c")]);
        assert_eq!(show(&c).unwrap(), format!("<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]{S}[INST]a[/INST]b</s>[INST]c[/INST]"));
        let low = Conversation { reasoning_effort: Some("low".into()), ..conv(vec![ChatMessage::user("a")]) };
        assert_eq!(show(&low).unwrap(), r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]a[/INST]"#);
        assert_eq!(show(&conv(vec![ChatMessage::system("S")])).unwrap(), "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]", "no user message, no settings");
        for bad in ["none", "medium", "HIGH"] {
            let c = Conversation { reasoning_effort: Some(bad.into()), ..conv(vec![ChatMessage::user("a")]) };
            assert_eq!(show(&c), Err(RenderError::ReasoningEffort(bad.into())));
        }
    }

    #[test]
    fn consecutive_messages_merge() {
        let c = conv(vec![
            ChatMessage::user("a"),
            ChatMessage::user(""),
            ChatMessage::user("b"),
            ChatMessage::system("1"),
            ChatMessage::system("2"),
            ChatMessage::user("c"),
        ]);
        assert_eq!(show(&c).unwrap(), format!("<s>{S}[INST]a\n\nb[/INST][SYSTEM_PROMPT]1[/SYSTEM_PROMPT][SYSTEM_PROMPT]2[/SYSTEM_PROMPT][INST]c[/INST]"));
        let c = conv(vec![ChatMessage::user("q"), ChatMessage::assistant("x"), ChatMessage::assistant("y"), ChatMessage::user("n")]);
        assert_eq!(show(&c).unwrap(), format!("<s>{S}[INST]q[/INST]x\n\ny</s>[INST]n[/INST]"));
    }

    #[test]
    fn reasoning_is_a_think_segment_without_separators() {
        let q = || ChatMessage::user("q");
        let n = || ChatMessage::user("n");
        let c = conv(vec![q(), with_reasoning("a1", "r1"), with_reasoning("a2", "r2"), n()]);
        assert_eq!(show(&c).unwrap(), format!("<s>{S}[INST]q[/INST][THINK]r1[/THINK]a1[THINK]r2[/THINK]a2</s>[INST]n[/INST]"));
        let c = conv(vec![q(), ChatMessage::assistant("a1"), with_reasoning("a2", "r2"), n()]);
        assert_eq!(show(&c).unwrap(), format!("<s>{S}[INST]q[/INST]a1[THINK]r2[/THINK]a2</s>[INST]n[/INST]"));
        let c = conv(vec![q(), with_reasoning("", "r1"), ChatMessage::assistant("a2"), n()]);
        assert_eq!(show(&c).unwrap(), format!("<s>{S}[INST]q[/INST][THINK]r1[/THINK]a2</s>[INST]n[/INST]"));
        let c = conv(vec![q(), with_reasoning("a", ""), n()]);
        assert_eq!(show(&c).unwrap(), format!("<s>{S}[INST]q[/INST]a</s>[INST]n[/INST]"), "empty reasoning is none");
    }

    #[test]
    fn a_prefix_is_continued_and_loses_trailing_spaces_only_as_plain_text() {
        let q = || ChatMessage::user("q");
        assert_eq!(show(&conv(vec![q(), prefix(ChatMessage::assistant("x \t  "))])).unwrap(), format!("<s>{S}[INST]q[/INST]x \t"));
        assert_eq!(show(&conv(vec![q(), prefix(with_reasoning("x  ", "r"))])).unwrap(), format!("<s>{S}[INST]q[/INST][THINK]r[/THINK]x  "));
        assert_eq!(show(&conv(vec![q(), ChatMessage::assistant("a "), prefix(ChatMessage::assistant("b "))])).unwrap(), format!("<s>{S}[INST]q[/INST]a \n\nb"));
        assert_eq!(show(&conv(vec![q(), prefix(ChatMessage::assistant("x")), ChatMessage::user("y")])), Err(RenderError::PrefixNotLast));
    }

    #[test]
    fn structure_is_validated_after_merging() {
        let a = ChatMessage::assistant;
        let u = ChatMessage::user;
        assert_eq!(show(&conv(vec![])), Err(RenderError::Empty));
        assert_eq!(show(&conv(vec![a("x")])), Err(RenderError::LoneMessage(Role::Assistant)));
        assert_eq!(show(&conv(vec![a("x"), a("y")])), Err(RenderError::LoneMessage(Role::Assistant)), "two assistant messages are one");
        assert_eq!(show(&conv(vec![u("q"), a("x")])), Err(RenderError::EndsWithAssistant));
        assert_eq!(show(&conv(vec![u("q"), a(""), u("n")])), Err(RenderError::EmptyAssistant));
        assert_eq!(show(&conv(vec![u("q"), a("x"), ChatMessage::system("s"), u("n")])), Err(RenderError::Order { after: Role::Assistant, role: Role::System }));
        // Allowed: an assistant message first, an empty user message, a system message last.
        assert_eq!(show(&conv(vec![a("hi"), u("q")])).unwrap(), format!("<s>hi</s>{S}[INST]q[/INST]"));
        assert_eq!(show(&conv(vec![u("")])).unwrap(), format!("<s>{S}[INST][/INST]"));
        assert_eq!(show(&conv(vec![u("q"), ChatMessage::system("s")])).unwrap(), format!("<s>{S}[INST]q[/INST][SYSTEM_PROMPT]s[/SYSTEM_PROMPT]"));
    }

    #[test]
    fn missing_markers() {
        // Without [MODEL_SETTINGS]: no settings block. Without [THINK]: an error when reasoning needs it.
        let t = tok(9);
        let ids = ChatDialect::MistralV15.render(&t, &conv(vec![ChatMessage::user("a")])).unwrap();
        assert_eq!(ids, vec![1, 3, 9 + b'a' as u32, 4]);
        let t = tok(7);
        let c = conv(vec![ChatMessage::user("q"), with_reasoning("a", "r"), ChatMessage::user("n")]);
        assert_eq!(ChatDialect::MistralV15.render(&t, &c), Err(RenderError::MissingSpecial("[THINK]")));
    }

    #[test]
    fn raw_is_one_user_message() {
        let t = tok(3);
        assert_eq!(ChatDialect::Raw.render(&t, &conv(vec![ChatMessage::user("hi")])).unwrap(), vec![1, 3 + b'h' as u32, 3 + b'i' as u32]);
        assert_eq!(ChatDialect::Raw.render(&t, &conv(vec![ChatMessage::system("s")])), Err(RenderError::RawNeedsOneUserMessage));
    }
}

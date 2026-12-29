//! The output parser (API_AND_CLI.md §6.5): token ids in, reasoning, content and tool calls out.
//! [`Reader`] is what the server asks of one; [`Parser`] reads the markup of Tekken v15. The models
//! with a chat format of their own have theirs in [`crate::template`].
//!
//! ```text
//!                  [THINK]                    [/THINK]
//!      ┌─────────► Reasoning ────────────────────────────┐
//!      │               │ [TOOL_CALLS]                     ▼
//!   Content ───────────┼──────────────► ToolName ──[ARGS]──► ToolArgs ──[TOOL_CALLS]──► ToolName …
//!      ▲  [TOOL_CALLS] │                    │ [CALL_ID]         │
//!      └───────────────┘                    ▼                   │ </s>
//!                                       ToolCallId ──[ARGS]─────┘──────────► End
//! ```
//!
//! It consumes ids, so text that merely looks like a marker cannot confuse it, and it works one
//! token at a time, so a marker or a character split across steps or stream chunks is no special
//! case. Special tokens never come back as text.
use std::sync::Arc;

use sparkplug_core::ids::TokenId;
use sparkplug_core::{StreamDecoder, Tokenizer};

use crate::prompt::{Specials, Start};
use crate::template::{Grammar, Signatures};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Content,
    Reasoning,
    ToolName,
    /// Text that is dropped: the id the model gave the call, or the arguments of a call without a name.
    ToolCallId,
    ToolArgs,
    End,
}

/// A piece of the response, in generation order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Content(String),
    Reasoning(String),
    /// `[ARGS]` arrived: call `index` has its name; its arguments follow.
    ToolCall {
        index: usize,
        id: String,
        name: String,
    },
    ToolArgs {
        index: usize,
        text: String,
    },
}

impl Piece {
    /// Appends `other` if it continues this piece (same kind, same call).
    fn absorb(&mut self, other: &Piece) -> bool {
        match (self, other) {
            (Piece::Content(a), Piece::Content(b)) | (Piece::Reasoning(a), Piece::Reasoning(b)) => a.push_str(b),
            (Piece::ToolArgs { index: i, text: a }, Piece::ToolArgs { index: j, text: b }) if i == j => a.push_str(b),
            _ => return false,
        }
        true
    }
}

/// Appends `piece` to `out`, merged into the last piece when it continues it; empty text is dropped.
pub fn push_piece(out: &mut Vec<Piece>, piece: Piece) {
    let empty = match &piece {
        Piece::Content(t) | Piece::Reasoning(t) | Piece::ToolArgs { text: t, .. } => t.is_empty(),
        Piece::ToolCall { .. } => false,
    };
    if empty || out.last_mut().is_some_and(|last| last.absorb(&piece)) {
        return;
    }
    out.push(piece);
}

/// What the caller does after a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    Continue,
    /// An end token: the response is complete.
    Done,
    /// A tool call beyond the ones the response may have: it is complete without it.
    Enough,
}

/// What an answer is written in.
#[derive(Debug, Clone, PartialEq)]
pub enum Markup {
    /// Nothing: it is a text, whatever is in it.
    Plain,
    /// The control tokens of Tekken v15.
    Tekken,
    /// The marks and tags of the model's own format, with the types its tools declare.
    Native(Grammar, Arc<Signatures>),
}

impl Markup {
    /// The reader of an answer that starts where the prompt left off, and what is known of the answer
    /// before its first token. It has at most `max_calls` tool calls; `seed` feeds their ids.
    pub fn reader(&self, t: &dyn Tokenizer, sp: &Specials, start: &Start, max_calls: usize, seed: u64) -> (Box<dyn Reader>, Vec<Piece>) {
        let sp = match self {
            Markup::Native(grammar, signatures) => return grammar.reader(t, &sp.ends, start, signatures.clone(), max_calls, seed),
            Markup::Plain => sp.plain(),
            Markup::Tekken => sp.clone(),
        };
        let (parser, first) = Parser::new(sp, t.decode_stream(), start, max_calls, seed);
        (Box::new(parser), first)
    }
}

/// Reads the tokens of one answer, in whatever markup the model writes.
pub trait Reader: Send {
    /// Feeds one generated token.
    fn push(&mut self, id: TokenId, out: &mut Vec<Piece>) -> Flow;

    /// The end of generation, unless [`Reader::push`] has said so. `complete` is false when the output
    /// was cut (`max_tokens`, context, a stop string): what was still being written is then not passed
    /// off as complete.
    fn finish(&mut self, complete: bool, out: &mut Vec<Piece>);

    /// Whether the next text goes on with the content so far: only then is there anything to wait for
    /// if that ends like the beginning of a stop string.
    fn in_content(&self) -> bool;

    /// Whether the answer is over: nothing that follows is part of it.
    fn over(&self) -> bool;

    /// Tokens of reasoning: its text and the markup around it.
    fn reasoning_tokens(&self) -> u32;

    /// A later call began but was cut before it could be announced. Its name must stay private.
    fn cut_in_later_call(&self) -> bool {
        false
    }

    /// Whether the model has closed its last thought, also after [`Reader::finish`]. A format whose answers cannot
    /// be continued need not say.
    fn thought_closed(&self) -> bool {
        false
    }
}

impl Reader for Parser {
    fn push(&mut self, id: TokenId, out: &mut Vec<Piece>) -> Flow {
        Parser::push(self, id, out)
    }
    fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) {
        Parser::finish(self, complete, out)
    }
    fn in_content(&self) -> bool {
        self.state == State::Content
    }
    fn over(&self) -> bool {
        self.state == State::End
    }
    fn reasoning_tokens(&self) -> u32 {
        self.reasoning_tokens
    }
    fn cut_in_later_call(&self) -> bool {
        self.cut_in_later_call
    }
    fn thought_closed(&self) -> bool {
        self.thought_closed
    }
}

pub struct Parser {
    sp: Specials,
    decoder: Box<dyn StreamDecoder>,
    state: State,
    max_calls: usize,
    /// The name of the call being read (`ToolName`).
    name: String,
    /// Calls announced so far.
    calls: usize,
    reasoning_tokens: u32,
    thought_closed: bool,
    cut_in_later_call: bool,
    ids: IdSource,
}

impl Parser {
    /// A parser starting where the prompt left off. The response ends where it would exceed
    /// `max_calls` tool calls: the model is then in the middle of a call it was not to make, and has
    /// nothing else to say. `seed` feeds the tool-call ids.
    pub fn new(sp: Specials, decoder: Box<dyn StreamDecoder>, start: &Start, max_calls: usize, seed: u64) -> (Parser, Vec<Piece>) {
        let mut p = Parser {
            sp,
            decoder,
            state: State::Content,
            max_calls,
            name: String::new(),
            calls: 0,
            reasoning_tokens: 0,
            thought_closed: false,
            cut_in_later_call: false,
            ids: IdSource::new(seed),
        };
        let mut first = vec![];
        match start {
            Start::Content | Start::AnyCall => {}
            Start::Reasoning => p.state = State::Reasoning,
            Start::ToolName => p.state = State::ToolName,
            Start::ToolArgs { name } => {
                p.announce(name.clone(), &mut first);
                p.state = State::ToolArgs;
            }
        }
        (p, first)
    }

    pub fn state(&self) -> State {
        self.state
    }

    /// Tool calls announced so far.
    pub fn tool_calls(&self) -> usize {
        self.calls
    }

    /// Tokens of reasoning: its text and the `[THINK]` / `[/THINK]` markers around it.
    pub fn reasoning_tokens(&self) -> u32 {
        self.reasoning_tokens
    }

    /// Text goes where the state says.
    fn text(&mut self, text: String, out: &mut Vec<Piece>) {
        if text.is_empty() {
            return;
        }
        match self.state {
            State::Content => push_piece(out, Piece::Content(text)),
            State::Reasoning => push_piece(out, Piece::Reasoning(text)),
            State::ToolName => self.name.push_str(&text),
            State::ToolArgs => push_piece(out, Piece::ToolArgs { index: self.calls - 1, text }),
            State::ToolCallId | State::End => {}
        }
    }

    /// Leaves the current state: bytes of an unfinished character belong to it.
    fn switch(&mut self, to: State, out: &mut Vec<Piece>) {
        let rest = self.decoder.finish();
        self.text(rest, out);
        self.state = to;
    }

    /// The call named `name` becomes call `calls`.
    fn announce(&mut self, name: String, out: &mut Vec<Piece>) {
        out.push(Piece::ToolCall { index: self.calls, id: self.ids.next_id(), name });
        self.calls += 1;
    }

    /// The model is done with the name: announces the call and says so. Whitespace around a name is
    /// not part of it, since no function can be declared under such a name; a blank one is no call.
    fn name_read(&mut self, out: &mut Vec<Piece>) -> bool {
        let name = std::mem::take(&mut self.name);
        let name = name.trim();
        if !name.is_empty() {
            self.announce(name.to_owned(), out);
        }
        !name.is_empty()
    }

    /// The call being read ends without `[ARGS]`: it has no arguments, `{}`.
    fn close_call(&mut self, out: &mut Vec<Piece>) {
        self.switch(self.state, out);
        if self.name_read(out) {
            out.push(Piece::ToolArgs { index: self.calls - 1, text: "{}".into() });
        }
    }

    /// Feeds one generated token.
    pub fn push(&mut self, id: TokenId, out: &mut Vec<Piece>) -> Flow {
        if self.state == State::End {
            return Flow::Done;
        }
        let is = |marker: Option<TokenId>| marker == Some(id);
        if self.sp.ends.contains(&id) {
            self.finish(true, out);
            return Flow::Done;
        }
        if is(self.sp.tool_calls) {
            if matches!(self.state, State::ToolName | State::ToolCallId) {
                self.close_call(out);
            }
            self.switch(State::ToolName, out);
            if self.calls >= self.max_calls {
                self.state = State::End;
                return Flow::Enough;
            }
            return Flow::Continue;
        }
        match self.state {
            State::Content if is(self.sp.think.map(|t| t.0)) => {
                self.reasoning_tokens += 1;
                self.thought_closed = false;
                self.switch(State::Reasoning, out);
            }
            State::Reasoning if is(self.sp.think.map(|t| t.1)) => {
                self.reasoning_tokens += 1;
                self.thought_closed = true;
                self.switch(State::Content, out);
            }
            State::ToolName if is(self.sp.args) => {
                self.switch(State::ToolName, out);
                self.state = if self.name_read(out) { State::ToolArgs } else { State::ToolCallId };
            }
            State::ToolName if is(self.sp.call_id) => self.switch(State::ToolCallId, out),
            State::ToolCallId if is(self.sp.args) => {
                // The name was complete before the id. Without one the arguments are dropped as well.
                self.switch(State::ToolCallId, out);
                if self.name_read(out) {
                    self.state = State::ToolArgs;
                }
            }
            state => {
                if state == State::Reasoning {
                    self.reasoning_tokens += 1;
                }
                // Any other special decodes to nothing.
                let text = self.decoder.push(id);
                self.text(text, out);
            }
        }
        Flow::Continue
    }

    /// The end of generation. `complete` is false when the output was cut (`max_tokens`, context,
    /// a stop string): a name still being read is then dropped rather than announced half-read.
    pub fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) {
        if self.state == State::End {
            return;
        }
        // The next [TOOL_CALLS] starts a batch even before [ARGS] gives the client a second call.
        // ToolCallId also discards arguments after a blank name, which is not a call.
        self.cut_in_later_call =
            !complete && self.calls > 0 && (self.state == State::ToolName || self.state == State::ToolCallId && !self.name.trim().is_empty());
        if complete && matches!(self.state, State::ToolName | State::ToolCallId) {
            self.close_call(out);
        }
        self.switch(State::End, out);
    }
}

/// Tool-call ids: 9 alphanumeric characters, the format of the baseline's Mistral parser.
#[derive(Debug)]
pub(crate) struct IdSource(u64);

impl IdSource {
    pub fn new(seed: u64) -> IdSource {
        IdSource(seed)
    }

    pub fn next_id(&mut self) -> String {
        random_alphanumeric(&mut self.0, 9)
    }
}

/// SplitMix64.
pub fn next_random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `n` characters of `[0-9A-Za-z]`.
pub fn random_alphanumeric(state: &mut u64, n: usize) -> String {
    const ALPHABET: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    (0..n).map(|_| ALPHABET[(next_random(state) % 62) as usize] as char).collect()
}

#[cfg(test)]
mod tests {
    use sparkplug_core::{ByteTokenizer, Tokenizer};

    use super::*;
    use crate::prompt::tests::{fixture_like, tekken_like};

    /// A scripted output: text is tokenised, `<…>` / `[…]` items are specials by name.
    fn ids(t: &ByteTokenizer, script: &[&str]) -> Vec<TokenId> {
        let mut out = vec![];
        for item in script {
            match t.special(item) {
                Some(id) => out.push(id),
                None => t.encode(item, &mut out),
            }
        }
        out
    }

    /// No limit on the tool calls.
    const ANY: usize = usize::MAX;

    struct Parsed {
        pieces: Vec<Piece>,
        consumed: usize,
        done: bool,
        reasoning_tokens: u32,
        state: State,
    }

    fn parse_with(t: &ByteTokenizer, start: Start, max_calls: usize, complete: bool, script: &[&str]) -> Parsed {
        let tokens = ids(t, script);
        let (mut p, mut pieces) = Parser::new(Specials::of(t, &[2]), t.decode_stream(), &start, max_calls, 7);
        let (mut consumed, mut done) = (0, false);
        for &id in &tokens {
            consumed += 1;
            if p.push(id, &mut pieces) != Flow::Continue {
                done = true;
                break;
            }
        }
        if !done {
            p.finish(complete, &mut pieces);
        }
        assert_eq!(p.state(), State::End);
        Parsed { pieces, consumed, done, reasoning_tokens: p.reasoning_tokens(), state: p.state() }
    }

    fn parse(script: &[&str]) -> Vec<Piece> {
        let p = parse_with(&tekken_like(), Start::Content, ANY, true, script);
        assert_eq!(p.state, State::End);
        p.pieces
    }

    fn content(s: &str) -> Piece {
        Piece::Content(s.into())
    }
    fn reasoning(s: &str) -> Piece {
        Piece::Reasoning(s.into())
    }
    fn args(index: usize, s: &str) -> Piece {
        Piece::ToolArgs { index, text: s.into() }
    }
    /// A call announcement, whatever its id.
    fn call(index: usize, name: &str) -> Piece {
        Piece::ToolCall { index, id: String::new(), name: name.into() }
    }
    fn no_ids(pieces: &[Piece]) -> Vec<Piece> {
        pieces
            .iter()
            .cloned()
            .map(|p| match p {
                Piece::ToolCall { index, name, .. } => Piece::ToolCall { index, id: String::new(), name },
                other => other,
            })
            .collect()
    }

    #[test]
    fn content_ends_at_eos() {
        let p = parse_with(&tekken_like(), Start::Content, ANY, true, &["Hello", " world", "</s>", "ignored"]);
        assert_eq!((p.pieces, p.consumed, p.done, p.reasoning_tokens), (vec![content("Hello world")], 12, true, 0));
        // Without EOS (max_tokens), the text so far.
        let p = parse_with(&tekken_like(), Start::Content, ANY, false, &["Hello"]);
        assert_eq!((p.pieces, p.done), (vec![content("Hello")], false));
        assert_eq!(parse(&["</s>"]), vec![]);
    }

    #[test]
    fn a_response_ends_at_any_of_its_end_tokens() {
        let t = tekken_like();
        // `<SPECIAL_500>` ends a turn too, by what the model says of itself; `<SPECIAL_501>` does not.
        for (end, others) in [("</s>", "<SPECIAL_501>"), ("<SPECIAL_500>", "<SPECIAL_501>")] {
            for (script, want) in [
                (vec!["Hi", others, "!", end, "ignored"], vec![content("Hi!")]),
                (vec!["[THINK]", "all", end], vec![reasoning("all")]),
                (vec!["[TOOL_CALLS]", "now", end], vec![call(0, "now"), args(0, "{}")]),
            ] {
                let (mut p, mut out) = Parser::new(Specials::of(&t, &[2, 500]), t.decode_stream(), &Start::Content, ANY, 1);
                let flows: Vec<Flow> = ids(&t, &script).into_iter().map(|id| p.push(id, &mut out)).take_while(|f| *f == Flow::Continue).collect();
                assert_eq!((no_ids(&out), p.state()), (want, State::End), "{script:?}");
                let before = script.iter().take_while(|item| **item != end).copied().collect::<Vec<_>>();
                assert_eq!(flows.len(), ids(&t, &before).len(), "it ends there, not before: {script:?}");
            }
        }
    }

    #[test]
    fn reasoning_then_content() {
        let p = parse_with(&tekken_like(), Start::Content, ANY, true, &["[THINK]", "Let me think.", "[/THINK]", "The answer.", "</s>"]);
        assert_eq!(p.pieces, vec![reasoning("Let me think."), content("The answer.")]);
        // The two markers and the 13 bytes of reasoning text.
        assert_eq!(p.reasoning_tokens, 15);
        // Content, reasoning, content again: pieces keep the order.
        assert_eq!(
            parse(&["A", "[THINK]", "B", "[/THINK]", "C", "[THINK]", "D", "[/THINK]", "</s>"]),
            vec![content("A"), reasoning("B"), content("C"), reasoning("D")]
        );
        // Reasoning cut by the end of generation, and reasoning ended by EOS.
        assert_eq!(parse_with(&tekken_like(), Start::Content, ANY, false, &["[THINK]", "half"]).pieces, vec![reasoning("half")]);
        assert_eq!(parse(&["[THINK]", "all", "</s>"]), vec![reasoning("all")]);
        // An empty block produces nothing.
        assert_eq!(parse(&["[THINK]", "[/THINK]", "x", "</s>"]), vec![content("x")]);
    }

    #[test]
    fn a_prompt_that_ends_in_reasoning_starts_there() {
        let p = parse_with(&tekken_like(), Start::Reasoning, ANY, true, &["more", "[/THINK]", "done", "</s>"]);
        assert_eq!((p.pieces, p.reasoning_tokens), (vec![reasoning("more"), content("done")], 5));
    }

    #[test]
    fn a_tool_call_is_announced_at_args_and_its_arguments_follow() {
        let pieces = parse(&["[TOOL_CALLS]", "get_weather", "[ARGS]", r#"{"city": "Paris"}"#, "</s>"]);
        assert_eq!(no_ids(&pieces), vec![call(0, "get_weather"), args(0, r#"{"city": "Paris"}"#)]);
        let Piece::ToolCall { id, .. } = &pieces[0] else { panic!() };
        assert!(id.len() == 9 && id.chars().all(|c| c.is_ascii_alphanumeric()), "{id}");
    }

    #[test]
    fn content_then_several_calls_with_distinct_ids() {
        let pieces =
            parse(&["I will check.", "[TOOL_CALLS]", "a", "[ARGS]", "{}", "[TOOL_CALLS]", "b", "[ARGS]", r#"{"x": 1}"#, "[TOOL_CALLS]", "c", "[ARGS]", "</s>"]);
        assert_eq!(no_ids(&pieces), vec![content("I will check."), call(0, "a"), args(0, "{}"), call(1, "b"), args(1, r#"{"x": 1}"#), call(2, "c")]);
        let ids: Vec<&String> = pieces.iter().filter_map(|p| if let Piece::ToolCall { id, .. } = p { Some(id) } else { None }).collect();
        assert!(ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2], "{ids:?}");
    }

    #[test]
    fn a_tool_call_ends_reasoning() {
        let p = parse_with(&tekken_like(), Start::Content, ANY, true, &["[THINK]", "need it", "[TOOL_CALLS]", "f", "[ARGS]", "{}", "</s>"]);
        assert_eq!(no_ids(&p.pieces), vec![reasoning("need it"), call(0, "f"), args(0, "{}")]);
        assert_eq!(p.reasoning_tokens, 8, "[THINK] and seven bytes");
    }

    #[test]
    fn a_call_id_is_discarded() {
        let pieces = parse(&["[TOOL_CALLS]", "f", "[CALL_ID]", "abc123xyz", "[ARGS]", r#"{"a": 1}"#, "</s>"]);
        assert_eq!(no_ids(&pieces), vec![call(0, "f"), args(0, r#"{"a": 1}"#)]);
        let Piece::ToolCall { id, .. } = &pieces[0] else { panic!() };
        assert_ne!(id, "abc123xyz", "ids are ours");
        // A tokenizer without [CALL_ID] (the tiny fixture) parses calls all the same.
        let p = parse_with(&fixture_like(), Start::Content, ANY, true, &["[TOOL_CALLS]", "f", "[ARGS]", "{}", "</s>"]);
        assert_eq!(no_ids(&p.pieces), vec![call(0, "f"), args(0, "{}")]);
    }

    #[test]
    fn forced_tool_choice_starts_in_the_tool_states() {
        // "required": the prompt ended with [TOOL_CALLS].
        let p = parse_with(&tekken_like(), Start::ToolName, ANY, true, &["f", "[ARGS]", "{}", "</s>"]);
        assert_eq!(no_ids(&p.pieces), vec![call(0, "f"), args(0, "{}")]);
        // A named function: the prompt ended with [TOOL_CALLS] name [ARGS]; the call is announced at once.
        let start = Start::ToolArgs { name: "get_weather".into() };
        let (parser, first) = Parser::new(Specials::of(&tekken_like(), &[2]), tekken_like().decode_stream(), &start, ANY, 1);
        assert_eq!((no_ids(&first), parser.state(), parser.tool_calls()), (vec![call(0, "get_weather")], State::ToolArgs, 1));
        let p = parse_with(&tekken_like(), start, ANY, true, &[r#"{"city": "Paris"}"#, "[TOOL_CALLS]", "g", "[ARGS]", "1", "</s>"]);
        assert_eq!(no_ids(&p.pieces), vec![call(0, "get_weather"), args(0, r#"{"city": "Paris"}"#), call(1, "g"), args(1, "1")]);
    }

    #[test]
    fn without_parallel_tool_calls_the_second_call_ends_the_response() {
        let script = ["[TOOL_CALLS]", "a", "[ARGS]", "{}", "[TOOL_CALLS]", "b", "[ARGS]", "{}", "</s>"];
        let p = parse_with(&tekken_like(), Start::Content, 1, true, &script);
        assert_eq!((no_ids(&p.pieces), p.done, p.consumed), (vec![call(0, "a"), args(0, "{}")], true, 6));
        // Forced calls count: the first [TOOL_CALLS] was in the prompt.
        let p = parse_with(&tekken_like(), Start::ToolName, 1, true, &["a", "[ARGS]", "{}", "[TOOL_CALLS]", "b"]);
        assert_eq!((no_ids(&p.pieces), p.done, p.consumed), (vec![call(0, "a"), args(0, "{}")], true, 5));
        let named = Start::ToolArgs { name: "a".into() };
        let p = parse_with(&tekken_like(), named, 1, true, &["{}", "[TOOL_CALLS]", "b"]);
        assert_eq!((no_ids(&p.pieces), p.done, p.consumed), (vec![call(0, "a"), args(0, "{}")], true, 3));
    }

    #[test]
    fn where_no_call_is_allowed_the_first_one_ends_the_response() {
        for (script, want, consumed) in [
            (&["Hé", "[TOOL_CALLS]", "f", "[ARGS]", "{}", "</s>"][..], vec![content("Hé")], 4),
            (&["[THINK]", "r", "[TOOL_CALLS]", "f"], vec![reasoning("r")], 3),
            (&["[TOOL_CALLS]", "f", "[ARGS]", "{}", "</s>"], vec![], 1),
            (&["no call", "</s>"], vec![content("no call")], 8),
        ] {
            let p = parse_with(&tekken_like(), Start::Content, 0, true, script);
            assert_eq!((p.pieces, p.done, p.consumed), (want, true, consumed), "{script:?}");
        }
        // What was held back of a character that never ended belongs to the text before the call.
        let t = tekken_like();
        let (mut p, mut out) = Parser::new(Specials::of(&t, &[2]), t.decode_stream(), &Start::Content, 0, 1);
        let half = 1000 + 0xC3;
        assert_eq!((p.push(half, &mut out), p.push(9, &mut out)), (Flow::Continue, Flow::Enough));
        assert_eq!(out, vec![content("\u{FFFD}")]);
    }

    #[test]
    fn a_name_without_arguments() {
        // Ended by EOS or by the next call: a call with no arguments.
        assert_eq!(no_ids(&parse(&["[TOOL_CALLS]", "now", "</s>"])), vec![call(0, "now"), args(0, "{}")]);
        assert_eq!(
            no_ids(&parse(&["[TOOL_CALLS]", "now", "[TOOL_CALLS]", "f", "[ARGS]", "1", "</s>"])),
            vec![call(0, "now"), args(0, "{}"), call(1, "f"), args(1, "1")]
        );
        // Cut while the name was being read: not a call.
        let p = parse_with(&tekken_like(), Start::Content, ANY, false, &["x", "[TOOL_CALLS]", "get_wea"]);
        assert_eq!(p.pieces, vec![content("x")]);
        // The generation ended there by itself: a call.
        let p = parse_with(&tekken_like(), Start::Content, ANY, true, &["[TOOL_CALLS]", "now"]);
        assert_eq!(no_ids(&p.pieces), vec![call(0, "now"), args(0, "{}")]);
        // A call that ends after the model's id for it has no arguments either.
        assert_eq!(
            no_ids(&parse(&["[TOOL_CALLS]", "f", "[CALL_ID]", "abc", "[TOOL_CALLS]", "g", "[CALL_ID]", "def", "</s>"])),
            vec![call(0, "f"), args(0, "{}"), call(1, "g"), args(1, "{}")]
        );
    }

    #[test]
    fn a_cut_before_the_next_announcement_keeps_the_first_call_alone() {
        let t = tekken_like();
        for (tail, cut) in [
            (&[][..], false),
            (&["[TOOL_CALLS]"], true),
            (&["[TOOL_CALLS]", "g"], true),
            (&["[TOOL_CALLS]", "g", "[CALL_ID]", "abc"], true),
            (&["[TOOL_CALLS]", " ", "[ARGS]", "1"], false),
            (&["[TOOL_CALLS]", " ", "[CALL_ID]"], false),
        ] {
            let (mut p, mut out) = Parser::new(Specials::of(&t, &[2]), t.decode_stream(), &Start::Content, ANY, 7);
            for id in ids(&t, &[&["[TOOL_CALLS]", "f", "[ARGS]", "{}"][..], tail].concat()) {
                assert_eq!(p.push(id, &mut out), Flow::Continue);
            }
            p.finish(false, &mut out);
            assert_eq!(p.cut_in_later_call(), cut, "{tail:?}");
            assert_eq!(no_ids(&out), vec![call(0, "f"), args(0, "{}")]);
        }
    }

    #[test]
    fn a_name_comes_without_the_whitespace_around_it_and_a_blank_one_is_no_call() {
        for end in [&["[ARGS]", "1", "</s>"][..], &["[CALL_ID]", "abc", "[ARGS]", "1", "</s>"]] {
            for written in [" get_weather", "get_weather\n", " \t get_weather \u{a0}"] {
                let pieces = parse(&[&["[TOOL_CALLS]", written], end].concat());
                assert_eq!(no_ids(&pieces), vec![call(0, "get_weather"), args(0, "1")], "{written:?}");
            }
        }
        assert_eq!(no_ids(&parse(&["[TOOL_CALLS]", " now ", "</s>"])), vec![call(0, "now"), args(0, "{}")]);
        // Inside a name it is what the model wrote.
        assert_eq!(no_ids(&parse(&["[TOOL_CALLS]", " get weather ", "</s>"])), vec![call(0, "get weather"), args(0, "{}")]);
        for blank in ["", " ", "\n"] {
            assert_eq!(parse(&["[TOOL_CALLS]", blank, "</s>"]), vec![], "{blank:?}");
            assert_eq!(parse(&["[TOOL_CALLS]", blank, "[TOOL_CALLS]", blank, "</s>"]), vec![], "{blank:?}");
            // Nobody can run a call without a name: its arguments go with it, the next call does not.
            for id in [&[][..], &["[CALL_ID]", "abc"]] {
                let script = [&["Hm", "[TOOL_CALLS]", blank], id, &["[ARGS]", "{}", "[ARGS]", "x", "[TOOL_CALLS]", "f", "[ARGS]", "1", "</s>"]].concat();
                assert_eq!(no_ids(&parse(&script)), vec![content("Hm"), call(0, "f"), args(0, "1")], "{script:?}");
            }
        }
        // A forced call is announced under the name the client declared, as it is.
        let start = Start::ToolArgs { name: "f\n".into() };
        let (_, first) = Parser::new(Specials::of(&tekken_like(), &[2]), tekken_like().decode_stream(), &start, ANY, 1);
        assert_eq!(no_ids(&first), vec![call(0, "f\n")]);
    }

    #[test]
    fn specials_never_come_back_as_text() {
        // Markers out of place and unrelated specials are dropped; text around them is kept.
        let pieces = parse(&["a", "[/THINK]", "b", "[INST]", "c", "[ARGS]", "d", "<s>", "[CALL_ID]", "[/INST]", "<SPECIAL_500>", "e", "</s>"]);
        assert_eq!(pieces, vec![content("abcde")]);
        let pieces = parse(&["[THINK]", "r", "[THINK]", "[ARGS]", "s", "[/THINK]", "</s>"]);
        assert_eq!(pieces, vec![reasoning("rs")]);
        let pieces = parse(&["[TOOL_CALLS]", "f", "[THINK]", "[ARGS]", "{", "[/THINK]", "[ARGS]", "[CALL_ID]", "}", "</s>"]);
        assert_eq!(no_ids(&pieces), vec![call(0, "f"), args(0, "{}")]);
        // Text that looks like a marker is text: these are the bytes of "[TOOL_CALLS]", not the token.
        let t = tekken_like();
        let mut tokens = vec![];
        t.encode("[TOOL_CALLS]f[ARGS]{}</s>", &mut tokens);
        let (mut p, mut out) = Parser::new(Specials::of(&t, &[2]), t.decode_stream(), &Start::Content, ANY, 1);
        assert!(tokens.iter().all(|&id| p.push(id, &mut out) == Flow::Continue));
        p.finish(true, &mut out);
        assert_eq!(out, vec![content("[TOOL_CALLS]f[ARGS]{}</s>")]);
    }

    #[test]
    fn characters_split_across_tokens_are_emitted_whole() {
        let t = tekken_like();
        let mut tokens = vec![];
        t.encode("é€😀", &mut tokens);
        assert_eq!(tokens.len(), 9, "one token per byte");
        let (mut p, _) = Parser::new(Specials::of(&t, &[2]), t.decode_stream(), &Start::Content, ANY, 1);
        let mut per_token = vec![];
        for &id in &tokens {
            let mut out = vec![];
            p.push(id, &mut out);
            per_token.push(out);
        }
        let texts: Vec<String> = per_token.iter().map(|o| o.iter().map(|p| if let Piece::Content(s) = p { s.as_str() } else { "?" }).collect()).collect();
        assert_eq!(texts, ["", "é", "", "", "€", "", "", "", "😀"]);
        // A character cut by a state change or by the end is flushed as U+FFFD into the state it began in.
        let first_two = &tokens[2..4];
        let (mut p, mut out) = Parser::new(Specials::of(&t, &[2]), t.decode_stream(), &Start::Content, ANY, 1);
        p.push(first_two[0], &mut out);
        p.push(first_two[1], &mut out);
        p.push(34, &mut out); // [THINK]
        p.push(1000 + b'r' as u32, &mut out);
        p.finish(false, &mut out);
        assert_eq!(out, vec![content("\u{FFFD}"), reasoning("r")]);
    }

    #[test]
    fn the_result_does_not_depend_on_how_tokens_are_grouped() {
        let t = tekken_like();
        let script = [
            "Hé ",
            "[THINK]",
            "pourquoi 😀",
            "[/THINK]",
            "voilà",
            "[TOOL_CALLS]",
            "f",
            "[ARGS]",
            r#"{"k": "v€"}"#,
            "[TOOL_CALLS]",
            "g",
            "[ARGS]",
            "[1]",
            "</s>",
        ];
        let tokens = ids(&t, &script);
        let whole = {
            let (mut p, mut out) = Parser::new(Specials::of(&t, &[2]), t.decode_stream(), &Start::Content, ANY, 3);
            tokens.iter().for_each(|&id| {
                p.push(id, &mut out);
            });
            out
        };
        assert_eq!(
            no_ids(&whole),
            vec![content("Hé "), reasoning("pourquoi 😀"), content("voilà"), call(0, "f"), args(0, r#"{"k": "v€"}"#), call(1, "g"), args(1, "[1]")]
        );
        // Chunks of every size, as steps or stream boundaries would cut them: the pieces of each
        // chunk, merged in order, are the same.
        for size in 1..=7 {
            let (mut p, mut all) = Parser::new(Specials::of(&t, &[2]), t.decode_stream(), &Start::Content, ANY, 3);
            for chunk in tokens.chunks(size) {
                let mut out = vec![];
                chunk.iter().for_each(|&id| {
                    p.push(id, &mut out);
                });
                out.into_iter().for_each(|piece| push_piece(&mut all, piece));
            }
            assert_eq!(all, whole, "chunks of {size}");
        }
    }

    #[test]
    fn ids_are_nine_alphanumerics_and_follow_the_seed() {
        let (mut a, mut b, mut c) = (5u64, 5u64, 6u64);
        let (x, y, z) = (random_alphanumeric(&mut a, 9), random_alphanumeric(&mut b, 9), random_alphanumeric(&mut c, 9));
        assert_eq!(x, y);
        assert_ne!(x, z);
        assert!(x.len() == 9 && x.chars().all(|ch| ch.is_ascii_alphanumeric()));
        assert_eq!(random_alphanumeric(&mut a, 22).len(), 22);
    }
}

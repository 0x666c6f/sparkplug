//! Muse-Glimmer's chat format, as far as it is the server's: the start of a forced call, and the answers.
//! The prompt is laid out by the renderer the server is given ([`super::ChatFormat`]).
//!
//! ```text
//! <|start|>assistant                                      the end of the prompt
//!  to=self<|message|>reasoning<|eom|>
//! <|start|>assistant to=commentary<|message|>I will look it up.<|eom|>
//! <|start|>assistant to=get_weather<|message|><atem:function_calls>
//! <atem:invoke name="get_weather">
//! <atem:parameter name="city">Paris</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls><|eot|>
//! ```
//!
//! An answer is a turn of one or more messages. Its recipient says what a message is: reasoning is said to
//! `self`, what the user reads to `user` or, while the model goes on working, as `commentary`, and a message
//! to anybody else is a call. `<|eom|>` ends a message and `<|eot|>` the turn.
use std::sync::Arc;

use sparkplug_core::ids::TokenId;
use sparkplug_core::{StreamDecoder, Tokenizer};

use super::calls::{Calls, Signatures, Tags};
use super::Rendered;
use crate::parser::{push_piece, Flow, Piece, Reader};
use crate::prompt::Start;

pub(super) const TAGS: Tags = Tags {
    call: "<atem:invoke",
    parameter: "<atem:parameter",
    name: ("name=\"", '"'),
    end_of_call: "</atem:invoke>",
    end_of_value: &["</atem:parameter>"],
    own_lines: false,
    escaped: true,
};

/// Begins a call of the function `name` for the model, as it writes one.
pub(super) fn force(prompt: &mut Rendered, name: &str) -> Start {
    // As the template writes a name in the head of a message, and between quotes.
    let head = name.replace("<|", "< |").replace(['\r', '\n'], " ");
    let quoted = head.replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;");
    prompt.more(&format!(" to={head}"));
    prompt.special("<|message|>");
    prompt.text(format!("<atem:function_calls>\n<atem:invoke name=\"{quoted}\">\n"));
    Start::ToolArgs { name: name.to_owned() }
}

/// Whom a message is to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum To {
    /// The model itself: reasoning.
    Itself,
    User,
    /// A tool: a call.
    Tool,
}

impl To {
    /// Read off the head of a message, `assistant to=user`. What is to nobody is for the user.
    fn of(head: &str) -> To {
        match head.split_once("to=").map(|(_, to)| to.split_whitespace().next().unwrap_or("")) {
            Some("self") => To::Itself,
            Some("user" | "commentary" | "") | None => To::User,
            Some(_) => To::Tool,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum At {
    /// In the head of a message: what there is of it.
    Head(String),
    Message(To),
    /// After a message.
    Between,
    End,
}

/// Reads an answer.
pub(super) struct Muse {
    ends: Vec<TokenId>,
    start: Option<TokenId>,
    message: Option<TokenId>,
    end_of_message: Option<TokenId>,
    decoder: Box<dyn StreamDecoder>,
    at: At,
    /// Tokens of the head being read, which are reasoning if the message is.
    head: u32,
    calls: Calls,
    /// Whether the user has been told anything, and the model itself; and whether the message being read
    /// is a further one. Two messages are two paragraphs.
    said: [bool; 2],
    further: bool,
    reasoning_tokens: u32,
}

impl Muse {
    pub fn new(t: &dyn Tokenizer, ends: &[TokenId], start: &Start, signatures: Arc<Signatures>, most: usize, seed: u64) -> (Muse, Vec<Piece>) {
        let mut calls = Calls::new(&TAGS, signatures, most, seed);
        let mut first = vec![];
        let at = match start {
            Start::ToolArgs { name } => {
                calls.begin(name, &mut first);
                At::Message(To::Tool)
            }
            _ => At::Head(String::new()),
        };
        let muse = Muse {
            ends: ends.to_vec(),
            start: t.special("<|start|>"),
            message: t.special("<|message|>"),
            end_of_message: t.special("<|eom|>"),
            decoder: t.decode_stream(),
            at,
            head: 0,
            calls,
            said: [false; 2],
            further: false,
            reasoning_tokens: 0,
        };
        (muse, first)
    }

    fn text(&mut self, text: String, out: &mut Vec<Piece>) -> Flow {
        if text.is_empty() {
            return Flow::Continue;
        }
        let to = match &mut self.at {
            At::Head(head) => {
                head.push_str(&text);
                return Flow::Continue;
            }
            At::Message(To::Tool) => return self.calls.push(&text, out),
            At::Message(to) => *to,
            At::Between | At::End => return Flow::Continue,
        };
        let said = &mut self.said[usize::from(to == To::Itself)];
        let paragraph = std::mem::take(&mut self.further) && *said;
        *said = true;
        let text = if paragraph { format!("\n\n{text}") } else { text };
        push_piece(out, if to == To::Itself { Piece::Reasoning(text) } else { Piece::Content(text) });
        Flow::Continue
    }

    /// Goes on to something else. The bytes of an unfinished character belong to what was before.
    fn switch(&mut self, to: At, out: &mut Vec<Piece>) {
        let rest = self.decoder.finish();
        self.text(rest, out);
        if self.at == At::Message(To::Tool) {
            self.calls.close(out);
        }
        self.at = to;
    }
}

impl Reader for Muse {
    fn push(&mut self, id: TokenId, out: &mut Vec<Piece>) -> Flow {
        if self.at == At::End {
            return Flow::Done;
        }
        let is = |marker: Option<TokenId>| marker == Some(id);
        let thinks = u32::from(self.at == At::Message(To::Itself));
        if self.ends.contains(&id) {
            self.finish(true, out);
            return Flow::Done;
        }
        if is(self.start) {
            self.switch(At::Head(String::new()), out);
            self.head = 1;
            return Flow::Continue;
        }
        if is(self.end_of_message) {
            self.reasoning_tokens += thinks;
            self.switch(At::Between, out);
            return Flow::Continue;
        }
        if let At::Head(_) = self.at {
            self.head += 1;
            if is(self.message) {
                let rest = self.decoder.finish();
                self.text(rest, out);
                let At::Head(head) = &self.at else { unreachable!("a head's text leaves it one") };
                let to = To::of(head);
                self.at = At::Message(to);
                self.further = true;
                match to {
                    To::Itself => self.reasoning_tokens += self.head,
                    To::Tool if self.calls.open() == Flow::Enough => {
                        self.at = At::End;
                        return Flow::Enough;
                    }
                    To::Tool | To::User => {}
                }
                return Flow::Continue;
            }
        }
        self.reasoning_tokens += thinks;
        // Any other control token decodes to nothing.
        let text = self.decoder.push(id);
        let flow = self.text(text, out);
        if flow == Flow::Enough {
            self.at = At::End;
        }
        flow
    }

    fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) {
        if self.at == At::End {
            return;
        }
        let rest = self.decoder.finish();
        self.text(rest, out);
        if complete && self.at == At::Message(To::Tool) {
            self.calls.close(out);
        }
        self.at = At::End;
    }

    fn cut_in_later_call(&self) -> bool {
        self.calls.cut_in_later_call()
    }

    fn in_content(&self) -> bool {
        self.at == At::Message(To::User)
    }

    fn over(&self) -> bool {
        self.at == At::End
    }

    fn reasoning_tokens(&self) -> u32 {
        self.reasoning_tokens
    }
}

#[cfg(test)]
mod tests {
    use super::super::format::tests::{read, signatures, tokenizer, Read};
    use super::super::Grammar;
    use super::*;

    const ANY: usize = usize::MAX;
    const TOOLS: &str = r#"[{"function": {"name": "f", "parameters": {"properties": {"s": {"type": "string"}, "n": {"type": "integer"}}}}}]"#;
    const F: &str = "<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"n\">7</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    const G: &str = "<atem:function_calls>\n<atem:invoke name=\"g\">\n</atem:invoke>\n</atem:function_calls>";

    fn answer(start: Start, most: usize, complete: bool, script: &[&str]) -> Read {
        read(Grammar::MuseGlimmer, &start, &signatures(TOOLS), most, complete, script)
    }

    fn call(name: &str, arguments: &str) -> (String, String) {
        (name.to_owned(), arguments.to_owned())
    }

    /// The end of a message and the beginning of the next.
    const NEXT: [&str; 3] = ["<|eom|>", "<|start|>", "assistant"];

    fn turn<'a>(messages: &[&[&'a str]]) -> Vec<&'a str> {
        let mut script = messages.join(&NEXT[..]);
        script.push("<|eot|>");
        script
    }

    #[test]
    fn a_message_is_what_its_recipient_makes_it() {
        let r = answer(Start::Content, ANY, true, &turn(&[&[" to=self", "<|message|>", "Hm."], &[" to=user", "<|message|>", "Yes."]]));
        assert_eq!((r.reasoning.as_str(), r.content.as_str(), r.order.as_str(), r.ended), ("Hm.", "Yes.", "rc", Some(Flow::Done)));
        // The head, <|message|>, the text and <|eom|>; what follows is not reasoning any more.
        assert_eq!(r.reasoning_tokens, 8 + 1 + 3 + 1);
        let r = answer(Start::Content, ANY, true, &turn(&[&[" to=commentary", "<|message|>", "I look."], &[" to=f", "<|message|>", F]]));
        assert_eq!((r.content.as_str(), r.calls, r.order.as_str(), r.reasoning_tokens), ("I look.", vec![call("f", r#"{"n": 7}"#)], "cfa", 0));
        for head in ["", " ", " to=", " to=user", " to=user ", "assistant to=user", " to=user\n"] {
            assert_eq!(answer(Start::Content, ANY, true, &[head, "<|message|>", "Yes.", "<|eot|>"]).content, "Yes.", "{head:?}");
        }
        // A further message to itself brings its whole head along: <|start|> counts too.
        let r = answer(Start::Content, ANY, true, &turn(&[&[" to=user", "<|message|>", "A"], &[" to=self", "<|message|>", "b"]]));
        assert_eq!((r.reasoning.as_str(), r.reasoning_tokens), ("b", 1 + 9 + 8 + 1 + 1), "the end of the turn is none of it");
    }

    #[test]
    fn messages_of_one_kind_are_paragraphs() {
        let user: &[&str] = &[" to=user", "<|message|>", "A"];
        let r = answer(Start::Content, ANY, true, &turn(&[&[" to=self", "<|message|>", "x"], user, &[" to=self", "<|message|>", "y"], user]));
        assert_eq!((r.reasoning.as_str(), r.content.as_str(), r.order.as_str()), ("x\n\ny", "A\n\nA", "rcrc"));
        // One without a text is none.
        let empty: &[&str] = &[" to=user", "<|message|>"];
        assert_eq!(answer(Start::Content, ANY, true, &turn(&[empty, user, empty, user, empty])).content, "A\n\nA");
    }

    #[test]
    fn an_answer_ends_with_the_turn_and_not_with_a_message() {
        for end in ["<|eot|>", "<|end_of_text|>"] {
            let r = answer(Start::Content, ANY, true, &[" to=user", "<|message|>", "Hi", end, "x"]);
            assert_eq!((r.content.as_str(), r.consumed, r.ended), ("Hi", 12, Some(Flow::Done)), "{end}");
        }
        assert_eq!(answer(Start::Content, ANY, true, &["<|eot|>"]).order, "");
        // Cut in the text, in a head, and between messages.
        for (script, content) in
            [(vec![" to=user", "<|message|>", "Hi"], "Hi"), (vec![" to=us"], ""), (vec![" to=user", "<|message|>", "Hi", "<|eom|>", "what?"], "Hi")]
        {
            let r = answer(Start::Content, ANY, false, &script);
            assert_eq!((r.content.as_str(), r.ended), (content, None), "{script:?}");
        }
    }

    #[test]
    fn a_message_to_a_tool_is_a_call() {
        let (f, g): (&[&str], &[&str]) = (&[" to=f", "<|message|>", F], &[" to=g", "<|message|>", G]);
        let r = answer(Start::Content, ANY, true, &turn(&[f, g]));
        assert_eq!((r.calls, r.order.as_str(), r.content.as_str()), (vec![call("f", r#"{"n": 7}"#), call("g", "{}")], "fafa", ""));
        // Nothing but its calls is anything; the tags are text to anybody else.
        assert_eq!(answer(Start::Content, ANY, true, &turn(&[&[" to=g", "<|message|>", "please ", G, " now"]])).calls, [call("g", "{}")]);
        assert_eq!(answer(Start::Content, ANY, true, &turn(&[&[" to=user", "<|message|>", G]])).content, G);
        // Marks that are spelled are text, other control tokens are not.
        let r = answer(Start::Content, ANY, true, &turn(&[&[" to=user", "<|message|>", "<|message |>", "<|python_tag|>", "<|message|>", "!"]]));
        assert_eq!(r.content, "<|message |>!");
    }

    #[test]
    fn a_forced_call_goes_on_from_the_prompt() {
        let named = || Start::ToolArgs { name: "f".into() };
        let rest = "<atem:parameter name=\"n\">7</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let r = answer(named(), 1, true, &[rest, "<|eot|>"]);
        assert_eq!((r.calls, r.order.as_str()), (vec![call("f", r#"{"n": 7}"#)], "fa"));
        // A further message with a call is one too many, the message before it is not.
        let r = answer(named(), 1, true, &turn(&[&[rest], &[" to=user", "<|message|>", "Hé"], &[" to=g", "<|message|>", G]]));
        assert_eq!((r.calls.len(), r.content.as_str(), r.ended), (1, "Hé", Some(Flow::Enough)));
        // The names in the prompt are written as the template writes them.
        let mut prompt = Rendered { segments: vec![] };
        assert_eq!(force(&mut prompt, "a<|b\"&'>\nc"), Start::ToolArgs { name: "a<|b\"&'>\nc".into() });
        let written: Vec<String> = prompt.segments.iter().map(|s| format!("{s:?}")).collect();
        assert_eq!(written[0], r#"Text(" to=a< |b\"&'> c")"#);
        assert!(written[2].contains(r#"<atem:invoke name=\"a&lt; |b&quot;&amp;&#39;&gt; c\">\n"#), "{written:?}");
    }

    #[test]
    fn an_answer_ends_before_a_call_too_many() {
        let r = answer(Start::Content, 0, true, &turn(&[&[" to=user", "<|message|>", "Hé"], &[" to=g", "<|message|>", G]]));
        assert_eq!((r.content.as_str(), r.calls, r.ended), ("Hé", vec![], Some(Flow::Enough)));
        assert_eq!(r.consumed, 8 + 1 + 3 + 2 + 9 + 5 + 1, "the head of the message says it");
        // Two calls in one message.
        let r = answer(Start::Content, 1, true, &turn(&[&[" to=g", "<|message|>", G, G]]));
        assert_eq!((r.calls, r.ended), (vec![call("g", "{}")], Some(Flow::Enough)));
    }

    #[test]
    fn a_call_that_is_cut_is_not_passed_off_as_complete() {
        let started = "<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"s\">rm -rf /tmp/x";
        for (complete, script) in [(false, vec![]), (true, vec![]), (true, vec!["<|eot|>"]), (true, vec!["<|eom|>", "<|start|>"])] {
            let script = [&[" to=f", "<|message|>", started][..], &script].concat();
            assert_eq!(answer(Start::Content, ANY, complete, &script).calls, [call("f", r#"{"s": "rm -rf /tmp/x"#)], "{script:?}");
        }
        // The end of the turn, or of the message, ends a call whose parameters are complete.
        let between = "<atem:function_calls>\n<atem:invoke name=\"g\">\n";
        assert_eq!(answer(Start::Content, ANY, true, &[" to=g", "<|message|>", between, "<|eot|>"]).calls, [call("g", "{}")]);
        assert_eq!(answer(Start::Content, ANY, false, &[" to=g", "<|message|>", between]).calls, [call("g", "")]);
    }

    #[test]
    fn what_there_is_of_a_character_belongs_to_what_it_began_in() {
        let t = tokenizer(Grammar::MuseGlimmer);
        let (mut m, mut out) = Muse::new(&t, &[5], &Start::Content, Arc::default(), ANY, 1);
        let half = t.n_special + 0xC3;
        for id in [3, half, 4, 2, 3, half, 0xA9 + t.n_special] {
            assert_eq!(m.push(id, &mut out), Flow::Continue);
        }
        assert!(m.in_content() && !m.over());
        assert_eq!(out, [Piece::Content("\u{FFFD}\n\né".into())]);
    }

    #[test]
    fn it_says_whether_text_that_comes_now_is_content() {
        let t = tokenizer(Grammar::MuseGlimmer);
        let (mut m, mut out) = Muse::new(&t, &[5], &Start::Content, Arc::default(), ANY, 1);
        let mut after = vec![];
        for item in [" to=user", "<|message|>", "<|eom|>", "<|start|>", " to=self", "<|message|>", "<|start|>", " to=f", "<|message|>", "<|eot|>"] {
            let mut ids = vec![];
            t.special(item).into_iter().for_each(|id| ids.push(id));
            if ids.is_empty() {
                t.encode(item, &mut ids);
            }
            ids.into_iter().for_each(|id| assert_eq!(m.push(id, &mut out), if item == "<|eot|>" { Flow::Done } else { Flow::Continue }));
            after.push(m.in_content());
        }
        assert_eq!(after, [false, true, false, false, false, false, false, false, false, false]);
    }
}

//! Qwen4's chat format, as far as it is the server's: the start of a forced call, and the answers.
//! The prompt is laid out by the renderer the server is given ([`super::ChatFormat`]).
//!
//! ```text
//! <think>                                  the end of the prompt, and </think> with the effort `off`
//! reasoning</think>content
//! <tool_call>
//! <function=get_weather>
//! <parameter=city>
//! Paris
//! </parameter>
//! </function>
//! </tool_call><|im_end|>
//! ```
//!
//! Read as `parse_assistant_response_ids` of the model's `encoding_qwen4.py` does: the marks are tokens,
//! so a text that spells one is a text; reasoning and content are what stands between them, as it stands;
//! what is written around the calls is dropped.
use std::sync::Arc;

use sparkplug_core::ids::TokenId;
use sparkplug_core::{StreamDecoder, Tokenizer};

use super::calls::{Calls, Signatures, Tags};
use super::{Rendered, Segment};
use crate::parser::{push_piece, Flow, Piece, Reader};
use crate::prompt::Start;

pub(super) const TAGS: Tags = Tags {
    call: "<function=",
    parameter: "<parameter=",
    name: ("", '>'),
    end_of_call: "</function>",
    end_of_value: &["\n</parameter>", "\r\n</parameter>"],
    own_lines: true,
    escaped: false,
};

/// Where the answer to `prompt` starts, if nothing is forced.
pub(super) fn start(prompt: &Rendered) -> Start {
    match prompt.segments.last() {
        Some(Segment::Special("<think>")) => Start::Reasoning,
        _ => Start::Content,
    }
}

/// Begins a call for the model: of the function `name`, or of one it chooses. It is written as in the
/// calls of the history, so that the model goes on from what it knows.
pub(super) fn force(prompt: &mut Rendered, name: Option<&str>) -> Start {
    if start(prompt) == Start::Reasoning {
        prompt.special("</think>");
    }
    prompt.special("<tool_call>");
    match name {
        None => {
            prompt.text("\n");
            Start::ToolName
        }
        Some(name) => {
            prompt.text(format!("\n<function={name}>\n"));
            Start::ToolArgs { name: name.to_owned() }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    Reasoning,
    Content,
    /// Between `<tool_call>` and `</tool_call>`.
    Call,
    /// After a call: another one may come, and nothing else counts.
    Called,
    End,
}

/// Reads an answer.
pub(super) struct Qwen4 {
    ends: Vec<TokenId>,
    think: Option<(TokenId, TokenId)>,
    call: Option<(TokenId, TokenId)>,
    decoder: Box<dyn StreamDecoder>,
    at: At,
    calls: Calls,
    reasoning_tokens: u32,
}

impl Qwen4 {
    pub fn new(t: &dyn Tokenizer, ends: &[TokenId], start: &Start, signatures: Arc<Signatures>, most: usize, seed: u64) -> (Qwen4, Vec<Piece>) {
        let pair = |open: &str, close: &str| t.special(open).zip(t.special(close));
        let (think, call) = (pair("<think>", "</think>"), pair("<tool_call>", "</tool_call>"));
        let mut calls = Calls::new(&TAGS, signatures, most, seed);
        let mut first = vec![];
        let at = match start {
            Start::Content | Start::AnyCall => At::Content,
            Start::Reasoning => At::Reasoning,
            Start::ToolName => At::Call,
            Start::ToolArgs { name } => {
                calls.begin(name, &mut first);
                At::Call
            }
        };
        (Qwen4 { ends: ends.to_vec(), think, call, decoder: t.decode_stream(), at, calls, reasoning_tokens: 0 }, first)
    }

    fn text(&mut self, text: String, out: &mut Vec<Piece>) -> Flow {
        match self.at {
            At::Reasoning => push_piece(out, Piece::Reasoning(text)),
            At::Content => push_piece(out, Piece::Content(text)),
            At::Call => return self.calls.push(&text, out),
            At::Called | At::End => {}
        }
        Flow::Continue
    }

    /// Goes on to something else. The bytes of an unfinished character belong to what was before.
    fn switch(&mut self, to: At, out: &mut Vec<Piece>) {
        let rest = self.decoder.finish();
        self.text(rest, out);
        if self.at == At::Call {
            self.calls.close(out);
        }
        self.at = to;
    }
}

impl Reader for Qwen4 {
    fn push(&mut self, id: TokenId, out: &mut Vec<Piece>) -> Flow {
        if self.at == At::End {
            return Flow::Done;
        }
        if self.ends.contains(&id) {
            self.finish(true, out);
            return Flow::Done;
        }
        let opens = |pair: Option<(TokenId, TokenId)>| pair.is_some_and(|(open, _)| open == id);
        let closes = |pair: Option<(TokenId, TokenId)>| pair.is_some_and(|(_, close)| close == id);
        if opens(self.call) {
            // A call ends the reasoning, whether the model said so or not.
            self.switch(At::Call, out);
            if self.calls.open() == Flow::Enough {
                self.at = At::End;
                return Flow::Enough;
            }
            return Flow::Continue;
        }
        match self.at {
            At::Call if closes(self.call) => self.switch(At::Called, out),
            At::Content if opens(self.think) => {
                self.reasoning_tokens += 1;
                self.switch(At::Reasoning, out);
            }
            At::Reasoning if closes(self.think) => {
                self.reasoning_tokens += 1;
                self.switch(At::Content, out);
            }
            at => {
                if at == At::Reasoning {
                    self.reasoning_tokens += 1;
                }
                // Any other control token decodes to nothing.
                let text = self.decoder.push(id);
                if self.text(text, out) == Flow::Enough {
                    self.at = At::End;
                    return Flow::Enough;
                }
            }
        }
        Flow::Continue
    }

    fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) {
        if self.at == At::End {
            return;
        }
        let rest = self.decoder.finish();
        self.text(rest, out);
        if complete && self.at == At::Call {
            self.calls.close(out);
        }
        self.at = At::End;
    }

    fn cut_in_later_call(&self) -> bool {
        self.calls.cut_in_later_call()
    }

    fn in_content(&self) -> bool {
        self.at == At::Content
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
    use super::super::format::tests::{read, signatures, Read};
    use super::super::Grammar;
    use super::*;

    const ANY: usize = usize::MAX;
    const TOOLS: &str = r#"[{"function": {"name": "f", "parameters": {"properties": {"s": {"type": "string"}, "n": {"type": "integer"}}}}}]"#;

    fn answer(start: Start, most: usize, complete: bool, script: &[&str]) -> Read {
        read(Grammar::Qwen4, &start, &signatures(TOOLS), most, complete, script)
    }

    fn call(name: &str, arguments: &str) -> (String, String) {
        (name.to_owned(), arguments.to_owned())
    }

    #[test]
    fn reasoning_goes_on_from_the_prompt_until_it_is_closed() {
        let r = answer(Start::Reasoning, ANY, true, &["Hm.", "</think>", "Yes.", "<|im_end|>", "ignored"]);
        assert_eq!((r.reasoning.as_str(), r.content.as_str(), r.order.as_str()), ("Hm.", "Yes.", "rc"));
        assert_eq!((r.consumed, r.ended, r.reasoning_tokens), (9, Some(Flow::Done), 4), "three bytes and </think>");
        // The model may think again, also when the prompt told it not to begin with that.
        let r = answer(Start::Content, ANY, true, &["A", "<think>", "b", "</think>", "C", "<|im_end|>"]);
        assert_eq!((r.reasoning.as_str(), r.content.as_str(), r.order.as_str(), r.reasoning_tokens), ("b", "AC", "crc", 3));
        // It may never come to an answer.
        let r = answer(Start::Reasoning, ANY, false, &["Hm"]);
        assert_eq!((r.reasoning.as_str(), r.content.as_str(), r.ended, r.reasoning_tokens), ("Hm", "", None, 2));
        assert_eq!(answer(Start::Reasoning, ANY, true, &["Hm", "<|im_end|>"]).reasoning, "Hm");
    }

    #[test]
    fn an_answer_ends_at_either_end_token() {
        for end in ["<|im_end|>", "<|endoftext|>"] {
            for (script, content) in [(vec!["Hi", end, "x"], "Hi"), (vec![end, "x"], "")] {
                let r = answer(Start::Content, ANY, true, &script);
                assert_eq!((r.content.as_str(), r.ended), (content, Some(Flow::Done)), "{script:?}");
            }
            let r = answer(Start::Content, ANY, true, &["<tool_call>", "\n<function=f>\n<parameter=n>\n1\n</parameter>\n", end]);
            assert_eq!(r.calls, [call("f", r#"{"n": 1}"#)], "a call whose parameters are complete is, at the end of the turn");
        }
    }

    #[test]
    fn calls_are_between_their_marks() {
        let f = "\n<function=f>\n<parameter=s>\na b\n</parameter>\n<parameter=n>\n7\n</parameter>\n</function>\n";
        let g = "\n<function=g>\n</function>\n";
        let r = answer(
            Start::Reasoning,
            ANY,
            true,
            &["Hm", "</think>", "So:", "<tool_call>", f, "</tool_call>", "\n", "<tool_call>", g, "</tool_call>", "<|im_end|>"],
        );
        assert_eq!((r.reasoning.as_str(), r.content.as_str(), r.order.as_str()), ("Hm", "So:", "rcfafa"));
        assert_eq!(r.calls, [call("f", r#"{"s": "a b", "n": 7}"#), call("g", "{}")]);
        // A call ends the reasoning too. What is around calls is nothing.
        let r = answer(Start::Reasoning, ANY, true, &["Hm", "<tool_call>", "so ", g, " there", "</tool_call>", "Done.", "<|im_end|>"]);
        assert_eq!((r.reasoning.as_str(), r.content.as_str(), r.calls, r.reasoning_tokens), ("Hm", "", vec![call("g", "{}")], 2));
        // Marks that are spelled are text, and so are the tags without marks.
        let spelled = "<tool_call >\n<function=f></function></think><|im_end|>";
        assert_eq!(answer(Start::Content, ANY, true, &[spelled, "<|im_end|>"]).content, spelled);
        // Marks out of place and other control tokens are not text.
        let r = answer(Start::Content, ANY, true, &["a", "</think>", "b", "</tool_call>", "c", "<|vision_start|>", "d", "<|im_start|>", "e", "<|im_end|>"]);
        assert_eq!((r.content.as_str(), r.calls), ("abcde", vec![]));
    }

    #[test]
    fn a_forced_call_goes_on_from_the_prompt() {
        let r = answer(Start::ToolName, ANY, true, &["<function=f>\n<parameter=n>\n1\n</parameter>\n</function>\n", "</tool_call>", "<|im_end|>"]);
        assert_eq!((r.calls, r.order.as_str()), (vec![call("f", r#"{"n": 1}"#)], "fa"));
        let named = || Start::ToolArgs { name: "f".into() };
        let r = answer(named(), ANY, true, &["<parameter=n>\n1\n</parameter>\n</function>\n", "</tool_call>", "<|im_end|>"]);
        assert_eq!(r.calls, [call("f", r#"{"n": 1}"#)]);
        // It counts as one of the calls the answer may have.
        let r = answer(named(), 1, true, &["</function>\n", "</tool_call>", "<tool_call>", "\n<function=f>"]);
        assert_eq!((r.calls, r.ended, r.consumed), (vec![call("f", "{}")], Some(Flow::Enough), 14));
    }

    #[test]
    fn an_answer_ends_before_a_call_too_many() {
        let g = "\n<function=g>\n</function>\n";
        let r = answer(Start::Content, 0, true, &["Hé", "<tool_call>", g]);
        assert_eq!((r.content.as_str(), r.calls, r.ended, r.consumed), ("Hé", vec![], Some(Flow::Enough), 4));
        let r = answer(Start::Content, 1, true, &["<tool_call>", g, "</tool_call>", "<tool_call>", g]);
        assert_eq!((r.calls, r.ended, r.consumed), (vec![call("g", "{}")], Some(Flow::Enough), g.len() + 3));
        // The second of two within one pair of marks.
        let r = answer(Start::Content, 1, true, &["<tool_call>", g, g, "</tool_call>"]);
        assert_eq!((r.calls, r.ended), (vec![call("g", "{}")], Some(Flow::Enough)));
    }

    #[test]
    fn a_call_that_is_cut_is_not_passed_off_as_complete() {
        let started = "\n<function=f>\n<parameter=s>\nrm -rf /tmp/x";
        for (complete, script) in [
            (false, vec!["<tool_call>", started]),
            (true, vec!["<tool_call>", started]),
            (true, vec!["<tool_call>", started, "<|im_end|>"]),
            (true, vec!["<tool_call>", started, "</tool_call>", "<|im_end|>"]),
        ] {
            assert_eq!(answer(Start::Content, ANY, complete, &script).calls, [call("f", r#"{"s": "rm -rf /tmp/x"#)], "{script:?}");
        }
        let between = "\n<function=f>\n<parameter=n>\n1\n</parameter>\n";
        assert_eq!(answer(Start::Content, ANY, false, &["<tool_call>", between]).calls, [call("f", r#"{"n": 1"#)]);
        assert_eq!(answer(Start::Content, ANY, false, &["<tool_call>", "\n<func"]).calls, []);
    }

    #[test]
    fn what_there_is_of_a_character_belongs_to_what_it_began_in() {
        let t = super::super::format::tests::tokenizer(Grammar::Qwen4);
        let (mut q, mut out) = Qwen4::new(&t, &[2], &Start::Reasoning, Arc::default(), ANY, 1);
        let half = t.n_special + 0xC3;
        for id in [half, 6, half, 0xA9 + t.n_special, half] {
            assert_eq!(q.push(id, &mut out), Flow::Continue);
        }
        assert!(q.in_content());
        q.finish(false, &mut out);
        assert_eq!(out, [Piece::Reasoning("\u{FFFD}".into()), Piece::Content("é\u{FFFD}".into())]);
        assert_eq!((q.push(half, &mut out), q.over()), (Flow::Done, true));
    }

    #[test]
    fn it_says_whether_text_that_comes_now_is_content() {
        let t = super::super::format::tests::tokenizer(Grammar::Qwen4);
        let (mut q, mut out) = Qwen4::new(&t, &[2], &Start::Reasoning, Arc::default(), ANY, 1);
        assert!(!q.in_content());
        let after = ["</think>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"].map(|mark| {
            q.push(t.special(mark).unwrap(), &mut out);
            q.in_content()
        });
        assert_eq!(after, [true, false, true, false, false, false]);
    }
}

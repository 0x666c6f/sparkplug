//! The chat formats of the models that do not speak Mistral's: Muse-Glimmer's and Qwen4's.
//!
//! Such a model comes with a renderer that is held to its own reference and knows its artifacts
//! (`sparkplug_format::chat`), in a crate this one does not depend on. So whoever embeds the server hands it
//! over, as a function from the text of a chat request to a prompt ([`ChatFormat`]). The rest of a format
//! is here: which requests go to the renderer and what its refusals are about ([`Request`]), how a forced
//! call begins, and how the answers are read ([`super::qwen4`], [`super::muse`]).
use std::fmt;
use std::sync::Arc;

use sparkplug_core::ids::TokenId;
use sparkplug_core::Tokenizer;

use super::calls::Signatures;
use super::pyjson::{self, Value};
use super::{fail, muse, qwen4, ErrorKind, Rendered, Result, TemplateError, ToolChoice};
use crate::parser::{Piece, Reader};
use crate::prompt::Start;

/// How the answers of a model are written, and the calls in its prompts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grammar {
    MuseGlimmer,
    Qwen4,
}

impl Grammar {
    /// The control token a text begins with that is no conversation, if any does.
    pub(crate) fn bos(self) -> Option<&'static str> {
        match self {
            Grammar::MuseGlimmer => Some("<|begin_of_text|>"),
            Grammar::Qwen4 => None,
        }
    }

    /// The control tokens of the format that a tokenizer of another does not have.
    pub(crate) const TOKENS: [&'static str; 9] =
        ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>"];

    /// What the API's `reasoning_effort` is called here.
    fn effort(self, effort: String) -> String {
        match (self, effort.as_str()) {
            (Grammar::Qwen4, "none") => "off".into(),
            _ => effort,
        }
    }

    /// The reader of an answer that starts at `start`, and what is known of it before its first token.
    /// It ends at any token of `ends`, and has `most` calls.
    pub(crate) fn reader(
        self,
        t: &dyn Tokenizer,
        ends: &[TokenId],
        start: &Start,
        signatures: Arc<Signatures>,
        most: usize,
        seed: u64,
    ) -> (Box<dyn Reader>, Vec<Piece>) {
        match self {
            Grammar::MuseGlimmer => {
                let (reader, first) = muse::Muse::new(t, ends, start, signatures, most, seed);
                (Box::new(reader), first)
            }
            Grammar::Qwen4 => {
                let (reader, first) = qwen4::Qwen4::new(t, ends, start, signatures, most, seed);
                (Box::new(reader), first)
            }
        }
    }
}

type Render = dyn Fn(&str) -> std::result::Result<Rendered, String> + Send + Sync;

/// The chat format of the served model: its grammar, and the renderer of its prompts.
#[derive(Clone)]
pub struct ChatFormat {
    pub grammar: Grammar,
    render: Arc<Render>,
}

impl ChatFormat {
    /// `render` is given the text of a JSON object with the fields of a chat request that decide its
    /// prompt: `messages`, `tools`, `reasoning_effort` and `chat_template_kwargs`, as the client sent them. It
    /// lays the prompt out up to where the model's answer begins, or says why it cannot.
    pub fn new(grammar: Grammar, render: impl Fn(&str) -> std::result::Result<Rendered, String> + Send + Sync + 'static) -> ChatFormat {
        ChatFormat { grammar, render: Arc::new(render) }
    }

    /// Lays a request out. An error says which of its fields it is about.
    pub(crate) fn render(&self, request: &Request) -> std::result::Result<(Rendered, Start), (&'static str, TemplateError)> {
        let text = |without: &str| {
            let fields = request.fields.iter().filter(|(name, _)| name != without);
            let members: Vec<String> = fields.map(|(name, value)| format!("\"{name}\": {}", pyjson::dumps(value))).collect();
            format!("{{{}}}", members.join(", "))
        };
        let mut prompt = (self.render)(&text("")).map_err(|why| {
            // The renderer says what is wrong and not where. A field is at fault if there is a prompt without it.
            let has = |field: &&str| request.fields.iter().any(|(name, _)| name == field);
            let at_fault = OPTIONAL.into_iter().filter(has).find(|field| (self.render)(&text(field)).is_ok());
            (at_fault.unwrap_or("messages"), TemplateError { kind: ErrorKind::InvalidRequest, message: why })
        })?;
        let named = match &request.tool_choice {
            ToolChoice::Auto | ToolChoice::None => {
                let start = if self.grammar == Grammar::Qwen4 { qwen4::start(&prompt) } else { Start::Content };
                return Ok((prompt, start));
            }
            ToolChoice::Named(name) => Some(name.as_str()),
            // Whoever has to choose of one has no choice.
            ToolChoice::Required => <&[String; 1]>::try_from(&request.tools[..]).ok().map(|[only]| only.as_str()),
        };
        let start = match (self.grammar, named) {
            (Grammar::Qwen4, name) => qwen4::force(&mut prompt, name),
            (Grammar::MuseGlimmer, Some(name)) => muse::force(&mut prompt, name),
            // A message says first whom it is to: there is no beginning of a call to no tool in particular.
            (Grammar::MuseGlimmer, None) => {
                let message = "this model can be made to call a function that is named, or the only one there is, but not any of several";
                return Err(("tool_choice", TemplateError { kind: ErrorKind::Unserved, message: message.into() }));
            }
        };
        Ok((prompt, start))
    }
}

impl fmt::Debug for ChatFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatFormat").field("grammar", &self.grammar).finish_non_exhaustive()
    }
}

/// The fields a prompt can do without.
const OPTIONAL: [&str; 3] = ["tools", "reasoning_effort", "chat_template_kwargs"];

/// A chat request for a model with a format of its own. What is in the messages is the renderer's to
/// judge. The server reads what it answers for itself: the tools, whose names a call can be forced by and
/// whose schemas say what the arguments are, and the parts of a message that nothing here can take.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    /// What the renderer gets.
    fields: Vec<(String, Value)>,
    pub tool_choice: ToolChoice,
    /// The names of the tools the model is shown.
    pub tools: Vec<String>,
    pub signatures: Arc<Signatures>,
}

impl Request {
    /// `fields` are `messages` and those of [`OPTIONAL`] that the request has.
    pub(crate) fn new(
        grammar: Grammar,
        mut fields: Vec<(String, Value)>,
        tool_choice: ToolChoice,
    ) -> std::result::Result<Request, (&'static str, TemplateError)> {
        let get = |name: &str| fields.iter().find(|(n, _)| n == name).and_then(|(_, value)| value.as_array()).unwrap_or_default();
        served(get("messages")).map_err(|e| ("messages", e))?;
        let names = get("tools").iter().map(tool_name).collect::<Result<Vec<String>>>().map_err(|e| ("tools", e))?;
        let hidden = tool_choice == ToolChoice::None;
        let signatures = Arc::new(if hidden { Signatures::default() } else { Signatures::of(get("tools")) });
        if hidden || names.is_empty() {
            fields.retain(|(name, _)| name != "tools");
        }
        for (_, value) in fields.iter_mut().filter(|(name, _)| name == "reasoning_effort") {
            if let Value::Str(effort) = value {
                *effort = grammar.effort(std::mem::take(effort));
            }
        }
        Ok(Request { fields, tool_choice, tools: if hidden { vec![] } else { names }, signatures })
    }
}

/// The name of a function tool.
fn tool_name(tool: &Value) -> Result<String> {
    match tool.get("type") {
        None => {}
        Some(Value::Str(kind)) if kind == "function" => {}
        Some(_) => return fail(ErrorKind::Malformed, "tools.type must be \"function\""),
    }
    match tool.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) {
        Some(name) if !name.trim().is_empty() => Ok(name.to_owned()),
        _ => fail(ErrorKind::Malformed, "every tool must have a function.name"),
    }
}

/// Whether a content part of type `kind` is something to see or to hear, or a file.
pub(crate) fn is_media(kind: &str) -> bool {
    ["image", "audio", "video", "file"].iter().any(|media| kind.trim_start_matches("input_").starts_with(media))
}

/// Refuses what no renderer can lay out, or would leave out without a word.
fn served(messages: &[Value]) -> Result<()> {
    for message in messages {
        if message.get("prefix").is_some_and(|p| !matches!(p, Value::Null | Value::Bool(false))) {
            return fail(ErrorKind::Unserved, "the chat format of this model has no message that the model continues (`prefix`)");
        }
        for part in message.get("content").and_then(Value::as_array).unwrap_or_default() {
            let kind = part.get("type").and_then(Value::as_str).unwrap_or("text");
            if is_media(kind) {
                return fail(ErrorKind::Unsupported, format!("a content part of type {kind:?}: this model is served for text only"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use sparkplug_core::ByteTokenizer;

    use super::super::Segment;
    use super::*;
    use crate::parser::{Flow, Markup};
    use crate::prompt::Specials;

    /// The control tokens of a format, in ids from 0; a byte is a token.
    pub fn tokenizer(grammar: Grammar) -> ByteTokenizer {
        let names: &[&str] = match grammar {
            Grammar::MuseGlimmer => &["<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|python_tag|>"],
            Grammar::Qwen4 => &["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>", "<|vision_start|>"],
        };
        ByteTokenizer { n_special: names.len() as u32, specials: names.iter().map(|s| s.to_string()).collect() }
    }

    pub fn signatures(tools: &str) -> Arc<Signatures> {
        Arc::new(Signatures::of(pyjson::parse(tools).unwrap().as_array().unwrap()))
    }

    /// What was read in an answer.
    #[derive(Debug, Default, PartialEq)]
    pub struct Read {
        pub reasoning: String,
        pub content: String,
        /// Names and arguments.
        pub calls: Vec<(String, String)>,
        /// The kinds of its pieces, in order.
        pub order: String,
        pub consumed: usize,
        /// Whether it ended with its last token.
        pub ended: Option<Flow>,
        pub reasoning_tokens: u32,
    }

    /// Reads `script`, whose items are control tokens by name, or text.
    pub fn read(grammar: Grammar, start: &Start, signatures: &Arc<Signatures>, most: usize, complete: bool, script: &[&str]) -> Read {
        let t = tokenizer(grammar);
        let mut ids = vec![];
        for item in script {
            match t.special(item) {
                Some(id) => ids.push(id),
                None => t.encode(item, &mut ids),
            }
        }
        let markup = Markup::Native(grammar, signatures.clone());
        let (mut reader, mut pieces) = markup.reader(&t, &Specials::of(&t, &[]), start, most, 7);
        let mut read = Read::default();
        for id in ids {
            assert!(!reader.over(), "{script:?}");
            read.consumed += 1;
            let flow = reader.push(id, &mut pieces);
            if flow != Flow::Continue {
                read.ended = Some(flow);
                break;
            }
        }
        if read.ended.is_none() {
            reader.finish(complete, &mut pieces);
        }
        assert!(reader.over() && !reader.in_content(), "{script:?}");
        read.reasoning_tokens = reader.reasoning_tokens();
        for piece in pieces {
            let kind = match piece {
                Piece::Content(text) => {
                    read.content.push_str(&text);
                    'c'
                }
                Piece::Reasoning(text) => {
                    read.reasoning.push_str(&text);
                    'r'
                }
                Piece::ToolCall { index, id, name } => {
                    assert!(index == read.calls.len() && id.len() == 9, "{index} {id}");
                    read.calls.push((name, String::new()));
                    'f'
                }
                Piece::ToolArgs { index, text } => {
                    assert_eq!(index + 1, read.calls.len());
                    read.calls[index].1.push_str(&text);
                    'a'
                }
            };
            if !read.order.ends_with(kind) {
                read.order.push(kind);
            }
        }
        read
    }

    /// Where a reader and a reference differ, for each a reason (`docs/M3_SERVER_NOTES.md` §3.4).
    const DIFFERENCES: [(&str, &str, &[&str]); 15] = [
        (
            "qwen4 encoding_qwen4",
            "it does not know the schema, and takes JSON for what it says",
            &[
                "a string of digits",
                "a string that says null",
                "a string that says true",
                "a string that is JSON",
                "a string in quotes",
                "an integer with a fraction of nothing",
                "an integer that is none",
                "true as in Python",
                "an object where a list belongs",
                "an integer or null: None",
                "a string or an integer: 5",
                "one of some strings: 1",
                "a string by reference: 5",
            ],
        ),
        ("qwen4 encoding_qwen4", "it refuses an answer that is not complete", &["a call that is broken off"]),
        ("qwen4 sglang", "it reads no value but as JSON", &["true as in Python"]),
        (
            "qwen4 sglang",
            "null is no value to it where something else is declared",
            &["null or a string: null", "an integer or null: null", "an integer or null: None"],
        ),
        ("qwen4 sglang", "it does not follow references in a schema", &["a string by reference: 5"]),
        ("qwen4 sglang", "it changes the line ends in a value", &["Windows line ends"]),
        ("qwen4 sglang", "it leaves a call out that is not complete", &["a call that is broken off"]),
        ("qwen4 transformers", "it strips texts", &["reasoning with line ends around", "content, a line end and a call"]),
        ("qwen4 transformers", "text after a call is content to it", &["text between calls and after them"]),
        (
            "qwen4 transformers",
            "what is not declared is a string to it",
            &["a call of an unknown function", "of no type: 5", "of no type: a list", "not declared: 5"],
        ),
        ("qwen4 transformers", "a string is its last choice, wherever it is declared", &["a string or an integer: 5"]),
        ("qwen4 transformers", "it gives a call that is not complete the arguments that are", &["a call that is broken off"]),
        (
            "muse transformers",
            "it strips texts, keeps the last message of a kind, and leaves out those of a kind it has no field for",
            &["reasoning with line ends around", "two thoughts", "two messages to the user", "a message to nobody", "commentary and a call"],
        ),
        (
            "muse transformers",
            "it takes JSON for what it says before it looks at the schema",
            &[
                "a string of digits",
                "a string that says null",
                "a string that says true",
                "a string that is JSON",
                "a string in quotes",
                "an integer with a fraction of nothing",
                "an integer that is none",
                "an object where a list belongs",
                "a string or an integer: 5",
                "one of some strings: 1",
                "a string by reference: 5",
            ],
        ),
        ("muse transformers", "it gives a call that is not complete the arguments that are", &["a call that is broken off"]),
    ];

    /// The answers of `tests/common/answers`, and what the references read in them.
    #[test]
    fn answers_are_read_as_the_references_read_them_but_for_the_listed_differences() {
        let golden: serde_json::Value = serde_json::from_str(include_str!("../../tests/common/answers/answers.json")).unwrap();
        let signatures = signatures(&golden["tools"].to_string());
        let mut listed: Vec<String> =
            DIFFERENCES.iter().flat_map(|(reference, _, cases)| cases.iter().map(move |case| format!("{reference}: {case}"))).collect();
        let (mut found, mut same) = (vec![], 0);
        for case in golden["cases"].as_array().unwrap() {
            let (model, name) = (case["model"].as_str().unwrap(), case["name"].as_str().unwrap());
            let grammar = if model == "muse" { Grammar::MuseGlimmer } else { Grammar::Qwen4 };
            let start = if case["thinks"] == true { Start::Reasoning } else { Start::Content };
            let script: Vec<&str> = case["answer"].as_array().unwrap().iter().map(|s| s.as_str().or(s[0].as_str()).unwrap()).collect();
            let ours = read(grammar, &start, &signatures, usize::MAX, true, &script);
            for (reference, theirs) in case["read"].as_object().unwrap() {
                let calls =
                    ours.calls.iter().map(|(name, arguments)| Some(serde_json::json!([name, serde_json::from_str::<serde_json::Value>(arguments).ok()?])));
                let ours =
                    calls.collect::<Option<Vec<_>>>().map(|calls| serde_json::json!({"reasoning": ours.reasoning, "content": ours.content, "calls": calls}));
                if ours.as_ref() == Some(theirs) {
                    same += 1;
                } else {
                    found.push(format!("{model} {reference}: {name}"));
                }
            }
        }
        listed.sort();
        found.sort();
        assert_eq!(found, listed);
        assert_eq!((same, found.len()), (196, 47));
    }

    /// A renderer that writes the request it is given and ends as the formats do, and refuses what is marked.
    fn echo(grammar: Grammar) -> ChatFormat {
        ChatFormat::new(grammar, move |text| {
            let mut prompt = Rendered { segments: vec![] };
            match ["bad tool", "bad effort", "bad switch", "bad message"].iter().find(|bad| text.contains(*bad)) {
                Some(bad) => Err(format!("there is a {bad}")),
                None => {
                    prompt.text(text.to_owned());
                    match grammar {
                        Grammar::Qwen4 => prompt.special("<think>"),
                        Grammar::MuseGlimmer => {
                            prompt.special("<|start|>");
                            prompt.text("assistant");
                        }
                    }
                    Ok(prompt)
                }
            }
        })
    }

    const MESSAGES: &str = r#"[{"role": "user", "content": "q"}]"#;
    const TOOLS: &str = r#"[{"type": "function", "function": {"name": "f"}}, {"type": "function", "function": {"name": "g"}}]"#;

    fn request(grammar: Grammar, fields: &[(&str, &str)], choice: ToolChoice) -> std::result::Result<Request, (&'static str, TemplateError)> {
        Request::new(grammar, fields.iter().map(|(name, value)| (name.to_string(), pyjson::parse(value).unwrap())).collect(), choice)
    }

    #[test]
    fn a_renderer_gets_the_fields_that_decide_the_prompt() {
        let laid_out = |grammar, fields: &[(&str, &str)], choice| {
            let (prompt, start) = echo(grammar).render(&request(grammar, fields, choice).unwrap()).unwrap();
            let Segment::Text(text) = &prompt.segments[0] else { panic!("{prompt:?}") };
            (text.clone(), start)
        };
        let all = [("messages", MESSAGES), ("tools", TOOLS), ("reasoning_effort", r#""none""#), ("chat_template_kwargs", r#"{"a": 1}"#)];
        let text = format!(r#"{{"messages": {MESSAGES}, "tools": {TOOLS}, "reasoning_effort": "none", "chat_template_kwargs": {{"a": 1}}}}"#);
        assert_eq!(laid_out(Grammar::MuseGlimmer, &all, ToolChoice::Auto), (text.clone(), Start::Content));
        // Qwen4 has another word for no reasoning, and its prompt says where the answer starts.
        assert_eq!(laid_out(Grammar::Qwen4, &all, ToolChoice::Auto), (text.replace("none", "off"), Start::Reasoning));
        // Tools the model is not to call are not shown to it.
        let bare = format!(r#"{{"messages": {MESSAGES}}}"#);
        assert_eq!(laid_out(Grammar::Qwen4, &all[..2], ToolChoice::None).0, bare);
        assert_eq!(laid_out(Grammar::Qwen4, &[all[0], ("tools", "[]")], ToolChoice::Auto).0, bare);
        let hidden = request(Grammar::Qwen4, &all[..2], ToolChoice::None).unwrap();
        assert!(hidden.tools.is_empty() && *hidden.signatures == Signatures::default());
        assert_eq!(request(Grammar::Qwen4, &all[..2], ToolChoice::Auto).unwrap().tools, ["f", "g"]);
    }

    #[test]
    fn a_refusal_names_the_field_without_which_there_is_a_prompt() {
        let messages = ("messages", MESSAGES);
        let tools = ("tools", r#"[{"function": {"name": "f", "description": "bad tool"}}]"#);
        let effort = ("reasoning_effort", r#""bad effort""#);
        let switches = ("chat_template_kwargs", r#"{"x": "bad switch"}"#);
        let wrong = ("messages", r#"[{"role": "user", "content": "bad message"}]"#);
        for (fields, param, why) in [
            (vec![messages, tools], "tools", "there is a bad tool"),
            (vec![messages, effort], "reasoning_effort", "there is a bad effort"),
            (vec![messages, ("tools", TOOLS), switches], "chat_template_kwargs", "there is a bad switch"),
            (vec![wrong, ("tools", TOOLS)], "messages", "there is a bad message"),
            // Of two, the first refusal; that none of them is enough to remove leaves the messages.
            (vec![messages, tools, effort], "messages", "there is a bad tool"),
        ] {
            let (field, e) = echo(Grammar::Qwen4).render(&request(Grammar::Qwen4, &fields, ToolChoice::Auto).unwrap()).unwrap_err();
            assert_eq!((field, e.message.as_str(), e.kind), (param, why, ErrorKind::InvalidRequest), "{fields:?}");
        }
    }

    #[test]
    fn a_request_is_refused_for_what_no_renderer_can_lay_out() {
        let messages = |list: &str| request(Grammar::Qwen4, &[("messages", list)], ToolChoice::Auto).map(|_| ()).map_err(|(field, e)| (field, e.kind));
        for media in ["image_url", "image", "input_image", "audio", "input_audio", "video", "video_url", "file", "input_file"] {
            let list = format!(r#"[{{"role": "user", "content": [{{"type": "text", "text": "a"}}, {{"type": "{media}"}}]}}]"#);
            assert_eq!(messages(&list), Err(("messages", ErrorKind::Unsupported)), "{media}");
        }
        assert_eq!(messages(r#"[{"role": "assistant", "content": "a", "prefix": true}]"#), Err(("messages", ErrorKind::Unserved)));
        // Everything else is the renderer's to judge.
        for fine in [
            r#"[{"role": "assistant", "content": "a", "prefix": false}, {"role": "user", "content": [{"type": "text", "text": "a"}, {"text": "b"}]}]"#,
            r#"["a message?", 5, {"content": 7}]"#,
        ] {
            assert_eq!(messages(fine), Ok(()), "{fine}");
        }
        let tools = |list: &str| {
            request(Grammar::Qwen4, &[("messages", MESSAGES), ("tools", list)], ToolChoice::Auto).map(|r| r.tools).map_err(|(field, e)| (field, e.kind))
        };
        assert_eq!(tools(r#"[{"function": {"name": "f"}}]"#).unwrap(), ["f"]);
        for bad in [
            r#"["f"]"#,
            r#"[{"type": "retrieval", "function": {"name": "f"}}]"#,
            r#"[{"type": "function"}]"#,
            r#"[{"function": {"name": " "}}]"#,
            r#"[{"function": {"name": 5}}]"#,
        ] {
            assert_eq!(tools(bad), Err(("tools", ErrorKind::Malformed)), "{bad}");
        }
    }

    #[test]
    fn a_forced_call_is_begun_in_the_prompt() {
        let forced = |grammar, tools: &str, choice| {
            echo(grammar).render(&request(grammar, &[("messages", MESSAGES), ("tools", tools)], choice).unwrap()).map(|(mut prompt, start)| {
                prompt.segments.remove(0);
                (prompt.segments, start)
            })
        };
        let special = |name| Segment::Special(name);
        let text = |s: &str| Segment::Text(s.to_owned());
        let named = |name: &str| ToolChoice::Named(name.to_owned());
        let one = r#"[{"type": "function", "function": {"name": "f"}}]"#;
        // The reasoning that the prompt opens is over before the call.
        let open = [special("<think>"), special("</think>"), special("<tool_call>")];
        let begun = |rest: &str, start: Start| Ok(([&open[..], &[text(rest)]].concat(), start));
        assert_eq!(forced(Grammar::Qwen4, TOOLS, named("g")), begun("\n<function=g>\n", Start::ToolArgs { name: "g".into() }));
        assert_eq!(forced(Grammar::Qwen4, TOOLS, ToolChoice::Required), begun("\n", Start::ToolName));
        assert_eq!(forced(Grammar::Qwen4, one, ToolChoice::Required), begun("\n<function=f>\n", Start::ToolArgs { name: "f".into() }));
        // The head of the message is one text, as it is in the history.
        let call = |name: &str| {
            let begun = format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n");
            vec![special("<|start|>"), text(&format!("assistant to={name}")), special("<|message|>"), text(&begun)]
        };
        assert_eq!(forced(Grammar::MuseGlimmer, TOOLS, named("g")), Ok((call("g"), Start::ToolArgs { name: "g".into() })));
        assert_eq!(forced(Grammar::MuseGlimmer, one, ToolChoice::Required), Ok((call("f"), Start::ToolArgs { name: "f".into() })));
        let (field, e) = forced(Grammar::MuseGlimmer, TOOLS, ToolChoice::Required).unwrap_err();
        assert_eq!((field, e.kind), ("tool_choice", ErrorKind::Unserved));
    }
}

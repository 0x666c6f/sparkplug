//! Structured output (API_AND_CLI.md §6.5): `response_format`, and the arguments of tools that are `strict`.
//!
//! The prompt tells the model which format is wanted, if its template has a place for that. Here the answer
//! is held to it: [`hold`] makes the rules of `sparkplug-grammar` from what the request asks for, in the
//! chat format of the model, or refuses it. The engine follows them as the constraint of the request. Only
//! the answer itself and the arguments of a strict tool are held to anything: a model may still think first,
//! or call one of the tools instead (docs/V2_GRAMMAR_CONSTRAINED.md §3, §7).
//!
//! What is asked for is kept or refused with 400, never less than that: the refusal names the field, the
//! keyword of the schema and its place. A request without a format and without strict tools has no rules,
//! and nothing changes for it.
use std::sync::Arc;

use sparkplug_core::constraint::Constraint;
use sparkplug_core::ids::TokenId;
use sparkplug_core::{CachePolicy, ChatDialect, Tokenizer};
use sparkplug_grammar::{AnswerRules, AnswerStart, Grammar, GrammarOptions, Layout, Marks, Reason, SchemaError, VocabMaskIndex, Whitespace};

use crate::errors::ApiError;
use crate::no_reasoning;
use crate::parser::Markup;
use crate::prompt::{text_of, Conversation, Prompt, Specials, Start};
use crate::schema::{template_error, Common};
use crate::template::pyjson::{self, Value};
use crate::template::{self, Chunk, Content, Message, ResponseFormat, ToolChoice};
use crate::AppState;

mod cache;
pub(crate) use cache::Grammars;
use cache::{Compiler, Kind};

/// JSON as the templates write it, which is how the models have learned to.
const OWN: GrammarOptions = GrammarOptions::canonical();
/// As anybody may write it, but for whitespace without an end.
const ANY: GrammarOptions = GrammarOptions { whitespace: Whitespace::AtMost(64), ..GrammarOptions::complete() };

/// The members of a `json_schema`. The last is another name for `schema`.
const OF_A_SCHEMA: [&str; 5] = ["name", "description", "strict", "schema", "custom_schema"];

/// The first member of a format that says something, but nothing that is known here, and where it should be.
fn unknown<'a>(format: &'a Value, kind: &str) -> Option<(&'a str, &'static str)> {
    let other = |of: &'a Value, known: &[&str]| {
        let mut members = of.as_object().unwrap_or_default().iter();
        let other = members.find(|(name, value)| !known.contains(&name.as_str()) && !matches!(value, Value::Null | Value::Bool(false)));
        other.map(|(name, _)| name.as_str())
    };
    if kind != "json_schema" {
        return other(format, &["type"]).map(|name| (name, ": a schema goes with the type \"json_schema\""));
    }
    let beside = other(format, &["type", "json_schema"]).map(|name| (name, ": what belongs to the schema goes into its `json_schema`"));
    beside.or_else(|| other(format.get("json_schema")?, &OF_A_SCHEMA).map(|name| (name, "")))
}

/// Reads `response_format`. The template's reader is content with one that has no `type`, and overlooks what it does
/// not know, such as a schema beside the type `json_object`. Here these are errors, since whoever writes them wants
/// something else.
pub(crate) fn parse(format: Option<&Value>) -> Result<ResponseFormat, ApiError> {
    let Some(format) = format else { return Ok(ResponseFormat::Text) };
    let kind = format.get("type").and_then(Value::as_str);
    let wrong = match (kind, kind.and_then(|kind| unknown(format, kind))) {
        (None, _) => "`response_format` must be an object with a `type`: \"text\", \"json_object\" or \"json_schema\"".to_owned(),
        (Some(kind @ ("text" | "json_object" | "json_schema")), Some((name, instead))) => {
            format!("a `response_format` of type {kind:?} has no `{name}`{instead}")
        }
        (Some(_), _) => return template::response_format(format).map_err(|e| template_error("response_format", e)),
    };
    Err(ApiError::invalid_value("response_format", wrong))
}

/// Called once, as the server starts. The first request for structured output is not to wait for what holds for
/// all of them: that is made on a thread of its own, which takes it a fifth of a second and 27 MB for a
/// vocabulary of 262,144 tokens.
pub(crate) fn prepare(s: &AppState) {
    let s = s.clone();
    // Nobody waits for it. If there is no thread for it, the first request makes it.
    let made = std::thread::Builder::new().name("vocabulary".into()).spawn(move || {
        let tags = marks(&s, &Start::Content).and_then(|marks| marks.layout.tags());
        tags.into_iter().for_each(|tags| s.vocabulary().prepare(tags));
        s.vocabulary();
    });
    drop(made);
}

/// The index of a vocabulary of `size` tokens, which holds for every request. It has no bytes for what is never a
/// part of a text: tokens that end the answer, numbers without a token, and control tokens — also those that a
/// tokenizer writes out like any text, as some do with `<think>` and `<tool_call>`.
pub(crate) fn index(t: &dyn Tokenizer, specials: &Specials, size: u32) -> VocabMaskIndex {
    let bytes = |id: TokenId| {
        if id >= t.vocab_size() || t.is_special(id) || specials.ends.contains(&id) {
            return vec![];
        }
        let bytes = t.token_bytes(id);
        let is_control = std::str::from_utf8(&bytes).is_ok_and(|text| t.special(text) == Some(id));
        if is_control {
            vec![]
        } else {
            bytes
        }
    };
    VocabMaskIndex::new(&(0..size).map(bytes).collect::<Vec<_>>())
}

/// The control tokens that divide an answer of the served model, and end it. `None`: its tokenizer does not
/// have what the chat format needs.
fn marks(s: &AppState, start: &Start) -> Option<Marks> {
    let (t, specials, size) = (s.tokenizer(), s.specials(), s.engine().info().vocab_size);
    let is_token = |id: &TokenId| *id < size;
    let token = |name: &str| t.special(name).filter(is_token);
    let pair = |pair: Option<(TokenId, TokenId)>| pair.filter(|(open, close)| is_token(open) && is_token(close));
    let (end, layout) = match &s.config().format {
        Some(format) => (format.grammar.end_of_turn(), format.grammar.layout(token, start)?),
        None => ("</s>", Layout::Mistral { think: pair(specials.think), call: pair(specials.tool_calls.zip(specials.args)) }),
    };
    let mut ends: Vec<TokenId> = specials.ends.iter().copied().filter(is_token).collect();
    // First the one that belongs there: where the answer has to end, that is the one to draft.
    ends.sort_by_key(|id| token(end) != Some(*id));
    Some(Marks { ends, layout })
}

/// What a conversation says of its answer.
struct Wanted<'a> {
    format: &'a ResponseFormat,
    /// The tools that the model is shown, and the parameters of the strict ones.
    tools: Vec<(&'a str, Option<&'a Value>)>,
    /// The answer has to be a call, and the prompt has not begun one.
    a_call: bool,
}

impl Wanted<'_> {
    fn of<'a>(conversation: &'a Conversation, start: &Start) -> Wanted<'a> {
        let (format, tools) = match conversation {
            Conversation::Mistral { request, .. } if request.tool_choice == ToolChoice::None => (&request.response_format, vec![]),
            Conversation::Mistral { request, .. } => {
                let tools = request.tools.iter().flatten().map(|tool| (tool.name.as_str(), tool.strict.then_some(&tool.parameters)));
                (&request.response_format, tools.collect())
            }
            Conversation::Native(request) => (&request.response_format, request.tools.iter().map(|tool| (tool.name.as_str(), tool.strict.as_ref())).collect()),
        };
        Wanted { format, tools, a_call: *start == Start::AnyCall }
    }

    /// Whether the answer may be whatever the model says.
    fn is_nothing(&self) -> bool {
        *self.format == ResponseFormat::Text && !self.a_call && self.tools.iter().all(|(_, strict)| strict.is_none())
    }
}

/// Whether an answer to this conversation that has come to its end is complete, the calls in it included: it is held to
/// a format or to the parameters of a strict tool. One that is held to the names of the tools alone is not.
pub(crate) fn is_held(conversation: &Conversation) -> bool {
    !Wanted::of(conversation, &Start::Content).is_nothing()
}

/// Whether `tool_choice` asks for a call and leaves the model a name to write: that of the call the prompt has begun, or
/// that of another one behind it. A model that is not held to the tools would write any name there, or a text.
fn names_a_call(start: &Start, max_calls: usize) -> bool {
    match start {
        Start::ToolName | Start::AnyCall => true,
        Start::ToolArgs { .. } => max_calls > 1,
        Start::Content | Start::Reasoning => false,
    }
}

/// What the answer to a conversation is held to: the format it is asked for, the parameters of the
/// strict tools the model is shown, and the names of all of them if one is strict or if `tool_choice` asks for a
/// call. Besides, to no reasoning where that is asked for ([`crate::no_reasoning`]). `None`: it may say
/// anything. Whoever reads the answer reads the arguments of a strict tool by what they are held to: that
/// goes into the `markup` of the prompt. `named_only`: behind
/// the call that `tool_choice` names, the answer may have others of that tool, and of no other (`x_named_tool_only`).
pub(crate) fn hold(
    s: &AppState,
    common: &Common,
    conversation: &Conversation,
    prompt: &mut Prompt,
    max_calls: usize,
    named_only: bool,
) -> Result<Option<Box<dyn Constraint>>, ApiError> {
    let wanted = Wanted::of(conversation, &prompt.start);
    if wanted.is_nothing() && !names_a_call(&prompt.start, max_calls) {
        return Ok(no_reasoning::hold(s, conversation, &prompt.start, None));
    }
    if common.ignore_eos {
        let message = "`ignore_eos` does not go with `response_format`, a strict tool or a call that is required: such an answer is over when it is complete";
        return Err(ApiError::invalid_value("ignore_eos", message));
    }
    if *wanted.format != ResponseFormat::Text && !common.stop.is_empty() {
        let message =
            "`stop` does not go with a JSON `response_format`: a stop string would cut the JSON where it stands in it, and an answer ends where its JSON does";
        return Err(ApiError::invalid_value("stop", message));
    }
    let marks = marks(s, &prompt.start).ok_or_else(|| ApiError::internal("the tokenizer of the model does not have the control tokens of its chat format"))?;
    let start = match &prompt.start {
        Start::Content | Start::AnyCall => AnswerStart::Text,
        Start::Reasoning => AnswerStart::Reasoning,
        Start::ToolName => AnswerStart::Name,
        Start::ToolArgs { name } => AnswerStart::Arguments(name),
    };
    let begun = begun(s, conversation, &prompt.tokens);
    let cache = s.0.grammars.as_ref().filter(|_| common.cache == CachePolicy::UseAndStore && !common.retention.ttl.is_some_and(|t| t.is_zero()));
    // A message that is to be continued may have been begun in another way than the model's.
    for options in [OWN, ANY] {
        let compiler = Compiler { cache, group: common.retention, options };
        let (mut rules, strict) = rules(s.vocabulary(), marks.clone(), &wanted, compiler)?;
        if let (true, Start::ToolArgs { name }) = (named_only, &prompt.start) {
            rules = rules.only_tool(name);
        }
        let answer = Arc::new(rules.calls(max_calls)).begin(start);
        let mut answer =
            answer.ok_or_else(|| ApiError::internal("the answer is to begin with a call that nothing in the chat format of the model stands for"))?;
        if answer.resume(&begun) {
            if let Markup::Native(_, signatures) = &mut prompt.markup {
                *signatures = Arc::new(signatures.held(strict));
            }
            return Ok(no_reasoning::hold(s, conversation, &prompt.start, Some(Box::new(answer))));
        }
    }
    Err(ApiError::invalid_value("messages", "the message to be continued is no beginning of what `response_format` asks for"))
}

/// What the prompt has of the answer already: the text, or the reasoning, that the model is to continue.
fn begun(s: &AppState, conversation: &Conversation, prompt: &[TokenId]) -> String {
    match conversation {
        // No format but Mistral's has a message that the model continues.
        Conversation::Native(_) => String::new(),
        // Here the texts of the messages stand one after the other, without a mark between them.
        Conversation::Mistral { request, .. } if s.config().dialect == ChatDialect::Raw => match request.messages.last() {
            Some(Message::Assistant { content: Some(Content::Text(text)), prefix: true, .. }) => text.clone(),
            Some(Message::Assistant { content: Some(Content::Chunks(chunks)), prefix: true, .. }) => {
                let text = |c: &Chunk| match c {
                    Chunk::Text(text) | Chunk::Think { thinking: text, .. } => text.clone(),
                    // The model says none.
                    Chunk::Picture(_) => String::new(),
                };
                chunks.iter().map(text).collect()
            }
            _ => String::new(),
        },
        // Behind the last control token, be that the end of what the user says, or of reasoning.
        Conversation::Mistral { .. } => {
            let t = s.tokenizer().as_ref();
            text_of(t, &prompt[prompt.iter().rposition(|id| t.is_special(*id)).map_or(0, |last| last + 1)..])
        }
    }
}

/// The rules for the answers to a request, and what the arguments of its strict tools are held to.
type Rules = (AnswerRules, Vec<(String, Arc<Grammar>)>);

fn rules(vocabulary: &Arc<VocabMaskIndex>, marks: Marks, wanted: &Wanted<'_>, compiler: Compiler<'_>) -> Result<Rules, ApiError> {
    let tags = marks.layout.tags();
    let rules = AnswerRules::new(vocabulary, marks);
    let mut rules = match wanted.format {
        ResponseFormat::Text => rules,
        ResponseFormat::JsonObject => rules.text(compiler.grammar(Kind::Object, String::new(), "the JSON object")?),
        ResponseFormat::JsonSchema { schema, strict } => {
            rules.text(compiler.grammar(Kind::Schema { strict: *strict }, pyjson::dumps_schema(schema), "the schema of `response_format`")?)
        }
    };
    if wanted.a_call {
        // Of a format there is only to know that it could be kept.
        rules = rules.no_text();
    }
    let mut held = vec![];
    for (i, (name, parameters)) in wanted.tools.iter().enumerate() {
        // A call says no more than the name.
        let same = wanted.tools[..i].iter().find(|(other, _)| other == name);
        if same.is_some_and(|(_, other)| parameters.is_some() || other.is_some()) {
            return Err(ApiError::invalid_value(
                "tools",
                format!("two tools are called {name:?}, and one of them is strict: a call would not say which it is of"),
            ));
        }
        let grammar = parameters.map(|parameters| {
            // A tool that says nothing of parameters takes none.
            let parameters = match pyjson::dumps_schema(parameters) {
                nothing if nothing == "{}" => r#"{"additionalProperties": false}"#.to_owned(),
                parameters => parameters,
            };
            compiler.grammar(Kind::Tool(tags), parameters, &format!("the `parameters` of the strict tool {name:?}"))
        });
        let grammar = grammar.transpose()?;
        held.extend(grammar.iter().map(|grammar| ((*name).to_owned(), grammar.clone())));
        rules = rules.tool(name, grammar).map_err(|_| {
            ApiError::unsupported_parameter(
                "tools",
                format!("an answer cannot be held to a call of the tool {name:?}: in the chat format of this model the name would be misread"),
            )
        })?;
    }
    Ok((rules, held))
}

/// The grammar, or why no answer is promised to keep to it: `what` is the schema, `param` the field it
/// comes from. Draft 7 has words that a schema may say without holding anybody to them (`format`) or that it
/// does not know. Of a schema that is said to be `strict` they are refused as well.
fn kept(grammar: Result<Arc<Grammar>, SchemaError>, strict: bool, param: &str, what: &str) -> Result<Arc<Grammar>, ApiError> {
    let refused = |e: &SchemaError| {
        let message = format!("{what} cannot be enforced: {e}");
        match e.reason {
            Reason::NotJson(_) | Reason::Malformed { .. } | Reason::Circular | Reason::Unsatisfiable => ApiError::invalid_value(param, message),
            _ => ApiError::unsupported_parameter(param, message),
        }
    };
    let grammar = grammar.map_err(|e| refused(&e))?;
    // An answer could come to a point where nothing that conforms can follow.
    if let Some(e) = grammar.obstacle() {
        return Err(refused(e));
    }
    // By convention, words with `x-` are for somebody else.
    let ignored: Vec<_> = grammar.ignored().iter().filter(|word| !word.keyword.starts_with("x-")).collect();
    match &ignored[..] {
        [] => {}
        [word, ..] if strict => {
            let message = format!("{what} cannot be enforced: nothing is held to `{}` here (at {})", word.keyword, word.pointer);
            return Err(ApiError::unsupported_parameter(param, format!("{message}; leave it out, or do not ask for `strict`")));
        }
        words => {
            let words: Vec<String> = words.iter().map(|word| format!("`{}` at {}", word.keyword, word.pointer)).collect();
            tracing::info!("the answer is not held to all words of {what}: {}", words.join(", "));
        }
    }
    Ok(grammar)
}

/// Whether this is what the engine says of a request whose constraint allows no token where its text stands
/// (`EngineError::Config`, which has no variant for it).
pub(crate) fn is_dead_end(why: &str) -> bool {
    why.contains("constraint allows no token")
}

/// The answer cannot go on. A schema that can lead there is refused before ([`kept`]), so it is for want of
/// a token: the model has none for a text that conforms.
pub(crate) fn dead_end() -> ApiError {
    let message = "the answer cannot go on: the model has no token for what the request holds it to (`response_format`, the `parameters` of a strict tool, or the names of the tools)";
    ApiError { param: None, ..ApiError::invalid_value("", message) }
}

#[cfg(test)]
mod tests {
    use sparkplug_grammar::Tags;

    use super::*;
    use crate::prompt::tests::{fixture_like, tekken_like};
    use crate::template::Grammar as Format;

    /// A control token is no part of a text, whatever the tokenizer says it decodes to.
    #[test]
    fn a_vocabulary_has_bytes_for_texts_alone() {
        struct Spoken(sparkplug_core::ByteTokenizer);
        impl Tokenizer for Spoken {
            fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
                self.0.encode(text, out);
            }
            fn special(&self, name: &str) -> Option<TokenId> {
                self.0.special(name)
            }
            fn decode_stream(&self) -> Box<dyn sparkplug_core::StreamDecoder> {
                self.0.decode_stream()
            }
            fn is_special(&self, id: TokenId) -> bool {
                id < 3
            }
            fn vocab_size(&self) -> u32 {
                self.0.vocab_size()
            }
            fn token_bytes(&self, id: TokenId) -> Vec<u8> {
                match self.0.specials.get(id as usize) {
                    Some(name) if id >= 3 => name.clone().into_bytes(),
                    _ => self.0.token_bytes(id),
                }
            }
        }
        let t = Spoken(tekken_like());
        assert_eq!(t.token_bytes(34), b"[THINK]");
        let vocabulary = index(&t, &Specials { ends: vec![1000 + b'z' as u32], ..Specials::of(&t, &[]) }, 1300);
        assert_eq!(vocabulary.tokens(), 1300);
        for (id, bytes) in [(2, &b""[..]), (34, b""), (999, b""), (1000 + b'a' as u32, b"a"), (1000 + b'z' as u32, b""), (1256, b""), (1299, b"")] {
            assert_eq!(vocabulary.bytes(id), bytes, "{id}");
        }
    }

    #[test]
    fn a_format_says_how_its_answers_are_divided() {
        let t = fixture_like();
        let token = |name: &str| {
            ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|start|>", "<|message|>", "<|eom|>"].iter().position(|n| *n == name).map(|i| i as TokenId)
        };
        let qwen4 = |think| Some(Layout::Qwen4 { think, call: Some((2, 3)) });
        assert_eq!(Format::Qwen4.layout(token, &Start::Reasoning), qwen4(Some((0, 1))));
        // Where the prompt has closed the reasoning there is none to come.
        assert_eq!(Format::Qwen4.layout(token, &Start::Content), qwen4(None));
        assert_eq!(Format::MuseGlimmer.layout(token, &Start::Content), Some(Layout::Muse { start: 4, message: 5, end: 6 }));
        assert_eq!(Format::MuseGlimmer.layout(|name| t.special(name), &Start::Content), None);
        assert_eq!(Format::Qwen4.layout(|name| t.special(name), &Start::Content).unwrap().tags(), Some(Tags::Qwen4));
    }

    #[test]
    fn a_schema_is_kept_or_refused_with_the_word_and_its_place() {
        let schema = |schema: &str, strict: bool| {
            kept(Grammar::json_schema(schema, &OWN).map(Arc::new), strict, "response_format", "the schema").map(drop).map_err(|e| (e.code, e.message))
        };
        let property = |word: &str| format!(r#"{{"type": "object", "properties": {{"a": {{"type": "string", {word}}}}}}}"#);
        assert_eq!(schema(&property(r#""maxLength": 3"#), true), Ok(()));
        for (word, name) in [(r#""format": "email""#, "`format`"), (r#""maxLen": 3"#, "`maxLen`")] {
            assert_eq!(schema(&property(word), false), Ok(()), "{word}");
            let (code, message) = schema(&property(word), true).unwrap_err();
            assert!(
                code == "unsupported_parameter" && message.contains(name) && message.contains("(at #/properties/a)") && message.contains("`strict`"),
                "{message}"
            );
        }
        assert_eq!(schema(&property(r#""x-order": 1, "title": "A", "default": "", "examples": []"#), true), Ok(()));
        for strict in [false, true] {
            for (wrong, code, said) in [
                (property(r#""pattern": "a+""#), "unsupported_parameter", "`pattern`"),
                (property(r##""$ref": "#/nowhere""##), "unsupported_parameter", "#/nowhere"),
                (r#"{"oneOf": [{"properties": {"a": {}}}, {"properties": {"b": {}}}]}"#.to_owned(), "unsupported_parameter", "`oneOf`"),
                (property(r#""minLength": 3, "maxLength": 2"#).replace("}}}", r#"}}, "required": ["a"]}"#), "invalid_value", "cannot be enforced"),
                (r#"{"type": 5}"#.to_owned(), "invalid_value", "`type`"),
            ] {
                let (got, message) = schema(&wrong, strict).unwrap_err();
                assert!(got == code && message.contains(said), "{wrong}: {got}, {message}");
            }
        }
    }

    #[test]
    fn the_same_parameters_share_a_grammar_even_when_the_name_changes() {
        let t = crate::prompt::tests::tekken_like();
        let vocabulary = Arc::new(index(&t, &Specials::of(&t, &[2]), t.vocab_size()));
        let marks = Marks { ends: vec![2], layout: Layout::Mistral { think: None, call: Some((9, 32)) } };
        let schema = pyjson::parse(r#"{"type": "object", "properties": {"x": {"type": "string"}}}"#).unwrap();
        let cache = Grammars::default();
        let for_name = |name| {
            let wanted = Wanted { format: &ResponseFormat::Text, tools: vec![(name, Some(&schema))], a_call: false };
            let compiler = Compiler { cache: Some(&cache), group: Default::default(), options: OWN };
            rules(&vocabulary, marks.clone(), &wanted, compiler).unwrap().1.remove(0).1
        };
        assert!(Arc::ptr_eq(&for_name("first"), &for_name("second")));
    }
}

//! Whole answers in each of the chat formats: reasoning, a text under a grammar and calls of tools, with
//! control tokens between them. What is right is said a second time here, by cutting an answer at its
//! marks and judging every part by itself.
#[path = "common/bpe.rs"]
mod bpe;
mod common;
#[path = "common/tagged.rs"]
mod tagged;

use bpe::Tokenizer;
use common::*;
use sparkplug_core::sampler::sample_candidates;
use sparkplug_grammar::*;
use std::fmt;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tagged::*;

/// `GRAMMAR_FUZZ=n` tries n times as much, and `GRAMMAR_SEED` other things.
fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

fn seed(of: u64) -> Rng {
    Rng(of + 1000 * setting("GRAMMAR_SEED", 0) as u64)
}

const END: u32 = 2;
/// A control token that divides nothing.
const OTHER: u32 = 4;
/// Before the head of a message, between the head and its text, and after it.
const START: u32 = 5;
const MESSAGE: u32 = 6;
const OVER: u32 = 7;
const CALL: u32 = 9;
const ARGS: u32 = 32;
const THINK: u32 = 34;
const THOUGHT: u32 = 35;
const CALLED: u32 = 36;
const MARKS: [u32; 10] = [END, CALL, ARGS, THINK, THOUGHT, OTHER, CALLED, START, MESSAGE, OVER];
/// As they are written here.
const WRITTEN: [&str; 10] = ["[END]", "[CALL]", "[ARGS]", "[THINK]", "[/THINK]", "[OTHER]", "[/CALL]", "[START]", "[MESSAGE]", "[OVER]"];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Format {
    Mistral,
    Qwen4,
    Muse,
}

const FORMATS: [Format; 3] = [Format::Mistral, Format::Qwen4, Format::Muse];

impl Format {
    fn marks(self) -> Marks {
        let (think, call) = (Some((THINK, THOUGHT)), Some((CALL, if self == Format::Mistral { ARGS } else { CALLED })));
        let layout = match self {
            Format::Mistral => Layout::Mistral { think, call },
            Format::Qwen4 => Layout::Qwen4 { think, call },
            Format::Muse => Layout::Muse { start: START, message: MESSAGE, end: OVER },
        };
        Marks { ends: vec![END], layout }
    }

    /// How arguments are written, if not as JSON.
    fn form(self) -> Option<&'static Form> {
        [None, Some(&QWEN4), Some(&MUSE)][self as usize]
    }

    /// What says whose arguments follow, after the mark of a call or in the message to a tool.
    fn before(self, name: &str) -> String {
        match self {
            Format::Mistral => name.to_owned(),
            Format::Qwen4 => format!("\n<function={name}>\n"),
            Format::Muse => format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", MUSE.spelled(name)),
        }
    }
}

fn marks() -> Marks {
    Format::Mistral.marks()
}

fn marks_with(think: Option<(u32, u32)>, call: Option<(u32, u32)>) -> Marks {
    Marks { ends: vec![END], layout: Layout::Mistral { think, call } }
}

/// Pieces of the words between the parts, as tokens that are learned from calls would be.
const PIECES: &str = concat!(
    ">\n|</|<parameter|=|</parameter|\n</parameter>\n|\n</|</function>\n|function|parameter|1\n</|\n<",
    "| to| to=|assistant| to=user|atem|:function|_calls|</atem:parameter>\n|</atem:invoke>\n|\">|</atem:|invoke",
);

fn vocabulary() -> &'static (Arc<VocabMaskIndex>, Tokenizer) {
    static VOCABULARY: OnceLock<(Arc<VocabMaskIndex>, Tokenizer)> = OnceLock::new();
    VOCABULARY.get_or_init(|| {
        let mut vocab = bpe::vocabulary(4000);
        vocab.extend(PIECES.split('|').map(|piece| piece.as_bytes().to_vec()));
        (Arc::new(VocabMaskIndex::new(&vocab)), Tokenizer::new(&vocab))
    })
}

fn index() -> &'static Arc<VocabMaskIndex> {
    &vocabulary().0
}

fn text(tokens: &[u32]) -> Vec<u8> {
    tokens.iter().flat_map(|t| index().bytes(*t)).copied().collect()
}

/// Cuts a text into tokens, each any of those that fit.
fn tokens(rng: &mut Rng, mut text: &[u8]) -> Vec<u32> {
    let mut out = vec![];
    while !text.is_empty() {
        let fits = |t: &u32| !index().bytes(*t).is_empty() && text.starts_with(index().bytes(*t));
        let fitting: Vec<u32> = (0..index().tokens() as u32).filter(fits).collect();
        out.push(*rng.pick(&fitting));
        text = &text[index().bytes(out[out.len() - 1]).len()..];
    }
    out
}

/// The tokens of an answer with its marks, and between these the longest tokens that fit.
fn encode(mut answer: &str) -> Vec<u32> {
    let mut out = vec![];
    while !answer.is_empty() {
        if let Some(mark) = WRITTEN.iter().position(|mark| answer.starts_with(mark)) {
            out.push(MARKS[mark]);
            answer = &answer[WRITTEN[mark].len()..];
        } else {
            let end = WRITTEN.iter().filter_map(|mark| answer.find(mark)).min().unwrap_or(answer.len());
            // No token goes on behind a line end: tokenizers cut a text there before anything else.
            answer[..end].split_inclusive('\n').for_each(|line| out.extend(vocabulary().1.encode(line.as_bytes())));
            answer = &answer[end..];
        }
    }
    out
}

fn show(tokens: &[u32]) -> String {
    let show = |t: &u32| match MARKS.iter().position(|mark| mark == t) {
        Some(mark) => WRITTEN[mark].to_string(),
        None if index().bytes(*t).is_empty() => format!("[{t}]"),
        None => index().bytes(*t).escape_ascii().to_string(),
    };
    tokens.iter().map(show).collect::<Vec<_>>().join("|")
}

#[derive(Clone)]
struct Json {
    schema: String,
    grammar: Arc<Grammar>,
    /// Some that it lets through.
    texts: Vec<Vec<u8>>,
}

impl fmt::Debug for Json {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.schema)
    }
}

/// What the text of an answer may be.
#[derive(Debug, Clone)]
enum Text {
    Any,
    Json(Json),
    /// There is to be a call instead.
    None,
}

/// What a request asks for.
struct Request {
    format: Format,
    text: Text,
    tools: Vec<(&'static str, Option<Json>)>,
    calls: usize,
    rules: Arc<AnswerRules>,
}

impl fmt::Debug for Request {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:?}: text {:?}, {} calls of {:?}", self.format, self.text, self.calls, self.tools)
    }
}

/// Schemas with short texts, so that an answer comes to its end.
const SCHEMAS: [&str; 7] = [
    r#"{"type": "object", "properties": {}, "additionalProperties": false}"#,
    r#"{"type": "object", "properties": {"city": {"type": "string", "maxLength": 3}}, "required": ["city"], "additionalProperties": false}"#,
    r#"{"type": "object", "properties": {"kind": {"const": "get"}, "n": {"type": "integer"}}, "required": ["kind"], "additionalProperties": false}"#,
    r#"{"enum": [1, 12, "a", null]}"#,
    r#"{"type": "integer", "minimum": 0, "maximum": 20}"#,
    r#"{"type": "array", "items": {"type": "boolean"}, "maxItems": 3}"#,
    r#"{"type": "string", "maxLength": 4}"#,
];
/// Schemas of arguments, of the same kind.
const ARGUMENTS: [&str; 5] = [
    r#"{"properties": {}, "additionalProperties": false}"#,
    r#"{"properties": {"city": {"type": "string", "maxLength": 3}}, "required": ["city"], "additionalProperties": false}"#,
    r#"{"properties": {"kind": {"const": "get"}, "n": {"type": ["integer", "string"], "maxLength": 2}}, "required": ["kind"], "additionalProperties": false}"#,
    r#"{"properties": {"on": {"type": "boolean"}, "list": {"type": "array", "items": {"type": "boolean"}, "maxItems": 2}}, "additionalProperties": false}"#,
    r#"{"properties": {"at": {"enum": ["a\n</", "1", null]}}, "additionalProperties": {"type": "integer", "minimum": 0, "maximum": 20}}"#,
];
/// Names of tools that begin alike, some like those whom a message can be to.
const NAMES: [&str; 14] =
    ["get", "get_weather", "get_weather_v2", "getter", "set", "s", "now", "name", "Weather", "user_info", "selfie", "use", "say \"hi\" & 'bye'", "é to=user"];

impl Request {
    fn new(format: Format, text: Text, tools: Vec<(&'static str, Option<Json>)>, calls: usize) -> Request {
        let rules = AnswerRules::new(index(), format.marks()).calls(calls);
        let rules = match &text {
            Text::Any => rules,
            Text::Json(json) => rules.text(json.grammar.clone()),
            Text::None => rules.no_text(),
        };
        let rules = tools.iter().fold(rules, |rules, (name, json)| rules.tool(name, json.as_ref().map(|j| j.grammar.clone())).unwrap());
        Request { format, text, tools, calls, rules: Arc::new(rules) }
    }

    fn any(rng: &mut Rng) -> Request {
        let format = *rng.pick(&FORMATS);
        let mut names = NAMES;
        rng.shuffle(&mut names);
        let tools: Vec<_> = names[..rng.below(5)].iter().map(|name| (*name, (!rng.one_in(3)).then(|| arguments(rng, format)))).collect();
        let calls = *rng.pick(&[0, 1, 2, 3, usize::MAX]);
        let text = match rng.below(5) {
            0 | 1 => Text::Any,
            2 if !tools.is_empty() && calls > 0 => Text::None,
            _ => Text::Json(json(rng)),
        };
        Request::new(format, text, tools, calls)
    }

    /// Any place where an answer can begin.
    fn start(&self, rng: &mut Rng) -> AnswerStart<'static> {
        let can_call = !self.tools.is_empty() && self.calls > 0;
        match rng.below(6) {
            0 => AnswerStart::Reasoning,
            1 if can_call && self.format != Format::Muse => AnswerStart::Name,
            2 if can_call => AnswerStart::Arguments(rng.pick(&self.tools).0),
            _ => AnswerStart::Text,
        }
    }

    fn most(&self) -> usize {
        if self.tools.is_empty() {
            0
        } else {
            self.calls
        }
    }

    /// Whether some tokens are a whole answer.
    fn is_right(&self, start: AnswerStart, tokens: &[u32]) -> bool {
        let Some((&END, tokens)) = tokens.split_last() else { return false };
        if tokens.iter().any(|t| *t == END || *t as usize >= index().tokens()) {
            return false;
        }
        if self.format == Format::Muse {
            return self.is_turn(start, tokens);
        }
        let mut parts = tokens.split(|t| *t == CALL).peekable();
        let first = parts.next().unwrap();
        // Of a call that the prompt has begun this is the beginning.
        let (mut calls, judged) = match start {
            AnswerStart::Name => (1, self.call(if self.format == Format::Qwen4 { "\n" } else { "" }, first)),
            AnswerStart::Arguments(name) if self.format == Format::Qwen4 => (1, self.call(&self.format.before(name), first)),
            AnswerStart::Arguments(name) => (1, self.arguments(name.as_bytes(), first)),
            _ => (0, self.opening(start == AnswerStart::Reasoning, first, parts.peek().is_some())),
        };
        let Some(mut is_free) = judged else { return false };
        for part in parts {
            if calls == self.most() {
                // Where every token may come so may this one, and nobody reads on.
                return is_free;
            }
            calls += 1;
            is_free = match self.call("", part) {
                Some(is_free) => is_free,
                None => return false,
            };
        }
        true
    }

    /// Whether every token may come in this part, or `None` if it is not right.
    fn opening(&self, thinks: bool, part: &[u32], calls: bool) -> Option<bool> {
        if let Text::Any = self.text {
            return Some(true);
        }
        let part = match part {
            [THINK, thoughts @ ..] if !thinks => Some(thoughts),
            _ => thinks.then_some(part),
        }
        .map_or(Some(part), |thoughts| thoughts.iter().position(|t| *t == THOUGHT).map(|end| &thoughts[end + 1..]));
        match (part, &self.text) {
            (None | Some([]), _) => calls.then_some(false),
            (Some(part), Text::Json(json)) => (!calls && is_json(json, part)).then_some(false),
            _ => None,
        }
    }

    /// The same for what is between two marks of calls. `before` is what the prompt has of it.
    fn call(&self, before: &str, part: &[u32]) -> Option<bool> {
        if self.format == Format::Mistral {
            let name = part.iter().position(|t| *t == ARGS)?;
            return self.arguments(&text(&part[..name]), &part[name + 1..]).filter(|_| is_text(&part[..name]));
        }
        let (&CALLED, part) = part.split_last()? else { return None };
        let call = [before.as_bytes(), &text(part)].concat();
        let name = call.strip_prefix(b"\n<function=")?;
        let name = std::str::from_utf8(&name[..name.iter().position(|b| *b == b'>')?]).ok()?;
        let rest = behind(part, self.format.before(name).strip_prefix(before)?)?;
        (is_text(part) && self.are_arguments(name, &text(rest))).then_some(false)
    }

    fn arguments(&self, name: &[u8], part: &[u32]) -> Option<bool> {
        match &self.tools.iter().find(|(tool, _)| tool.as_bytes() == name)?.1 {
            Some(json) => is_json(json, part).then_some(false),
            None => Some(true),
        }
    }

    /// Whether a text between tags is right for a tool.
    fn are_arguments(&self, name: &str, text: &[u8]) -> bool {
        match self.tools.iter().find(|(tool, _)| *tool == name) {
            Some((_, Some(json))) => takes(&json.grammar, text),
            Some((_, None)) => {
                let Some(form) = self.format.form() else { return true };
                let read = std::str::from_utf8(text).ok().and_then(|text| form.read(text));
                read.is_some_and(|all| all.iter().enumerate().all(|(i, (name, _))| form.is_plain(name) && all[..i].iter().all(|(n, _)| n != name)))
            }
            None => false,
        }
    }

    /// Whether some tokens are messages, one after the other, that make an answer.
    fn is_turn(&self, start: AnswerStart, mut rest: &[u32]) -> bool {
        let is_held = !matches!(self.text, Text::Any);
        let (mut calls, mut thought) = (0, false);
        // Whom the message is to that the prompt has begun, and else what there is of its head.
        let mut to = match start {
            AnswerStart::Reasoning => Some("self".to_owned()),
            AnswerStart::Arguments(name) => Some(name.to_owned()),
            _ => None,
        };
        let mut head = "assistant";
        loop {
            let is_begun = to.is_some();
            let whom = match to.take() {
                Some(to) => to,
                None => {
                    let Some(end) = rest.iter().position(|t| *t == MESSAGE).filter(|end| is_text(&rest[..*end])) else { return false };
                    let Ok(head) = String::from_utf8([head.as_bytes(), &text(&rest[..end])].concat()) else { return false };
                    rest = &rest[end + 1..];
                    let Some(to) = head.strip_prefix("assistant to=") else { return false };
                    to.to_owned()
                }
            };
            let (body, after) = rest.split_at(rest.iter().position(|t| [OVER, START].contains(t)).unwrap_or(rest.len()));
            match (whom.as_str(), &self.text) {
                ("self", _) if is_held && (thought || calls > 0) => return false,
                ("self", _) => thought = true,
                ("user", Text::Json(json)) => return calls == 0 && after.is_empty() && is_json(json, body),
                ("user" | "commentary", Text::Any) => {}
                ("user" | "commentary", _) => return false,
                (name, _) => {
                    calls += 1;
                    let arguments = if is_begun { Some(body) } else { behind(body, &self.format.before(name)) };
                    let is_call = is_text(body) && arguments.is_some_and(|arguments| self.are_arguments(name, &text(arguments)));
                    let is_last = is_held && calls == self.most();
                    let ends = after.is_empty() || after[0] == OVER && !is_last;
                    if calls > self.most() || !is_call || !ends {
                        return false;
                    }
                }
            }
            let may_end = !is_held || calls > 0;
            rest = match after {
                [] | [OVER] => return may_end,
                [OVER, START, rest @ ..] | [START, rest @ ..] => rest,
                _ => return false,
            };
            head = "";
        }
    }

    /// An answer as a model may write it, and which is right.
    fn compose(&self, rng: &mut Rng, start: AnswerStart) -> Vec<u32> {
        let mut calls = rng.below(4).min(self.most());
        if let Text::None = self.text {
            calls = calls.max(1);
        }
        let mut answer = if self.format == Format::Muse {
            self.turn(rng, start, calls)
        } else {
            let (mut answer, calls) = match start {
                AnswerStart::Name => {
                    let call = self.any_call(rng);
                    // The line end after the mark is in the prompt.
                    let read = if self.format == Format::Qwen4 { 1 } else { 0 };
                    let tokens = [tokens(rng, &call.0[read..]), call.1].concat();
                    (tokens, calls.saturating_sub(1))
                }
                AnswerStart::Arguments(name) => (self.any_arguments(rng, name), calls.saturating_sub(1)),
                _ => (self.opened(rng, start, calls), calls),
            };
            for _ in 0..calls {
                let (before, rest) = self.any_call(rng);
                answer.push(CALL);
                answer.extend([tokens(rng, &before), rest].concat());
            }
            answer
        };
        answer.push(END);
        answer
    }

    /// Reasoning and a text, up to the first of so many calls.
    fn opened(&self, rng: &mut Rng, start: AnswerStart, calls: usize) -> Vec<u32> {
        let mut answer = vec![];
        if start == AnswerStart::Reasoning {
            answer.append(&mut anything(rng));
            answer.push(THOUGHT);
        } else if rng.one_in(2) {
            answer.push(THINK);
            answer.append(&mut anything(rng));
            answer.push(THOUGHT);
        }
        match &self.text {
            Text::Any => answer.append(&mut anything(rng)),
            Text::Json(json) if calls == 0 => answer.append(&mut any_of(rng, json)),
            // Reasoning may also end with the call.
            _ if answer.last() == Some(&THOUGHT) && rng.one_in(3) => drop(answer.pop()),
            _ => {}
        }
        answer
    }

    /// A call from behind its mark on: the text that names the tool, and the rest.
    fn any_call(&self, rng: &mut Rng) -> (Vec<u8>, Vec<u32>) {
        let name = rng.pick(&self.tools).0;
        let mut rest = self.any_arguments(rng, name);
        if self.format == Format::Mistral {
            rest.insert(0, ARGS);
        }
        (self.format.before(name).into_bytes(), rest)
    }

    fn any_arguments(&self, rng: &mut Rng, name: &str) -> Vec<u32> {
        let mut answer = match (&self.tools.iter().find(|t| t.0 == name).unwrap().1, self.format.form()) {
            (Some(json), _) => any_of(rng, json),
            (None, None) => anything(rng),
            (None, Some(form)) => {
                let names: Vec<&str> = ["a", "b c", "city", "é"].into_iter().filter(|_| rng.one_in(3)).collect();
                let all: Vec<(&str, &str)> = names.iter().map(|name| (*name, *rng.pick(&["", "Rome", "1", "{\"a\"", " \n", "</", "é€"]))).collect();
                tokens(rng, form.call(&all).as_bytes())
            }
        };
        if self.format == Format::Qwen4 {
            answer.push(CALLED);
        }
        answer
    }

    /// The same as messages.
    fn turn(&self, rng: &mut Rng, start: AnswerStart, calls: usize) -> Vec<u32> {
        let mut messages: Vec<Vec<u32>> = vec![];
        let mut add = |rng: &mut Rng, to: &str, body: Vec<u32>| {
            let head = if messages.is_empty() { format!(" to={to}") } else { format!("assistant to={to}") };
            messages.push([tokens(rng, head.as_bytes()), vec![MESSAGE], body].concat());
        };
        let is_call = matches!(start, AnswerStart::Arguments(_));
        match start {
            AnswerStart::Arguments(name) => {
                let body = self.any_arguments(rng, name);
                add(rng, "", body);
            }
            AnswerStart::Reasoning => {
                let body = anything(rng);
                add(rng, "", body);
            }
            _ if rng.one_in(2) => {
                let body = anything(rng);
                add(rng, "self", body);
            }
            _ => {}
        }
        match &self.text {
            Text::Any => {
                for _ in 0..rng.below(3).max((calls == 0) as usize) {
                    let (to, body) = (*rng.pick(&["self", "user", "commentary"]), anything(rng));
                    add(rng, to, body);
                }
            }
            Text::Json(json) if calls == 0 && !is_call => {
                let body = any_of(rng, json);
                add(rng, "user", body);
            }
            _ => {}
        }
        for _ in 0..calls - usize::from(is_call).min(calls) {
            let name = rng.pick(&self.tools).0;
            let body = [tokens(rng, self.format.before(name).as_bytes()), self.any_arguments(rng, name)].concat();
            add(rng, name, body);
        }
        // Of a message that the prompt has begun only the text is in the answer.
        if start != AnswerStart::Text {
            let text = messages[0].iter().position(|t| *t == MESSAGE).unwrap();
            messages[0].drain(..=text);
        }
        messages.join(&[OVER, START][..])
    }
}

/// Tokens that are not JSON, nor a mark that divides something.
fn anything(rng: &mut Rng) -> Vec<u32> {
    (0..rng.below(5)).map(|_| *rng.pick(&[OTHER, 1500, 1600, 3000, 20, 1123, 1034])).collect()
}

fn any_of(rng: &mut Rng, json: &Json) -> Vec<u32> {
    let text = rng.pick(&json.texts);
    tokens(rng, text)
}

/// The tokens behind those that spell a word. No token has the end of it and something else: a line end is
/// the last of a token in all vocabularies.
fn behind<'t>(part: &'t [u32], word: &str) -> Option<&'t [u32]> {
    (0..=part.len()).map(|n| part.split_at(n)).find(|(before, _)| text(before) == word.as_bytes()).map(|(_, after)| after)
}

fn is_text(part: &[u32]) -> bool {
    part.iter().all(|t| !index().bytes(*t).is_empty())
}

fn is_json(json: &Json, part: &[u32]) -> bool {
    is_text(part) && takes(&json.grammar, &text(part))
}

/// Arguments of a tool as the format writes them.
fn arguments(rng: &mut Rng, format: Format) -> Json {
    let Some(form) = format.form() else { return json(rng) };
    loop {
        let schema = if rng.one_in(3) { parameters(rng) } else { serde_json::from_str(rng.pick::<&str>(&ARGUMENTS)).unwrap() };
        let options = if rng.one_in(3) { GrammarOptions::complete() } else { GrammarOptions::canonical() };
        let Ok(grammar) = Grammar::tagged_arguments(&schema.to_string(), &GrammarOptions { max_depth: 5, ..options }, form.tags) else { continue };
        let grammar = Arc::new(grammar);
        let texts = (0..20).map(|_| {
            let arguments = value(rng, &schema, &schema, 5);
            write_call(rng, form, &arguments)
        });
        let texts: Vec<Vec<u8>> = texts.filter(|text| text.len() < 160 && takes(&grammar, text)).collect();
        if grammar.is_free_of_dead_ends() && !texts.is_empty() {
            return Json { schema: schema.to_string(), grammar, texts };
        }
    }
}

fn json(rng: &mut Rng) -> Json {
    loop {
        let schema = if rng.one_in(3) { document(rng).to_string() } else { rng.pick(&SCHEMAS).to_string() };
        let options = if rng.one_in(3) { GrammarOptions::complete() } else { GrammarOptions::canonical() };
        let Ok(grammar) = Grammar::json_schema(&schema, &GrammarOptions { max_depth: 5, ..options }) else { continue };
        let grammar = Arc::new(grammar);
        if !grammar.is_free_of_dead_ends() {
            continue;
        }
        let texts: Vec<Vec<u8>> = (0..5).filter_map(|_| written(rng, &grammar)).collect();
        if !texts.is_empty() {
            return Json { schema, grammar, texts };
        }
    }
}

/// Any text that a grammar lets through, if there is a short one that is easy to find.
fn written(rng: &mut Rng, grammar: &Arc<Grammar>) -> Option<Vec<u8>> {
    let (mut state, mut text) = (GrammarState::new(grammar), vec![]);
    while text.len() < 80 {
        let here = state.checkpoint();
        let mut can_follow = |b: &u8| {
            let taken = state.advance(&[*b]);
            state.rollback(&here);
            taken
        };
        let bytes: Vec<u8> = (0..=255).filter(&mut can_follow).collect();
        if state.can_end() && (rng.one_in(2) || text.len() > 20 || bytes.is_empty()) {
            return Some(text);
        }
        let ending: Vec<u8> = bytes.iter().filter(|b| b"\"}]".contains(b)).copied().collect();
        let next = if ending.is_empty() || rng.one_in(6) { *rng.pick(&bytes) } else { *rng.pick(&ending) };
        assert!(state.advance(&[next]));
        text.push(next);
    }
    None
}

/// Any token that can come, and rather one that goes on with the answer than one that makes it long.
fn next(rng: &mut Rng, mask: &[u64]) -> u32 {
    let marks: Vec<u32> = MARKS.into_iter().filter(|t| mask_has(mask, *t)).collect();
    if !marks.is_empty() && rng.one_in(3) {
        return *rng.pick(&marks);
    }
    let all: Vec<u32> = mask_tokens(mask).collect();
    let ends = |text: &[u8]| matches!(text.last(), Some(b'"' | b'}' | b']')) || text.windows(2).any(|w| w == b"</");
    let ending: Vec<u32> = all.iter().filter(|t| ends(index().bytes(**t))).copied().collect();
    let anything = ending.is_empty() || rng.one_in(4);
    *rng.pick(if anything { &all } else { &ending })
}

/// Places on the way of random answers to random requests.
fn places(rng: &mut Rng, answers: usize, mut visit: impl FnMut(&mut Rng, &Request, AnswerStart, &mut AnswerSession, &[u32])) -> usize {
    let mut ended = 0;
    let mut mask = vec![0; index().words()];
    for _ in 0..answers * setting("GRAMMAR_FUZZ", 1) {
        let request = Request::any(rng);
        let start = request.start(rng);
        let mut answer = request.rules.begin(start).unwrap();
        let mut so_far = vec![];
        while !answer.is_ended() && so_far.len() < 90 {
            visit(rng, &request, start, &mut answer, &so_far);
            answer.mask(&mut mask);
            // The words between the parts are long.
            let mut certain = [0];
            let is_certain = answer.fast_forward(&mut certain, 0) > 0 && !rng.one_in(4);
            let token = if is_certain { certain[0] } else { next(rng, &mask) };
            assert!(answer.commit(&[token]), "{} after {}", show(&[token]), show(&so_far));
            so_far.push(token);
        }
        if answer.is_ended() {
            assert!(request.is_right(start, &so_far), "{} for {request:?}", show(&so_far));
            ended += 1;
        }
    }
    ended
}

#[test]
fn an_answer_is_right_if_every_part_of_it_is() {
    let mut rng = seed(61);
    let (mut right, mut wrong, mut unread) = (0, 0, 0);
    for _ in 0..2000 * setting("GRAMMAR_FUZZ", 1) {
        let request = Request::any(&mut rng);
        let start = request.start(&mut rng);
        let composed = request.compose(&mut rng, start);
        assert!(request.is_right(start, &composed), "{} for {request:?}", show(&composed));
        for changes in [0, 1, 1, 1, 1, 2, 3] {
            let mut tokens = composed.clone();
            for _ in 0..changes {
                let (at, to) = (rng.below(tokens.len()), rng.below(tokens.len()));
                match rng.below(5) {
                    0 if tokens.len() > 1 => drop(tokens.remove(at)),
                    1 => tokens.insert(at, *rng.pick(&MARKS)),
                    2 => tokens.insert(at, rng.below(index().tokens() + 1) as u32),
                    3 => tokens.swap(at, to),
                    _ => tokens.insert(to, tokens[at]),
                }
            }
            let mut answer = request.rules.begin(start).unwrap();
            let taken = tokens.iter().take_while(|t| answer.commit(&[**t])).count();
            let is_right = request.is_right(start, &tokens);
            assert_eq!(taken == tokens.len() && answer.is_ended(), is_right, "{} ({taken} taken) for {start:?} of {request:?}", show(&tokens));
            // All at once or one by one is the same.
            let mut at_once = request.rules.begin(start).unwrap();
            assert_eq!(at_once.check_chain(&tokens), taken);
            assert_eq!(at_once.commit(&tokens), taken == tokens.len());
            *(if is_right { &mut right } else { &mut wrong }) += 1;
            unread += (is_right && tokens.iter().filter(|t| **t == CALL).count() > request.calls) as usize;
        }
    }
    println!("{right} answers were right and {wrong} wrong; {unread} had a call too many that nobody reads");
    assert!(right > 4000 && wrong > 6000 && unread > 15, "{right} {wrong} {unread}");
}

#[test]
fn a_mask_has_the_tokens_that_can_come_and_no_other() {
    let mut rng = seed(62);
    let mut mask = vec![0; index().words()];
    let mut seen = 0;
    let ended = places(&mut rng, 400, |rng, request, _, answer, so_far| {
        let allowed = answer.mask(&mut mask);
        let of = || format!("after {} for {request:?}", show(so_far));
        assert!(!allowed.is_dead_end(), "{}", of());
        assert_eq!(allowed.tokens, mask_tokens(&mask).count(), "{}", of());
        assert_eq!(allowed.end, mask_has(&mask, END), "{}", of());
        assert!(mask_tokens(&mask).all(|t| (t as usize) < index().tokens()), "{}", of());
        // All of the tokens now and then, and otherwise the marks, some that are in the mask and some
        // others.
        let mut tokens = if rng.one_in(20) { (0..index().tokens() as u32 + 2).collect() } else { MARKS.to_vec() };
        let can: Vec<u32> = mask_tokens(&mask).collect();
        (0..20).for_each(|_| tokens.extend([*rng.pick(&can), rng.below(index().tokens()) as u32]));
        for token in tokens {
            let is_in = (token as usize) < index().tokens() && mask_has(&mask, token);
            assert_eq!(answer.fork().commit(&[token]), is_in, "{} {}", show(&[token]), of());
        }
        seen += 1;
    });
    println!("{seen} places, {ended} answers came to an end");
    assert!(seen > 5000 && ended > 300, "{seen} places, {ended} answers came to an end");
}

#[test]
fn the_rows_of_a_window_are_what_a_decoder_sees_that_goes_there() {
    let mut rng = seed(63);
    let words = index().words();
    let mut step = StepMasks::new(index(), 2, 6);
    let (mut there, mut not_there) = (0, 0);
    places(&mut rng, 300, |rng, request, _, answer, so_far| {
        // Drafts of which most can come.
        let mut here = answer.fork();
        let mut mask = vec![0; words];
        let drafts: Vec<u32> = (0..rng.below(6))
            .map(|_| {
                let allowed = here.mask(&mut mask);
                let token = if rng.one_in(8) || allowed.is_dead_end() { rng.below(index().tokens()) as u32 } else { next(rng, &mask) };
                let _ = here.commit(&[token]);
                token
            })
            .collect();
        // One after the other.
        let mut rows = vec![];
        let mut here = Some(answer.fork());
        for row in 0..=drafts.len() {
            if row > 0 {
                here = here.and_then(|mut here| here.commit(&[drafts[row - 1]]).then_some(here));
            }
            let mut mask = vec![0; words];
            rows.push(here.as_mut().map(|here| (here.mask(&mut mask), mask, here.is_ended())));
        }
        let of = || format!("{} after {} for {request:?}", show(&drafts), show(so_far));

        let mut masks = vec![u64::MAX; (drafts.len() + 1) * words];
        let n = answer.mask_chain(&drafts, &mut masks);
        assert_eq!(n + 1, rows.iter().take_while(|r| r.is_some()).count(), "{}", of());
        assert_eq!(answer.check_chain(&drafts), n, "{}", of());
        // The same made ahead, or late.
        let stream = rng.below(2);
        let budget = *rng.pick(&[Duration::ZERO, Duration::from_secs(3600)]);
        step.prepare([StepWindow { stream, session: answer, drafts: &drafts }], budget);
        let late = step.late();
        for (row, expected) in rows.iter().enumerate() {
            let mask = &masks[row * words..][..words];
            assert_eq!(mask, expected.as_ref().map_or(&vec![0; words], |(_, mask, _)| mask), "row {row}, {}", of());
            let expected = expected.as_ref().filter(|(.., is_ended)| !is_ended).map(|(allowed, mask, _)| (&mask[..], *allowed));
            assert_eq!(step.row(stream, answer, &drafts[..row]), expected, "row {row}, {}", of());
            let mut mask = vec![7; words];
            let allowed = answer.mask_after(&drafts[..row], &mut mask);
            assert_eq!(allowed.map(|a| (&mask[..], a)), expected, "row {row}, {}", of());
            assert!(expected.is_some() || mask == vec![7; words], "a mask of no row is left as it was");
            *(if expected.is_some() { &mut there } else { &mut not_there }) += 1;
        }
        assert_eq!(step.late() - late, if budget.is_zero() { rows.len() as u64 } else { 0 });
    });
    println!("{there} rows with a mask, {not_there} without");
    assert!(there > 12_000 && not_there > 2000, "{there} rows with a mask, {not_there} without");
}

#[test]
fn drafts_are_written_where_only_one_text_can_come() {
    let mut rng = seed(64);
    let words = index().words();
    let (mut certain, mut control, mut stops) = (0, 0, 0);
    places(&mut rng, 500, |rng, request, _, answer, so_far| {
        let mut mask = vec![0; words];
        answer.mask(&mut mask);
        // Behind the tokens that are there, or behind a draft.
        let mut drafts = [u32::MAX; 12];
        let len = rng.below(2);
        drafts[0] = if len > 0 { next(rng, &mask) } else { drafts[0] };
        let n = answer.fast_forward(&mut drafts, len);
        let of = || format!("{} drafts for {} after {} for {request:?}", n, show(&drafts[..n]), show(so_far));
        assert!(drafts[n..].iter().all(|t| *t == u32::MAX) && n >= len, "{}", of());
        let mut here = answer.fork();
        assert!(here.commit(&drafts[..len]));
        for i in len..=n {
            here.mask(&mut mask);
            let can: Vec<u32> = mask_tokens(&mask).collect();
            // What the drafts say from here on, up to the next mark.
            let is_text = |t: &&u32| !index().bytes(**t).is_empty();
            let rest = text(&drafts[i..n].iter().take_while(is_text).copied().collect::<Vec<_>>());
            if i == n {
                // The end of the room or of the answer, or a choice: two texts, or a text and a mark.
                let agree = |a: &[u8], b: &[u8]| !a.is_empty() && !b.is_empty() && (a.starts_with(b) || b.starts_with(a));
                let choice = can.iter().any(|t| !agree(index().bytes(can[0]), index().bytes(*t)) && *t != can[0]);
                assert!(n == drafts.len() || here.is_ended() || choice, "{}", of());
                stops += (n < drafts.len()) as usize;
            } else if rest.is_empty() {
                assert_eq!(can, [drafts[i]], "{}", of());
                control += 1;
            } else {
                // Every token that can come says the same, as far as it goes.
                let says_so = |t: &u32| rest.starts_with(index().bytes(*t)) || index().bytes(*t).starts_with(&rest);
                assert!(can.contains(&drafts[i]) && can.iter().all(|t| is_text(&t) && says_so(t)), "{} at {i}", of());
                certain += 1;
            }
            assert!(i == n || here.commit(&[drafts[i]]));
        }
    });
    println!("{certain} drafts of text and {control} of marks were certain, {stops} times there was a choice");
    assert!(certain > 5000 && control > 900 && stops > 6000, "{certain} {control} {stops}");
}

const PLACE: &str = r#"{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}"#;

fn of(schema: &str) -> Option<Json> {
    let grammar = Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap());
    Some(Json { schema: schema.into(), grammar, texts: vec![] })
}

fn held(schema: &str) -> Text {
    Text::Json(of(schema).unwrap())
}

fn in_tags(schema: &str, format: Format) -> Option<Json> {
    let grammar = Grammar::tagged_arguments(schema, &GrammarOptions::canonical(), format.form().unwrap().tags);
    Some(Json { schema: schema.into(), grammar: Arc::new(grammar.unwrap()), texts: vec![] })
}

/// Checks that a request lets the answers in `right` through, and each of those in `wrong` to the end
/// of its first part and no further.
#[track_caller]
fn check(request: &Request, start: AnswerStart, right: &[&str], wrong: &[(&str, &str)]) {
    for answer in right {
        let tokens = encode(answer);
        let mut session = request.rules.begin(start).unwrap();
        assert_eq!((session.check_chain(&tokens), tokens.len()), (tokens.len(), tokens.len()), "{answer}");
        assert!(session.commit(&tokens) && session.is_ended() && request.is_right(start, &tokens), "{answer}");
    }
    for (good, bad) in wrong {
        let tokens = [encode(good), encode(bad)].concat();
        assert_eq!(request.rules.begin(start).unwrap().check_chain(&tokens), encode(good).len(), "{good} and then {bad}");
    }
}

#[test]
fn an_answer_under_a_format_is_json_or_a_call() {
    let request = Request::new(Format::Mistral, held(PLACE), vec![("get_weather", of(PLACE)), ("get", None)], 1);
    check(
        &request,
        AnswerStart::Text,
        &[
            r#"{"city": "Oslo"}[END]"#,
            r#"[THINK]Which one? {"city": "Rome"} or[OTHER][THINK] Oslo.[/THINK]{"city": "Oslo"}[END]"#,
            r#"[THINK][/THINK]{"city": ""}[END]"#,
            r#"[CALL]get_weather[ARGS]{"city": "Oslo"}[END]"#,
            r#"[THINK]Let me see.[/THINK][CALL]get[ARGS]no JSON[END]"#,
            // Models forget to close their reasoning, and a call ends it as well.
            r#"[THINK]Let me see.[CALL]get[ARGS][END]"#,
        ],
        &[
            ("", "Oslo"),
            ("", "[END]"),
            ("", "[/THINK]"),
            ("", "[ARGS]"),
            ("", "[OTHER]"),
            (r#"{"city": "Oslo"#, "[END]"),
            (r#"{"city": "Oslo"#, "[THINK]"),
            (r#"{"city": "Oslo"#, "[CALL]"),
            (r#"{"city": "Oslo"}"#, "[CALL]"),
            (r#"{"city": "Oslo"}"#, "."),
            (r#"{"city": "Oslo"}[END]"#, "[END]"),
            ("[THINK]It is Oslo.", "[END]"),
            ("[THINK]It is Oslo.[/THINK]", "[END]"),
            ("[THINK]It is Oslo.[/THINK]", "It"),
            ("[THINK]It is Oslo.[/THINK]", "[THINK]"),
            ("[CALL]", "set"),
            ("[CALL]", "[ARGS]"),
            ("[CALL]", "[END]"),
            ("[CALL]get_", "[ARGS]"),
            ("[CALL]get_weather", "{"),
            ("[CALL]get_weather[ARGS]", "[END]"),
            (r#"[CALL]get_weather[ARGS]{""#, "place"),
            (r#"[CALL]get_weather[ARGS]{"city": "Oslo"}"#, "[CALL]"),
        ],
    );
    // What the prompt has already written.
    check(
        &request,
        AnswerStart::Reasoning,
        &[r#"Oslo.[/THINK]{"city": "Oslo"}[END]"#, "Hm.[CALL]get[ARGS]{}[END]"],
        &[("Oslo.", "[END]"), ("[/THINK]", "[THINK]")],
    );
    check(&request, AnswerStart::Name, &["get[ARGS]{}[END]"], &[("", "{"), ("", "[CALL]"), ("", "[THINK]")]);
    let (weather, get) = (AnswerStart::Arguments("get_weather"), AnswerStart::Arguments("get"));
    check(&request, weather, &[r#"{"city": "Oslo"}[END]"#], &[("", "[THINK]"), ("", "[END]"), (r#"{"city": "Oslo"}"#, "[CALL]")]);
    check(&request, get, &["[THINK]{}[END]", "[END]", "[CALL]get[ARGS]and what nobody reads[CALL][END]"], &[]);
}

/// Calls of the tools below, as Qwen4 writes them.
const WEATHER: &str = "\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n";
const GET: &str = "\n<function=get>\n<parameter=anything>\n{\"at all\n</parameter>\n</function>\n";

#[test]
fn qwen4_writes_its_calls_between_marks_and_tags() {
    let tools = || vec![("get_weather", in_tags(PLACE, Format::Qwen4)), ("get", None)];
    let request = Request::new(Format::Qwen4, held(PLACE), tools(), 2);
    let text = |text: &str| text.replace("WEATHER", WEATHER).replace("GET", GET);
    let check = |request: &Request, start: AnswerStart, right: &[&str], wrong: &[(&str, &str)]| {
        let right: Vec<String> = right.iter().map(|t| text(t)).collect();
        let wrong: Vec<(String, String)> = wrong.iter().map(|(a, b)| (text(a), text(b))).collect();
        let wrong: Vec<(&str, &str)> = wrong.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        check(request, start, &right.iter().map(String::as_str).collect::<Vec<_>>(), &wrong);
    };
    // The prompt ends with the mark before reasoning.
    check(
        &request,
        AnswerStart::Reasoning,
        &[
            r#"Which one? {"city": "Rome"} or[OTHER][THINK] Oslo.[/THINK]{"city": "Oslo"}[END]"#,
            "[/THINK][CALL]WEATHER[/CALL][END]",
            "Let me see.[/THINK][CALL]GET[/CALL][CALL]WEATHER[/CALL][END]",
            // A call ends the reasoning as well.
            "Let me see.[CALL]GET[/CALL][END]",
        ],
        &[
            ("It is Oslo.", "[END]"),
            ("[/THINK]", "[END]"),
            ("[/THINK]", "[THINK]"),
            ("[/THINK]", "\n\n"),
            ("[/THINK]", "[/CALL]"),
            (r#"[/THINK]{"city": "Oslo"}"#, "[CALL]"),
            ("[/THINK][CALL]", "[END]"),
            ("[/THINK][CALL]", "<function"),
            ("[/THINK][CALL]\n<function=get_", "time>"),
            ("[/THINK][CALL]\n<function=get_weather>\n", "</function>\n"),
            ("[/THINK][CALL]\n<function=get_weather>\n<parameter=", "place"),
            ("[/THINK][CALL]\n<function=get>\n<parameter=a>\n1\n</parameter>\n<parameter=a", ">"),
            // One call is one, also where its arguments may be anything.
            ("[/THINK][CALL]GET", "<function=get_weather>\n"),
            ("[/THINK][CALL]GET", "[END]"),
            ("[/THINK][CALL]GET[/CALL]", "\n"),
            ("[/THINK][CALL]GET[/CALL]", "[THINK]"),
            ("[/THINK][CALL]GET[/CALL][CALL]WEATHER[/CALL]", "[CALL]"),
        ],
    );
    check(&request, AnswerStart::Text, &[r#"{"city": "Oslo"}[END]"#, r#"[THINK]Oslo.[/THINK]{"city": "Oslo"}[END]"#], &[("", "Oslo"), ("", "[END]")]);
    // The prompt has the line end after the mark, too.
    check(&request, AnswerStart::Name, &[&text("[CALL]GET[/CALL][END]")["[CALL]\n".len()..]], &[("", "\n"), ("<function=", "set")]);
    let city = "<parameter=city>\nOslo\n</parameter>\n";
    let called = format!("{city}</function>\n[/CALL]");
    check(
        &request,
        AnswerStart::Arguments("get_weather"),
        &[&format!("{called}[END]"), &format!("{called}[CALL]GET[/CALL][END]")],
        &[("", "</"), (city, "<parameter")],
    );

    // Without a format any text may come, and reasoning again, but behind a call only another one.
    let free = Request::new(Format::Qwen4, Text::Any, tools(), 2);
    check(
        &free,
        AnswerStart::Reasoning,
        &["[END]", "Hm.[/THINK]So:[THINK]b[/THINK][/CALL]\n[CALL]WEATHER[/CALL][END]", "[CALL]GET[/CALL][CALL]GET[/CALL][END]"],
        &[
            ("[/THINK]So:[CALL]", "[END]"),
            ("[CALL]GET[/CALL]", "So"),
            ("[CALL]GET[/CALL][CALL]GET[/CALL]", "[CALL]"),
            ("[CALL]\n<function=get_weather>\n", "Oslo"),
        ],
    );
    // Whoever reads this one stops at a call.
    let none = Request::new(Format::Qwen4, Text::Any, tools(), 0);
    check(&none, AnswerStart::Reasoning, &["Hm.[/THINK][CALL]WEATHER[/CALL][CALL]Oslo[END]"], &[]);
    // And where there has to be a call, there is no text.
    let must = Request::new(Format::Qwen4, Text::None, tools(), 1);
    check(
        &must,
        AnswerStart::Reasoning,
        &["Hm.[/THINK][CALL]WEATHER[/CALL][END]", "[CALL]GET[/CALL][END]"],
        &[("Hm.", "[END]"), ("[/THINK]", "[END]"), ("[/THINK]", "So"), ("[/THINK]", "[THINK]")],
    );
    check(&must, AnswerStart::Text, &["[THINK][/THINK][CALL]GET[/CALL][END]", "[CALL]GET[/CALL][END]"], &[("", "[END]"), ("", "So")]);
}

#[test]
fn muse_writes_an_answer_as_messages() {
    let weather = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    let get = "<atem:function_calls>\n<atem:invoke name=\"get\">\n<atem:parameter name=\"any\">{\n</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    let text = |text: &str| {
        let text = text.replace("WEATHER", &format!(" to=get_weather[MESSAGE]{weather}")).replace("GET", &format!(" to=get[MESSAGE]{get}"));
        text.replace("NEXT", "[OVER][START]assistant")
    };
    let check = |request: &Request, start: AnswerStart, right: &[&str], wrong: &[(&str, &str)]| {
        let right: Vec<String> = right.iter().map(|t| text(t)).collect();
        let wrong: Vec<(String, String)> = wrong.iter().map(|(a, b)| (text(a), text(b))).collect();
        let wrong: Vec<(&str, &str)> = wrong.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        check(request, start, &right.iter().map(String::as_str).collect::<Vec<_>>(), &wrong);
    };
    let tools = || vec![("get_weather", in_tags(PLACE, Format::Muse)), ("get", None)];
    let request = Request::new(Format::Muse, held(PLACE), tools(), 2);
    check(
        &request,
        AnswerStart::Text,
        &[
            r#" to=user[MESSAGE]{"city": "Oslo"}[END]"#,
            r#" to=self[MESSAGE]Rome or[OTHER][MESSAGE] Oslo?NEXT to=user[MESSAGE]{"city": "Oslo"}[END]"#,
            " to=self[MESSAGE]Hm.NEXTWEATHER[END]",
            "GETNEXTWEATHER[END]",
            // The end of a message is not the end of the turn, and the turn may end behind it all the same.
            "GET[OVER][END]",
        ],
        &[
            ("", "[END]"),
            ("", "[MESSAGE]"),
            ("", "assistant"),
            (" to=", "commentary"),
            (" to=se", "t"),
            (" to=user", "_info"),
            (" to=user", " "),
            (" to=user[MESSAGE]", "Oslo"),
            (r#" to=user[MESSAGE]{"city": "Oslo"}"#, "[OVER]"),
            (r#" to=user[MESSAGE]{"city": "Oslo"}"#, "[START]"),
            (" to=self[MESSAGE]Oslo.", "[END]"),
            (" to=self[MESSAGE]Oslo.[OVER]", "[END]"),
            (" to=self[MESSAGE]Oslo.[OVER]", "Oslo"),
            (" to=self[MESSAGE]Oslo.[OVER][START]", "user"),
            (" to=self[MESSAGE]Oslo.NEXT to=", "self"),
            (" to=get_weather[MESSAGE]", "Oslo"),
            (" to=get_weather[MESSAGE]<atem:function_calls>\n<atem:invoke name=\"get", "\""),
            ("GET", "\n"),
            ("GET", "[START]"),
            ("GETNEXT to=", "user"),
            ("GETNEXT to=", "self"),
            ("GETNEXTWEATHER", "[OVER]"),
        ],
    );
    check(&request, AnswerStart::Reasoning, &["Hm.NEXTGET[END]", r#"[START]assistant to=user[MESSAGE]{"city": ""}[END]"#], &[("Hm.", "[END]")]);
    let rest = "<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    check(&request, AnswerStart::Arguments("get_weather"), &[&format!("{rest}[END]"), &format!("{rest}NEXTGET[END]")], &[("", "</"), (rest, "[START]")]);

    // Without a format the model says what it likes to whom it likes, as long as that is somebody.
    let free = Request::new(Format::Muse, Text::Any, tools(), 1);
    check(
        &free,
        AnswerStart::Text,
        &[
            " to=user[MESSAGE]Oslo[END]",
            " to=commentary[MESSAGE]I look.[START]assistant to=self[MESSAGE]Hm.[END]",
            " to=self[MESSAGE]Hm.NEXT to=self[MESSAGE]Hm.NEXTWEATHERNEXT to=user[MESSAGE]I looked.[OVER][END]",
        ],
        &[("", "[END]"), (" to=", "nobody"), ("WEATHERNEXT to=", "get"), (" to=user[MESSAGE]Oslo[OVER]", "Oslo")],
    );
    let must = Request::new(Format::Muse, Text::None, tools(), 1);
    check(
        &must,
        AnswerStart::Text,
        &["WEATHER[END]", " to=self[MESSAGE]Hm.NEXTGET[END]"],
        &[(" to=", "user"), (" to=", "commentary"), (" to=self[MESSAGE]Hm.", "[END]"), ("WEATHER", "[OVER]")],
    );
}

#[test]
fn a_tool_that_a_call_cannot_name_is_refused() {
    let refused = |format: Format, name: &str| AnswerRules::new(index(), format.marks()).tool(name, None).err().map(|e| e.to_string());
    let common = ["get", "a.b/c-d_e", "ü", "get weather", "a\"b'&<c", "self-help", "users", "un to=user"];
    for format in FORMATS {
        for name in common {
            assert_eq!(refused(format, name), None, "{name}");
        }
        for name in ["", " get", "get ", "\n"] {
            // The name is in no schema, so the refusal points into none.
            assert_eq!(refused(format, name), Some(format!("{name:?} cannot be written in a call of this model")));
            assert_eq!(AnswerRules::new(index(), format.marks()).tool(name, None).err().map(|e| e.pointer), Some(String::new()));
        }
    }
    // What is special in the one format need not be in the other.
    assert!(refused(Format::Qwen4, "a>b").is_some() && refused(Format::Muse, "a>b").is_none());
    assert!(refused(Format::Muse, "an <image>").is_some() && refused(Format::Mistral, "an <image>").is_none());
    for name in ["self", "user", "commentary", "user data", "a<|b", "a\nb"] {
        assert!(refused(Format::Muse, name).is_some() && refused(Format::Qwen4, name).is_none(), "{name}");
    }
}

#[test]
fn an_answer_of_any_text_is_held_where_it_calls_a_strict_tool() {
    let request = Request::new(Format::Mistral, Text::Any, vec![("get_weather", of(PLACE)), ("get", None)], 2);
    check(
        &request,
        AnswerStart::Text,
        &[
            "[END]",
            "It is {Oslo[/THINK].[OTHER][ARGS][END]",
            "[THINK]Oslo.[/THINK]It is Oslo.[THINK]Is it?[END]",
            r#"I will look.[CALL]get_weather[ARGS]{"city": "Oslo"}[END]"#,
            r#"[CALL]get_weather[ARGS]{"city": "Oslo"}[CALL]get[ARGS]Oslo[END]"#,
            // Behind the calls that are read.
            r#"[CALL]get_weather[ARGS]{"city": "Oslo"}[CALL]get[ARGS]Oslo[CALL]put[THINK]anything[END]"#,
        ],
        &[
            ("[CALL]", "put"),
            ("I will look.[CALL]get_weather[ARGS]", "Oslo"),
            (r#"[CALL]get[ARGS]Oslo[CALL]get_weather[ARGS]{"city": "Oslo"}"#, "[CALL]"),
            (r#"[CALL]get_weather[ARGS]{"city": "Oslo"}"#, "[THINK]"),
        ],
    );
    // With neither tools nor a format there is nothing to hold.
    let request = Request::new(Format::Mistral, Text::Any, vec![], usize::MAX);
    check(&request, AnswerStart::Text, &["[END]", "[CALL]anything[ARGS]{[CALL][THINK][END]"], &[("[END]", "[END]")]);
}

#[test]
fn a_call_names_one_of_the_tools() {
    let names = ["get", "get_weather", "get_weather_v2", "set", "s", "now", "élan"];
    let request = Request::new(Format::Mistral, Text::Any, names.iter().map(|name| (*name, None)).collect(), 1);
    let mut mask = vec![0; index().words()];
    let mut seen = 0;
    for name in names.map(str::as_bytes) {
        // However the beginning is cut into tokens.
        for len in 0..=name.len() {
            let mut answer = request.rules.begin(AnswerStart::Name).unwrap();
            assert!(answer.commit(&tokens(&mut Rng(len as u64), &name[..len])));
            let allowed = answer.mask(&mut mask);
            let goes_on = |t: &u32| {
                let token = index().bytes(*t);
                let longer = [&name[..len], token].concat();
                if *t == ARGS {
                    names.iter().any(|n| n.as_bytes() == longer)
                } else {
                    !token.is_empty() && names.iter().any(|n| n.as_bytes().starts_with(&longer))
                }
            };
            let expected: Vec<u32> = (0..index().tokens() as u32).filter(goes_on).collect();
            assert_eq!(mask_tokens(&mask).collect::<Vec<_>>(), expected, "after {}", name[..len].escape_ascii());
            assert_eq!(allowed, Allowed { tokens: expected.len(), end: false });
            seen += expected.len();
        }
    }
    assert!(seen > 60, "{seen} tokens");
}

#[test]
fn tokens_with_the_same_bytes_are_as_good_as_each_other() {
    // As many tokens as a word has bits, and no unused bits at the end.
    let words = ["", "", "", "g", "e", "t", "ge", "ge", "get", "get", "geta", " get", "", "et", "e"];
    let vocab: Vec<Vec<u8>> = (0..64).map(|i| words.get(i).map_or(vec![], |w| w.as_bytes().to_vec())).collect();
    let small = Arc::new(VocabMaskIndex::new(&vocab));
    let marks = Marks { ends: vec![0], layout: Layout::Mistral { think: None, call: Some((1, 2)) } };
    let rules = Arc::new(AnswerRules::new(&small, marks).tool("get", None).unwrap());
    let mut mask = [0];
    let mut answer = rules.begin(AnswerStart::Text).unwrap();
    assert_eq!((answer.mask(&mut mask), mask[0]), (Allowed { tokens: 64, end: true }, u64::MAX));
    for (before, can) in [(&[1][..], &[3, 6, 7, 8, 9][..]), (&[1, 3], &[4, 13, 14]), (&[1, 7], &[5]), (&[1, 9], &[2])] {
        let mut answer = answer.fork();
        assert!(answer.commit(before));
        answer.mask(&mut mask);
        assert!(mask_tokens(&mask).eq(can.iter().copied()), "{:?} after {before:?}", mask_tokens(&mask).collect::<Vec<_>>());
    }
}

#[test]
fn nothing_is_certain_where_an_answer_cannot_go_on() {
    // An object that needs more room for its first member than there is.
    let list = |n: usize, of: &dyn Fn(usize) -> String| (0..n).map(of).collect::<Vec<_>>().join(", ");
    let inner = |i: usize| list(30, &|j| format!(r#"{{"type": "object", "properties": {{"p{i}": {{"const": {j}}}}}}}"#));
    let any = |i: usize| format!(r##"{{"anyOf": [{}, {{"$ref": "#/$defs/large"}}]}}"##, inner(i));
    let outer = |i: usize| format!(r#"{{"type": "object", "properties": {{"v": {}, "t": {{"const": {i}}}}}, "required": ["t"]}}"#, any(i));
    let large = list(3200, &|i| format!(r#""n{i}": {{}}"#));
    let schema = format!(r#"{{"anyOf": [{}], "$defs": {{"large": {{"type": "object", "properties": {{{large}}}}}}}}}"#, list(30, &outer));
    let json = of(&schema).unwrap();
    assert!(!json.grammar.is_free_of_dead_ends());
    let request = Request::new(Format::Mistral, Text::Json(json), vec![], 0);
    let mut answer = request.rules.begin(AnswerStart::Text).unwrap();
    assert!(answer.commit(&encode(r#"{"v": "#)));
    assert!(answer.mask(&mut vec![0; index().words()]).is_dead_end());
    assert_eq!(answer.fast_forward(&mut [0; 4], 0), 0);
}

#[test]
fn a_call_is_certain_as_soon_as_the_tool_is() {
    let now = of(r#"{"properties": {}, "additionalProperties": false, "type": "object"}"#);
    let request = |tools, calls| Request::new(Format::Mistral, held(PLACE), tools, calls);
    let certain = |request: &Request, before: &str| {
        let mut answer = request.rules.begin(AnswerStart::Text).unwrap();
        assert!(answer.commit(&encode(before)), "{before}");
        let mut drafts = [0; 40];
        let n = answer.fast_forward(&mut drafts, 0);
        assert!(answer.fork().commit(&drafts[..n]));
        show(&drafts[..n]).replace('|', "").replace("\\\"", "\"")
    };
    let one = request(vec![("get_weather", of(PLACE))], 1);
    assert_eq!(certain(&one, ""), "", "it may think or call");
    assert_eq!(certain(&one, "[CALL]"), r#"get_weather[ARGS]{"city": ""#);
    assert_eq!(certain(&one, r#"[CALL]get_weather[ARGS]{"city": "Oslo""#), "}[END]");
    assert_eq!(certain(&one, "[THINK]"), "");

    let two = request(vec![("get_weather", of(PLACE)), ("get_time", now.clone()), ("get", None)], 2);
    assert_eq!(certain(&two, "[CALL]"), "get", "and then a choice of three");
    assert_eq!(certain(&two, "[CALL]get"), "");
    assert_eq!(certain(&two, "[CALL]get_"), "");
    assert_eq!(certain(&two, "[CALL]get_t"), "ime[ARGS]{}", "and then another call or the end");
    assert_eq!(certain(&two, "[CALL]get_time[ARGS]{}[CALL]get_t"), "ime[ARGS]{}[END]");
    assert_eq!(certain(&two, "[CALL]get[ARGS]"), "", "any arguments");

    // Without tools the JSON is all there is, as soon as there is no more reasoning.
    let none = request(vec![], 1);
    assert_eq!(certain(&none, ""), "");
    assert_eq!(certain(&none, "[THINK][/THINK]"), r#"{"city": ""#);
    let rules = Arc::new(AnswerRules::new(index(), marks_with(None, None)).text(now.unwrap().grammar));
    let mut drafts = [0; 4];
    assert_eq!(rules.begin(AnswerStart::Text).unwrap().fast_forward(&mut drafts, 0), 2);
    assert_eq!(show(&drafts[..2]), "{}|[END]");
    // Of two ways to end the first is as good as certain. Between an end and something else there is a choice.
    let rules = AnswerRules::new(index(), Marks { ends: vec![OTHER, END], ..marks() }).text(of(r#"{"const": 1}"#).unwrap().grammar);
    let mut answer = Arc::new(rules).begin(AnswerStart::Reasoning).unwrap();
    assert!(answer.commit(&[THOUGHT]));
    assert_eq!((answer.fast_forward(&mut drafts, 0), show(&drafts[1..2]).as_str()), (2, "[OTHER]"));
    assert!(answer.commit(&drafts[..1]) && answer.fork().commit(&[END]) && answer.commit(&[OTHER]));
}

#[test]
fn an_answer_goes_on_with_what_the_prompt_has_of_it() {
    let request = Request::new(Format::Mistral, held(PLACE), vec![("get", None)], 1);
    let begin = |start| request.rules.begin(start).unwrap();
    let mut mask = vec![0; index().words()];

    let mut answer = begin(AnswerStart::Text);
    assert!(!answer.resume("Oslo") && !answer.resume(r#"{"city":"#.replace(':', "!").as_str()));
    answer.mask(&mut mask);
    assert!(mask_has(&mask, THINK) && mask_has(&mask, CALL), "it has not begun");
    assert!(answer.resume("") && answer.fork().commit(&[THINK]));

    // It has begun: neither reasoning nor a call can come any more.
    assert!(answer.resume(r#"{"city": "Os"#));
    assert!(!answer.fork().commit(&[THINK]) && !answer.fork().commit(&[CALL]));
    assert!(answer.commit(&encode(r#"lo"}[END]"#)) && answer.is_ended());
    let mut answer = begin(AnswerStart::Text);
    assert!(answer.resume(r#"{"city": "Oslo"}"#));
    assert_eq!(answer.mask(&mut mask), Allowed { tokens: 1, end: true });

    // What was made ahead is of another place.
    let mut answer = begin(AnswerStart::Text);
    let mut step = StepMasks::new(index(), 1, 1);
    assert!(step.prepare([StepWindow { stream: 0, session: &mut answer, drafts: &[] }], Duration::from_secs(3600)));
    assert!(answer.resume(r#"{"city": ""#));
    let (row, _) = step.row(0, &mut answer, &[]).unwrap();
    assert!(!mask_has(row, THINK));

    // The same after a commit, and for a fork, which may stay where the session was.
    for tokens in [&[THINK][..], &[OTHER, THOUGHT], &encode(r#"{"city": "a"#), &encode("b")] {
        let mut answer = begin(AnswerStart::Text);
        assert!(tokens[0] != OTHER || answer.commit(&[THINK]));
        assert!(index().bytes(tokens[0]) != b"b" || answer.resume(r#"{"city": "a"#));
        assert!(step.prepare([StepWindow { stream: 0, session: &mut answer, drafts: &[] }], Duration::from_secs(3600)));
        let mut fork = answer.fork();
        assert!(fork.commit(tokens));
        let late = step.late();
        assert!(step.row(0, &mut answer, &[]).is_some() && step.late() == late, "nothing has happened to it");
        fork.mask(&mut mask);
        let (row, _) = step.row(0, &mut fork, &[]).unwrap();
        assert!(row == mask && step.late() == late + 1, "after {}", show(tokens));
        assert!(step.prepare([StepWindow { stream: 0, session: &mut answer, drafts: &[] }], Duration::from_secs(3600)));
        assert!(answer.commit(tokens));
        let (row, _) = step.row(0, &mut answer, &[]).unwrap();
        assert!(row == mask && step.late() == late + 2, "after {}", show(tokens));
    }

    // Any text goes on with any text, reasoning too, and the beginning of a text is none of a call.
    let free = Request::new(Format::Mistral, Text::Any, vec![("get", None)], 1);
    assert!(free.rules.begin(AnswerStart::Text).unwrap().resume("Oslo is"));
    let mut answer = begin(AnswerStart::Reasoning);
    assert!(answer.resume("Oslo is") && answer.commit(&encode(r#"cold.[/THINK]{"city": "Oslo"}[END]"#)) && answer.is_ended());
    for start in [AnswerStart::Name, AnswerStart::Arguments("get")] {
        assert!(!begin(start).resume("Oslo") && begin(start).resume(""));
    }
}

#[test]
fn a_session_can_be_written_to_a_log() {
    // As part of a request, say: with the way it has come, and without the vocabulary.
    let request = Request::new(Format::Mistral, held(PLACE), vec![("get", of(PLACE))], 1);
    let mut answer = request.rules.begin(AnswerStart::Text).unwrap();
    assert!(answer.commit(&encode(r#"{"city": "Os"#)));
    let written = format!("{answer:?}");
    assert!(written.contains(&format!("VocabMaskIndex {{ tokens: {}, .. }}", index().tokens())), "{written}");
    assert!(written.len() < 10_000, "{} bytes", written.len());
}

#[test]
fn a_commit_takes_all_or_nothing_and_a_fork_goes_its_own_way() {
    let request = Request::new(Format::Mistral, held(PLACE), vec![("get", of(PLACE))], 1);
    let mut answer = request.rules.begin(AnswerStart::Text).unwrap();
    let (mut before, mut after) = (vec![0; index().words()], vec![0; index().words()]);
    // What comes, and what is wrong there at its last token.
    for (tokens, wrong) in [
        ("[THINK]", r#"{"city": "Oslo"}[CALL]"#),
        ("Hm.[/THINK]", "Hm.[/THINK][THINK]"),
        ("[CALL]ge", "[CALL]get[ARGS][ARGS]"),
        ("t[ARGS]{", "t[ARGS]{}"),
        (r#""city": "#, r#""city": "Oslo"}[CALL]"#),
        (r#""Oslo"}"#, r#""Oslo"}[END][END]"#),
    ] {
        answer.mask(&mut before);
        let wrong = encode(wrong);
        assert_eq!(answer.check_chain(&wrong), wrong.len() - 1, "{}", show(&wrong));
        assert!(!answer.commit(&wrong), "{}", show(&wrong));
        answer.mask(&mut after);
        assert!(before == after, "a commit that is refused changes nothing");
        let mut fork = answer.fork();
        assert!(fork.commit(&encode(tokens)));
        answer.mask(&mut after);
        assert!(before == after, "and neither does what a fork does");
        assert!(answer.commit(&encode(tokens)));
    }
    assert!(answer.commit(&[]) && !answer.is_ended() && answer.commit(&[END]) && answer.is_ended());
    assert!(!answer.commit(&[END]) && answer.commit(&[]));
    assert_eq!(answer.mask(&mut after), Allowed { tokens: 0, end: false });
    assert!(answer.mask_after(&[], &mut after).is_none());
}

#[test]
fn an_answer_that_cannot_begin_is_refused() {
    let begin = |rules: AnswerRules, start: AnswerStart| Arc::new(rules).begin(start).is_some();
    let rules = |marks: Marks| AnswerRules::new(index(), marks);
    let calls = [AnswerStart::Name, AnswerStart::Arguments("get")];
    for start in calls {
        assert!(begin(rules(marks()).tool("get", None).unwrap(), start));
        assert!(!begin(rules(marks()), start), "no tools");
        assert!(!begin(rules(marks()).tool("get", None).unwrap().calls(0), start), "no calls");
        assert!(!begin(rules(marks_with(None, None)).tool("get", None).unwrap(), start), "no marks");
        assert!(begin(rules(marks()), AnswerStart::Text));
    }
    assert!(!begin(rules(marks()).tool("get", None).unwrap(), AnswerStart::Arguments("set")), "no such tool");
    for bad in [1300, index().tokens() as u32] {
        let refused = std::panic::catch_unwind(|| rules(Marks { ends: vec![END, bad], ..marks() }));
        assert!(refused.is_err(), "{bad} is not a control token");
    }
}

/// A model that says one thing or another, by what it has said before, and which likes to come to an
/// end.
fn logits(before: &[u32]) -> Vec<f32> {
    static LIKES: OnceLock<Vec<f32>> = OnceLock::new();
    let likes = LIKES.get_or_init(|| {
        let like = |t: u32| match index().bytes(t) {
            [] if MARKS.contains(&t) => 9.0,
            [.., b'"' | b'}' | b']'] => 6.0,
            bytes if bytes.windows(2).any(|w| w == b"</") => 8.0,
            bytes if bytes.iter().any(|b| b"[{ \t\n\r".contains(b)) => -4.0,
            _ => 0.0,
        };
        (0..index().tokens() as u32).map(like).collect()
    });
    let mut rng = Rng(before.iter().fold(1, |h, t| Rng(h ^ *t as u64).next()));
    likes.iter().map(|like| like + (rng.next() >> 40) as f32 * (12.0 / (1u32 << 24) as f32)).collect()
}

#[test]
fn an_engine_writes_the_same_answer_with_and_without_drafts() {
    let mut rng = seed(65);
    let (mut ended, mut written, mut steps) = ([0; 3], 0, 0);
    for _ in 0..150 * setting("GRAMMAR_FUZZ", 1) {
        let request = Request::any(&mut rng);
        let start = request.start(&mut rng);
        let seed = rng.next();
        let sample = |mask: &[u64], text: &[u32]| {
            let logits = logits(text);
            let of: Vec<(u32, f32)> = mask_tokens(mask).map(|t| (t, logits[t as usize])).collect();
            sample_candidates(&of, 0.8, 0, 0.95, 0.0, seed, text.len() as u64).token
        };

        // One token per step.
        let mut answer = request.rules.begin(start).unwrap();
        let mut truth: Vec<u32> = vec![];
        let mut mask = vec![0; index().words()];
        // Between tags there is more to write.
        let most = if request.format == Format::Mistral { 50 } else { 120 };
        while !answer.is_ended() && truth.len() < most {
            answer.mask(&mut mask);
            let token = sample(&mask, &truth);
            assert!(answer.commit(&[token]));
            truth.push(token);
        }
        assert!(!answer.is_ended() || request.is_right(start, &truth), "{} for {request:?}", show(&truth));
        ended[request.format as usize] += answer.is_ended() as usize;

        // Windows of up to eight rows: drafts of the model, of which some are wrong, up to the first
        // that cannot come, and then what is certain.
        let rows = 1 + rng.below(8);
        let mut step = StepMasks::new(index(), 1, rows);
        let mut answer = request.rules.begin(start).unwrap();
        let mut text: Vec<u32> = vec![];
        while text.len() < truth.len() {
            let mut drafts = vec![0; rows - 1];
            let guessed = rng.below(rows);
            for (i, draft) in drafts[..guessed].iter_mut().enumerate() {
                *draft = truth.get(text.len() + i).copied().filter(|_| !rng.one_in(6)).unwrap_or(rng.below(index().tokens()) as u32);
            }
            let can_come = answer.check_chain(&drafts[..guessed]);
            let n = answer.fast_forward(&mut drafts, can_come);
            drafts.truncate(n);
            let budget = *rng.pick(&[Duration::ZERO, Duration::from_secs(3600)]);
            step.prepare([StepWindow { stream: 0, session: &mut answer, drafts: &drafts }], budget);
            let at = text.len();
            for row in 0..=drafts.len() {
                let Some((mask, _)) = step.row(0, &mut answer, &drafts[..row]) else { break };
                let token = sample(mask, &text);
                text.push(token);
                if text.len() == truth.len() || drafts.get(row) != Some(&token) {
                    break;
                }
            }
            assert!(answer.commit(&text[at..]));
            steps += 1;
        }
        assert_eq!(text, truth, "for {request:?}");
        written += text.len();
    }
    println!("{ended:?} answers ended, {written} tokens in {steps} steps");
    assert!(ended.iter().all(|n| *n > 30) && written > steps * 3 / 2, "{ended:?} answers ended, {written} tokens in {steps} steps");
}

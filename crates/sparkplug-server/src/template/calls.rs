//! Tool calls written in tags, as Qwen4 and Muse-Glimmer write them, read while they are generated.
//!
//! ```text
//! <function=get_weather>         <atem:invoke name="get_weather">
//! <parameter=city>               <atem:parameter name="city">Paris</atem:parameter>
//! Paris                          </atem:invoke>
//! </parameter>
//! </function>
//! ```
//!
//! A client gets the arguments of a call as the text of a JSON object, so that is what a call becomes,
//! piece by piece: a string goes out as it comes, but for what could be the beginning of the tag that
//! ends it. The model writes every value bare. What it is, the schema of the tool says ([`Signatures`]):
//!
//! - it is of the first declared type that the text is a value of. Any text is a string, so `75001` is
//!   one where a string is declared, and a number where an integer is. `null` is null wherever the
//!   schema allows it;
//! - a text that is a value of none of them goes out as a string: the client sees what the model wrote;
//! - without a declared type, JSON is taken for what it says, and any other text for a string.
//!
//! These are the rules of the models' own parsers (`qwen4_detector.py` for SGLang, transformers'
//! `response_template` with `tools=`). Where those two differ from each other, and where this module
//! differs from both, is said in `docs/M3_SERVER_NOTES.md` §3.4.
//!
//! The arguments of a strict tool are held to its schema while they are written. They are read by the
//! rule that the grammar holds them by ([`Kinds`]), which leaves nothing to guess: a text is JSON if it
//! is, exactly as it stands, the text of a value that the parameter may have, and a string if not.
use std::collections::HashMap;
use std::sync::Arc;

use sparkplug_grammar::Kinds;

use super::pyjson::{self, Value};
use crate::parser::{push_piece, Flow, IdSource, Piece};

/// A type of JSON Schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Type {
    String,
    Integer,
    Number,
    Boolean,
    Null,
    Object,
    Array,
}

/// `text` without the whitespace that JSON allows around a value. Any other is part of a text.
fn trimmed(text: &str) -> &str {
    text.trim_matches([' ', '\t', '\n', '\r'])
}

fn is_json(text: &str) -> bool {
    serde_json::from_str::<serde::de::IgnoredAny>(text).is_ok()
}

fn quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    pyjson::write_str(&mut out, text);
    out
}

impl Type {
    fn named(name: &str) -> Option<Type> {
        Some(match name {
            "string" => Type::String,
            "integer" => Type::Integer,
            "number" => Type::Number,
            "boolean" => Type::Boolean,
            "null" => Type::Null,
            "object" => Type::Object,
            "array" => Type::Array,
            _ => return None,
        })
    }

    fn of(value: &Value) -> Type {
        match value {
            Value::Null => Type::Null,
            Value::Bool(_) => Type::Boolean,
            Value::Int(_) => Type::Integer,
            Value::Float(_) | Value::Decimal(..) => Type::Number,
            Value::Str(_) => Type::String,
            Value::Array(_) => Type::Array,
            Value::Object(_) => Type::Object,
        }
    }

    /// `text` as a value of this type, in JSON; `None` if it is not one.
    fn read(self, text: &str) -> Option<String> {
        let bare = trimmed(text);
        let number = || bare.starts_with(|c: char| c == '-' || c.is_ascii_digit()) && is_json(bare);
        let finite = || bare.parse::<f64>().ok().filter(|f| f.is_finite());
        match self {
            Type::String => Some(quoted(text)),
            // As written, whatever its length; else what is an integer all the same: `+5`, `007`, `3.0`.
            Type::Integer if number() && !bare.contains(['.', 'e', 'E']) => Some(bare.to_owned()),
            Type::Integer => match bare.parse::<i128>() {
                Ok(i) => Some(i.to_string()),
                Err(_) => finite().filter(|f| f.fract() == 0.0 && f.abs() < 1e18).map(|f| (f as i64).to_string()),
            },
            Type::Number if number() => Some(bare.to_owned()),
            Type::Number => finite().map(|f| {
                let mut out = String::new();
                pyjson::write_float(&mut out, f);
                out
            }),
            Type::Boolean => match bare.to_ascii_lowercase().as_str() {
                "true" | "1" => Some("true".into()),
                "false" | "0" => Some("false".into()),
                _ => None,
            },
            Type::Null => NULL.contains(&bare).then(|| "null".into()),
            Type::Object => (bare.starts_with('{') && is_json(bare)).then(|| bare.to_owned()),
            Type::Array => (bare.starts_with('[') && is_json(bare)).then(|| bare.to_owned()),
        }
    }
}

/// How null is written: in JSON, and by a model that thinks in Python.
const NULL: [&str; 2] = ["null", "None"];

/// The value a text stands for, as JSON.
fn value(text: &str, types: &[Type]) -> String {
    if types.is_empty() {
        let bare = trimmed(text);
        return if is_json(bare) { bare.to_owned() } else { quoted(text) };
    }
    if types.contains(&Type::Null) {
        if let Some(null) = Type::Null.read(text) {
            return null;
        }
    }
    types.iter().find_map(|t| t.read(text)).unwrap_or_else(|| quoted(text))
}

/// What the tools of a request say of their parameters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Signatures {
    /// The types they are declared to have, by the names of tool and parameter.
    types: HashMap<String, HashMap<String, Vec<Type>>>,
    held: HashMap<String, Held>,
}

/// What the arguments of a strict tool are held to. None is the same as another that was made again.
#[derive(Debug, Clone)]
struct Held(Arc<sparkplug_grammar::Grammar>);

impl PartialEq for Held {
    fn eq(&self, other: &Held) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// What is known of a value before it is read.
#[derive(Debug, Clone)]
enum Known {
    /// The types it is declared to have, in their order. None: anything.
    Types(Vec<Type>),
    /// The kinds it can have, in a call that is held to its schema.
    Kinds(Kinds),
}

impl Known {
    /// Whether it is a string, whatever its text goes on with after this beginning.
    fn is_string(&self, beginning: &str) -> bool {
        match self {
            // One that may be null is a string as soon as it says something else.
            Known::Types(types) => {
                let may_be_null = types.contains(&Type::Null) && NULL.iter().any(|null| null.starts_with(trimmed(beginning)));
                types.iter().find(|t| **t != Type::Null) == Some(&Type::String) && !may_be_null
            }
            Known::Kinds(kinds) => !kinds.may_be_json(beginning),
        }
    }

    /// The value whose whole text this is, as JSON.
    fn value(&self, text: &str) -> String {
        match self {
            Known::Types(types) => value(text, types),
            Known::Kinds(kinds) if kinds.is_json(text) => text.to_owned(),
            Known::Kinds(_) => quoted(text),
        }
    }
}

/// How far a type is looked for in a schema that refers to others.
const DEEPEST: usize = 8;

impl Signatures {
    /// Reads them from the `tools` of a request: what is not a function with a schema has none.
    pub fn of(tools: &[Value]) -> Signatures {
        let mut all = HashMap::new();
        for function in tools.iter().map(|tool| tool.get("function").unwrap_or(tool)) {
            let (Some(name), Some(schema)) = (function.get("name").and_then(Value::as_str), function.get("parameters")) else { continue };
            let mut schemas = Schemas { root: schema, members: HashMap::new(), read: HashMap::new() };
            let properties = schema.get("properties").and_then(Value::as_object).unwrap_or_default();
            all.insert(name.to_owned(), properties.iter().map(|(key, property)| (key.clone(), schemas.types(property, DEEPEST, false))).collect());
        }
        Signatures { types: all, held: HashMap::new() }
    }

    /// The same, with these tools held to these grammars.
    pub(crate) fn held(&self, grammars: impl IntoIterator<Item = (String, Arc<sparkplug_grammar::Grammar>)>) -> Signatures {
        Signatures { types: self.types.clone(), held: grammars.into_iter().map(|(name, grammar)| (name, Held(grammar))).collect() }
    }

    fn known(&self, tool: &str, parameter: &str) -> Known {
        match self.held.get(tool) {
            Some(Held(grammar)) => Known::Kinds(grammar.argument(parameter)),
            None => Known::Types(self.types.get(tool).and_then(|parameters| parameters.get(parameter)).cloned().unwrap_or_default()),
        }
    }
}

/// Adds the types that are not in the list yet.
fn add(types: &mut Vec<Type>, more: impl IntoIterator<Item = Type>) {
    for t in more {
        if !types.contains(&t) {
            types.push(t);
        }
    }
}

/// The schemas of one tool. They come from the client, and may refer to each other and to themselves as
/// often as they like: each is read a few times at most, whatever leads to it.
struct Schemas<'a> {
    /// Where the references point into.
    root: &'a Value,
    /// By name, the members of the objects that references lead through.
    members: HashMap<*const Value, HashMap<&'a str, &'a Value>>,
    /// The types of a schema that was referred to, by how far they were looked for and whether one was
    /// known before.
    read: HashMap<(*const Value, usize, bool), Vec<Type>>,
}

impl<'a> Schemas<'a> {
    /// The types a schema allows, in its order. `known`: a type is known already.
    fn types(&mut self, schema: &'a Value, deepest: usize, known: bool) -> Vec<Type> {
        let mut types = vec![];
        match schema.get("type") {
            Some(Value::Str(name)) => add(&mut types, Type::named(name)),
            Some(Value::Array(names)) => add(&mut types, names.iter().filter_map(|n| Type::named(n.as_str()?))),
            _ => {}
        }
        if !known && types.is_empty() {
            // A schema can say it by other means.
            let values = schema.get("enum").and_then(Value::as_array).unwrap_or_default().iter().chain(schema.get("const"));
            add(&mut types, values.map(Type::of));
            add(&mut types, schema.get("properties").map(|_| Type::Object));
            add(&mut types, schema.get("items").map(|_| Type::Array));
        }
        if deepest > 0 {
            for one in ["anyOf", "oneOf", "allOf"].iter().filter_map(|key| schema.get(key).and_then(Value::as_array)).flatten() {
                let more = self.types(one, deepest - 1, known || !types.is_empty());
                add(&mut types, more);
            }
            if let Some(one) = schema.get("$ref").and_then(Value::as_str).and_then(|path| self.referred(path)) {
                let key = (one as *const Value, deepest - 1, known || !types.is_empty());
                if !self.read.contains_key(&key) {
                    let found = self.types(one, key.1, key.2);
                    self.read.insert(key, found);
                }
                add(&mut types, self.read[&key].iter().copied());
            }
        }
        if schema.get("nullable") == Some(&Value::Bool(true)) {
            add(&mut types, [Type::Null]);
        }
        types
    }

    /// The schema at `#/$defs/Name`, as the generators of schemas write it.
    fn referred(&mut self, path: &str) -> Option<&'a Value> {
        path.strip_prefix("#/")?.split('/').try_fold(self.root, |at, key| {
            let by_name = || at.as_object().unwrap_or_default().iter().map(|(name, value)| (name.as_str(), value)).collect();
            self.members.entry(at).or_insert_with(by_name).get(key).copied()
        })
    }
}

/// How a format writes its calls.
#[derive(Debug)]
pub(super) struct Tags {
    /// What the tag that opens a call begins with, and the one that opens a parameter.
    pub call: &'static str,
    pub parameter: &'static str,
    /// What stands before the name in either, and what after it.
    pub name: (&'static str, char),
    pub end_of_call: &'static str,
    /// What ends a value.
    pub end_of_value: &'static [&'static str],
    /// The line that the opening tag of a parameter is on ends before the value.
    pub own_lines: bool,
    /// Names are escaped as in XML.
    pub escaped: bool,
}

impl Tags {
    /// The name in the opening tag that `text` begins with (`tag` is what it begins with), and the
    /// length of the tag; `None` as long as it is not complete.
    fn opened(&self, tag: &str, text: &str) -> Option<(String, usize)> {
        let (before, after) = self.name;
        let from = tag.len() + text[tag.len()..].find(before)? + before.len();
        let to = from + text[from..].find(after)?;
        let end = to + text[to..].find('>')? + 1;
        let name = &text[from..to];
        Some((if self.escaped { unescape(name) } else { name.to_owned() }, end))
    }
}

/// Undoes what the format does to a name in quotes.
fn unescape(name: &str) -> String {
    // The ampersand last: `&amp;lt;` is the text `&lt;`.
    name.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&")
}

/// The length of the longest end of `text` that one of `tags` begins with, without being all of it.
fn begun(text: &str, tags: &[&str]) -> usize {
    let (text, longest) = (text.as_bytes(), tags.iter().map(|t| t.len()).max().unwrap_or(0));
    let is_begun = |n: &usize| tags.iter().any(|tag| *n < tag.len() && text.ends_with(&tag.as_bytes()[..*n]));
    (1..longest.min(text.len() + 1)).rev().find(is_begun).unwrap_or(0)
}

/// Where in the calls the text is.
#[derive(Debug)]
enum At {
    /// Before a call, or after one.
    Outside,
    /// In a call: before a parameter, or after one.
    Call,
    /// In a value.
    Value {
        known: Known,
        /// Nothing of it was seen yet.
        fresh: bool,
        /// What there is of it, as long as it cannot go out: it is no string, or may be none.
        kept: Option<String>,
    },
}

/// The calls of a response. Text goes in, announcements and pieces of arguments come out.
pub(super) struct Calls {
    tags: &'static Tags,
    signatures: Arc<Signatures>,
    ids: IdSource,
    /// Calls announced so far, and how many the response may have.
    announced: usize,
    /// An outer tool marker opened a group whose first name has yet to arrive.
    awaiting_name: bool,
    most: usize,
    /// What was read and may be the beginning of a tag.
    rest: String,
    at: At,
    /// The call being read. One without a name is none: nothing of it goes out.
    name: String,
    /// Parameters it has had.
    parameters: usize,
}

impl Calls {
    pub fn new(tags: &'static Tags, signatures: Arc<Signatures>, most: usize, seed: u64) -> Calls {
        let ids = IdSource::new(seed);
        Calls { tags, signatures, ids, announced: 0, awaiting_name: false, most, rest: String::new(), at: At::Outside, name: String::new(), parameters: 0 }
    }

    /// Whether the response may have no further call.
    fn enough(&self) -> bool {
        self.announced >= self.most
    }

    /// A Qwen4 tool marker or a Muse message addressed to a tool.
    pub fn open(&mut self) -> Flow {
        if self.enough() {
            return Flow::Enough;
        }
        self.awaiting_name = true;
        Flow::Continue
    }

    /// Several calls may also share one group. In that case the next invocation tag
    /// starts a new call, but an unfinished parameter or ordinary trailing text does not.
    pub fn cut_in_later_call(&self) -> bool {
        self.announced > 0 && !self.enough() && (self.awaiting_name || matches!(self.at, At::Outside) && self.rest.starts_with(self.tags.call))
    }

    /// A call begins whose name is known.
    pub fn begin(&mut self, name: &str, out: &mut Vec<Piece>) {
        self.awaiting_name = false;
        self.name = name.trim().to_owned();
        (self.at, self.parameters) = (At::Call, 0);
        if !self.name.is_empty() {
            out.push(Piece::ToolCall { index: self.announced, id: self.ids.next_id(), name: self.name.clone() });
            self.announced += 1;
        }
    }

    fn arguments(&self, text: &str, out: &mut Vec<Piece>) {
        if !self.name.is_empty() {
            push_piece(out, Piece::ToolArgs { index: self.announced - 1, text: text.to_owned() });
        }
    }

    /// Reads more of the text between the calls' outer marks. [`Flow::Enough`]: a call begins that the
    /// response may not have.
    pub fn push(&mut self, text: &str, out: &mut Vec<Piece>) -> Flow {
        self.rest.push_str(text);
        loop {
            match self.step(out) {
                Some(Flow::Continue) => {}
                Some(flow) => return flow,
                None => return Flow::Continue,
            }
        }
    }

    /// The calls end here, by what the model wrote around them. One whose parameters are all complete is
    /// complete, whether the model said so or not. A value that was broken off leaves its call open:
    /// nobody shall take half a value for the whole.
    pub fn close(&mut self, out: &mut Vec<Piece>) {
        if let At::Call = self.at {
            self.end_call(out);
        }
        self.at = At::Outside;
        self.awaiting_name = false;
        self.rest.clear();
    }

    fn end_call(&mut self, out: &mut Vec<Piece>) {
        self.arguments(if self.parameters == 0 { "{}" } else { "}" }, out);
        self.at = At::Outside;
    }

    /// Forgets what is of no tag of `tags`, and waits for more.
    fn wait(&mut self, tags: &[&str]) -> Option<Flow> {
        self.rest.drain(..self.rest.len() - begun(&self.rest, tags));
        None
    }

    /// Reads one thing more. `None`: there is nothing more to be made of what there is.
    fn step(&mut self, out: &mut Vec<Piece>) -> Option<Flow> {
        let tags = self.tags;
        match &mut self.at {
            At::Outside => {
                let Some(at) = self.rest.find(tags.call) else { return self.wait(&[tags.call]) };
                self.rest.drain(..at);
                let (name, end) = tags.opened(tags.call, &self.rest)?;
                if self.enough() {
                    return Some(Flow::Enough);
                }
                self.rest.drain(..end);
                self.begin(&name, out);
            }
            At::Call => {
                let (next, end) = (self.rest.find(tags.parameter), self.rest.find(tags.end_of_call));
                match (next, end) {
                    (Some(at), end) if end.is_none_or(|end| at < end) => {
                        self.rest.drain(..at);
                        let (key, end) = tags.opened(tags.parameter, &self.rest)?;
                        self.rest.drain(..end);
                        self.begin_value(&key, out);
                    }
                    (_, Some(at)) => {
                        self.rest.drain(..at + tags.end_of_call.len());
                        self.end_call(out);
                    }
                    (_, None) => return self.wait(&[tags.parameter, tags.end_of_call]),
                }
            }
            At::Value { fresh, .. } => {
                if std::mem::take(fresh) && tags.own_lines {
                    // `<parameter=p>\n</parameter>`: the end of the first line is that of the last.
                    let could_end = |tag: &&str| tag.starts_with(self.rest.as_str()) || self.rest.starts_with(*tag);
                    match tags.end_of_value.iter().find(|tag| could_end(tag)) {
                        Some(tag) if !self.rest.starts_with(tag) => {
                            *fresh = true;
                            return None;
                        }
                        Some(_) => {}
                        None => {
                            let line_end = ["\r\n", "\n"].iter().find(|end| self.rest.starts_with(**end)).map_or(0, |end| end.len());
                            self.rest.drain(..line_end);
                        }
                    }
                }
                let ended = tags.end_of_value.iter().filter_map(|tag| Some((self.rest.find(tag)?, tag.len()))).min();
                let to = ended.map_or_else(|| self.rest.len() - begun(&self.rest, tags.end_of_value), |(at, _)| at);
                let text: String = self.rest.drain(..to).collect();
                self.value(&text, out);
                let (_, tag) = ended?;
                self.rest.drain(..tag);
                self.end_value(out);
            }
        }
        Some(Flow::Continue)
    }

    fn begin_value(&mut self, key: &str, out: &mut Vec<Piece>) {
        let known = self.signatures.known(&self.name, key);
        // A text that is a string whatever it says need not be waited for.
        let is_string = known.is_string("");
        let opening = format!("{}{}: {}", if self.parameters == 0 { "{" } else { ", " }, quoted(key), if is_string { "\"" } else { "" });
        self.arguments(&opening, out);
        self.parameters += 1;
        self.at = At::Value { known, fresh: true, kept: (!is_string).then(String::new) };
    }

    /// More of the value.
    fn value(&mut self, text: &str, out: &mut Vec<Piece>) {
        let At::Value { known, kept, .. } = &mut self.at else { return };
        let goes_out = match kept {
            None => text.to_owned(),
            Some(so_far) => {
                so_far.push_str(text);
                if !known.is_string(so_far) {
                    return;
                }
                let so_far = std::mem::take(so_far);
                *kept = None;
                self.arguments("\"", out);
                so_far
            }
        };
        let quoted = quoted(&goes_out);
        self.arguments(&quoted[1..quoted.len() - 1], out);
    }

    fn end_value(&mut self, out: &mut Vec<Piece>) {
        if let At::Value { known, kept, .. } = std::mem::replace(&mut self.at, At::Call) {
            let rest = kept.map_or_else(|| "\"".to_owned(), |text| known.value(&text));
            self.arguments(&rest, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{muse, qwen4};
    use super::*;

    const ANY: usize = usize::MAX;

    fn signatures(properties: &str) -> Arc<Signatures> {
        let tools = format!(
            r##"[{{"type": "function", "function": {{"name": "f", "parameters": {{"type": "object", "properties": {properties},
                "$defs": {{"Color": {{"enum": ["red", "1"]}}, "Point": {{"type": "object", "properties": {{}}}}, "Loop": {{"$ref": "#/$defs/Loop"}}}}}}}}}}]"##
        );
        Arc::new(Signatures::of(pyjson::parse(&tools).unwrap().as_array().unwrap()))
    }

    /// What comes out of `text`, given in pieces of `n` characters: names and arguments.
    fn read(tags: &'static Tags, signatures: &Arc<Signatures>, most: usize, text: &str, n: usize, closed: bool) -> (Vec<(String, String)>, Flow) {
        let mut calls = Calls::new(tags, signatures.clone(), most, 1);
        let (mut out, mut flow) = (vec![], Flow::Continue);
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(n) {
            flow = calls.push(&piece.iter().collect::<String>(), &mut out);
            if flow != Flow::Continue {
                break;
            }
        }
        if closed {
            calls.close(&mut out);
        }
        let mut all: Vec<(String, String)> = vec![];
        for piece in out {
            match piece {
                Piece::ToolCall { index, name, .. } => {
                    assert_eq!(index, all.len());
                    all.push((name, String::new()));
                }
                Piece::ToolArgs { index, text } => {
                    assert_eq!(index + 1, all.len());
                    all[index].1.push_str(&text);
                }
                other => panic!("{other:?}"),
            }
        }
        (all, flow)
    }

    /// The same, whatever the pieces are.
    fn calls(tags: &'static Tags, signatures: &Arc<Signatures>, text: &str) -> Vec<(String, String)> {
        let whole = read(tags, signatures, ANY, text, usize::MAX, true);
        for n in [1, 2, 3, 5, 7, 11, 64] {
            assert_eq!(read(tags, signatures, ANY, text, n, true), whole, "in pieces of {n}: {text:?}");
        }
        whole.0
    }

    /// The arguments of one call of `f` with one parameter `p` of `value`, in both forms.
    fn one(schema: &str, value: &str) -> String {
        let signatures = signatures(&format!(r#"{{"p": {schema}}}"#));
        let a = calls(&qwen4::TAGS, &signatures, &format!("\n<function=f>\n<parameter=p>\n{value}\n</parameter>\n</function>\n"));
        let b = calls(&muse::TAGS, &signatures, &format!("<atem:invoke name=\"f\">\n<atem:parameter name=\"p\">{value}</atem:parameter>\n</atem:invoke>"));
        assert_eq!(a, b, "{value:?}");
        assert_eq!((a.len(), a[0].0.as_str()), (1, "f"));
        assert!(is_json(&a[0].1), "{}", a[0].1);
        a[0].1.strip_prefix("{\"p\": ").and_then(|rest| rest.strip_suffix('}')).unwrap_or_else(|| panic!("{}", a[0].1)).to_owned()
    }

    #[test]
    fn a_value_is_what_the_schema_says() {
        for (schema, text, json) in [
            // A string is any text, as it stands.
            (r#"{"type": "string"}"#, "Paris", r#""Paris""#),
            (r#"{"type": "string"}"#, "75001", r#""75001""#),
            (r#"{"type": "string"}"#, "null", r#""null""#),
            (r#"{"type": "string"}"#, "", r#""""#),
            (r#"{"type": "string"}"#, "  two\n lines\t\"quoted\" \\ é 😀 \u{1} ", "\"  two\\n lines\\t\\\"quoted\\\" \\\\ é 😀 \\u0001 \""),
            (r#"{"type": "string"}"#, "a <b> </parameter </atem:param < \n< \n", r#""a <b> </parameter </atem:param < \n< \n""#),
            // Numbers keep their digits.
            (r#"{"type": "integer"}"#, "5", "5"),
            (r#"{"type": "integer"}"#, " -12\n", "-12"),
            (r#"{"type": "integer"}"#, "123456789012345678901234567890123456789012345", "123456789012345678901234567890123456789012345"),
            (r#"{"type": "integer"}"#, "3.0", "3"),
            (r#"{"type": "integer"}"#, "1e3", "1000"),
            (r#"{"type": "integer"}"#, "+7", "7"),
            (r#"{"type": "integer"}"#, "007", "7"),
            (r#"{"type": "integer"}"#, "3.5", r#""3.5""#),
            (r#"{"type": "integer"}"#, "five", r#""five""#),
            (r#"{"type": "integer"}"#, "nan", r#""nan""#),
            (r#"{"type": "number"}"#, "3.10", "3.10"),
            (r#"{"type": "number"}"#, "-1e-5", "-1e-5"),
            (r#"{"type": "number"}"#, ".5", "0.5"),
            (r#"{"type": "number"}"#, "inf", r#""inf""#),
            (r#"{"type": "number"}"#, "", r#""""#),
            (r#"{"type": "boolean"}"#, "true", "true"),
            (r#"{"type": "boolean"}"#, "False", "false"),
            (r#"{"type": "boolean"}"#, "1", "true"),
            (r#"{"type": "boolean"}"#, "yes", r#""yes""#),
            (r#"{"type": "null"}"#, "None", "null"),
            // Lists and objects are JSON, which stays as it is written.
            (r#"{"type": "array"}"#, "[1, \"</parameter>\", {\"a\":null}]", "[1, \"</parameter>\", {\"a\":null}]"),
            (r#"{"type": "object"}"#, " {\"a\": [1,2]}\n", "{\"a\": [1,2]}"),
            (r#"{"type": "object"}"#, "[1]", r#""[1]""#),
            (r#"{"type": "object"}"#, "{\"a\": NaN}", r#""{\"a\": NaN}""#),
            (r#"{"type": "array"}"#, "[1, 2", r#""[1, 2""#),
        ] {
            // The closing tag of the one form is text in the other only with a line end before it.
            if schema.contains("array") && text.contains("</parameter>") {
                assert_eq!(value(text, &[Type::Array]), json);
                continue;
            }
            assert_eq!(one(schema, text), json, "{schema} {text:?}");
        }
    }

    #[test]
    fn of_several_types_the_first_that_fits_counts() {
        for (schema, text, json) in [
            (r#"{"type": ["string", "null"]}"#, "null", "null"),
            (r#"{"type": ["string", "null"]}"#, "None", "null"),
            (r#"{"type": ["null", "string"]}"#, "nullable", r#""nullable""#),
            (r#"{"type": ["string", "null"]}"#, "nul", r#""nul""#),
            (r#"{"type": ["string", "null"]}"#, "", r#""""#),
            (r#"{"type": ["string", "null"]}"#, "No", r#""No""#),
            (r#"{"type": "string", "nullable": true}"#, "null", "null"),
            (r#"{"type": "string", "nullable": false}"#, "null", r#""null""#),
            (r#"{"anyOf": [{"type": "integer"}, {"type": "null"}]}"#, "null", "null"),
            (r#"{"anyOf": [{"type": "integer"}, {"type": "null"}]}"#, "4", "4"),
            (r#"{"anyOf": [{"type": "integer"}, {"type": "string"}]}"#, "4", "4"),
            (r#"{"anyOf": [{"type": "integer"}, {"type": "string"}]}"#, "four", r#""four""#),
            (r#"{"oneOf": [{"type": "string"}, {"type": "integer"}]}"#, "4", r#""4""#),
            (r#"{"type": ["array", "object"]}"#, "{\"a\": 1}", "{\"a\": 1}"),
            // The type can be said by other means.
            (r#"{"enum": ["1", "2"]}"#, "1", r#""1""#),
            (r#"{"enum": [1, 2]}"#, "1", "1"),
            (r#"{"const": 7}"#, "7", "7"),
            (r#"{"items": {"type": "string"}}"#, "[\"a\"]", "[\"a\"]"),
            (r#"{"properties": {}}"#, "{}", "{}"),
            (r##"{"$ref": "#/$defs/Color"}"##, "1", r#""1""#),
            (r##"{"allOf": [{"$ref": "#/$defs/Point"}], "description": "d"}"##, "{\"x\": 1}", "{\"x\": 1}"),
            // One that says nothing, also one that refers to itself or to nothing.
            (r#"{}"#, "4", "4"),
            (r#"{"type": "colour"}"#, "red", r#""red""#),
            (r##"{"$ref": "#/$defs/Loop"}"##, "true", "true"),
            (r##"{"$ref": "#/$defs/Missing"}"##, "[1]", "[1]"),
            (r#"{"$ref": "https://example.com/schema"}"#, "\"quoted\"", r#""quoted""#),
            (r#"{}"#, "say \"hi\"", r#""say \"hi\"""#),
            (r#"{}"#, " 5\n", "5"),
            (r#"{}"#, "5\u{a0}", "\"5\u{a0}\""),
            (r#"{}"#, "", r#""""#),
        ] {
            assert_eq!(one(schema, text), json, "{schema} {text:?}");
        }
    }

    /// [`Signatures::of`] as the rule has it: every schema is read wherever it is referred to.
    fn by_the_rule(root: &Value, schema: &Value, deepest: usize, types: &mut Vec<Type>) {
        let add = |types: &mut Vec<Type>, more: &mut dyn Iterator<Item = Type>| {
            for t in more {
                if !types.contains(&t) {
                    types.push(t);
                }
            }
        };
        match schema.get("type") {
            Some(Value::Str(name)) => add(types, &mut Type::named(name).into_iter()),
            Some(Value::Array(names)) => add(types, &mut names.iter().filter_map(|n| Type::named(n.as_str()?))),
            _ => {}
        }
        if types.is_empty() {
            add(types, &mut schema.get("enum").and_then(Value::as_array).unwrap_or_default().iter().chain(schema.get("const")).map(Type::of));
            add(types, &mut schema.get("properties").map(|_| Type::Object).into_iter());
            add(types, &mut schema.get("items").map(|_| Type::Array).into_iter());
        }
        if deepest > 0 {
            let within = ["anyOf", "oneOf", "allOf"].iter().filter_map(|key| schema.get(key).and_then(Value::as_array)).flatten();
            let named = schema.get("$ref").and_then(Value::as_str).and_then(|path| path.strip_prefix("#/"));
            let referred = named.and_then(|path| path.split('/').try_fold(root, |at, key| at.get(key)));
            within.chain(referred).for_each(|s| by_the_rule(root, s, deepest - 1, types));
        }
        if schema.get("nullable") == Some(&Value::Bool(true)) {
            add(types, &mut [Type::Null].into_iter());
        }
    }

    /// A schema that `next` makes up, out of a few definitions that refer to each other and themselves.
    fn made_up(next: &mut impl FnMut(usize) -> usize, deep: usize) -> String {
        let names = ["string", "integer", "number", "boolean", "null", "object", "array", "colour"];
        let mut members = vec![];
        match next(6) {
            0 | 1 => members.push(format!(r#""type": "{}""#, names[next(8)])),
            2 => members.push(format!(r#""type": ["{}", "{}"]"#, names[next(8)], names[next(8)])),
            _ => {}
        }
        match next(8) {
            0 => members.push(r#""enum": [1, "a", null, {}]"#.to_owned()),
            1 => members.push(r#""const": 1.5"#.to_owned()),
            2 => members.push(r#""properties": {}"#.to_owned()),
            3 => members.push(r#""items": {}"#.to_owned()),
            4 => members.push(format!(r#""nullable": {}"#, next(2) == 0)),
            _ => {}
        }
        if next(3) == 0 {
            members.push(format!(r##""$ref": "#/$defs/{}""##, next(5)));
        }
        if deep > 0 && next(2) == 0 {
            let within: Vec<String> = (0..1 + next(2)).map(|_| made_up(next, deep - 1)).collect();
            members.push(format!(r#""{}": [{}]"#, ["anyOf", "oneOf", "allOf"][next(3)], within.join(", ")));
        }
        format!("{{{}}}", members.join(", "))
    }

    #[test]
    fn the_types_of_a_schema_are_those_of_the_rule_however_it_refers_to_itself() {
        let mut state = 7;
        let mut next = |n: usize| crate::parser::next_random(&mut state) as usize % n;
        let mut seen = std::collections::HashSet::new();
        for _ in 0..3_000 {
            // Four definitions: a reference to a fifth leads nowhere.
            let definitions: Vec<String> = (0..4).map(|i| format!(r#""{i}": {}"#, made_up(&mut next, 1))).collect();
            let schema =
                format!(r#"{{"properties": {{"p": {}, "q": {}}}, "$defs": {{{}}}}}"#, made_up(&mut next, 2), made_up(&mut next, 2), definitions.join(", "));
            let tools = pyjson::parse(&format!(r#"[{{"name": "f", "parameters": {schema}}}]"#)).unwrap();
            let signatures = Signatures::of(tools.as_array().unwrap());
            let root = tools.as_array().unwrap()[0].get("parameters").unwrap();
            for name in ["p", "q"] {
                let mut types = vec![];
                by_the_rule(root, root.get("properties").unwrap().get(name).unwrap(), DEEPEST, &mut types);
                assert_eq!(signatures.types["f"][name], types, "`{name}` of {schema}");
                seen.insert(format!("{types:?}"));
            }
        }
        assert!(seen.len() > 100, "the schemas say much the same: {} different answers", seen.len());
    }

    /// The time that this thread has had on a CPU: what a computation costs, whatever else the machine does.
    fn cpu_time() -> std::time::Duration {
        let says = std::fs::read_to_string("/proc/thread-self/schedstat").unwrap();
        std::time::Duration::from_nanos(says.split(' ').next().unwrap().parse().unwrap())
    }

    /// The schemas are the client's: none of a few megabytes takes a second.
    #[test]
    fn a_schema_is_read_in_the_time_its_length_takes() {
        let list = |n: usize, one: &dyn Fn(usize) -> String| (0..n).map(one).collect::<Vec<_>>().join(", ");
        for (what, properties, definitions, want) in [
            // Each of its alternatives is itself, eight levels deep.
            (
                "refers to itself",
                r##""p": {"$ref": "#/$defs/a"}"##.to_owned(),
                format!(r#""a": {{"anyOf": [{}]}}"#, list(256, &|_| r##"{"$ref": "#/$defs/a"}"##.to_owned())),
                vec![],
            ),
            (
                "one definition for all",
                list(20_000, &|i| format!(r##""p{i}": {{"$ref": "#/$defs/a"}}"##)) + r##", "p": {"$ref": "#/$defs/a"}"##,
                format!(r#""a": {{"anyOf": [{}, {{"type": "integer"}}]}}"#, list(20_000, &|_| r#"{"type": "null"}"#.to_owned())),
                vec![Type::Null, Type::Integer],
            ),
            (
                "a definition for each",
                list(60_000, &|i| format!(r##""p{i}": {{"$ref": "#/$defs/d{i}"}}"##)) + r##", "p": {"$ref": "#/$defs/d9"}"##,
                list(60_000, &|i| format!(r#""d{i}": {{"type": "integer"}}"#)),
                vec![Type::Integer],
            ),
        ] {
            let tools = format!(r#"[{{"name": "f", "parameters": {{"properties": {{{properties}}}, "$defs": {{{definitions}}}}}}}]"#);
            let tools = pyjson::parse(&tools).unwrap();
            let before = cpu_time();
            let signatures = Signatures::of(tools.as_array().unwrap());
            let took = cpu_time() - before;
            println!("{what}: {took:?}");
            assert!(took < std::time::Duration::from_secs(1), "{what}: {took:?}");
            assert_eq!(signatures.types["f"]["p"], want, "{what}");
        }
    }

    /// Between tags `5` can be a number and a string. In a strict tool nothing is made to fit: a text is what
    /// the grammar has held it to be.
    #[test]
    fn a_strict_tool_is_read_by_the_rule_that_it_is_written_by() {
        const PARAMETERS: &str = r#"{"properties": {"s": {"type": "string"}, "n": {"type": "integer"}, "sn": {"type": ["string", "integer"]},
            "any": {}, "sb": {"type": ["boolean", "string"]}, "list": {"type": ["array", "string", "null"]}}, "additionalProperties": true}"#;
        let tools = format!(r#"[{{"name": "f", "parameters": {PARAMETERS}}}, {{"name": "g", "parameters": {PARAMETERS}}}]"#);
        let loose = Signatures::of(pyjson::parse(&tools).unwrap().as_array().unwrap());
        for (tags, of_the_grammar) in [(&qwen4::TAGS, sparkplug_grammar::Tags::Qwen4), (&muse::TAGS, sparkplug_grammar::Tags::Muse)] {
            let grammar = sparkplug_grammar::Grammar::tagged_arguments(PARAMETERS, &sparkplug_grammar::GrammarOptions::canonical(), of_the_grammar);
            let signatures = Arc::new(loose.held([("f".to_owned(), Arc::new(grammar.unwrap()))]));
            let call = |tool: &str, name: &str, text: &str| match of_the_grammar {
                sparkplug_grammar::Tags::Qwen4 => format!("\n<function={tool}>\n<parameter={name}>\n{text}\n</parameter>\n</function>\n"),
                sparkplug_grammar::Tags::Muse => {
                    format!("<atem:invoke name=\"{tool}\">\n<atem:parameter name=\"{name}\">{text}</atem:parameter>\n</atem:invoke>")
                }
            };
            for (name, text, strict, as_declared) in [
                ("s", "75001", r#""75001""#, r#""75001""#),
                ("s", "null", r#""null""#, r#""null""#),
                ("n", "12", "12", "12"),
                ("sn", "5", "5", r#""5""#),
                ("sn", "05", r#""05""#, r#""05""#),
                ("sn", "5 ", r#""5 ""#, r#""5 ""#),
                ("sn", "-", r#""-""#, r#""-""#),
                ("sb", "true", "true", "true"),
                ("sb", "True", r#""True""#, "true"),
                ("sb", "1", r#""1""#, "true"),
                ("list", "[1, \"a\"]", "[1, \"a\"]", "[1, \"a\"]"),
                ("list", "null", "null", "null"),
                ("list", "None", r#""None""#, "null"),
                ("list", "nul", r#""nul""#, r#""nul""#),
                ("any", "{\"a\": 1}", "{\"a\": 1}", "{\"a\": 1}"),
                ("any", "a \"b\"", r#""a \"b\"""#, r#""a \"b\"""#),
                ("any", " 7", r#"" 7""#, "7"),
                ("any", "", r#""""#, r#""""#),
                ("undeclared", "7", "7", "7"),
            ] {
                for (tool, want) in [("f", strict), ("g", as_declared)] {
                    for n in [1, 3, 1000] {
                        let (calls, _) = read(tags, &signatures, ANY, &call(tool, name, text), n, true);
                        assert_eq!(calls, [(tool.to_owned(), format!("{{\"{name}\": {want}}}"))], "{of_the_grammar:?} {text:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_string_goes_out_as_it_comes() {
        let signatures = signatures(r#"{"p": {"type": "string"}, "q": {"type": ["string", "null"]}, "n": {"type": "integer"}}"#);
        let mut calls = Calls::new(&qwen4::TAGS, signatures, ANY, 1);
        let mut said = |text: &str| {
            let mut out = vec![];
            assert_eq!(calls.push(text, &mut out), Flow::Continue);
            out.into_iter().filter_map(|p| if let Piece::ToolArgs { text, .. } = p { Some(text) } else { None }).collect::<String>()
        };
        assert_eq!(said("\n<function=f>"), "");
        assert_eq!(said("\n<parameter=p>\n"), "{\"p\": \"");
        assert_eq!(said("a"), "a");
        assert_eq!(said("b\n"), "b", "the line end could be the tag's");
        assert_eq!(said("c</parameter>"), "\\nc</parameter>", "it was not, and this is none without one");
        assert_eq!(said("\n</param"), "");
        assert_eq!(said("eter>\n<parameter=q>\nn"), "\", \"q\": ", "could be null");
        assert_eq!(said("o"), "\"no");
        assert_eq!(said("\n</parameter>\n<parameter=n>\n1"), "\", \"n\": ", "a number is known at its end");
        assert_eq!(said("2\n</parameter>"), "12");
        assert_eq!(said("\n</function>"), "}");
    }

    #[test]
    fn calls_in_both_forms() {
        let none = Arc::new(Signatures::default());
        let call = |name: &str, arguments: &str| (name.to_owned(), arguments.to_owned());
        // Several parameters, their order kept; none; several calls in one go.
        let text = "\n<function=f>\n<parameter=b>\n1\n</parameter>\n<parameter=a>\nx y\n</parameter>\n</function>\n";
        assert_eq!(calls(&qwen4::TAGS, &none, text), [call("f", r#"{"b": 1, "a": "x y"}"#)]);
        assert_eq!(calls(&qwen4::TAGS, &none, "\n<function=now>\n</function>\n"), [call("now", "{}")]);
        assert_eq!(calls(&qwen4::TAGS, &none, &text.replace('\n', "\r\n")), [call("f", r#"{"b": 1, "a": "x y"}"#)]);
        let invoke =
            |name: &str, parameters: &str| format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n{parameters}</atem:invoke>\n</atem:function_calls>");
        let b = "<atem:parameter name=\"b\">1</atem:parameter>\n";
        let text = invoke("f", &format!("{b}<atem:parameter name=\"a\"> x\ny\n</atem:parameter>\n")) + &invoke("now", "");
        assert_eq!(calls(&muse::TAGS, &none, &text), [call("f", r#"{"b": 1, "a": " x\ny\n"}"#), call("now", "{}")]);
        // Empty values: on a line of its own, and with nothing between the tags.
        for empty in ["\n\n</parameter>", "\n</parameter>"] {
            assert_eq!(calls(&qwen4::TAGS, &none, &format!("<function=f>\n<parameter=a>{empty}\n</function>")), [call("f", r#"{"a": ""}"#)], "{empty:?}");
        }
        // Names are what they were before the format escaped them, and may have other attributes around.
        let text = "<atem:invoke  id=\"7\" name=\"a&amp;b.c&lt;&gt;&quot;&#39;\"><atem:parameter x=\"y\" name=\"k&amp;lt;\" string=\"true\">v</atem:parameter></atem:invoke>";
        assert_eq!(calls(&muse::TAGS, &none, text), [call("a&b.c<>\"'", r#"{"k&lt;": "v"}"#)]);
        assert_eq!(calls(&qwen4::TAGS, &none, "<function= f ><parameter=a&amp;b>\n1\n</parameter></function>"), [call("f", r#"{"a&amp;b": 1}"#)]);
        // What is around and between the tags is not part of anything.
        let text = "so: <function=f> and <parameter=a>\n1\n</parameter> then </functio </function> done <funct";
        assert_eq!(calls(&qwen4::TAGS, &none, text), [call("f", r#"{"a": 1}"#)]);
        // A call without a name is none.
        assert_eq!(calls(&qwen4::TAGS, &none, "<function= >\n<parameter=a>\n1\n</parameter>\n</function><function=g></function>"), [call("g", "{}")]);
        assert_eq!(calls(&qwen4::TAGS, &none, "no call at all"), []);
    }

    #[test]
    fn a_call_that_is_broken_off_does_not_look_complete() {
        let none = Arc::new(Signatures::default());
        let given = |text: &str, closed: bool| read(&qwen4::TAGS, &none, ANY, text, 3, closed).0.pop().map(|(_, arguments)| arguments);
        let parameter = "<function=f>\n<parameter=a>\n1\n</parameter>\n";
        // Between parameters: the model says that the calls end, or it does not come to say anything more.
        assert_eq!(given(parameter, true).unwrap(), r#"{"a": 1}"#);
        assert_eq!(given(parameter, false).unwrap(), r#"{"a": 1"#);
        assert_eq!(given("<function=f>\n", true).unwrap(), "{}");
        assert_eq!(given("<function=f>\n", false).unwrap(), "");
        // In a value.
        let signatures = signatures(r#"{"p": {"type": "string"}}"#);
        for closed in [true, false] {
            let (calls, _) = read(&qwen4::TAGS, &signatures, ANY, "<function=f>\n<parameter=p>\n/home/ada", 3, closed);
            assert_eq!(calls[0].1, r#"{"p": "/home/ada"#);
            assert_eq!(given("<function=f>\n<parameter=a>\n12", closed).unwrap(), r#"{"a": "#);
            assert_eq!(given("<function=f", closed), None, "a name that is not complete");
        }
    }

    #[test]
    fn no_more_calls_than_the_response_may_have() {
        let none = Arc::new(Signatures::default());
        let text = "<function=f>\n<parameter=a>\n1\n</parameter>\n</function><function=g></function>";
        for (most, want, flow) in [(0, vec![], Flow::Enough), (1, vec![("f".to_owned(), r#"{"a": 1}"#.to_owned())], Flow::Enough)] {
            for n in [1, 4, 1000] {
                assert_eq!(read(&qwen4::TAGS, &none, most, text, n, false), (want.clone(), flow));
            }
        }
        assert_eq!(read(&qwen4::TAGS, &none, 2, text, 4, false).0.len(), 2);
    }

    #[test]
    fn the_end_of_a_text_that_may_be_a_tag() {
        assert_eq!(begun("abc", &["<x>"]), 0);
        assert_eq!(begun("abc<", &["<x>"]), 1);
        assert_eq!(begun("abc<x", &["<x>", "\n<x>"]), 2);
        assert_eq!(begun("abc\n<x", &["<x>", "\n<x>"]), 3);
        assert_eq!(begun("<x>", &["<x>"]), 0, "all of it is no beginning");
        assert_eq!(begun("", &["<x>"]), 0);
        assert_eq!(begun("é<", &["<x>"]), 1);
    }
}

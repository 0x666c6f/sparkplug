//! Arguments between tags as the chat formats have them, written and read here a second time: by the
//! rules of the formats, and with the crate's word for one thing only, which kinds an argument may have.
#![allow(dead_code)]

use super::common::*;
use serde_json::{json, Map, Value as Schema};
use sparkplug_grammar::*;

/// A form of tags, in the words of its format.
pub struct Form {
    pub tags: Tags,
    pub open: &'static str,
    pub opened: &'static str,
    /// What ends a value: the first of these that comes.
    pub closes: &'static [&'static str],
    pub end: &'static str,
}

pub const QWEN4: Form = Form { tags: Tags::Qwen4, open: "<parameter=", opened: ">\n", closes: &["\n</parameter>", "\r\n</parameter>"], end: "</function>\n" };
pub const MUSE: Form =
    Form { tags: Tags::Muse, open: "<atem:parameter name=\"", opened: "\">", closes: &["</atem:parameter>"], end: "</atem:invoke>\n</atem:function_calls>" };
pub const FORMS: [&Form; 2] = [&QWEN4, &MUSE];

impl Form {
    /// A name as it stands in its tag.
    pub fn spelled(&self, name: &str) -> String {
        match self.tags {
            Tags::Qwen4 => name.to_owned(),
            Tags::Muse => name.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#39;"),
        }
    }

    /// How many of the last bytes of [`Form::opened`] the tag after a value may take for its first.
    pub fn begun(&self) -> usize {
        self.closes[0].starts_with('\n') as usize
    }

    pub fn name(&self, spelled: &str) -> String {
        match self.tags {
            Tags::Qwen4 => spelled.to_owned(),
            Tags::Muse => spelled.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&"),
        }
    }

    /// Whether a name that nobody has declared may stand in a tag, where it stands as it is.
    pub fn is_plain(&self, name: &str) -> bool {
        let special: &[char] = if self.tags == Tags::Muse { &['&', '<', '>', '"', '\''] } else { &['>'] };
        !name.contains(special) && !name.contains(|c: char| c < ' ' || c == '\u{7f}')
    }

    /// One argument: its name and the text of its value.
    pub fn argument(&self, name: &str, text: &str) -> String {
        format!("{}{}{}{text}{}\n", self.open, self.spelled(name), self.opened, self.closes[0])
    }

    /// All of them, to the end of the call.
    pub fn call(&self, arguments: &[(&str, &str)]) -> String {
        arguments.iter().map(|(name, text)| self.argument(name, text)).collect::<String>() + self.end
    }

    /// The names and texts of the arguments, if this is how a call is written.
    pub fn read(&self, text: &str) -> Option<Vec<(String, String)>> {
        let mut rest = text;
        let mut all = vec![];
        while rest != self.end {
            let (name, after) = rest.strip_prefix(self.open)?.split_once(&self.opened[..1])?;
            let after = after.strip_prefix(&self.opened[1..])?;
            let name = Some(self.name(name)).filter(|n| self.spelled(n) == name)?;
            // A line end before the value may be the one before the tag after it, for some readers.
            if self.begun() > 0 && text[text.len() - after.len() - self.begun()..].starts_with(self.closes[0]) {
                return None;
            }
            let (at, tag) = self.closes.iter().filter_map(|tag| Some((after.find(tag)?, *tag))).min()?;
            if tag != self.closes[0] {
                return None;
            }
            all.push((name, after[..at].to_owned()));
            rest = after[at + tag.len()..].strip_prefix('\n')?;
        }
        Some(all)
    }
}

/// What a bare text says where the value may be of these kinds. Where it may be a container, a text that
/// begins like one and is none is not to be written.
pub fn bare(kinds: Kinds, text: &str) -> Option<Doc> {
    let space = [' ', '\t', '\n', '\r'];
    let json = read(text.as_bytes()).filter(|_| !text.starts_with(space) && !text.ends_with(space));
    let sample = match &json {
        Some(Doc::Null) => "null",
        Some(Doc::Bool(true)) => "true",
        Some(Doc::Bool(false)) => "false",
        Some(Doc::Number(_)) => "1",
        Some(Doc::Array(_)) => "[",
        Some(Doc::Object(_)) => "{",
        Some(Doc::String(_)) | None => "",
    };
    let is_json = !sample.is_empty() && kinds.may_be_json(sample);
    assert_eq!(kinds.is_json(text), is_json, "{text:?} for {kinds:?}");
    assert!(!is_json || (0..text.len()).filter(|n| text.is_char_boundary(*n)).all(|n| kinds.may_be_json(&text[..n])), "{text:?} for {kinds:?}");
    if is_json {
        return json;
    }
    (!["{", "["].iter().any(|bracket| text.starts_with(bracket) && kinds.may_be_json(bracket))).then(|| Doc::String(text.to_owned()))
}

/// The names of the arguments that a schema declares, if it is as simple as most are; and of a schema
/// that is not all names in it.
fn declared(schema: &Schema) -> (Vec<String>, bool) {
    let simple = ["type", "properties", "required", "additionalProperties", "definitions"];
    match schema {
        Schema::Object(members) if members.keys().all(|keyword| simple.contains(&keyword.as_str())) => {
            let own = schema.get("properties").and_then(Schema::as_object).into_iter().flat_map(|p| p.keys().cloned());
            let required = schema.get("required").and_then(Schema::as_array).into_iter().flatten().map(|n| n.as_str().unwrap().to_owned());
            (own.chain(required).collect(), true)
        }
        _ => (declared_names(schema), false),
    }
}

/// Every name that some object of the schema has.
pub fn declared_names(schema: &Schema) -> Vec<String> {
    let mut all = vec![];
    names(schema, &mut all);
    all
}

fn names(schema: &Schema, out: &mut Vec<String>) {
    match schema {
        Schema::Array(items) => items.iter().for_each(|s| names(s, out)),
        Schema::Object(members) => {
            for (keyword, s) in members {
                match (keyword.as_str(), s) {
                    ("properties", Schema::Object(of)) => out.extend(of.keys().cloned()),
                    ("required", Schema::Array(of)) => out.extend(of.iter().map(|n| n.as_str().unwrap().to_owned())),
                    ("const" | "enum", _) => texts(s, true, out),
                    _ => {}
                }
                names(s, out);
            }
        }
        _ => {}
    }
}

/// The names in a value, or its strings.
fn texts(value: &Schema, of_names: bool, out: &mut Vec<String>) {
    match value {
        Schema::Array(items) => items.iter().for_each(|v| texts(v, of_names, out)),
        Schema::Object(members) => members.iter().for_each(|(name, v)| {
            out.extend(of_names.then(|| name.clone()));
            texts(v, of_names, out);
        }),
        Schema::String(s) if !of_names => out.push(s.clone()),
        _ => {}
    }
}

/// The strings that a schema spells out as values.
pub fn spelled_out(schema: &Schema) -> Vec<String> {
    let mut all = vec![];
    fn walk(schema: &Schema, out: &mut Vec<String>) {
        match schema {
            Schema::Array(items) => items.iter().for_each(|s| walk(s, out)),
            Schema::Object(members) => members.iter().for_each(|(keyword, s)| match keyword.as_str() {
                "const" | "enum" => texts(s, false, out),
                _ => walk(s, out),
            }),
            _ => {}
        }
    }
    walk(schema, &mut all);
    all
}

/// What a grammar with [`GrammarOptions::complete`] must say about the arguments of a call. The second
/// is false if it may also refuse them, because it is not known here whether a name may stand there: one
/// with a character that is special in a tag must be one of the object's own.
pub fn should_accept_call(form: &Form, grammar: &Grammar, schema: &Schema, text: &[u8]) -> (bool, bool) {
    const NO: (bool, bool) = (false, true);
    let Ok(text) = std::str::from_utf8(text) else { return NO };
    let Some(arguments) = form.read(text) else { return NO };
    let (declared, all) = declared(schema);
    let (mut members, mut sure) = (vec![], true);
    for (name, text) in arguments {
        if !form.is_plain(&name) {
            if !declared.contains(&name) {
                return NO;
            }
            sure &= all;
        }
        let Some(value) = bare(grammar.argument(&name), &text) else { return NO };
        members.push((name, value));
    }
    let doc = Doc::Object(members);
    match Validator::new(schema).judge(schema, &doc) {
        Some(conforms) => (conforms && is_finite_throughout(&doc) && doc.names_are_unique(), sure),
        None => (true, false),
    }
}

/// Strings that mean something to the tags, or to whoever reads what stands between them.
pub const TELLING: [&str; 20] = [
    "1",
    "-0.5",
    "1e2",
    "null",
    "true",
    "false",
    "{",
    "{}",
    "[x]",
    "[",
    "a\r",
    "\r",
    "</parameter>",
    "a\n</parameter>",
    "a\n</parameter",
    "\n\n",
    "</atem:parameter>",
    "a</atem:parameter",
    "<",
    "</",
];

/// Puts one of them in the place of a string.
pub fn tell(rng: &mut Rng, doc: &mut Doc) {
    match doc {
        Doc::Array(items) if !items.is_empty() => {
            let i = rng.below(items.len());
            tell(rng, &mut items[i]);
        }
        Doc::Object(members) if !members.is_empty() => {
            let i = rng.below(members.len());
            tell(rng, &mut members[i].1);
        }
        Doc::String(s) => *s = rng.pick(&TELLING).to_string(),
        _ => {}
    }
}

/// Puts some of them in the place of string constants.
fn spice(rng: &mut Rng, schema: &mut Schema) {
    match schema {
        Schema::Array(items) => items.iter_mut().for_each(|s| spice(rng, s)),
        Schema::Object(members) => {
            for (keyword, s) in members.iter_mut() {
                match (keyword.as_str(), s) {
                    ("const", Schema::String(s)) if rng.one_in(3) => *s = rng.pick(&TELLING).to_string(),
                    ("enum", Schema::Array(values)) => {
                        for value in values.iter_mut().filter(|v| v.is_string()) {
                            if rng.one_in(3) {
                                *value = json!(rng.pick(&TELLING));
                            }
                        }
                    }
                    ("required" | "$ref" | "type", _) => {}
                    (_, s) => spice(rng, s),
                }
            }
        }
        _ => {}
    }
}

/// A value of one of several kinds, with limits to them.
fn mixed(rng: &mut Rng) -> Schema {
    let mut types = ["string", "string", "integer", "number", "null", "boolean", "object", "array"];
    rng.shuffle(&mut types);
    let mut types = types[..1 + rng.below(3)].to_vec();
    types.sort_unstable();
    types.dedup();
    let mut s = Map::new();
    s.insert("type".into(), json!(types));
    if rng.one_in(2) {
        let least = rng.below(4);
        s.insert("minLength".into(), json!(least));
        if rng.one_in(2) {
            s.insert("maxLength".into(), json!(least + rng.below(5)));
        }
    } else if rng.one_in(2) {
        s.insert("maxLength".into(), json!(rng.below(4)));
    }
    if rng.one_in(3) {
        s.insert("minimum".into(), json!(rng.below(20)));
        s.insert("maximum".into(), json!(20 + rng.below(200)));
    }
    if rng.one_in(3) {
        // Of these some may be too long for the others.
        let more: Vec<Schema> = (0..1 + rng.below(3)).map(|_| if rng.one_in(2) { json!(rng.pick(&TELLING)) } else { constant(rng, 1) }).collect();
        return json!({"anyOf": [s, {"enum": more}]});
    }
    Schema::Object(s)
}

/// Parameters of a tool.
pub fn parameters(rng: &mut Rng) -> Schema {
    let mut root = document(rng);
    if !rng.one_in(4) {
        let definitions = if rng.one_in(3) { 1 + rng.below(2) } else { 0 };
        let object = |rng: &mut Rng| {
            let names: Vec<&str> = (0..rng.below(5)).map(|_| *rng.pick(&WORDS)).collect();
            let property = |rng: &mut Rng| if rng.one_in(3) { schema(rng, 2, definitions) } else { mixed(rng) };
            let properties: Map<String, Schema> = names.iter().map(|n| (n.to_string(), property(rng))).collect();
            let required: Vec<&String> = properties.keys().filter(|_| rng.one_in(2)).collect();
            let mut s = json!({"type": "object", "required": required, "properties": properties});
            match rng.below(4) {
                0 => {}
                1 => s["additionalProperties"] = if rng.one_in(2) { mixed(rng) } else { json!(true) },
                _ => s["additionalProperties"] = json!(false),
            }
            s
        };
        root = if rng.one_in(5) { json!({"anyOf": [object(rng), object(rng)]}) } else { object(rng) };
        if definitions > 0 {
            root["definitions"] = (0..definitions).map(|i| (format!("d{i}"), schema(rng, 2, definitions))).collect();
        }
    }
    spice(rng, &mut root);
    if rng.one_in(4) {
        // Characters that are special in a tag.
        let odd = root.to_string().replace("\"names\"", rng.pick::<&str>(&["\"n&a<m>e's\"", "\"&amp;\"", "\"n m\"", "\"</parameter\"", "\"n\\nm\""]));
        root = serde_json::from_str(&odd).expect("only names are others");
    }
    root
}

/// One of the texts of a value between tags.
pub fn write_bare(rng: &mut Rng, value: &Doc) -> Vec<u8> {
    if let Doc::String(s) = value {
        return s.clone().into_bytes();
    }
    let mut out = vec![];
    write(rng, value, &mut out);
    out.trim_ascii().to_vec()
}

/// A call with these arguments.
pub fn write_call(rng: &mut Rng, form: &Form, arguments: &Doc) -> Vec<u8> {
    let Doc::Object(members) = arguments else { return form.end.into() };
    let mut out = vec![];
    for (name, value) in members {
        out.extend(form.argument(name, "\0").split('\0').next().unwrap().bytes());
        out.extend(write_bare(rng, value));
        out.extend(form.closes[0].bytes());
        out.push(b'\n');
    }
    out.extend(form.end.bytes());
    out
}

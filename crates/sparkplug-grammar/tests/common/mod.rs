//! What the tests judge the crate by: a JSON reader, a validator and generators that share no code
//! with it.
#![allow(dead_code)]

mod rng;

pub use rng::Rng;
use serde_json::{json, Value as Schema};
use sparkplug_grammar::{Grammar, GrammarOptions, GrammarState};
use std::cell::Cell;
use std::cmp::Ordering;
use std::sync::Arc;

/// A JSON value as its text has it: numbers as written, members in order, names perhaps twice.
#[derive(Debug, Clone, PartialEq)]
pub enum Doc {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Doc>),
    Object(Vec<(String, Doc)>),
}

impl Doc {
    pub fn depth(&self) -> usize {
        match self {
            Doc::Array(items) => 1 + items.iter().map(Doc::depth).max().unwrap_or(0),
            Doc::Object(members) => 1 + members.iter().map(|(_, v)| v.depth()).max().unwrap_or(0),
            _ => 0,
        }
    }

    pub fn names_are_unique(&self) -> bool {
        match self {
            Doc::Array(items) => items.iter().all(Doc::names_are_unique),
            Doc::Object(members) => members.iter().enumerate().all(|(i, (n, v))| members[..i].iter().all(|(m, _)| m != n) && v.names_are_unique()),
            _ => true,
        }
    }

    pub fn from_schema(v: &Schema) -> Doc {
        match v {
            Schema::Null => Doc::Null,
            Schema::Bool(b) => Doc::Bool(*b),
            Schema::Number(n) => Doc::Number(n.to_string()),
            Schema::String(s) => Doc::String(s.clone()),
            Schema::Array(items) => Doc::Array(items.iter().map(Doc::from_schema).collect()),
            Schema::Object(members) => Doc::Object(members.iter().map(|(n, v)| (n.clone(), Doc::from_schema(v))).collect()),
        }
    }
}

/// Reads JSON as RFC 8259 defines it, or says that it is not.
pub fn read(text: &[u8]) -> Option<Doc> {
    let chars: Vec<char> = std::str::from_utf8(text).ok()?.chars().collect();
    let mut at = 0;
    let doc = read_value(&chars, &mut at)?;
    skip(&chars, &mut at);
    (at == chars.len()).then_some(doc)
}

fn skip(chars: &[char], at: &mut usize) {
    while matches!(chars.get(*at), Some(' ' | '\t' | '\n' | '\r')) {
        *at += 1;
    }
}

fn read_value(chars: &[char], at: &mut usize) -> Option<Doc> {
    skip(chars, at);
    match chars.get(*at)? {
        '"' => read_string(chars, at).map(Doc::String),
        '[' => {
            *at += 1;
            let mut items = vec![];
            skip(chars, at);
            if chars.get(*at) == Some(&']') {
                *at += 1;
                return Some(Doc::Array(items));
            }
            loop {
                items.push(read_value(chars, at)?);
                skip(chars, at);
                *at += 1;
                match chars.get(*at - 1)? {
                    ',' => {}
                    ']' => return Some(Doc::Array(items)),
                    _ => return None,
                }
            }
        }
        '{' => {
            *at += 1;
            let mut members = vec![];
            skip(chars, at);
            if chars.get(*at) == Some(&'}') {
                *at += 1;
                return Some(Doc::Object(members));
            }
            loop {
                skip(chars, at);
                let name = read_string(chars, at)?;
                skip(chars, at);
                if chars.get(*at) != Some(&':') {
                    return None;
                }
                *at += 1;
                members.push((name, read_value(chars, at)?));
                skip(chars, at);
                *at += 1;
                match chars.get(*at - 1)? {
                    ',' => {}
                    '}' => return Some(Doc::Object(members)),
                    _ => return None,
                }
            }
        }
        _ => {
            let start = *at;
            while matches!(chars.get(*at), Some('0'..='9' | 'a'..='z' | 'E' | '+' | '-' | '.')) {
                *at += 1;
            }
            let word: String = chars[start..*at].iter().collect();
            match word.as_str() {
                "null" => Some(Doc::Null),
                "true" => Some(Doc::Bool(true)),
                "false" => Some(Doc::Bool(false)),
                _ => is_number(&word).then_some(Doc::Number(word)),
            }
        }
    }
}

fn is_number(word: &str) -> bool {
    let word = word.strip_prefix('-').unwrap_or(word);
    let (mantissa, exponent) = match word.split_once(['e', 'E']) {
        Some((m, e)) => (m, Some(e.strip_prefix(['+', '-']).unwrap_or(e))),
        None => (word, None),
    };
    let (int, frac) = match mantissa.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (mantissa, None),
    };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    digits(int) && (int == "0" || !int.starts_with('0')) && frac.is_none_or(digits) && exponent.is_none_or(digits)
}

fn read_string(chars: &[char], at: &mut usize) -> Option<String> {
    if chars.get(*at) != Some(&'"') {
        return None;
    }
    *at += 1;
    let mut units: Vec<u16> = vec![];
    loop {
        let c = *chars.get(*at)?;
        *at += 1;
        match c {
            '"' => return String::from_utf16(&units).ok(),
            '\0'..='\u{1f}' => return None,
            '\\' => {
                let c = *chars.get(*at)?;
                *at += 1;
                units.push(match c {
                    '"' | '\\' | '/' => c as u16,
                    'b' => 8,
                    'f' => 12,
                    'n' => 10,
                    'r' => 13,
                    't' => 9,
                    'u' => {
                        let hex: String = chars.get(*at..*at + 4)?.iter().collect();
                        *at += 4;
                        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                            return None;
                        }
                        u16::from_str_radix(&hex, 16).ok()?
                    }
                    _ => return None,
                });
            }
            c => units.extend(c.encode_utf16(&mut [0; 2]).iter()),
        }
    }
}

/// A number as sign, integer of any length, and power of ten.
pub fn parts(number: &str) -> (bool, String, i64) {
    let (negative, number) = match number.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, number),
    };
    let (mantissa, exponent) = number.split_once(['e', 'E']).unwrap_or((number, "0"));
    let exponent: i64 = exponent.parse().unwrap_or(if exponent.starts_with('-') { -(1 << 40) } else { 1 << 40 });
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{int}{frac}");
    let trimmed = digits.trim_end_matches('0');
    let power = exponent - frac.len() as i64 + (digits.len() - trimmed.len()) as i64;
    let digits = trimmed.trim_start_matches('0').to_string();
    if digits.is_empty() {
        (false, digits, 0)
    } else {
        (negative, digits, power)
    }
}

/// Compares two numbers exactly.
pub fn compare(a: &str, b: &str) -> Ordering {
    let ((an, ad, ap), (bn, bd, bp)) = (parts(a), parts(b));
    let sign = |negative: bool, digits: &str| {
        if digits.is_empty() {
            0
        } else if negative {
            -1
        } else {
            1
        }
    };
    let (sa, sb) = (sign(an, &ad), sign(bn, &bd));
    if sa != sb || sa == 0 {
        return sa.cmp(&sb);
    }
    let magnitude = (ad.len() as i64 + ap).cmp(&(bd.len() as i64 + bp)).then_with(|| {
        let len = ad.len().max(bd.len());
        format!("{ad:0<len$}").cmp(&format!("{bd:0<len$}"))
    });
    if sa < 0 {
        magnitude.reverse()
    } else {
        magnitude
    }
}

pub fn is_integer(number: &str) -> bool {
    parts(number).2 >= 0
}

/// Whether a double can hold it without becoming infinite.
pub fn is_finite(number: &str) -> bool {
    compare(number, "1.7976931348623157e308") != Ordering::Greater && compare(number, "-1.7976931348623157e308") != Ordering::Less
}

pub fn is_finite_throughout(doc: &Doc) -> bool {
    match doc {
        Doc::Number(n) => is_finite(n),
        Doc::Array(items) => items.iter().all(is_finite_throughout),
        Doc::Object(members) => members.iter().all(|(_, v)| is_finite_throughout(v)),
        _ => true,
    }
}

fn equal(a: &Doc, b: &Doc) -> bool {
    match (a, b) {
        (Doc::Number(a), Doc::Number(b)) => compare(a, b) == Ordering::Equal,
        (Doc::Array(a), Doc::Array(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| equal(a, b)),
        (Doc::Object(a), Doc::Object(b)) => a.len() == b.len() && a.iter().all(|(n, a)| b.iter().any(|(m, b)| n == m && equal(a, b))),
        _ => a == b,
    }
}

/// A validator for the keywords that the crate supports: those of Draft 7, and `prefixItems`.
pub struct Validator<'a> {
    pub root: &'a Schema,
    depth: Cell<usize>,
}

impl Validator<'_> {
    pub fn new(root: &Schema) -> Validator<'_> {
        Validator { root, depth: Cell::new(0) }
    }

    /// Whether a value conforms to a schema of the document; `None` if the question leads back to
    /// itself, and then Draft 7 has no answer.
    pub fn judge(&self, schema: &Schema, value: &Doc) -> Option<bool> {
        self.depth.set(0);
        let valid = self.valid(schema, value);
        (self.depth.get() < Self::CIRCULAR).then_some(valid)
    }

    /// Deeper than any question of these tests goes that has an answer.
    const CIRCULAR: usize = 200;

    fn valid(&self, schema: &Schema, value: &Doc) -> bool {
        // Once too deep it stays so, and everything returns.
        if self.depth.get() >= Self::CIRCULAR {
            return false;
        }
        self.depth.set(self.depth.get() + 1);
        let valid = self.check(schema, value);
        if self.depth.get() < Self::CIRCULAR {
            self.depth.set(self.depth.get() - 1);
        }
        valid
    }

    fn check(&self, schema: &Schema, value: &Doc) -> bool {
        let members = match schema {
            Schema::Bool(b) => return *b,
            Schema::Object(members) => members,
            _ => panic!("not a schema: {schema}"),
        };
        if let Some(to) = members.get("$ref") {
            // As later drafts have it: what stands next to a reference holds as well.
            let to = to.as_str().unwrap().strip_prefix('#').unwrap();
            if !self.valid(self.root.pointer(to).unwrap(), value) {
                return false;
            }
        }
        let get = |keyword: &str| members.get(keyword);
        let list = |keyword: &str| get(keyword).map(|v| v.as_array().unwrap());
        let is = |t: &Schema| match (t.as_str().unwrap(), value) {
            ("null", Doc::Null) | ("boolean", Doc::Bool(_)) | ("number", Doc::Number(_)) | ("string", Doc::String(_)) => true,
            ("array", Doc::Array(_)) | ("object", Doc::Object(_)) => true,
            ("integer", Doc::Number(n)) => is_integer(n),
            _ => false,
        };
        let type_ok = match get("type") {
            Some(Schema::Array(types)) => types.iter().any(is),
            Some(t) => is(t),
            None => true,
        };
        let constant_ok = get("const").is_none_or(|c| equal(&Doc::from_schema(c), value))
            && list("enum").is_none_or(|values| values.iter().any(|v| equal(&Doc::from_schema(v), value)));
        let combined_ok = list("allOf").is_none_or(|all| all.iter().all(|s| self.valid(s, value)))
            && list("anyOf").is_none_or(|any| any.iter().any(|s| self.valid(s, value)))
            && list("oneOf").is_none_or(|one| one.iter().filter(|s| self.valid(s, value)).count() == 1)
            && get("not").is_none_or(|s| !self.valid(s, value));
        let size = |keyword: &str, default: usize| get(keyword).map_or(default, |n| n.as_f64().unwrap() as usize);
        let kind_ok = match value {
            Doc::Number(n) => {
                [("minimum", Ordering::Less), ("maximum", Ordering::Greater), ("exclusiveMinimum", Ordering::Less), ("exclusiveMaximum", Ordering::Greater)]
                    .iter()
                    .all(|(keyword, wrong)| {
                        get(keyword).is_none_or(|bound| {
                            let ordering = compare(n, &bound.to_string());
                            ordering != *wrong && !(keyword.starts_with("exclusive") && ordering == Ordering::Equal)
                        })
                    })
            }
            Doc::String(s) => (size("minLength", 0)..=size("maxLength", usize::MAX)).contains(&s.chars().count()),
            Doc::Array(items) => {
                let (first, others) = match (get("prefixItems"), get("items")) {
                    (Some(first), others) => (first.as_array(), others.or(get("additionalItems"))),
                    (None, Some(Schema::Array(first))) => (Some(first), get("additionalItems")),
                    (None, each) => (None, each),
                };
                let of = |i: usize| first.and_then(|first| first.get(i)).or(others);
                let each_ok = items.iter().enumerate().all(|(i, item)| of(i).is_none_or(|s| self.valid(s, item)));
                each_ok && (size("minItems", 0)..=size("maxItems", usize::MAX)).contains(&items.len())
            }
            Doc::Object(own) => {
                let declared = get("properties").map(|p| p.as_object().unwrap());
                let each_ok = own.iter().all(|(name, v)| match declared.and_then(|d| d.get(name)) {
                    Some(schema) => self.valid(schema, v),
                    None => get("additionalProperties").is_none_or(|s| self.valid(s, v)),
                });
                let names_ok = get("propertyNames").is_none_or(|s| own.iter().all(|(name, _)| self.valid(s, &Doc::String(name.clone()))));
                let has = |name: &Schema| own.iter().any(|(n, _)| n == name.as_str().unwrap());
                each_ok && names_ok && list("required").is_none_or(|names| names.iter().all(has))
            }
            _ => true,
        };
        type_ok && constant_ok && combined_ok && kind_ok
    }
}

/// What the crate must say about a text, for a schema and [`GrammarOptions::complete`]; `None` if
/// the schema does not say.
pub fn should_accept(schema: &Schema, text: &[u8]) -> Option<bool> {
    let Some(doc) = read(text) else { return Some(false) };
    let conforms = Validator::new(schema).judge(schema, &doc)?;
    Some(conforms && is_finite_throughout(&doc) && doc.names_are_unique())
}

pub fn state(schema: &Schema, options: &GrammarOptions) -> GrammarState {
    let grammar = Grammar::json_schema(&schema.to_string(), options).unwrap_or_else(|e| panic!("{e}: {schema}"));
    GrammarState::new(&Arc::new(grammar))
}

/// Whether the state accepts the whole text.
pub fn accepts(state: &GrammarState, text: &[u8]) -> bool {
    let mut s = state.fork();
    s.advance(text) && s.end()
}

/// Whether the grammar accepts a text, which must not depend on how it is cut: it is given whole,
/// byte by byte, and in two pieces cut at every place.
#[track_caller]
pub fn takes(grammar: &Arc<Grammar>, text: &[u8]) -> bool {
    let start = GrammarState::new(grammar);
    let whole = accepts(&start, text);
    let mut s = start.fork();
    assert_eq!(text.iter().all(|b| s.advance(&[*b])) && s.end(), whole, "byte by byte: {}", text.escape_ascii());
    for cut in 0..=text.len() {
        let mut s = start.fork();
        let (before, after) = text.split_at(cut);
        assert_eq!(s.advance(before) && s.advance(after) && s.end(), whole, "cut at {cut}: {}", text.escape_ascii());
    }
    whole
}

/// Checks that a schema lets through the texts in `good` and none of those in `bad`. The validator
/// must be of the same opinion.
#[track_caller]
pub fn check(schema: &str, good: &[&str], bad: &[&str]) {
    let parsed: Schema = serde_json::from_str(schema).unwrap_or_else(|e| panic!("{e}: {schema}"));
    for text in good.iter().chain(bad) {
        assert_eq!(should_accept(&parsed, text.as_bytes()), Some(!bad.contains(text)), "the validator on {text} for {schema}");
    }
    check_with(&GrammarOptions::complete(), schema, good, bad);
}

/// The same for some options, and without the validator: it knows nothing of them.
#[track_caller]
pub fn check_with(options: &GrammarOptions, schema: &str, good: &[&str], bad: &[&str]) {
    let grammar = Arc::new(Grammar::json_schema(schema, options).unwrap_or_else(|e| panic!("{e}: {schema}")));
    for text in good.iter().chain(bad) {
        assert_eq!(takes(&grammar, text.as_bytes()), !bad.contains(text), "{text} for {schema}");
    }
}

/// Names and strings that share prefixes, need escapes, and have characters of 1 to 4 bytes.
pub const WORDS: [&str; 16] = ["a", "ab", "abc", "b", "name", "names", "n", "", "é", "è", "€", "😀", "😁x", "a\"b", "a\\", "\n"];

pub const NUMBERS: [&str; 24] =
    ["0", "1", "2", "3", "5", "7", "9", "10", "12", "20", "99", "100", "101", "-1", "-2", "-10", "0.5", "0.25", "-0.5", "1.5", "2.75", "9.99", "1000", "-99.5"];

fn number(rng: &mut Rng) -> Schema {
    serde_json::from_str(rng.pick::<&str>(&NUMBERS)).unwrap()
}

fn scalar(rng: &mut Rng) -> Schema {
    match rng.below(6) {
        0 => Schema::Null,
        1 => json!(rng.one_in(2)),
        2 | 3 => number(rng),
        _ => json!(rng.pick(&WORDS)),
    }
}

/// A random constant, containers included.
pub fn constant(rng: &mut Rng, depth: usize) -> Schema {
    match rng.below(10) {
        0 if depth > 0 => (0..rng.below(3)).map(|_| constant(rng, depth - 1)).collect(),
        1 if depth > 0 => (0..rng.below(3)).map(|_| (rng.pick(&WORDS).to_string(), constant(rng, depth - 1))).collect(),
        _ => scalar(rng),
    }
}

/// A random schema of supported keywords. `definitions` of them, if any, can be referred to.
pub fn schema(rng: &mut Rng, depth: usize, definitions: usize) -> Schema {
    if definitions > 0 && rng.one_in(8) {
        let mut s = json!({"$ref": format!("#/definitions/d{}", rng.below(definitions))});
        if depth > 0 && rng.one_in(4) {
            if let Schema::Object(beside) = schema(rng, depth - 1, 0) {
                beside.into_iter().for_each(|(keyword, value)| s[keyword] = value);
            }
        }
        return s;
    }
    if depth == 0 || rng.one_in(12) {
        return match rng.below(8) {
            0 => json!({}),
            1 => json!({"type": "integer"}),
            2 => json!({"type": ["string", "null"]}),
            3 => json!({"const": constant(rng, 1)}),
            4 => json!({"type": "boolean"}),
            5 => json!({"type": "string"}),
            6 => json!({"type": "number"}),
            _ => json!({"enum": (0..1 + rng.below(4)).map(|_| constant(rng, 1)).collect::<Vec<_>>()}),
        };
    }
    let mut s = serde_json::Map::new();
    let mut set = |keyword: &str, value: Schema| drop(s.insert(keyword.into(), value));
    match rng.below(12) {
        0..=3 => {
            if !rng.one_in(6) {
                set("type", json!("object"));
            }
            let names: Vec<&str> = (0..rng.below(5)).map(|_| *rng.pick(&WORDS)).collect();
            if !names.is_empty() || rng.one_in(3) {
                set("properties", names.iter().map(|n| (n.to_string(), schema(rng, depth - 1, definitions))).collect());
            }
            let mut required: Vec<&str> = names.into_iter().filter(|_| rng.one_in(2)).collect();
            if rng.one_in(6) {
                required.push(rng.pick::<&str>(&WORDS));
            }
            required.sort_unstable();
            required.dedup();
            if !required.is_empty() {
                set("required", json!(required));
            }
            match rng.below(4) {
                0 | 1 => set("additionalProperties", json!(false)),
                2 => set("additionalProperties", schema(rng, depth - 1, definitions)),
                _ => {}
            }
        }
        4 | 5 => {
            if !rng.one_in(6) {
                set("type", json!("array"));
            }
            match rng.below(4) {
                0 => {
                    set("items", (0..rng.below(4)).map(|_| schema(rng, depth - 1, definitions)).collect());
                    if rng.one_in(2) {
                        set("additionalItems", if rng.one_in(2) { json!(false) } else { schema(rng, depth - 1, definitions) });
                    }
                }
                1 => {}
                _ => set("items", schema(rng, depth - 1, definitions)),
            }
            let least = rng.below(3);
            if rng.one_in(2) {
                set("minItems", json!(least));
            }
            if rng.one_in(2) {
                set("maxItems", json!(least + rng.below(3)));
            }
        }
        6 => {
            set("type", if rng.one_in(3) { json!(["string", "integer"]) } else { json!("string") });
            let least = rng.below(4);
            if rng.one_in(2) {
                set("minLength", json!(least));
            }
            if rng.one_in(2) {
                set("maxLength", json!(least + rng.below(4)));
            }
        }
        7 => {
            set("type", json!(if rng.one_in(2) { "integer" } else { "number" }));
            let mut bounds = [number(rng), number(rng)];
            bounds.sort_by(|a, b| compare(&a.to_string(), &b.to_string()));
            let [lo, hi] = bounds;
            if !rng.one_in(3) {
                set(if rng.one_in(3) { "exclusiveMinimum" } else { "minimum" }, lo);
            }
            if !rng.one_in(3) {
                set(if rng.one_in(3) { "exclusiveMaximum" } else { "maximum" }, hi);
            }
        }
        8 => set("enum", (0..1 + rng.below(6)).map(|_| constant(rng, 2)).collect()),
        kind => {
            let branches: Vec<Schema> = (0..1 + rng.below(3)).map(|_| schema(rng, depth - 1, definitions)).collect();
            set(["anyOf", "oneOf", "allOf"][kind - 9], json!(branches));
            // Assertions around the choice.
            if rng.one_in(2) {
                if let Schema::Object(around) = schema(rng, depth - 1, definitions) {
                    for (keyword, value) in around.into_iter().filter(|(keyword, _)| keyword != "$ref") {
                        s.entry(keyword).or_insert(value);
                    }
                }
            }
        }
    }
    Schema::Object(s)
}

/// A random schema document, with definitions that may refer to each other.
pub fn document(rng: &mut Rng) -> Schema {
    let definitions = if rng.one_in(2) { 1 + rng.below(3) } else { 0 };
    let mut root = schema(rng, 3, definitions);
    if definitions > 0 {
        if let Schema::Object(members) = &mut root {
            let of = (0..definitions).map(|i| (format!("d{i}"), schema(rng, 2, definitions))).collect();
            members.insert("definitions".into(), of);
        }
    }
    root
}

/// A random value that has a fair chance to conform to the schema.
pub fn value(rng: &mut Rng, root: &Schema, schema: &Schema, depth: usize) -> Doc {
    let any = |rng: &mut Rng| Doc::from_schema(&constant(rng, 1));
    let Schema::Object(s) = schema else { return any(rng) };
    if depth == 0 {
        return any(rng);
    }
    if let Some(to) = s.get("$ref") {
        let to = root.pointer(&to.as_str().unwrap()[1..]).unwrap();
        return value(rng, root, to, depth - 1);
    }
    if let Some(constant) = s.get("const") {
        return Doc::from_schema(constant);
    }
    if let Some(values) = s.get("enum") {
        return Doc::from_schema(rng.pick(values.as_array().unwrap()));
    }
    for keyword in ["anyOf", "oneOf", "allOf"] {
        if let Some(branches) = s.get(keyword) {
            if s.len() == 1 || rng.one_in(2) {
                let branch = rng.pick(branches.as_array().unwrap());
                return value(rng, root, branch, depth - 1);
            }
        }
    }
    let kind = match s.get("type") {
        Some(Schema::Array(types)) => rng.pick(types).as_str().unwrap(),
        Some(t) => t.as_str().unwrap(),
        None if s.contains_key("properties") || s.contains_key("required") || s.contains_key("additionalProperties") => "object",
        None if s.contains_key("items") || s.contains_key("minItems") || s.contains_key("maxItems") => "array",
        None if s.contains_key("minLength") || s.contains_key("maxLength") => "string",
        None if s.contains_key("minimum") || s.contains_key("maximum") => "number",
        None => return any(rng),
    };
    let size = |keyword: &str, default: usize| s.get(keyword).map_or(default, |n| n.as_f64().unwrap() as usize);
    match kind {
        "null" => Doc::Null,
        "boolean" => Doc::Bool(rng.one_in(2)),
        "integer" | "number" => {
            let bound = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"].iter().filter_map(|k| s.get(*k)).map(|b| b.to_string());
            let bounds: Vec<String> = bound.collect();
            let base = if bounds.is_empty() || rng.one_in(2) { rng.pick(&NUMBERS).to_string() } else { rng.pick(&bounds).clone() };
            let near = base.parse::<f64>().unwrap() + *rng.pick(&[0.0, 0.0, 1.0, -1.0, 0.5, 0.01, -0.01]);
            Doc::Number(if kind == "integer" && rng.one_in(2) { format!("{}", near.round()) } else { format!("{}", (near * 1000.0).round() / 1000.0) })
        }
        "string" => {
            let least = size("minLength", 0);
            let len = least + rng.below(size("maxLength", least + 6).max(least) - least + 1);
            Doc::String((0..len).map(|_| *rng.pick(&['a', 'b', 'n', ' ', '"', '\\', 'é', '€', '😀', '\n', '\u{1}', '/', '\u{7f}', '0'])).collect())
        }
        "array" => {
            let least = size("minItems", 0);
            let len = least + rng.below(size("maxItems", least + 3).max(least) - least + 1);
            let free = json!({});
            let item = |i: usize| match s.get("items") {
                Some(Schema::Array(schemas)) => schemas.get(i).or(s.get("additionalItems")).unwrap_or(&free),
                Some(schema) => schema,
                None => &free,
            };
            Doc::Array((0..len).map(|i| value(rng, root, item(i), depth - 1)).collect())
        }
        _ => {
            let empty = serde_json::Map::new();
            let declared = s.get("properties").map_or(&empty, |p| p.as_object().unwrap());
            let required: Vec<&str> = s.get("required").map_or(vec![], |r| r.as_array().unwrap().iter().map(|n| n.as_str().unwrap()).collect());
            let free = json!({});
            let extra = s.get("additionalProperties").unwrap_or(&free);
            let mut names: Vec<&str> = declared.keys().map(String::as_str).filter(|_| !rng.one_in(3)).collect();
            names.extend(required.iter().copied().filter(|_| !rng.one_in(20)));
            if *extra != json!(false) || rng.one_in(10) {
                names.extend((0..rng.below(3)).map(|_| *rng.pick(&WORDS)));
            }
            names.sort_unstable();
            names.dedup();
            rng.shuffle(&mut names);
            Doc::Object(names.iter().map(|n| (n.to_string(), value(rng, root, declared.get(*n).unwrap_or(extra), depth - 1))).collect())
        }
    }
}

/// Changes something in a value, so that it may no longer conform.
pub fn mutate(rng: &mut Rng, doc: &mut Doc) {
    match doc {
        Doc::Array(items) if !items.is_empty() && !rng.one_in(3) => match rng.below(4) {
            0 => drop(items.remove(rng.below(items.len()))),
            1 => items.push(items[rng.below(items.len())].clone()),
            _ => {
                let i = rng.below(items.len());
                mutate(rng, &mut items[i]);
            }
        },
        Doc::Object(members) if !members.is_empty() && !rng.one_in(3) => {
            let i = rng.below(members.len());
            match rng.below(5) {
                0 => drop(members.remove(i)),
                1 => members[i].0 = rng.pick(&WORDS).to_string(),
                2 => members.push((rng.pick(&WORDS).to_string(), Doc::from_schema(&constant(rng, 1)))),
                _ => mutate(rng, &mut members[i].1),
            }
        }
        Doc::String(s) if rng.one_in(2) => s.push(*rng.pick(&['a', '😀', '"'])),
        Doc::String(s) if rng.one_in(2) => drop(s.pop()),
        Doc::Number(n) if n.parse::<f64>().unwrap().is_finite() && rng.one_in(2) => {
            *n = format!("{}", n.parse::<f64>().unwrap() + *rng.pick(&[0.001, -0.001, 1.0, -1.0, 10.0]))
        }
        _ => *doc = Doc::from_schema(&constant(rng, 1)),
    }
}

/// One of the many texts of a value.
pub fn write(rng: &mut Rng, doc: &Doc, out: &mut Vec<u8>) {
    space(rng, out);
    match doc {
        Doc::Null => out.extend(b"null"),
        Doc::Bool(b) => out.extend(b.to_string().bytes()),
        Doc::Number(n) => out.extend(write_number(rng, n).bytes()),
        Doc::String(s) => write_string(rng, s, out),
        Doc::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write(rng, item, out);
            }
            space(rng, out);
            out.push(b']');
        }
        Doc::Object(members) => {
            out.push(b'{');
            for (i, (name, v)) in members.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                space(rng, out);
                write_string(rng, name, out);
                space(rng, out);
                out.push(b':');
                write(rng, v, out);
            }
            space(rng, out);
            out.push(b'}');
        }
    }
    space(rng, out);
}

fn space(rng: &mut Rng, out: &mut Vec<u8>) {
    while rng.one_in(6) {
        out.push(*rng.pick(b" \t\n\r"));
    }
}

fn write_number(rng: &mut Rng, n: &str) -> String {
    let (negative, digits, power) = parts(n);
    let sign = if negative { "-" } else { "" };
    if digits.is_empty() {
        return rng.pick(&["0", "0.0", "-0", "0e5", "0.00E-3", "-0.0"]).to_string();
    }
    match rng.below(4) {
        // Another power of ten.
        0 => format!("{sign}{digits}{}{}{power}", rng.pick(&["e", "E"]), if power >= 0 { *rng.pick(&["", "+", "00", "+0"]) } else { "" }),
        1 => {
            let rest = if digits.len() > 1 { &digits[1..] } else { "0" };
            format!("{sign}{}.{rest}e{}", &digits[..1], power + digits.len() as i64 - 1)
        }
        _ => {
            // No exponent, perhaps more zeros.
            let mut text = if power >= 0 {
                format!("{digits}{}", "0".repeat(power as usize))
            } else {
                let point = digits.len() as i64 + power;
                if point > 0 {
                    format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
                } else {
                    format!("0.{}{digits}", "0".repeat(-point as usize))
                }
            };
            if rng.one_in(4) {
                text += if text.contains('.') { "00" } else { ".0" };
            }
            format!("{sign}{text}")
        }
    }
}

pub fn write_string(rng: &mut Rng, s: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    let plain = rng.one_in(2);
    for c in s.chars() {
        let short = match c {
            '"' => Some("\\\""),
            '\\' => Some("\\\\"),
            '\u{8}' => Some("\\b"),
            '\u{c}' => Some("\\f"),
            '\n' => Some("\\n"),
            '\r' => Some("\\r"),
            '\t' => Some("\\t"),
            _ => None,
        };
        let must = short.is_some() || c < ' ';
        if must || !plain && rng.one_in(4) {
            match short {
                Some(short) if !rng.one_in(3) => out.extend(short.bytes()),
                _ if c == '/' && rng.one_in(2) => out.extend(b"\\/"),
                _ => {
                    for unit in c.encode_utf16(&mut [0; 2]) {
                        let hex = if rng.one_in(2) { format!("\\u{unit:04x}") } else { format!("\\u{unit:04X}") };
                        out.extend(hex.bytes());
                    }
                }
            }
        } else {
            out.extend(c.encode_utf8(&mut [0; 4]).bytes());
        }
    }
    out.push(b'"');
}

/// Cuts a text into pieces at random places, in the middle of characters and escapes too.
pub fn cut<'t>(rng: &mut Rng, text: &'t [u8]) -> Vec<&'t [u8]> {
    let mut pieces = vec![];
    let mut rest = text;
    while !rest.is_empty() {
        let (piece, after) = rest.split_at((1 + rng.below(7)).min(rest.len()));
        pieces.push(piece);
        rest = after;
    }
    pieces
}

/// Calls `f` with every list of `len` of the `parts`.
pub fn every_list<'p>(parts: &[&'p [u8]], len: usize, f: &mut impl FnMut(&[&'p [u8]])) {
    let mut at = vec![0; len];
    loop {
        f(&at.iter().map(|i| parts[*i]).collect::<Vec<_>>());
        let Some(last) = at.iter().rposition(|i| i + 1 < parts.len()) else { return };
        at[last] += 1;
        at[last + 1..].fill(0);
    }
}

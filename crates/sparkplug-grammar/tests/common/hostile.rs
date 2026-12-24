//! Schemas as a stranger may send them, and a judge of values that shares no code with the crate.
//!
//! The schemas of [`common`](crate::common) are made of `serde_json` values, which have no duplicate
//! names, no number of thirty digits and one spelling for each. These are [`Doc`]s and are written
//! with any escapes, exponents and spaces; they have references into odd places, names that need care
//! in a pointer, repeated keywords, and now and then something that is no schema at all.
#![allow(dead_code)]

use crate::common::*;
use std::cmp::Ordering;

/// Names that are hard on pointers, on tries and on tables of names.
pub const NAMES: [&str; 26] = [
    "a",
    "b",
    "ab",
    "abc",
    "",
    "a/b",
    "a~b",
    "~1",
    "%41",
    "0",
    "00",
    "-1",
    "$ref",
    "type",
    "\u{0}",
    "\u{1f}",
    "\u{7f}",
    "\u{2028}",
    "\u{ffff}",
    "\u{10ffff}",
    "é",
    "e\u{301}",
    "😀",
    "\"",
    "\\",
    " ",
];

pub const FAR: [&str; 28] = [
    "0",
    "-0",
    "0.0",
    "1",
    "-1",
    "1.0",
    "10",
    "1e1",
    "0.1",
    "-0.1",
    "1e-7",
    "100",
    "255",
    "256",
    "1.5",
    "2.50",
    "9007199254740993",
    "18446744073709551616",
    "123456789012345678901234567890",
    "0.1000000000000000000000001",
    "-99999999999999999999.5",
    "1e308",
    "1.7976931348623157e308",
    "1.7976931348623158e308",
    "5e-324",
    "1e-400",
    "1e400",
    "-1e9999",
];

fn text(rng: &mut Rng) -> String {
    match rng.below(12) {
        0 => rng.pick(&NAMES).repeat(1 + rng.below(20)),
        1 | 2 => format!("{}{}", rng.pick(&NAMES), rng.pick(&NAMES)),
        3..=5 => rng.pick(&WORDS).to_string(),
        _ => rng.pick(&NAMES).to_string(),
    }
}

pub fn number(rng: &mut Rng) -> String {
    match rng.below(5) {
        0 => rng.pick(&FAR).to_string(),
        1 => rng.pick(&NUMBERS).to_string(),
        _ => {
            let digits: String = (0..1 + rng.below(5)).map(|_| (b'0' + rng.below(10) as u8) as char).collect();
            let digits = digits.trim_start_matches('0');
            let digits = if digits.is_empty() { "0" } else { digits };
            format!("{}{digits}e{}", if rng.one_in(3) { "-" } else { "" }, rng.below(9) as i64 - 6)
        }
    }
}

pub fn constant(rng: &mut Rng, depth: usize) -> Doc {
    match rng.below(12) {
        0 | 1 if depth > 0 => Doc::Array((0..rng.below(4)).map(|_| constant(rng, depth - 1)).collect()),
        2 | 3 if depth > 0 => {
            let mut members: Vec<(String, Doc)> = vec![];
            for _ in 0..rng.below(4) {
                let name = text(rng);
                if members.iter().all(|(n, _)| *n != name) {
                    members.push((name, constant(rng, depth - 1)));
                }
            }
            Doc::Object(members)
        }
        4 => Doc::Null,
        5 => Doc::Bool(rng.one_in(2)),
        6..=8 => Doc::Number(number(rng)),
        _ => Doc::String(text(rng)),
    }
}

fn string(s: &str) -> Doc {
    Doc::String(s.into())
}

/// A count as somebody may write it.
fn count(rng: &mut Rng, n: usize) -> Doc {
    Doc::Number(match rng.below(6) {
        0 => format!("{n}.0"),
        1 => format!("{n}0e-1"),
        2 if n == 0 => "-0".into(),
        3 if rng.one_in(20) => rng.pick(&["4294967295", "4294967296", "1e30", "99999999999999999999999"]).to_string(),
        _ => n.to_string(),
    })
}

/// Makes random schemas.
pub struct Maker {
    pub rng: Rng,
    /// How many definitions there are to refer to.
    definitions: usize,
    /// One schema in so many has something in it that is none; 0: none has.
    bad_one_in: usize,
    /// Whether this one has.
    pub bad: bool,
}

impl Maker {
    pub fn new(rng: Rng, bad_one_in: usize) -> Maker {
        Maker { rng, definitions: 0, bad_one_in, bad: false }
    }

    pub fn document(&mut self) -> Doc {
        self.bad = false;
        self.definitions = if self.rng.one_in(2) { 1 + self.rng.below(3) } else { 0 };
        let mut root = self.schema(3);
        let definitions = (0..self.definitions).map(|i| (format!("d{}{i}", NAMES[i % 13]), self.schema(2))).collect();
        if self.definitions > 0 {
            match &mut root {
                Doc::Object(members) => members.push(("$defs".into(), Doc::Object(definitions))),
                other => *other = Doc::Object(vec![("$defs".into(), Doc::Object(definitions))]),
            }
        }
        if self.bad_one_in > 0 && self.rng.one_in(self.bad_one_in) {
            self.bad = true;
            self.spoil(&mut root);
        }
        root
    }

    /// Puts something in it that does not belong there.
    fn spoil(&mut self, doc: &mut Doc) {
        let rng = &mut self.rng;
        match doc {
            Doc::Array(items) if !items.is_empty() && !rng.one_in(4) => {
                let i = rng.below(items.len());
                self.spoil(&mut items[i])
            }
            Doc::Object(members) if !members.is_empty() && !rng.one_in(4) => {
                let i = rng.below(members.len());
                if rng.one_in(6) {
                    const WORDS: [&str; 12] =
                        ["pattern", "not", "if", "multipleOf", "contains", "$ref", "$id", "uniqueItems", "minProperties", "patternProperties", "enum", "items"];
                    members[i].0 = rng.pick(&WORDS).to_string();
                } else {
                    self.spoil(&mut members[i].1)
                }
            }
            _ => *doc = constant(rng, 2),
        }
    }

    fn reference(&mut self) -> Doc {
        if self.definitions == 0 {
            return string("#");
        }
        let i = self.rng.below(self.definitions);
        let name = format!("d{}{i}", NAMES[i % 13]).replace('~', "~0").replace('/', "~1");
        let mut to = String::from("#/$defs/");
        for b in name.bytes() {
            if b == b'%' || b >= 0x80 || self.rng.one_in(8) {
                to += &format!("%{b:02X}");
            } else {
                to.push(b as char);
            }
        }
        Doc::String(to)
    }

    fn schemas(&mut self, depth: usize) -> Doc {
        Doc::Array((0..1 + self.rng.below(3)).map(|_| self.schema(depth)).collect())
    }

    pub fn schema(&mut self, depth: usize) -> Doc {
        if self.rng.one_in(12) {
            return Doc::Bool(!self.rng.one_in(3));
        }
        let mut s: Vec<(String, Doc)> = vec![];
        let kinds = if depth == 0 { 5 } else { 10 };
        let groups = if self.rng.one_in(3) { 2 } else { 1 };
        for _ in 0..groups {
            match self.rng.below(kinds) {
                0 => {
                    const TYPES: [&str; 7] = ["null", "boolean", "number", "string", "array", "object", "integer"];
                    let mut types: Vec<Doc> = (0..1 + self.rng.below(3)).map(|_| string(self.rng.pick::<&str>(&TYPES))).collect();
                    s.push(("type".into(), if types.len() == 1 && self.rng.one_in(2) { types.remove(0) } else { Doc::Array(types) }));
                }
                1 => {
                    let mut bounds = [number(&mut self.rng), number(&mut self.rng), number(&mut self.rng)];
                    bounds.sort_by(|a, b| compare(a, b));
                    let [lo, middle, hi] = bounds;
                    if !self.rng.one_in(4) {
                        s.push((if self.rng.one_in(3) { "exclusiveMinimum" } else { "minimum" }.into(), Doc::Number(lo)));
                    }
                    if !self.rng.one_in(4) {
                        s.push((if self.rng.one_in(3) { "exclusiveMaximum" } else { "maximum" }.into(), Doc::Number(hi)));
                    }
                    if self.rng.one_in(6) {
                        s.push((self.rng.pick(&["exclusiveMinimum", "minimum", "maximum"]).to_string(), Doc::Number(middle)));
                    }
                    if !self.rng.one_in(3) {
                        s.push(("type".into(), string(if self.rng.one_in(2) { "integer" } else { "number" })));
                    }
                }
                2 => {
                    let least = self.rng.below(4);
                    let most = least + self.rng.below(4);
                    if self.rng.one_in(2) {
                        s.push(("minLength".into(), count(&mut self.rng, least)));
                    }
                    if self.rng.one_in(2) {
                        s.push(("maxLength".into(), count(&mut self.rng, most)));
                    }
                    if self.rng.one_in(2) {
                        s.push(("type".into(), string("string")));
                    }
                }
                3 => s.push(("const".into(), constant(&mut self.rng, 2))),
                4 => s.push(("enum".into(), Doc::Array((0..self.rng.below(6)).map(|_| constant(&mut self.rng, 2)).collect()))),
                5 => {
                    let mut members: Vec<(String, Doc)> = vec![];
                    for _ in 0..self.rng.below(4) {
                        let name = text(&mut self.rng);
                        // Of two with one name the last counts.
                        if members.iter().all(|(n, _)| *n != name) || self.rng.one_in(8) {
                            members.push((name, self.schema(depth - 1)));
                        }
                    }
                    let required = (0..self.rng.below(3)).map(|_| match members.len() {
                        0 => string(self.rng.pick::<&str>(&NAMES)),
                        n => string(&members[self.rng.below(n)].0),
                    });
                    let required = Doc::Array(required.collect());
                    s.push(("properties".into(), Doc::Object(members)));
                    if self.rng.one_in(2) {
                        s.push(("required".into(), required));
                    }
                    if self.rng.one_in(2) {
                        s.push(("additionalProperties".into(), self.schema(depth - 1)));
                    }
                    if self.rng.one_in(2) {
                        s.push(("type".into(), string("object")));
                    }
                }
                // Not twice: a list of `items` beside `prefixItems` is no schema.
                6 if s.iter().all(|(word, _)| word != "items") => {
                    let each = if self.rng.one_in(2) { self.schema(depth - 1) } else { self.schemas(depth - 1) };
                    if let (Doc::Array(_), true) = (&each, self.rng.one_in(2)) {
                        s.push(("prefixItems".into(), each));
                        s.push(("items".into(), self.schema(depth - 1)));
                    } else {
                        s.push(("items".into(), each));
                        if self.rng.one_in(3) {
                            s.push(("additionalItems".into(), self.schema(depth - 1)));
                        }
                    }
                    let least = self.rng.below(3);
                    if self.rng.one_in(2) {
                        s.push(("minItems".into(), count(&mut self.rng, least)));
                    }
                    if self.rng.one_in(2) {
                        let most = least + self.rng.below(3);
                        s.push(("maxItems".into(), count(&mut self.rng, most)));
                    }
                }
                7 => s.push((self.rng.pick(&["allOf", "anyOf", "oneOf"]).to_string(), self.schemas(depth - 1))),
                6 | 8 => s.push(("$ref".into(), self.reference())),
                _ => {
                    let listed = (0..1 + self.rng.below(3)).map(|_| Doc::String(text(&mut self.rng))).collect();
                    s.push(("propertyNames".into(), Doc::Object(vec![("enum".into(), Doc::Array(listed))])));
                }
            }
        }
        // The second time that a keyword comes it counts, unless this is one that has been said to be fine.
        if self.rng.one_in(20) && !s.is_empty() {
            let i = self.rng.below(s.len());
            let nonsense = (s[i].0.clone(), constant(&mut self.rng, 1));
            s.insert(self.rng.below(i + 1), nonsense);
        }
        Doc::Object(s)
    }
}

/// The member that counts, of those with this name.
pub fn get<'a>(doc: &'a Doc, name: &str) -> Option<&'a Doc> {
    let Doc::Object(members) = doc else { return None };
    members.iter().rev().find(|(n, _)| n == name).map(|(_, v)| v)
}

/// The members that count, at the places where their names come first.
pub fn unique(members: &[(String, Doc)]) -> Vec<(&str, &Doc)> {
    let mut all: Vec<(&str, &Doc)> = vec![];
    for (name, value) in members {
        match all.iter_mut().find(|(n, _)| n == name) {
            Some(at) => at.1 = value,
            None => all.push((name, value)),
        }
    }
    all
}

fn items(doc: Option<&Doc>) -> Option<&[Doc]> {
    match doc {
        Some(Doc::Array(items)) => Some(items),
        Some(other) => panic!("a list: {other:?}"),
        None => None,
    }
}

pub fn referred<'a>(root: &'a Doc, to: &str) -> &'a Doc {
    let mut bytes = vec![];
    let mut rest = to.strip_prefix('#').expect("a fragment").bytes();
    while let Some(b) = rest.next() {
        if b == b'%' {
            let hex = [rest.next().unwrap(), rest.next().unwrap()];
            bytes.push(u8::from_str_radix(std::str::from_utf8(&hex).unwrap(), 16).unwrap());
        } else {
            bytes.push(b);
        }
    }
    let path = String::from_utf8(bytes).unwrap();
    path.split('/').skip(1).fold(root, |at, key| get(at, &key.replace("~1", "/").replace("~0", "~")).expect("a definition"))
}

/// Equal as JSON Schema has it.
pub fn equal(a: &Doc, b: &Doc) -> bool {
    match (a, b) {
        (Doc::Number(a), Doc::Number(b)) => compare(a, b) == Ordering::Equal,
        (Doc::Array(a), Doc::Array(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| equal(a, b)),
        (Doc::Object(a), Doc::Object(b)) => {
            let (a, b) = (unique(a), unique(b));
            a.len() == b.len() && a.iter().all(|(n, a)| b.iter().any(|(m, b)| n == m && equal(a, b)))
        }
        _ => a == b,
    }
}

/// Deeper than any question here goes that has an answer.
const CIRCULAR: usize = 120;

/// Whether a value conforms, by the words of JSON Schema and nothing else; `None` if the question leads
/// back to itself.
pub fn conforms(root: &Doc, schema: &Doc, value: &Doc, depth: usize) -> Option<bool> {
    if depth > CIRCULAR {
        return None;
    }
    let below = |schema: &Doc, value: &Doc| conforms(root, schema, value, depth + 1);
    let all = |answers: &mut dyn Iterator<Item = Option<bool>>| {
        // All of them are asked, so that a circle is found wherever it is, and none behind the first one that
        // goes in a circle: two such in every list are 2^120 questions.
        let mut yes = 0;
        for answer in answers {
            yes += answer? as usize;
        }
        Some(yes)
    };
    if let Doc::Bool(any) = schema {
        return Some(*any);
    }
    let of = |name: &str| get(schema, name);
    let mut good = true;
    if let Some(Doc::String(to)) = of("$ref") {
        good &= below(referred(root, to), value)?;
    }
    let is = |kind: &Doc| match (kind, value) {
        (Doc::String(kind), value) => match (kind.as_str(), value) {
            ("null", Doc::Null) | ("boolean", Doc::Bool(_)) | ("number", Doc::Number(_)) => true,
            ("string", Doc::String(_)) | ("array", Doc::Array(_)) | ("object", Doc::Object(_)) => true,
            ("integer", Doc::Number(n)) => is_integer(n),
            _ => false,
        },
        _ => panic!("a type: {kind:?}"),
    };
    match of("type") {
        Some(Doc::Array(kinds)) => good &= kinds.iter().any(is),
        Some(kind) => good &= is(kind),
        None => {}
    }
    good &= of("const").is_none_or(|c| equal(c, value));
    good &= items(of("enum")).is_none_or(|values| values.iter().any(|v| equal(v, value)));
    for (word, passes) in [("allOf", (|n, of| n == of) as fn(usize, usize) -> bool), ("anyOf", |n, _| n > 0), ("oneOf", |n, _| n == 1)] {
        if let Some(schemas) = items(of(word)) {
            good &= passes(all(&mut schemas.iter().map(|s| below(s, value)))?, schemas.len());
        }
    }
    let within = |n: usize, least: &str, most: &str| {
        let than = |word: &str, wrong: Ordering| match of(word) {
            Some(Doc::Number(limit)) => compare(&n.to_string(), limit) != wrong,
            Some(other) => panic!("a count: {other:?}"),
            None => true,
        };
        than(least, Ordering::Less) && than(most, Ordering::Greater)
    };
    match value {
        Doc::Number(n) => {
            let versus = |word: &str| match of(word) {
                Some(Doc::Number(limit)) => Some(compare(n, limit)),
                Some(other) => panic!("a bound: {other:?}"),
                None => None,
            };
            good &= versus("minimum") != Some(Ordering::Less) && versus("maximum") != Some(Ordering::Greater);
            good &= matches!(versus("exclusiveMinimum"), None | Some(Ordering::Greater)) && matches!(versus("exclusiveMaximum"), None | Some(Ordering::Less));
        }
        Doc::String(s) => good &= within(s.chars().count(), "minLength", "maxLength"),
        Doc::Array(own) => {
            good &= within(own.len(), "minItems", "maxItems");
            let (first, rest) = match (of("prefixItems"), of("items")) {
                (Some(first), rest) => (items(Some(first)).unwrap(), rest.or(of("additionalItems"))),
                (None, Some(Doc::Array(first))) => (&first[..], of("additionalItems")),
                (None, each) => (&[][..], each),
            };
            let judged = own.iter().enumerate().filter_map(|(i, item)| first.get(i).or(rest).map(|s| (s, item)));
            let judged: Vec<_> = judged.collect();
            good &= all(&mut judged.iter().map(|(s, item)| below(s, item)))? == judged.len();
        }
        Doc::Object(own) => {
            let none = vec![];
            let declared = match of("properties") {
                Some(Doc::Object(members)) => members,
                _ => &none,
            };
            let own = unique(own);
            for (name, member) in &own {
                let schema = declared.iter().rev().find(|(n, _)| n == name).map(|(_, s)| s);
                if let Some(schema) = schema.or(of("additionalProperties")) {
                    good &= below(schema, member)?;
                }
                if let Some(names) = of("propertyNames") {
                    good &= below(names, &string(name))?;
                }
            }
            let has = |name: &Doc| own.iter().any(|(n, _)| *name == string(n));
            good &= items(of("required")).is_none_or(|names| names.iter().all(has));
        }
        _ => {}
    }
    Some(good)
}

/// A number beside `n`: the same, one off in the last place or beyond it, or an integer next to it.
fn beside(rng: &mut Rng, n: &str) -> String {
    let (negative, digits, power) = parts(n);
    let sign = if negative { "-" } else { "" };
    if digits.is_empty() {
        return rng.pick(&["0", "-0.0", "1e-9", "-1e-9", "1", "-1", "5e-324"]).to_string();
    }
    match rng.below(7) {
        0 | 1 => n.to_string(),
        // A little farther from zero, and a little nearer.
        2 => {
            let zeros = rng.below(4);
            format!("{sign}{digits}{}1e{}", "0".repeat(zeros), power - 1 - zeros as i64)
        }
        3 => {
            let (rest, last) = digits.split_at(digits.len() - 1);
            let less = format!("{rest}{}9", last.parse::<u8>().unwrap() - 1);
            format!("{sign}{}e{}", less.trim_start_matches('0'), power - 1)
        }
        4 => format!("{}{digits}e{power}", if negative { "" } else { "-" }),
        5 => format!("{sign}{digits}e{}", power + 1),
        _ => format!("{sign}{digits}"),
    }
}

/// A value with a fair chance to conform.
pub fn sample(rng: &mut Rng, root: &Doc, schema: &Doc, depth: usize) -> Doc {
    if depth == 0 {
        return constant(rng, 0);
    }
    let Doc::Object(_) = schema else { return constant(rng, 1) };
    let of = |name: &str| get(schema, name);
    let mut from: Vec<&str> = ["$ref", "const", "enum", "allOf", "anyOf", "oneOf"].into_iter().filter(|w| of(w).is_some()).collect();
    if from.is_empty() || rng.one_in(3) {
        from.push("");
    }
    match (*rng.pick(&from), ()) {
        ("$ref", _) => {
            let Some(Doc::String(to)) = of("$ref") else { panic!() };
            return sample(rng, root, referred(root, to), depth - 1);
        }
        ("const", _) => return of("const").unwrap().clone(),
        ("", _) => {}
        (word, _) => {
            let choices = items(of(word)).unwrap();
            if choices.is_empty() {
                return constant(rng, 1);
            }
            let choice = rng.pick(choices);
            return if word == "enum" { choice.clone() } else { sample(rng, root, choice, depth - 1) };
        }
    }
    let kind = match of("type") {
        Some(Doc::Array(kinds)) if !kinds.is_empty() => rng.pick(kinds).clone(),
        Some(kind) => kind.clone(),
        None => string(match () {
            _ if of("properties").is_some() || of("propertyNames").is_some() => "object",
            _ if of("items").is_some() || of("prefixItems").is_some() => "array",
            _ if of("minLength").or(of("maxLength")).is_some() => "string",
            _ if ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"].iter().any(|w| of(w).is_some()) => "number",
            _ => return constant(rng, 1),
        }),
    };
    let Doc::String(kind) = kind else { return constant(rng, 1) };
    let limit = |word: &str, or: usize| match of(word) {
        Some(Doc::Number(n)) => n.parse::<f64>().unwrap().min(40.0) as usize,
        _ => or,
    };
    match kind.as_str() {
        "null" => Doc::Null,
        "boolean" => Doc::Bool(rng.one_in(2)),
        "number" | "integer" => {
            let bounds = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"].map(of);
            let bounds: Vec<&Doc> = bounds.into_iter().flatten().collect();
            let near = match bounds.is_empty() || rng.one_in(4) {
                true => number(rng),
                false => match rng.pick(&bounds) {
                    Doc::Number(n) => n.clone(),
                    _ => number(rng),
                },
            };
            Doc::Number(beside(rng, &near))
        }
        "string" => {
            let least = limit("minLength", 0);
            let len = least + rng.below(limit("maxLength", least + 3).max(least) - least + 2);
            Doc::String((0..len).map(|_| *rng.pick(&['a', '"', '\\', 'é', '€', '😀', '\n', '\u{0}', '\u{7f}', '/', '\u{ffff}'])).collect())
        }
        "array" => {
            let least = limit("minItems", 0);
            let len = least + rng.below(limit("maxItems", least + 2).max(least) - least + 2);
            let first = items(of("prefixItems")).or(if let Some(Doc::Array(first)) = of("items") { Some(first) } else { None }).unwrap_or(&[]);
            let rest = of("items").filter(|s| !matches!(s, Doc::Array(_))).or(of("additionalItems")).cloned().unwrap_or(Doc::Bool(true));
            Doc::Array((0..len).map(|i| sample(rng, root, first.get(i).unwrap_or(&rest), depth - 1)).collect())
        }
        _ => {
            let mut own: Vec<(String, Doc)> = vec![];
            let extra = of("additionalProperties").cloned().unwrap_or(Doc::Bool(true));
            if let Some(Doc::Object(declared)) = of("properties") {
                for (name, schema) in unique(declared) {
                    if !rng.one_in(3) {
                        own.push((name.into(), sample(rng, root, schema, depth - 1)));
                    }
                }
            }
            let mut more: Vec<String> = (0..rng.below(2)).map(|_| text(rng)).collect();
            for word in ["required", "enum"] {
                let list = if word == "enum" { of("propertyNames").and_then(|names| get(names, "enum")) } else { of("required") };
                if let Some(Doc::Array(names)) = list {
                    more.extend(names.iter().filter_map(|n| if let Doc::String(n) = n { Some(n.clone()) } else { None }));
                }
            }
            for name in more {
                if own.iter().all(|(n, _)| *n != name) && !rng.one_in(8) {
                    own.push((name, sample(rng, root, &extra, depth - 1)));
                }
            }
            rng.shuffle(&mut own);
            Doc::Object(own)
        }
    }
}

/// The processor time of this thread, which other programs do not take part in.
pub fn processor_time() -> std::time::Duration {
    let stat = std::fs::read_to_string("/proc/thread-self/schedstat").expect("Linux says how long a thread has run");
    std::time::Duration::from_nanos(stat.split(' ').next().unwrap().parse().unwrap())
}

//! The reader of schemas. `serde_json` would do but for two things a grammar needs and it drops:
//! the order of an object's members and the exact digits of a number.
use crate::decimal::Decimal;
use std::collections::btree_map::{BTreeMap, Entry};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Deref;

/// The nesting a schema may have: what the server allows in a request.
const MAX_DEPTH: usize = 256;

/// A JSON value. Two are equal as JSON Schema has it: numbers by what they are worth, objects
/// whatever the order of their members.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum Value {
    Null,
    Bool(bool),
    Number(Decimal),
    String(String),
    Array(Vec<Value>),
    Object(Members),
}

/// The members of an object, each name once, in the order of the text.
#[derive(Debug, Clone, Default)]
pub(crate) struct Members {
    list: Vec<(String, Value)>,
    /// Where each name is in the list.
    at: BTreeMap<String, u32>,
}

impl Members {
    /// Of two members with one name the last counts, in the place of the first.
    fn insert(&mut self, name: String, value: Value) {
        match self.at.entry(name) {
            Entry::Occupied(at) => self.list[*at.get() as usize].1 = value,
            Entry::Vacant(at) => {
                self.list.push((at.key().clone(), value));
                at.insert(self.list.len() as u32 - 1);
            }
        }
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        self.at.get(name).map(|at| &self.list[*at as usize].1)
    }
}

impl Deref for Members {
    type Target = [(String, Value)];

    fn deref(&self) -> &[(String, Value)] {
        &self.list
    }
}

impl PartialEq for Members {
    fn eq(&self, other: &Members) -> bool {
        self.len() == other.len() && self.iter().all(|(name, value)| other.get(name) == Some(value))
    }
}

impl Eq for Members {}

impl Hash for Members {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        for (name, at) in &self.at {
            (name, &self.list[*at as usize].1).hash(state);
        }
    }
}

/// Where a text stops being JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    /// Bytes from the start of the text.
    pub offset: usize,
    pub what: &'static str,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.what, self.offset)
    }
}

impl std::error::Error for JsonError {}

impl Value {
    pub fn parse(text: &str) -> Result<Value, JsonError> {
        let mut r = Reader { text, at: 0 };
        let value = r.value(0)?;
        r.space();
        if r.at < text.len() {
            return Err(r.error("text after the value"));
        }
        Ok(value)
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        match self {
            Value::Object(members) => members.get(name),
            _ => None,
        }
    }

    /// How much there is to look at in all of it. To compare it or to hash it takes as long.
    pub fn size(&self) -> usize {
        let within: usize = match self {
            Value::Array(items) => items.iter().map(Value::size).sum(),
            Value::Object(members) => members.iter().map(|(_, value)| value.size()).sum(),
            _ => 0,
        };
        self.breadth() + within
    }

    /// The same without what is within its items and members: it only counts how many there are.
    pub fn breadth(&self) -> usize {
        match self {
            Value::Null | Value::Bool(_) => 1,
            Value::Number(n) => text_size(n.digits().len()),
            Value::String(s) => text_size(s.len()),
            Value::Array(items) => 1 + items.len(),
            Value::Object(members) => 1 + members.iter().map(|(name, _)| text_size(name.len())).sum::<usize>(),
        }
    }
}

/// How much there is to look at in so many bytes of a string, a name or a number. Nearly all are short, and
/// count like anything else.
pub(crate) fn text_size(bytes: usize) -> usize {
    1 + bytes / 256
}

/// Whether the text is that of one JSON value. Its numbers may be of any size and its containers nested to any
/// depth: only those of a schema may not.
pub(crate) fn is_json(text: &str) -> bool {
    let mut r = Reader { text, at: 0 };
    // What closes the containers that are open.
    let mut open = vec![];
    loop {
        r.space();
        let close = match r.peek() {
            Some(b'{') => b'}',
            Some(b'[') => b']',
            _ if r.scalar().is_err() => return false,
            _ => 0,
        };
        if close > 0 {
            r.at += 1;
            r.space();
            if !r.take(close) {
                open.push(close);
                if close == b'}' && r.name().is_err() {
                    return false;
                }
                continue;
            }
        }
        // After a value.
        loop {
            r.space();
            let Some(close) = open.last().copied() else { return r.at == text.len() };
            if r.take(close) {
                open.pop();
            } else if !r.take(b',') || close == b'}' && r.name().is_err() {
                return false;
            } else {
                break;
            }
        }
    }
}

struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl Reader<'_> {
    fn error(&self, what: &'static str) -> JsonError {
        JsonError { offset: self.at, what }
    }

    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    /// Takes `b` if it is next.
    fn take(&mut self, b: u8) -> bool {
        let taken = self.peek() == Some(b);
        self.at += taken as usize;
        taken
    }

    fn value(&mut self, depth: usize) -> Result<Value, JsonError> {
        if depth > MAX_DEPTH {
            return Err(self.error("nested too deeply"));
        }
        self.space();
        let start = self.at;
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            _ => self.scalar()?.ok_or(JsonError { offset: start, what: "a number out of range" }),
        }
    }

    /// `None` for a number that is too large or too small for a schema.
    fn scalar(&mut self) -> Result<Option<Value>, JsonError> {
        match self.peek() {
            Some(b'"') => Ok(Some(Value::String(self.string()?))),
            Some(b'-' | b'0'..=b'9') => Ok(self.number()?.map(Value::Number)),
            _ => {
                let words = [("null", Value::Null), ("true", Value::Bool(true)), ("false", Value::Bool(false))];
                let found = words.into_iter().find(|(w, _)| self.text.as_bytes()[self.at..].starts_with(w.as_bytes()));
                let (word, value) = found.ok_or_else(|| self.error("no value"))?;
                self.at += word.len();
                Ok(Some(value))
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Value, JsonError> {
        self.at += 1;
        self.space();
        let mut items = vec![];
        if self.take(b']') {
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.space();
            if self.take(b']') {
                return Ok(Value::Array(items));
            }
            if !self.take(b',') {
                return Err(self.error("no comma or bracket after an item"));
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, JsonError> {
        self.at += 1;
        self.space();
        let mut members = Members::default();
        if self.take(b'}') {
            return Ok(Value::Object(members));
        }
        loop {
            let name = self.name()?;
            let value = self.value(depth + 1)?;
            members.insert(name, value);
            self.space();
            if self.take(b'}') {
                return Ok(Value::Object(members));
            }
            if !self.take(b',') {
                return Err(self.error("no comma or brace after a member"));
            }
        }
    }

    /// The name of a member, and the colon.
    fn name(&mut self) -> Result<String, JsonError> {
        self.space();
        if self.peek() != Some(b'"') {
            return Err(self.error("no name"));
        }
        let name = self.string()?;
        self.space();
        if !self.take(b':') {
            return Err(self.error("no colon after a name"));
        }
        Ok(name)
    }

    fn digits(&mut self) -> Result<&str, JsonError> {
        let start = self.at;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.at += 1;
        }
        if self.at == start {
            return Err(self.error("no digit"));
        }
        Ok(&self.text[start..self.at])
    }

    fn number(&mut self) -> Result<Option<Decimal>, JsonError> {
        let start = self.at;
        let negative = self.take(b'-');
        let int = self.digits()?.to_string();
        if int.len() > 1 && int.starts_with('0') {
            self.at = start;
            return Err(self.error("a number with a leading zero"));
        }
        let frac = if self.take(b'.') { self.digits()?.to_string() } else { String::new() };
        let mut exp = 0i64;
        if self.take(b'e') || self.take(b'E') {
            let down = self.take(b'-');
            if !down {
                self.take(b'+');
            }
            let e = self.digits()?.bytes().fold(0i64, |e, d| e.saturating_mul(10).saturating_add((d - b'0') as i64));
            exp = if down { -e } else { e };
        }
        Ok(Decimal::from_parts(negative, int.as_bytes(), frac.as_bytes(), exp))
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.at += 1;
        let mut out = String::new();
        loop {
            let start = self.at;
            while !matches!(self.peek(), None | Some(b'"' | b'\\' | 0..=0x1f)) {
                self.at += 1;
            }
            out.push_str(&self.text[start..self.at]);
            match self.peek() {
                Some(b'"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.at += 1;
                    out.push(self.escape()?);
                }
                Some(_) => return Err(self.error("a control character in a string")),
                None => return Err(self.error("no end of the string")),
            }
        }
    }

    fn escape(&mut self) -> Result<char, JsonError> {
        let b = self.peek().ok_or_else(|| self.error("no end of the string"))?;
        self.at += 1;
        Ok(match b {
            b'"' | b'\\' | b'/' => b as char,
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let mut unit = self.unit()?;
                if (0xd800..0xdc00).contains(&unit) && self.take(b'\\') && self.take(b'u') {
                    let low = self.unit()?;
                    if (0xdc00..0xe000).contains(&low) {
                        unit = 0x10000 + ((unit - 0xd800) << 10) + (low - 0xdc00);
                    }
                }
                char::from_u32(unit).ok_or_else(|| self.error("half of a surrogate pair"))?
            }
            _ => return Err(self.error("no such escape")),
        })
    }

    /// The four hexadecimal digits of `\u`.
    fn unit(&mut self) -> Result<u32, JsonError> {
        let mut unit = 0;
        for _ in 0..4 {
            let digit = self.peek().and_then(|b| (b as char).to_digit(16)).ok_or_else(|| self.error("no hexadecimal digit"))?;
            unit = unit * 16 + digit;
            self.at += 1;
        }
        Ok(unit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};

    #[test]
    fn members_keep_the_order_of_the_text() {
        let v = Value::parse(r#" {"z": 1, "a": [true, null, "x"], "m": {}, "z": 2} "#).unwrap();
        let Value::Object(members) = &v else { panic!("{v:?}") };
        assert_eq!(members.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["z", "a", "m"]);
        assert_eq!(v.get("z"), Some(&Value::parse("2").unwrap()));
        assert_eq!(v.get("a"), Some(&Value::Array(vec![Value::Bool(true), Value::Null, Value::String("x".into())])));
        assert_eq!(v.get("b"), None);
    }

    #[test]
    fn strings_are_decoded() {
        for (text, want) in [
            (r#""""#, ""),
            (r#""a\"\\\/\b\f\n\r\t""#, "a\"\\/\u{8}\u{c}\n\r\t"),
            (r#""\u0041\u00e9\u20AC\ud83d\ude00""#, "Aé€😀"),
            ("\"é€😀\u{7f}\"", "é€😀\u{7f}"),
        ] {
            assert_eq!(Value::parse(text), Ok(Value::String(want.into())), "{text}");
        }
    }

    #[test]
    fn what_is_not_json_is_refused_where_it_stops_being_json() {
        for (text, offset) in [
            ("", 0),
            ("nul", 0),
            ("[1,]", 3),
            ("[1 2]", 3),
            ("{\"a\" 1}", 5),
            ("{\"a\":1,}", 7),
            ("{a:1}", 1),
            ("01", 0),
            ("1.", 2),
            ("1.e3", 2),
            ("-", 1),
            ("1e", 2),
            ("+1", 0),
            ("\"a", 2),
            ("\"a\n\"", 2),
            (r#""\x""#, 3),
            (r#""\ud800""#, 7),
            (r#""\udc00""#, 7),
            (r#""\ud800\u0041""#, 13),
            (r#""\u12g4""#, 5),
            ("1 2", 2),
            ("[1]]", 3),
            ("[1}", 2),
            ("{\"a\"}", 4),
            ("{\"a\":1,\"b\"}", 10),
            ("{\"a\":[1,{\"b\":2]}", 14),
        ] {
            assert_eq!(Value::parse(text).map_err(|e| e.offset), Err(offset), "{text}");
            assert!(!is_json(text), "{text}");
        }
    }

    #[test]
    fn a_schema_has_limits_that_json_does_not_have() {
        for text in ["1", " \"a\" ", "[]", "{}", " [ 1 , { } , [ ] , null ] ", r#"{"a" : [{"b": -1.5e3}, "\u00e9"], "a": {"": true}}"#] {
            assert!(Value::parse(text).is_ok() && is_json(text), "{text}");
        }
        let deep = |n: usize| "[".repeat(n) + &"]".repeat(n);
        assert!(Value::parse(&deep(256)).is_ok());
        for text in ["1e999999999999999999999", "[1, -0.532E-83860]", &deep(300), &deep(100_000)] {
            assert!(Value::parse(text).is_err() && is_json(text));
        }
    }

    #[test]
    fn a_value_counts_by_what_there_is_to_look_at() {
        let sizes = |text: &str| {
            let value = Value::parse(text).unwrap();
            (value.breadth(), value.size())
        };
        for text in ["null", "true", "-1.5e3", "\"\"", "\"a\"", "[]", "{}"] {
            assert_eq!(sizes(text), (1, 1), "{text}");
        }
        assert_eq!(sizes("[1, [2, 3], {}]"), (4, 4 + 1 + (3 + 2) + 1));
        assert_eq!(sizes(r#"{"a": [1], "b": null}"#), (3, 3 + 2 + 1 + 1));
        // A long text is more than one thing to look at, wherever it stands.
        let long = "7".repeat(1000);
        assert_eq!((sizes(&long), sizes(&format!("\"{long}\""))), ((4, 4), (4, 4)));
        assert_eq!(sizes(&format!(r#"{{"{long}": ["{long}"]}}"#)), (1 + 4, 1 + 4 + 2 + 4));
    }

    #[test]
    fn equal_values_are_the_same_whatever_their_text() {
        let hash = |v: &Value| BuildHasherDefault::<DefaultHasher>::default().hash_one(v);
        let same = |a: &str, b: &str| {
            let (a, b) = (Value::parse(a).unwrap(), Value::parse(b).unwrap());
            assert_eq!(a == b, hash(&a) == hash(&b));
            a == b
        };
        assert!(same(r#"{"a":1,"b":[1.0,"x"]}"#, r#"{"b":[1e0,"\u0078"],"a":1.00}"#));
        assert!(!same(r#"{"a":1}"#, r#"{"a":1,"b":2}"#) && !same("[1,2]", "[2,1]") && !same("1", "\"1\"") && !same("0", "false") && !same("[]", "{}"));
    }
}

//! JSON as Python's `json` module reads and writes it, as far as a prompt shows it.
//!
//! The templates print tool schemas and arguments with `json.dumps(…, ensure_ascii=False)`: members in
//! the order the client sent them, integers with all their digits, floats as `repr` writes them. The
//! prompt is the reference's, token for token, only if that text is; `serde_json` sorts the members of
//! an object here.
use std::collections::HashMap;

use serde::de::IgnoredAny;

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// The digits of an integer, with its sign.
    Int(String),
    Float(f64),
    Str(String),
    List(Vec<Json>),
    /// Every key once: where it first stood, with the value it had last.
    Object(Vec<(String, Json)>),
}

/// The deepest nesting [`Json::parse`] follows.
const MAX_DEPTH: usize = 128;

impl Json {
    /// Reads a document. Python also reads `NaN`, `Infinity` and half a surrogate pair, which are
    /// errors here.
    pub fn parse(text: &str) -> Result<Json, String> {
        serde_json::from_str::<IgnoredAny>(text).map_err(|e| e.to_string())?;
        // It is JSON, so the walk only has to cut it.
        Walk { text, at: 0 }.value(0)
    }

    /// The member `key` of an object that has it.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The member `key` itself, for which null stays behind.
    pub(super) fn take(&mut self, key: &str) -> Option<Json> {
        match self {
            Json::Object(members) => members.iter_mut().find(|(k, _)| k == key).map(|(_, v)| std::mem::replace(v, Json::Null)),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Whether Python takes the value for true.
    pub fn truthy(&self) -> bool {
        match self {
            Json::Null => false,
            Json::Bool(b) => *b,
            Json::Int(d) => d != "0",
            Json::Float(x) => *x != 0.0,
            Json::Str(s) => !s.is_empty(),
            Json::List(l) => !l.is_empty(),
            Json::Object(o) => !o.is_empty(),
        }
    }

    /// `json.dumps(self, ensure_ascii=False)`.
    pub fn dump(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    /// A string as it is, anything else as JSON.
    pub fn text(&self) -> String {
        self.as_str().map_or_else(|| self.dump(), str::to_string)
    }

    fn write(&self, out: &mut String) {
        // Python and serde_json escape the same characters in the same way.
        let string = |s: &str| serde_json::to_string(s).expect("a string is JSON");
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Int(digits) => out.push_str(digits),
            Json::Float(x) => out.push_str(&repr(*x)),
            Json::Str(s) => out.push_str(&string(s)),
            Json::List(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    out.push_str(if i > 0 { ", " } else { "" });
                    v.write(out);
                }
                out.push(']');
            }
            Json::Object(members) => {
                out.push('{');
                for (i, (k, v)) in members.iter().enumerate() {
                    out.push_str(if i > 0 { ", " } else { "" });
                    out.push_str(&string(k));
                    out.push_str(": ");
                    v.write(out);
                }
                out.push('}');
            }
        }
    }
}

/// Python's `repr` of a float: the shortest digits that read back as `x`, with an exponent of two
/// digits or more below 1e-4 and from 1e16 on.
fn repr(x: f64) -> String {
    let shortest = format!("{x:e}");
    // `x` can lie halfway between two texts of that length. Rust writes the upper one; Python writes the one
    // that ends in an even digit, as Rust does when it is told how many digits to write.
    let digits = shortest.split('e').next().map_or(0, |d| d.bytes().filter(u8::is_ascii_digit).count());
    let even = format!("{x:.*e}", digits - 1);
    let scientific = if even.parse() == Ok(x) { even } else { shortest };
    let (mantissa, exponent) = scientific.split_once('e').expect("`{:e}` writes an exponent");
    match exponent.parse::<i32>().expect("a number") {
        e @ -4..=15 => {
            let plain = format!("{x:.*}", (digits as i32 - 1 - e).max(1) as usize);
            if plain.parse() == Ok(x) {
                plain
            } else {
                format!("{x:?}")
            }
        }
        e => format!("{mantissa}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs()),
    }
}

/// The members of an object while it is read. A client decides how many there are, and with a million of them it
/// must not take a look at each one to place the next.
#[derive(Default)]
struct Members {
    list: Vec<(String, Json)>,
    /// Where each key is in the list, from [`Members::FEW`] keys on.
    places: HashMap<String, usize>,
}

impl Members {
    /// As many are looked through faster than they are hashed.
    const FEW: usize = 16;

    fn set(&mut self, key: String, value: Json) {
        let place = if self.list.len() < Members::FEW { self.list.iter().position(|(k, _)| *k == key) } else { self.places.get(&key).copied() };
        if let Some(i) = place {
            self.list[i].1 = value;
            return;
        }
        self.list.push((key, value));
        if self.list.len() >= Members::FEW {
            let new = if self.places.is_empty() { 0 } else { self.list.len() - 1 };
            self.places.extend(self.list.iter().enumerate().skip(new).map(|(i, (k, _))| (k.clone(), i)));
        }
    }
}

/// Cuts a text that is known to be JSON.
struct Walk<'a> {
    text: &'a str,
    at: usize,
}

impl Walk<'_> {
    /// The next byte that is no blank, where the walk now is.
    fn peek(&mut self) -> u8 {
        let b = self.text.as_bytes();
        while matches!(b[self.at], b' ' | b'\t' | b'\n' | b'\r') {
            self.at += 1;
        }
        b[self.at]
    }

    fn string(&mut self) -> Result<String, String> {
        let (b, start) = (self.text.as_bytes(), self.at);
        self.at += 1;
        while b[self.at] != b'"' {
            self.at += if b[self.at] == b'\\' { 2 } else { 1 };
        }
        self.at += 1;
        serde_json::from_str(&self.text[start..self.at]).map_err(|e| e.to_string())
    }

    fn number(&mut self) -> Result<Json, String> {
        let rest = &self.text[self.at..];
        let digits = &rest[..rest.find(|c| !matches!(c, '0'..='9' | '+' | '-' | '.' | 'e' | 'E')).unwrap_or(rest.len())];
        self.at += digits.len();
        if !digits.contains(['.', 'e', 'E']) {
            return Ok(Json::Int(if digits == "-0" { "0" } else { digits }.to_string()));
        }
        match digits.parse::<f64>() {
            Ok(x) if x.is_finite() => Ok(Json::Float(x)),
            _ => Err(format!("{digits} is too large a number")),
        }
    }

    fn word(&mut self, len: usize, v: Json) -> Json {
        self.at += len;
        v
    }

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > MAX_DEPTH {
            return Err(format!("nested deeper than {MAX_DEPTH} levels"));
        }
        Ok(match self.peek() {
            b'n' => self.word(4, Json::Null),
            b't' => self.word(4, Json::Bool(true)),
            b'f' => self.word(5, Json::Bool(false)),
            b'"' => Json::Str(self.string()?),
            b'[' => {
                let mut items = Vec::new();
                self.at += 1;
                while self.peek() != b']' {
                    self.at += (self.peek() == b',') as usize;
                    items.push(self.value(depth + 1)?);
                }
                self.word(1, Json::List(items))
            }
            b'{' => {
                let mut members = Members::default();
                self.at += 1;
                while self.peek() != b'}' {
                    self.at += (self.peek() == b',') as usize;
                    self.peek();
                    let key = self.string()?;
                    self.peek();
                    self.at += 1; // the colon
                    let v = self.value(depth + 1)?;
                    members.set(key, v);
                }
                self.word(1, Json::Object(members.list))
            }
            _ => self.number()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every key once: where it first stood, with the value it had last. In an object of any size, on both sides of
    /// the one from which the keys are hashed.
    #[test]
    fn a_key_that_comes_again_keeps_its_place_and_takes_the_last_value() {
        let few = Members::FEW;
        for (keys, members) in [(1, 5), (few - 1, 3 * few), (few, 3 * few), (few + 1, 3 * few), (3 * few, 10 * few), (1000, 3000)] {
            // As many keys, in an order that comes again only after all of them, and then backwards.
            let key = |i: usize| if i / keys % 2 == 0 { i * 7 % keys } else { keys - 1 - i % keys };
            let text = (0..members).map(|i| format!("\"k{}\": {i}", key(i))).collect::<Vec<_>>().join(", ");
            let mut want: Vec<(String, Json)> = Vec::new();
            for i in 0..members {
                let (k, v) = (format!("k{}", key(i)), Json::Int(i.to_string()));
                match want.iter_mut().find(|(have, _)| *have == k) {
                    Some(m) => m.1 = v,
                    None => want.push((k, v)),
                }
            }
            assert_eq!(Json::parse(&format!("{{{text}}}")), Ok(Json::Object(want)), "{members} members with {keys} keys");
        }
    }

    #[test]
    fn a_document_is_printed_as_python_prints_it() {
        // Left what is read, right `json.dumps(json.loads(left), ensure_ascii=False)` of CPython 3.12.
        for (read, printed) in [
            (r#" {"b" : 1,"a":[ 1 , 2,3 ],"é":"ü\u00e9\n\"\\\/"} "#, r#"{"b": 1, "a": [1, 2, 3], "é": "üé\n\"\\/"}"#),
            (r#"{"a":1,"b":2,"a":{"c":null}}"#, r#"{"a": {"c": null}, "b": 2}"#),
            (
                "[1.0,-0.0,0.1,1e5,1E+15,1e16,1.5e300,0.0001,0.00001,123456789.125,-0,5e-324]",
                "[1.0, -0.0, 0.1, 100000.0, 1000000000000000.0, 1e+16, 1.5e+300, 0.0001, 1e-05, 123456789.125, 0, 5e-324]",
            ),
            ("[123456789012345678901234567890, 1e2, 100000000000000000000.0]", "[123456789012345678901234567890, 100.0, 1e+20]"),
            // Halfway between two texts: the even digit.
            ("[1673880298484098.25,1673880298484098.75,-108868734838530.125]", "[1673880298484098.2, 1673880298484098.8, -108868734838530.12]"),
            ("[ ]", "[]"),
            ("{ }", "{}"),
            (r#"["\u0001\u007f\t\b\f\ud83d\ude00"]"#, "[\"\\u0001\u{7f}\\t\\b\\f😀\"]"),
            ("true", "true"),
            (r#"[[],{},[{"a":false}]]"#, r#"[[], {}, [{"a": false}]]"#),
        ] {
            assert_eq!(Json::parse(read).unwrap().dump(), printed, "{read}");
        }
        let v = Json::parse(r#"{"a": "x", "b": 0.5}"#).unwrap();
        assert_eq!((v.get("a").unwrap().text(), v.get("b").unwrap().text(), v.get("c")), ("x".into(), "0.5".into(), None));
    }

    #[test]
    fn what_is_no_json_is_an_error() {
        for text in ["", "{", "[1,]", "{\"a\" 1}", "NaN", "'a'", "1 2", r#""\ud800""#, "1e999", "[01]"] {
            assert!(Json::parse(text).is_err(), "{text}");
        }
        let nested = |n: usize| "[".repeat(n) + &"]".repeat(n);
        assert!(Json::parse(&nested(MAX_DEPTH)).is_ok());
        assert!(Json::parse(&nested(100_000)).unwrap_err().contains("nested deeper"), "and not a stack overflow");
    }

    #[test]
    fn truth_is_pythons() {
        for (text, truth) in [("null", false), ("0", false), ("-0", false), ("0.0", false), ("\"\"", false), ("[]", false), ("{}", false), ("false", false)]
            .into_iter()
            .chain([("1", true), ("0.5", true), ("\"0\"", true), ("[0]", true), ("{\"a\": 0}", true), ("true", true)])
        {
            assert_eq!(Json::parse(text).unwrap().truthy(), truth, "{text}");
        }
    }
}

//! The reader of schemas. `serde_json` would do but for two things a grammar needs and it drops:
//! the order of an object's members and the exact digits of a number.
use crate::decimal::Decimal;
use std::fmt;

/// The nesting a schema may have: what the server allows in a request.
const MAX_DEPTH: usize = 256;

/// A JSON value with its members in the order of the text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Value {
    Null,
    Bool(bool),
    Number(Decimal),
    String(String),
    Array(Vec<Value>),
    /// Names are unique: of two members with one name the last counts, in the place of the first.
    Object(Vec<(String, Value)>),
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
            Value::Object(members) => members.iter().find(|(n, _)| n == name).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Equality as JSON Schema has it: numbers by value, objects whatever the order of members.
    pub fn same(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Array(a), Value::Array(b)) => a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same(y)),
            (Value::Object(a), Value::Object(b)) => a.len() == b.len() && a.iter().all(|(n, x)| other.get(n).is_some_and(|y| x.same(y))),
            _ => self == other,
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
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Value::String(self.string()?)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => {
                let words = [("null", Value::Null), ("true", Value::Bool(true)), ("false", Value::Bool(false))];
                let found = words.into_iter().find(|(w, _)| self.text.as_bytes()[self.at..].starts_with(w.as_bytes()));
                let (word, value) = found.ok_or_else(|| self.error("no value"))?;
                self.at += word.len();
                Ok(value)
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
        let mut members: Vec<(String, Value)> = vec![];
        if self.take(b'}') {
            return Ok(Value::Object(members));
        }
        loop {
            self.space();
            if self.peek() != Some(b'"') {
                return Err(self.error("no name"));
            }
            let name = self.string()?;
            self.space();
            if !self.take(b':') {
                return Err(self.error("no colon after a name"));
            }
            let value = self.value(depth + 1)?;
            match members.iter_mut().find(|(n, _)| *n == name) {
                Some(member) => member.1 = value,
                None => members.push((name, value)),
            }
            self.space();
            if self.take(b'}') {
                return Ok(Value::Object(members));
            }
            if !self.take(b',') {
                return Err(self.error("no comma or brace after a member"));
            }
        }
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

    fn number(&mut self) -> Result<Value, JsonError> {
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
        let value = Decimal::from_parts(negative, int.as_bytes(), frac.as_bytes(), exp);
        value.map(Value::Number).ok_or(JsonError { offset: start, what: "a number out of range" })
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
            ("1e999999999999999999999", 0),
        ] {
            assert_eq!(Value::parse(text).map_err(|e| e.offset), Err(offset), "{text}");
        }
        let deep = |n: usize| "[".repeat(n) + &"]".repeat(n);
        assert!(Value::parse(&deep(256)).is_ok() && Value::parse(&deep(300)).is_err());
    }

    #[test]
    fn equal_values_are_the_same_whatever_their_text() {
        let same = |a: &str, b: &str| Value::parse(a).unwrap().same(&Value::parse(b).unwrap());
        assert!(same(r#"{"a":1,"b":[1.0,"x"]}"#, r#"{"b":[1e0,"\u0078"],"a":1.00}"#));
        assert!(!same(r#"{"a":1}"#, r#"{"a":1,"b":2}"#) && !same("[1,2]", "[2,1]") && !same("1", "\"1\"") && !same("0", "false") && !same("[]", "{}"));
    }
}

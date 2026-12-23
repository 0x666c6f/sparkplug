//! Just enough JSON to read what benches and engines write: the texts of a run (`examples/corpus`). It
//! is for tools that read files, not for a decode loop: it allocates.
use std::fmt;

/// How deep arrays and objects may nest.
const MAX_DEPTH: usize = 64;

/// A JSON value. An object keeps its members in their order.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

/// Where a text is no JSON: the byte, and what should have been there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsonError {
    pub at: usize,
    pub expected: &'static str,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "byte {}: expected {}", self.at, self.expected)
    }
}
impl std::error::Error for JsonError {}

impl Json {
    /// The value `text` is, white space around it aside.
    pub fn parse(text: &str) -> Result<Json, JsonError> {
        let mut r = Reader { text, at: 0 };
        let value = r.value(0)?;
        r.space();
        if r.at < text.len() {
            return Err(r.expected("the end"));
        }
        Ok(value)
    }

    /// The first member called `name`; `None` of anything but an object that has one.
    pub fn get(&self, name: &str) -> Option<&Json> {
        match self {
            Json::Object(members) => members.iter().find(|(n, _)| n == name).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn number(&self) -> Option<f64> {
        match self {
            Json::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }
}

struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl Reader<'_> {
    fn expected(&self, what: &'static str) -> JsonError {
        JsonError { at: self.at, expected: what }
    }

    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    /// Takes `byte` if it is next.
    fn take(&mut self, byte: u8) -> bool {
        let next = self.peek() == Some(byte);
        self.at += usize::from(next);
        next
    }

    fn value(&mut self, depth: usize) -> Result<Json, JsonError> {
        self.space();
        match self.peek() {
            Some(b'{' | b'[') if depth == MAX_DEPTH => Err(self.expected("less nesting")),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string().map(Json::String),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => {
                let words = [("null", Json::Null), ("true", Json::Bool(true)), ("false", Json::Bool(false))];
                let Some((word, value)) = words.into_iter().find(|(w, _)| self.text[self.at..].starts_with(w)) else {
                    return Err(self.expected("a value"));
                };
                self.at += word.len();
                Ok(value)
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Json, JsonError> {
        let mut items = vec![];
        self.at += 1;
        self.space();
        if self.take(b']') {
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.space();
            if self.take(b']') {
                return Ok(Json::Array(items));
            }
            if !self.take(b',') {
                return Err(self.expected("`,` or `]`"));
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, JsonError> {
        let mut members = vec![];
        self.at += 1;
        self.space();
        if self.take(b'}') {
            return Ok(Json::Object(members));
        }
        loop {
            self.space();
            if self.peek() != Some(b'"') {
                return Err(self.expected("a name"));
            }
            let name = self.string()?;
            self.space();
            if !self.take(b':') {
                return Err(self.expected("`:`"));
            }
            members.push((name, self.value(depth + 1)?));
            self.space();
            if self.take(b'}') {
                return Ok(Json::Object(members));
            }
            if !self.take(b',') {
                return Err(self.expected("`,` or `}`"));
            }
        }
    }

    fn digits(&mut self) -> Result<(), JsonError> {
        let from = self.at;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.at += 1;
        }
        if self.at == from {
            return Err(self.expected("a digit"));
        }
        Ok(())
    }

    fn number(&mut self) -> Result<Json, JsonError> {
        let from = self.at;
        self.take(b'-');
        // No other digit follows a leading 0.
        if !self.take(b'0') {
            self.digits()?;
        }
        if self.take(b'.') {
            self.digits()?;
        }
        if self.take(b'e') || self.take(b'E') {
            let _ = self.take(b'+') || self.take(b'-');
            self.digits()?;
        }
        let number: f64 = self.text[from..self.at].parse().expect("a JSON number is a Rust one");
        if number.is_infinite() {
            return Err(JsonError { at: from, expected: "a number that 64 bits hold" });
        }
        Ok(Json::Number(number))
    }

    fn string(&mut self) -> Result<String, JsonError> {
        let mut out = String::new();
        self.at += 1;
        loop {
            let plain = self.text[self.at..].find(['"', '\\']).ok_or(JsonError { at: self.text.len(), expected: "the end of a string" })?;
            let part = &self.text[self.at..self.at + plain];
            if let Some(i) = part.find(|c: char| c < ' ') {
                return Err(JsonError { at: self.at + i, expected: "no control character" });
            }
            out.push_str(part);
            self.at += plain;
            if self.take(b'"') {
                return Ok(out);
            }
            self.at += 1;
            let c = match self.peek() {
                Some(b'n') => '\n',
                Some(b't') => '\t',
                Some(b'r') => '\r',
                Some(b'b') => '\u{8}',
                Some(b'f') => '\u{c}',
                Some(c @ (b'"' | b'\\' | b'/')) => c as char,
                Some(b'u') => {
                    self.at += 1;
                    let c = self.unicode()?;
                    out.push(c);
                    continue;
                }
                _ => return Err(self.expected("an escape")),
            };
            out.push(c);
            self.at += 1;
        }
    }

    fn hex(&mut self) -> Result<u32, JsonError> {
        let digits = self.text.as_bytes().get(self.at..self.at + 4).filter(|d| d.iter().all(u8::is_ascii_hexdigit));
        let Some(digits) = digits else { return Err(self.expected("four hexadecimal digits")) };
        let value = digits.iter().fold(0, |v, &d| v << 4 | (d as char).to_digit(16).expect("it was checked"));
        self.at += 4;
        Ok(value)
    }

    /// The character behind `\u`, which can take a second escape. Half a pair is no character: it reads
    /// as U+FFFD.
    fn unicode(&mut self) -> Result<char, JsonError> {
        let high = self.hex()?;
        if (0xD800..0xDC00).contains(&high) && self.text[self.at..].starts_with("\\u") {
            let from = self.at;
            self.at += 2;
            let low = self.hex()?;
            if (0xDC00..0xE000).contains(&low) {
                return Ok(char::from_u32(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)).expect("a pair is a character"));
            }
            self.at = from;
        }
        Ok(char::from_u32(high).unwrap_or(char::REPLACEMENT_CHARACTER))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_read_as_what_it_says() {
        let v = Json::parse(" {\"a\": [1, -2.5e1, 0, 0.125], \"b\": {\"c\": null}, \"d\": [true, false, []], \"e\": {}, \"a\": 7}\n").unwrap();
        let numbers: Vec<f64> = v.get("a").and_then(Json::array).unwrap().iter().filter_map(Json::number).collect();
        assert_eq!(numbers, [1.0, -25.0, 0.0, 0.125], "of two members with one name the first");
        assert_eq!(v.get("b").unwrap().get("c"), Some(&Json::Null));
        assert_eq!(v.get("d"), Some(&Json::Array(vec![Json::Bool(true), Json::Bool(false), Json::Array(vec![])])));
        assert_eq!((v.get("e"), v.get("f")), (Some(&Json::Object(vec![])), None));
        assert_eq!((v.str(), v.number(), v.array(), Json::Null.get("a")), (None, None, None, None));
    }

    #[test]
    fn strings_come_back_as_they_were() {
        let of = |text: &str| Json::parse(text).map(|v| v.str().unwrap().to_string());
        assert_eq!(of(r#""a\"\\\/\n\t\r\b\f é""#).unwrap(), "a\"\\/\n\t\r\u{8}\u{c} é");
        assert_eq!(of(r#""\u00e9 \uD83D\uDE00 \u20AC""#).unwrap(), "é 😀 €");
        // Half a pair, alone, before another character and before another half.
        assert_eq!(of(r#""\ud83d""#).unwrap(), "\u{fffd}");
        assert_eq!(of(r#""\ud83d\u0041\ude00x""#).unwrap(), "\u{fffd}A\u{fffd}x");
    }

    /// Read as an infinite one, a number too large would pass for a time or a count further on.
    #[test]
    fn a_number_is_one_that_64_bits_hold() {
        assert_eq!(Json::parse("[1.7976931348623157e308, -1e-999]"), Ok(Json::Array(vec![Json::Number(f64::MAX), Json::Number(-0.0)])));
        for (text, at) in [("1.8e308", 0), ("[1, -1e999]", 4)] {
            assert_eq!(Json::parse(text), Err(JsonError { at, expected: "a number that 64 bits hold" }), "{text}");
        }
        assert_eq!(Json::parse(&"9".repeat(400)).unwrap_err().at, 0);
    }

    #[test]
    fn what_is_no_json_is_refused_where_it_goes_wrong() {
        for (text, at) in [
            ("", 0),
            ("[1, 2", 5),
            ("[1 2]", 3),
            ("[1,]", 3),
            ("{\"a\" 1}", 5),
            ("{a: 1}", 1),
            ("{\"a\": 1,}", 8),
            ("01", 1),
            ("-", 1),
            ("1.", 2),
            ("1e", 2),
            ("NaN", 0),
            ("nul", 0),
            ("1 1", 2),
            ("\"a", 2),
            ("\"\\x\"", 2),
            ("\"\\u12g4\"", 3),
            ("\"\\ud83d\\u12\"", 9),
            ("\"a\nb\"", 2),
        ] {
            assert_eq!(Json::parse(text).unwrap_err().at, at, "{text:?}");
        }
        let nested = |n: usize| "[".repeat(n) + &"]".repeat(n);
        assert!(Json::parse(&nested(MAX_DEPTH)).is_ok());
        let deep = Json::parse(&nested(MAX_DEPTH + 1)).unwrap_err();
        assert_eq!(deep.to_string(), "byte 64: expected less nesting");
    }
}

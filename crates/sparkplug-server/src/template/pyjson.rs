//! JSON exactly as Python's `json` module reads and writes it.
//!
//! `mistral_common` re-serialises three things with `json.dumps(…, ensure_ascii=False)` before it
//! tokenises them: the tool list, the model settings and the arguments of every tool call (after
//! `json.loads` of the string the client sent). The prompt is only reproduced token for token if the
//! text is reproduced character for character, so this module transcribes both directions:
//!
//! - [`parse`] is `json.loads`: it accepts `NaN`, `Infinity` and `-Infinity`, keeps integers of any
//!   length exact, keeps the order of object keys, and gives a duplicate key its first position and
//!   its last value.
//! - [`dumps`] is `json.dumps(v, ensure_ascii=False)`: `", "` and `": "` separators, floats in
//!   Python's `repr` form (`1e+16`, `1e-05`, `1000.0`), only the mandatory string escapes.
//!
//! Two deliberate differences, both on input no client sends by accident:
//!
//! - A lone surrogate escape (`"\ud800"`) becomes U+FFFD at once. Python keeps the surrogate in the
//!   string and tiktoken replaces it by U+FFFD when it encodes, so the tokens are the same.
//! - Nesting stops at [`MAX_DEPTH`] with [`ParseError::TooDeep`]. CPython stops near 10,000 levels
//!   with a `RecursionError` whose exact depth depends on the interpreter build; the caller refuses
//!   such a request instead of guessing.
use std::collections::HashMap;
use std::fmt::Write as _;

/// Deepest nesting of arrays and objects [`parse`] accepts.
pub const MAX_DEPTH: usize = 256;
/// CPython refuses to convert an integer literal with more digits (`sys.int_info.default_max_str_digits`).
pub const MAX_INT_DIGITS: usize = 4300;
/// An object with at least this many keys looks duplicates up in a hash map instead of scanning.
const INDEXED_FROM: usize = 32;

/// A JSON value with Python's distinctions: integers apart from floats, object keys in order.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    /// Decimal digits with an optional leading `-`, of any length (`-0` is stored as `0`).
    Int(String),
    Float(f64),
    /// A float whose original spelling the grammar needs. The prompt still uses the rounded value.
    Decimal(f64, Box<str>),
    Str(String),
    Array(Vec<Value>),
    /// Members in document order; keys are unique.
    Object(Vec<(String, Value)>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseError {
    /// Not JSON for Python either (`json.JSONDecodeError`, or the integer digit limit).
    Syntax { at: usize, what: &'static str },
    /// Nested deeper than [`MAX_DEPTH`].
    TooDeep,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParseError::Syntax { at, what } => write!(f, "{what} at byte {at}"),
            ParseError::TooDeep => write!(f, "nested deeper than {MAX_DEPTH} levels"),
        }
    }
}

pub(crate) fn object<const N: usize>(members: [(&str, Value); N]) -> Value {
    Value::Object(members.into_iter().map(|(name, value)| (name.to_owned(), value)).collect())
}

pub(crate) fn string(text: &str) -> Value {
    Value::Str(text.to_owned())
}

impl Value {
    /// Member `key` of an object; `None` for a missing key and for anything that is not an object.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, Value)]> {
        match self {
            Value::Object(members) => Some(members),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// The name Python's error messages would use for the type.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Int(_) => "integer",
            Value::Float(_) | Value::Decimal(..) => "number",
            Value::Str(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        }
    }
}

/// `json.loads(text)`.
pub fn parse(text: &str) -> Result<Value, ParseError> {
    parse_with_decimals(text, false)
}

pub(crate) fn parse_with_decimals(text: &str, decimals: bool) -> Result<Value, ParseError> {
    let mut p = Parser { text, s: text.as_bytes(), i: 0, decimals };
    p.ws();
    let v = p.value(0)?;
    p.ws();
    if p.i != p.s.len() {
        return p.err("extra data");
    }
    Ok(v)
}

/// `json.dumps(value, ensure_ascii=False)`.
pub fn dumps(value: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, value, false);
    out
}

/// The same object and duplicate key rules as the prompt, with the original numbers if requested.
pub(crate) fn dumps_schema(value: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, value, true);
    out
}

struct Parser<'a> {
    text: &'a str,
    s: &'a [u8],
    i: usize,
    decimals: bool,
}

impl Parser<'_> {
    fn err<T>(&self, what: &'static str) -> Result<T, ParseError> {
        Err(ParseError::Syntax { at: self.i, what })
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    /// Python's JSON whitespace: space, tab, line feed, carriage return. Nothing else, not even U+00A0.
    fn ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.peek() {
            self.i += 1;
        }
    }

    fn literal(&mut self, word: &str, v: Value) -> Result<Value, ParseError> {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            self.err("expecting value")
        }
    }

    fn value(&mut self, depth: usize) -> Result<Value, ParseError> {
        match self.peek() {
            Some(b'"') => {
                self.i += 1;
                Ok(Value::Str(self.string()?))
            }
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'n') => self.literal("null", Value::Null),
            Some(b't') => self.literal("true", Value::Bool(true)),
            Some(b'f') => self.literal("false", Value::Bool(false)),
            Some(b'N') => self.literal("NaN", Value::Float(f64::NAN)),
            Some(b'I') => self.literal("Infinity", Value::Float(f64::INFINITY)),
            Some(b'-') if self.s[self.i..].starts_with(b"-Infinity") => self.literal("-Infinity", Value::Float(f64::NEG_INFINITY)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => self.err("expecting value"),
        }
    }

    /// `-? (0 | [1-9][0-9]*) (\.[0-9]+)? ([eE][+-]?[0-9]+)?`. A fraction or exponent that is not
    /// complete is left unread, as in CPython's scanner, and then fails as trailing text.
    fn number(&mut self) -> Result<Value, ParseError> {
        let digit = |b: Option<&u8>| matches!(b, Some(b'0'..=b'9'));
        let (start, mut i) = (self.i, self.i);
        if self.s[i] == b'-' {
            i += 1;
        }
        match self.s.get(i) {
            Some(b'0') => i += 1,
            Some(b'1'..=b'9') => {
                while digit(self.s.get(i)) {
                    i += 1;
                }
            }
            _ => return self.err("expecting value"),
        }
        let mut is_float = false;
        if self.s.get(i) == Some(&b'.') && digit(self.s.get(i + 1)) {
            i += 2;
            while digit(self.s.get(i)) {
                i += 1;
            }
            is_float = true;
        }
        if let Some(b'e' | b'E') = self.s.get(i) {
            let mut j = i + 1;
            if let Some(b'+' | b'-') = self.s.get(j) {
                j += 1;
            }
            if digit(self.s.get(j)) {
                while digit(self.s.get(j)) {
                    j += 1;
                }
                i = j;
                is_float = true;
            }
        }
        let literal = &self.text[start..i];
        if is_float {
            self.i = i;
            // Correctly rounded like Python's float(); out of range gives an infinity or a zero.
            let f = literal.parse().expect("a JSON number is a Rust float literal");
            return Ok(if self.decimals { Value::Decimal(f, literal.into()) } else { Value::Float(f) });
        }
        if literal.trim_start_matches('-').len() > MAX_INT_DIGITS {
            return self.err("integer exceeds Python's digit limit");
        }
        self.i = i;
        Ok(Value::Int(if literal == "-0" { "0".to_owned() } else { literal.to_owned() }))
    }

    /// The opening quote is already consumed.
    fn string(&mut self) -> Result<String, ParseError> {
        let mut out = String::new();
        loop {
            let start = self.i;
            while let Some(b) = self.peek() {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.i += 1;
            }
            out.push_str(&self.text[start..self.i]);
            match self.peek() {
                None => return self.err("unterminated string"),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    self.escape(&mut out)?;
                }
                Some(_) => return self.err("invalid control character in string"),
            }
        }
    }

    fn escape(&mut self, out: &mut String) -> Result<(), ParseError> {
        let c = match self.peek() {
            Some(b'"') => '"',
            Some(b'\\') => '\\',
            Some(b'/') => '/',
            Some(b'b') => '\u{8}',
            Some(b'f') => '\u{c}',
            Some(b'n') => '\n',
            Some(b'r') => '\r',
            Some(b't') => '\t',
            Some(b'u') => {
                self.i += 1;
                let unit = self.hex4()?;
                out.push(self.code_point(unit)?);
                return Ok(());
            }
            _ => return self.err("invalid escape"),
        };
        self.i += 1;
        out.push(c);
        Ok(())
    }

    /// A high surrogate joins a low surrogate escape that follows it directly; any other surrogate is lone.
    fn code_point(&mut self, unit: u32) -> Result<char, ParseError> {
        if (0xD800..0xDC00).contains(&unit) && self.s[self.i..].starts_with(b"\\u") {
            let back = self.i;
            self.i += 2;
            let low = self.hex4()?;
            if (0xDC00..0xE000).contains(&low) {
                let joined = 0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00);
                return Ok(char::from_u32(joined).expect("a surrogate pair is a scalar value"));
            }
            self.i = back;
        }
        Ok(char::from_u32(unit).unwrap_or('\u{fffd}'))
    }

    fn hex4(&mut self) -> Result<u32, ParseError> {
        let mut v = 0u32;
        for _ in 0..4 {
            let d = match self.peek() {
                Some(b @ b'0'..=b'9') => b - b'0',
                Some(b @ b'a'..=b'f') => b - b'a' + 10,
                Some(b @ b'A'..=b'F') => b - b'A' + 10,
                _ => return self.err("invalid \\uXXXX escape"),
            };
            v = (v << 4) | d as u32;
            self.i += 1;
        }
        Ok(v)
    }

    fn array(&mut self, depth: usize) -> Result<Value, ParseError> {
        if depth >= MAX_DEPTH {
            return Err(ParseError::TooDeep);
        }
        self.i += 1;
        self.ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.ws();
            match self.peek() {
                Some(b']') => {
                    self.i += 1;
                    return Ok(Value::Array(items));
                }
                Some(b',') => {
                    self.i += 1;
                    self.ws();
                }
                _ => return self.err("expecting ',' delimiter"),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, ParseError> {
        if depth >= MAX_DEPTH {
            return Err(ParseError::TooDeep);
        }
        self.i += 1;
        self.ws();
        let mut members: Vec<(String, Value)> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Value::Object(members));
        }
        loop {
            if self.peek() != Some(b'"') {
                return self.err("expecting property name enclosed in double quotes");
            }
            self.i += 1;
            let key = self.string()?;
            self.ws();
            if self.peek() != Some(b':') {
                return self.err("expecting ':' delimiter");
            }
            self.i += 1;
            self.ws();
            let value = self.value(depth + 1)?;
            self.ws();
            // A Python dict: a repeated key keeps its first position and takes the last value.
            let seen = if members.len() < INDEXED_FROM { members.iter().position(|(k, _)| *k == key) } else { index.get(&key).copied() };
            match seen {
                Some(at) => members[at].1 = value,
                None => {
                    members.push((key, value));
                    if members.len() == INDEXED_FROM {
                        index = members.iter().enumerate().map(|(at, (k, _))| (k.clone(), at)).collect();
                    } else if members.len() > INDEXED_FROM {
                        index.insert(members[members.len() - 1].0.clone(), members.len() - 1);
                    }
                }
            }
            match self.peek() {
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Value::Object(members));
                }
                Some(b',') => {
                    self.i += 1;
                    self.ws();
                }
                _ => return self.err("expecting ',' delimiter"),
            }
        }
    }
}

pub(super) fn write_value(out: &mut String, value: &Value, schema: bool) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(digits) => out.push_str(digits),
        Value::Decimal(_, literal) if schema => out.push_str(literal),
        Value::Float(f) | Value::Decimal(f, _) => write_float(out, *f),
        Value::Str(s) => write_str(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value(out, item, schema);
            }
            out.push(']');
        }
        Value::Object(members) => {
            out.push('{');
            for (i, (key, item)) in members.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_str(out, key);
                out.push_str(": ");
                write_value(out, item, schema);
            }
            out.push('}');
        }
    }
}

/// A string as `json.dumps(…, ensure_ascii=False)` writes it: only `"`, `\` and U+0000..U+001F are escaped.
pub fn write_str(out: &mut String, s: &str) {
    out.push('"');
    // Only ASCII bytes need escaping. Copy the plain prefix in one go.
    let first = s.bytes().position(|b| b < 0x20 || b == b'"' || b == b'\\').unwrap_or(s.len());
    out.push_str(&s[..first]);
    for c in s[first..].chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's `float.__repr__`: the shortest digits that read back to the same double, laid out
/// without an exponent when the decimal point falls within 16 digits to the right or 4 zeros to
/// the left of the first digit, otherwise as `d.ddde±XX`. JSON's `NaN` and `Infinity` spellings.
/// Splits `d[.ddd]e<exp>`, the output of `{:e}`, into its digits and its decimal exponent.
fn split_exponent_form(sci: &str) -> (String, i32) {
    let (mantissa, exp) = sci.split_once('e').expect("exponent form");
    (mantissa.chars().filter(|c| *c != '.').collect(), exp.parse().expect("decimal exponent"))
}

/// More significant digits than the exact decimal expansion of any double has (767).
const ALL_DIGITS: usize = 800;

/// The digits of Python's `repr` of a positive finite double, with the exponent of the first one:
/// the shortest decimal that reads back as `f`; if there are several, the closest to `f`; if two
/// are equally close, the one whose last digit is even (David Gay's `dtoa`, mode 0).
///
/// Rust's `{:e}` follows the first two rules but rounds a tie up: 1000000000000000.25 lies exactly
/// between …0.2 and …0.3, both of which read back as it; Python writes …0.2, Rust …0.3. A tie needs
/// `f` to be exactly the lower candidate followed by a 5, so it is looked for only when the last
/// digit is odd, and confirmed on the exact expansion.
fn shortest_digits(f: f64) -> (String, i32) {
    let (digits, exp) = split_exponent_form(&format!("{f:e}"));
    let n = digits.len();
    if digits.as_bytes()[n - 1] % 2 == 0 {
        return (digits, exp);
    }
    let mut below = digits.clone().into_bytes();
    below[n - 1] -= 1; // odd, so at least 1: no borrow
    let below = String::from_utf8(below).expect("ASCII digits");
    // Cheap test first: two more digits, correctly rounded, must read `below`, 5, 0.
    let (probe, probe_exp) = split_exponent_form(&format!("{:.*e}", n + 1, f));
    if probe_exp != exp || probe[..n] != below || &probe[n..] != "50" {
        return (digits, exp);
    }
    let (all, all_exp) = split_exponent_form(&format!("{:.*e}", ALL_DIGITS, f));
    let halfway = all_exp == exp && all[..n] == below && all.as_bytes()[n] == b'5' && all.bytes().skip(n + 1).all(|d| d == b'0');
    let reads_back = format!("{}e{}", below, exp - (n as i32 - 1)).parse::<f64>() == Ok(f);
    if halfway && reads_back {
        (below, exp)
    } else {
        (digits, exp)
    }
}

pub fn write_float(out: &mut String, f: f64) {
    if f.is_nan() {
        return out.push_str("NaN");
    }
    if f.is_infinite() {
        return out.push_str(if f > 0.0 { "Infinity" } else { "-Infinity" });
    }
    if f.is_sign_negative() {
        out.push('-');
    }
    if f == 0.0 {
        return out.push_str("0.0");
    }
    let (digits, exp) = shortest_digits(f.abs());
    let (n, point) = (digits.len() as i32, exp + 1); // the value is 0.DIGITS × 10^point
    if point <= -4 || point > 16 {
        out.push_str(&digits[..1]);
        if n > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    } else if point <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-point) as usize));
        out.push_str(&digits);
    } else if point >= n {
        out.push_str(&digits);
        out.extend(std::iter::repeat_n('0', (point - n) as usize));
        out.push_str(".0");
    } else {
        out.push_str(&digits[..point as usize]);
        out.push('.');
        out.push_str(&digits[point as usize..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round(text: &str) -> String {
        dumps(&parse(text).unwrap())
    }

    #[test]
    fn separators_and_literals_are_pythons() {
        assert_eq!(round(r#"{"a":1,"b":[1,2,3],"c":{"d":"e"}}"#), r#"{"a": 1, "b": [1, 2, 3], "c": {"d": "e"}}"#);
        assert_eq!(round("  {\"a\" :\n1 ,\t\"b\":\r\n[ ] }  "), r#"{"a": 1, "b": []}"#);
        assert_eq!(round("[true, false, null, {}, []]"), "[true, false, null, {}, []]");
        assert_eq!(round(r#"{"a": NaN, "b": Infinity, "c": -Infinity}"#), r#"{"a": NaN, "b": Infinity, "c": -Infinity}"#);
    }

    #[test]
    fn numbers_keep_their_kind() {
        assert_eq!(round("[0, -0, -1, 10, 1.50, 1e3, 1E-7, -0.0, 100e-2]"), "[0, 0, -1, 10, 1.5, 1000.0, 1e-07, -0.0, 1.0]");
        assert_eq!(round("123456789012345678901234567890"), "123456789012345678901234567890");
        assert_eq!(round("[1e400, -1e400, 1e-400]"), "[Infinity, -Infinity, 0.0]");
        let nines = "9".repeat(MAX_INT_DIGITS);
        assert_eq!(round(&nines), nines);
        assert!(matches!(parse(&format!("{nines}9")), Err(ParseError::Syntax { .. })));
        assert!(matches!(parse(&format!("-{nines}")), Ok(Value::Int(_))), "the sign is not a digit");
    }

    #[test]
    fn floats_print_like_python_repr() {
        let cases: [(f64, &str); 23] = [
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (9007199254740993.0, "9007199254740992.0"),
            (1e22, "1e+22"),
            (1e23, "1e+23"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (2.5e-5, "2.5e-05"),
            (123456789.12345679, "123456789.12345679"),
            (5e-324, "5e-324"),
            (f64::MAX, "1.7976931348623157e+308"),
            (0.1, "0.1"),
            (-1.5e-10, "-1.5e-10"),
            (100.0, "100.0"),
            (0.5, "0.5"),
            (-0.0, "-0.0"),
            (1.0 / 3.0, "0.3333333333333333"),
            (1.2345678901234568e-300, "1.2345678901234568e-300"),
            // Ties between two shortest candidates go to the even digit, as in Python. The sums are exact.
            (1e15 + 0.25, "1000000000000000.2"),
            (1e15 + 0.75, "1000000000000000.8"),
            (-(1e15 + 2.25), "-1000000000000002.2"),
            (8388608.0 + 1.0 / 1024.0, "8388608.000976562"),
            (1.0 / 1048576.0, "9.5367431640625e-07"),
        ];
        for (f, want) in cases {
            let mut got = String::new();
            write_float(&mut got, f);
            assert_eq!(got, want, "{f:e}");
        }
    }

    #[test]
    fn strings_decode_escapes_and_write_only_the_mandatory_ones() {
        assert_eq!(round(r#""\u00e9\ud83d\ude00\n\t\r\b\f\u0001\u001f\u007f\u2028\/\"\\""#), "\"é😀\\n\\t\\r\\b\\f\\u0001\\u001f\u{7f}\u{2028}/\\\"\\\\\"");
        assert_eq!(round(r#""\u00E9\u4E2D""#), "\"é中\"");
        assert_eq!(round(r#""\ud800""#), "\"\u{fffd}\"", "a lone high surrogate");
        assert_eq!(round(r#""\ud800\u0041x""#), "\"\u{fffd}Ax\"", "a high surrogate before an ordinary escape");
        assert_eq!(round(r#""\udc00\ud800""#), "\"\u{fffd}\u{fffd}\"", "low then high are two lone surrogates");
        assert_eq!(round(r#""\ude00\ud83d\ude00""#), "\"\u{fffd}😀\"");
    }

    #[test]
    fn duplicate_keys_keep_the_first_position_and_the_last_value() {
        assert_eq!(round(r#"{"a": 1, "b": 2, "a": 3}"#), r#"{"a": 3, "b": 2}"#);
        assert_eq!(round(r#"{"\u0061": 1, "a": 2}"#), r#"{"a": 2}"#);
        // The same through the hash index used for large objects.
        let mut text = String::from("{");
        for i in 0..100 {
            text += &format!("\"k{i}\": {i}, ");
        }
        text += "\"k3\": -3, \"k77\": -77}";
        let v = parse(&text).unwrap();
        let members = v.as_object().unwrap();
        assert_eq!(members.len(), 100);
        assert_eq!(members[3], ("k3".to_owned(), Value::Int("-3".into())));
        assert_eq!(members[77], ("k77".to_owned(), Value::Int("-77".into())));
        assert_eq!(members[99], ("k99".to_owned(), Value::Int("99".into())));
    }

    #[test]
    fn what_python_rejects_is_rejected() {
        for bad in [
            "",
            " ",
            "not json",
            "{'a': 1}",
            r#"{"a": 1,}"#,
            "[1,]",
            r#"{"a": 01}"#,
            "\"tab\there\"",
            r#"{"a": 1} x"#,
            "\u{feff}{}",
            "{}\u{a0}",
            "-",
            r#"{"a": 1"#,
            "1.",
            "1e",
            ".5",
            "+1",
            r#""\x41""#,
            r#""\u12""#,
            r#""\ud800\uZZZZ""#,
            "nul",
            "-Inf",
            "{\"a\"}",
            "[1 2]",
        ] {
            assert!(matches!(parse(bad), Err(ParseError::Syntax { .. })), "{bad:?} must not parse");
        }
    }

    #[test]
    fn nesting_is_bounded() {
        let deep = |n: usize| "[".repeat(n) + &"]".repeat(n);
        assert_eq!(round(&deep(MAX_DEPTH)), deep(MAX_DEPTH));
        assert_eq!(parse(&deep(MAX_DEPTH + 1)), Err(ParseError::TooDeep));
        let objects = "{\"a\":".repeat(MAX_DEPTH + 1) + "1" + &"}".repeat(MAX_DEPTH + 1);
        assert_eq!(parse(&objects), Err(ParseError::TooDeep));
        assert_eq!(parse(&"[".repeat(100_000)), Err(ParseError::TooDeep), "no stack overflow on hostile input");
    }
}

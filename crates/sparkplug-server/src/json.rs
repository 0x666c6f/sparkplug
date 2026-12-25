//! The JSON the server writes: response bodies and SSE events, compact, with object keys in the
//! order of API_AND_CLI.md §6.2 and §6.3 (`serde_json::Value` is a sorted map in this workspace).
//!
//! Reading requests is [`crate::template::pyjson`]'s job; its string and number writers are used
//! here too, so a float is written with the shortest digits that read back as the same value.
use std::fmt::Write as _;

use crate::template::pyjson;

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    UInt(u64),
    Float(f64),
    Str(String),
    Array(Vec<Json>),
    /// Fields in the order they are written.
    Object(Vec<(String, Json)>),
    /// Written already, by [`Json::compact`]: what is kept for long takes about a fifth of the
    /// memory this way.
    Written(String),
}

impl Json {
    /// An object with these fields, in this order.
    pub fn object<const N: usize>(fields: [(&str, Json); N]) -> Json {
        Json::Object(fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
    }

    /// Appends a field to an object.
    pub fn insert(&mut self, key: &str, value: Json) {
        if let Json::Object(o) = self {
            o.push((key.to_owned(), value));
        }
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(o) => o.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(a) => Some(a),
            _ => None,
        }
    }

    /// The value as compact JSON. A number JSON cannot express (NaN, an infinity) is `null`.
    pub fn compact(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    /// [`Json::compact`], appended to `out`.
    pub fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::UInt(u) => {
                let _ = write!(out, "{u}");
            }
            Json::Float(f) if !f.is_finite() => out.push_str("null"),
            Json::Float(f) => pyjson::write_float(out, *f),
            Json::Str(s) => pyjson::write_str(out, s),
            Json::Written(s) => out.push_str(s),
            Json::Array(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write(out);
                }
                out.push(']');
            }
            Json::Object(o) => {
                out.push('{');
                for (i, (k, v)) in o.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    pyjson::write_str(out, k);
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
        }
    }
}

impl From<&str> for Json {
    fn from(s: &str) -> Json {
        Json::Str(s.to_owned())
    }
}

impl From<String> for Json {
    fn from(s: String) -> Json {
        Json::Str(s)
    }
}

impl From<bool> for Json {
    fn from(b: bool) -> Json {
        Json::Bool(b)
    }
}

impl From<u32> for Json {
    fn from(u: u32) -> Json {
        Json::UInt(u as u64)
    }
}

impl From<u64> for Json {
    fn from(u: u64) -> Json {
        Json::UInt(u)
    }
}

impl From<usize> for Json {
    fn from(u: usize) -> Json {
        Json::UInt(u as u64)
    }
}

impl From<f64> for Json {
    fn from(f: f64) -> Json {
        Json::Float(f)
    }
}

/// A value of a request, to be repeated in its answer: the same numbers, the same order of keys.
impl From<&pyjson::Value> for Json {
    fn from(v: &pyjson::Value) -> Json {
        match v {
            pyjson::Value::Null => Json::Null,
            pyjson::Value::Bool(b) => Json::Bool(*b),
            pyjson::Value::Int(digits) => Json::Written(digits.clone()),
            pyjson::Value::Decimal(_, digits) => Json::Written(digits.to_string()),
            pyjson::Value::Float(f) => Json::Float(*f),
            pyjson::Value::Str(s) => Json::Str(s.clone()),
            pyjson::Value::Array(list) => Json::Array(list.iter().map(Json::from).collect()),
            pyjson::Value::Object(members) => Json::Object(members.iter().map(|(k, v)| (k.clone(), v.into())).collect()),
        }
    }
}

impl From<Vec<Json>> for Json {
    fn from(a: Vec<Json>) -> Json {
        Json::Array(a)
    }
}

impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(o: Option<T>) -> Json {
        o.map_or(Json::Null, Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_output_is_json_with_keys_in_order() {
        let mut v =
            Json::object([("id", "x".into()), ("n", 3u32.into()), ("none", Json::from(None::<u32>)), ("list", vec![Json::from(true), Json::from(1.5)].into())]);
        v.insert("z", Json::object([("text", "a\"b\n\u{1}é".into()), ("big", u64::MAX.into()), ("len", 7usize.into())]));
        let text = v.compact();
        assert_eq!(
            text,
            "{\"id\":\"x\",\"n\":3,\"none\":null,\"list\":[true,1.5],\"z\":{\"text\":\"a\\\"b\\n\\u0001é\",\"big\":18446744073709551615,\"len\":7}}"
        );
        // What it writes, serde_json reads back as the same value.
        let back: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(back["z"]["text"], "a\"b\n\u{1}é");
        assert_eq!(back["z"]["big"], u64::MAX);
        assert_eq!(v.get("n"), Some(&Json::UInt(3)));
        assert_eq!(v.get("list").and_then(Json::as_array).map(<[Json]>::len), Some(2));
        assert_eq!(Json::from(String::from("s")).compact(), "\"s\"");
        assert_eq!(Json::object([("a", Json::Written(v.compact())), ("b", 1u32.into())]).compact(), format!("{{\"a\":{text},\"b\":1}}"));
    }

    #[test]
    fn a_value_of_a_request_is_written_as_it_was_sent() {
        let sent = r#"{"z":1,"a":[null,true,"é\n",123456789012345678901234567890,0.1,-2.5],"m":{}}"#;
        assert_eq!(Json::from(&pyjson::parse(sent).unwrap()).compact(), sent);
        // What only Python's JSON has is null in an answer, which has to be JSON for everybody.
        assert_eq!(Json::from(&pyjson::parse("[NaN, Infinity, 1e2]").unwrap()).compact(), "[null,null,100.0]");
    }

    #[test]
    fn floats_are_valid_json_and_read_back_exactly() {
        for f in [0.0, -0.25, 1e-5, 1e16, -9999.0, 0.1 + 0.2, f64::MIN_POSITIVE, -1.7976931348623157e308, -3.4028234663852886e38] {
            let text = Json::from(f).compact();
            // serde_json's default number reader is fast rather than exact, so it only says "a number".
            assert!(serde_json::from_str::<serde_json::Value>(&text).unwrap().is_number(), "{text}");
            assert_eq!(text.parse::<f64>().unwrap(), f, "{text}");
        }
        // Not-a-number has no JSON form.
        assert_eq!(Json::Array(vec![f64::NAN.into(), f64::NEG_INFINITY.into(), (-0.25).into()]).compact(), "[null,null,-0.25]");
    }
}

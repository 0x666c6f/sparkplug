//! Strict reading of a checkpoint's configuration file.
//!
//! A converter that skips what it does not understand writes an artifact of another model, and
//! nothing downstream can tell: the tensors are all there. So a value of the wrong type and a key
//! the reader does not know are refused by name, never defaulted or dropped.
use serde_json::{Map, Value};

use crate::FormatError;

/// One JSON object of a configuration file and what to call it in a message.
#[derive(Debug, Clone)]
pub struct Keys<'a> {
    what: String,
    map: &'a Map<String, Value>,
}

impl<'a> Keys<'a> {
    pub fn of(v: &'a Value, what: impl Into<String>) -> Result<Keys<'a>, FormatError> {
        let what = what.into();
        match v.as_object() {
            Some(map) => Ok(Keys { what, map }),
            None => Err(FormatError::Inventory(format!("{what}: expected a JSON object"))),
        }
    }

    pub fn what(&self) -> &str {
        &self.what
    }

    /// The names in the object, set or not.
    pub fn names(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.map.keys().map(String::as_str)
    }

    /// The value of `key` when the file sets it: absent, `null`, `{}` and `[]` all say nothing.
    pub fn get(&self, key: &str) -> Option<&'a Value> {
        self.map.get(key).filter(|v| !is_unset(v))
    }

    fn typed<T>(&self, key: &str, want: &str, read: impl Fn(&'a Value) -> Option<T>) -> Result<Option<T>, FormatError> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => read(v).map(Some).ok_or_else(|| FormatError::Inventory(format!("{}: `{key}` is {v}, expected {want}", self.what))),
        }
    }

    pub fn num(&self, key: &str) -> Result<Option<f64>, FormatError> {
        self.typed(key, "a finite number", |v| v.as_f64().filter(|x| x.is_finite()))
    }
    /// A number that a kernel multiplies by or adds under a root: above 0 and finite in the FP32 it computes with.
    pub fn factor(&self, key: &str) -> Result<Option<f64>, FormatError> {
        let x = self.num(key)?;
        match x.filter(|&x| !(x as f32 > 0.0 && (x as f32).is_finite())) {
            Some(x) => self.shape_error(format!("`{key}` is {x}, not a positive number in FP32")),
            None => Ok(x),
        }
    }
    pub fn int(&self, key: &str) -> Result<Option<u64>, FormatError> {
        self.typed(key, "a non-negative integer", Value::as_u64)
    }
    pub fn flag(&self, key: &str) -> Result<Option<bool>, FormatError> {
        self.typed(key, "true or false", Value::as_bool)
    }
    pub fn str(&self, key: &str) -> Result<Option<&'a str>, FormatError> {
        self.typed(key, "a string", Value::as_str)
    }
    pub fn list(&self, key: &str) -> Result<Option<&'a [Value]>, FormatError> {
        self.typed(key, "a list", |v| v.as_array().map(Vec::as_slice))
    }
    pub fn object(&self, key: &str) -> Result<Option<Keys<'a>>, FormatError> {
        self.get(key).map(|v| Keys::of(v, format!("{} `{key}`", self.what))).transpose()
    }

    pub fn need_int(&self, key: &str) -> Result<u64, FormatError> {
        self.int(key)?.ok_or_else(|| FormatError::Inventory(format!("{}: missing integer {key}", self.what)))
    }
    pub fn need_num(&self, key: &str) -> Result<f64, FormatError> {
        self.num(key)?.ok_or_else(|| FormatError::Inventory(format!("{}: missing number {key}", self.what)))
    }

    /// `Unsupported`, with the file's name in front.
    pub fn refuse<T>(&self, why: impl std::fmt::Display) -> Result<T, FormatError> {
        Err(FormatError::Unsupported(format!("{}: {why}", self.what)))
    }

    /// `Inventory`, with the file's name in front: numbers that do not describe a model.
    pub fn shape_error<T>(&self, why: impl std::fmt::Display) -> Result<T, FormatError> {
        Err(FormatError::Inventory(format!("{}: {why}", self.what)))
    }

    /// Refuses every key the object sets that no list of `known` has. Names with a leading
    /// underscore are a tool's private notes (`_name_or_path`, `_commit_hash`) and pass.
    pub fn only(&self, known: &[&[&str]]) -> Result<(), FormatError> {
        let unknown: Vec<String> = self
            .map
            .iter()
            .filter(|(k, v)| !is_unset(v) && !k.starts_with('_') && !known.iter().any(|l| l.contains(&k.as_str())))
            .map(|(k, _)| format!("`{k}`"))
            .collect();
        if unknown.is_empty() {
            return Ok(());
        }
        self.refuse(format!(
            "{} {} not known to this converter, so it cannot tell whether the model depends on {} (remove what does not change the forward pass)",
            unknown.join(", "),
            if unknown.len() == 1 { "is" } else { "are" },
            if unknown.len() == 1 { "it" } else { "them" },
        ))
    }
}

/// The ids generation ends on: `generation_config.json`'s, which is what transformers generates
/// with, else `text`'s, the text model's `config.json`. A chat model ends its turn on one that is not in `config.json`.
pub(super) fn eos_ids(text: &Keys, generation: Option<&[u8]>) -> Result<Vec<u64>, FormatError> {
    let read = |k: &Keys| -> Result<Vec<u64>, FormatError> {
        match k.get("eos_token_id") {
            None => Ok(vec![]),
            Some(Value::Array(a)) => {
                a.iter().map(|v| v.as_u64().map_or_else(|| k.shape_error(format!("eos_token_id holds {v}")), Ok)).collect::<Result<Vec<_>, _>>()
            }
            Some(_) => Ok(k.int("eos_token_id")?.into_iter().collect()),
        }
    };
    let mut ids = vec![];
    if let Some(g) = generation {
        let f = "generation_config.json";
        let v: Value = serde_json::from_slice(g).map_err(|e| FormatError::Inventory(format!("{f}: {e}")))?;
        ids = read(&Keys::of(&v, f)?)?;
    }
    if ids.is_empty() {
        ids = read(text)?;
    }
    if ids.is_empty() {
        return text.refuse("no eos_token_id: nothing would end a generation");
    }
    Ok(ids)
}

fn is_unset(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Object(m) => m.is_empty(),
        Value::Array(a) => a.is_empty(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn wrong_types_and_unknown_keys_are_refused_by_name() {
        let v = json!({"a": 1, "b": 2.5, "c": "x", "d": null, "e": {}, "f": [], "_private": 7, "g": {"h": true}});
        let k = Keys::of(&v, "config.json").unwrap();
        assert_eq!((k.int("a").unwrap(), k.num("a").unwrap(), k.num("b").unwrap(), k.str("c").unwrap()), (Some(1), Some(1.0), Some(2.5), Some("x")));
        for unset in ["d", "e", "f", "absent"] {
            assert_eq!(k.get(unset), None, "{unset}");
        }
        let m = k.int("b").unwrap_err().to_string();
        assert!(m.contains("config.json: `b` is 2.5"), "{m}");
        assert!(k.num("c").is_err() && k.flag("a").is_err() && k.object("a").is_err() && k.need_int("d").is_err());
        // FP32 has its own ends: the last of these numbers are 0 and infinite in it, and the first are not.
        let v = json!({"good": [1e-45, 1e-6, 1, 3.4e38], "bad": [0, 0.0, -1e-6, 1e-46, 3.5e38, "1"]});
        let factor = |x: &Value| Keys::of(&json!({ "x": x }), "f").unwrap().factor("x");
        assert!(v["good"].as_array().unwrap().iter().all(|x| factor(x) == Ok(x.as_f64())));
        for x in v["bad"].as_array().unwrap() {
            assert!(matches!(factor(x), Err(FormatError::Inventory(m)) if m.contains("f: `x` is ")), "{x}");
        }
        assert_eq!(k.factor("absent"), Ok(None));
        let g = k.object("g").unwrap().unwrap();
        assert_eq!((g.what(), g.flag("h").unwrap()), ("config.json `g`", Some(true)));
        // Unset keys need no place in the list, nor do private ones.
        k.only(&[&["a", "b"], &["c", "g"]]).unwrap();
        let m = k.only(&[&["a", "b"]]).unwrap_err().to_string();
        assert!(m.contains("`c`, `g` are not known") && !m.contains("_private") && !m.contains("`d`"), "{m}");
        assert!(Keys::of(&json!([1]), "x").is_err());
    }
}

//! K, the drafts a step may verify, as an axis of a sweep: 0, 1, 2, or the server's own choice.
//!
//! A sparkplug server has a K of its own, which `/v1/models` names, and takes another one from a
//! request (`x_mtp_k`). Its own K is a number, or `auto` when the engine picks K for each program
//! from what a row costs and how often its draft is accepted. A request cannot ask for that choice:
//! it gets it by naming no K. So `auto` is measured by leaving the field out, on a server that says
//! `auto`, and refused on any other: a column called `auto` that ran at K = 2 would mislead.
use std::fmt;
use std::str::FromStr;

use serde_json::{json, Value};

/// The largest K a request may name.
pub const MAX: u64 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum K {
    Fixed(u64),
    /// The engine chooses.
    Auto,
}

impl K {
    /// As results and `/v1/models` write it: a number, or `"auto"`.
    pub fn json(self) -> Value {
        match self {
            K::Fixed(k) => json!(k),
            K::Auto => json!("auto"),
        }
    }

    /// Reads back what [`K::json`] wrote; `None` for anything else.
    pub fn from_json(v: &Value) -> Option<K> {
        match v {
            Value::String(s) if s == "auto" => Some(K::Auto),
            v => v.as_u64().map(K::Fixed),
        }
    }

    /// `x_mtp_k` of a request; `None` leaves the field out.
    pub fn field(self) -> Option<u64> {
        match self {
            K::Fixed(k) => Some(k),
            K::Auto => None,
        }
    }

    /// Whether requests at this K can carry a mode tag of sparkplug's: all of them decode without
    /// loss, and K = 0 has a tag of its own.
    pub fn allows_mode(self, mode: &str) -> bool {
        match self {
            K::Fixed(0) => mode == "lossless_k0",
            K::Fixed(_) => mode == "speculative",
            K::Auto => mode == "lossless_k0" || mode == "speculative",
        }
    }
}

impl fmt::Display for K {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            K::Fixed(k) => write!(f, "{k}"),
            K::Auto => f.write_str("auto"),
        }
    }
}

impl FromStr for K {
    type Err = String;

    fn from_str(s: &str) -> Result<K, String> {
        match s.parse() {
            _ if s == "auto" => Ok(K::Auto),
            Ok(k) if k <= MAX => Ok(K::Fixed(k)),
            _ => Err(format!("one of 0 to {MAX}, or auto")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_k_is_a_number_or_the_engines_choice() {
        let parsed = ["0", "1", "2", "auto"].map(|s| s.parse::<K>().unwrap());
        assert_eq!(parsed, [K::Fixed(0), K::Fixed(1), K::Fixed(2), K::Auto]);
        assert_eq!(parsed.map(|k| k.to_string()), ["0", "1", "2", "auto"]);
        assert_eq!(parsed.map(K::json), [json!(0), json!(1), json!(2), json!("auto")]);
        assert!(parsed.iter().all(|k| K::from_json(&k.json()) == Some(*k)));
        for bad in ["3", "-1", "", "AUTO", "2.0"] {
            assert_eq!(bad.parse::<K>(), Err("one of 0 to 2, or auto".into()), "{bad:?}");
        }
        for bad in [json!(null), json!("2"), json!(-1), json!([2])] {
            assert_eq!(K::from_json(&bad), None, "{bad}");
        }
        assert_eq!((K::Fixed(0).field(), K::Auto.field()), (Some(0), None), "K = 0 is asked for; the engine's choice is what no K gets");
    }

    #[test]
    fn a_mode_tag_belongs_to_a_k() {
        let modes = ["lossless_k0", "speculative", "lossy"];
        let allowed = |k: K| modes.map(|m| k.allows_mode(m));
        assert_eq!((allowed(K::Fixed(0)), allowed(K::Fixed(1)), allowed(K::Fixed(2))), ([true, false, false], [false, true, false], [false, true, false]));
        assert_eq!(allowed(K::Auto), [true, true, false], "the engine may find that no draft pays; it never turns lossy");
    }
}

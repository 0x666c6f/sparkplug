//! Why a schema has no grammar.
use crate::json::JsonError;
use std::fmt;

/// A schema that cannot be compiled, and the place in it that is the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaError {
    /// A JSON pointer into the schema, as a `$ref` writes it: `#/properties/age`.
    pub pointer: String,
    pub reason: Reason,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reason {
    NotJson(JsonError),
    /// A keyword with a value Draft 7 does not give it.
    Malformed {
        keyword: String,
        wants: &'static str,
    },
    /// A keyword that restricts the values and that this crate cannot enforce. It is never
    /// ignored: the output would not be what the schema promises.
    Unsupported(String),
    /// A `$ref` to something else than a place in the schema.
    Reference(String),
    /// A schema that applies to a value only if it applies to the same value.
    Circular,
    /// No JSON value conforms, or none within the allowed nesting.
    Unsatisfiable,
    /// The alternatives multiply, or nest, beyond the limits of the compiler.
    TooComplex,
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.reason {
            Reason::NotJson(e) => return write!(f, "the schema is not JSON: {e}"),
            Reason::Malformed { keyword, wants } => write!(f, "`{keyword}` must be {wants}")?,
            Reason::Unsupported(keyword) => write!(f, "`{keyword}` is not supported in a constrained output")?,
            Reason::Reference(to) => write!(f, "`$ref` to {to:?} is not a place in this schema")?,
            Reason::Circular => write!(f, "the schema refers to itself for the same value")?,
            Reason::Unsatisfiable => write!(f, "no JSON value conforms to the schema")?,
            Reason::TooComplex => write!(f, "the schema is too complex: too many alternatives, or too deep")?,
        }
        write!(f, " (at {})", self.pointer)
    }
}

impl std::error::Error for SchemaError {}

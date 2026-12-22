//! Constrained decoding for structured output: which tokens may follow, so that what a model
//! writes is a JSON text of a value that conforms to a schema.
//!
//! See `docs/V2_GRAMMAR_CONSTRAINED.md`.
#![forbid(unsafe_code)]
// Until the index over the vocabulary uses all of it.
#![allow(dead_code)]

mod automaton;
mod compile;
mod decimal;
mod error;
mod grammar;
mod json;
mod number;
mod options;
mod schema;
mod state;
mod text;

pub use error::{Reason, SchemaError};
pub use grammar::Grammar;
pub use json::JsonError;
pub use options::{Escapes, GrammarOptions, MemberOrder, NumberForm, Undeclared, Whitespace, DEFAULT_MAX_DEPTH};
pub use schema::Ignored;
pub use state::{Checkpoint, GrammarState};

/// No index: no node, no leaf, no string.
pub(crate) const NONE: u32 = u32::MAX;

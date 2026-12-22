//! Constrained decoding for structured output: which tokens may follow, so that what a model
//! writes is a JSON text of a value that conforms to a schema.
//!
//! See `docs/V2_GRAMMAR_CONSTRAINED.md`.
#![forbid(unsafe_code)]
// Until the index over the vocabulary uses all of it.
#![allow(dead_code)]

mod decimal;
mod json;
mod number;
mod text;

pub use json::JsonError;

/// No index: no node, no leaf, no string.
pub(crate) const NONE: u32 = u32::MAX;

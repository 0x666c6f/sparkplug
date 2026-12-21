//! sparkplug-exl3: CPU prototype of the optional EXL3-style trellis quantization of routed
//! experts (ROADMAP.md §11 track 3, ADR-010).
//!
//! A routed-expert matrix is cut into 16×16 sub-tiles. The 256 weights of a sub-tile are one
//! **trellis sequence**: a circular bit stream in which weight `i` is the value a procedural
//! codebook gives to the `L`-bit window that starts at bit `(i · h) >> 1`, where `h` is the rate in
//! half-bits per weight. `h = 4, 5, 6, 7, 8` gives 2.0, 2.5, 3.0, 3.5 and 4.0 bits per weight; for
//! even `h` this is the bitshift trellis of QTIP (arXiv 2406.11235), for odd `h` the shift
//! alternates between `⌊h/2⌋` and `⌈h/2⌉` bits. Decoding is one window read and one hash per
//! weight, with no dependence between weights; encoding is a Viterbi search.
//!
//! This crate is the reference and the oracle of ADR-010, not the converter of artifacts: it has no
//! Hessians and no LDLQ, it runs on the CPU, and nothing in the engine depends on it.
#![forbid(unsafe_code)]

pub mod baseline;
pub mod budget;
pub mod codebook;
pub mod matrix;
pub mod metrics;
pub mod recipe;
pub mod synth;
pub mod trellis;

pub use codebook::Codebook;
pub use matrix::{TrellisExpert, TrellisMatrix};
pub use recipe::{Recipe, RecipeProblem};
pub use trellis::{Decoder, Encoder, TailBiting, TrellisSpec};

use std::fmt;

/// Errors of the prototype.
#[derive(Debug, Clone, PartialEq)]
pub enum Exl3Error {
    /// The trellis parameters do not describe a valid code.
    Spec(String),
    /// A tensor shape the sub-tile layout cannot hold.
    Shape(String),
    /// A weight is NaN or infinite.
    NonFinite,
    /// A serialized record has the wrong size.
    Record(String),
    /// A recipe problem no assignment can satisfy: the byte budget is below the cheapest one, or an input is not a finite positive number.
    Budget(String),
}

impl fmt::Display for Exl3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}
impl std::error::Error for Exl3Error {}

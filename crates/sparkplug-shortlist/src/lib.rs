//! sparkplug-shortlist: CPU prototype of a certified two-stage LM head (docs/V2_SHORTLIST_QUANT.md).
//!
//! The LM head of NemoChonk-Nano scores 262,144 vocabulary rows of 3,072 weights for every final
//! hidden vector. Today's kernels (K13) do it in two stages, a 2.5-bit screen and an INT4 rescore
//! of the rows a tuned margin lets through. This crate asks what it costs to make such a head
//! *provably* equal to one exact pass:
//!
//! 1. **Screen** ([`screen`]): a cheap score for every row, with a radius the exact logit is
//!    proven to lie within. Quantized codes, a low-rank split, exact rows for a hot tier, tiers by
//!    token frequency, the trellis code of ADR-010 ([`trellis`]). On request also a joint radius,
//!    which bounds the errors of all rows together ([`spectral`]).
//! 2. **Rescore and certificate** ([`verify`]): the `M` rows with the highest upper bounds are the
//!    candidates, `M` from a ladder of 256, 1,024 and 4,096. Their logits are computed exactly.
//!    If the best of them is above every upper bound left out, the argmax is proven; with a
//!    bound of the normalizer ([`tail`]), so is the token a sampler draws. Otherwise the next
//!    rung, and after the last one the exact pass over the whole vocabulary. A probe of the 16 best
//!    scores in front of the ladder ([`TwoStageHead::with_probe`]) finds the `M` the argmax needs.
//!
//! Every path returns the token of `sparkplug_core::sampler` on the exact logits; the certificate
//! only decides how many bytes that takes. [`synth`] makes heavy-tailed contexts to measure it on,
//! [`stats`] counts hit rates and bytes, [`estimator`] prices a head on the GB10, [`fp`] is the
//! floating-point arithmetic the bounds are stated in.
//!
//! Vocabulary: `docs/GLOSSARY.md` keeps *shortlist* for the fixed token list of the draft head and
//! *draft* for the MTP drafter, so the code says **screen** for stage 1, **candidates** for the
//! rows of one step and **rescore** for stage 2. Only the name of the crate says shortlist.
#![forbid(unsafe_code)]

pub mod estimator;
pub mod fp;
pub mod head;
pub mod screen;
pub mod spectral;
pub mod stats;
pub mod synth;
pub mod tail;
pub mod trellis;
pub mod verify;

pub use head::ExactHead;
pub use screen::{Basis, ExactRows, LowRankScreen, QuantizedScreen, Screen, TieredScreen};
pub use stats::{ByteModel, StepBytes, Tally};
pub use verify::{Decision, Proof, Request, Screened, TwoStageHead};

use std::fmt;

/// Errors of the prototype.
#[derive(Debug, Clone, PartialEq)]
pub enum ShortlistError {
    /// A head, a range of rows or a basis whose shape does not fit.
    Shape(String),
    /// A weight or a hidden value is NaN or infinite.
    NonFinite,
    /// A screen that cannot be built as asked.
    Screen(String),
    /// Sampling parameters or a candidate ladder outside their ranges.
    Request(String),
    /// The trellis quantizer of sparkplug-exl3 refused the head.
    Trellis(String),
}

impl fmt::Display for ShortlistError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}
impl std::error::Error for ShortlistError {}

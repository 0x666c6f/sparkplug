//! Multi-stream step graphs, checked on CPU before a GPU worker builds them (ADR-013 §3, §5).
//!
//! - [`ir`]: a captured step program — launches with the byte ranges they read and write, event
//!   records and waits, on several streams in issue order.
//! - [`mod@validate`]: what makes such a capture correct (its form, capture structure, data hazards, PDL edges)
//!   and a bandwidth-bounded time model of it.
//! - [`flow`]: which launch wrote the bytes that another one reads.
//! - [`mod@schedule`]: when each launch runs by that time model, and what each lane does meanwhile.
//! - [`lanes`]: the gate of a fork, from launcher calls to a verdict. [`Fork`] takes down what the two lanes
//!   launch, lowers it to a [`Program`] with the bytes each call touches, and has it validated.
//! - [`moe`]: the trunk's MoE block as hybrid.rs emits it, on one stream or with the routed path
//!   forked onto a side stream, with the real scratch buffers and `SpkStepCtl` field offsets.
//! - [`l2hint`]: L2 prefetch-size and eviction hints for streamed weights, the rule that picks
//!   them per access pattern, and the PTX each choice compiles to on `sm_121a`.
//!
//! [`ir`], [`lanes`] and the function [`validate()`] are `sparkplug_core::backend::lanes`: hybrid.rs forks only
//! what that gate accepts, and can reach it there. The rest is this crate's.
pub use sparkplug_core::backend::lanes::{self, ir};

pub mod flow;
pub mod l2hint;
pub mod moe;
pub mod schedule;
pub mod validate;

pub use flow::{sources, Source};
pub use ir::{Node, Op, Program, Range, ORIGIN};
pub use lanes::{touches, Fork, Refused};
pub use schedule::{schedule, Lane, Schedule, Span};
pub use validate::{check, estimate, try_estimate, validate, well_formed};
pub use validate::{Estimate, HazardKind, Malformed, Rejected, Report, TimeModel, Violation, Warning};

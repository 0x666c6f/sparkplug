//! Multi-stream step graphs, checked on CPU before a GPU worker builds them (ADR-013 §3, §5).
//!
//! - [`ir`]: a captured step program — launches with the byte ranges they read and write, event
//!   records and waits, on several streams in issue order.
//! - [`mod@validate`]: what makes such a capture correct (capture structure, data hazards, PDL edges)
//!   and a bandwidth-bounded time model of it.
//! - [`lanes`]: the gate of a fork, from launcher calls to a verdict. [`Fork`] takes down what the two lanes
//!   launch, lowers it to a [`Program`] with the bytes each call touches, and has it validated.
//! - [`moe`]: the trunk's MoE block as hybrid.rs emits it, on one stream or with the routed path
//!   forked onto a side stream, with the real scratch buffers and `SpkStepCtl` field offsets.
//! - [`l2hint`]: L2 prefetch-size and eviction hints for streamed weights, the rule that picks
//!   them per access pattern, and the PTX each choice compiles to on `sm_121a`.
//!
//! The first three are `sparkplug_core::backend::lanes`, but for the time model: hybrid.rs forks only
//! what that gate accepts, and can reach it there.
pub use sparkplug_core::backend::lanes::{self, ir};

pub mod l2hint;
pub mod moe;
pub mod validate;

pub use ir::{Node, Op, Program, Range, ORIGIN};
pub use lanes::{touches, Fork, Refused};
pub use validate::{estimate, validate, Estimate, HazardKind, Report, TimeModel, Violation, Warning};

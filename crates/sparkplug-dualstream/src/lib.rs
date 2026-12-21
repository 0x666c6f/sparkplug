//! Multi-stream step graphs, checked on CPU before a GPU worker builds them (ADR-013 §3, §5).
//!
//! - [`ir`]: a captured step program — launches with the byte ranges they read and write, event
//!   records and waits, on several streams in issue order.
//! - [`validate`]: what makes such a capture correct (capture structure, data hazards, PDL edges)
//!   and a bandwidth-bounded time model of it.
//! - [`moe`]: the trunk's MoE block as hybrid.rs emits it, on one stream or with the routed path
//!   forked onto a side stream, with the real scratch buffers and `SpkStepCtl` field offsets.
//! - [`l2hint`]: L2 prefetch-size and eviction hints for streamed weights, the rule that picks
//!   them per access pattern, and the PTX each choice compiles to on `sm_121a`.
pub mod ir;
pub mod l2hint;
pub mod moe;
pub mod validate;

pub use ir::{Node, Op, Program, Range, ORIGIN};
pub use validate::{estimate, validate, Estimate, HazardKind, Report, TimeModel, Violation, Warning};

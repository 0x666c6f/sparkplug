//! sparkplug-spec: speculation beyond K = 2 and the routed-expert cost that comes with it
//! (docs/V2_SPEC_TREE.md). A CPU reference with no dependency; with feature `engine` its lookup
//! drafter and its hybrid drafter are host drafters of the engine
//! (`sparkplug_core::engine::HostDrafter`).
//!
//! A decode step reads the dense trunk once whatever its window holds, so a longer or wider
//! window is paid for almost entirely in routed experts: every row routes to its own experts and
//! the step streams their union. Four modules follow from that:
//!
//! - [`lookup`]: the **lookup drafter**. An n-gram index over the prompt and the emitted tokens
//!   finds the longest earlier occurrence of the current suffix and proposes what followed it. It
//!   streams no weight, which is why it can afford long drafts on copied text.
//! - [`tree`]: the **draft tree**. Drafts of several drafters (lookup, the MTP drafter, a block
//!   drafter) are merged by token into one tree, the best K nodes are kept, and the tree is laid
//!   out as the rows of a window with parent rows, position offsets and one attention bit set per
//!   row.
//! - [`verify`]: verification of a draft tree. Three rules, all of which emit exactly the trunk's
//!   distribution: equality with the token sampled from the trunk (the rule of K14, any tree),
//!   the same with Gumbel-coupled drafts, and rejection sampling against a declared draft
//!   distribution. The result is the accepted path, the bonus token and the indices that roll the
//!   KV arena and the GDP state ring back to it.
//! - [`coroute`]: the **co-routing planner**. From the routes of all rows of a window in one
//!   latent MoE it builds the `Groups` record K06 consumes (each distinct routed expert once, with
//!   the rows it serves), counts the bytes that streams, and can hold the union under a budget by
//!   dropping the rows that are not worth their experts.
//!
//! Two host drafters are built on the lookup index. [`drafter`] runs it as a decode loop does: one
//! chain per step, cut by a policy, calibrated by what verification accepted. [`hybrid`] runs it
//! beside the stock MTP drafter: lookup drafts where they beat the MTP window, MTP drafts
//! elsewhere, each as deep as its acceptance pays for. What the hybrid drafter knows comes from
//! [`offer`], the chains a sequence has on offer: behind its longest match, and in a copy that
//! broke, which [`trace`] follows. [`acceptance`] rates their drafts by the kind of match behind
//! them, and [`shape`] makes one window of several chains, joined or branching. [`automaton`] is
//! the index's rival, a suffix automaton: the tests and the replay hold the index to it.
//!
//! In the engine it is the engine that picks the windows, for all of its streams together
//! (`sparkplug_core::engine::batch`, ADR-003). It lends every request a drafter, which says what there is to
//! copy and how likely it is right.
//!
//! [`replay`] measures what any of these would have drafted on recorded token sequences, without a
//! model. [`projection`] is the step model of SPEC.md §4 with the window as a parameter, [`rng`] is
//! the counter-based generator of the engine and [`stats`] the tests' goodness-of-fit arithmetic.
//! [`census`] reads what a run wrote down about its drafts and its routes and says what that decides,
//! and [`json`] is what it reads files with.
//!
//! **No allocation after construction.** Every structure takes its capacities when it is built;
//! `tests/no_alloc.rs` runs each per-step entry point under a counting allocator.
#![forbid(unsafe_code)]

pub mod acceptance;
pub mod automaton;
pub mod census;
pub mod coroute;
pub mod drafter;
#[cfg(feature = "engine")]
pub mod engine;
pub mod hybrid;
pub mod json;
pub mod lookup;
pub mod offer;
pub mod projection;
pub mod replay;
pub mod rng;
pub mod shape;
pub mod stats;
pub mod trace;
pub mod tree;
pub mod verify;

mod frontier;

pub use automaton::SuffixAutomaton;
pub use coroute::{ByteReport, CoRoutePolicy, CoRouter, ExpertFormat, RouterConfig};
pub use drafter::{DraftPolicy, LookupDrafter};
pub use hybrid::{HybridConfig, HybridDrafter, MtpBeside, MtpDrafts, StepCosts};
pub use lookup::{LookupConfig, LookupIndex, LookupMatch};
pub use shape::Shape;
pub use tree::{DraftTree, NodeId, Sources, SpkTreeWindow, TreeBuilder, TreeShape};
pub use verify::{Draw, Outcome, Rollback, Row, Rule, SamplingParams, StepState, TargetRows, Verifier, VerifyInput};

use std::fmt;

/// A token id in the model's vocabulary (as `sparkplug_core::ids::TokenId`).
pub type TokenId = u32;
/// An absolute position in a sequence (as `sparkplug_core::ids::Position`).
pub type Position = u64;

/// Rows a window can hold: row 0 and up to 63 drafts. One `u64` then holds a row's attention set.
pub const MAX_ROWS: usize = 64;

/// Errors of the crate. The payload is a static description: building an error allocates nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecError {
    /// A configuration value outside its range.
    Config(&'static str),
    /// A fixed capacity would be exceeded.
    Capacity(&'static str),
    /// A draft tree that breaks one of its invariants.
    Tree(&'static str),
    /// Logits or candidates that do not describe the rows of the window.
    Rows(&'static str),
    /// A draft distribution that breaks the contract of the rejection rule.
    Draft(&'static str),
    /// A state ring too small for the window.
    Ring(&'static str),
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}
impl std::error::Error for SpecError {}

/// What `run` returns. For a test of what could go on for ever: it has to fail, not to hang.
#[cfg(test)]
fn within_a_minute<T: Send + 'static>(run: impl FnOnce() -> T + Send + 'static) -> T {
    let (done, came) = std::sync::mpsc::channel();
    std::thread::spawn(move || done.send(run()));
    came.recv_timeout(std::time::Duration::from_secs(60)).expect("it panicked, or it goes on")
}

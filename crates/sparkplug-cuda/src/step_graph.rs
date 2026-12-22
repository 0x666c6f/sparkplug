//! M2 step graphs (ROADMAP.md §5 items 3, 3a, 3b; ARCHITECTURE.md §9.3; CUDA_KERNELS.md §1.4).
//!
//! A decode step is a few hundred kernel launches. Captured once as a CUDA graph it is one
//! launch — provided nothing the host would have to write between steps is baked into it. This
//! module is that provision and the table of graphs built on it:
//!
//! | Module | What it holds |
//! |---|---|
//! | [`glue`] | `SpkSgArgs`, `SpkSgRecord` and the CPU definition of `spk_sg_begin` / `spk_sg_end`: the two glue launches that load a graph's working records from the batch view and store, advance and publish them |
//! | [`control`] | the control memory graphs are captured against (step control block, slot records, batch view, staging ring) and the host's side of it |
//! | [`key`] | `GraphKey` — B ∈ {1, 2, 4, 8}, K, the draft length L, head, part — and `GraphPolicy`: which graphs exist at start-up, which graph a step runs, padding to the next size, two launches above eight slots |
//! | [`table`] | `StepGraphs`: capture, replay, capture on first use, the eager fallback |
//! | `ffi` | (feature `cuda`) the nine C functions of `sparkplug_m2.h` and `M2Backend` for `CudaBackend` |
//! | [`launch`] | owned launcher calls, the M2 calls, and `M2Backend`, the seam's additive extension |
//! | [`reference`] | `RefM2`, the CPU oracle: the 14 families of `sparkplug-core` plus the M2 entry points |
//!
//! # A step, end to end
//!
//! ```text
//! fast path (B = 1)                      batched (B = 2, 4, 8)
//! ─────────────────                      ─────────────────────
//!                                        spk_sg_begin   batch window → working records 0..B
//! program of entry 0 on ctls[0]          program of entry b on ctls[b], b < B
//! spk_sg_end     advance, publish        spk_sg_end     advance, store back, publish, next window
//! ```
//!
//! * The fast path's working block *is* the slot's control block: nothing is copied, and K14
//!   advances position, context length and ring base in it as in M1. `spk_sg_end` adds the one
//!   thing the device did not do yet — moving the drafter's proposals into the window — so the
//!   host writes nothing between steps and reads one 128-byte record from pinned memory.
//! * The draft length varies from step to step (a draft is cut at a stop token, at a token
//!   outside the shortlist, at the end of the budget); a graph's row count cannot. The fast path
//!   therefore has one graph per length `L = 0 … K`, and the record says which the next step needs.
//! * A batch runs the smallest captured size that holds it. Padding entries repeat the first
//!   entry of the window and are marked (`SPK_CTL_IN_PADDING`); their results are dropped.
//!   More than eight slots are two launches, and `spk_sg_end` moves the window between them.
//! * A batch verifies the longest of its drafts, the shorter ones padded with a guess. Up to three
//!   slots draft at K = 2, more at K = 1.
//! * A shape whose capture fails runs as the same launch list, eagerly; for the default graph that
//!   is an error unless the policy allows it.
pub mod control;
#[cfg(feature = "cuda")]
pub mod ffi;
pub mod glue;
pub mod key;
pub mod launch;
pub mod reference;
pub mod table;

pub use control::{ControlMap, StepControl, DEFAULT_RING_RECORDS};
pub use glue::{SpkSgArgs, SpkSgRecord, SPK_CTL_IN_PADDING, SPK_NO_DRAFT, SPK_SG_ADVANCE, SPK_SG_MAX_ENTRIES, SPK_SG_PUBLISH};
pub use key::{GraphKey, GraphPolicy, PlannedLaunch};
pub use launch::{Launch, M2Backend, M2Call, OwnedCall};
pub use reference::RefM2;
pub use table::{GraphError, GraphState, GraphStats, PerEntry, Ran, StepEmitter, StepGraphs};

//! The 3-tap EAGLE-3 + HASS drafter of spark.cu v7 on sparkplug's MTP block (ADR-013 §2).
//!
//! The drafter is sparkplug's MTP block with new weights and one new input: the hidden vector it
//! pairs with a trunk row is `fin + fc_3tap([u(t₀) ‖ u(t₁) ‖ u(fin)])` instead of `fin`, where
//! `t₀`, `t₁` are the normed mixer inputs of blocks 3 and 21. Everything after that is the block
//! sparkplug already runs.
//!
//! - [`arch`]: the taps and the dimensions;
//! - [`inventory`]: the 25 tensors of the Hugging Face files, their payload layout, header checks;
//! - [`splug`]: HF tensor → sparkplug tensor and format, the conversion, the loader;
//! - [`forward`]: the CPU reference: capture, fusion, block, head, chained drafts;
//! - [`budget`]: the step's bytes for any K, `[ROOFLINE]` and `[ESTIMATE]` times.
pub mod arch;
pub mod budget;
pub mod forward;
pub mod inventory;
pub mod splug;

pub use arch::{Eagle3Arch, TapPoint};
pub use forward::{draft, BlockOut, DraftKv, DrafterWeights, Taps, TrunkRow};
pub use splug::{convert, load, plan, Precision};

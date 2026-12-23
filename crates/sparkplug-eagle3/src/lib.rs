//! The 3-tap EAGLE-3 + HASS drafter of spark.cu v7 on sparkplug's MTP block (ADR-013 §2).
//!
//! The drafter is sparkplug's MTP block with new weights and one new input: the hidden vector it
//! pairs with a trunk row is `fin + fc_3tap([u(t₀) ‖ u(t₁) ‖ u(fin)])` instead of `fin`, where
//! `t₀`, `t₁` are the normed mixer inputs of blocks 3 and 21. Everything after that is the block
//! sparkplug already runs.
//!
//! - [`arch`]: the taps and the dimensions;
//! - [`inventory`]: the 25 tensors of the Hugging Face files, their payload layout, header checks;
//! - [`sha256`]: the files' identity (the LFS object id the Hub publishes);
//! - [`splug`]: HF tensor → sparkplug tensor and format, the conversion, the loader;
//! - [`graft`]: a base `.splug` + a drafter file → a `.splug` with that drafter (`sparkplug convert
//!   --base … --eagle3 …`);
//! - [`export`]: prefill taps, top-K teacher logits and SPK3TAPS shards,
//! - [`fixture`]: synthetic drafters, drafter files and base artifacts for tests;
//! - [`forward`]: the CPU reference: capture, fusion, block, head, chained drafts;
//! - [`mod@replay`]: the drafts that a drafter would have made of an exported text, and the steps they save;
//! - [`budget`]: the step's bytes for any K, `[ROOFLINE]` and `[ESTIMATE]` times.
pub mod arch;
pub mod budget;
pub mod export;
pub mod fixture;
pub mod forward;
pub mod graft;
pub mod inventory;
pub mod replay;
pub mod sha256;
pub mod splug;

pub use arch::{Eagle3Arch, TapPoint};
pub use export::{
    capture_sequence, extract_top_k_logits, LogitDtype, RotatingTapShardWriter, TapConfig, TapPrefillProvider, TapRowSink, TapSequence, TapShardHeader,
    TapShardReader, TapShardWriter,
};
pub use forward::{draft, BlockOut, DraftKv, DrafterWeights, Taps, TrunkRow};
pub use graft::{graft, GraftError, GraftOptions, GraftReport};
pub use replay::{replay, walk, walk_priced, Estimate, Replay, Walk};
pub use splug::{convert, load, plan, FcFormat, Precision};

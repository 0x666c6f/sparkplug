//! Lossless dead-neuron pruning of MoE FFN experts, and the calibration of the router's pruning
//! thresholds from recorded routes (docs/V2_DEAD_NEURON_PRUNING.md).
pub mod analyze;
pub mod bits;
pub mod codec;
pub mod error;
pub mod eval;
pub mod fixture;
pub mod mask;
pub mod mmap;
pub mod numerics;
pub mod payload;
pub mod pipeline;
pub mod plan;
pub mod policy;
pub mod repack;
pub mod routes;
pub mod safetensors;
pub mod savings;
pub mod source;
pub mod splug;

pub use error::{PruneError, Result};

//! sparkplug-core: domain types, the six traits (`ModelArch`, `WeightStore`, `StatePool`,
//! `Sampler`, `Backend`, `Tokenizer`), the engine and the CPU reference backend.
//!
//! This crate depends on no other sparkplug crate and on no CUDA symbol (ARCHITECTURE.md §1).
pub mod arch;
pub mod backend;
pub mod backend_v3;
pub mod chat;
pub mod constraint;
pub mod cpu_affinity;
pub mod engine;
pub mod error;
pub mod geometry;
pub mod ids;
pub mod layouts;
pub mod numerics;
pub mod panics;
pub mod picture;
pub mod profile;
pub mod reference;
pub mod sampled_drafts;
pub mod sampler;
pub mod speculation;
pub mod state;
pub mod telemetry;
pub mod testing;
pub mod tokenizer;
pub mod tree;
pub mod weights;

pub use arch::*;
pub use backend::{Backend, DenseCall, KernelCall};
pub use engine::{Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, Generation, Health};
pub use error::*;
pub use ids::*;
pub use profile::{ProfileError, ProfileEvidence, ProfileResolution, ResolvedProfile, RuntimeProfile};
pub use sampler::{Sampler, SamplingParams};
pub use state::{CacheKey, CachePolicy, CachePriority, CacheRetention, HostStatePool, PoolConfig, RetentionLimits, StatePool};
pub use tokenizer::{ByteTokenizer, StreamDecoder, Tokenizer};
pub use weights::*;

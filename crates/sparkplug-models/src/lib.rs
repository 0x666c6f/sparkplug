//! sparkplug-models: architecture adapters (ARCHITECTURE.md §3.2).
//!
//! NemoChonk-Nano and the tiny fixture are one hybrid program ([`HybridArch`]) over different
//! dimensions; the block structure comes from the artifact's parameters. Dense GQA models (the
//! Llama-3 / Mistral-dense family, and Muse-Glimmer's text model) and the tiny dense fixtures are
//! one dense program ([`DenseArch`], ADR-011's `dense` runtime profile), beside which Muse-Glimmer has a
//! drafter ([`dflash`]). Qwen4 MoE has a program of its own ([`Qwen4Arch`]), next to the reference model
//! it is held to ([`qwen4`]).
//! [`model_from_store`] picks the program an artifact's architecture id names.
pub mod dense;
pub mod dflash;
pub mod hybrid;
pub mod qwen4;
pub mod rope;

use std::sync::Arc;

use sparkplug_core::arch::{ModelArch, WindowLimits};
use sparkplug_core::engine::RouterConfig;
use sparkplug_core::error::ArchError;
use sparkplug_core::weights::WeightStore;

pub use dense::{BoundDense, DenseArch, DenseDims, MuseBlock, WindowBuffers};
pub use dflash::DflashDims;
pub use hybrid::{arch_from_store, arch_with_window, BlockPlan, FfnKind, HybridArch, HybridDims, MixerKind, Routing};
pub use qwen4::Qwen4Arch;
pub use rope::{RopeParams, RopeScaling};

/// The architecture an artifact declares: the hybrid program (with the routing the engine
/// configures), the dense one, or Qwen4 MoE's.
pub fn model_from_store(store: &dyn WeightStore, router: &RouterConfig) -> Result<Arc<dyn ModelArch>, ArchError> {
    model_with_window(store, router, WindowLimits::V1)
}

/// [`model_from_store`] with the windows `window` and the state ring they need, for the hybrid
/// program ([`arch_with_window`]). The dense one has the windows of the drafter in its artifact
/// ([`DflashDims::max_drafts`]), or none.
pub fn model_with_window(store: &dyn WeightStore, router: &RouterConfig, window: WindowLimits) -> Result<Arc<dyn ModelArch>, ArchError> {
    if store.arch_id().is_dense() {
        return Ok(dense::dense_from_store(store)?);
    }
    if store.arch_id().is_qwen4() {
        if router.is_lossy() {
            let why = "its program runs all routes; router pruning (min_k, cum_mass) is the hybrid's";
            return Err(ArchError::Unsupported(format!("{}: {why}", store.arch_id().name())));
        }
        return Ok(Arc::new(Qwen4Arch::from_store(store)?));
    }
    Ok(arch_with_window(store, router, window)?)
}

/// Every tensor `arch` needs is in `store`, in the format and shape its program reads. Opening a
/// model asks, and binding it: an artifact that lacks a tensor is refused by name before anything
/// runs, instead of running as a smaller model.
pub(crate) fn check_tensors(arch: &dyn ModelArch, store: &dyn WeightStore) -> Result<(), ArchError> {
    for req in arch.required_tensors(store.recipe()) {
        let at = format!("{:?} layer {:?}", req.role, req.layer);
        let d = store.tensor(req.role, req.layer).map_err(|e| ArchError::MissingTensor(format!("{at}: {e}")))?.desc;
        if d.format() != Some(req.format) || d.dims() != req.shape.as_slice() {
            return Err(ArchError::BadShape(format!("{at}: {:?} {:?}, expected {:?} {:?}", d.format(), d.dims(), req.format, req.shape)));
        }
    }
    Ok(())
}

/// The tiny dense test architecture: three blocks of GQA (4 q heads over 2 KV heads, head_dim 16)
/// and SwiGLU (hidden 128), D = 64, V = 512.
pub mod tiny_dense {
    use super::DenseArch;
    use sparkplug_core::error::ArchError;
    use sparkplug_core::ids::ArchId;
    use sparkplug_core::weights::WeightStore;

    pub fn from_store(store: &dyn WeightStore) -> Result<DenseArch, ArchError> {
        if store.arch_id() != ArchId::TINY_DENSE {
            return Err(ArchError::Unsupported(format!("not a tiny-dense artifact ({})", store.arch_id().name())));
        }
        DenseArch::from_store(store)
    }
}

/// A dense GQA model (`DENSE_GQA`): Llama-3 / Mistral-dense shapes, any layer count.
pub mod dense_gqa {
    use super::DenseArch;
    use sparkplug_core::error::ArchError;
    use sparkplug_core::ids::ArchId;
    use sparkplug_core::weights::WeightStore;

    pub fn from_store(store: &dyn WeightStore) -> Result<DenseArch, ArchError> {
        if store.arch_id() != ArchId::DENSE_GQA {
            return Err(ArchError::Unsupported(format!("not a dense GQA artifact ({})", store.arch_id().name())));
        }
        DenseArch::from_store(store)
    }
}

/// The tiny test architecture: two blocks (GDP + dense MLP, DSA + latent MoE), D = 64, V = 512.
pub mod tiny_fixture {
    use super::{HybridArch, Routing};
    use sparkplug_core::error::ArchError;
    use sparkplug_core::ids::ArchId;
    use sparkplug_core::weights::WeightStore;

    /// Binds the tiny fixture's architecture to a store holding a tiny-fixture artifact.
    pub fn from_store(store: &dyn WeightStore) -> Result<HybridArch, ArchError> {
        if store.arch_id() != ArchId::TINY_FIXTURE {
            return Err(ArchError::Unsupported(format!("not a tiny-fixture artifact ({})", store.arch_id().name())));
        }
        HybridArch::from_store(store, Routing::unpruned())
    }
}

/// NemoChonk-Nano: 40 blocks (32 GDP, 8 DSA; 28 latent MoE, 4 dense MLP), D = 3072, V = 262,144.
pub mod nemochonk_nano {
    use super::{HybridArch, Routing};
    use sparkplug_core::engine::RouterConfig;
    use sparkplug_core::error::ArchError;
    use sparkplug_core::ids::ArchId;
    use sparkplug_core::weights::WeightStore;

    pub fn from_store(store: &dyn WeightStore, router: &RouterConfig) -> Result<HybridArch, ArchError> {
        if store.arch_id() != ArchId::NEMOCHONK_NANO {
            return Err(ArchError::Unsupported(format!("not a NemoChonk-Nano artifact ({})", store.arch_id().name())));
        }
        HybridArch::from_store(store, Routing::from_config(router))
    }
}

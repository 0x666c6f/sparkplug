//! sparkplug-models: architecture adapters (ARCHITECTURE.md §3.2).
//!
//! NemoChonk-Nano and the tiny fixture are one hybrid program ([`HybridArch`]) over different
//! dimensions; the block structure comes from the artifact's inventory.
pub mod hybrid;

pub use hybrid::{arch_from_store, arch_with_window, BlockPlan, FfnKind, HybridArch, HybridDims, MixerKind, Routing};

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

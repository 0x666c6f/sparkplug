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

use serde_json::Value;
use sparkplug_core::arch::{ModelArch, WindowLimits};
use sparkplug_core::engine::RouterConfig;
use sparkplug_core::error::ArchError;
use sparkplug_core::layouts::{int4_stride, mxfp8_stride, packed_int4, ExpertGeom};
use sparkplug_core::weights::{TensorFormat, TensorRole, WeightStore};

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

/// Every tensor `arch` needs has the bytes and the strides that its format gives its shape. A launch reads what
/// an address, a shape and a stride say, whatever is there. `MmapStore` compares them when it opens a file;
/// binding asks any store.
pub(crate) fn check_layouts(arch: &dyn ModelArch, store: &dyn WeightStore) -> Result<(), ArchError> {
    use TensorFormat::*;
    const RUN: u64 = packed_int4::RUN as u64;
    for req in arch.required_tensors(store.recipe()) {
        let d = store.tensor(req.role, req.layer)?.desc;
        let [n, k, m] = [0, 1, 2].map(|i| req.shape.get(i).map_or(1, |x| *x as u64));
        let values = |bytes: u64| req.shape.iter().try_fold(bytes, |b, x| b.checked_mul(*x as u64)) == Some(d.bytes);
        let every = |count: u64, stride: u64| d.stride_bytes == stride && count.checked_mul(stride) == Some(d.bytes);
        let tiles = |rows: u64, columns: u64, stride: u64| d.tile_rows as u64 == rows && n % rows == 0 && k % columns == 0 && every(n / rows, stride);
        let experts = |(planes, record): ([u64; 4], u64)| d.sub_offsets == planes && every(n, record);
        let geom = ExpertGeom { n_mid: k as usize, k_lat: m as usize };
        let as_shaped = match req.format {
            RawBf16 => values(2),
            RawF32 | RawU32 => values(4),
            Int4G32T16 => tiles(16, 32, int4_stride(k)),
            Mxfp8T16 => tiles(16, 32, mxfp8_stride(k)),
            // The embeddings are looked up by the row.
            PackedInt4G256 if req.role == TensorRole::EmbedTok => tiles(1, RUN, packed_int4::row_stride(k)),
            PackedInt4G256 => tiles(16, RUN, packed_int4::tile_stride(k)),
            W25Q2 => experts(geom.w25_sub_offsets()),
            Mxfp4 => experts(geom.mxfp4_sub_offsets()),
            Q2G64Codes => every(n, k * 256),
            Q2G64Params => every(n, k * 64),
            // Of no program that asks here.
            RawE4M3 | Mxfp4S2 | Fp8B128 | Nvfp4 => false,
        };
        if !as_shaped {
            let has = format!("{} bytes, a stride of {} and planes at {:?}", d.bytes, d.stride_bytes, d.sub_offsets);
            return Err(ArchError::BadShape(format!("{:?} layer {:?}: {has} are not {} {:?}", req.role, req.layer, req.format.name(), req.shape)));
        }
    }
    Ok(())
}

/// A number above 0 that is one in FP32 too.
pub(crate) fn positive(v: &Value) -> Option<f32> {
    v.as_f64().map(|x| x as f32).filter(|x| x.is_finite() && *x > 0.0)
}

/// `v`, the parameter `name` that activations are divided or scaled by; `default` if the file has none.
pub(crate) fn scale(v: &Value, name: &str, default: f32) -> Result<f32, ArchError> {
    if v.is_null() {
        return Ok(default);
    }
    positive(v).ok_or_else(|| ArchError::BadShape(format!("params.json: {name} is {v}, expected a number above 0")))
}

/// The positions a model is served over: `max_position_embeddings` if the file has it, and `cap` at most.
pub(crate) fn context(params: &Value, cap: u32) -> Result<u32, ArchError> {
    let v = &params["max_position_embeddings"];
    match v.as_f64() {
        None if v.is_null() => Ok(cap),
        Some(n) if n >= 1.0 => Ok(n.min(cap as f64) as u32),
        _ => Err(ArchError::BadShape(format!("params.json: max_position_embeddings is {v}, expected a number of tokens"))),
    }
}

/// Four times the product of `sizes` (`what`) is a number of 32 bits. The rows of a projection, the widths of the
/// scratch and the bytes of a KV row are at most that, and are counted in `u32`. A part that the model does not have may
/// be of size 0. Its other sizes are multiplied all the same, so a 0 hides none of them here.
pub(crate) fn fits(what: &str, sizes: &[u32]) -> Result<(), ArchError> {
    match sizes.iter().try_fold(4u32, |n, s| n.checked_mul((*s).max(1))) {
        Some(_) => Ok(()),
        None => Err(ArchError::BadShape(format!("params.json: {what} {sizes:?} is more than this runtime counts"))),
    }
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

/// The name that the rig of the integration tests has for this crate.
#[cfg(test)]
extern crate self as sparkplug_models;
#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod common;
#[cfg(test)]
mod layered_pictures;
#[cfg(test)]
mod packed_rows;

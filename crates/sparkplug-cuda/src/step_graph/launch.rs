//! What a step graph is made of: the 14 launcher calls of seam S2, owned, and the M2 entry points
//! of `include/sparkplug_m2.h`.
//!
//! `sparkplug-core`'s `KernelCall` borrows its argument struct and its `Backend` trait is closed
//! over the 14 families. The M2 entry points are additive, so they get their own call type
//! ([`M2Call`]) and their own trait ([`M2Backend`]) next to the seam instead of new variants
//! inside it: nothing in `sparkplug-core` changes, and a backend that implements only `Backend`
//! still runs every program of M1.
pub use sparkplug_core::backend::OwnedCall;
use sparkplug_core::backend::*;
use sparkplug_core::error::BackendError;

use super::glue::SpkSgArgs;

/// One call of an M2 entry point (`spk_sg_*`, `spk_m2_*`), arguments by value.
// The variants differ in size by design (one or two argument structs); calls are built on the
// stack, passed by reference and kept only in a captured launch list.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy)]
pub enum M2Call {
    /// `spk_sg_begin`: gathers the working records of a batched graph.
    SgBegin(SpkSgArgs),
    /// `spk_sg_end`: advances the windows, stores the working records back, publishes.
    SgEnd(SpkSgArgs),
    /// `spk_m2_draft_head_screen` (L1).
    DraftHeadScreen(SpkHeadArgs),
    /// `spk_m2_mxfp4_w2_sparse` (L2).
    SparseW2(SpkExpertArgs),
    /// `spk_m2_gdp_decode_factor` (L3).
    GdpDecodeFactor(SpkGdpDecodeArgs),
    /// `spk_m2_gdp_materialize` (L3).
    GdpMaterialize(SpkGdpDecodeArgs),
    /// `spk_m2_router_latent` (L4): K05, then K03 `latent_down`.
    RouterLatent(SpkRouterArgs, SpkLinearArgs),
    /// `spk_m2_dsa_select` (L4): K11 append, K03 `wq_b`, K11 top-k. `ops` is `APPEND | TOPK`.
    DsaSelect(SpkDsaIndexArgs, SpkLinearArgs),
    /// `spk_m2_experts_latent_up` (L4): K06 / K08, then K03 `latent_up`.
    ExpertsLatentUp(SpkExpertArgs, SpkLinearArgs),
}

impl M2Call {
    /// The C function behind the call.
    pub fn name(&self) -> &'static str {
        match self {
            M2Call::SgBegin(_) => "spk_sg_begin",
            M2Call::SgEnd(_) => "spk_sg_end",
            M2Call::DraftHeadScreen(_) => "spk_m2_draft_head_screen",
            M2Call::SparseW2(_) => "spk_m2_mxfp4_w2_sparse",
            M2Call::GdpDecodeFactor(_) => "spk_m2_gdp_decode_factor",
            M2Call::GdpMaterialize(_) => "spk_m2_gdp_materialize",
            M2Call::RouterLatent(..) => "spk_m2_router_latent",
            M2Call::DsaSelect(..) => "spk_m2_dsa_select",
            M2Call::ExpertsLatentUp(..) => "spk_m2_experts_latent_up",
        }
    }

    /// Launcher calls of the 14-family interface this one call stands for (1 unless it is a
    /// fused entry point of L4).
    pub fn stands_for(&self) -> u32 {
        match self {
            M2Call::RouterLatent(..) | M2Call::ExpertsLatentUp(..) => 2,
            M2Call::DsaSelect(..) => 3,
            _ => 1,
        }
    }
}

/// One element of a launch list: what a backend enqueues, in order.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy)]
pub enum Launch {
    Kernel(OwnedCall),
    M2(M2Call),
    Copy(BufSlice, BufSlice),
}

impl Launch {
    /// A short name for traces and tests: the family id or the M2 function.
    pub fn name(&self) -> &'static str {
        match self {
            Launch::Kernel(c) => c.family(),
            Launch::M2(c) => c.name(),
            Launch::Copy(..) => "copy",
        }
    }
}

/// A backend that also executes the M2 entry points. Implemented by the CUDA backend (feature
/// `cuda`, `step_graph::ffi`) and by the CPU oracle [`super::reference::RefM2`].
pub trait M2Backend: Backend {
    /// Enqueues one M2 call; inside a capture it becomes part of the graph like any launch.
    fn launch_m2(&mut self, call: &M2Call) -> Result<(), BackendError>;
    /// `self` as the 14-family backend a program emits into.
    fn as_backend(&mut self) -> &mut dyn Backend;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_calls_round_trip_every_family() {
        let (e, r, l, ro, x, g, gp, d, s, h, sv) = (
            SpkEmbedGatherArgs { rows: 3, ..Default::default() },
            SpkResidNormArgs { rows: 4, ..Default::default() },
            SpkLinearArgs { rows: 5, ..Default::default() },
            SpkRouterArgs { rows: 6, ..Default::default() },
            SpkExpertArgs { rows: 7, ..Default::default() },
            SpkGdpDecodeArgs { rows: 8, ..Default::default() },
            SpkGdpPrefillArgs { rows: 9, ..Default::default() },
            SpkDsaIndexArgs { rows: 10, ..Default::default() },
            SpkSmqaArgs { rows: 11, ..Default::default() },
            SpkHeadArgs { rows: 12, ..Default::default() },
            SpkSampleArgs { rows: 13, ..Default::default() },
        );
        let calls = [
            KernelCall::EmbedGather(&e),
            KernelCall::ResidNorm(&r),
            KernelCall::LinearDecode(&l),
            KernelCall::LinearPrefill(&l),
            KernelCall::RouterTopk(&ro),
            KernelCall::W25Decode(&x),
            KernelCall::W25Prefill(&x),
            KernelCall::Mxfp4Moe(&x),
            KernelCall::GdpDecode(&g),
            KernelCall::GdpPrefill(&gp),
            KernelCall::DsaIndex(&d),
            KernelCall::SmqaAttend(&s),
            KernelCall::HeadScreen(&h),
            KernelCall::SampleVerify(&sv),
        ];
        let families: Vec<&str> = calls.iter().map(|c| OwnedCall::of(c).family()).collect();
        assert_eq!(families, ["K01", "K02", "K03", "K04", "K05", "K06", "K07", "K08", "K09", "K10", "K11", "K12", "K13", "K14"]);
        for c in &calls {
            let owned = OwnedCall::of(c);
            assert_eq!(format!("{:?}", owned.as_call()), format!("{c:?}"));
        }
    }

    #[test]
    fn fused_calls_account_for_the_launchers_they_replace() {
        let fused = [
            M2Call::RouterLatent(Default::default(), Default::default()),
            M2Call::DsaSelect(Default::default(), Default::default()),
            M2Call::ExpertsLatentUp(Default::default(), Default::default()),
        ];
        assert_eq!(fused.iter().map(M2Call::stands_for).collect::<Vec<_>>(), [2, 3, 2]);
        assert_eq!(M2Call::SgEnd(SpkSgArgs::default()).stands_for(), 1);
        assert_eq!(Launch::M2(fused[1]).name(), "spk_m2_dsa_select");
    }
}

//! The M2 entry points of `include/sparkplug_m2.h` and `M2Backend` for the CUDA backend
//! (feature `cuda`).
//!
//! Additive like the header: `crate::ffi` keeps the 30 functions of seam S2, and the ten
//! functions here are declared next to the Rust mirrors of their argument structs.
#![allow(non_camel_case_types)]
use sparkplug_core::backend::*;
use sparkplug_core::error::BackendError;

use super::glue::SpkSgArgs;
use super::launch::{M2Backend, M2Call};
use crate::ffi::{SpkRt, SpkStatus};
use crate::CudaBackend;

unsafe extern "C" {
    pub fn spk_sg_begin(rt: *mut SpkRt, a: *const SpkSgArgs) -> SpkStatus;
    pub fn spk_sg_end(rt: *mut SpkRt, a: *const SpkSgArgs) -> SpkStatus;
    pub fn spk_m2_draft_head_screen(rt: *mut SpkRt, a: *const SpkHeadArgs) -> SpkStatus;
    pub fn spk_m2_mxfp4_w2_sparse(rt: *mut SpkRt, a: *const SpkExpertArgs) -> SpkStatus;
    pub fn spk_m2_gdp_decode_factor(rt: *mut SpkRt, a: *const SpkGdpDecodeArgs) -> SpkStatus;
    pub fn spk_m2_gdp_materialize(rt: *mut SpkRt, a: *const SpkGdpDecodeArgs) -> SpkStatus;
    pub fn spk_m2_router_latent(rt: *mut SpkRt, r: *const SpkRouterArgs, l: *const SpkLinearArgs) -> SpkStatus;
    pub fn spk_m2_dsa_select(rt: *mut SpkRt, a: *const SpkDsaIndexArgs, l: *const SpkLinearArgs) -> SpkStatus;
    pub fn spk_m2_experts_latent_up(rt: *mut SpkRt, e: *const SpkExpertArgs, l: *const SpkLinearArgs) -> SpkStatus;
    pub fn spk_m2_sample_weights(rt: *mut SpkRt, logits: *const f32, weights: *mut f64, n: u32, temperature: f32, best: f32) -> SpkStatus;

    static spk_m2_abi_table_len: u64;
    static spk_m2_abi_table: [u64; 0];
}

/// `sizeof` and `offsetof` of `SpkSgArgs` and `SpkSgRecord` as nvcc sees them, in the order of
/// [`super::glue::abi_layout`].
pub fn c_layout() -> Vec<u64> {
    // SAFETY: step_graph_ffi.cu defines `spk_m2_abi_table` with exactly `spk_m2_abi_table_len`
    // elements and never writes either.
    unsafe {
        let n = spk_m2_abi_table_len as usize;
        std::slice::from_raw_parts(std::ptr::addr_of!(spk_m2_abi_table) as *const u64, n).to_vec()
    }
}

/// Enqueues one M2 call on the runtime's stream.
///
/// # Safety
///
/// `rt` is a live runtime; every pointer inside the call's argument structs is a device address
/// of that runtime (or of a region it adopted) with the extent the entry point's contract in
/// `sparkplug_m2.h` gives it.
pub(crate) unsafe fn launch(rt: *mut SpkRt, call: &M2Call) -> SpkStatus {
    // SAFETY: the argument structs are #[repr(C)] mirrors held to the headers (build.rs for the
    // seam's, `glue` tests and `spk_m2_abi_table` for the two M2 ones); the rest is the caller's.
    unsafe {
        match call {
            M2Call::SgBegin(a) => spk_sg_begin(rt, a),
            M2Call::SgEnd(a) => spk_sg_end(rt, a),
            M2Call::DraftHeadScreen(a) => spk_m2_draft_head_screen(rt, a),
            M2Call::SparseW2(a) => spk_m2_mxfp4_w2_sparse(rt, a),
            M2Call::GdpDecodeFactor(a) => spk_m2_gdp_decode_factor(rt, a),
            M2Call::GdpMaterialize(a) => spk_m2_gdp_materialize(rt, a),
            M2Call::RouterLatent(r, l) => spk_m2_router_latent(rt, r, l),
            M2Call::DsaSelect(a, l) => spk_m2_dsa_select(rt, a, l),
            M2Call::ExpertsLatentUp(e, l) => spk_m2_experts_latent_up(rt, e, l),
        }
    }
}

impl M2Backend for CudaBackend {
    fn launch_m2(&mut self, call: &M2Call) -> Result<(), BackendError> {
        let Some(profile) = self.profile.clone() else { return self.inner.launch_m2(call) };
        // Profiling mode, as for the 14 families: one sync after the call, its wall time under
        // the C function's name.
        let t0 = std::time::Instant::now();
        self.inner.launch_m2(call)?;
        self.inner.sync()?;
        let seconds = t0.elapsed().as_secs_f64();
        let mut p = profile.0.lock().unwrap();
        let f = p.families.entry(call.name()).or_default();
        f.launches += 1;
        f.seconds += seconds;
        Ok(())
    }
    fn as_backend(&mut self) -> &mut dyn Backend {
        self
    }
}

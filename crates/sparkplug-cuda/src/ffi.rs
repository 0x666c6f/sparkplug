//! CUDA runtime and kernel entry points from `include/sparkplug_cuda.h`,
//! including the EAGLE-3 specializations, the scale packer from `include/sparkplug_s2.h`, and what stores
//! W2 of experts by column from `include/sparkplug_columns.h`.
#![allow(non_camel_case_types)]
use std::ffi::{c_char, c_void};

use sparkplug_core::backend::*;

pub type SpkStatus = i32;

#[repr(C)]
pub struct SpkRt {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct SpkGraph {
    _opaque: [u8; 0],
}

/// `SpkVmmInfo` of the header: whether the device gives memory on demand, and how much of what is reserved has
/// memory now.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpkVmmInfo {
    pub supported: u32,
    pub slabs: u32,
    pub chunk_bytes: u64,
    pub reserved_bytes: u64,
    pub committed_bytes: u64,
}
// The shim asserts the same of its own.
const _: () = assert!(std::mem::size_of::<SpkVmmInfo>() == 32 && std::mem::offset_of!(SpkVmmInfo, committed_bytes) == 24);

unsafe extern "C" {
    pub fn spk_rt_probe(out: *mut SpkDeviceInfo) -> SpkStatus;
    pub fn spk_rt_create(flags: u32, out: *mut *mut SpkRt) -> SpkStatus;
    pub fn spk_rt_destroy(rt: *mut SpkRt);
    pub fn spk_rt_register(rt: *mut SpkRt, host: *mut c_void, bytes: u64, flags: u32, dev: *mut *mut c_void) -> SpkStatus;
    pub fn spk_rt_unregister(rt: *mut SpkRt, host: *mut c_void) -> SpkStatus;
    pub fn spk_rt_alloc(rt: *mut SpkRt, bytes: u64, mem_class: u32, host: *mut *mut c_void, dev: *mut *mut c_void) -> SpkStatus;
    pub fn spk_rt_free(rt: *mut SpkRt, dev: *mut c_void, mem_class: u32) -> SpkStatus;
    pub fn spk_rt_alloc_demand(rt: *mut SpkRt, bytes: u64, mem_class: u32, dev: *mut *mut c_void, chunk_bytes: *mut u64) -> SpkStatus;
    pub fn spk_rt_commit_range(rt: *mut SpkRt, dev: *mut c_void, offset: u64, bytes: u64) -> SpkStatus;
    pub fn spk_rt_release_range(rt: *mut SpkRt, dev: *mut c_void, offset: u64, bytes: u64) -> SpkStatus;
    pub fn spk_rt_zero_range(rt: *mut SpkRt, dev: *mut c_void, offset: u64, bytes: u64) -> SpkStatus;
    pub fn spk_rt_vmm_probe(rt: *mut SpkRt, out: *mut SpkVmmInfo) -> SpkStatus;
    pub fn spk_rt_vmm_limit(rt: *mut SpkRt, bytes: u64) -> SpkStatus;
    pub fn spk_rt_copy(rt: *mut SpkRt, dst: *mut c_void, src: *const c_void, bytes: u64) -> SpkStatus;
    pub fn spk_rt_advise(rt: *mut SpkRt, dev: *const c_void, bytes: u64, advice: u32) -> SpkStatus;
    pub fn spk_rt_graph_begin(rt: *mut SpkRt) -> SpkStatus;
    pub fn spk_rt_graph_end(rt: *mut SpkRt, out: *mut *mut SpkGraph) -> SpkStatus;
    pub fn spk_rt_graph_launch(rt: *mut SpkRt, g: *mut SpkGraph) -> SpkStatus;
    pub fn spk_rt_graph_destroy(rt: *mut SpkRt, g: *mut SpkGraph);
    pub fn spk_rt_sync(rt: *mut SpkRt) -> SpkStatus;
    pub fn spk_rt_last_error(rt: *mut SpkRt) -> *const c_char;
    pub fn spk_rt_fork(rt: *mut SpkRt) -> SpkStatus;
    pub fn spk_rt_lane(rt: *mut SpkRt, side: u32) -> SpkStatus;
    pub fn spk_rt_join(rt: *mut SpkRt) -> SpkStatus;
    pub fn spk_rt_linear_fp8(rt: *mut SpkRt, q: *mut c_void, bytes: u64) -> SpkStatus;
    pub fn spk_rt_stream_read(
        rt: *mut SpkRt,
        dev: *const c_void,
        bytes: u64,
        blocks: u32,
        copy_to: *mut c_void,
        checksum: *mut u64,
        seconds: *mut f64,
    ) -> SpkStatus;
    pub fn spk_rt_crc32c(rt: *mut SpkRt, dev: *const c_void, bytes: u64, crc: *mut u32) -> SpkStatus;
    pub fn spk_rt_s2_pack(rt: *mut SpkRt, experts: *const SpkWeight, image: *mut c_void, install: u32, out: *mut SpkS2Stats) -> SpkStatus;
    pub fn spk_rt_w2_columns(rt: *mut SpkRt, experts: *const SpkWeight, image: *mut c_void, image_bytes: u64, out: *mut SpkColumnsStats) -> SpkStatus;

    pub fn spk_k_embed_gather(rt: *mut SpkRt, a: *const SpkEmbedGatherArgs) -> SpkStatus;
    pub fn spk_k_eagle3_tap(rt: *mut SpkRt, a: *const SpkResidNormArgs) -> SpkStatus;
    pub fn spk_k_eagle3_fuse(rt: *mut SpkRt, a: *const SpkLinearArgs) -> SpkStatus;
    pub fn spk_k_resid_norm(rt: *mut SpkRt, a: *const SpkResidNormArgs) -> SpkStatus;
    pub fn spk_k_linear_decode(rt: *mut SpkRt, a: *const SpkLinearArgs) -> SpkStatus;
    pub fn spk_k_linear_prefill(rt: *mut SpkRt, a: *const SpkLinearArgs) -> SpkStatus;
    pub fn spk_k_router_topk(rt: *mut SpkRt, a: *const SpkRouterArgs) -> SpkStatus;
    pub fn spk_k_w25_decode(rt: *mut SpkRt, a: *const SpkExpertArgs) -> SpkStatus;
    pub fn spk_k_w25_prefill(rt: *mut SpkRt, a: *const SpkExpertArgs) -> SpkStatus;
    pub fn spk_k_mxfp4_moe(rt: *mut SpkRt, a: *const SpkExpertArgs) -> SpkStatus;
    pub fn spk_k_gdp_decode(rt: *mut SpkRt, a: *const SpkGdpDecodeArgs) -> SpkStatus;
    pub fn spk_k_gdp_prefill(rt: *mut SpkRt, a: *const SpkGdpPrefillArgs) -> SpkStatus;
    pub fn spk_k_dsa_index(rt: *mut SpkRt, a: *const SpkDsaIndexArgs) -> SpkStatus;
    pub fn spk_k_smqa_attend(rt: *mut SpkRt, a: *const SpkSmqaArgs) -> SpkStatus;
    pub fn spk_k_head_screen(rt: *mut SpkRt, a: *const SpkHeadArgs) -> SpkStatus;
    pub fn spk_k_sample_verify(rt: *mut SpkRt, a: *const SpkSampleArgs) -> SpkStatus;
}

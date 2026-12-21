//! The CUDA device behind `CudaBackend` (feature `cuda`): a thin, checked wrapper over the FFI.
use std::collections::HashMap;
use std::ffi::{c_void, CStr};

use sparkplug_core::backend::*;
use sparkplug_core::error::BackendError;
use sparkplug_core::weights::HostRegion;

use crate::ffi::{self, SpkGraph, SpkRt, SpkStatus};

pub fn probe() -> Result<SpkDeviceInfo, BackendError> {
    // SAFETY: SpkDeviceInfo is plain old data; all-zero is a valid value.
    let mut info: SpkDeviceInfo = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a valid, writable SpkDeviceInfo.
    status(unsafe { ffi::spk_rt_probe(&mut info) }, "spk_rt_probe")?;
    Ok(info)
}

fn status(s: SpkStatus, what: &str) -> Result<(), BackendError> {
    match s {
        SPK_OK => Ok(()),
        SPK_E_UNSUPPORTED => Err(BackendError::Unsupported(what.into())),
        SPK_E_OOM => Err(BackendError::OutOfMemory(0)),
        SPK_E_INVALID => Err(BackendError::Invalid(what.into())),
        SPK_E_CAPTURE => Err(BackendError::Capture(what.into())),
        _ => Err(BackendError::Device(format!("{what}: status {s}"))),
    }
}

pub struct Device {
    rt: *mut SpkRt,
    caps: DeviceCaps,
    graphs: Vec<*mut SpkGraph>,
    /// Host address of every CONTROL allocation, by device address (host reads and writes).
    host_of: HashMap<Dev, (u64, u64)>,
}

// SAFETY: the runtime handle is used from one thread at a time (the engine thread owns the
// backend); the C side keeps no thread-local state.
unsafe impl Send for Device {}

impl Device {
    pub fn create() -> Result<Device, BackendError> {
        let info = probe()?;
        let mut rt = std::ptr::null_mut();
        // SAFETY: `rt` is a valid out pointer.
        status(unsafe { ffi::spk_rt_create(0, &mut rt) }, "spk_rt_create")?;
        let name = String::from_utf8_lossy(&info.name).trim_end_matches('\0').to_string();
        Ok(Device { rt, caps: DeviceCaps { name, is_reference: false, sm_count: info.sm_count }, graphs: vec![], host_of: HashMap::new() })
    }

    fn check(&self, s: SpkStatus, what: &str) -> Result<(), BackendError> {
        status(s, what).map_err(|e| {
            // SAFETY: `rt` is live; the returned string is valid until the next call on `rt`.
            let msg = unsafe { CStr::from_ptr(ffi::spk_rt_last_error(self.rt)) }.to_string_lossy().into_owned();
            match e {
                BackendError::Device(_) => BackendError::Device(format!("{what}: {msg}")),
                other => other,
            }
        })
    }

    pub fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    pub fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        let mc = match class {
            MemClass::State => SPK_MEM_STATE,
            MemClass::Scratch => SPK_MEM_SCRATCH,
            MemClass::Control => SPK_MEM_CONTROL,
            MemClass::Staging => SPK_MEM_STAGING,
        };
        let (mut host, mut dev) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: valid out pointers; `rt` is live.
        self.check(unsafe { ffi::spk_rt_alloc(self.rt, bytes, mc, &mut host, &mut dev) }, "spk_rt_alloc")?;
        if !host.is_null() {
            self.host_of.insert(dev as u64, (host as u64, bytes));
        }
        Ok(Buf { dev: dev as u64, bytes, class })
    }

    pub fn free(&mut self, buf: Buf) {
        let mc = match buf.class {
            MemClass::State => SPK_MEM_STATE,
            MemClass::Scratch => SPK_MEM_SCRATCH,
            MemClass::Control => SPK_MEM_CONTROL,
            MemClass::Staging => SPK_MEM_STAGING,
        };
        self.host_of.remove(&buf.dev);
        // SAFETY: `buf` came from `alloc` on this runtime.
        let _ = unsafe { ffi::spk_rt_free(self.rt, buf.dev as *mut c_void, mc) };
    }

    pub fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        let flags = SPK_REG_MAPPED | if read_only { SPK_REG_READ_ONLY } else { 0 };
        let mut dev = std::ptr::null_mut();
        // SAFETY: the caller guarantees the region outlives the backend's use of it.
        self.check(unsafe { ffi::spk_rt_register(self.rt, region.addr as *mut c_void, region.bytes, flags, &mut dev) }, "spk_rt_register")?;
        Ok(dev as u64)
    }

    pub fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        if dst.bytes < src.bytes {
            return Err(BackendError::Invalid("copy destination smaller than its source".into()));
        }
        // SAFETY: both slices are device ranges from this runtime.
        self.check(unsafe { ffi::spk_rt_copy(self.rt, dst.dev as *mut c_void, src.dev as *const c_void, src.bytes) }, "spk_rt_copy")
    }

    pub fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        let rt = self.rt;
        // SAFETY: every argument struct is a #[repr(C)] mirror checked against the header at build
        // time; the pointers inside are device addresses from this runtime or adopted regions.
        let s = unsafe {
            match *call {
                KernelCall::EmbedGather(a) => ffi::spk_k_embed_gather(rt, a),
                KernelCall::ResidNorm(a) => ffi::spk_k_resid_norm(rt, a),
                KernelCall::LinearDecode(a) => ffi::spk_k_linear_decode(rt, a),
                KernelCall::LinearPrefill(a) => ffi::spk_k_linear_prefill(rt, a),
                KernelCall::RouterTopk(a) => ffi::spk_k_router_topk(rt, a),
                KernelCall::W25Decode(a) => ffi::spk_k_w25_decode(rt, a),
                KernelCall::W25Prefill(a) => ffi::spk_k_w25_prefill(rt, a),
                KernelCall::Mxfp4Moe(a) => ffi::spk_k_mxfp4_moe(rt, a),
                KernelCall::GdpDecode(a) => ffi::spk_k_gdp_decode(rt, a),
                KernelCall::GdpPrefill(a) => ffi::spk_k_gdp_prefill(rt, a),
                KernelCall::DsaIndex(a) => ffi::spk_k_dsa_index(rt, a),
                KernelCall::SmqaAttend(a) => ffi::spk_k_smqa_attend(rt, a),
                KernelCall::HeadScreen(a) => ffi::spk_k_head_screen(rt, a),
                KernelCall::SampleVerify(a) => ffi::spk_k_sample_verify(rt, a),
            }
        };
        self.check(s, call.family())
    }

    pub fn begin_graph(&mut self) -> Result<(), BackendError> {
        // SAFETY: `rt` is live.
        self.check(unsafe { ffi::spk_rt_graph_begin(self.rt) }, "spk_rt_graph_begin")
    }

    pub fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        let mut g = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        self.check(unsafe { ffi::spk_rt_graph_end(self.rt, &mut g) }, "spk_rt_graph_end")?;
        self.graphs.push(g);
        Ok(GraphId(self.graphs.len() as u32 - 1))
    }

    pub fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        let gp = *self.graphs.get(g.0 as usize).ok_or_else(|| BackendError::Invalid(format!("unknown graph {}", g.0)))?;
        // SAFETY: `gp` came from `end_graph` on this runtime.
        self.check(unsafe { ffi::spk_rt_graph_launch(self.rt, gp) }, "spk_rt_graph_launch")
    }

    pub fn sync(&mut self) -> Result<(), BackendError> {
        // SAFETY: `rt` is live.
        self.check(unsafe { ffi::spk_rt_sync(self.rt) }, "spk_rt_sync")
    }

    fn host_range(&self, dev: Dev, len: usize) -> Result<*mut u8, BackendError> {
        let (&base, &(host, _)) = self
            .host_of
            .iter()
            .find(|(&b, &(_, n))| dev >= b && dev + len as u64 <= b + n)
            .ok_or_else(|| BackendError::Invalid(format!("{dev:#x} is not in host-visible memory")))?;
        Ok((host + (dev - base)) as *mut u8)
    }

    /// Host write into CONTROL memory, ordered after enqueued work.
    pub fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.sync()?;
        let p = self.host_range(dst, data.len())?;
        // SAFETY: `p..p+len` lies inside a live host-visible allocation (checked above).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()) };
        Ok(())
    }

    pub fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        let p = self.host_range(src, out.len())?;
        // SAFETY: as in `write`.
        unsafe { std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len()) };
        Ok(())
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        for g in self.graphs.drain(..) {
            // SAFETY: each graph came from `end_graph` on this runtime.
            unsafe { ffi::spk_rt_graph_destroy(self.rt, g) };
        }
        // SAFETY: `rt` came from `spk_rt_create` and is destroyed once.
        unsafe { ffi::spk_rt_destroy(self.rt) };
    }
}

//! The CUDA device behind `CudaBackend` (feature `cuda`): a thin, checked wrapper over the FFI.
use std::collections::BTreeMap;
use std::ffi::{c_void, CStr};

use sparkplug_core::backend::*;
use sparkplug_core::error::BackendError;
use sparkplug_core::telemetry::ProcessMemory;
use sparkplug_core::weights::{HostRegion, TensorFormat};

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

/// Anonymous memory of this process, what was swapped out of it included.
fn anonymous() -> Option<u64> {
    ProcessMemory::read().map(|m| m.anonymous + m.swap)
}

/// Launcher calls in the first part of a captured graph (`Device::captured_call`). The trunk's
/// first block is about that many calls, and well over the time the host needs to submit the
/// rest of a step.
pub const HEAD_PART_CALLS: u32 = 16;

/// Whether the launcher of a per-entry family takes the batched call itself. The results are those
/// of [`KernelCall::split_entries`]'s calls bit for bit (tests/batch.rs).
fn serves_entries(call: &KernelCall<'_>) -> bool {
    match call {
        KernelCall::GdpDecode(_) => true,
        KernelCall::DsaIndex(a) => a.row_sel == SPK_ROWS_ALL,
        KernelCall::SmqaAttend(a) => a.row_sel == SPK_ROWS_ALL,
        // The Q2 screens of the main head and of the draft head, and the full head where that saves reading it.
        KernelCall::HeadScreen(a) => a.ops & SPK_HEAD_FULL == 0 || shares_full_head(a),
        _ => false,
    }
}

/// Rows of the LM head's shape that K03 computes in one read of the matrix (`launch_u4_window`).
const FULL_HEAD_ROWS: u32 = 4;

/// Whether the entries' rows, taken together, need fewer reads of the full LM head than entry by entry. Only the bare
/// full head of the released shape: an audit, a pick or another matrix is launched by entry.
fn shares_full_head(a: &SpkHeadArgs) -> bool {
    let (rows, e) = (a.rows, a.entry_rows);
    let bare = a.ops == SPK_HEAD_FULL && a.row_sel == SPK_ROWS_ALL && a.reserved == 0 && a.shortlist == 0 && a.ctl != 0;
    let released = a.head.format == TensorFormat::Int4G32T16 as u32 && (a.head.n, a.head.k) == (262_144, 3072);
    let whole = e != 0 && rows % e == 0 && rows <= SPK_STEP_ROWS && rows / e <= SPK_MAX_ENTRIES;
    bare && released && whole && rows.div_ceil(FULL_HEAD_ROWS) < rows / e * e.div_ceil(FULL_HEAD_ROWS)
}

pub struct Device {
    rt: *mut SpkRt,
    caps: DeviceCaps,
    info: SpkDeviceInfo,
    /// Every graph `end_graph` returned, as the parts its capture was cut into (in launch order).
    graphs: Vec<Vec<*mut SpkGraph>>,
    /// The capture in progress: the parts it has finished and the launcher calls of the current
    /// part. `None` outside a capture.
    capture: Option<(Vec<*mut SpkGraph>, u32)>,
    /// Anonymous memory of the process, which is where the driver keeps a graph. The tests put figures of their own here.
    anonymous: fn() -> Option<u64>,
    /// What that was when the last capture began.
    before_capture: Option<u64>,
    /// What it grew by from `begin_graph` to `end_graph`, over all of `graphs`.
    graph_host_bytes: u64,
    /// Host addresses registered by `adopt` and not yet released: unregistered on drop, so a
    /// later registration of the same addresses (a new store in memory the allocator reuses)
    /// does not find them "already mapped".
    adopted: Vec<u64>,
    /// What `alloc` handed out and nobody has freed: device address and the class (`SPK_MEM_*`) the shim allocated it
    /// as. Freed on drop, since the CUDA context would keep it until the process ends. Adopted memory is never in here.
    live: BTreeMap<Dev, u32>,
    /// Host address and size of every host-visible allocation (STAGING), by device address.
    /// Everything else is device memory the host reaches with `spk_rt_copy`.
    host_of: BTreeMap<Dev, (u64, u64)>,
    /// A fork not yet joined (`fork` … `join`): the capture is not cut inside one, since a
    /// capture must end with the side stream joined.
    forked: bool,
    /// Blocks of the streaming probe (0 = the shim's default launch plan).
    pub probe_blocks: u32,
    /// Every class is allocated host-visible (pinned, one address on both sides). Slower for
    /// kernels; it is what lets the reference backend compute on the same memory (`shadow`).
    pub host_visible: bool,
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
        // The drafter's program runs on the device (K02 PAIR, K11 packed norms and offsets), K14
        // draws, and K13 screens the head through its Q2 copy (k13_screen.cu).
        let caps = DeviceCaps {
            name,
            is_reference: false,
            sm_count: info.sm_count,
            in_graph_stochastic: true,
            mtp_drafter: true,
            head_screen: true,
            step_entries: SPK_MAX_ENTRIES,
        };
        Ok(Device {
            rt,
            caps,
            info,
            graphs: vec![],
            capture: None,
            anonymous,
            before_capture: None,
            graph_host_bytes: 0,
            adopted: vec![],
            live: BTreeMap::new(),
            host_of: BTreeMap::new(),
            forked: false,
            probe_blocks: 0,
            host_visible: false,
        })
    }

    pub fn info(&self) -> &SpkDeviceInfo {
        &self.info
    }

    /// The error of a call on this runtime, with the reason that the shim recorded for it.
    fn check(&self, s: SpkStatus, what: &str) -> Result<(), BackendError> {
        status(s, what).map_err(|e| {
            // SAFETY: `rt` is live; the returned string is valid until the next call on `rt`.
            let msg = unsafe { CStr::from_ptr(ffi::spk_rt_last_error(self.rt)) }.to_string_lossy();
            let why = format!("{what}: {msg}");
            match e {
                BackendError::Device(_) => BackendError::Device(why),
                BackendError::Unsupported(_) => BackendError::Unsupported(why),
                BackendError::Invalid(_) => BackendError::Invalid(why),
                BackendError::Capture(_) => BackendError::Capture(why),
                BackendError::OutOfMemory(bytes) => BackendError::OutOfMemory(bytes),
            }
        })
    }

    pub fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    pub fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        let mc = match class {
            _ if self.host_visible => SPK_MEM_STAGING,
            MemClass::State => SPK_MEM_STATE,
            MemClass::Scratch => SPK_MEM_SCRATCH,
            MemClass::Control => SPK_MEM_CONTROL,
            MemClass::Staging => SPK_MEM_STAGING,
        };
        let (mut host, mut dev) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: valid out pointers; `rt` is live.
        self.check(unsafe { ffi::spk_rt_alloc(self.rt, bytes, mc, &mut host, &mut dev) }, "spk_rt_alloc").map_err(|e| match e {
            BackendError::OutOfMemory(_) => BackendError::OutOfMemory(bytes),
            e => e,
        })?;
        if !host.is_null() {
            self.host_of.insert(dev as u64, (host as u64, bytes.max(1)));
            if self.host_visible && matches!(class, MemClass::Scratch | MemClass::Control) {
                // The shim zero-fills these classes only as device memory.
                // SAFETY: a fresh host-visible allocation of at least `bytes` bytes.
                unsafe { std::ptr::write_bytes(host as *mut u8, 0, bytes as usize) };
            }
        }
        self.live.insert(dev as u64, mc);
        Ok(Buf { dev: dev as u64, bytes, class })
    }

    /// Does nothing for memory that is not `alloc`'s, or that has been freed.
    pub fn free(&mut self, buf: Buf) {
        let Some(&mc) = self.live.get(&buf.dev) else { return };
        // SAFETY: `buf` came from `alloc` on this runtime and has not been freed.
        if unsafe { ffi::spk_rt_free(self.rt, buf.dev as *mut c_void, mc) } == SPK_OK {
            self.live.remove(&buf.dev);
            self.host_of.remove(&buf.dev);
        }
        // What could not be freed stays on the list, for the drop to try again.
    }

    /// Whether this device gives memory on demand and in which chunks, and what the ranges it has reserved hold.
    /// `Err` with the reason if it does not: [`VmmOps::reserve`](crate::vmm::VmmOps::reserve) allocates then.
    pub fn vmm_info(&mut self) -> Result<ffi::SpkVmmInfo, BackendError> {
        let mut info = ffi::SpkVmmInfo::default();
        // SAFETY: `rt` is live and `info` a valid out pointer.
        self.check(unsafe { ffi::spk_rt_vmm_probe(self.rt, &mut info) }, "spk_rt_vmm_probe")?;
        if info.supported == 0 {
            // SAFETY: `rt` is live; the string is valid until the next call on it.
            let why = unsafe { CStr::from_ptr(ffi::spk_rt_last_error(self.rt)) }.to_string_lossy().into_owned();
            return Err(BackendError::Unsupported(why));
        }
        Ok(info)
    }

    /// No more than `bytes` bytes of memory on demand at once, in whole chunks; 0 for no limit but the machine's.
    pub fn vmm_limit(&mut self, bytes: u64) -> Result<(), BackendError> {
        // SAFETY: `rt` is live.
        self.check(unsafe { ffi::spk_rt_vmm_limit(self.rt, bytes) }, "spk_rt_vmm_limit")
    }

    /// A call on a range of memory on demand. The shim says nothing of how much was missing: that is the caller's
    /// to know.
    fn ranged(&mut self, s: SpkStatus, what: &str, bytes: u64) -> Result<(), BackendError> {
        self.check(s, what).map_err(|e| match e {
            BackendError::OutOfMemory(_) => BackendError::OutOfMemory(bytes),
            e => e,
        })
    }

    pub fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        let flags = SPK_REG_MAPPED | if read_only { SPK_REG_READ_ONLY } else { 0 };
        let mut dev = std::ptr::null_mut();
        // SAFETY: the caller guarantees the region outlives the backend's use of it.
        self.check(unsafe { ffi::spk_rt_register(self.rt, region.addr as *mut c_void, region.bytes, flags, &mut dev) }, "spk_rt_register")?;
        self.adopted.push(region.addr);
        Ok(dev as u64)
    }

    pub fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        if dst.bytes < src.bytes {
            return Err(BackendError::Invalid("copy destination smaller than its source".into()));
        }
        // SAFETY: both slices are device ranges from this runtime.
        self.check(unsafe { ffi::spk_rt_copy(self.rt, dst.dev as *mut c_void, src.dev as *const c_void, src.bytes) }, "spk_rt_copy")
    }

    /// A batched call of a per-entry family (K09, K11–K14) is defined as the calls of its entries.
    /// Where the family's kernels serve all entries at once ([`serves_entries`]) it is launched as
    /// it is, elsewhere as those calls; it counts as one call of a capture either way.
    pub fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        match call.split_entries()? {
            Some(entries) if !serves_entries(call) => entries.iter().try_for_each(|c| self.launch_entry(&c.as_call()))?,
            _ => self.launch_entry(call)?,
        }
        self.captured_call()
    }

    fn launch_entry(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        let rt = self.rt;
        // SAFETY: every argument struct is a #[repr(C)] mirror checked against the header at build
        // time; the pointers inside are device addresses from this runtime or adopted regions.
        let s = unsafe {
            match *call {
                KernelCall::EmbedGather(a) => ffi::spk_k_embed_gather(rt, a),
                // Keep capture/replay on the ordinary owned K02/K03/K04 calls.
                KernelCall::ResidNorm(a) if a.ops & SPK_RN_TAP != 0 => ffi::spk_k_eagle3_tap(rt, a),
                KernelCall::LinearDecode(a) | KernelCall::LinearPrefill(a) if a.epilogue == SPK_EPI_ADD_ROUNDED_BF16 => ffi::spk_k_eagle3_fuse(rt, a),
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

    /// One M2 entry point (`step_graph::ffi`), checked like a launcher call.
    #[cfg(feature = "cuda")]
    pub fn launch_m2(&mut self, call: &crate::step_graph::M2Call) -> Result<(), BackendError> {
        // SAFETY: `rt` is live; the pointers inside the call are device addresses from this
        // runtime or adopted regions, as for `launch`.
        let s = unsafe { crate::step_graph::ffi::launch(self.rt, call) };
        self.check(s, call.name())?;
        self.captured_call()
    }

    /// One launch of the image encoder (`vision`). It is no part of a step, so no graph takes it.
    #[cfg(feature = "cuda")]
    pub fn launch_vision(&mut self, call: &crate::vision::VisionCall) -> Result<(), BackendError> {
        if self.capture.is_some() {
            return Err(BackendError::Capture(format!("{} during a graph capture", call.name())));
        }
        // SAFETY: `rt` is live; the addresses inside the call are device ranges of this runtime, as for `launch`.
        let s = unsafe { crate::vision::launch(self.rt, call) };
        self.check(s, call.name())
    }

    /// Counts a launcher call of the capture in progress, and cuts the capture after the first
    /// [`HEAD_PART_CALLS`] of them: `cudaGraphLaunch` costs about 0.6 µs per node on the host
    /// before the device starts, so a step graph of 430 kernels left the device idle for
    /// 260 µs. Launched as a short head and the rest, the device runs the head while the host
    /// submits the rest.
    fn captured_call(&mut self) -> Result<(), BackendError> {
        let Some((parts, calls)) = &mut self.capture else { return Ok(()) };
        *calls += 1;
        if !parts.is_empty() || *calls < HEAD_PART_CALLS || self.forked {
            return Ok(());
        }
        let parts = self.end_part()?;
        self.begin_part(parts)
    }

    /// `spk_m2_sample_weights`: the weights K14 gives the `n` f32 logits at `logits`, at
    /// `temperature` and relative to `best`, as `n` f64 at `weights`.
    #[cfg(feature = "cuda")]
    pub fn sample_weights(&mut self, logits: Dev, weights: Dev, n: u32, temperature: f32, best: f32) -> Result<(), BackendError> {
        // SAFETY: `rt` is live; the caller's two device ranges hold `n` f32 and `n` f64.
        let s = unsafe { crate::step_graph::ffi::spk_m2_sample_weights(self.rt, logits as *const f32, weights as *mut f64, n, temperature, best) };
        self.check(s, "spk_m2_sample_weights")
    }

    /// Dual stream (ADR-013 §3): the side stream waits for everything enqueued so far, and may
    /// run beside what follows on the stream.
    pub fn fork(&mut self) -> Result<(), BackendError> {
        if self.forked {
            return Err(BackendError::Invalid("fork inside a fork".into()));
        }
        // SAFETY: `rt` is live.
        self.check(unsafe { ffi::spk_rt_fork(self.rt) }, "spk_rt_fork")?;
        self.forked = true;
        Ok(())
    }

    /// The lane later launches go to: the side stream (`true`, inside a fork) or the stream.
    pub fn lane(&mut self, side: bool) -> Result<(), BackendError> {
        if side && !self.forked {
            return Err(BackendError::Invalid("the side lane outside a fork".into()));
        }
        // SAFETY: `rt` is live.
        self.check(unsafe { ffi::spk_rt_lane(self.rt, side as u32) }, "spk_rt_lane")
    }

    /// The stream waits for the side stream's work; launches return to the stream.
    pub fn join(&mut self) -> Result<(), BackendError> {
        if !self.forked {
            return Err(BackendError::Invalid("join without a fork".into()));
        }
        // SAFETY: `rt` is live.
        self.check(unsafe { ffi::spk_rt_join(self.rt) }, "spk_rt_join")?;
        self.forked = false;
        Ok(())
    }

    pub fn begin_graph(&mut self) -> Result<(), BackendError> {
        if self.forked {
            return Err(BackendError::Capture("cannot begin capture inside a fork".into()));
        }
        self.before_capture = (self.anonymous)();
        self.begin_part(vec![])
    }

    fn begin_part(&mut self, parts: Vec<*mut SpkGraph>) -> Result<(), BackendError> {
        // SAFETY: `rt` is live.
        if let Err(e) = self.check(unsafe { ffi::spk_rt_graph_begin(self.rt) }, "spk_rt_graph_begin") {
            self.destroy_parts(parts);
            return Err(e);
        }
        self.capture = Some((parts, 0));
        Ok(())
    }

    fn destroy_parts(&self, parts: Vec<*mut SpkGraph>) {
        for p in parts {
            // SAFETY: each part came from `spk_rt_graph_end` on this runtime.
            unsafe { ffi::spk_rt_graph_destroy(self.rt, p) };
        }
    }

    // Consume the open part even on failure. If a split fails there is no second
    // capture for the caller's cleanup to end.
    fn end_part(&mut self) -> Result<Vec<*mut SpkGraph>, BackendError> {
        let (mut parts, _) = self.capture.take().ok_or_else(|| BackendError::Capture("no capture is open".into()))?;
        self.forked = false;
        let mut g = std::ptr::null_mut();
        // SAFETY: a capture is open on `rt`; valid out pointer.
        if let Err(e) = self.check(unsafe { ffi::spk_rt_graph_end(self.rt, &mut g) }, "spk_rt_graph_end") {
            self.destroy_parts(parts);
            return Err(e);
        }
        parts.push(g);
        Ok(parts)
    }

    pub fn abort_graph(&mut self) {
        if let Some((parts, _)) = self.capture.take() {
            self.forked = false;
            // SAFETY: a capture is open on `rt`; null discards it before any synchronisation.
            unsafe { ffi::spk_rt_graph_end(self.rt, std::ptr::null_mut()) };
            self.destroy_parts(parts);
        }
    }

    pub fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        let parts = self.end_part()?;
        self.graphs.push(parts);
        if let (Some(before), Some(after)) = (self.before_capture, (self.anonymous)()) {
            self.graph_host_bytes += after.saturating_sub(before);
        }
        Ok(GraphId(self.graphs.len() as u32 - 1))
    }

    /// Host memory of all captured graphs. CUDA does not say what a graph takes, so this is what the process grew by
    /// during the captures: memory that the driver found among what the process had already is not in it, and what another
    /// thread took in the same milliseconds is.
    pub fn graph_host_bytes(&self) -> u64 {
        self.graph_host_bytes
    }

    pub fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        let parts = self.graphs.get(g.0 as usize).ok_or_else(|| BackendError::Invalid(format!("unknown graph {}", g.0)))?;
        for &gp in parts {
            // SAFETY: `gp` came from `end_graph` on this runtime.
            self.check(unsafe { ffi::spk_rt_graph_launch(self.rt, gp) }, "spk_rt_graph_launch")?;
        }
        Ok(())
    }

    pub fn sync(&mut self) -> Result<(), BackendError> {
        // SAFETY: `rt` is live.
        self.check(unsafe { ffi::spk_rt_sync(self.rt) }, "spk_rt_sync")
    }

    /// The host address of `[dev, dev + len)` when it lies inside one host-visible allocation.
    pub fn host_range(&self, dev: Dev, len: u64) -> Option<*mut u8> {
        let (&base, &(host, bytes)) = self.host_of.range(..=dev).next_back()?;
        let at = dev - base;
        (at <= bytes && len <= bytes - at).then(|| (host + at) as *mut u8)
    }

    /// Host write into backend memory, ordered after enqueued work.
    pub fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        if data.is_empty() {
            return Ok(());
        }
        match self.host_range(dst, data.len() as u64) {
            Some(p) => {
                self.sync()?;
                // SAFETY: `p..p+len` lies inside a live host-visible allocation (checked above).
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()) };
                Ok(())
            }
            None => {
                // Device memory: an ordered host-to-device copy, complete before `data` goes away.
                // SAFETY: `dst` is a device range of this runtime (the caller's contract), `data` is live.
                self.check(unsafe { ffi::spk_rt_copy(self.rt, dst as *mut c_void, data.as_ptr() as *const c_void, data.len() as u64) }, "spk_rt_copy")?;
                self.sync()
            }
        }
    }

    pub fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        if out.is_empty() {
            return Ok(());
        }
        self.sync()?;
        match self.host_range(src, out.len() as u64) {
            Some(p) => {
                // SAFETY: as in `write`.
                unsafe { std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len()) };
                Ok(())
            }
            None => {
                // SAFETY: `src` is a device range of this runtime; `out` is live and writable.
                self.check(unsafe { ffi::spk_rt_copy(self.rt, out.as_mut_ptr() as *mut c_void, src as *const c_void, out.len() as u64) }, "spk_rt_copy")?;
                self.sync()
            }
        }
    }

    pub fn release(&mut self, region: HostRegion) -> Result<(), BackendError> {
        // SAFETY: the region was registered by `adopt` on this runtime.
        self.check(unsafe { ffi::spk_rt_unregister(self.rt, region.addr as *mut c_void) }, "spk_rt_unregister")?;
        // One that is still registered stays on the list, for the drop to try again.
        self.adopted.retain(|a| *a != region.addr);
        Ok(())
    }

    pub fn advise_read_mostly(&mut self, dev: Dev, bytes: u64) -> Result<(), BackendError> {
        // SAFETY: an advisory call on a caller-owned range.
        self.check(unsafe { ffi::spk_rt_advise(self.rt, dev as *const c_void, bytes, SPK_ADVISE_READ_MOSTLY) }, "spk_rt_advise")
    }

    /// One timed streaming read of `[dev, dev + bytes)`; with `copy_to` the bytes are stored there too.
    pub fn stream_read(&mut self, dev: Dev, bytes: u64, copy_to: Option<Dev>) -> Result<StreamRead, BackendError> {
        let (mut checksum, mut seconds) = (0u64, 0f64);
        let dst = copy_to.map_or(std::ptr::null_mut(), |d| d as *mut c_void);
        // SAFETY: the caller guarantees `[dev, dev + bytes)` is device-readable and the destination,
        // when given, device-writable for as many bytes; the out pointers are valid.
        self.check(
            unsafe { ffi::spk_rt_stream_read(self.rt, dev as *const c_void, bytes, self.probe_blocks, dst, &mut checksum, &mut seconds) },
            "spk_rt_stream_read",
        )?;
        Ok(StreamRead { seconds, checksum })
    }

    /// CRC32C of `[dev, dev + bytes)` as a kernel reads it.
    pub fn crc32c(&mut self, dev: Dev, bytes: u64) -> Result<u32, BackendError> {
        let mut crc = 0u32;
        // SAFETY: the caller guarantees the range is device-readable; the out pointer is valid.
        self.check(unsafe { ffi::spk_rt_crc32c(self.rt, dev as *const c_void, bytes, &mut crc) }, "spk_rt_crc32c")?;
        Ok(crc)
    }

    /// S2 planes of MXFP4 experts [4096, 768], the geometry their kernels are built for
    /// (`kernels/k08_s2.cu`); `None` for any other tensor.
    pub fn s2_pack(&mut self, experts: &SpkWeight, image: Dev, install: bool) -> Result<Option<SpkS2Stats>, BackendError> {
        if experts.format != TensorFormat::Mxfp4 as u32 || (experts.n, experts.k) != (4096, 768) {
            return Ok(None);
        }
        let mut stats = SpkS2Stats::default();
        // SAFETY: the caller guarantees that the experts are device-readable, and with `install` its own
        // to write, and that `image` has room for their planes; the out pointer is valid.
        self.check(unsafe { ffi::spk_rt_s2_pack(self.rt, experts, image as *mut c_void, install as u32, &mut stats) }, "spk_rt_s2_pack")?;
        Ok(Some(stats))
    }

    /// W2 of MXFP4 experts [4096, 768] by column, the geometry its kernels are built for
    /// (`kernels/k08_columns.cu`); `None` for any other tensor.
    pub fn w2_columns(&mut self, experts: &SpkWeight, image: Dev, image_bytes: u64) -> Result<Option<SpkColumnsStats>, BackendError> {
        if experts.format != TensorFormat::Mxfp4 as u32 || (experts.n, experts.k) != (4096, 768) {
            return Ok(None);
        }
        let mut stats = SpkColumnsStats::default();
        // SAFETY: the caller guarantees that the experts are its own to write and that `image` has
        // `image_bytes`; the out pointer is valid.
        self.check(unsafe { ffi::spk_rt_w2_columns(self.rt, experts, image as *mut c_void, image_bytes, &mut stats) }, "spk_rt_w2_columns")?;
        Ok(Some(stats))
    }

    /// The scratch of K04's FP8 path (`kernels/k04_fp8.cu`): `bytes` bytes at `scratch`, which stay the
    /// caller's. A call that carries `SPK_LINEAR_FP8` writes its activations there as operands.
    pub fn linear_fp8(&mut self, scratch: Dev, bytes: u64) -> Result<(), BackendError> {
        // SAFETY: the runtime keeps the address and reads nothing; the caller guarantees `bytes` bytes of device
        // memory there for as long as calls ask for the path.
        self.check(unsafe { ffi::spk_rt_linear_fp8(self.rt, scratch as *mut c_void, bytes) }, "spk_rt_linear_fp8")
    }
}

/// Memory on demand as the shim gives it (`shim/vmm.h`). The ranges are on the list of what the device frees when it
/// is dropped, like every other allocation.
impl crate::vmm::VmmOps for Device {
    fn reserve(&mut self, bytes: u64) -> Result<(Dev, u64), BackendError> {
        if self.host_visible {
            // One address on both sides is pinned memory, which is there whole.
            let buf = self.alloc(bytes, MemClass::State)?;
            self.zero(buf.dev, 0, bytes)?;
            return Ok((buf.dev, 0));
        }
        let (mut dev, mut chunk) = (std::ptr::null_mut(), 0u64);
        // SAFETY: valid out pointers; `rt` is live.
        let s = unsafe { ffi::spk_rt_alloc_demand(self.rt, bytes, SPK_MEM_STATE, &mut dev, &mut chunk) };
        self.ranged(s, "spk_rt_alloc_demand", bytes)?;
        self.live.insert(dev as u64, SPK_MEM_STATE);
        Ok((dev as u64, chunk))
    }

    fn commit(&mut self, base: Dev, offset: u64, bytes: u64) -> Result<(), BackendError> {
        // SAFETY: `base` is a range of this runtime, or memory the shim has nothing to do for.
        let s = unsafe { ffi::spk_rt_commit_range(self.rt, base as *mut c_void, offset, bytes) };
        self.ranged(s, "spk_rt_commit_range", bytes)
    }

    fn decommit(&mut self, base: Dev, offset: u64, bytes: u64) -> Result<(), BackendError> {
        // SAFETY: as in `commit`. The shim waits for both lanes before any memory goes.
        let s = unsafe { ffi::spk_rt_release_range(self.rt, base as *mut c_void, offset, bytes) };
        self.ranged(s, "spk_rt_release_range", bytes)
    }

    fn zero(&mut self, base: Dev, offset: u64, bytes: u64) -> Result<(), BackendError> {
        if bytes == 0 {
            return Ok(());
        }
        if let Some(p) = self.host_range(base + offset, bytes) {
            self.sync()?;
            // SAFETY: `p..p + bytes` lies inside a live host-visible allocation (`host_range`).
            unsafe { std::ptr::write_bytes(p, 0, bytes as usize) };
            return Ok(());
        }
        // SAFETY: `[base + offset, base + offset + bytes)` is device memory of this runtime: the caller's contract.
        let s = unsafe { ffi::spk_rt_zero_range(self.rt, base as *mut c_void, offset, bytes) };
        self.ranged(s, "spk_rt_zero_range", bytes)
    }

    fn unreserve(&mut self, base: Dev) {
        self.free(Buf { dev: base, bytes: 0, class: MemClass::State })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        self.abort_graph();
        for parts in std::mem::take(&mut self.graphs) {
            self.destroy_parts(parts);
        }
        for addr in self.adopted.drain(..) {
            // SAFETY: registered by `adopt` on this runtime; the owner of the memory outlives the
            // backend (the engine drops its backend before its weight store).
            unsafe { ffi::spk_rt_unregister(self.rt, addr as *mut c_void) };
        }
        for (dev, mc) in std::mem::take(&mut self.live) {
            // SAFETY: allocated by `alloc` on this runtime and not freed since. No capture is open any more, and the shim
            // waits for both lanes before it frees.
            unsafe { ffi::spk_rt_free(self.rt, dev as *mut c_void, mc) };
        }
        // SAFETY: `rt` came from `spk_rt_create` and is destroyed once.
        unsafe { ffi::spk_rt_destroy(self.rt) };
    }
}

#[cfg(all(test, not(feature = "cuda")))]
#[path = "../tests/capture/device.rs"]
mod tests;

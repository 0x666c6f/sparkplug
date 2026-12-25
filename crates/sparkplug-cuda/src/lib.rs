//! sparkplug-cuda: the CUDA backend behind the 36-function C interface of
//! `include/sparkplug_cuda.h` (ARCHITECTURE.md §5).
//!
//! The `cuda` feature is opt-in. Without it (the default) the crate still compiles the header
//! and checks every struct layout and constant against `sparkplug-core::backend` at build time,
//! and [`CudaBackend::new`] reports `Unsupported`, which the CLI maps to exit code 4. With it,
//! `build.rs` compiles `shim/rt.cpp` and `kernels/*.cu` with nvcc and links `cudart`.
use sparkplug_core::backend::SpkDeviceInfo;
use sparkplug_core::error::BackendError;
#[cfg(feature = "cuda")]
use sparkplug_core::picture::{PictureInput, PictureSpec};
use sparkplug_core::reference::vision::VisionEncoderConfig;
#[cfg(feature = "cuda")]
use sparkplug_core::reference::vision::VisionImageInput;

pub mod abi;
#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod device;
#[cfg(any(feature = "cuda", test))]
pub mod ffi;
#[cfg(feature = "cuda")]
pub mod shadow;
pub mod vision;
pub mod vmm;

// M2 (additive): step graphs and the levers L1–L4. docs/M2_STEPGRAPH_NOTES.md.
pub mod levers;
pub mod step_graph;

/// The ring that K07 has for the experts of a prefill pass (`kernels/k07_ring.cu`): 24 places of 96 routes. A
/// build without the kernels knows it too, for what a start on the device would take of its memory.
pub const EXPERT_RING: sparkplug_core::backend::ExpertRing = sparkplug_core::backend::ExpertRing { n_mid: 4096, k_lat: 768, slots: 24 * 96 };

/// Whether this build links the CUDA kernels.
pub const fn compiled_with_cuda() -> bool {
    cfg!(feature = "cuda")
}

/// Bytes that K06 … K08 stream of an expert, those of far rows not counted. It is the whole record, but for
/// format 22: of that one, both planes of codes and the packed scales, or the `MXFP4` part, which the kernels
/// for other geometries than [4096, 768] read (`spk_s2_takes` in `kernels/k08_s2.cu`).
#[cfg(any(feature = "cuda", test))]
fn expert_bytes(w: &sparkplug_core::backend::SpkWeight) -> u64 {
    if w.format != sparkplug_core::weights::TensorFormat::Mxfp4S2 as u32 {
        return w.stride_bytes;
    }
    let at = sparkplug_core::layouts::ExpertGeom { n_mid: w.n as usize, k_lat: w.k as usize }.mxfp4_s2_offsets();
    match (w.n, w.k) {
        (4096, 768) => w.n as u64 * w.k as u64 + at.end - at.words,
        _ => at.words,
    }
}

/// Wall time of one kernel family's launches in profiling mode, each measured with a stream
/// synchronisation after it (so launch and sync overheads are inside), and the weight bytes those
/// launches streamed.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FamilyTime {
    pub launches: u64,
    pub seconds: f64,
    pub weight_bytes: u64,
}

/// The profile of a backend in profiling mode ([`CudaBackend::profile`]).
#[derive(Clone, Default)]
pub struct ProfileHandle(std::sync::Arc<std::sync::Mutex<Profile>>);

#[derive(Default)]
struct Profile {
    families: std::collections::BTreeMap<&'static str, FamilyTime>,
    shapes: std::collections::BTreeMap<String, FamilyTime>,
}

impl ProfileHandle {
    /// Per kernel family.
    pub fn snapshot(&self) -> std::collections::BTreeMap<&'static str, FamilyTime> {
        self.0.lock().unwrap().families.clone()
    }
    /// The launches that stream a weight matrix, per `family format [N×K] rows epilogue`.
    pub fn shapes(&self) -> std::collections::BTreeMap<String, FamilyTime> {
        self.0.lock().unwrap().shapes.clone()
    }
    pub fn reset(&self) {
        let mut p = self.0.lock().unwrap();
        p.families.clear();
        p.shapes.clear();
    }
}

/// The CUDA backend: one context, one stream, graphs captured from launcher calls.
pub struct CudaBackend {
    #[cfg(feature = "cuda")]
    inner: device::Device,
    #[cfg(feature = "cuda")]
    profile: Option<ProfileHandle>,
    /// The ranges of [`CudaBackend::with_on_demand_kv`]; `None` when every allocation is whole.
    #[cfg(feature = "cuda")]
    demand: Option<vmm::Slabs>,
    /// Why memory on demand was asked for and is not there.
    #[cfg(feature = "cuda")]
    demand_refused: Option<String>,
    /// The image encoder of [`CudaBackend::open_pictures`], and the pass that is under way.
    #[cfg(feature = "cuda")]
    encoder: Option<Box<(vision::VisionEncoder, Option<vision::VisionPass>)>>,
    #[cfg(not(feature = "cuda"))]
    _never: std::convert::Infallible,
}

impl CudaBackend {
    /// Creates a context on device 0.
    pub fn new() -> Result<CudaBackend, BackendError> {
        #[cfg(feature = "cuda")]
        {
            Ok(CudaBackend { inner: device::Device::create()?, profile: None, demand: None, demand_refused: None, encoder: None })
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(unsupported())
        }
    }

    /// A backend whose every allocation is host-visible pinned memory at one address on both
    /// sides. Kernels run slower on it; the parity harness ([`shadow`]) needs it.
    pub fn new_host_visible() -> Result<CudaBackend, BackendError> {
        #[cfg(feature = "cuda")]
        {
            let mut b = CudaBackend::new()?;
            b.inner.host_visible = true;
            Ok(b)
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(unsupported())
        }
    }

    /// Opens the image encoder for pictures of up to `max_patches` patches ([`vision::VisionEncoder::open`]): from
    /// then on the backend takes pictures (`Backend::pictures`).
    pub fn open_pictures(&mut self, cfg: &VisionEncoderConfig, max_patches: usize, read: &mut vision::ReadTensor<'_>) -> Result<(), BackendError> {
        #[cfg(feature = "cuda")]
        {
            let encoder = vision::VisionEncoder::open(self, cfg, max_patches, read)?;
            self.encoder = Some(Box::new((encoder, None)));
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (cfg, max_patches, read);
            match self._never {}
        }
    }

    /// With `on`, state that is asked for with `Backend::alloc_demand` (the KV rows and indexer keys of a slot)
    /// is a reserved range of addresses whose memory comes with `commit_range` and goes with `release_range`, in
    /// the device's chunks. Off by default: `alloc_demand` is `alloc` then, and the other calls do nothing.
    ///
    /// A device that cannot map memory to reserved addresses, and a host-visible backend, stay as they are;
    /// [`CudaBackend::on_demand_kv`] says what came of it, and [`CudaBackend::on_demand_kv_refused`] why.
    pub fn with_on_demand_kv(self, on: bool) -> CudaBackend {
        #[cfg(feature = "cuda")]
        {
            let mut b = self;
            (b.demand, b.demand_refused) = (None, None);
            if on && b.inner.host_visible {
                b.demand_refused = Some("a host-visible backend allocates pinned memory, which is there whole".into());
            } else if on {
                match b.inner.vmm_info() {
                    Ok(info) => b.demand = Some(vmm::Slabs::with_chunk(info.chunk_bytes)),
                    Err(e) => b.demand_refused = Some(e.to_string()),
                }
            }
            b
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = on;
            match self._never {}
        }
    }

    /// Lets no more than `bytes` bytes of state on demand have memory at once (`None`: as much as the machine has).
    /// A `commit_range` past it is refused with `OutOfMemory`, as on a machine that has run out, and whoever asked
    /// ends as there: one request, in an engine that goes on. Without [`CudaBackend::with_on_demand_kv`] there is
    /// nothing to limit.
    pub fn limit_on_demand_kv(&mut self, bytes: Option<u64>) -> Result<(), BackendError> {
        #[cfg(feature = "cuda")]
        {
            // A limit under one chunk is a limit of none: 0 would mean that there is no limit.
            let chunk = self.inner.vmm_info().map_or(1, |info| info.chunk_bytes.max(1));
            self.inner.vmm_limit(bytes.map_or(0, |b| b.max(chunk)))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = bytes;
            match self._never {}
        }
    }

    /// Whether the state of slots comes on demand.
    pub fn on_demand_kv(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.demand.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            match self._never {}
        }
    }

    /// Why [`CudaBackend::with_on_demand_kv`] left the backend as it was, if it did.
    pub fn on_demand_kv_refused(&self) -> Option<&str> {
        #[cfg(feature = "cuda")]
        {
            self.demand_refused.as_deref()
        }
        #[cfg(not(feature = "cuda"))]
        {
            match self._never {}
        }
    }

    /// Switches to profiling mode: every launch is followed by a stream synchronisation and its
    /// wall time is added to its family. Slower than normal operation by one sync per launch.
    #[cfg(feature = "cuda")]
    pub fn profile(&mut self) -> ProfileHandle {
        self.profile.get_or_insert_with(ProfileHandle::default).clone()
    }

    /// Weight bytes one launch streams (0 for families that read no weight matrix) and, for those
    /// that do, what the matrix is.
    #[cfg(feature = "cuda")]
    fn weight_bytes(&mut self, call: &sparkplug_core::backend::KernelCall<'_>) -> (u64, Option<String>) {
        use sparkplug_core::backend::KernelCall as K;
        let fam = call.family();
        match *call {
            K::LinearDecode(a) | K::LinearPrefill(a) => {
                (a.w.bytes, Some(format!("{fam} fmt{} [{}x{}] rows {} epi {}", a.w.format, a.w.n, a.w.k, a.rows, a.epilogue)))
            }
            // A screen streams its Q2 copy (the rescore's candidate rows, a fraction of a megabyte,
            // are not counted); the full head, or the audit's full pass besides, the INT4 head.
            K::HeadScreen(a) => {
                use sparkplug_core::backend::{SPK_HEAD_FULL, SPK_HEAD_SCREEN};
                let (full, screen) = (a.ops & SPK_HEAD_FULL != 0, a.ops & SPK_HEAD_SCREEN != 0);
                let bytes = if full { a.head.bytes } else { 0 } + if screen { a.q2_codes.bytes + a.q2_params.bytes } else { 0 };
                let what = match (full, screen) {
                    (true, true) => "full + q2 screen",
                    (false, true) => "q2 screen",
                    _ => "full",
                };
                (bytes, Some(format!("{fam} {what} fmt{} [{}x{}] rows {}", a.head.format, a.head.n, a.head.k, a.rows)))
            }
            K::W25Decode(a) | K::W25Prefill(a) | K::Mxfp4Moe(a) => {
                // One record per group of routes: the Groups record starts with the group count.
                let mut n = [0u8; 4];
                match self.inner.read(a.groups, &mut n) {
                    Ok(()) => {
                        (i32::from_le_bytes(n).max(0) as u64 * expert_bytes(&a.experts), Some(format!("{fam} experts fmt{} rows {}", a.experts.format, a.rows)))
                    }
                    Err(_) => (0, None),
                }
            }
            _ => (0, None),
        }
    }

    /// Reads the device attributes without creating a context (`spk_rt_probe`).
    pub fn probe() -> Result<SpkDeviceInfo, BackendError> {
        #[cfg(feature = "cuda")]
        {
            device::probe()
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(unsupported())
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn unsupported() -> BackendError {
    BackendError::Unsupported("sparkplug was built without the `cuda` feature; rebuild with `--features cuda` (M1) or use the reference backend".into())
}

#[cfg(feature = "cuda")]
impl sparkplug_core::backend::Backend for CudaBackend {
    fn caps(&self) -> &sparkplug_core::backend::DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: sparkplug_core::backend::MemClass) -> Result<sparkplug_core::backend::Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn free(&mut self, buf: sparkplug_core::backend::Buf) {
        if let Some(slabs) = &mut self.demand {
            slabs.forget(buf.dev);
        }
        self.inner.free(buf)
    }
    fn alloc_demand(&mut self, bytes: u64, class: sparkplug_core::backend::MemClass) -> Result<sparkplug_core::backend::Buf, BackendError> {
        match &mut self.demand {
            Some(slabs) if class == sparkplug_core::backend::MemClass::State => slabs.reserve(&mut self.inner, bytes, class),
            _ => self.inner.alloc(bytes, class),
        }
    }
    fn commit_range(&mut self, buf: sparkplug_core::backend::Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        self.demand.as_mut().map_or(Ok(()), |slabs| slabs.commit(&mut self.inner, buf, offset, bytes))
    }
    fn release_range(&mut self, buf: sparkplug_core::backend::Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        self.demand.as_mut().map_or(Ok(()), |slabs| slabs.release(&mut self.inner, buf, offset, bytes))
    }
    fn zero_range(&mut self, buf: sparkplug_core::backend::Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        self.demand.as_mut().map_or(Ok(()), |slabs| slabs.zero(&mut self.inner, buf, offset, bytes))
    }
    fn demand_memory_stats(&self) -> sparkplug_core::backend::DemandMemoryStats {
        self.demand.as_ref().map(|slabs| slabs.stats()).unwrap_or_default()
    }
    fn adopt(&mut self, region: sparkplug_core::weights::HostRegion, read_only: bool) -> Result<sparkplug_core::backend::Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: sparkplug_core::backend::BufSlice, src: sparkplug_core::backend::BufSlice) -> Result<(), BackendError> {
        self.inner.copy(dst, src)
    }
    fn launch(&mut self, call: &sparkplug_core::backend::KernelCall<'_>) -> Result<(), BackendError> {
        let Some(profile) = self.profile.clone() else { return self.inner.launch(call) };
        let t0 = std::time::Instant::now();
        self.inner.launch(call)?;
        self.inner.sync()?;
        let seconds = t0.elapsed().as_secs_f64();
        let (weight_bytes, shape) = self.weight_bytes(call);
        let mut p = profile.0.lock().unwrap();
        let add = |f: &mut FamilyTime| {
            f.launches += 1;
            f.seconds += seconds;
            f.weight_bytes += weight_bytes;
        };
        add(p.families.entry(call.family()).or_default());
        if let Some(shape) = shape {
            add(p.shapes.entry(shape).or_default());
        }
        Ok(())
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        // Profiling synchronises after every launch, which a capture refuses.
        if self.profile.is_some() {
            return Err(BackendError::Unsupported("the profiling backend runs launch by launch".into()));
        }
        self.inner.begin_graph()
    }
    fn end_graph(&mut self) -> Result<sparkplug_core::backend::GraphId, BackendError> {
        self.inner.end_graph()
    }
    fn abort_graph(&mut self) {
        self.inner.abort_graph()
    }
    fn run_graph(&mut self, g: sparkplug_core::backend::GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn graph_host_bytes(&self) -> u64 {
        self.inner.graph_host_bytes()
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: sparkplug_core::backend::Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: sparkplug_core::backend::Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
    fn fork(&mut self) -> Result<(), BackendError> {
        self.inner.fork()
    }
    fn lane(&mut self, side: bool) -> Result<(), BackendError> {
        self.inner.lane(side)
    }
    fn join(&mut self) -> Result<(), BackendError> {
        self.inner.join()
    }
    fn device_info(&self) -> Option<SpkDeviceInfo> {
        Some(*self.inner.info())
    }
    /// All the rows a control block holds: a row of a window has the bits of a step of its own in
    /// every family (tests/batch.rs, tests/gdp.rs, tests/linear.rs, tests/experts.rs).
    fn max_window_rows(&self) -> u32 {
        sparkplug_core::arch::WindowLimits::MAX_ROWS
    }
    fn expert_ring(&self) -> Option<sparkplug_core::backend::ExpertRing> {
        Some(EXPERT_RING)
    }
    fn prefill_fp8(&mut self, scratch: sparkplug_core::backend::Dev, bytes: u64) -> Result<bool, BackendError> {
        self.inner.linear_fp8(scratch, bytes)?;
        Ok(true)
    }
    fn pictures(&self) -> Option<PictureSpec> {
        self.encoder.as_ref().map(|e| PictureSpec::of(e.0.config(), e.0.max_patches()))
    }
    fn encode_picture(&mut self, picture: &PictureInput) -> Result<(), BackendError> {
        let Some(mut encoder) = self.encoder.take() else { return Err(BackendError::Unsupported("no image encoder".into())) };
        let image = VisionImageInput { height: picture.height() as usize, width: picture.width() as usize, chw: picture.chw().to_vec() };
        let begun = encoder.0.begin(self, &image);
        let begun = begun.map(|pass| encoder.1 = Some(pass));
        self.encoder = Some(encoder);
        begun
    }
    fn encode_more(&mut self, rows: u32) -> Result<Option<sparkplug_core::backend::Dev>, BackendError> {
        let Some(mut encoder) = self.encoder.take() else { return Err(BackendError::Unsupported("no image encoder".into())) };
        let more = match &mut encoder.1 {
            Some(pass) => encoder.0.advance(self, pass, rows as u64 * vision::NANOS_A_ROW),
            None => Err(BackendError::Invalid("no picture is under way".into())),
        };
        self.encoder = Some(encoder);
        self.inner.sync()?;
        Ok(more?.map(|rows| rows.dev))
    }
    fn host_ptr(&self, dev: sparkplug_core::backend::Dev, bytes: u64) -> Option<*mut u8> {
        self.inner.host_range(dev, bytes)
    }
    fn release(&mut self, region: sparkplug_core::weights::HostRegion) -> Result<(), BackendError> {
        self.inner.release(region)
    }
    fn advise_read_mostly(&mut self, dev: sparkplug_core::backend::Dev, bytes: u64) -> Result<(), BackendError> {
        self.inner.advise_read_mostly(dev, bytes)
    }
    fn stream_read(&mut self, dev: sparkplug_core::backend::Dev, bytes: u64) -> Result<Option<sparkplug_core::backend::StreamRead>, BackendError> {
        self.inner.stream_read(dev, bytes, None).map(Some)
    }
    fn stream_copy(
        &mut self,
        dst: sparkplug_core::backend::Dev,
        src: sparkplug_core::backend::Dev,
        bytes: u64,
    ) -> Result<Option<sparkplug_core::backend::StreamRead>, BackendError> {
        self.inner.stream_read(src, bytes, Some(dst)).map(Some)
    }
    fn crc32c(&mut self, dev: sparkplug_core::backend::Dev, bytes: u64) -> Result<Option<u32>, BackendError> {
        self.inner.crc32c(dev, bytes).map(Some)
    }
    fn s2_pack(
        &mut self,
        experts: &sparkplug_core::backend::SpkWeight,
        image: sparkplug_core::backend::Dev,
        install: bool,
    ) -> Result<Option<sparkplug_core::backend::SpkS2Stats>, BackendError> {
        self.inner.s2_pack(experts, image, install)
    }
    fn w2_columns(
        &mut self,
        experts: &sparkplug_core::backend::SpkWeight,
        image: sparkplug_core::backend::Dev,
        image_bytes: u64,
    ) -> Result<Option<sparkplug_core::backend::SpkColumnsStats>, BackendError> {
        self.inner.w2_columns(experts, image, image_bytes)
    }
}

#[cfg(feature = "cuda")]
impl CudaBackend {
    /// Blocks of the streaming probe's launch plan (0 = the default, 6 per SM).
    pub fn set_probe_blocks(&mut self, blocks: u32) {
        self.inner.probe_blocks = blocks;
    }

    /// The weights K14 gives the `n` f32 logits at `logits`, at `temperature` (> 0) and relative
    /// to `best`: `n` f64 at `weights`, each `sampler::weight` of its logit bit for bit
    /// (`spk_m2_sample_weights`; `tests/sample.rs` holds the device to that).
    pub fn sample_weights(
        &mut self,
        logits: sparkplug_core::backend::Dev,
        weights: sparkplug_core::backend::Dev,
        n: u32,
        temperature: f32,
        best: f32,
    ) -> Result<(), BackendError> {
        self.inner.sample_weights(logits, weights, n, temperature, best)
    }
}

#[cfg(all(test, not(feature = "cuda")))]
mod tests {
    use super::*;

    #[test]
    fn without_the_feature_the_backend_is_unsupported() {
        assert!(!compiled_with_cuda());
        assert!(matches!(CudaBackend::new(), Err(BackendError::Unsupported(_))));
        assert!(matches!(CudaBackend::probe(), Err(BackendError::Unsupported(_))));
    }

    /// ADR-013 §4.2: 3,203,840 bytes of a record of 3,403,776, where `MXFP4` has 3,342,336.
    #[test]
    fn an_expert_of_format_22_is_streamed_without_the_scales_it_has_twice() {
        use sparkplug_core::backend::SpkWeight;
        use sparkplug_core::layouts::ExpertGeom;
        use sparkplug_core::weights::TensorFormat::{Mxfp4, Mxfp4S2, W25Q2};
        let of = |format: sparkplug_core::weights::TensorFormat, n_mid: usize, k_lat: usize| {
            let g = ExpertGeom { n_mid, k_lat };
            let stride_bytes = match format {
                Mxfp4S2 => g.mxfp4_s2_offsets().record,
                Mxfp4 => g.mxfp4_sub_offsets().1,
                _ => g.w25_sub_offsets().1,
            };
            let w = SpkWeight { format: format as u32, n: n_mid as u32, k: k_lat as u32, stride_bytes, ..Default::default() };
            (stride_bytes, expert_bytes(&w))
        };
        assert_eq!(of(Mxfp4S2, 4096, 768), (3_403_776, 3_203_840));
        assert_eq!([of(Mxfp4, 4096, 768), of(W25Q2, 4096, 768)], [(3_342_336, 3_342_336), (1_769_472, 1_769_472)]);
        // Without a kernel for the packed scales, the MXFP4 record inside is what is read.
        assert_eq!(of(Mxfp4S2, 256, 64), (24_576, of(Mxfp4, 256, 64).0));
    }
}

//! Adapters for tests at seam S1: they wrap a real adapter, delegate every call, and let a test
//! observe it or interfere with it (pause at a call, inject a fault) without reaching inside the
//! engine.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::arch::{GridBitmap, StateGeometry};
use crate::backend::*;
use crate::backend_v3::{V3Call, V3Op};
use crate::engine::{Engine, Event, Generation};
use crate::error::{BackendError, StateError};
use crate::ids::{Position, RequestId, SlotId, TokenId};
use crate::picture::{PictureDigest, PictureInput, PictureSpec};
use crate::reference::ReferenceBackend;
use crate::state::{CachePolicy, CheckpointKind, Outcome, PoolStats, SlotLease, StatePool};
use crate::tree::TreeCall;
use crate::weights::HostRegion;

/// A reference backend shared between the engine and the test.
#[derive(Clone)]
pub struct SharedBackend(pub Arc<Mutex<ReferenceBackend>>);

impl SharedBackend {
    pub fn new() -> Self {
        SharedBackend(Arc::new(Mutex::new(ReferenceBackend::new())))
    }
    pub fn read_bytes(&self, at: Dev, len: usize) -> Vec<u8> {
        self.0.lock().unwrap().mem().read(at, len).unwrap()
    }
}

impl Default for SharedBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// A predicate deciding, for each launch, whether to pause (gate) or fail (fault) on it.
pub type CallFilter = Box<dyn FnMut(&KernelCall<'_>) -> bool + Send>;

/// Far more than an engine takes to its next launch, or a test to open its gate: what has not come by then never will.
const STUCK: Duration = Duration::from_secs(60);

/// A gate the test opens to let a paused backend continue.
#[derive(Clone, Default)]
pub struct Gate {
    inner: Arc<(Mutex<GateState>, Condvar)>,
}

#[derive(Default)]
struct GateState {
    paused: bool,
    released: u64,
    hits: u64,
}

impl Gate {
    /// Blocks until the backend is paused at the gate.
    #[track_caller]
    pub fn wait_paused(&self) {
        let (m, cv) = &*self.inner;
        let waited = cv.wait_timeout_while(m.lock().unwrap(), STUCK, |g| !g.paused).unwrap().1;
        assert!(!waited.timed_out(), "the engine has not come to the gate in {STUCK:?}");
    }
    /// Lets the paused backend continue.
    pub fn release(&self) {
        let (m, cv) = &*self.inner;
        let mut g = m.lock().unwrap();
        g.released = g.released.saturating_add(1);
        g.paused = false;
        cv.notify_all();
    }
    /// Lets the backend continue, now and at every later pause.
    pub fn open(&self) {
        let (m, cv) = &*self.inner;
        let mut g = m.lock().unwrap();
        g.released = u64::MAX;
        g.paused = false;
        cv.notify_all();
    }
    fn pass(&self) {
        let (m, cv) = &*self.inner;
        let mut g = m.lock().unwrap();
        g.hits += 1;
        let ticket = g.hits;
        g.paused = true;
        cv.notify_all();
        let waited = cv.wait_timeout_while(g, STUCK, |g| g.released < ticket).unwrap().1;
        assert!(!waited.timed_out(), "nobody has opened the gate in {STUCK:?}");
    }
}

/// Opens the gate when dropped. As a field in front of the engine it guards, it lets a test that fails
/// while the engine is paused fail, instead of waiting for the engine thread. Variables are dropped the
/// other way round, the last one first: for those there is [`GatedEngine`].
pub struct OpenOnDrop(pub Gate);

impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.open();
    }
}

/// An engine that pauses at a gate, and opens it before it waits for its thread. A test that fails while
/// the engine is paused then fails, in whatever order its variables are dropped.
pub struct GatedEngine {
    gate: Gate,
    engine: Engine,
}

impl GatedEngine {
    pub fn new(gate: &Gate, engine: Engine) -> Self {
        GatedEngine { gate: gate.clone(), engine }
    }
}

impl std::ops::Deref for GatedEngine {
    type Target = Engine;
    fn deref(&self) -> &Engine {
        &self.engine
    }
}

impl Drop for GatedEngine {
    fn drop(&mut self) {
        self.gate.open();
    }
}

/// Called after each launch that succeeded, with the backend it ran on: a test rewrites what the
/// launch wrote (a draft, say) before the next launch reads it.
pub type AfterLaunch = Box<dyn FnMut(&KernelCall<'_>, &mut dyn Backend) + Send>;

/// The arguments a K14 launch runs with, from those the program emitted: a test narrows K14's
/// working set (`cap`) to make a draw overflow.
pub type SampleRewrite = Box<dyn FnMut(SpkSampleArgs) -> SpkSampleArgs + Send>;

/// Wraps a backend: pauses at launches matching `pause_on`, fails launches matching `fail_on`,
/// runs K14 with the arguments `rewrite_sample` returns, and hands every launch that ran to
/// `after`.
/// What [`InterposedBackend::log_lanes`] records, in issue order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneEvent {
    Fork,
    Join,
    /// A launch of a kernel family, on the side lane (`true`) or the origin.
    Launch {
        side: bool,
        family: &'static str,
    },
}

pub type LaneLog = Arc<Mutex<Vec<LaneEvent>>>;

pub struct InterposedBackend<B: Backend> {
    pub inner: B,
    pub gate: Gate,
    pause_on: Option<CallFilter>,
    fail_on: Option<CallFilter>,
    after: Option<AfterLaunch>,
    rewrite_sample: Option<SampleRewrite>,
    lanes: Option<LaneLog>,
    waits: Option<Arc<AtomicU64>>,
    side: bool,
    window_rows: Option<u32>,
    program_rows: Option<u32>,
    expert_ring: Option<ExpertRing>,
    graph_bytes: Option<u64>,
    captured: u64,
}

impl<B: Backend> InterposedBackend<B> {
    pub fn new(inner: B) -> Self {
        InterposedBackend {
            inner,
            gate: Gate::default(),
            pause_on: None,
            fail_on: None,
            after: None,
            rewrite_sample: None,
            lanes: None,
            waits: None,
            side: false,
            window_rows: None,
            program_rows: None,
            expert_ring: None,
            graph_bytes: None,
            captured: 0,
        }
    }
    /// Says that every captured graph takes `bytes` of host memory, whatever `inner` says.
    pub fn graph_bytes(mut self, bytes: u64) -> Self {
        self.graph_bytes = Some(bytes);
        self
    }
    /// Says that K07 has the ring `ring`, whatever `inner` says.
    pub fn expert_ring(mut self, ring: ExpertRing) -> Self {
        self.expert_ring = Some(ring);
        self
    }
    /// Says that the kernels compute windows of up to `rows` rows exactly, whatever `inner` says.
    pub fn window_rows(mut self, rows: u32) -> Self {
        self.window_rows = Some(rows);
        self
    }
    /// Says that a step program takes `rows` rows at most, whatever `inner` says.
    pub fn program_rows(mut self, rows: u32) -> Self {
        self.program_rows = Some(rows);
        self
    }
    /// Records forks, joins and each launch's lane into `log` (no hook: graphs still capture,
    /// so a replay is not seen).
    pub fn log_lanes(mut self, log: LaneLog) -> Self {
        self.lanes = Some(log);
        self
    }
    /// Counts in `waits` how often the engine waited for the device.
    pub fn count_waits(mut self, waits: Arc<AtomicU64>) -> Self {
        self.waits = Some(waits);
        self
    }
    pub fn rewrite_sample(mut self, f: SampleRewrite) -> Self {
        self.rewrite_sample = Some(f);
        self
    }
    pub fn pause_on(mut self, f: CallFilter) -> Self {
        self.pause_on = Some(f);
        self
    }
    pub fn fail_on(mut self, f: CallFilter) -> Self {
        self.fail_on = Some(f);
        self
    }
    pub fn after(mut self, f: AfterLaunch) -> Self {
        self.after = Some(f);
        self
    }
}

impl Backend for SharedBackend {
    fn caps(&self) -> &DeviceCaps {
        static CAPS: std::sync::OnceLock<DeviceCaps> = std::sync::OnceLock::new();
        CAPS.get_or_init(|| DeviceCaps {
            name: "reference (CPU FP32, shared)".into(),
            is_reference: true,
            sm_count: 0,
            in_graph_stochastic: true,
            mtp_drafter: true,
            head_screen: true,
            step_entries: SPK_MAX_BATCH,
        })
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.0.lock().unwrap().alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.0.lock().unwrap().free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.0.lock().unwrap().adopt(region, read_only)
    }
    fn max_window_rows(&self) -> u32 {
        self.0.lock().unwrap().max_window_rows()
    }
    fn prefill_fp8(&mut self, scratch: Dev, bytes: u64) -> Result<bool, BackendError> {
        self.0.lock().unwrap().prefill_fp8(scratch, bytes)
    }
    fn pages_named(&mut self, arrays: &[Buf], names: &[u32]) {
        self.0.lock().unwrap().pages_named(arrays, names)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.0.lock().unwrap().copy(dst, src)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        self.0.lock().unwrap().launch(call)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.0.lock().unwrap().begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.0.lock().unwrap().end_graph()
    }
    fn abort_graph(&mut self) {
        self.0.lock().unwrap().abort_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.0.lock().unwrap().run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.0.lock().unwrap().write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.0.lock().unwrap().read(src, out)
    }
    fn has_dense_kernels(&self) -> bool {
        true
    }
    fn launch_dense(&mut self, call: &DenseCall<'_>) -> Result<(), BackendError> {
        self.0.lock().unwrap().launch_dense(call)
    }
    fn max_program_rows(&self) -> u32 {
        self.0.lock().unwrap().max_program_rows()
    }
    fn has_tree_kernels(&self) -> bool {
        true
    }
    fn pictures(&self) -> Option<PictureSpec> {
        self.0.lock().unwrap().pictures()
    }
    fn encode_picture(&mut self, picture: &PictureInput) -> Result<(), BackendError> {
        self.0.lock().unwrap().encode_picture(picture)
    }
    fn encode_more(&mut self, rows: u32) -> Result<Option<Dev>, BackendError> {
        self.0.lock().unwrap().encode_more(rows)
    }
    fn launch_tree(&mut self, call: &TreeCall<'_>) -> Result<(), BackendError> {
        self.0.lock().unwrap().launch_tree(call)
    }
    fn supports_v3(&self, op: V3Op) -> bool {
        self.0.lock().unwrap().supports_v3(op)
    }
    fn launch_v3(&mut self, call: &V3Call<'_>) -> Result<(), BackendError> {
        self.0.lock().unwrap().launch_v3(call)
    }
}

impl<B: Backend> Backend for InterposedBackend<B> {
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn alloc_demand(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.inner.alloc_demand(bytes, class)
    }
    fn commit_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        self.inner.commit_range(buf, offset, bytes)
    }
    fn release_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        self.inner.release_range(buf, offset, bytes)
    }
    fn zero_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        self.inner.zero_range(buf, offset, bytes)
    }
    fn demand_memory_stats(&self) -> DemandMemoryStats {
        self.inner.demand_memory_stats()
    }
    fn pages_named(&mut self, arrays: &[Buf], names: &[u32]) {
        self.inner.pages_named(arrays, names)
    }
    fn max_window_rows(&self) -> u32 {
        self.window_rows.unwrap_or_else(|| self.inner.max_window_rows())
    }
    fn expert_ring(&self) -> Option<ExpertRing> {
        self.expert_ring.or_else(|| self.inner.expert_ring())
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.inner.copy(dst, src)
    }
    fn fork(&mut self) -> Result<(), BackendError> {
        if let Some(log) = &self.lanes {
            log.lock().unwrap().push(LaneEvent::Fork);
        }
        self.inner.fork()
    }
    fn lane(&mut self, side: bool) -> Result<(), BackendError> {
        self.side = side;
        self.inner.lane(side)
    }
    fn join(&mut self) -> Result<(), BackendError> {
        if let Some(log) = &self.lanes {
            log.lock().unwrap().push(LaneEvent::Join);
        }
        self.side = false;
        self.inner.join()
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        if let Some(log) = &self.lanes {
            log.lock().unwrap().push(LaneEvent::Launch { side: self.side, family: call.family() });
        }
        if let Some(f) = &mut self.fail_on {
            if f(call) {
                return Err(BackendError::Device(format!("injected fault in {}", call.family())));
            }
        }
        if let Some(f) = &mut self.pause_on {
            if f(call) {
                self.gate.pass();
            }
        }
        let rewritten = match (call, &mut self.rewrite_sample) {
            (KernelCall::SampleVerify(a), Some(f)) => Some(f(**a)),
            _ => None,
        };
        let call = match &rewritten {
            Some(a) => &KernelCall::SampleVerify(a),
            None => call,
        };
        self.inner.launch(call)?;
        if let Some(f) = &mut self.after {
            f(call, &mut self.inner);
        }
        Ok(())
    }
    /// A hook has to see every launch as it runs, which the replay of a graph does not show it:
    /// with one installed this backend does not capture, and the engine runs launch by launch.
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        if self.pause_on.is_some() || self.fail_on.is_some() || self.after.is_some() || self.rewrite_sample.is_some() {
            return Err(BackendError::Unsupported("an interposed backend with hooks runs launch by launch".into()));
        }
        self.inner.begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.side = false;
        let graph = self.inner.end_graph()?;
        self.captured += 1;
        Ok(graph)
    }
    fn graph_host_bytes(&self) -> u64 {
        self.graph_bytes.map_or_else(|| self.inner.graph_host_bytes(), |bytes| bytes * self.captured)
    }
    fn abort_graph(&mut self) {
        self.side = false;
        self.inner.abort_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.waits.iter().for_each(|w| _ = w.fetch_add(1, Ordering::SeqCst));
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
    fn device_info(&self) -> Option<SpkDeviceInfo> {
        self.inner.device_info()
    }
    fn host_ptr(&self, dev: Dev, bytes: u64) -> Option<*mut u8> {
        self.inner.host_ptr(dev, bytes)
    }
    fn release(&mut self, region: HostRegion) -> Result<(), BackendError> {
        self.inner.release(region)
    }
    fn advise_read_mostly(&mut self, dev: Dev, bytes: u64) -> Result<(), BackendError> {
        self.inner.advise_read_mostly(dev, bytes)
    }
    fn stream_read(&mut self, dev: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        self.inner.stream_read(dev, bytes)
    }
    fn stream_copy(&mut self, dst: Dev, src: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        self.inner.stream_copy(dst, src, bytes)
    }
    fn crc32c(&mut self, dev: Dev, bytes: u64) -> Result<Option<u32>, BackendError> {
        self.inner.crc32c(dev, bytes)
    }
    fn s2_pack(&mut self, experts: &SpkWeight, image: Dev, install: bool) -> Result<Option<SpkS2Stats>, BackendError> {
        self.inner.s2_pack(experts, image, install)
    }
    fn w2_columns(&mut self, experts: &SpkWeight, image: Dev, image_bytes: u64) -> Result<Option<SpkColumnsStats>, BackendError> {
        self.inner.w2_columns(experts, image, image_bytes)
    }
    fn prefill_fp8(&mut self, scratch: Dev, bytes: u64) -> Result<bool, BackendError> {
        self.inner.prefill_fp8(scratch, bytes)
    }
    fn pictures(&self) -> Option<PictureSpec> {
        self.inner.pictures()
    }
    fn encode_picture(&mut self, picture: &PictureInput) -> Result<(), BackendError> {
        self.inner.encode_picture(picture)
    }
    fn encode_more(&mut self, rows: u32) -> Result<Option<Dev>, BackendError> {
        self.inner.encode_more(rows)
    }
    fn has_dense_kernels(&self) -> bool {
        self.inner.has_dense_kernels()
    }
    fn launch_dense(&mut self, call: &DenseCall<'_>) -> Result<(), BackendError> {
        self.inner.launch_dense(call)
    }
    fn max_program_rows(&self) -> u32 {
        self.program_rows.unwrap_or_else(|| self.inner.max_program_rows())
    }
    fn has_tree_kernels(&self) -> bool {
        self.inner.has_tree_kernels()
    }
    fn launch_tree(&mut self, call: &TreeCall<'_>) -> Result<(), BackendError> {
        self.inner.launch_tree(call)
    }
    fn supports_v3(&self, op: V3Op) -> bool {
        self.inner.supports_v3(op)
    }
    fn launch_v3(&mut self, call: &V3Call<'_>) -> Result<(), BackendError> {
        self.inner.launch_v3(call)
    }
}

/// What a byte of memory on demand holds while it has no memory behind it ([`DemandBackend`]).
pub const UNCOMMITTED: u8 = 0xDB;

/// Wraps a backend and gives it memory on demand (`Backend::alloc_demand`), as a device with little memory has
/// it: chunks of `chunk` bytes, of which no more than a budget can have memory at once. The addresses are the
/// inner backend's, so every kernel runs as it does there. What it adds is the bookkeeping, and three things a
/// test can see: memory that comes is zeroed, memory that is not there holds [`UNCOMMITTED`] in every byte, and
/// a wait for the device panics if anything was written there, as the write would have faulted on a device.
pub struct DemandBackend<B: Backend> {
    pub inner: B,
    memory: DemandMemory,
}

/// The books of a [`DemandBackend`], for the test that has given the backend away.
#[derive(Clone)]
pub struct DemandMemory(Arc<Mutex<DemandBooks>>);

struct DemandBooks {
    chunk: u64,
    budget: u64,
    /// By address: the buffer, and which of its chunks have memory.
    held: std::collections::BTreeMap<Dev, (Buf, Vec<bool>)>,
    stats: DemandMemoryStats,
    audit: bool,
    /// So many of the next chunks that are to go stay.
    kept: u64,
}

impl DemandMemory {
    pub fn stats(&self) -> DemandMemoryStats {
        self.0.lock().unwrap().stats
    }
    /// The most bytes that can have memory at once, from now on. What has memory keeps it.
    pub fn set_budget(&self, bytes: u64) {
        self.0.lock().unwrap().budget = bytes;
    }
    /// The device will not take back the next `chunks` chunks that a release is about: each stays where it is, with what it
    /// holds, and the release that wanted it does the rest and fails, as the CUDA backend's does (`shim/vmm.h`).
    pub fn refuse_releases(&self, chunks: u64) {
        self.0.lock().unwrap().kept = chunks;
    }
    /// The byte ranges of the buffer at `dev` that have memory, as offsets, neighbours joined.
    pub fn committed(&self, dev: Dev) -> Vec<std::ops::Range<u64>> {
        let books = self.0.lock().unwrap();
        let Some((buf, chunks)) = books.held.get(&dev) else { return vec![] };
        let mut runs: Vec<std::ops::Range<u64>> = vec![];
        for (i, _) in chunks.iter().enumerate().filter(|c| *c.1) {
            let (start, end) = (i as u64 * books.chunk, ((i as u64 + 1) * books.chunk).min(buf.bytes));
            match runs.last_mut() {
                Some(run) if run.end == start => run.end = end,
                _ => runs.push(start..end),
            }
        }
        runs
    }
    /// Every buffer on demand, in the order of their addresses.
    pub fn buffers(&self) -> Vec<Buf> {
        self.0.lock().unwrap().held.values().map(|h| h.0).collect()
    }
}

impl DemandBooks {
    /// The chunks of a buffer that `[offset, offset + bytes)` touches.
    fn touched(&self, buf: &Buf, offset: u64, bytes: u64) -> Result<std::ops::Range<usize>, BackendError> {
        let end = offset.checked_add(bytes).filter(|&end| end <= buf.bytes);
        let end = end.ok_or_else(|| BackendError::Invalid(format!("{offset} + {bytes} bytes of a buffer of {}", buf.bytes)))?;
        Ok(if bytes == 0 { 0..0 } else { (offset / self.chunk) as usize..end.div_ceil(self.chunk) as usize })
    }
    /// Where chunk `i` of a buffer is, and how long: the last one may be short.
    fn place(&self, buf: &Buf, i: usize) -> (Dev, usize) {
        let start = i as u64 * self.chunk;
        (buf.dev + start, self.chunk.min(buf.bytes - start) as usize)
    }
}

impl<B: Backend> DemandBackend<B> {
    /// Over `inner`, in chunks of `chunk` bytes, of which `budget` bytes can have memory at once.
    pub fn new(inner: B, chunk: u64, budget: u64) -> Self {
        let stats = DemandMemoryStats { enabled: true, chunk_bytes: chunk, ..Default::default() };
        let books = DemandBooks { chunk: chunk.max(1), budget, held: Default::default(), stats, audit: true, kept: 0 };
        DemandBackend { inner, memory: DemandMemory(Arc::new(Mutex::new(books))) }
    }
    pub fn memory(&self) -> DemandMemory {
        self.memory.clone()
    }
    /// Does not look for writes into memory that is not there: for a test that makes them on purpose.
    pub fn unaudited(self) -> Self {
        self.memory.0.lock().unwrap().audit = false;
        self
    }
    fn fill(&mut self, at: Dev, len: usize, byte: u8) -> Result<(), BackendError> {
        self.inner.write(at, &vec![byte; len])
    }
    /// Panics if a byte without memory behind it no longer holds [`UNCOMMITTED`].
    pub fn audit(&mut self) {
        let books = self.memory.0.lock().unwrap();
        for (buf, chunks) in books.held.values() {
            for (i, _) in chunks.iter().enumerate().filter(|c| !*c.1) {
                let (at, len) = books.place(buf, i);
                let mut bytes = vec![0; len];
                self.inner.read(at, &mut bytes).unwrap();
                let written = bytes.iter().position(|&b| b != UNCOMMITTED);
                assert!(
                    written.is_none(),
                    "a write into memory that is not committed: byte {} of the buffer at {:#x}",
                    i * books.chunk as usize + written.unwrap(),
                    buf.dev
                );
            }
        }
    }
}

impl<B: Backend> Backend for DemandBackend<B> {
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn alloc_demand(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        let buf = self.inner.alloc(bytes, class)?;
        self.fill(buf.dev, bytes as usize, UNCOMMITTED)?;
        let mut books = self.memory.0.lock().unwrap();
        let chunks = bytes.div_ceil(books.chunk) as usize;
        books.held.insert(buf.dev, (buf, vec![false; chunks]));
        books.stats.reserved_bytes += bytes;
        Ok(buf)
    }
    fn commit_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        let mut books = self.memory.0.lock().unwrap();
        let Some((held, chunks)) = books.held.get(&buf.dev) else { return Ok(()) };
        let (held, missing): (Buf, Vec<usize>) = (*held, books.touched(held, offset, bytes)?.filter(|&i| !chunks[i]).collect());
        let wanted: u64 = missing.iter().map(|&i| books.place(&held, i).1 as u64).sum();
        if books.stats.committed_bytes + wanted > books.budget {
            // Nothing was taken: there is nothing to give back.
            books.stats.commits_refused += 1;
            return Err(BackendError::OutOfMemory(wanted));
        }
        let places: Vec<(Dev, usize)> = missing.iter().map(|&i| books.place(&held, i)).collect();
        for &i in &missing {
            books.held.get_mut(&buf.dev).unwrap().1[i] = true;
        }
        books.stats.committed_bytes += wanted;
        books.stats.peak_committed_bytes = books.stats.peak_committed_bytes.max(books.stats.committed_bytes);
        books.stats.chunks_committed += missing.len() as u64;
        drop(books);
        places.into_iter().try_for_each(|(at, len)| self.fill(at, len, 0))
    }
    fn release_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        let mut books = self.memory.0.lock().unwrap();
        let Some((held, chunks)) = books.held.get(&buf.dev) else { return Ok(()) };
        let (held, end) = (*held, books.touched(held, offset, bytes).map(|_| offset + bytes)?);
        // Whole chunks only: one that begins before the range keeps its memory, and so does one that ends
        // behind it, unless it is the short one at the end of the buffer.
        let inside = |i: &usize| {
            let (start, len) = (*i as u64 * books.chunk, books.place(&held, *i).1 as u64);
            start >= offset && start + len <= end
        };
        let mut going: Vec<usize> = (0..chunks.len()).filter(|&i| chunks[i]).filter(inside).collect();
        let kept = going.drain(..going.len().min(books.kept as usize)).count();
        books.kept -= kept as u64;
        let places: Vec<(Dev, usize)> = going.iter().map(|&i| books.place(&held, i)).collect();
        for &i in &going {
            books.held.get_mut(&buf.dev).unwrap().1[i] = false;
        }
        books.stats.committed_bytes -= places.iter().map(|p| p.1 as u64).sum::<u64>();
        books.stats.chunks_released += going.len() as u64;
        drop(books);
        places.into_iter().try_for_each(|(at, len)| self.fill(at, len, UNCOMMITTED))?;
        if kept > 0 {
            return Err(BackendError::Device(format!("{kept} chunks of memory on demand were not taken back")));
        }
        Ok(())
    }
    fn zero_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        let books = self.memory.0.lock().unwrap();
        let Some((held, chunks)) = books.held.get(&buf.dev) else { return Ok(()) };
        let end = offset + bytes;
        let mut places = vec![];
        for i in books.touched(held, offset, bytes)?.filter(|&i| chunks[i]) {
            let (at, len) = books.place(held, i);
            let (from, to) = (at.max(held.dev + offset), (at + len as u64).min(held.dev + end));
            places.push((from, (to - from) as usize));
        }
        drop(books);
        places.into_iter().try_for_each(|(at, len)| self.fill(at, len, 0))
    }
    fn demand_memory_stats(&self) -> DemandMemoryStats {
        self.memory.stats()
    }
    fn graph_host_bytes(&self) -> u64 {
        self.inner.graph_host_bytes()
    }
    fn pages_named(&mut self, arrays: &[Buf], names: &[u32]) {
        self.inner.pages_named(arrays, names)
    }
    fn free(&mut self, buf: Buf) {
        let mut books = self.memory.0.lock().unwrap();
        if let Some((held, chunks)) = books.held.remove(&buf.dev) {
            let committed: u64 = (0..chunks.len()).filter(|&i| chunks[i]).map(|i| books.place(&held, i).1 as u64).sum();
            books.stats.committed_bytes -= committed;
            books.stats.reserved_bytes -= held.bytes;
        }
        drop(books);
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn max_window_rows(&self) -> u32 {
        self.inner.max_window_rows()
    }
    fn expert_ring(&self) -> Option<ExpertRing> {
        self.inner.expert_ring()
    }
    fn prefill_fp8(&mut self, scratch: Dev, bytes: u64) -> Result<bool, BackendError> {
        self.inner.prefill_fp8(scratch, bytes)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.inner.copy(dst, src)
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
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        self.inner.launch(call)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.inner.begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.inner.end_graph()
    }
    fn abort_graph(&mut self) {
        self.inner.abort_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()?;
        if self.memory.0.lock().unwrap().audit {
            self.audit();
        }
        Ok(())
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
    fn device_info(&self) -> Option<SpkDeviceInfo> {
        self.inner.device_info()
    }
    fn host_ptr(&self, dev: Dev, bytes: u64) -> Option<*mut u8> {
        self.inner.host_ptr(dev, bytes)
    }
    fn release(&mut self, region: HostRegion) -> Result<(), BackendError> {
        self.inner.release(region)
    }
    fn advise_read_mostly(&mut self, dev: Dev, bytes: u64) -> Result<(), BackendError> {
        self.inner.advise_read_mostly(dev, bytes)
    }
    fn stream_read(&mut self, dev: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        self.inner.stream_read(dev, bytes)
    }
    fn stream_copy(&mut self, dst: Dev, src: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        self.inner.stream_copy(dst, src, bytes)
    }
    fn crc32c(&mut self, dev: Dev, bytes: u64) -> Result<Option<u32>, BackendError> {
        self.inner.crc32c(dev, bytes)
    }
    fn s2_pack(&mut self, experts: &SpkWeight, image: Dev, install: bool) -> Result<Option<SpkS2Stats>, BackendError> {
        self.inner.s2_pack(experts, image, install)
    }
    fn pictures(&self) -> Option<PictureSpec> {
        self.inner.pictures()
    }
    fn encode_picture(&mut self, picture: &PictureInput) -> Result<(), BackendError> {
        self.inner.encode_picture(picture)
    }
    fn encode_more(&mut self, rows: u32) -> Result<Option<Dev>, BackendError> {
        self.inner.encode_more(rows)
    }
    fn w2_columns(&mut self, experts: &SpkWeight, image: Dev, image_bytes: u64) -> Result<Option<SpkColumnsStats>, BackendError> {
        self.inner.w2_columns(experts, image, image_bytes)
    }
    fn has_dense_kernels(&self) -> bool {
        self.inner.has_dense_kernels()
    }
    fn launch_dense(&mut self, call: &DenseCall<'_>) -> Result<(), BackendError> {
        self.inner.launch_dense(call)
    }
    fn max_program_rows(&self) -> u32 {
        self.inner.max_program_rows()
    }
    fn has_tree_kernels(&self) -> bool {
        self.inner.has_tree_kernels()
    }
    fn launch_tree(&mut self, call: &TreeCall<'_>) -> Result<(), BackendError> {
        self.inner.launch_tree(call)
    }
    fn supports_v3(&self, op: V3Op) -> bool {
        self.inner.supports_v3(op)
    }
    fn launch_v3(&mut self, call: &V3Call<'_>) -> Result<(), BackendError> {
        self.inner.launch_v3(call)
    }
}

/// What [`SharedPool::on_idle`] puts in the place of [`StatePool::maintain`].
pub type IdleWork<P> = Box<dyn FnMut(&mut P, &mut dyn Backend) -> Option<Duration> + Send>;

/// A state pool shared between the engine and the test.
pub struct SharedPool<P: StatePool> {
    pub inner: Arc<Mutex<P>>,
    geom: StateGeometry,
    idle: Option<Arc<Mutex<IdleWork<P>>>>,
    #[cfg(test)]
    pub(crate) on_ensure: Option<Arc<dyn Fn(SlotId, Position) + Send + Sync>>,
}

impl<P: StatePool> SharedPool<P> {
    pub fn new(p: P) -> Self {
        let geom = *p.geometry();
        SharedPool {
            inner: Arc::new(Mutex::new(p)),
            geom,
            idle: None,
            #[cfg(test)]
            on_ensure: None,
        }
    }

    /// The engine's idle time goes to `work` instead of [`StatePool::maintain`] of the pool: the
    /// test scripts it, or does the pool's own work itself, through `inner`.
    pub fn on_idle(self, work: IdleWork<P>) -> Self {
        SharedPool { idle: Some(Arc::new(Mutex::new(work))), ..self }
    }
}

impl<P: StatePool> Clone for SharedPool<P> {
    fn clone(&self) -> Self {
        SharedPool {
            inner: self.inner.clone(),
            geom: self.geom,
            idle: self.idle.clone(),
            #[cfg(test)]
            on_ensure: self.on_ensure.clone(),
        }
    }
}

impl<P: StatePool> StatePool for SharedPool<P> {
    fn geometry(&self) -> &StateGeometry {
        &self.geom
    }
    fn picture(&mut self, id: TokenId, digest: &PictureDigest) {
        self.inner.lock().unwrap().picture(id, digest)
    }
    fn acquire_for(&mut self, prompt: &[TokenId], policy: CachePolicy, drafts: bool, sink: &mut dyn Backend) -> Result<SlotLease, StateError> {
        self.acquire_with(prompt, policy, drafts, false, sink)
    }

    fn acquire_with(
        &mut self,
        prompt: &[TokenId],
        policy: CachePolicy,
        drafts: bool,
        fork_parent: bool,
        sink: &mut dyn Backend,
    ) -> Result<SlotLease, StateError> {
        self.inner.lock().unwrap().acquire_with(prompt, policy, drafts, fork_parent, sink)
    }
    fn initial_positions(&self, prompt: Position) -> Position {
        self.inner.lock().unwrap().initial_positions(prompt)
    }
    fn beyond_slots(&self, prompt: &[TokenId], at: Position, drafts: bool) -> Option<Position> {
        self.inner.lock().unwrap().beyond_slots(prompt, at, drafts)
    }
    fn commit(&mut self, lease: &mut SlotLease, tokens: &[TokenId], upto: Position) {
        self.inner.lock().unwrap().commit(lease, tokens, upto)
    }
    fn prefill_pass_rows(&self, lease: &SlotLease, start: Position, max_rows: u32) -> u32 {
        self.inner.lock().unwrap().prefill_pass_rows(lease, start, max_rows)
    }
    fn wanted_checkpoints(&self, lease: &SlotLease, start: Position, len: u32) -> GridBitmap {
        self.inner.lock().unwrap().wanted_checkpoints(lease, start, len)
    }
    fn store_checkpoint(
        &mut self,
        lease: &mut SlotLease,
        at: Position,
        kind: CheckpointKind,
        ring_entry: u8,
        sink: &mut dyn Backend,
    ) -> Result<(), StateError> {
        self.inner.lock().unwrap().store_checkpoint(lease, at, kind, ring_entry, sink)
    }
    fn checkpoint_staging(&self) -> Dev {
        self.inner.lock().unwrap().checkpoint_staging()
    }
    fn absorb_checkpoints_at(&mut self, lease: &mut SlotLease, record: usize, positions: &[Position], sink: &mut dyn Backend) -> Result<(), StateError> {
        self.inner.lock().unwrap().absorb_checkpoints_at(lease, record, positions, sink)
    }
    fn release(&mut self, lease: SlotLease, outcome: Outcome) {
        self.inner.lock().unwrap().release(lease, outcome)
    }
    fn retain(&mut self, lease: &SlotLease, hint: &crate::state::CacheRetention) {
        self.inner.lock().unwrap().retain(lease, hint)
    }
    fn ensure_kv(&mut self, lease: &SlotLease, upto: Position, backend: &mut dyn Backend) -> Result<(), StateError> {
        #[cfg(test)]
        if let Some(on_ensure) = &self.on_ensure {
            on_ensure(lease.slot, upto);
        }
        self.inner.lock().unwrap().ensure_kv(lease, upto, backend)
    }
    fn release_with_backend(&mut self, lease: SlotLease, outcome: Outcome, backend: &mut dyn Backend) {
        self.inner.lock().unwrap().release_with_backend(lease, outcome, backend)
    }
    fn maintain(&mut self, backend: &mut dyn Backend) -> Option<Duration> {
        let mut pool = self.inner.lock().unwrap();
        match &self.idle {
            None => pool.maintain(backend),
            Some(work) => (work.lock().unwrap())(&mut *pool, backend),
        }
    }
    fn slot_view(&self, lease: &SlotLease) -> SpkSlotView {
        self.inner.lock().unwrap().slot_view(lease)
    }
    fn stats(&self) -> PoolStats {
        self.inner.lock().unwrap().stats()
    }
    fn history(&self, slot: SlotId) -> Vec<TokenId> {
        self.inner.lock().unwrap().history(slot)
    }
    fn drafted(&self, slot: SlotId) -> Position {
        self.inner.lock().unwrap().drafted(slot)
    }
    fn checkpoints(&self, slot: SlotId) -> Vec<(Position, CheckpointKind, Dev)> {
        self.inner.lock().unwrap().checkpoints(slot)
    }
}

/// Which page a position's rows lie in, for a [`PageTabledPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageOrder {
    /// Page `i` of a slot is page `i` of its arena: every row lies where it lies without a table.
    InOrder,
    /// The pages of a slot's arena in an order that this seed fixes, the same for every slot.
    Shuffled(u64),
}

impl PageOrder {
    /// The table of a slot of `pages` pages: entry `i` is the page of the arena that holds page `i`.
    pub fn table(self, pages: u32) -> Vec<u32> {
        let mut table: Vec<u32> = (0..pages).collect();
        if let PageOrder::Shuffled(seed) = self {
            // Fisher-Yates over SplitMix64: any seed gives a permutation, and the same one every time.
            let mut state = seed;
            let mut next = || {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let z = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            };
            for i in (1..table.len()).rev() {
                table.swap(i, (next() % (i as u64 + 1)) as usize);
            }
        }
        table
    }
}

/// A pool whose slots tell the kernels to find their rows through a page table (ADR-017, stage 1). The slots,
/// their arenas and everything the pool does are the inner pool's: only the slot record differs, by the one
/// table that all slots share. No engine is given this pool outside a test.
///
/// [`PageOrder::InOrder`] changes no address, so everything that works on the inner pool works on this one.
/// With [`PageOrder::Shuffled`] the kernels write a position's rows where the table says, and what reads or
/// copies rows by position on the host does not know: a fork, the RAM tier, the SSD cache, the shadow backend
/// and memory on demand are not for such a pool.
pub struct PageTabledPool {
    inner: Box<dyn StatePool>,
    table: Buf,
    entries: Vec<u32>,
}

impl PageTabledPool {
    /// `capacity_tokens` is the inner pool's: the table gets an entry for each of its pages.
    pub fn new(inner: Box<dyn StatePool>, capacity_tokens: u64, order: PageOrder, backend: &mut dyn Backend) -> Result<Self, BackendError> {
        let pages = u32::try_from(capacity_tokens.div_ceil(1 << SPK_KV_PAGE_SHIFT))
            .map_err(|_| BackendError::Invalid("a slot of more pages than a table names".into()))?;
        let entries = order.table(pages);
        let table = backend.alloc((entries.len().max(1) * 4) as u64, MemClass::Control)?;
        backend.write(table.dev, &entries.iter().flat_map(|e| e.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(PageTabledPool { inner, table, entries })
    }

    /// The table of every slot: entry `i` is the page of positions `[i << SPK_KV_PAGE_SHIFT, ..)`.
    pub fn table(&self) -> &[u32] {
        &self.entries
    }
}

impl StatePool for PageTabledPool {
    fn geometry(&self) -> &StateGeometry {
        self.inner.geometry()
    }
    fn picture(&mut self, id: TokenId, digest: &PictureDigest) {
        self.inner.picture(id, digest)
    }
    fn acquire_for(&mut self, prompt: &[TokenId], policy: CachePolicy, drafts: bool, sink: &mut dyn Backend) -> Result<SlotLease, StateError> {
        self.acquire_with(prompt, policy, drafts, false, sink)
    }

    fn acquire_with(
        &mut self,
        prompt: &[TokenId],
        policy: CachePolicy,
        drafts: bool,
        fork_parent: bool,
        sink: &mut dyn Backend,
    ) -> Result<SlotLease, StateError> {
        self.inner.acquire_with(prompt, policy, drafts, fork_parent, sink)
    }
    fn beyond_slots(&self, prompt: &[TokenId], at: Position, drafts: bool) -> Option<Position> {
        self.inner.beyond_slots(prompt, at, drafts)
    }
    fn commit(&mut self, lease: &mut SlotLease, tokens: &[TokenId], upto: Position) {
        self.inner.commit(lease, tokens, upto)
    }
    fn prefill_pass_rows(&self, lease: &SlotLease, start: Position, max_rows: u32) -> u32 {
        self.inner.prefill_pass_rows(lease, start, max_rows)
    }
    fn wanted_checkpoints(&self, lease: &SlotLease, start: Position, len: u32) -> GridBitmap {
        self.inner.wanted_checkpoints(lease, start, len)
    }
    fn store_checkpoint(
        &mut self,
        lease: &mut SlotLease,
        at: Position,
        kind: CheckpointKind,
        ring_entry: u8,
        sink: &mut dyn Backend,
    ) -> Result<(), StateError> {
        self.inner.store_checkpoint(lease, at, kind, ring_entry, sink)
    }
    fn checkpoint_staging(&self) -> Dev {
        self.inner.checkpoint_staging()
    }
    fn absorb_checkpoints_at(&mut self, lease: &mut SlotLease, record: usize, positions: &[Position], sink: &mut dyn Backend) -> Result<(), StateError> {
        self.inner.absorb_checkpoints_at(lease, record, positions, sink)
    }
    fn release(&mut self, lease: SlotLease, outcome: Outcome) {
        self.inner.release(lease, outcome)
    }
    fn retain(&mut self, lease: &SlotLease, hint: &crate::state::CacheRetention) {
        self.inner.retain(lease, hint)
    }
    fn ensure_kv(&mut self, lease: &SlotLease, upto: Position, backend: &mut dyn Backend) -> Result<(), StateError> {
        self.inner.ensure_kv(lease, upto, backend)
    }
    fn release_with_backend(&mut self, lease: SlotLease, outcome: Outcome, backend: &mut dyn Backend) {
        self.inner.release_with_backend(lease, outcome, backend)
    }
    fn maintain(&mut self, backend: &mut dyn Backend) -> Option<Duration> {
        self.inner.maintain(backend)
    }
    fn slot_view(&self, lease: &SlotLease) -> SpkSlotView {
        SpkSlotView { page_table: self.table.dev, ..self.inner.slot_view(lease) }
    }
    fn stats(&self) -> PoolStats {
        self.inner.stats()
    }
    fn history(&self, slot: SlotId) -> Vec<TokenId> {
        self.inner.history(slot)
    }
    fn drafted(&self, slot: SlotId) -> Position {
        self.inner.drafted(slot)
    }
    fn checkpoints(&self, slot: SlotId) -> Vec<(Position, CheckpointKind, Dev)> {
        self.inner.checkpoints(slot)
    }
}

/// The feeding end of a [`Generation`] that no engine runs: a test of a layer above seam S1 (the
/// HTTP server) scripts the events its consumer receives, and sees whether it cancelled.
pub struct ScriptedGeneration {
    pub events: tokio::sync::mpsc::Sender<Event>,
    cancel: Arc<AtomicBool>,
}

impl ScriptedGeneration {
    /// Whether the consumer cancelled the generation or dropped its handle.
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }
}

/// A generation and the end that feeds it, with room for `capacity` undelivered events.
pub fn scripted_generation(id: u64, capacity: usize) -> (Generation, ScriptedGeneration) {
    let (tx, rx) = tokio::sync::mpsc::channel(capacity);
    let cancel = Arc::new(AtomicBool::new(false));
    (Generation { id: RequestId(id), events: rx, cancel: cancel.clone() }, ScriptedGeneration { events: tx, cancel })
}

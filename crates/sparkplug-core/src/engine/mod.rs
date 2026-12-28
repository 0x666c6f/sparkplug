//! The engine: token prompt in, token events out (seam S1, ARCHITECTURE.md §3.1, §7).
//!
//! One OS thread owns the backend, the state pool and the bound architecture; the bounded FIFO
//! queue is its command channel. Up to `min(max_concurrency, slots)` requests are active at once,
//! each in its own slot. The engine works in rounds: at most one prefill pass, over one or more of the
//! prompts that are not read yet, and then one step for every stream, up to `step_batch` of them to a
//! step program — multi-slot continuous batching (ADR-003 revised). There is no lock around the
//! model.
mod admit;
pub mod batch;
mod constraint;
pub mod costs;
mod dictation;
mod draft;
mod fault;
mod fifo;
mod grow;
mod host;
pub mod k;
mod metrics;
mod picture_cache;
mod pictures;
mod prefill;
mod prefix;
pub mod request;
mod step;
#[cfg(test)]
mod toy;
pub mod window;
mod workers;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub use crate::constraint::Constraint;
pub use crate::sampled_drafts::DraftRule;
pub use batch::{drafts_for_batch, drafts_for_rows, DEFAULT_MAX_CONCURRENCY, DEFAULT_STEP_BATCH, MAX_CONCURRENCY, MAX_STEP_BATCH};
pub use costs::{CostLine, HostCosts, ShapeCosts, StepCosts, TimedStep};
pub use dictation::Dictation;
pub use draft::{HostDraftConfig, HostDrafter, HostDrafterFactory, Predicted, Proposal, MAX_PROPOSALS};
pub use k::KPolicy;
pub use metrics::{EngineStats, TransitionLog};
pub use picture_cache::DEFAULT_PICTURE_CACHE;
pub use pictures::DEFAULT_MAX_NEW_PICTURES;
pub use prefill::{DEFAULT_INTERLEAVED_PREFILL_ROWS, DEFAULT_PREFILL_CHUNK_ROWS};
pub use request::*;
pub use step::control_bytes;

use crate::arch::{ArchSpec, ModelArch, PrefillFp8};
use crate::backend::{Backend, SPK_FULL_K_ENTRIES};
use crate::cpu_affinity::{pin_current_thread, CpuSet};
use crate::error::{EngineError, Rejected};
use crate::ids::{ArchId, RecipeId, RequestId};
use crate::picture::PictureSpec;
use crate::profile::{ProfileError, ProfileEvidence, ProfileResolution, RuntimeProfile};
use crate::state::{KvPoolConfig, PoolStats, StatePool};
use crate::telemetry::{Ending, Mode, SpanKind, Telemetry, TelemetryConfig, SUBMITTED_CONSTRAINED, SUBMITTED_IGNORE_EOS, SUBMITTED_LOGPROBS, SUBMITTED_STREAM};
use crate::weights::{TensorDesc, WeightStore};
use fifo::{Fifo, Queued};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precapture {
    #[default]
    Default,
    All,
    None,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RouterConfig {
    pub min_k: u32,
    pub cum_mass: f32,
    pub unpruned_blocks: Vec<u16>,
    pub pruning: bool,
}

impl Default for RouterConfig {
    fn default() -> Self {
        RouterConfig { min_k: 6, cum_mass: 0.90, unpruned_blocks: vec![27], pruning: true }
    }
}

impl RouterConfig {
    /// Prunes more routes than the recipe's reference router (min_k 6, cum_mass 0.90).
    pub fn is_lossy(&self) -> bool {
        let r = RouterConfig::default();
        self.pruning && (self.min_k < r.min_k || self.cum_mass < r.cum_mass || self.cum_mass.is_nan())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadConfig {
    pub margin: f32,
    pub cap: u32,
    /// Check every N-th screened step against the full head. Zero disables auditing.
    pub audit_every: u32,
    pub screen: bool,
    /// The drafter reads its head through a Q2 screen too (lever L1), with the same margin and
    /// cap. Lossless: a draft is a proposal that verification accepts or rejects.
    pub draft_screen: bool,
}

impl Default for HeadConfig {
    fn default() -> Self {
        HeadConfig { margin: 10.0, cap: 512, audit_every: 128, screen: true, draft_screen: true }
    }
}

impl HeadConfig {
    /// Screens with a tighter margin or a smaller candidate cap than the exactness argument of
    /// ARCHITECTURE.md §9.3 assumes.
    pub fn is_lossy(&self) -> bool {
        let r = HeadConfig::default();
        self.screen && (self.margin < r.margin || self.cap < r.cap)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CacheConfig {
    pub slots: u32,
    pub checkpoint_budget: u64,
    pub anchor_interval: u32,
    pub turn_keep: u32,
    pub fork_threshold: f32,
}

impl Default for CacheConfig {
    fn default() -> Self {
        CacheConfig { slots: 8, checkpoint_budget: 4 << 30, anchor_interval: 4096, turn_keep: 8, fork_threshold: 0.5 }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineConfig {
    pub max_context: u32,
    /// The K of a request that does not name one, or the most the engine picks for it (`k_policy`).
    pub default_k: u8,
    /// Requests active at once (`--max-concurrency`, 1 ..= 16, default 8), bounded by the slots.
    pub max_concurrency: u32,
    /// The most decoding slots one step program advances (`--step-batch`, default 16): 1 ..= 16,
    /// bounded by what the backend takes (`DeviceCaps::step_entries`) and the architecture's program
    /// (`ModelArch::max_step_entries`). 1 runs a program per slot. Greedy drafting preserves seeded tokens. See `draft_rule`.
    pub step_batch: u32,
    /// Who picks the K of a request that does not name one: the engine, program by program, or nobody.
    /// Greedy drafting preserves seeded tokens. See `draft_rule`.
    pub k_policy: KPolicy,
    /// Where nobody picks it: the most slots of a step program that makes `default_k` (or the request's
    /// K) drafts for each; a larger one makes one (`--mtp-full-batch`, 0 ..= 16). Greedy drafting preserves
    /// seeded tokens. See `draft_rule`.
    pub full_k_batch: u32,
    /// Windows of drafts the host writes.
    pub host_drafts: HostDraftConfig,
    /// How MTP drafts are made and verified (`--draft-rule`; greedy). `Residual` changes which tokens a
    /// seed gives at a temperature above 0, not their distribution; it applies to the requests K14
    /// samples from the screens' candidates without a constraint, in an engine without a host drafter.
    pub draft_rule: DraftRule,
    /// Requests that may wait while every slot is in use; `submit` refuses the next.
    pub queue_capacity: usize,
    /// Retry the head of the shared KV queue when prefill makes another whole page reusable.
    /// Off by default. Every participating lease must already cover its full answer.
    pub retry_shared_pages: bool,
    /// Grow a shared KV slot only when the stream can accept its next step. Off by default (`--kv-grow-ready-only`).
    pub kv_grow_ready_only: bool,
    /// Rows per prefill pass, 1 ..= 8,192.
    pub max_prefill_rows: u32,
    /// Rows read between two tokens of the streams, 1 ..= 8,192 and never more than
    /// `max_prefill_rows`, shared by all segments of the pass.
    pub interleaved_prefill_rows: u32,
    /// Rows of a prefill pass that is cut between the blocks of the trunk while anything decodes, 0 (off) ..= 8,192
    /// and never more than `max_prefill_rows` (`--layered-prefill-rows`). The streams have a step after each part, and
    /// there are as many parts as there would be passes of `interleaved_prefill_rows`. So the streams wait no longer at
    /// a time, and what a pass costs whatever its length is paid once for all of them. Without effect up to
    /// `interleaved_prefill_rows`, while an image encoder has or owes a picture, and for a program that cannot be cut
    /// ([`BoundArch::prefill_parts`](crate::arch::BoundArch::prefill_parts)). The tokens are the same either way.
    pub layered_prefill_rows: u32,
    /// K07 through a ring (`--expert-ring`; off): a prefill pass keeps the hidden activations of a few
    /// chunks of routes instead of those of every route, in 19 MB of scratch that stay in the device's
    /// L2 instead of 640 MiB that do not (`Backend::expert_ring`). The tokens are the same either way.
    pub expert_ring: bool,
    /// K04 on the FP8 tensor core for the dense matrices of these classes (`--prefill-fp8`; none). **Lossy**,
    /// unlike every other switch here: a prefill pass rounds the activations of those
    /// matrices to E4M3, so the tokens can differ, a row prefilled is not the row decoded (I8), and the
    /// configuration carries the `lossy` tag ([`PrefillFp8`]). 25 to 101 MB of scratch for 8,192 rows.
    pub prefill_fp8: PrefillFp8,
    pub precapture: Precapture,
    pub router: RouterConfig,
    pub head: HeadConfig,
    pub cache: CacheConfig,
    pub telemetry: TelemetryConfig,
    /// The runtime profile asked for (`--profile`, ADR-011); `auto` follows the artifact.
    pub runtime_profile: RuntimeProfile,
    /// MXFP4-S2 (`--packed-scales`; off): the scales of MXFP4 experts are packed in device memory
    /// when the engine starts (`BoundArch::pack_scales`). Without effect unless the weights are in
    /// device memory. The tokens are the same either way.
    pub packed_scales: bool,
    /// W2 of MXFP4 experts by column (on unless `--no-w2-columns`): reordered in device memory when the
    /// engine starts (`BoundArch::store_w2_columns`), so that K08 leaves out what a zero of W1's output
    /// multiplies. Without effect unless the trunk's experts are MXFP4 and the weights in device memory.
    /// The tokens are the same either way.
    pub w2_columns: bool,
    /// Dual stream (ADR-013 §3; on unless `--no-dual-stream`): a step's MoE blocks run their
    /// routed experts beside the mixer, on the backend's second stream. The tokens are the same
    /// either way.
    pub dual_stream: bool,
    /// The CPUs the engine thread runs on (`--cpu-affinity`). `None` leaves it those of the thread that
    /// opens the engine. The tokens are the same either way.
    pub engine_cpus: Option<CpuSet>,
    /// Bytes of host memory for the rows of pictures that the image encoder has read, for the next prompt with one of
    /// them (`--vision-cache-budget`). 0 keeps none, and an engine without an encoder has none. The tokens are the same
    /// either way.
    pub picture_cache: u64,
    /// Protect cached pictures needed before the next use of the one just encoded, and those other requests still
    /// need (`--vision-cache-next-use`). Off by default.
    pub picture_cache_next_use: bool,
    /// Count marked prompt image tokens for an active repetition penalty.
    pub picture_repetition: bool,
    /// Maximum distinct picture cache misses after restoring the prompt prefix (`--vision-max-new-pictures`).
    /// A request above the limit ends with [`EngineError::TooManyPictures`]. Later evictions or repeated encodings
    /// do not count toward this check.
    pub max_new_pictures: u32,
    /// The drafter's passes after the first reuse its selection instead of running their indexer
    /// (`--mtp-reuse-selection`, off). The drafts may differ, the tokens do not.
    pub reuse_draft_selection: bool,
}

impl EngineConfig {
    /// Whether numbers measured under this configuration carry the `lossy` mode tag.
    pub fn is_lossy(&self) -> bool {
        self.router.is_lossy() || self.head.is_lossy() || !self.prefill_fp8.is_empty()
    }
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            max_context: 131_072,
            default_k: 2,
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
            step_batch: DEFAULT_STEP_BATCH,
            k_policy: KPolicy::default(),
            full_k_batch: SPK_FULL_K_ENTRIES,
            host_drafts: HostDraftConfig::default(),
            draft_rule: DraftRule::Greedy,
            queue_capacity: 8,
            retry_shared_pages: false,
            kv_grow_ready_only: false,
            max_prefill_rows: DEFAULT_PREFILL_CHUNK_ROWS,
            interleaved_prefill_rows: DEFAULT_INTERLEAVED_PREFILL_ROWS,
            layered_prefill_rows: 0,
            expert_ring: false,
            prefill_fp8: PrefillFp8::NONE,
            precapture: Precapture::Default,
            router: RouterConfig::default(),
            head: HeadConfig::default(),
            cache: CacheConfig::default(),
            telemetry: TelemetryConfig::default(),
            runtime_profile: RuntimeProfile::Auto,
            packed_scales: false,
            w2_columns: true,
            dual_stream: true,
            engine_cpus: None,
            picture_cache: DEFAULT_PICTURE_CACHE,
            picture_cache_next_use: false,
            picture_repetition: false,
            max_new_pictures: DEFAULT_MAX_NEW_PICTURES,
            reuse_draft_selection: false,
        }
    }
}

/// Resolves a requested runtime profile against an artifact's tensor table and refuses settings
/// the resolved profile would have to ignore (ADR-011). `Engine::open` applies it; a caller may
/// apply it earlier, to fail before anything is allocated.
pub fn resolve_runtime_profile(requested: RuntimeProfile, router: &RouterConfig, tensors: &[TensorDesc]) -> Result<ProfileResolution, ProfileError> {
    let resolution = requested.resolve(ProfileEvidence::from_tensors(tensors))?;
    if !resolution.resolved.routes_experts() && *router != RouterConfig::default() {
        return Err(ProfileError::RouterSettingsWithoutRouter);
    }
    Ok(resolution)
}

/// Limit per conversation with a private KV arena. Also the fallback for a hybrid without a declared length.
pub const MAX_ARENA_CONTEXT: u32 = 524_288;
/// The native limit of NemoChonk-Nano, available with a shared pool of KV pages.
pub const MAX_PAGED_CONTEXT: u32 = 1_048_576;

/// The longest conversation the storage permits, before the model and the requested limit. A nonzero
/// pool is rounded up to whole pages, and one conversation can fill all of them.
pub fn context_limit(kv_pool: u64) -> u32 {
    if kv_pool == 0 {
        return MAX_ARENA_CONTEXT;
    }
    let positions = kv_pool.min(MAX_PAGED_CONTEXT as u64);
    (KvPoolConfig::of(positions).pages() * KvPoolConfig::PAGE) as u32
}

fn context(cfg: &EngineConfig, spec: &ArchSpec, held: &PoolStats) -> u32 {
    cfg.max_context.min(spec.max_context).min(context_limit(held.pages.total as u64 * KvPoolConfig::PAGE))
}

/// The four adapters an engine is wired from.
pub struct EngineParts {
    pub arch: Arc<dyn ModelArch>,
    pub weights: Arc<dyn WeightStore>,
    pub backend: Box<dyn Backend>,
    pub pool: Box<dyn StatePool>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub name: String,
    pub arch: ArchId,
    pub recipe: RecipeId,
    pub vocab_size: u32,
    pub max_context: u32,
    pub bos: u32,
    pub eos: u32,
    pub backend: String,
    /// The largest K a step runs with: the architecture's, within the rows the backend computes
    /// exactly ([`Backend::max_window_rows`]), or 0 when the artifact has no drafter or the
    /// backend's kernels do not run its program.
    pub max_k: u8,
    /// The most drafts of a window the host writes, a host drafter's or forced ones: 0 on a backend whose
    /// kernels cannot verify drafts.
    pub max_host_k: u8,
    /// The engine picks the K of a request that does not name one, program by program
    /// ([`KPolicy::Priced`]). Otherwise that is `EngineConfig::default_k`, as far as `max_k` goes.
    pub auto_k: bool,
    /// The runtime profile this engine runs, what was asked for and what the artifact showed (ADR-011).
    pub runtime_profile: ProfileResolution,
    /// The pictures a prompt may have ([`GenerateRequest::pictures`]); `None` without an image encoder.
    pub pictures: Option<PictureSpec>,
}

impl ModelInfo {
    /// The K a request runs at when it asks for `k`.
    pub fn effective_k(&self, k: u8) -> u8 {
        k.min(self.max_k)
    }
}

/// Engine lifecycle (ARCHITECTURE.md §7.1). `Failed` is terminal: a device error, a panic on the engine
/// thread or numeric faults that keep coming end the engine, and only a new process brings it back. A
/// single numeric fault ends the request it is in (§9.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Health {
    Starting,
    Ready,
    Busy,
    Draining,
    Stopped,
    Failed,
}

impl Health {
    fn code(self) -> u8 {
        self as u8
    }
    fn from_code(c: u8) -> Health {
        [Health::Starting, Health::Ready, Health::Busy, Health::Draining, Health::Stopped, Health::Failed][c as usize]
    }
}

/// Locks `m` even if a thread panicked while it held the lock: what the engine shares behind one —
/// counters, the transition log, the queue — is whole between any two statements, and `/healthz` and
/// `/metrics` have to answer after a panic too.
fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) struct Shared {
    pub fifo: Fifo,
    health: AtomicU8,
    /// What moved the engine to `Failed`: set before the health says so, once.
    fault: OnceLock<EngineError>,
    /// Notified when it does ([`Engine::failed`]).
    failure: tokio::sync::Notify,
    /// Notified with every request that ends in a numeric fault ([`Engine::numeric_faults`]).
    numeric: tokio::sync::Notify,
    pub stats: Mutex<EngineStats>,
    pub log: Mutex<TransitionLog>,
    pub next_id: AtomicU64,
    /// Set by `shutdown`: the deadline after which the active request is cancelled.
    pub deadline: Mutex<Option<Instant>>,
    pub stopping: AtomicBool,
    pub tel: Arc<Telemetry>,
    /// The mode of a request that has not run a step.
    pub unrun: Mode,
    /// What came of [`Shared::pin`].
    pinned: OnceLock<std::io::Result<()>>,
}

impl Shared {
    fn new(slots: usize, queue_capacity: usize, tel: Telemetry, lossy: bool) -> Shared {
        Shared {
            fifo: Fifo::new(slots, queue_capacity),
            health: AtomicU8::new(Health::Starting.code()),
            fault: OnceLock::new(),
            failure: tokio::sync::Notify::new(),
            numeric: tokio::sync::Notify::new(),
            stats: Mutex::new(EngineStats::default()),
            log: Mutex::new(TransitionLog::default()),
            next_id: AtomicU64::new(1),
            deadline: Mutex::new(None),
            stopping: AtomicBool::new(false),
            tel: Arc::new(tel),
            unrun: Mode::of(0, lossy),
            pinned: OnceLock::new(),
        }
    }
    /// Gives the calling thread, which is the engine's, the CPUs meant for it, if there are any.
    fn pin(&self, cpus: Option<&CpuSet>) {
        if let Some(cpus) = cpus {
            let _ = self.pinned.set(pin_current_thread(cpus));
        }
    }
    pub fn health(&self) -> Health {
        Health::from_code(self.health.load(Ordering::SeqCst))
    }
    /// Moves the lifecycle on, from any state but `Failed`, which nothing replaces.
    pub fn set_health(&self, h: Health) {
        let mut now = self.health();
        while now != Health::Failed {
            match self.health.compare_exchange(now.code(), h.code(), Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return,
                Err(other) => now = Health::from_code(other),
            }
        }
    }
    /// `from` → `to` if the engine is still in `from`: a drain or a failure that began meanwhile stands.
    pub fn turn(&self, from: Health, to: Health) {
        let _ = self.health.compare_exchange(from.code(), to.code(), Ordering::SeqCst, Ordering::SeqCst);
    }
    /// The engine has failed, by `e` or by the fault before it: it takes nothing from here on, and
    /// the requests still waiting fail with it. The active ones are the engine thread's to fail.
    pub fn fail(&self, e: &EngineError) {
        let _ = self.fault.set(e.clone());
        self.set_health(Health::Failed);
        for q in self.fifo.close() {
            step::fail_unrun(self, q, e.clone());
        }
        self.failure.notify_waiters();
    }
    async fn failed(&self) -> EngineError {
        loop {
            // Registered before the look, so a failure between the two still wakes this.
            let woken = self.failure.notified();
            if let Some(e) = self.fault.get() {
                return e.clone();
            }
            woken.await;
        }
    }
    /// A request ends in a numeric fault. To be called before it hears of that: who looks because of it finds it counted.
    pub fn count_numeric_fault(&self) {
        self.stat(|s| s.numeric_faults += 1);
        self.numeric.notify_waiters();
    }
    async fn numeric_faults(&self, seen: u64) -> u64 {
        loop {
            // As in `failed`: a fault between the look and the wait is not missed.
            let woken = self.numeric.notified();
            let now = locked(&self.stats).numeric_faults;
            if now > seen {
                return now;
            }
            woken.await;
        }
    }
    pub fn transition(&self, id: RequestId, s: RequestState) {
        locked(&self.log).push(id, s);
    }
    pub fn stat(&self, f: impl FnOnce(&mut EngineStats)) {
        f(&mut locked(&self.stats));
    }
    /// The last span of a request, before its record and before its client hears of the end. `held`:
    /// completion tokens, cached tokens, KV bytes.
    pub fn finished(&self, q: &Queued, mode: Mode, slot: u32, ending: Ending, held: [u64; 3]) {
        let [tokens, cached, kv_bytes] = held;
        self.tel.span(SpanKind::Finished, mode, q.id.0, slot, q.enqueued, q.enqueued.elapsed(), [ending as u64, tokens, cached, kv_bytes]);
    }
}

/// Events a stream holds for a client that is slow to read. A stream that is full takes no steps
/// until its client has read on; the others go on.
const EVENTS: usize = 4_096;

/// For a deadline further away than the clock goes, `Duration::MAX` say: thirty years.
const NO_HURRY: Duration = Duration::from_secs(30 * 365 * 24 * 60 * 60);

pub struct Engine {
    shared: Arc<Shared>,
    info: ModelInfo,
    cfg: EngineConfig,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Engine {
    /// Wires the engine from its adapters and starts the engine thread. Returns once the
    /// architecture is bound and the engine is `Ready`, or with the start-up error.
    pub fn open(cfg: EngineConfig, parts: EngineParts) -> Result<Engine, EngineError> {
        Self::open_with_drafter(cfg, parts, None)
    }

    /// [`Engine::open`] with a host drafter: `drafter` builds one [`HostDrafter`] for every request that
    /// can be active, at start-up, and the engine lends one to each it admits. Its drafts fill windows of
    /// up to [`ModelInfo::max_host_k`] drafts, as many as pay; the tokens emitted are those of K = 0.
    pub fn open_with_drafter(cfg: EngineConfig, parts: EngineParts, drafter: Option<HostDrafterFactory>) -> Result<Engine, EngineError> {
        let held = parts.pool.stats();
        let limit = if held.pages.total == 0 { MAX_ARENA_CONTEXT } else { MAX_PAGED_CONTEXT };
        if cfg.max_context < 64 || cfg.max_context > limit || cfg.max_context % 64 != 0 {
            return Err(EngineError::Config(format!("max_context must be a multiple of 64 in [64, {limit}]")));
        }
        let pass = 1..=DEFAULT_PREFILL_CHUNK_ROWS;
        if cfg.queue_capacity == 0 || !pass.contains(&cfg.max_prefill_rows) || !pass.contains(&cfg.interleaved_prefill_rows) {
            return Err(EngineError::Config("queue_capacity ≥ 1, max_prefill_rows and interleaved_prefill_rows in 1..=8192".into()));
        }
        if cfg.layered_prefill_rows > *pass.end() {
            return Err(EngineError::Config("layered_prefill_rows must be in 0..=8192".into()));
        }
        if cfg.max_concurrency == 0 || cfg.max_concurrency > MAX_CONCURRENCY {
            return Err(EngineError::Config(format!("max_concurrency must be in 1..={MAX_CONCURRENCY}")));
        }
        if cfg.step_batch == 0 || cfg.step_batch > MAX_STEP_BATCH {
            return Err(EngineError::Config(format!("step_batch must be in 1..={MAX_STEP_BATCH}")));
        }
        cfg.host_drafts.validate().map_err(EngineError::Config)?;
        if parts.weights.arch_id() != parts.arch.id() {
            return Err(EngineError::Config(format!("artifact is for {}, architecture is {}", parts.weights.arch_id().name(), parts.arch.id().name())));
        }
        let runtime_profile = resolve_runtime_profile(cfg.runtime_profile, &cfg.router, parts.weights.tensors())?;
        let spec = parts.arch.spec().clone();
        let (max_k, max_host_k) = draft::window_ks(&spec, parts.backend.as_ref(), cfg.host_drafts.max_k);
        let info = ModelInfo {
            name: spec.name.to_string(),
            arch: parts.arch.id(),
            recipe: parts.weights.recipe(),
            vocab_size: spec.vocab_size,
            max_context: context(&cfg, &spec, &held),
            bos: spec.bos,
            eos: spec.eos,
            backend: parts.backend.caps().name.clone(),
            max_k,
            max_host_k,
            auto_k: cfg.k_policy != KPolicy::Fixed && cfg.default_k.min(max_k) > 0,
            runtime_profile,
            pictures: parts.backend.pictures(),
        };
        let slots = cfg.max_concurrency.min(held.slots).max(1) as usize;
        let tel = Telemetry::new(cfg.telemetry).with_runtime_profile(runtime_profile);
        let shared = Arc::new(Shared::new(slots, cfg.queue_capacity, tel, cfg.is_lossy()));
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let sh = shared.clone();
        let c = cfg.clone();
        let thread = std::thread::Builder::new()
            .name("sparkplug-engine".into())
            .spawn(move || {
                // First of all: it begins with the CPUs of the thread that opens the engine, and in a server
                // those are for everybody else.
                sh.pin(c.engine_cpus.as_ref());
                step::engine_thread(c, parts, runtime_profile.resolved, drafter, sh, ready_tx)
            })
            .map_err(|e| EngineError::Config(format!("cannot spawn the engine thread: {e}")))?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Engine { shared, info, cfg, thread: Mutex::new(Some(thread)) }),
            Ok(Err(e)) => {
                let _ = thread.join();
                Err(e)
            }
            Err(_) => {
                let _ = thread.join();
                Err(EngineError::Stopped)
            }
        }
    }

    /// Enqueues a request; fails immediately if the queue is full or the engine is not accepting.
    pub fn submit(&self, req: GenerateRequest) -> Result<Generation, Rejected> {
        match self.health() {
            Health::Ready | Health::Busy => {}
            _ => return Err(Rejected::NotAccepting),
        }
        if req.prompt.is_empty() {
            return Err(Rejected::Invalid("empty prompt".into()));
        }
        if req.max_new_tokens == 0 {
            return Err(Rejected::Invalid("max_new_tokens must be at least 1".into()));
        }
        // A predicted token is a draft, which goes through the embedding as the prompt's do.
        if let Some(&bad) = req.prompt.iter().chain(&req.prediction).find(|&&t| t >= self.info.vocab_size) {
            return Err(Rejected::Invalid(format!("token id {bad} outside the vocabulary")));
        }
        if !req.pictures.is_empty() {
            let Some(spec) = &self.info.pictures else { return Err(Rejected::Invalid("this engine has no image encoder".into())) };
            spec.check(&req.prompt, &req.pictures).map_err(Rejected::Invalid)?;
        }
        req.sampling.validate().map_err(Rejected::Invalid)?;
        // Behind a text that is dictated anything may come, an end token as well, so no token has to end the answer.
        if req.constraint.as_ref().is_some_and(|c| c.has_an_end()) && req.ignore_eos && req.dictated == 0 {
            return Err(Rejected::Invalid("a text under a constraint ends with a stop token: `ignore_eos` does not go with it".into()));
        }
        if req.prompt.len() as u64 + 1 > self.info.max_context as u64 {
            return Err(Rejected::TooLong { prompt: req.prompt.len(), max_context: self.info.max_context });
        }
        let id = RequestId(self.shared.next_id.fetch_add(1, Ordering::SeqCst));
        let (tx, rx) = tokio::sync::mpsc::channel(EVENTS);
        let cancel = Arc::new(AtomicBool::new(false));
        let q = Queued { id, req, tx, cancel: cancel.clone(), enqueued: Instant::now() };
        self.shared.stat(|s| s.submitted += 1);
        let accepted = |q: &Queued| {
            // Before the engine can see the request, so that this comes before all of its spans.
            if let Some(caller) = q.req.trace {
                self.shared.tel.trace_parent(q.id.0, caller);
            }
            self.note_submitted(q);
            self.shared.transition(q.id, RequestState::Queued);
        };
        match self.shared.fifo.push(q, accepted) {
            Ok(cancelled) => {
                for c in cancelled {
                    step::finish_unrun(&self.shared, c, FinishReason::Cancelled);
                }
                Ok(Generation { id, events: rx, cancel })
            }
            Err(e) => {
                let (r, q) = *e;
                self.note_submitted(&q);
                self.shared.finished(&q, self.shared.unrun, 0, Ending::Rejected, [0; 3]);
                if r == Rejected::QueueFull {
                    self.shared.stat(|s| s.rejected_queue_full += 1);
                }
                Err(r)
            }
        }
    }

    /// The first span of a request: before the engine can see it, so that it comes before all others.
    fn note_submitted(&self, q: &Queued) {
        let (tel, r) = (&self.shared.tel, &q.req);
        if !tel.enabled() {
            return;
        }
        let flags = [
            (r.stream, SUBMITTED_STREAM),
            (r.constraint.is_some(), SUBMITTED_CONSTRAINED),
            (r.logprobs.is_some(), SUBMITTED_LOGPROBS),
            (r.ignore_eos, SUBMITTED_IGNORE_EOS),
        ];
        let flags = flags.iter().filter(|(set, _)| *set).map(|(_, bit)| bit).sum();
        let k = self.info.effective_k(r.k.unwrap_or(self.cfg.default_k));
        let args = [r.prompt.len() as u64, r.max_new_tokens as u64, k as u64, flags];
        tel.span(SpanKind::Submitted, self.shared.unrun, q.id.0, 0, q.enqueued, Duration::ZERO, args);
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    /// Whether the engine thread runs on [`EngineConfig::engine_cpus`], or why the system would not have
    /// it there: then it runs where it would without them. `None` if it was given none.
    pub fn pinned(&self) -> Option<&std::io::Result<()>> {
        self.shared.pinned.get()
    }

    pub fn health(&self) -> Health {
        self.shared.health()
    }

    /// Resolves with the fault once the engine has failed, at once if it already has. `Failed` is
    /// terminal: a server that waits here ends its process, and whoever supervises it starts a new
    /// one (API_AND_CLI.md §1.3).
    pub async fn failed(&self) -> EngineError {
        self.shared.failed().await
    }

    /// Resolves with [`EngineStats::numeric_faults`] once that is more than `seen`: a request has ended because its
    /// logits were not numbers, and the engine goes on. Whoever can tell whether the device still computes the right
    /// tokens has reason to look now (ARCHITECTURE.md §9.4).
    pub async fn numeric_faults(&self, seen: u64) -> u64 {
        self.shared.numeric_faults(seen).await
    }

    /// The engine's telemetry (default on): histograms, counters, the span ring.
    pub fn telemetry(&self) -> &Arc<Telemetry> {
        &self.shared.tel
    }

    pub fn stats(&self) -> EngineStats {
        // The queue first: a request that was active and no longer is, is in the counters.
        let (queued, active) = self.shared.fifo.depth();
        EngineStats { queued: queued as u32, active: active as u32, ..locked(&self.shared.stats).clone() }
    }

    /// Whether request `id` still waits in the queue, or has left it and waits for pages of the pool that the slots share
    /// (ADR-017), its own turn or that of one before it. Once [`Engine::stats`] counts it as active it does not:
    /// its transitions say so only a moment later, and are forgotten after a while.
    pub fn is_queued(&self, id: RequestId) -> bool {
        self.shared.fifo.holds(id)
    }

    /// The state transitions recorded for a request.
    pub fn request_log(&self, id: RequestId) -> Vec<RequestState> {
        locked(&self.shared.log).of(id)
    }

    /// Stops admitting, lets the active requests finish until `deadline`, then cancels them; queued
    /// requests are cancelled. Returns once the engine thread has stopped, with the fault if the
    /// engine had failed or failed on the way.
    pub fn shutdown(self, deadline: Duration) -> Result<(), EngineError> {
        self.stop(deadline)
    }

    /// [`Engine::shutdown`] for an engine that is shared (`Arc<Engine>` under a server): stops
    /// admitting at once, lets the active requests finish until `deadline`, cancels what is left
    /// and returns once the engine thread has stopped. Draining a stopped engine does nothing.
    pub fn drain(&self, deadline: Duration) -> Result<(), EngineError> {
        if self.health() == Health::Stopped {
            return Ok(());
        }
        self.stop(deadline)
    }

    fn stop(&self, deadline: Duration) -> Result<(), EngineError> {
        self.shared.set_health(Health::Draining);
        let now = Instant::now();
        *locked(&self.shared.deadline) = Some(now.checked_add(deadline).unwrap_or(now + NO_HURRY));
        self.shared.stopping.store(true, Ordering::SeqCst);
        for q in self.shared.fifo.close() {
            step::finish_unrun(&self.shared, q, FinishReason::Cancelled);
        }
        if let Some(t) = locked(&self.thread).take() {
            // A thread that ended in a panic has failed the engine itself.
            let _ = t.join();
        }
        if let Some(e) = self.shared.fault.get() {
            return Err(e.clone());
        }
        self.shared.set_health(Health::Stopped);
        Ok(())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.stop(Duration::ZERO);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::PanicSite;

    #[test]
    fn default_head_screen_is_audited() {
        let head = EngineConfig::default().head;
        assert!(head.screen);
        assert_eq!(head.audit_every, 128);
    }

    #[test]
    fn defaults_are_lossless_multi_slot_with_telemetry_on() {
        let c = EngineConfig::default();
        assert_eq!((c.max_concurrency, c.max_prefill_rows, c.interleaved_prefill_rows, c.layered_prefill_rows), (8, 8_192, 1_024, 0));
        assert!(!c.retry_shared_pages && !c.kv_grow_ready_only && !c.picture_cache_next_use && !c.reuse_draft_selection);
        assert!(!c.picture_repetition);
        assert!(c.telemetry.enabled);
        assert!(!c.is_lossy());
    }

    #[test]
    fn approximations_beyond_the_recipe_are_lossy() {
        let mut c = EngineConfig::default();
        c.router.cum_mass = 0.8;
        assert!(c.is_lossy());
        c.router.pruning = false;
        assert!(!c.is_lossy(), "no pruning at all is exact");
        let mut c = EngineConfig::default();
        c.head.margin = 4.0;
        assert!(c.is_lossy());
        c.head.screen = false;
        assert!(!c.is_lossy(), "the full head is exact");
        let mut c = EngineConfig::default();
        c.router.min_k = 8;
        c.router.cum_mass = 0.95;
        assert!(!c.is_lossy(), "keeping more routes than the recipe is not lossy");
        // No mass is less than it is, so the router keeps `min_k` routes (K05).
        c.router.cum_mass = f32::NAN;
        assert!(c.is_lossy(), "not a number");
    }

    fn shared() -> Arc<Shared> {
        Arc::new(Shared::new(1, 2, Telemetry::new(TelemetryConfig::default()), false))
    }

    fn fault(m: &str) -> EngineError {
        EngineError::Device(m.into())
    }

    #[test]
    fn failed_is_terminal_and_the_first_fault_stands() {
        let sh = shared();
        assert_eq!(sh.health(), Health::Starting);
        sh.set_health(Health::Ready);
        sh.turn(Health::Busy, Health::Ready);
        sh.turn(Health::Ready, Health::Busy);
        assert_eq!(sh.health(), Health::Busy);
        // A drain that began meanwhile is not undone by the engine going on with its work.
        sh.set_health(Health::Draining);
        sh.turn(Health::Ready, Health::Busy);
        sh.turn(Health::Busy, Health::Ready);
        assert_eq!(sh.health(), Health::Draining);
        sh.fail(&fault("the first"));
        sh.fail(&fault("the second"));
        for h in [Health::Ready, Health::Busy, Health::Draining, Health::Stopped] {
            sh.set_health(h);
            sh.turn(h, Health::Ready);
        }
        assert_eq!((sh.health(), sh.fault.get()), (Health::Failed, Some(&fault("the first"))));
    }

    #[test]
    fn an_engine_thread_that_ends_unasked_has_failed_and_one_that_was_stopped_has_not() {
        let end = |sh: &Arc<Shared>| {
            let ended = step::Ended(sh.clone());
            std::thread::spawn(move || drop(ended)).join().unwrap();
        };
        let sh = shared();
        sh.set_health(Health::Busy);
        end(&sh);
        assert_eq!(sh.health(), Health::Failed, "nobody asked it to end");
        assert!(matches!(sh.fifo.try_pop(), Some(fifo::Next::Stop)), "and it takes no more requests");
        let sh = shared();
        sh.set_health(Health::Draining);
        sh.stopping.store(true, Ordering::SeqCst);
        end(&sh);
        assert_eq!((sh.health(), sh.fault.get()), (Health::Draining, None));
        // Stopping, it may still panic: in the teardown of a device, say.
        let ended = step::Ended(sh.clone());
        let panicked = std::thread::spawn(move || {
            let _ended = ended;
            panic!("injected");
        });
        assert!(panicked.join().is_err());
        assert_eq!((sh.health(), sh.tel.panics(PanicSite::Engine)), (Health::Failed, 1));
    }

    #[test]
    fn a_panic_under_a_lock_leaves_the_counters_and_the_queue_usable() {
        let sh = shared();
        let held = sh.clone();
        let panicked = std::thread::spawn(move || {
            let (_stats, _log, _deadline) = (held.stats.lock().unwrap(), held.log.lock().unwrap(), held.deadline.lock().unwrap());
            panic!("injected");
        });
        assert!(panicked.join().is_err());
        assert!(sh.stats.is_poisoned() && sh.log.is_poisoned() && sh.deadline.is_poisoned());
        sh.stat(|s| s.failed += 1);
        sh.transition(RequestId(7), RequestState::Queued);
        assert_eq!((locked(&sh.stats).failed, locked(&sh.log).of(RequestId(7)).len(), *locked(&sh.deadline)), (1, 1, None));
    }

    /// `--cpu-affinity`: whoever opens the engine may have left it a mask that is not for it.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_cpu_affinity_of_the_engine_thread_is_its_own() {
        use crate::cpu_affinity::allowed;
        let ours = allowed().unwrap();
        let of = |cpu: u32| cpu.to_string().parse::<CpuSet>().unwrap();
        let (opener, engine) = (of(ours.iter().next().unwrap()), of(ours.iter().last().unwrap()));
        // What the thread has when it begins, and what it is left with.
        let run = |cpus: Option<CpuSet>| {
            let (sh, opener) = (shared(), opener.clone());
            let opened = std::thread::spawn(move || {
                pin_current_thread(&opener).unwrap();
                let theirs = sh.clone();
                let had_and_has = move || (allowed().unwrap(), (theirs.pin(cpus.as_ref()), allowed().unwrap()).1);
                (std::thread::spawn(had_and_has).join().unwrap(), sh)
            });
            let ((had, has), sh) = opened.join().unwrap();
            (had, has, sh.pinned.get().map(|r| r.as_ref().map_err(|e| e.kind()).copied()))
        };
        assert_eq!(EngineConfig::default().engine_cpus, None);
        assert_eq!(run(None), (opener.clone(), opener.clone(), None));
        assert_eq!(run(Some(engine.clone())), (opener.clone(), engine, Some(Ok(()))));
        assert_eq!(run(Some(of(1023))), (opener.clone(), opener.clone(), Some(Err(std::io::ErrorKind::InvalidInput))), "it runs all the same");
    }

    #[test]
    fn a_failure_wakes_whoever_waits_for_it_and_answers_whoever_asks_later() {
        let sh = shared();
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        rt.block_on(async {
            let early = sh.clone();
            let early = tokio::spawn(async move { early.failed().await });
            // The waiter runs up to its wait; the failure comes from another thread, as the engine's does.
            tokio::task::yield_now().await;
            assert!(!early.is_finished());
            let engine = sh.clone();
            std::thread::spawn(move || engine.fail(&fault("injected"))).join().unwrap();
            let within = Duration::from_secs(10);
            assert_eq!(tokio::time::timeout(within, early).await.expect("the waiter was not woken").unwrap(), fault("injected"));
            assert_eq!(tokio::time::timeout(within, sh.failed()).await, Ok(fault("injected")));
        });
    }

    /// Unlike a failure it happens again: whoever has seen so many waits for the next one.
    #[test]
    fn a_numeric_fault_wakes_whoever_has_not_seen_it() {
        let sh = shared();
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        rt.block_on(async {
            let within = Duration::from_secs(10);
            for seen in 0..3 {
                let early = sh.clone();
                let early = tokio::spawn(async move { early.numeric_faults(seen).await });
                tokio::task::yield_now().await;
                assert!(!early.is_finished(), "nothing has happened since fault {seen}");
                let engine = sh.clone();
                std::thread::spawn(move || engine.count_numeric_fault()).join().unwrap();
                assert_eq!(tokio::time::timeout(within, early).await.expect("the waiter was not woken").unwrap(), seen + 1);
            }
            // Whoever was busy hears of all of them at once, and of the engine's health nothing.
            assert_eq!(tokio::time::timeout(within, sh.numeric_faults(0)).await, Ok(3));
            let stats = locked(&sh.stats).clone();
            assert_eq!((stats.numeric_faults, stats.failed, sh.health()), (3, 0, Health::Starting));
        });
    }

    #[test]
    fn the_runtime_profile_defaults_to_auto_and_follows_the_tensor_table() {
        use crate::profile::{test_tensor as tensor, ResolvedProfile};
        use crate::weights::TensorRole;
        let c = EngineConfig::default();
        assert_eq!(c.runtime_profile, RuntimeProfile::Auto);
        let routed = [tensor(TensorRole::MlpW1, 0), tensor(TensorRole::MoeGate, 1), tensor(TensorRole::MoeExperts, 1)];
        let dense = [tensor(TensorRole::MlpW1, 0), tensor(TensorRole::MlpW1, 1)];
        let r = resolve_runtime_profile(c.runtime_profile, &c.router, &routed).unwrap();
        assert_eq!((r.resolved, r.evidence.routed_blocks, r.evidence.dense_blocks), (ResolvedProfile::Moe, 1, 1));
        let r = resolve_runtime_profile(c.runtime_profile, &c.router, &dense).unwrap();
        assert_eq!((r.resolved, r.evidence.routed_blocks, r.evidence.dense_blocks), (ResolvedProfile::Dense, 0, 2));
        assert_eq!(
            resolve_runtime_profile(RuntimeProfile::Dense, &c.router, &routed),
            Err(ProfileError::DenseWithRoutedExperts { routed_blocks: 1 }),
            "the dense profile has no kernel for a routed block"
        );
        let control = resolve_runtime_profile(RuntimeProfile::Moe, &c.router, &dense).unwrap();
        assert!(control.resolved.routes_experts() && control.overrides_inference(), "an explicit moe on a dense artifact is a control arm");
    }

    #[test]
    fn router_settings_are_refused_where_no_router_runs() {
        use crate::profile::test_tensor as tensor;
        use crate::weights::TensorRole;
        let dense = [tensor(TensorRole::MlpW1, 0)];
        let routed = [tensor(TensorRole::MoeGate, 0), tensor(TensorRole::MoeExperts, 0)];
        let tuned = RouterConfig { min_k: 4, ..Default::default() };
        for requested in [RuntimeProfile::Auto, RuntimeProfile::Dense] {
            assert_eq!(resolve_runtime_profile(requested, &tuned, &dense), Err(ProfileError::RouterSettingsWithoutRouter), "{requested:?}");
            assert_eq!(
                resolve_runtime_profile(requested, &RouterConfig { pruning: false, ..Default::default() }, &dense),
                Err(ProfileError::RouterSettingsWithoutRouter)
            );
        }
        // Where a router runs — or is asked to idle as a control arm — its settings are the caller's.
        assert!(resolve_runtime_profile(RuntimeProfile::Auto, &tuned, &routed).is_ok());
        assert!(resolve_runtime_profile(RuntimeProfile::Moe, &tuned, &dense).is_ok());
        let e: EngineError = ProfileError::RouterSettingsWithoutRouter.into();
        assert!(matches!(e, EngineError::Config(m) if m.contains("no router")), "a profile error is a configuration error");
    }
}

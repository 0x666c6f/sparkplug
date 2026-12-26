//! Opening an artifact into a running engine: the cold-start path shared by `serve`, `run` and
//! `bench` (WEIGHT_FORMAT.md §7.4, §7.5). The artifact is prepared — checked, mapped, its
//! tokenizer table built — on a helper thread while this thread creates the backend, and every
//! stage is timed into a [`Startup`] timeline.
use std::io::{ErrorKind, Read};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use sparkplug_core::arch::StateGeometry;
use sparkplug_core::backend::Backend;
use sparkplug_core::engine::{resolve_runtime_profile, Engine, EngineConfig, EngineParts, Event, HeadConfig, RouterConfig};
use sparkplug_core::ids::ArchId;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::state::KvPoolConfig;
use sparkplug_core::{EngineError, HostStatePool, Limits, ModelArch, PoolConfig, ProfileResolution, RetentionLimits, RuntimeProfile, WeightStore};
use sparkplug_format::reader::{LoadReport, MlockPolicy, MmapStore, OpenOptions, ResidencyPolicy};
use sparkplug_format::Tekken;
use sparkplug_ssd_cache::SsdMonitor;

use crate::cli::{BackendChoice, EngineArgs, Mlock, Residency};
use crate::cpu_affinity;
use crate::fail::{Fail, Result, DEVICE_UNSUPPORTED, INVALID_ARTIFACT, IO, UNCLASSIFIED};
use crate::files;
use crate::memory::{self, Plan};
use crate::startup::{self, Startup};
use crate::wire::{self, drafter::KPolicyArg};

/// The parity report of `--backend shadow` (CUDA builds).
#[cfg(feature = "cuda")]
pub type ParityHandle = sparkplug_cuda::shadow::ParityHandle;
#[cfg(not(feature = "cuda"))]
pub type ParityHandle = ();

/// The per-family launch times of a profiling backend (CUDA builds).
#[cfg(feature = "cuda")]
pub type ProfileHandle = sparkplug_cuda::ProfileHandle;
#[cfg(not(feature = "cuda"))]
pub type ProfileHandle = ();

/// Pool and queue sizes (the `serve` flags; `run` uses one slot), and what else differs per command.
#[derive(Debug, Clone)]
pub struct PoolArgs {
    pub slots: u32,
    /// `--kv-pool`: the positions of the KV pool that the slots share; 0 where each has memory of its own.
    pub kv_pool: u64,
    pub checkpoint_budget: u64,
    pub turn_keep: u32,
    /// `--anchor-interval`, `--fork-threshold` (ARCHITECTURE.md §8).
    pub anchor_interval: u32,
    pub fork_threshold: f32,
    /// What is granted of the hints of requests about keeping their state (`--cache-retention-max`).
    pub retention: RetentionLimits,
    pub queue_capacity: usize,
    pub kv_grow_ready_only: bool,
    pub max_prefill_rows: u32,
    pub interleaved_prefill_rows: u32,
    pub layered_prefill_rows: u32,
    pub max_concurrency: u32,
    /// Who picks K unless `--k-policy` says.
    pub k_policy: KPolicyArg,
    /// Per-launch timing (`bench --suite kernels`): one stream sync per launch.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub profile: bool,
    /// `serve --verify-payload`.
    pub verify_payload: bool,
}

impl PoolArgs {
    /// One slot, one request at a time, the default cache policy, and the K it is given: `run` and the
    /// in-process single-stream suites.
    pub fn single() -> PoolArgs {
        PoolArgs {
            slots: 1,
            kv_pool: 0,
            checkpoint_budget: 256 << 20,
            turn_keep: 8,
            anchor_interval: 4096,
            fork_threshold: 0.5,
            retention: RetentionLimits::default(),
            queue_capacity: 1,
            kv_grow_ready_only: false,
            max_prefill_rows: 8192,
            interleaved_prefill_rows: sparkplug_core::engine::DEFAULT_INTERLEAVED_PREFILL_ROWS,
            layered_prefill_rows: 0,
            max_concurrency: 1,
            k_policy: KPolicyArg::Fixed,
            profile: false,
            verify_payload: false,
        }
    }
}

pub struct Loaded {
    pub engine: Arc<Engine>,
    pub tokenizer: Tekken,
    pub uuid_hex: String,
    pub residency: &'static str,
    pub recorder: Option<sparkplug_core::telemetry::FlightRecorder>,
    /// Stage times of the weight load.
    pub load: LoadReport,
    /// Seconds from the timeline's origin — process start, for the first engine of a process — to
    /// ready (to a ready engine until [`Loaded::ready`] is called).
    pub ready_s: f64,
    /// The start-up timeline, closed by [`Loaded::ready`].
    pub startup: Startup,
    /// Why this residency tier.
    pub tier_reason: &'static str,
    /// Where the bytes are: one line for the start-up log.
    pub memory_plan: String,
    /// `(architecture, recipe)` names of the artifact.
    pub artifact_kind: (&'static str, String),
    /// State bytes the plan reserves: the KV arena, the rings, the checkpoint budget and the RAM tier.
    pub state_plan_bytes: u64,
    /// What the state of a token takes in a slot.
    pub geometry: StateGeometry,
    /// What the start has taken of the machine's memory, or requests will.
    pub plan: Plan,
    /// What the engine sizes its scratch memory by.
    pub limits: Limits,
    /// The SSD prefix cache of `--ssd-cache`, which outlives the process.
    pub ssd: Option<SsdMonitor>,
    /// Where this engine's own records begin in it.
    pub ssd_since: Option<u64>,
    /// Where this load's timeline starts ([`startup::origin`]).
    origin: Instant,
    store: Arc<MmapStore>,
    /// The parity report of `--backend shadow`.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub parity: Option<ParityHandle>,
    /// Launch times of `bench --suite kernels`.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub profile: Option<ProfileHandle>,
}

/// What the engine says next of a request that has not ended. An engine that is gone says nothing and closes the
/// channel: that is a failure of its own, and never the end of an answer.
pub fn next_event(said: Option<Event>) -> Event {
    said.unwrap_or(Event::Failed(EngineError::Stopped))
}

/// Refuses the file of `--trace-out` before the model is opened: the recorder empties whatever is there. `read` are the
/// files that the command reads, each with what to call it; `None` is one that nobody named.
pub fn check_trace<'a>(e: &'a EngineArgs, read: impl IntoIterator<Item = (&'a str, Option<&'a Path>)>) -> Result<()> {
    let Some(trace) = &e.trace_out else { return Ok(()) };
    let read = read.into_iter().chain([("--step-costs", e.drafts.step_costs_file())]);
    files::output(trace, read.filter_map(|(name, path)| Some((name, path?))))
}

/// Reads only the 256-byte header: which architecture and recipe the file declares.
pub(crate) fn peek_arch(path: &Path) -> Result<ArchId> {
    let unread = |e: std::io::Error| match e.kind() {
        ErrorKind::UnexpectedEof => Fail::new(INVALID_ARTIFACT, format!("{}: shorter than a .splug header", path.display())),
        // It opens like a file, and only reading it fails.
        ErrorKind::IsADirectory => Fail::new(INVALID_ARTIFACT, format!("{}: a folder, and not an artifact", path.display())),
        _ => Fail::new(IO, format!("{}: {e}", path.display())),
    };
    let mut b = [0u8; 256];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut b)).map_err(unread)?;
    let h = sparkplug_format::header::FileHeader::decode(&b)?;
    Ok(ArchId(h.arch_id))
}

/// [`peek_arch`], for an architecture that this build has a program for.
pub fn declared_arch(path: &Path) -> Result<ArchId> {
    let arch_id = peek_arch(path)?;
    if !(arch_id == ArchId::NEMOCHONK_NANO || arch_id.is_dense() || arch_id.is_qwen4() || arch_id.is_test_fixture()) {
        return Err(Fail::new(INVALID_ARTIFACT, format!("{}: unknown architecture id {:#x}", path.display(), arch_id.0)));
    }
    Ok(arch_id)
}

/// The artifact as a helper thread leaves it: steps 1–4 of the load, then the tokenizer table,
/// which needs only the mapping.
struct Prepared {
    store: MmapStore,
    load: LoadReport,
    tokenizer: Tekken,
    tokenizer_s: f64,
}

fn prepare(path: &Path, opts: &OpenOptions) -> Result<Prepared> {
    let (store, load) = MmapStore::prepare(path, opts)?;
    let t = Instant::now();
    let tokenizer = Tekken::from_store(&store)?;
    Ok(Prepared { store, load, tokenizer, tokenizer_s: t.elapsed().as_secs_f64() })
}

/// Creates the backend on this thread while a helper prepares the artifact: device creation
/// (0.29 s on the GB10) and the artifact's checks, mapping and tokenizer table need nothing of
/// each other. Returns the seconds the backend took. A backend that cannot be created is
/// reported before a bad artifact, as when the two ran one after the other (`serial`).
fn beside<B>(path: &Path, opts: &OpenOptions, serial: bool, make: impl FnOnce() -> Result<B>) -> Result<(B, Prepared, f64)> {
    let timed = |make: Box<dyn FnOnce() -> Result<B> + '_>| {
        let t = Instant::now();
        let backend = make();
        (backend, t.elapsed().as_secs_f64())
    };
    if serial {
        let (backend, context_s) = timed(Box::new(make));
        return Ok((backend?, prepare(path, opts)?, context_s));
    }
    std::thread::scope(|sc| {
        let helper = std::thread::Builder::new().name("sparkplug-prepare".into()).spawn_scoped(sc, || prepare(path, opts));
        let (backend, context_s) = timed(Box::new(make));
        let prepared = match helper {
            Ok(h) => h.join().unwrap_or_else(|_| Err(Fail::new(UNCLASSIFIED, "preparing the artifact panicked"))),
            Err(_) => prepare(path, opts),
        };
        Ok((backend?, prepared?, context_s))
    })
}

/// The backend an artifact opens on, with the weight store loaded for it.
struct Opened {
    backend: Box<dyn Backend>,
    store: MmapStore,
    load: LoadReport,
    tokenizer: Tekken,
    tokenizer_s: f64,
    context_s: f64,
    tier_reason: &'static str,
    parity: Option<ParityHandle>,
    profile: Option<ProfileHandle>,
}

/// `--residency` as the loader names it.
pub fn residency_policy(e: &EngineArgs) -> ResidencyPolicy {
    match e.residency {
        Residency::Auto => ResidencyPolicy::Auto,
        other => ResidencyPolicy::from_name(other.name()).unwrap_or(ResidencyPolicy::Auto),
    }
}

/// The kernels of an architecture's program that exist on the reference backend only.
pub fn host_only_kernels(arch_id: ArchId) -> Option<&'static str> {
    match arch_id {
        id if id.is_dense() => Some("the dense GQA kernels (K15, K16)"),
        id if id.is_qwen4() => Some("Qwen4 MoE's kernels (K17, K18)"),
        _ => None,
    }
}

/// The backend that `--backend` means for an artifact of this architecture: never `auto`, which runs a
/// program on the reference backend if only that one has its kernels.
pub fn choose_backend(e: &EngineArgs, arch_id: ArchId) -> BackendChoice {
    match e.backend {
        BackendChoice::Auto if arch_id.is_test_fixture() || host_only_kernels(arch_id).is_some() => BackendChoice::Reference,
        BackendChoice::Auto => BackendChoice::Cuda,
        other => other,
    }
}

/// Why this architecture cannot run on that backend, known before a device is opened.
pub fn no_kernels_for(choice: BackendChoice, arch_id: ArchId) -> Option<String> {
    let kernels = host_only_kernels(arch_id).filter(|_| choice != BackendChoice::Reference)?;
    Some(format!("{} needs {kernels}, which have no CUDA build yet: use --backend reference (or auto)", arch_id.name()))
}

/// The router as the flags set it.
fn router_config(e: &EngineArgs) -> RouterConfig {
    RouterConfig { min_k: e.router_min_k, cum_mass: e.router_cum_mass, unpruned_blocks: e.router_unpruned_blocks.clone(), pruning: !e.no_router_pruning }
}

/// The architecture of an artifact with the router as the flags set it, the runtime profile it runs
/// under, and the tokens a slot holds, bounded by the model and the KV storage, on
/// the 64-token grid.
pub fn architecture(store: &MmapStore, e: &EngineArgs, kv_pool: u64) -> Result<(Arc<dyn ModelArch>, RouterConfig, RuntimeProfile, u32)> {
    let router = router_config(e);
    // The runtime profile (ADR-011) is settled here, from the tensor table alone: a profile this
    // artifact cannot run under is a usage error before the architecture is bound and before the
    // state pool or the engine exist. `Engine::open` resolves it again from the same inputs and
    // is the authority.
    let runtime_profile = RuntimeProfile::from(e.runtime_profile);
    resolve_runtime_profile(runtime_profile, &router, store.tensors()).map_err(|err| Fail::usage(format!("--profile {}: {err}", e.runtime_profile.name())))?;
    let arch = sparkplug_models::model_with_window(store, &router, e.drafts.window(e.mtp_k)?)?;
    let max_context = e.max_context.min(arch.spec().max_context).min(sparkplug_core::engine::context_limit(kv_pool));
    Ok((arch, router, runtime_profile, max_context - max_context % 64))
}

/// Says so if the runtime profile was named by the flags and is not the one the artifact was made for.
pub fn warn_of_forced(profile: &ProfileResolution) {
    if profile.overrides_inference() {
        tracing::warn!(
            "--profile {}: this artifact holds no routed experts (auto resolves to {}); the router path runs idle — a control arm, not a serving configuration",
            profile.requested.name(),
            profile.evidence.inferred().name()
        );
    }
}

/// What a start takes of the machine's memory. `architecture` is built for it once more, because a program
/// is bound to its weights where they are, and here they have no place yet: that costs a millisecond.
fn plan_for(store: &MmapStore, backend: &dyn Backend, e: &EngineArgs, p: &PoolArgs) -> Result<(Plan, Limits, StateGeometry)> {
    let (arch, router, profile, max_context) = architecture(store, e, p.kv_pool)?;
    wire::cache::kv_pool(p.kv_pool, e, arch.as_ref())?;
    if max_context != e.max_context || max_context > sparkplug_core::engine::MAX_ARENA_CONTEXT {
        let pages = KvPoolConfig::of(p.kv_pool).pages();
        let model = arch.spec().max_context;
        let requested = e.max_context;
        let pool = pages * KvPoolConfig::PAGE;
        if max_context < requested {
            tracing::warn!("--max-context {requested} reduced to {max_context} (model limit {model}, {pool} pooled positions, 64-token grid)");
        } else {
            tracing::info!("--max-context {requested} (model limit {model}, {pool} pooled positions)");
        }
    }
    let profile = resolve_runtime_profile(profile, &router, store.tensors()).map_err(|err| Fail::usage(err.to_string()))?.resolved;
    let step = memory::step_size(arch.as_ref(), profile, backend.caps().step_entries, backend.max_program_rows());
    // What the backend says, not the flag: a device without such memory allocates the state whole.
    let demand = backend.demand_memory_stats();
    let on_demand = if demand.enabled { memory::on_demand_bytes(&arch.state_geometry(), p.slots, max_context, demand.chunk_bytes) } else { 0 };
    let plan =
        Plan { comes_with_use: backend.caps().is_reference, on_demand, ..Plan::new(store, arch.as_ref(), step, backend.expert_ring(), e, p, max_context) };
    Ok((plan, memory::limits(arch.as_ref(), step, e, p, max_context), arch.state_geometry()))
}

/// Makes the backend and places the weights on it. `checked` runs between the two, when the artifact
/// is known to be good and its bytes are not on the device yet: what it starts on another thread has
/// as long as the weights take. It returns what the start will allocate beside the weights.
fn backend_for(path: &Path, arch_id: ArchId, e: &EngineArgs, p: &PoolArgs, checked: &mut dyn FnMut(&MmapStore, &dyn Backend) -> Result<u64>) -> Result<Opened> {
    let policy = residency_policy(e);
    let mlock = match e.mlock {
        Mlock::Auto => MlockPolicy::Auto,
        Mlock::On => MlockPolicy::On,
        Mlock::Off => MlockPolicy::Off,
    };
    // `FilePmdMapped` is read after ready ([`Loaded::pmd_mapped_bytes`]), not on the way there.
    let opts = OpenOptions { residency: policy, mlock, verify_payload: p.verify_payload, measure_pmd: false, ..OpenOptions::default() };
    let choice = choose_backend(e, arch_id);
    if let Some(why) = no_kernels_for(choice, arch_id) {
        return Err(Fail::new(DEVICE_UNSUPPORTED, format!("{}: {why}", path.display())));
    }
    let no_device =
        |err: sparkplug_core::error::BackendError| Fail::new(DEVICE_UNSUPPORTED, format!("{}: the CUDA backend is not available: {err}", path.display()));
    match choice {
        BackendChoice::Reference | BackendChoice::Auto => {
            match arch_id {
                id if id.is_test_fixture() => {}
                ArchId::DENSE_GQA => {
                    tracing::warn!("the reference backend is a CPU FP32 oracle: a dense GQA model of billions of parameters runs at seconds per token on it")
                }
                ArchId::QWEN4_MOE => tracing::warn!("the reference backend is a CPU FP32 oracle: Qwen4 MoE runs at seconds per token on it"),
                _ => tracing::warn!("the reference backend is a CPU FP32 oracle: NemoChonk-Nano runs at seconds per token on it"),
            }
            // A device tier asked of the CPU oracle is refused (exit code 4) before the file is read.
            if !policy.is_host() {
                return Err(policy.needs_device().into());
            }
            if e.on_demand_kv {
                tracing::warn!("--on-demand-kv: the reference backend has its state in host memory, whose pages come when they are written to");
            }
            let (mut backend, prep, context_s) = beside(path, &opts, e.serial_start, || Ok(ReferenceBackend::new()))?;
            e.vision.check(&prep.store, &prep.tokenizer)?;
            let beside = checked(&prep.store, &backend)?;
            let (store, load) = prep.store.place_on(room_for(opts, beside), &mut backend, prep.load)?;
            e.vision.open_reference(&store, &mut backend)?;
            Ok(Opened {
                backend: Box::new(backend),
                store,
                load,
                tokenizer: prep.tokenizer,
                tokenizer_s: prep.tokenizer_s,
                context_s,
                tier_reason: "the reference backend reads the mapping",
                parity: None,
                profile: None,
            })
        }
        #[cfg(not(feature = "cuda"))]
        BackendChoice::Cuda => Err(match sparkplug_cuda::CudaBackend::new() {
            Err(err) => no_device(err),
            Ok(_) => Fail::new(DEVICE_UNSUPPORTED, "this build has no CUDA backend (build with --features cuda)"),
        }),
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => {
            let on_demand = e.on_demand_kv;
            let (mut backend, prep, context_s) =
                beside(path, &opts, e.serial_start, || Ok(sparkplug_cuda::CudaBackend::new().map_err(no_device)?.with_on_demand_kv(on_demand)))?;
            if let Some(why) = backend.on_demand_kv_refused() {
                tracing::warn!("--on-demand-kv: this device gives no memory on demand ({why}), so the state is allocated whole");
            }
            e.vision.check(&prep.store, &prep.tokenizer)?;
            let beside = checked(&prep.store, &backend)?;
            let (store, load) = prep.store.place_on(room_for(opts, beside), &mut backend, prep.load)?;
            e.vision.open_on(&store, |cfg, max_patches, read| backend.open_pictures(cfg, max_patches, read))?;
            let handle = p.profile.then(|| backend.profile());
            let tier_reason = if policy == ResidencyPolicy::Auto { "auto: device memory streams fastest on this device" } else { "requested" };
            Ok(Opened {
                backend: Box::new(backend),
                store,
                load,
                tokenizer: prep.tokenizer,
                tokenizer_s: prep.tokenizer_s,
                context_s,
                tier_reason,
                parity: None,
                profile: handle,
            })
        }
        #[cfg(feature = "cuda")]
        BackendChoice::Shadow => {
            // The reference reads what the device reads: the mapping itself, registered.
            if !matches!(policy, ResidencyPolicy::Auto | ResidencyPolicy::Registered) {
                return Err(Fail::new(crate::fail::USAGE, "--backend shadow needs --residency registered (both backends read the same memory)"));
            }
            // Parity runs keep the memory as M1 measured it: no lock unless asked for.
            let opts = OpenOptions { residency: ResidencyPolicy::Registered, mlock: if mlock == MlockPolicy::On { mlock } else { MlockPolicy::Off }, ..opts };
            if e.vision.vision {
                return Err(Fail::new(DEVICE_UNSUPPORTED, "--vision: --backend shadow has no image encoder"));
            }
            if e.on_demand_kv {
                tracing::warn!("--on-demand-kv: the shadow's state is pinned host memory that both backends read, and that is allocated whole");
            }
            let (made, prep, context_s) = beside(path, &opts, e.serial_start, || sparkplug_cuda::shadow::ShadowBackend::new().map_err(no_device))?;
            let (mut backend, handle) = made;
            let beside = checked(&prep.store, &backend)?;
            let (store, load) = prep.store.place_on(room_for(opts, beside), &mut backend, prep.load)?;
            Ok(Opened {
                backend: Box::new(backend),
                store,
                load,
                tokenizer: prep.tokenizer,
                tokenizer_s: prep.tokenizer_s,
                context_s,
                tier_reason: "both backends of the shadow read the same memory",
                parity: Some(handle),
                profile: None,
            })
        }
        #[cfg(not(feature = "cuda"))]
        BackendChoice::Shadow => Err(Fail::new(DEVICE_UNSUPPORTED, "--backend shadow needs a build with --features cuda")),
    }
}

/// The loader's options, with room for what a start allocates after the weights: `beside` bytes, and what the driver,
/// the kernels and the program itself take.
fn room_for(opts: OpenOptions, beside: u64) -> OpenOptions {
    OpenOptions { beside: opts.beside.max(beside.saturating_add(4 << 30)), ..opts }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// The Q2 screens as the flags set them. `--no-head-screen` is the full-head side of an A/B, so it
/// takes the screen off the draft head as well; `--no-draft-screen` takes it off that one alone, and
/// `full_lm_head`, which is no flag, off the LM head alone.
fn head_config(e: &EngineArgs) -> HeadConfig {
    HeadConfig {
        screen: !(e.no_head_screen || e.full_lm_head),
        draft_screen: !(e.no_head_screen || e.no_draft_screen),
        audit_every: e.head_audit,
        ..HeadConfig::default()
    }
}

/// Opens the artifact into a ready engine. `fits` is asked before any of what that takes of the machine's memory is
/// taken, and ends it if the machine does not have it. The timeline stays open: the caller closes it with
/// [`Loaded::ready`] once whatever it does before serving (a warm-up, the HTTP bind) is done.
pub fn open(path: &Path, e: &EngineArgs, p: &PoolArgs, fits: &mut dyn FnMut(&Plan) -> Result<()>) -> Result<Loaded> {
    open_with(path, e, p, fits, &mut |backend, _| Ok(backend))
}

/// What stands between an engine and its backend: it is given the backend with the weights placed on it, and the
/// engine runs on what it returns.
pub type Wrap<'a> = dyn FnMut(Box<dyn Backend>, &MmapStore) -> Result<Box<dyn Backend>> + 'a;

/// [`open`] with something between the engine and its backend, which sees every launch (`export-taps`).
pub fn open_with(path: &Path, e: &EngineArgs, p: &PoolArgs, fits: &mut dyn FnMut(&Plan) -> Result<()>, wrap: &mut Wrap<'_>) -> Result<Loaded> {
    let origin = startup::origin();
    // First of all: every thread made from here on begins with the CPUs of this one.
    let engine_cpus = cpu_affinity::apply(&e.cpu_affinity);
    let args_s = origin.elapsed().as_secs_f64();
    let arch_id = declared_arch(path)?;
    let router = router_config(e);
    let (mut plan, mut ssd) = (None, None);
    let mut checked = |store: &MmapStore, backend: &dyn Backend| {
        let (needed, limits, geometry) = plan_for(store, backend, e, p)?;
        fits(&needed)?;
        let beside = needed.committed().saturating_sub(needed.weights);
        if let Some((_, why)) = wire::cache::short_ram_tier(&geometry, e.ram_tier) {
            return Err(Fail::usage(why));
        }
        plan = Some((needed, limits));
        ssd = wire::cache::open_ssd(e, store, backend.caps(), &router, geometry)?;
        tracing::debug!("placing weights");
        Ok(beside)
    };
    let Opened { backend, store, load, tokenizer, tokenizer_s, context_s, tier_reason, parity, profile } = backend_for(path, arch_id, e, p, &mut checked)?;
    let mut backend = wrap(backend, &store)?;
    let (plan, limits) = plan.expect("every backend is made with a look at the artifact");
    let mut st = Startup::default();
    // §7.5 budgets process start and argument parsing with the header, footer and index checks.
    st.add("verify", args_s + load.verify_s);
    st.add("context", context_s);
    st.add("map", load.map_s - load.verify_s + load.populate_s);
    st.add("register", load.register_s + load.alloc_s + load.copy_s + load.check_s + load.prefault_s + load.mlock_s);
    st.add("tokenizer", tokenizer_s);
    st.verify_payload_s = load.verify_payload_s;
    let store = Arc::new(store);
    tracing::info!(
        stage = "weights",
        elapsed_s = startup::since_process_start(),
        residency = load.residency,
        verify_s = load.verify_s,
        populate_s = load.populate_s,
        register_s = load.register_s,
        alloc_s = load.alloc_s,
        copy_s = load.copy_s,
        check_s = load.check_s,
        "artifact loaded"
    );
    let t = Instant::now();
    let (arch, router, runtime_profile, max_context) = architecture(&store, e, p.kv_pool)?;
    let bind_s = t.elapsed().as_secs_f64();
    let pool_cfg = PoolConfig { slots: p.slots, capacity_tokens: max_context as u64, checkpoint_budget: p.checkpoint_budget, turn_keep: p.turn_keep };
    let geometry = arch.state_geometry();
    let t = Instant::now();
    let slots = match wire::cache::kv_pool(p.kv_pool, e, arch.as_ref())? {
        Some(shared) => HostStatePool::shared(geometry, pool_cfg, shared, backend.as_mut())?,
        None => HostStatePool::new(geometry, pool_cfg, backend.as_mut())?,
    };
    let slots = slots.with_policy(p.anchor_interval, p.fork_threshold).with_retention(p.retention);
    let (pool, caches) = wire::cache::pool(slots, e, ssd, backend.as_mut())?;
    st.add("state", t.elapsed().as_secs_f64());
    let ps = pool.stats();
    tracing::info!(stage = "state", elapsed_s = startup::since_process_start(), "state pool allocated");
    let art = store.artifact();
    let payload = art.payload_span();
    let from_page_cache = if load.device_bytes + load.pinned_bytes == 0 { payload } else { load.zero_copy_bytes };
    let memory_plan = format!(
        "weights {:.3} GiB ({:.3} device, {:.3} pinned, {:.3} read from the page cache{}) · state {} slots {} tokens: {:.3} GiB of KV reserved{}, {:.3} GiB of rings · checkpoints up to {:.3} GiB{}{}{}{}",
        gib(payload),
        gib(load.device_bytes),
        gib(load.pinned_bytes),
        gib(from_page_cache),
        if load.mlocked_bytes > 0 { format!(", {:.3} locked", gib(load.mlocked_bytes)) } else { String::new() },
        p.slots,
        if p.kv_pool > 0 { format!("of up to {max_context} in one pool of {}", ps.pages.total as u64 * KvPoolConfig::PAGE) } else { format!("× {max_context}") },
        gib(ps.kv_bytes_reserved),
        if plan.on_demand > 0 { format!(" and {:.3} GiB of it committed (on demand)", gib(ps.kv_bytes_committed)) } else { String::new() },
        gib(ps.ring_bytes),
        gib(p.checkpoint_budget),
        if e.ram_tier > 0 { format!(" · RAM tier {:.3} GiB", gib(e.ram_tier)) } else { String::new() },
        if plan.ssd_cache > 0 { format!(" · buffers of the SSD cache {:.3} GiB", gib(plan.ssd_cache)) } else { String::new() },
        if plan.vision > 0 { format!(" · image encoder {:.3} GiB", gib(plan.vision)) } else { String::new() },
        if plan.on_demand > 0 { format!(" · in all {}", plan.sizes()) } else { String::new() },
    );
    let artifact_kind = (art.arch().name(), art.recipe().name().to_string());
    let state_plan_bytes = ps.kv_bytes_reserved + ps.ring_bytes + p.checkpoint_budget + e.ram_tier;
    let mut cfg = EngineConfig {
        max_context,
        kv_grow_ready_only: p.kv_grow_ready_only,
        queue_capacity: p.queue_capacity,
        max_prefill_rows: p.max_prefill_rows,
        interleaved_prefill_rows: p.interleaved_prefill_rows,
        layered_prefill_rows: p.layered_prefill_rows,
        max_concurrency: p.max_concurrency,
        default_k: e.mtp_k,
        router,
        runtime_profile,
        ..Default::default()
    };
    cfg.head = head_config(e);
    cfg.packed_scales = e.packed_scales;
    cfg.w2_columns = !e.no_w2_columns;
    cfg.dual_stream = !e.no_dual_stream;
    cfg.reuse_draft_selection = e.mtp_reuse_selection;
    cfg.step_batch = e.step_batch;
    cfg.full_k_batch = e.mtp_full_batch;
    cfg.expert_ring = e.expert_ring;
    cfg.prefill_fp8 = e.prefill_fp8;
    cfg.picture_cache = e.vision.vision_cache_budget;
    cfg.picture_cache_next_use = e.vision.vision_cache_next_use;
    cfg.picture_repetition = e.vision.vision_repetition_penalty;
    cfg.max_new_pictures = e.vision.vision_max_new_pictures;
    if !e.prefill_fp8.is_empty() {
        tracing::warn!(
            "--prefill-fp8 {}: prefill passes round the activations of these matrices to E4M3. The run is lossy: its tokens can differ from a run without the flag",
            e.prefill_fp8
        );
    }
    e.drafts.configure(&mut cfg, p.k_policy);
    cfg.precapture = match e.precapture {
        crate::cli::PrecaptureArg::Default => sparkplug_core::engine::Precapture::Default,
        crate::cli::PrecaptureArg::All => sparkplug_core::engine::Precapture::All,
        crate::cli::PrecaptureArg::None => sparkplug_core::engine::Precapture::None,
    };
    cfg.telemetry.enabled = !e.no_telemetry;
    cfg.engine_cpus = engine_cpus;
    let uuid_hex = sparkplug_format::checksum::hex(&art.header.uuid);
    let t = Instant::now();
    let engine = Engine::open_with_drafter(cfg, EngineParts { arch, weights: store.clone(), backend, pool }, e.drafts.factory()?)?;
    warn_of_forced(&engine.info().runtime_profile);
    if let Some(Err(refused)) = engine.pinned() {
        tracing::warn!("--cpu-affinity {}: the system refuses the engine thread its CPUs ({refused}), so it runs on those of all others", e.cpu_affinity);
    }
    let ssd = caches.ssd();
    caches.publish(engine.telemetry());
    plan.publish(engine.telemetry());
    let k = engine.info().effective_k(e.mtp_k);
    if k != e.mtp_k {
        tracing::info!("--mtp-k {}: this artifact and backend run K = {k}", e.mtp_k);
    }
    if e.packed_scales {
        let s = engine.stats().packed_scales;
        tracing::info!(
            tensors = s.tensors,
            packed = s.packed,
            experts = s.experts,
            w1_far_rows = s.w1_far,
            w2_far_rows = s.w2_far,
            most_w1_far_rows = s.most_w1_far,
            "expert scales packed"
        );
    }
    let s = engine.stats().w2_columns;
    if s.tensors > 0 {
        tracing::info!(
            tensors = s.tensors,
            stored = s.stored,
            experts = s.experts,
            far_rows = s.far_rows,
            crowded_tiles = s.crowded,
            "W2 of the experts stored by column"
        );
    }
    // Binding and engine startup. Step graphs are captured on first use after startup.
    st.add("graph", bind_s + t.elapsed().as_secs_f64());
    let ready_s = origin.elapsed().as_secs_f64();
    let engine = Arc::new(engine);
    let recorder = match &e.trace_out {
        Some(path) => Some(
            sparkplug_core::telemetry::FlightRecorder::start(engine.telemetry().clone(), path)
                .map_err(|err| Fail::new(IO, format!("--trace-out {}: {err}", path.display())))?,
        ),
        None => None,
    };
    Ok(Loaded {
        engine,
        tokenizer,
        uuid_hex,
        residency: load.residency,
        recorder,
        load,
        ready_s,
        startup: st,
        tier_reason,
        memory_plan,
        artifact_kind,
        state_plan_bytes,
        geometry,
        plan,
        ssd_since: ssd.as_ref().and_then(SsdMonitor::mark),
        limits,
        ssd,
        origin,
        store,
        parity,
        profile,
    })
}

/// [`open`], ready at once: `run` does nothing between the engine and its first request, and does not ask
/// whether the machine has the memory.
pub fn open_ready(path: &Path, e: &EngineArgs, p: &PoolArgs) -> Result<Loaded> {
    let mut m = open(path, e, p, &mut |_| Ok(()))?;
    m.ready(0.0);
    Ok(m)
}

impl Loaded {
    /// Closes the start-up timeline: `warmup_s` is what the caller spent between the engine and
    /// ready. Exports it (`sparkplug_cold_start_seconds`, `sparkplug_weights_bytes`) and logs one
    /// line per stage, the tier and why, the runtime profile, the memory plan, then `ready in <t> s`.
    pub fn ready(&mut self, warmup_s: f64) {
        self.startup.add("warmup", warmup_s);
        self.startup.total_s = self.origin.elapsed().as_secs_f64();
        self.ready_s = self.startup.total_s;
        let tel = self.engine.telemetry();
        self.startup.publish(tel);
        const HELP: &str = "Weight bytes by where the kernels read them (WEIGHT_FORMAT.md §7.3).";
        let l = &self.load;
        let payload = self.store.artifact().payload_span();
        let zero_copy = if l.device_bytes + l.pinned_bytes == 0 { payload } else { l.zero_copy_bytes };
        let host_tier = if l.device_bytes > 0 { "pageable" } else { l.residency };
        for (tier, bytes) in [("device", l.device_bytes), ("pinned", l.pinned_bytes), (host_tier, zero_copy)] {
            if bytes > 0 {
                tel.set_gauge("weights_bytes", HELP, &format!("{{residency=\"{tier}\"}}"), bytes as f64);
            }
        }
        for line in self.startup.lines() {
            tracing::info!("{line}");
        }
        tracing::info!("residency {} ({})", self.residency, self.tier_reason);
        // `self.profile` is the kernel profiler's handle; the runtime profile is what the engine reports.
        let served = self.engine.info().runtime_profile;
        tracing::info!(
            "runtime profile {} (requested {}; {} routed and {} dense-MLP blocks)",
            served.resolved.name(),
            served.requested.name(),
            served.evidence.routed_blocks,
            served.evidence.dense_blocks
        );
        tracing::info!("memory plan: {}", self.memory_plan);
        tracing::info!(
            "ready in {:.3} s of {:.2} s (backend {}, residency {})",
            self.ready_s,
            startup::TOTAL_BUDGET_S,
            self.engine.info().backend,
            self.residency
        );
    }

    /// Bytes of the artifact mapping the host maps with 2 MiB entries right now (`FilePmdMapped`
    /// in `/proc/self/smaps`): which of the two page-cache states of M0_NOTES.md §4.2 the file is
    /// in. Milliseconds, so it is asked after ready.
    pub fn pmd_mapped_bytes(&self) -> u64 {
        self.store.pmd_mapped_bytes()
    }

    /// The artifact, for what it says about its model besides the weights.
    pub fn artifact(&self) -> &dyn WeightStore {
        self.store.as_ref()
    }

    /// The same, to build the architecture from it.
    pub fn store(&self) -> &MmapStore {
        &self.store
    }

    /// Payload bytes of the artifact (what `pmd_mapped_bytes` is a part of).
    pub fn payload_bytes(&self) -> u64 {
        self.store.artifact().payload_span()
    }

    /// Reports the page-cache state from a helper thread: a log line and
    /// `sparkplug_weights_pmd_mapped_bytes`.
    pub fn report_huge_pages(&self) {
        let (store, tel) = (self.store.clone(), self.engine.telemetry().clone());
        let _ = std::thread::Builder::new().name("sparkplug-smaps".into()).spawn(move || {
            let (pmd, payload) = (store.pmd_mapped_bytes(), store.artifact().payload_span());
            tel.set_gauge("weights_pmd_mapped_bytes", "Bytes of the artifact mapping the host maps with 2 MiB entries (FilePmdMapped).", "", pmd as f64);
            tracing::info!("artifact pages: {:.3} of {:.3} GiB mapped with 2 MiB entries (FilePmdMapped)", gib(pmd), gib(payload));
        });
    }

    /// Drains and closes the flight recorder, if one was requested.
    pub fn finish_trace(&mut self) -> Result<()> {
        if let Some(r) = self.recorder.take() {
            r.finish().map_err(|e| Fail::new(IO, format!("--trace-out: {e}")))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use crate::fail::USAGE;
    use clap::Parser;

    fn engine_args(flags: &[&str]) -> EngineArgs {
        let argv = ["sparkplug", "run", "m.splug", "-p", "x"].iter().chain(flags);
        match Cli::try_parse_from(argv).unwrap().command {
            Command::Run(a) => a.engine,
            other => panic!("{other:?}"),
        }
    }

    /// The loader leaves room for what the plan takes beside the weights, and never less than it does by itself.
    #[test]
    fn the_loader_leaves_room_for_the_rest_of_the_plan() {
        let room = |gib: u64| room_for(OpenOptions::default(), gib << 30).beside >> 30;
        assert_eq!([0, 12, 13, 24].map(room), [16, 16, 17, 28]);
    }

    /// Only what the file holds makes it an invalid artifact. One that cannot be read is said to be that.
    #[test]
    fn an_artifact_that_cannot_be_read_is_not_called_damaged() {
        let dir = tempfile::tempdir().unwrap();
        let short = dir.path().join("short.splug");
        std::fs::write(&short, "splug").unwrap();
        let refused = |path: &Path| peek_arch(path).map(|_| ()).map_err(|f| (f.code, f.message.replace(&path.display().to_string(), "X"))).unwrap_err();
        assert_eq!(refused(&short), (INVALID_ARTIFACT, "X: shorter than a .splug header".into()));
        assert_eq!(refused(dir.path()), (INVALID_ARTIFACT, "X: a folder, and not an artifact".into()));
        assert_eq!(refused(&dir.path().join("missing")), (IO, "X: No such file or directory (os error 2)".into()));
        // Nothing is mapped at address 0, and reading there fails as a bad drive does.
        assert_eq!(refused(Path::new("/proc/self/mem")), (IO, "X: Input/output error (os error 5)".into()));
    }

    #[test]
    fn a_trace_goes_over_no_file_that_the_command_reads() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        let (model, prompt, costs, trace) = (at("m.splug"), at("p.txt"), at("costs.json"), at("t.jsonl"));
        std::fs::write(&model, "weights").unwrap();
        std::fs::write(&costs, wire::drafter::tests::step_sim().to_string()).unwrap();
        let checked = |to: &Path| {
            let e = engine_args(&["--trace-out", to.to_str().unwrap(), "--step-costs", costs.to_str().unwrap()]);
            check_trace(&e, [("the artifact", Some(model.as_path())), ("--prompt-file", Some(prompt.as_path())), ("--self-check", None)]).map_err(|f| f.code)
        };
        assert_eq!([&model, &prompt, &costs].map(|read| checked(read)), [Err(USAGE); 3]);
        assert_eq!((checked(&at("no/t.jsonl")), checked(&trace), trace.exists()), (Err(IO), Ok(()), false), "it is not made yet");
        assert!(check_trace(&engine_args(&[]), [("the artifact", Some(model.as_path()))]).is_ok(), "nothing is written");
    }

    /// An A/B against the screens needs a side that has none: `--no-head-screen` leaves no screen on,
    /// the draft head's included.
    #[test]
    fn no_head_screen_turns_both_screens_off() {
        let screens = |flags: &[&str]| {
            let c = head_config(&engine_args(flags));
            (c.screen, c.draft_screen)
        };
        assert_eq!(screens(&[]), (true, true));
        assert_eq!(screens(&["--no-head-screen"]), (false, false));
        assert_eq!(screens(&["--no-draft-screen"]), (true, false));
        assert_eq!(screens(&["--no-head-screen", "--no-draft-screen"]), (false, false));
        assert_eq!(head_config(&engine_args(&["--head-audit", "7"])), HeadConfig { audit_every: 7, ..HeadConfig::default() });
    }

    /// Gate G-X1 holds tokens of the full LM head against drafts of the screened draft head, the one a
    /// user's drafter reads. `bench --suite exactness` asks for that through `full_lm_head`.
    #[test]
    fn a_full_lm_head_leaves_the_draft_head_on_its_screen() {
        let screens = |flags: &[&str]| {
            let c = head_config(&EngineArgs { full_lm_head: true, ..engine_args(flags) });
            (c.screen, c.draft_screen)
        };
        assert_eq!(screens(&[]), (false, true));
        assert_eq!(screens(&["--no-draft-screen"]), (false, false));
        assert_eq!(screens(&["--no-head-screen"]), (false, false));
    }
}

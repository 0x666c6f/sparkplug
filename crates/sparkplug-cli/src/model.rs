//! Opening an artifact into a running engine (the cold-start path shared by `serve` and `run`).
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use sparkplug_core::backend::Backend;
use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, RouterConfig};
use sparkplug_core::ids::ArchId;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig};
#[cfg(feature = "cuda")]
use sparkplug_format::reader::OpenOptions;
use sparkplug_format::reader::{LoadReport, MmapStore, ResidencyPolicy};
use sparkplug_format::Tekken;

use crate::cli::{BackendChoice, EngineArgs, Residency};
use crate::fail::{Fail, Result, DEVICE_UNSUPPORTED};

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

/// Pool and queue sizes (the `serve` flags; `run` and `bench` use one slot).
pub struct PoolArgs {
    pub slots: u32,
    pub checkpoint_budget: u64,
    pub turn_keep: u32,
    /// `--anchor-interval`, `--fork-threshold` (ARCHITECTURE.md §8).
    pub anchor_interval: u32,
    pub fork_threshold: f32,
    pub queue_capacity: usize,
    pub max_prefill_rows: u32,
    pub max_concurrency: u32,
    /// Per-launch timing (`bench --suite kernels`): one stream sync per launch.
    pub profile: bool,
}

impl PoolArgs {
    /// One slot, one request at a time, the default cache policy: `run` and `bench`.
    pub fn single(profile: bool) -> PoolArgs {
        PoolArgs {
            slots: 1,
            checkpoint_budget: 256 << 20,
            turn_keep: 8,
            anchor_interval: 4096,
            fork_threshold: 0.5,
            queue_capacity: 1,
            max_prefill_rows: 8192,
            max_concurrency: 1,
            profile,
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
    /// Seconds from the start of `open` to a ready engine.
    pub ready_s: f64,
    /// The parity report of `--backend shadow`.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub parity: Option<ParityHandle>,
    /// Launch times of `bench --suite kernels`.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub profile: Option<ProfileHandle>,
}

/// Reads only the 256-byte header: which architecture and recipe the file declares.
fn peek_arch(path: &Path) -> Result<ArchId> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| Fail::new(crate::fail::IO, format!("{}: {e}", path.display())))?;
    let mut b = [0u8; 256];
    f.read_exact(&mut b).map_err(|_| Fail::new(crate::fail::INVALID_ARTIFACT, format!("{}: shorter than a .splug header", path.display())))?;
    let h = sparkplug_format::header::FileHeader::decode(&b)?;
    Ok(ArchId(h.arch_id))
}

/// The backend an artifact opens on, with the weight store loaded for it.
type Opened = (Box<dyn Backend>, MmapStore, LoadReport, Option<ParityHandle>, Option<ProfileHandle>);

fn backend_for(path: &Path, arch_id: ArchId, e: &EngineArgs, profile: bool) -> Result<Opened> {
    let policy = match e.residency {
        Residency::Auto => ResidencyPolicy::Auto,
        other => ResidencyPolicy::from_name(other.name()).unwrap_or(ResidencyPolicy::Auto),
    };
    let choice = match (e.backend, arch_id) {
        (BackendChoice::Auto, ArchId::TINY_FIXTURE) => BackendChoice::Reference,
        (BackendChoice::Auto, _) => BackendChoice::Cuda,
        (other, _) => other,
    };
    let no_device =
        |err: sparkplug_core::error::BackendError| Fail::new(DEVICE_UNSUPPORTED, format!("{}: the CUDA backend is not available: {err}", path.display()));
    match choice {
        BackendChoice::Reference | BackendChoice::Auto => {
            if arch_id != ArchId::TINY_FIXTURE {
                tracing::warn!("the reference backend is a CPU FP32 oracle: NemoChonk-Nano runs at seconds per token on it");
            }
            // A device tier asked of the CPU oracle is refused by the store (exit code 4), not ignored.
            let store = MmapStore::open(path, policy)?;
            let _ = profile;
            Ok((Box::new(ReferenceBackend::new()), store, LoadReport { residency: "host", ..Default::default() }, None, None))
        }
        #[cfg(not(feature = "cuda"))]
        BackendChoice::Cuda => Err(match sparkplug_cuda::CudaBackend::new() {
            Err(err) => no_device(err),
            Ok(_) => Fail::new(DEVICE_UNSUPPORTED, "this build has no CUDA backend (build with --features cuda)"),
        }),
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => {
            let mut backend = sparkplug_cuda::CudaBackend::new().map_err(no_device)?;
            let (store, report) = MmapStore::open_on(path, OpenOptions { residency: policy, ..OpenOptions::default() }, &mut backend)?;
            let handle = profile.then(|| backend.profile());
            Ok((Box::new(backend), store, report, None, handle))
        }
        #[cfg(feature = "cuda")]
        BackendChoice::Shadow => {
            // The reference reads what the device reads: the mapping itself, registered.
            if !matches!(policy, ResidencyPolicy::Auto | ResidencyPolicy::Registered) {
                return Err(Fail::new(crate::fail::USAGE, "--backend shadow needs --residency registered (both backends read the same memory)"));
            }
            let (mut backend, handle) = sparkplug_cuda::shadow::ShadowBackend::new().map_err(no_device)?;
            let (store, report) = MmapStore::open_on(path, OpenOptions { residency: ResidencyPolicy::Registered, ..OpenOptions::default() }, &mut backend)?;
            Ok((Box::new(backend), store, report, Some(handle), None))
        }
        #[cfg(not(feature = "cuda"))]
        BackendChoice::Shadow => Err(Fail::new(DEVICE_UNSUPPORTED, "--backend shadow needs a build with --features cuda")),
    }
}

pub fn open(path: &Path, e: &EngineArgs, p: &PoolArgs) -> Result<Loaded> {
    let t0 = Instant::now();
    let arch_id = peek_arch(path)?;
    if e.mtp_k != 0 {
        tracing::info!("--mtp-k {}: this build runs K = 0 (exact decode; the drafter is M2)", e.mtp_k);
    }
    if !matches!(arch_id, ArchId::TINY_FIXTURE | ArchId::NEMOCHONK_NANO) {
        return Err(Fail::new(crate::fail::INVALID_ARTIFACT, format!("{}: unknown architecture id {:#x}", path.display(), arch_id.0)));
    }
    let (mut backend, store, load, parity, profile) = backend_for(path, arch_id, e, p.profile)?;
    let store = Arc::new(store);
    tracing::info!(
        stage = "weights",
        elapsed_s = t0.elapsed().as_secs_f64(),
        residency = load.residency,
        populate_s = load.populate_s,
        register_s = load.register_s,
        alloc_s = load.alloc_s,
        copy_s = load.copy_s,
        "artifact loaded"
    );
    let tokenizer = Tekken::from_store(store.as_ref())?;
    let router =
        RouterConfig { min_k: e.router_min_k, cum_mass: e.router_cum_mass, unpruned_blocks: e.router_unpruned_blocks.clone(), pruning: !e.no_router_pruning };
    let arch = sparkplug_models::arch_from_store(store.as_ref(), &router)?;
    let max_context = e.max_context.min(arch.spec().max_context);
    let max_context = max_context - max_context % 64;
    let pool_cfg = PoolConfig { slots: p.slots, capacity_tokens: max_context as u64, checkpoint_budget: p.checkpoint_budget, turn_keep: p.turn_keep };
    let pool = HostStatePool::new(arch.state_geometry(), pool_cfg, backend.as_mut())?.with_policy(p.anchor_interval, p.fork_threshold);
    tracing::info!(stage = "state", elapsed_s = t0.elapsed().as_secs_f64(), "state pool allocated");
    let mut cfg = EngineConfig {
        max_context,
        queue_capacity: p.queue_capacity,
        max_prefill_rows: p.max_prefill_rows,
        max_concurrency: p.max_concurrency,
        default_k: 0,
        router,
        ..Default::default()
    };
    cfg.head.screen = !e.no_head_screen;
    cfg.telemetry.enabled = !e.no_telemetry;
    let uuid_hex = sparkplug_format::checksum::hex(&store.artifact().header.uuid);
    let engine = Engine::open(cfg, EngineParts { arch, weights: store, backend, pool: Box::new(pool) })?;
    let ready_s = t0.elapsed().as_secs_f64();
    tracing::info!("ready in {ready_s:.3} s (backend {}, residency {})", engine.info().backend, load.residency);
    let engine = Arc::new(engine);
    let recorder = match &e.trace_out {
        Some(path) => Some(
            sparkplug_core::telemetry::FlightRecorder::start(engine.telemetry().clone(), path)
                .map_err(|err| Fail::new(crate::fail::IO, format!("--trace-out {}: {err}", path.display())))?,
        ),
        None => None,
    };
    Ok(Loaded { engine, tokenizer, uuid_hex, residency: load.residency, recorder, load, ready_s, parity, profile })
}

impl Loaded {
    /// Drains and closes the flight recorder, if one was requested.
    pub fn finish_trace(&mut self) -> Result<()> {
        if let Some(r) = self.recorder.take() {
            r.finish().map_err(|e| Fail::new(crate::fail::IO, format!("--trace-out: {e}")))?;
        }
        Ok(())
    }
}

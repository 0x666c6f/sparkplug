//! Opening an artifact into a running engine (the cold-start path shared by `serve` and `run`).
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, RouterConfig};
use sparkplug_core::ids::ArchId;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig};
use sparkplug_format::reader::{MmapStore, ResidencyPolicy};
use sparkplug_format::Tekken;

use crate::cli::{EngineArgs, Residency};
use crate::fail::{Fail, Result, DEVICE_UNSUPPORTED};

/// Pool and queue sizes (the `serve` flags; `run` uses one slot).
pub struct PoolArgs {
    pub slots: u32,
    pub checkpoint_budget: u64,
    pub turn_keep: u32,
    pub queue_capacity: usize,
    pub max_prefill_rows: u32,
    pub max_concurrency: u32,
}

pub struct Loaded {
    pub engine: Arc<Engine>,
    pub tokenizer: Tekken,
    pub uuid_hex: String,
    pub residency: &'static str,
    pub recorder: Option<sparkplug_core::telemetry::FlightRecorder>,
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

pub fn open(path: &Path, e: &EngineArgs, p: &PoolArgs) -> Result<Loaded> {
    let t0 = Instant::now();
    let arch_id = peek_arch(path)?;
    if e.mtp_k != 0 {
        tracing::info!("--mtp-k {}: M0 runs K = 0 (the drafter arrives in M1)", e.mtp_k);
    }
    match arch_id {
        ArchId::TINY_FIXTURE => {}
        ArchId::NEMOCHONK_NANO => {
            // The reference backend cannot hold a 31.8 GB model at useful speed; the CUDA backend is
            // the only one for NemoChonk-Nano.
            return Err(match sparkplug_cuda::CudaBackend::new() {
                Err(err) => Fail::new(DEVICE_UNSUPPORTED, format!("{}: NemoChonk-Nano needs the CUDA backend: {err}", path.display())),
                Ok(_) => Fail::new(DEVICE_UNSUPPORTED, "the CUDA engine path (device state pool, graphs) arrives in M1"),
            });
        }
        other => return Err(Fail::new(crate::fail::INVALID_ARTIFACT, format!("{}: unknown architecture id {:#x}", path.display(), other.0))),
    }
    let policy = match e.residency {
        Residency::Auto => ResidencyPolicy::Auto,
        other => ResidencyPolicy::from_name(other.name()).unwrap_or(ResidencyPolicy::Auto),
    };
    let store = Arc::new(MmapStore::open(path, policy)?);
    tracing::info!(stage = "map", elapsed_s = t0.elapsed().as_secs_f64(), "artifact mapped");
    let tokenizer = Tekken::from_store(store.as_ref())?;
    let router =
        RouterConfig { min_k: e.router_min_k, cum_mass: e.router_cum_mass, unpruned_blocks: e.router_unpruned_blocks.clone(), pruning: !e.no_router_pruning };
    let arch = sparkplug_models::arch_from_store(store.as_ref(), &router)?;
    let max_context = e.max_context.min(arch.spec().max_context);
    let max_context = max_context - max_context % 64;
    let mut backend = ReferenceBackend::new();
    let pool_cfg = PoolConfig { slots: p.slots, capacity_tokens: max_context as u64, checkpoint_budget: p.checkpoint_budget, turn_keep: p.turn_keep };
    let pool = HostStatePool::new(arch.state_geometry(), pool_cfg, &mut backend)?;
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
    let engine = Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(backend), pool: Box::new(pool) })?;
    tracing::info!("ready in {:.3} s (reference backend, residency host)", t0.elapsed().as_secs_f64());
    let engine = Arc::new(engine);
    let recorder = match &e.trace_out {
        Some(path) => Some(
            sparkplug_core::telemetry::FlightRecorder::start(engine.telemetry().clone(), path)
                .map_err(|err| Fail::new(crate::fail::IO, format!("--trace-out {}: {err}", path.display())))?,
        ),
        None => None,
    };
    Ok(Loaded { engine, tokenizer, uuid_hex, residency: "host", recorder })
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

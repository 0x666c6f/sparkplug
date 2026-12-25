//! The prefix cache beyond the slots: `--ram-tier` (ADR-006) and `--ssd-cache` (ADR-008).
//!
//! A full SSD prefix cache takes 0.15 s to open, and its one flush takes longer when the drive is
//! busy. So [`open_ssd`] starts that on a thread of its own as soon as the artifact is checked, and
//! [`pool`], which needs the result, comes after the weights: they take longer still.
//!
//! A directory that cannot be used is a mistake, and the program does not start. A drive that is full is
//! none, and it may be so at any restart: if not even the few blocks are left that an open has to write, the
//! program goes on without the SSD prefix cache.
use std::path::PathBuf;
use std::thread::JoinHandle;
use std::time::Instant;

use sparkplug_core::backend::{Backend, DeviceCaps};
use sparkplug_core::engine::RouterConfig;
use sparkplug_core::error::StateError;
use sparkplug_core::state::{KvPoolConfig, StatePool, TierMonitor};
use sparkplug_core::telemetry::Telemetry;
use sparkplug_core::{HostStatePool, ModelArch, StateGeometry};
use sparkplug_format::reader::MmapStore;
use sparkplug_ssd_cache::pool::{namespace, this_build};
use sparkplug_ssd_cache::{Kind, Layout, OpenReport, SsdCacheConfig, SsdCacheError, SsdMonitor, SsdPoolStats, SsdPrefixCache, SsdStatePool, Stats};

use crate::cli::EngineArgs;
use crate::fail::{Fail, Result, UNCLASSIFIED};

/// An SSD prefix cache on its way.
pub struct Opening {
    dir: PathBuf,
    cfg: SsdCacheConfig,
    thread: JoinHandle<std::result::Result<(SsdPrefixCache, OpenReport), SsdCacheError>>,
}

/// Starts to open the SSD prefix cache that `--ssd-cache` asks for, for the slots of the model in
/// `store` on a device of these `caps`. `None` without the flag, and for a model without GDP state,
/// which the SSD prefix cache does not know how to resume.
pub fn open_ssd(e: &EngineArgs, store: &MmapStore, caps: &DeviceCaps, router: &RouterConfig, geometry: StateGeometry) -> Result<Option<Opening>> {
    let Some((dir, cfg)) = e.ssd_cache.config() else { return Ok(None) };
    if geometry.recurrent_bytes == 0 {
        tracing::warn!("--ssd-cache: not used, this architecture has no GDP state");
        return Ok(None);
    }
    if let Some((_, why)) = short_ssd_budget(&geometry, cfg.budget_bytes) {
        return Err(Fail::usage(why));
    }
    let art = store.artifact();
    let (uuid, arch, recipe, caps, router) = (art.header.uuid, art.arch(), art.recipe(), caps.clone(), router.clone());
    let (at, config, fp8) = (dir.to_path_buf(), cfg.clone(), e.prefill_fp8);
    let open = move || {
        // Reads the whole executable, which is why it is not done before the thread starts.
        let build = this_build()?;
        SsdPrefixCache::open(&at, &namespace(uuid, arch, recipe, &geometry, &caps, &build, &router, fp8)?, config)
    };
    tracing::debug!("starting SSD prefix cache worker");
    let thread = std::thread::Builder::new()
        .name("sparkplug-ssd-open".into())
        .spawn(open)
        .map_err(|e| Fail::new(UNCLASSIFIED, format!("--ssd-cache: no thread: {e}")))?;
    Ok(Some(Opening { dir: dir.to_path_buf(), cfg, thread }))
}

/// The pool of KV pages that `--kv-pool` has the slots share (ADR-017), if it has them share one, or why these flags
/// or this model cannot have it.
pub fn kv_pool(positions: u64, e: &EngineArgs, arch: &dyn ModelArch) -> Result<Option<KvPoolConfig>> {
    let why = match positions {
        0 => return Ok(None),
        _ if e.on_demand_kv => "the pool is taken whole at the start, and --on-demand-kv gives each slot memory of its own as it needs it: use one of them",
        _ if e.ssd_cache.dir.is_some() => "the SSD prefix cache (--ssd-cache) works on slots that have memory of their own: use one of them, or --ram-tier",
        _ if !arch.reads_page_tables() => "the kernels of this model need the KV rows of a slot in one piece",
        _ => return Ok(Some(KvPoolConfig::of(positions))),
    };
    Err(Fail::usage(format!("--kv-pool: {why}")))
}

/// The pool of the engine: the slots, what `--ram-tier` keeps of what they lose, and behind both the
/// SSD prefix cache.
pub fn pool(slots: HostStatePool, e: &EngineArgs, ssd: Option<Opening>, backend: &mut dyn Backend) -> Result<(Box<dyn StatePool>, Monitors)> {
    let ram = slots.with_ram_tier(e.ram_tier, backend).map_err(|err| match err {
        StateError::Exhausted(why) => Fail::usage(format!("--ram-tier: {why}")),
        other => other.into(),
    })?;
    let mut monitors = Monitors { ram: ram.ram_tier_monitor(), ssd: None, without: None };
    let Some(Opening { dir, cfg, thread }) = ssd else { return Ok((Box::new(ram), monitors)) };
    let asked = Instant::now();
    let (cache, r) = match thread.join().map_err(|_| Fail::new(UNCLASSIFIED, "--ssd-cache: opening it panicked"))? {
        Err(e @ SsdCacheError::Full(_)) => {
            tracing::error!("{e}; going on without it: nothing is saved before a start that finds room");
            let store = Stats { budget_bytes: cfg.budget_bytes, writes_disabled: true, ..Stats::default() };
            monitors.without = Some(SsdPoolStats { store, ..SsdPoolStats::default() });
            return Ok((Box::new(ram), monitors));
        }
        opened => opened?,
    };
    tracing::info!(
        "SSD prefix cache {}: restore points {}, {:.3} of {:.3} GiB, opened in {:.3} s beside the weights, which held up the start for {:.3} s",
        dir.display(),
        r.checkpoints,
        gib(r.live_bytes + r.foreign_bytes),
        gib(cfg.budget_bytes),
        r.open_micros as f64 / 1e6,
        asked.elapsed().as_secs_f64()
    );
    let pool = SsdStatePool::new(ram, cache, &cfg)?;
    monitors.ssd = pool.monitor();
    Ok((Box::new(pool), monitors))
}

/// The least that `--ram-tier` takes for slots of this `geometry`, 0 aside, by the rule of
/// `HostStatePool::with_ram_tier`: one restore point.
pub fn least_ram_tier(geometry: &StateGeometry) -> u64 {
    const STRIP: u64 = 64;
    match kv_bytes(geometry, STRIP) {
        // Without KV rows there is no tier, whatever its budget.
        0 => 0,
        // GDP state lies in frames as well. Beside each frame are the token ids of a strip.
        strip => (1 + geometry.recurrent_bytes.div_ceil(strip)) * (strip + 4 * STRIP),
    }
}

/// The least that `--ssd-cache-budget` takes, by the rule of `SsdPrefixCache::open`: one restore point.
pub fn least_ssd_budget(geometry: &StateGeometry) -> u64 {
    let layout = ssd_layout(geometry);
    layout.stored_bytes(Kind::Kv) + layout.stored_bytes(Kind::Checkpoint)
}

/// The minimum and the diagnostic for a budget that cannot work. Zero disables the RAM tier.
pub fn short_ram_tier(geometry: &StateGeometry, bytes: u64) -> Option<(u64, String)> {
    let least = least_ram_tier(geometry);
    (1..least).contains(&bytes).then(|| (least, format!("--ram-tier: {bytes} bytes cannot hold one restore point (at least {least} bytes)")))
}

/// Called only for an SSD cache the model can use.
pub fn short_ssd_budget(geometry: &StateGeometry, bytes: u64) -> Option<(u64, String)> {
    let least = least_ssd_budget(geometry);
    (bytes < least).then(|| (least, format!("--ssd-cache-budget: {bytes} bytes cannot hold one restore point (at least {least} bytes)")))
}

/// The host memory of the buffers that `--ssd-cache` takes for slots of this `geometry`: 0 without the flag, and where
/// [`open_ssd`] leaves the cache out.
pub fn ssd_buffers(e: &EngineArgs, geometry: &StateGeometry) -> u64 {
    match e.ssd_cache.config() {
        Some((_, cfg)) if geometry.recurrent_bytes > 0 => cfg.buffer_bytes(&ssd_layout(geometry)),
        _ => 0,
    }
}

/// The records of the SSD prefix cache for slots of this `geometry`.
fn ssd_layout(geometry: &StateGeometry) -> Layout {
    let stride = geometry.checkpoint_grid;
    Layout { stride, strip_bytes: kv_bytes(geometry, stride as u64), checkpoint_bytes: geometry.recurrent_bytes }
}

/// KV rows and indexer keys of `tokens` tokens in all layers.
fn kv_bytes(geometry: &StateGeometry, tokens: u64) -> u64 {
    geometry.kv_layers as u64 * tokens * (geometry.kv_row_bytes as u64 + geometry.index_key_bytes as u64)
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// The counters of both, while the engine has the pool.
pub struct Monitors {
    ram: Option<TierMonitor>,
    ssd: Option<SsdMonitor>,
    /// What `/metrics` says for an SSD prefix cache that found no room: it saves nothing.
    without: Option<SsdPoolStats>,
}

impl Monitors {
    /// The SSD prefix cache, if there is one.
    pub fn ssd(&self) -> Option<SsdMonitor> {
        self.ssd.clone()
    }

    /// Puts them on every page of `/metrics`: `ram_tier_*` and `ssd_prefix_cache_*`.
    pub fn publish(self, telemetry: &Telemetry) {
        if let Some(ram) = self.ram {
            telemetry.add_source(Box::new(move |page| ram.stats().render_prometheus(page)));
        }
        if let Some(ssd) = self.ssd {
            telemetry.add_source(Box::new(move |page| ssd.stats().iter().for_each(|s| s.render_prometheus(page))));
        }
        if let Some(stats) = self.without {
            telemetry.add_source(Box::new(move |page| stats.render_prometheus(page)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::arch::PrefillFp8;
    use sparkplug_core::ids::{ArchId, RecipeId};
    use sparkplug_core::reference::ReferenceBackend;
    use sparkplug_core::PoolConfig;

    /// To the byte, against the pool and the store themselves: `doctor` says by these what `serve` refuses.
    #[test]
    fn the_least_budgets_are_those_that_are_taken() {
        let dir = tempfile::tempdir().unwrap();
        for (kv_layers, recurrent_bytes) in [(1, 0), (1, 1), (3, 5000), (2, 1 << 20)] {
            let geometry = StateGeometry { kv_layers, kv_row_bytes: 32, index_key_bytes: 8, recurrent_bytes, checkpoint_grid: 64, ring_entries: 4 };
            let mut backend = ReferenceBackend::new();
            let mut ram = |budget| {
                let slots = PoolConfig { slots: 1, capacity_tokens: 64, checkpoint_budget: 0, turn_keep: 0 };
                HostStatePool::new(geometry, slots, &mut backend).unwrap().with_ram_tier(budget, &mut backend).is_ok()
            };
            let least = least_ram_tier(&geometry);
            assert_eq!((ram(least - 1), ram(least)), (false, true), "{least} bytes for {geometry:?}");

            let ns = namespace([7; 16], ArchId::TINY_FIXTURE, RecipeId::INT4, &geometry, backend.caps(), "a build", &RouterConfig::default(), PrefillFp8::NONE)
                .unwrap();
            let ssd = |budget_bytes| {
                let opened = SsdPrefixCache::open(dir.path(), &ns, SsdCacheConfig { budget_bytes, ..Default::default() });
                !matches!(opened, Err(SsdCacheError::Config(_)))
            };
            let least = least_ssd_budget(&geometry);
            assert_eq!((ssd(least - 1), ssd(least)), (false, true), "{least} bytes for {geometry:?}");
        }
        assert_eq!(
            least_ram_tier(&StateGeometry { kv_layers: 0, kv_row_bytes: 32, index_key_bytes: 8, recurrent_bytes: 9, checkpoint_grid: 64, ring_entries: 4 }),
            0
        );
    }
}

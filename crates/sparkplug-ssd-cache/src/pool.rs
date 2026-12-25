//! `SsdStatePool`: the prefix cache of an engine, continued on the SSD (ADR-008, "How the engine
//! meets it").
//!
//! A decorator over a [`StatePool`] with flat KV arrays. It does two things, both on the engine thread:
//!
//! - **Restore**, inside `acquire`. The inner pool goes first. If the SSD prefix cache holds a
//!   restore point at least `min_gain` tokens deeper, or the very end of the prompt, its KV strips and
//!   its GDP checkpoint are verified, copied into the slot and entered in the inner pool's books as
//!   if a prefill pass had computed them. If one of them is damaged, the deepest restore point before
//!   it that is still worth it takes its place. The engine then prefills what is left, as after any
//!   prefix hit: nothing at all if this prompt was here before.
//! - **Spill**, in [`StatePool::maintain`], which the engine calls while it has nothing else to do.
//!   `release` only marks the slot. Once the engine has been idle for `idle_delay`, each call
//!   does one bounded unit of work — plan a slot, copy one batch of KV strips, or copy one GDP
//!   checkpoint — so a request that arrives meanwhile waits for one unit at most. Hashing, writing
//!   and flushing are the writer thread's, and nothing here waits for it. A slot counts as saved
//!   when the writer has answered that its restore points are durable.
//!
//! Not every slot has the drafter's KV rows ([`StatePool::drafted`]). Restore points without them are
//! filed under another name ([`Filed::bare`]), where only a request that does not draft looks for one.
//!
//! Everything else passes straight through: a decode step and a prefill pass do not know that the
//! SSD prefix cache exists. It can only help. Whatever goes wrong with the drive, `acquire` returns
//! the inner pool's lease or a better one, never an error of its own.
//!
//! What it writes outlives the process, and no check on the drive can tell right state from wrong
//! state that was written with care. So a slot is written only if its state is beyond doubt: not
//! after its lease ended in a fault, and none at all once the device has failed a call. Doubt can also
//! come late, from a device that computes wrong things and reports no error. For that there is
//! [`SsdMonitor::distrust`], which takes back what was written.
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sparkplug_core::arch::{GridBitmap, PrefillFp8, StateGeometry};
use sparkplug_core::backend::{Backend, Dev, DeviceCaps, SpkSlotView};
use sparkplug_core::engine::RouterConfig;
use sparkplug_core::error::{BackendError, StateError};
use sparkplug_core::ids::{ArchId, Position, RecipeId, SlotId, TokenId};
use sparkplug_core::picture::{mark, mark_of, PictureDigest, MARKS_KEPT};
use sparkplug_core::state::{CachePolicy, CacheRetention, CheckpointKind, Outcome, PoolStats, SlotLease, StatePool};
use sparkplug_core::telemetry::RestoreSource;

use crate::format::strip_start;
use crate::key::{Name, PictureRun};
use crate::store::{add, set, staging_strips, WeakSsdPrefixCache};
use crate::{
    Chunk, Key, Kind, Layout, Namespace, NamespaceBuilder, OpenReport, Receipt, Restore, RestoreError, RestoreSink, SpillTxn, SsdCacheConfig, SsdCacheError,
    SsdPrefixCache, Stats,
};

/// How soon to ask again when only the writer has work left.
const WRITER_IS_BUSY: Duration = Duration::from_millis(1);

/// How soon idle work that waits for the write rate looks at the rate again: whoever lifts it wants the
/// rest saved now, however low it was.
const RATE_IS_KEPT: Duration = Duration::from_millis(100);

/// How soon idle work that waits for room looks whether somebody wants it tried now.
const NO_ROOM: Duration = Duration::from_secs(1);

/// The namespace of an engine's slots: everything their bytes depend on besides the tokens
/// (ADR-008, "Names"). `build` names the binary that computes them: [`this_build`].
#[allow(clippy::too_many_arguments)]
pub fn namespace(
    artifact_uuid: [u8; 16],
    arch: ArchId,
    recipe: RecipeId,
    geometry: &StateGeometry,
    caps: &DeviceCaps,
    build: &str,
    router: &RouterConfig,
    prefill_fp8: PrefillFp8,
) -> Result<Namespace, SsdCacheError> {
    let ns = NamespaceBuilder::new(artifact_uuid, arch.0, recipe.0)
        .geometry(geometry.kv_layers as u32, geometry.kv_row_bytes, geometry.index_key_bytes, geometry.recurrent_bytes, geometry.checkpoint_grid)
        .label("backend", &caps.name)
        .label("build", build)
        // Every field there is: one that is added later and forgotten here would let the state of
        // one setting continue under another.
        .label("router", &format!("{router:?}"));
    // `--prefill-fp8` computes a prompt's state with another arithmetic: what it left must not continue without
    // it, nor under another set of classes. Off, the namespace is the one it was before the switch existed.
    if prefill_fp8.is_empty() { ns } else { ns.label("prefill_fp8", &prefill_fp8.to_string()) }.build()
}

/// A name for the running binary that no other binary has: the digest of its executable.
///
/// Two builds may compute different state for the same tokens, and state outlives the build that
/// computed it. A version and a git revision do not tell all builds apart: one from a modified tree
/// has the revision of its last commit, and a build script that asks git may not run again when the
/// code has changed.
pub fn this_build() -> Result<String, SsdCacheError> {
    let failed = |e| SsdCacheError::io("reading the running executable", e);
    // On Linux this link leads to the file that is running, also once another has taken its place.
    let path = if cfg!(target_os = "linux") { "/proc/self/exe".into() } else { std::env::current_exe().map_err(failed)? };
    let mut digest = blake3::Hasher::new();
    digest.update_reader(std::fs::File::open(path).map_err(failed)?).map_err(failed)?;
    Ok(digest.finalize().to_hex().to_string())
}

/// A state pool with an SSD prefix cache behind it. Its slots have KV arenas of their own: both constructors refuse a
/// pool of shared pages (ADR-017).
pub struct SsdStatePool<P> {
    inner: P,
    /// `None` on an architecture whose slots the SSD prefix cache cannot resume ([`no_use`]): every
    /// call passes through.
    ssd: Option<Ssd>,
}

/// Why the SSD prefix cache cannot resume slots of this geometry; `None` if it can. A restore writes
/// its checkpoint into the ring entry after the slot's current one, so a ring of one entry has no
/// place for it: that is a dense model that keeps its windowed layers' K and V in a ring.
fn no_use(g: &StateGeometry) -> Option<&'static str> {
    if g.recurrent_bytes == 0 {
        Some("this architecture has no GDP state")
    } else if g.ring_entries < 2 {
        Some("the state ring of this architecture has one entry, and a restore needs a second")
    } else {
        None
    }
}

impl<P: StatePool> SsdStatePool<P> {
    /// All slots of a shared pool have the same array bases, and their page tables tell the rows apart. [`Staging`]
    /// copies rows by position, so it would read and write those of another conversation.
    fn require_flat(inner: &P) -> Result<(), SsdCacheError> {
        if inner.stats().pages.total != 0 {
            return Err(SsdCacheError::Config("the SSD prefix cache works on slots that have KV rows of their own, and these share a pool of pages".into()));
        }
        Ok(())
    }

    /// Opens the namespace `ns` of the SSD prefix cache directory `dir` behind `inner`. An
    /// architecture whose slots it cannot resume ([`no_use`]) has no use for one: the directory is
    /// not touched, and there is no report.
    #[cfg(unix)]
    pub fn open(inner: P, dir: &Path, ns: &Namespace, cfg: SsdCacheConfig) -> Result<(Self, Option<OpenReport>), SsdCacheError> {
        if let Some(why) = no_use(inner.geometry()) {
            tracing::warn!("SSD prefix cache: not used, {why}");
            return Ok((SsdStatePool { inner, ssd: None }, None));
        }
        Self::require_flat(&inner)?;
        let (cache, report) = SsdPrefixCache::open(dir, ns, cfg.clone())?;
        Ok((SsdStatePool::new(inner, cache, &cfg)?, Some(report)))
    }

    /// Puts an open SSD prefix cache behind `inner`. Of `cfg`, only what concerns the pool is read:
    /// `min_gain`, `idle_delay`, `staging_bytes` and `write_rate`. Behind an architecture whose slots
    /// it cannot resume ([`no_use`]) the pool passes through, with a warning, and `cache` is closed
    /// again: whoever opened it for such slots is not refused the start for it.
    pub fn new(inner: P, cache: SsdPrefixCache, cfg: &SsdCacheConfig) -> Result<Self, SsdCacheError> {
        let g = *inner.geometry();
        if let Some(why) = no_use(&g) {
            tracing::warn!("SSD prefix cache: not used, {why}");
            return Ok(SsdStatePool { inner, ssd: None });
        }
        Self::require_flat(&inner)?;
        let strip_bytes = g.kv_layers as u64 * g.checkpoint_grid as u64 * (g.kv_row_bytes as u64 + g.index_key_bytes as u64);
        let layout = Layout { stride: g.checkpoint_grid, strip_bytes, checkpoint_bytes: g.recurrent_bytes };
        if layout != cache.layout() {
            return Err(SsdCacheError::Config(format!("the namespace is for slots of another geometry: {:?}, not {layout:?}", cache.layout())));
        }
        let slots = vec![SlotNote::default(); inner.stats().slots as usize];
        let counters = Counters { write_rate: cfg.write_rate.into(), ..Default::default() };
        let ssd = Ssd {
            spill: None,
            cache,
            min_gain: cfg.min_gain,
            idle_delay: cfg.idle_delay,
            staging: Staging::new(&g, cfg.staging_bytes),
            geometry: g,
            slots,
            queue: VecDeque::new(),
            epoch: 0,
            device_failed: false,
            last_request: Instant::now(),
            not_before: Instant::now(),
            refused: None,
            pictures: Pictures::default(),
            counters: Arc::new(counters),
        };
        Ok(SsdStatePool { inner, ssd: Some(ssd) })
    }

    pub fn inner(&self) -> &P {
        &self.inner
    }

    /// The store behind the pool; `None` if the pool passes through.
    pub fn cache(&self) -> Option<&SsdPrefixCache> {
        self.ssd.as_ref().map(|s| &s.cache)
    }

    /// A handle for `/metrics`: the pool itself moves into the engine.
    pub fn monitor(&self) -> Option<SsdMonitor> {
        self.ssd.as_ref().map(|s| SsdMonitor { store: s.cache.downgrade(), pool: s.counters.clone() })
    }
}

impl<P: StatePool> StatePool for SsdStatePool<P> {
    fn geometry(&self) -> &StateGeometry {
        self.inner.geometry()
    }

    fn picture(&mut self, id: TokenId, digest: &PictureDigest) {
        if let Some(ssd) = &mut self.ssd {
            ssd.pictures.learn(id, digest);
        }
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
        let Some(ssd) = &mut self.ssd else { return self.inner.acquire_with(prompt, policy, drafts, fork_parent, sink) };
        ssd.epoch += 1;
        let mut lease = ssd.checked(self.inner.acquire_with(prompt, policy, drafts, fork_parent, sink))?;
        ssd.taken(&lease, policy);
        if policy != CachePolicy::Bypass {
            ssd.restore(&mut self.inner, prompt, drafts, &mut lease, sink);
            ssd.explain(prompt, &mut lease);
        }
        ssd.started(&lease, prompt.len() as Position);
        Ok(lease)
    }

    fn beyond_slots(&self, prompt: &[TokenId], at: Position, drafts: bool) -> Option<Position> {
        // As in `acquire_for`: first the pool below, then what the drive has above that.
        let ram = self.inner.beyond_slots(prompt, at, drafts);
        let found = self.ssd.as_ref().and_then(|ssd| ssd.find(prompt, drafts, ram.unwrap_or(at)));
        found.map(|(found, _)| found.position()).or(ram)
    }

    fn commit(&mut self, lease: &mut SlotLease, tokens: &[TokenId], upto: Position) {
        if let Some(ssd) = &mut self.ssd {
            ssd.epoch += 1;
            ssd.note(lease.slot).len = upto;
        }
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
        let stored = self.inner.store_checkpoint(lease, at, kind, ring_entry, sink);
        let Some(ssd) = &mut self.ssd else { return stored };
        ssd.epoch += 1;
        ssd.checked(stored)
    }

    fn checkpoint_staging(&self) -> Dev {
        self.inner.checkpoint_staging()
    }

    fn absorb_checkpoints_at(&mut self, lease: &mut SlotLease, record: usize, positions: &[Position], sink: &mut dyn Backend) -> Result<(), StateError> {
        let absorbed = self.inner.absorb_checkpoints_at(lease, record, positions, sink);
        let Some(ssd) = &mut self.ssd else { return absorbed };
        ssd.epoch += 1;
        ssd.checked(absorbed)
    }

    fn release(&mut self, lease: SlotLease, outcome: Outcome) {
        if let Some(ssd) = &mut self.ssd {
            ssd.epoch += 1;
            // Without a lease, there is no other way to ask where the slot's memory is.
            let view = self.inner.slot_view(&lease);
            ssd.released(lease.slot, view, outcome);
        }
        self.inner.release(lease, outcome)
    }

    fn retain(&mut self, lease: &SlotLease, hint: &CacheRetention) {
        // The order in which the slots give way is the inner pool's. What is on the drive is kept by the drive's
        // own order, the least recently used first.
        self.inner.retain(lease, hint)
    }

    fn ensure_kv(&mut self, lease: &SlotLease, upto: Position, backend: &mut dyn Backend) -> Result<(), StateError> {
        if let Some(ssd) = &mut self.ssd {
            // A slot that grows may take the memory of an idle one, and with it what a spill was reading.
            ssd.epoch += 1;
        }
        self.inner.ensure_kv(lease, upto, backend)
    }

    fn release_with_backend(&mut self, lease: SlotLease, outcome: Outcome, backend: &mut dyn Backend) {
        if let Some(ssd) = &mut self.ssd {
            ssd.epoch += 1;
            let view = self.inner.slot_view(&lease);
            ssd.released(lease.slot, view, outcome);
        }
        self.inner.release_with_backend(lease, outcome, backend)
    }

    /// One unit of a spill. `None` when nothing is left until the next request: what can be on the
    /// drive is durable.
    fn maintain(&mut self, backend: &mut dyn Backend) -> Option<Duration> {
        let inner = self.inner.maintain(backend);
        let spill = self.ssd.as_mut().and_then(|ssd| {
            let now = ssd.counters.retry_now.load(Ordering::Relaxed);
            ssd.retry(now);
            let next = ssd.maintain(&self.inner, backend);
            let waits = ssd.waits_for_room();
            ssd.counters.has_work.store(next.is_some(), Ordering::Relaxed);
            ssd.counters.waits_for_room.store(waits, Ordering::Relaxed);
            if now {
                // Last: until the line above, whoever asked could take it for done.
                ssd.counters.retry_now.store(false, Ordering::Relaxed);
            }
            next.or(waits.then_some(NO_ROOM))
        });
        [inner, spill].into_iter().flatten().min()
    }

    fn slot_view(&self, lease: &SlotLease) -> SpkSlotView {
        self.inner.slot_view(lease)
    }

    fn stats(&self) -> PoolStats {
        let mut s = self.inner.stats();
        if let Some(ssd) = &self.ssd {
            s.restored_tokens += ssd.counters.restored_tokens.load(Ordering::Relaxed);
        }
        s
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

// ---- what is counted ---------------------------------------------------------------------------

#[derive(Default)]
struct Counters {
    restores: AtomicU64,
    restored_tokens: AtomicU64,
    failed_restores: AtomicU64,
    unsaved_slots: AtomicU64,
    aborted_spills: AtomicU64,
    /// Not a count: bytes a second that idle work may hand to the drive, 0 for no limit.
    write_rate: AtomicU64,
    /// Not a count either: [`SsdMonitor::has_work`].
    has_work: AtomicBool,
    /// Milliseconds until what found no room is tried again, 0 for not before the slot's next request.
    retry_after: AtomicU64,
    /// Whether anything waits for that.
    waits_for_room: AtomicBool,
    /// [`SsdMonitor::retry_now`] was called, and the pool has not come to it.
    retry_now: AtomicBool,
}

/// What the SSD prefix cache does for an engine (`sparkplug_ssd_prefix_cache_*`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SsdPoolStats {
    /// Requests that resumed from a restore point on the SSD.
    pub restores: u64,
    /// Tokens these did not compute again, beyond what the prefix cache in RAM saved them.
    pub restored_tokens: u64,
    /// Restore points that were found, and neither they nor an earlier one could be used: the request
    /// computed its prefix.
    pub failed_restores: u64,
    /// Slots with restore points that are not on the SSD, once their request has ended: what a crash would
    /// lose now, besides the running requests.
    pub unsaved_slots: u64,
    /// Spills given up because a request needed the slot, or evicted it, before the last byte was
    /// copied.
    pub aborted_spills: u64,
    /// Bytes a second that spills may write now; 0 for as many as they can.
    pub write_rate: u64,
    pub store: Stats,
}

impl SsdPoolStats {
    /// Writes them to a page of `/metrics`: `sparkplug_ssd_prefix_cache_*`.
    pub fn render_prometheus(&self, out: &mut String) {
        // Every field by name: one that is added later has to find its place here.
        let &SsdPoolStats { restores, restored_tokens, failed_restores, unsaved_slots, aborted_spills, write_rate, ref store } = self;
        let &Stats {
            lookups,
            lookup_hits,
            restores: reads,
            shortened_restores,
            restore_failures,
            restored_strips,
            restored_bytes,
            spilled_strips,
            spilled_checkpoints,
            spilled_bytes,
            txns_committed,
            txns_aborted,
            txns_refused,
            duplicate_records,
            evicted_checkpoints,
            evicted_strips,
            evicted_bytes,
            corrupt_records,
            read_errors,
            write_errors,
            manifest_rewrites,
            stale_namespaces_removed,
            live_bytes,
            live_strips,
            live_checkpoints,
            dead_bytes,
            foreign_bytes,
            manifest_bytes,
            manifest_generation,
            segments,
            writes_disabled,
            budget_bytes,
        } = store;
        let gauges = [
            ("budget_bytes", "Bytes the SSD prefix cache may occupy in its directory.", budget_bytes),
            ("live_bytes", "Bytes of the KV strips and GDP checkpoints that can be restored from the SSD.", live_bytes),
            ("live_strips", "KV strips that can be restored from the SSD.", live_strips),
            ("live_checkpoints", "GDP checkpoints on the SSD: the points where a prompt can resume.", live_checkpoints),
            ("dead_bytes", "Bytes of evicted records whose room the file system does not have back yet.", dead_bytes),
            ("foreign_bytes", "Bytes in the directory that belong to another model, build or configuration.", foreign_bytes),
            ("segments", "Log segments of the SSD prefix cache.", segments),
            ("manifest_bytes", "Bytes of the manifest of the SSD prefix cache.", manifest_bytes),
            ("manifest_generation", "Number of the manifest in use; each rewrite raises it by one.", manifest_generation),
            ("unsaved_slots", "Slots of ended requests that are not on the SSD: what a crash would lose now, besides the running requests.", unsaved_slots),
            ("write_rate_limit_bytes", "Bytes a second that saving may write; 0 for no limit, as during a shutdown.", write_rate),
            (
                "writes_disabled",
                "1 once a write or flush has failed, or if there was no room at the start: nothing is saved until a restart.",
                writes_disabled as u64,
            ),
        ];
        let counters = [
            ("restores_total", "Requests that resumed from the SSD.", restores),
            ("restored_tokens_total", "Prompt tokens the SSD saved, beyond what the prefix cache in RAM would have.", restored_tokens),
            (
                "failed_restores_total",
                "Restore points found on the SSD where neither they nor an earlier one could be used: the prefix was computed.",
                failed_restores,
            ),
            ("aborted_spills_total", "Saves given up because a request took or evicted the slot before its last byte was copied.", aborted_spills),
            ("lookups_total", "Prompts looked up in the index: those the SSD could gain something for.", lookups),
            ("lookup_hits_total", "Lookups that found a restore point worth reading.", lookup_hits),
            ("reads_total", "Prefixes read from the SSD up to a restore point, every record verified.", reads),
            ("shortened_reads_total", "Those of them that lost a record on the way and ended at an earlier restore point.", shortened_restores),
            ("failed_reads_total", "Reads given up: a record was lost and no earlier restore point was of use, or the copy failed.", restore_failures),
            ("restored_strips_total", "KV strips read from the SSD.", restored_strips),
            ("restored_bytes_total", "Bytes read from the SSD into slots.", restored_bytes),
            ("spilled_strips_total", "KV strips saved on the SSD.", spilled_strips),
            ("spilled_checkpoints_total", "GDP checkpoints saved on the SSD.", spilled_checkpoints),
            ("spilled_bytes_total", "Bytes of the records saved on the SSD.", spilled_bytes),
            ("txns_committed_total", "Transactions made durable.", txns_committed),
            ("txns_aborted_total", "Transactions that did not commit: given up, refused for want of room, or failed.", txns_aborted),
            ("txns_refused_total", "Transactions refused: no room within the budget and above the free-space reserve.", txns_refused),
            ("duplicate_records_total", "Records written that the SSD had already; their room is given back.", duplicate_records),
            ("evicted_checkpoints_total", "GDP checkpoints evicted from the SSD.", evicted_checkpoints),
            ("evicted_strips_total", "KV strips evicted from the SSD.", evicted_strips),
            ("evicted_bytes_total", "Bytes evicted from the SSD.", evicted_bytes),
            ("corrupt_records_total", "Records dropped because they failed their check when read, or the drive did not return them.", corrupt_records),
            ("read_errors_total", "Reads that failed; each is tried once more, a record at a time.", read_errors),
            ("write_errors_total", "Writes and flushes that failed.", write_errors),
            ("manifest_rewrites_total", "Times the manifest was rewritten to drop what it no longer needs.", manifest_rewrites),
            ("stale_namespaces_removed_total", "Namespaces of another model, build or configuration emptied to make room.", stale_namespaces_removed),
        ];
        for (kind, series) in [("gauge", &gauges[..]), ("counter", &counters[..])] {
            for (name, help, value) in series {
                let name = format!("sparkplug_ssd_prefix_cache_{name}");
                let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}");
            }
        }
    }
}

/// Reads the counters of the SSD prefix cache of a running engine, from any thread. It does not keep
/// the store open.
#[derive(Clone)]
pub struct SsdMonitor {
    store: WeakSsdPrefixCache,
    pool: Arc<Counters>,
}

impl SsdMonitor {
    /// `None` once the engine is gone.
    pub fn stats(&self) -> Option<SsdPoolStats> {
        let store = self.store.upgrade()?.stats();
        let get = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let c = &self.pool;
        Some(SsdPoolStats {
            restores: get(&c.restores),
            restored_tokens: get(&c.restored_tokens),
            failed_restores: get(&c.failed_restores),
            unsaved_slots: get(&c.unsaved_slots),
            aborted_spills: get(&c.aborted_spills),
            write_rate: get(&c.write_rate),
            store,
        })
    }

    /// Holds saving to this many bytes a second from now on; 0 lifts the limit. At a shutdown nobody else
    /// is served by the wait, and what is not saved by its deadline is lost.
    pub fn set_write_rate(&self, bytes: u64) {
        set(&self.pool.write_rate, bytes);
    }

    /// Whether the engine would save something now if it had nothing else to do. Not the same as an unsaved
    /// slot: one that found no room, or that a failed drive no longer takes, stays unsaved and is no work.
    pub fn has_work(&self) -> bool {
        self.pool.has_work.load(Ordering::Relaxed) || self.pool.retry_now.load(Ordering::Relaxed)
    }

    /// Has the engine try again this often to save what found no room. Until it is told so, such a slot waits
    /// for its next request: the engine of a process that is about to end has no time to lose.
    pub fn retry_every(&self, interval: Duration) {
        set(&self.pool.retry_after, interval.as_millis() as u64);
    }

    /// Has it try once more now, and never again: for the end of a process that called
    /// [`SsdMonitor::retry_every`]. It is done when [`SsdMonitor::has_work`] says so.
    pub fn retry_now(&self) {
        let c = &self.pool;
        if c.retry_after.load(Ordering::Relaxed) > 0 && c.waits_for_room.load(Ordering::Relaxed) {
            c.retry_now.store(true, Ordering::Relaxed);
        }
        // Not before that: a pool that waits for nothing any more is not asked again.
        self.retry_every(Duration::ZERO);
    }

    /// [`SsdPrefixCache::mark`]: take one before a test of the device, for [`SsdMonitor::distrust`] once a
    /// later test fails. `None` once the engine is gone.
    pub fn mark(&self) -> Option<u64> {
        Some(self.store.upgrade()?.mark())
    }

    /// [`SsdPrefixCache::distrust`]: what was saved since `mark` is not to be used again.
    pub fn distrust(&self, mark: u64, timeout: Duration) -> Result<u64, SsdCacheError> {
        let store = self.store.upgrade().ok_or_else(|| SsdCacheError::Io("the engine is gone, and the SSD prefix cache with it".into()))?;
        store.distrust(mark, timeout)
    }
}

// ---- the slots ---------------------------------------------------------------------------------

/// What the pool remembers of a slot between the requests that used it and its spill.
#[derive(Clone, Default)]
struct SlotNote {
    /// Where its memory is, as of its last release.
    view: SpkSlotView,
    /// The policy of the last lease.
    policy: CachePolicy,
    /// Tokens committed.
    len: Position,
    /// Grid positions where a prompt or a response ended. The inner pool may still hold the GDP
    /// checkpoint there as a tail, and a tail alone is not worth writing.
    ends: Vec<Position>,
    /// A finished request left restore points that are not on the SSD.
    unsaved: bool,
    /// The transactions that bring them, while the writer has not answered.
    sent: Vec<Receipt>,
    /// One of them did not commit since the slot was released, and the slot was planned again.
    lost: bool,
    /// Nor did it then: there is no room.
    refused: bool,
}

impl SlotNote {
    fn ended_at(&mut self, at: Position) {
        if at > 0 && !self.ends.contains(&at) {
            self.ends.push(at);
        }
    }

    /// Nothing the slot holds waits to be written.
    fn settle(&mut self) {
        self.unsaved = false;
        self.refused = false;
        self.sent.clear();
        self.ends.clear();
    }
}

struct Ssd {
    /// The slot being written. Before the store in this struct, so that its transaction is aborted
    /// before the store shuts down.
    spill: Option<Spill>,
    cache: SsdPrefixCache,
    min_gain: Position,
    idle_delay: Duration,
    geometry: StateGeometry,
    staging: Staging,
    slots: Vec<SlotNote>,
    /// Slots to write, in the order of their release. A leased slot is never in it.
    queue: VecDeque<SlotId>,
    /// Moves with every call that may change a slot, its own or, by eviction, another one.
    epoch: u64,
    /// A device call failed: nothing is written any more.
    device_failed: bool,
    /// When the last request ended.
    last_request: Instant,
    /// When the write rate allows the next unit.
    not_before: Instant,
    /// Since when a slot waits for room.
    refused: Option<Instant>,
    pictures: Pictures,
    counters: Arc<Counters>,
}

impl Ssd {
    fn note(&mut self, slot: SlotId) -> &mut SlotNote {
        let i = slot as usize;
        if i >= self.slots.len() {
            self.slots.resize_with(i + 1, SlotNote::default);
        }
        &mut self.slots[i]
    }

    fn count_unsaved(&self) {
        set(&self.counters.unsaved_slots, self.slots.iter().filter(|n| n.unsaved).count() as u64);
    }

    /// Passes on what a call of the inner pool returned. After a device error the state of every
    /// slot is in doubt, not only that of the lease: a fork that failed half-way, for one, has
    /// overwritten KV rows of an idle slot that still has its old history. A request that found no memory is no such error:
    /// it asks before it writes, and what the slots say that they hold is there.
    fn checked<T>(&mut self, r: Result<T, StateError>) -> Result<T, StateError> {
        self.device_failed |= matches!(&r, Err(StateError::Backend(e)) if !matches!(e, BackendError::OutOfMemory(_)));
        r
    }

    fn abort_spill(&mut self) {
        if self.spill.take().is_some() {
            add(&self.counters.aborted_spills, 1);
        }
    }

    /// A lease of the inner pool took a slot: its state is about to change.
    fn taken(&mut self, lease: &SlotLease, policy: CachePolicy) {
        let slot = lease.slot;
        if self.spill.as_ref().is_some_and(|s| s.slot == slot) {
            self.abort_spill();
        }
        self.queue.retain(|&s| s != slot);
        let note = self.note(slot);
        note.policy = policy;
        // Whatever the writer still has of it, the next plan looks at the index again.
        note.sent.clear();
        (note.lost, note.refused) = (false, false);
        // Where earlier turns ended, as far as this one continues them.
        note.ends.retain(|&p| p <= lease.restored_to);
        if policy == CachePolicy::Bypass {
            // It starts cold: what the slot held is gone, and nothing of this request is kept.
            note.settle();
        }
    }

    /// The lease is what the engine will see.
    fn started(&mut self, lease: &SlotLease, prompt_len: Position) {
        let grid = self.geometry.checkpoint_grid as Position;
        let note = self.note(lease.slot);
        note.len = lease.restored_to;
        if note.policy == CachePolicy::UseAndStore {
            // Where a repeat of the prompt resumes, and a prompt that goes on from it.
            let repeat = prompt_len.saturating_sub(1);
            note.ended_at(repeat - repeat % grid);
            note.ended_at(prompt_len - prompt_len % grid);
        }
    }

    fn released(&mut self, slot: SlotId, view: SpkSlotView, outcome: Outcome) {
        self.last_request = Instant::now();
        let grid = self.geometry.checkpoint_grid as Position;
        let note = self.note(slot);
        note.view = view;
        if outcome == Outcome::Faulted || view.page_table != 0 {
            // What a fault left is not state. The inner pool drops it too. And rows behind a page table are not where a
            // spill would read them.
            note.settle();
        } else if note.policy == CachePolicy::UseAndStore {
            note.ended_at(note.len - note.len % grid);
            note.unsaved = true;
        }
        // Also after a lease that stores nothing, if it took the slot before the spill got to it:
        // the GDP checkpoints that are still there are those of earlier turns.
        if note.unsaved {
            self.queue.push_back(slot);
            self.counters.has_work.store(true, Ordering::Relaxed);
        }
        self.count_unsaved();
    }

    // ---- restore -------------------------------------------------------------------------------

    /// The deepest restore point worth reading for a prompt of which `ram` tokens are there, and the name
    /// the prompt goes by where it was found.
    fn find<'a>(&self, prompt: &'a [TokenId], drafts: bool, ram: Position) -> Option<(Restore, Filed<'a>)> {
        // The last token of the prompt is always computed: its logits are needed.
        let limit = (prompt.len() as Position).saturating_sub(1);
        let find = |filed: Filed<'a>| Some((self.cache.find(filed.name(), ram, limit, self.min_gain)?, filed));
        let filed = self.pictures.file(prompt.into());
        let bare = (!drafts).then(|| filed.clone().bare());
        let whole = find(filed);
        let other = bare.and_then(find);
        [other, whole].into_iter().flatten().max_by_key(|(found, _)| found.position())
    }

    /// Takes a fresh lease as far as the SSD prefix cache can. If anything fails, the lease stays
    /// what the inner pool made it: the KV rows written by then lie past the end of its history,
    /// and its GDP state was not touched.
    fn restore<P: StatePool>(&mut self, inner: &mut P, prompt: &[TokenId], drafts: bool, lease: &mut SlotLease, backend: &mut dyn Backend) {
        let ram = lease.restored_to;
        let Some((found, filed)) = self.find(prompt, drafts, ram) else { return };
        let deepest = found.position();
        // The rows go into the slot, which has to have memory there: a pool that gives it on demand may have
        // none left, and then the prompt is computed as far as its request gets.
        if let Err(error) = inner.ensure_kv(lease, deepest, backend) {
            tracing::warn!(position = deepest, %error, "SSD prefix cache: no memory in the slot for a restore; the prompt is computed instead");
            return;
        }
        let view = inner.slot_view(lease);
        // Also behind a wrapper that has tables and no pages in its statistics.
        if view.page_table != 0 {
            return;
        }
        let entry = (lease.ring_base + 1) % self.geometry.ring_entries as u32;
        let state = view.ring + entry as u64 * self.geometry.recurrent_bytes;
        let mut slot = SlotSink { backend: &mut *backend, staging: &mut self.staging, view, from: ram, state, start: 0, end: 0 };
        let at = match found.run(filed.name(), &mut slot) {
            Ok(at) => at,
            Err(error) => {
                self.device_failed |= matches!(error, RestoreError::Sink(_));
                add(&self.counters.failed_restores, 1);
                tracing::warn!(position = deepest, %error, "SSD prefix cache: restore failed; the prompt is computed instead");
                return;
            }
        };
        if at < deepest {
            tracing::warn!(position = at, found = deepest, "SSD prefix cache: restored from an earlier restore point; what comes after it is computed");
        }
        // The slot has it all. The inner pool learns of it as it does of a prefill that ended here.
        inner.commit(lease, &prompt[ram as usize..at as usize], at);
        (lease.restored_to, lease.from) = (at, RestoreSource::Ssd);
        lease.shared_prefix = lease.shared_prefix.max(at);
        lease.ring_base = entry;
        add(&self.counters.restores, 1);
        add(&self.counters.restored_tokens, at - ram);
        if let Err(error) = inner.store_checkpoint(lease, at, CheckpointKind::Tail, entry as u8, backend) {
            // The lease does not depend on this copy: it is for later requests.
            self.device_failed = true;
            tracing::warn!(position = at, %error, "SSD prefix cache: the device failed after a restore; nothing more is written");
        }
    }

    /// Adds what the drive has of the prompt, or had, to what the lease says of the prefix cache. The drive is
    /// asked if a whole strip or more of the prompt is not in RAM.
    fn explain(&self, prompt: &[TokenId], lease: &mut SlotLease) {
        let grid = self.geometry.checkpoint_grid as Position;
        let limit = (prompt.len() as Position).saturating_sub(1);
        let Some(known) = lease.known.as_mut().filter(|k| k.cached() / grid < limit / grid) else { return };
        let restored = if lease.from == RestoreSource::Ssd { lease.restored_to } else { 0 };
        let filed = self.pictures.file(prompt[..limit as usize].into());
        for held in [self.cache.held(filed.name()), self.cache.held(filed.clone().bare().name())] {
            // A restore point between two grid positions is the end of a prompt that this one contains.
            known.on_ssd(held.there.max(restored), held.goes_on && held.there >= restored, held.lost, held.sure);
        }
    }

    // ---- spill ---------------------------------------------------------------------------------

    fn maintain<P: StatePool>(&mut self, inner: &P, backend: &mut dyn Backend) -> Option<Duration> {
        self.collect_receipts();
        if self.device_failed || !self.cache.writes_enabled() {
            return self.give_up();
        }
        if self.spill.is_none() && self.queue.is_empty() {
            return self.more();
        }
        let idle = self.last_request.elapsed();
        if idle < self.idle_delay {
            return Some(self.idle_delay - idle);
        }
        let (now, rate) = (Instant::now(), self.counters.write_rate.load(Ordering::Relaxed));
        if rate > 0 && now < self.not_before {
            return Some((self.not_before - now).min(RATE_IS_KEPT));
        }
        let Some(mut spill) = self.spill.take() else {
            if let Some(slot) = self.queue.pop_front() {
                self.spill = self.plan(inner, slot);
                if self.spill.is_none() {
                    self.saved(slot);
                }
            }
            return self.more();
        };
        if spill.epoch != self.epoch {
            // A request on another slot may have evicted this one's GDP checkpoints, or all of it.
            if !spill.is_still_there(inner, &self.pictures) {
                add(&self.counters.aborted_spills, 1);
                self.queue.push_front(spill.slot);
                return self.more();
            }
            spill.epoch = self.epoch;
        }
        let before = spill.bytes;
        let progress = spill.advance(&self.cache, &mut self.staging, backend);
        if rate > 0 {
            self.not_before = now + Duration::from_secs_f64((spill.bytes - before) as f64 / rate as f64);
        }
        match progress {
            Ok(Progress::More) => self.spill = Some(spill),
            Ok(Progress::WriterIsBehind) => {
                self.spill = Some(spill);
                return Some(WRITER_IS_BUSY);
            }
            Ok(Progress::Done) if spill.sent.is_empty() => self.saved(spill.slot),
            Ok(Progress::Done) => self.note(spill.slot).sent = spill.sent,
            Ok(Progress::Lost) => self.lost(spill.slot),
            Err(error) => {
                tracing::error!(slot = spill.slot, %error, "SSD prefix cache: cannot copy out of a slot; nothing more is written");
                self.spill = Some(spill);
                self.device_failed = true;
                return self.give_up();
            }
        }
        self.more()
    }

    /// Nothing is written any more. The slots stay counted as unsaved, which they are.
    fn give_up(&mut self) -> Option<Duration> {
        self.abort_spill();
        self.queue.clear();
        None
    }

    fn more(&self) -> Option<Duration> {
        if self.spill.is_some() || !self.queue.is_empty() {
            return Some(Duration::ZERO);
        }
        self.slots.iter().any(|n| !n.sent.is_empty()).then_some(WRITER_IS_BUSY)
    }

    /// Hears what became of the transactions the writer was given.
    fn collect_receipts(&mut self) {
        for slot in 0..self.slots.len() {
            let sent = &self.slots[slot].sent;
            if sent.is_empty() {
                continue;
            }
            if sent.iter().any(Receipt::refused) {
                self.lost(slot as SlotId);
            } else if sent.iter().all(|r| r.committed() == Some(true)) {
                self.saved(slot as SlotId);
            }
        }
    }

    fn saved(&mut self, slot: SlotId) {
        self.note(slot).settle();
        self.count_unsaved();
    }

    /// A transaction of the slot did not commit. If an eviction, or a record that failed its checks,
    /// took the path it was to extend, a second plan sees the index without it. If there was no room
    /// there is still none, and the slot stays as it is until its next request, or until [`Ssd::retry`].
    fn lost(&mut self, slot: SlotId) {
        let note = self.note(slot);
        note.sent.clear();
        if std::mem::replace(&mut note.lost, true) {
            note.refused = true;
            self.refused.get_or_insert_with(Instant::now);
        } else {
            self.queue.push_back(slot);
        }
    }

    /// Gives what found no room one more try: `now`, or when it has waited for long enough.
    fn retry(&mut self, now: bool) {
        let after = Duration::from_millis(self.counters.retry_after.load(Ordering::Relaxed));
        if !now && (after.is_zero() || self.refused.is_none_or(|since| since.elapsed() < after)) {
            return;
        }
        self.refused = None;
        for (slot, note) in self.slots.iter_mut().enumerate() {
            if std::mem::take(&mut note.refused) {
                self.queue.push_back(slot as SlotId);
            }
        }
    }

    /// Whether [`Ssd::retry`] will have something to do some day.
    fn waits_for_room(&self) -> bool {
        let given_up = self.device_failed || !self.cache.writes_enabled();
        !given_up && self.counters.retry_after.load(Ordering::Relaxed) > 0 && self.slots.iter().any(|note| note.refused)
    }

    /// What of an idle slot is worth writing: the restore points the prefix cache keeps past the
    /// end of a request (turn checkpoints, anchors) and the deepest one, where the next turn
    /// resumes, with the KV strips that lead to them. `None` if there are none.
    fn plan<P: StatePool>(&self, inner: &P, slot: SlotId) -> Option<Spill> {
        let note = self.slots.get(slot as usize)?;
        let grid = self.geometry.checkpoint_grid as Position;
        let mut held = inner.checkpoints(slot);
        held.retain(|c| c.0 > 0);
        let deepest = held.iter().map(|c| c.0).max()?;
        // Off the grid there is only the state before the last token of a prompt.
        let ended = |at: Position| at % grid != 0 || note.ends.contains(&at);
        let kept = |at: Position, kind| matches!(kind, CheckpointKind::Turn | CheckpointKind::Anchor) || at == deepest || ended(at);
        let mut points: Vec<(Position, Dev)> =
            held.into_iter().filter(|&(at, kind, _)| kept(at, kind) && self.cache.fits_path(at)).map(|(at, _, dev)| (at, dev)).collect();
        points.sort_unstable();
        let end = points.last()?.0 as usize;
        let filed = self.pictures.filed(inner, slot, end)?;
        let root = self.cache.root();
        let keys: Vec<Key> = filed.name().chain(root, grid as usize).collect();
        let written = self.cache.present(&keys) as Position * grid;
        Some(Spill {
            slot,
            filed,
            keys,
            root,
            grid,
            view: note.view,
            points: points.into(),
            written,
            next: 0,
            txn: None,
            chunk: None,
            sent: vec![],
            bytes: 0,
            epoch: self.epoch,
        })
    }
}

/// The pictures that the marks in a history stand for. A mark is a number of this process, and the drive outlives it:
/// there a prefix goes by the digests ([`Name`]).
#[derive(Default)]
struct Pictures {
    known: HashMap<TokenId, PictureDigest>,
    order: VecDeque<TokenId>,
}

impl Pictures {
    fn learn(&mut self, id: TokenId, digest: &PictureDigest) {
        if self.known.insert(id, *digest).is_none() {
            self.order.push_back(id);
            if self.order.len() > MARKS_KEPT {
                self.order.pop_front().map(|oldest| self.known.remove(&oldest));
            }
        }
    }

    /// What `tokens` are filed under, up to the first picture that nobody knows any more. A text is its tokens.
    fn file<'a>(&self, mut tokens: Cow<'a, [TokenId]>) -> Filed<'a> {
        let mut pictures: Vec<PictureRun> = vec![];
        let Some(first) = tokens.iter().position(|&id| mark_of(id).is_some()) else { return Filed { tokens, pictures } };
        let mut end = tokens.len();
        let ids = tokens.to_mut();
        // The mark before this one, if it is that of its neighbour.
        let mut before = None;
        for (at, id) in ids.iter_mut().enumerate().skip(first) {
            let here = mark_of(*id).map(|_| *id);
            if let Some(run) = here.filter(|_| here == before).and(pictures.last_mut()) {
                run.0.end = at + 1;
            } else if let Some(id) = here {
                let Some(digest) = self.known.get(&id) else {
                    end = at;
                    break;
                };
                pictures.push((at..at + 1, *digest));
            }
            if let (Some(_), Some((_, digest))) = (here, pictures.last()) {
                // As much of the digest as an id can hold. The key has all of it.
                *id = mark(u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]));
            }
            before = here;
        }
        ids.truncate(end);
        Filed { tokens, pictures }
    }

    /// What the first `end` tokens of a slot are filed under, if it has that many.
    fn filed<P: StatePool>(&self, inner: &P, slot: SlotId, end: usize) -> Option<Filed<'static>> {
        let mut tokens = inner.history(slot);
        if tokens.len() < end {
            return None;
        }
        tokens.truncate(end);
        let filed = self.file(tokens.into());
        if filed.tokens.len() < end {
            return None;
        }
        Some(if inner.drafted(slot) < end as Position { filed.bare() } else { filed })
    }
}

/// What a prefix is filed under: what a [`Name`] borrows.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Filed<'a> {
    tokens: Cow<'a, [TokenId]>,
    pictures: Vec<PictureRun>,
}

impl Filed<'_> {
    fn name(&self) -> Name<'_> {
        Name::new(&self.tokens, &self.pictures)
    }

    /// The name on the drive of a prefix without the drafter's KV rows: its tokens, the first with the top bit
    /// flipped, which no token of a vocabulary has set, nor a mark.
    fn bare(mut self) -> Self {
        if let Some(first) = self.tokens.to_mut().first_mut() {
            *first ^= 1 << 31;
        }
        self
    }
}

// ---- copies ------------------------------------------------------------------------------------

/// KV strips on their way between a slot and their records, in host memory.
///
/// A record holds one strip, layer after layer; the KV arena holds one layer, position after
/// position. Gathered here layer by layer, the same layer of neighbouring strips is one range of the
/// arena: a batch takes two backend calls per KV layer, however many strips it has, and each call
/// waits for the device.
///
/// A batch is a number of positions from the start of a strip on. Where a prompt ended, its last
/// strip is a short one: only the positions it has are copied, in either direction. What lies past
/// them here is of another batch, and past them in the slot, of whatever came after that prompt.
struct Staging {
    bytes: Vec<u8>,
    /// Strips it holds.
    capacity: usize,
    stride: usize,
    layers: usize,
    row_bytes: usize,
    key_bytes: usize,
}

impl Staging {
    fn new(g: &StateGeometry, bytes: u64) -> Staging {
        let (stride, layers, row_bytes, key_bytes) = (g.checkpoint_grid as usize, g.kv_layers as usize, g.kv_row_bytes as usize, g.index_key_bytes as usize);
        let strip = layers * stride * (row_bytes + key_bytes);
        let capacity = staging_strips(bytes, strip as u64) as usize;
        Staging { bytes: vec![0; capacity * strip], capacity, stride, layers, row_bytes, key_bytes }
    }

    /// The KV rows and the indexer keys of one layer, of all the strips.
    fn layer(&mut self, layer: usize) -> (&mut [u8], &mut [u8]) {
        let positions = self.capacity * self.stride;
        let bytes = positions * (self.row_bytes + self.key_bytes);
        self.bytes[layer * bytes..(layer + 1) * bytes].split_at_mut(positions * self.row_bytes)
    }

    /// Gathers `n` positions of a slot from `start` on.
    fn copy_from_slot(&mut self, view: &SpkSlotView, start: Position, n: usize, backend: &mut dyn Backend) -> Result<(), BackendError> {
        let (row, key) = (self.row_bytes, self.key_bytes);
        for l in 0..self.layers {
            let (rows, keys) = self.layer(l);
            backend.read(view.kv_rows[l] + start * row as u64, &mut rows[..n * row])?;
            backend.read(view.index_keys[l] + start * key as u64, &mut keys[..n * key])?;
        }
        Ok(())
    }

    /// Writes the `n` gathered positions into a slot from `start` on, except those below `from`.
    fn copy_to_slot(&mut self, view: &SpkSlotView, start: Position, from: Position, n: usize, backend: &mut dyn Backend) -> Result<(), BackendError> {
        let (row, key) = (self.row_bytes, self.key_bytes);
        let skip = (from.saturating_sub(start) as usize).min(n);
        let at = start + skip as Position;
        for l in 0..self.layers {
            let (rows, keys) = self.layer(l);
            backend.write(view.kv_rows[l] + at * row as u64, &rows[skip * row..n * row])?;
            backend.write(view.index_keys[l] + at * key as u64, &keys[skip * key..n * key])?;
        }
        Ok(())
    }

    /// Where the parts of the first `n` positions of strip `i` are, here and in the state bytes of its
    /// record: for every KV layer its KV rows, then its indexer keys.
    fn parts(&self, i: usize, n: usize) -> impl Iterator<Item = (Range<usize>, Range<usize>)> {
        let (capacity, rows, keys) = (self.capacity, self.stride * self.row_bytes, self.stride * self.key_bytes);
        let (some_rows, some_keys) = (n * self.row_bytes, n * self.key_bytes);
        (0..self.layers).flat_map(move |l| {
            let (here, there) = (l * capacity * (rows + keys), l * (rows + keys));
            let (here_rows, here_keys) = (here + i * rows, here + capacity * rows + i * keys);
            [(here_rows..here_rows + some_rows, there..there + some_rows), (here_keys..here_keys + some_keys, there + rows..there + rows + some_keys)]
        })
    }

    fn strip_to_record(&self, i: usize, n: usize, state: &mut [u8]) {
        for (here, there) in self.parts(i, n) {
            state[there].copy_from_slice(&self.bytes[here]);
        }
    }

    fn strip_from_record(&mut self, i: usize, n: usize, state: &[u8]) {
        for (here, there) in self.parts(i, n) {
            self.bytes[here].copy_from_slice(&state[there]);
        }
    }
}

/// Puts what a restore delivers into the slot of a fresh lease.
struct SlotSink<'a> {
    backend: &'a mut dyn Backend,
    staging: &'a mut Staging,
    view: SpkSlotView,
    /// The KV rows below this position are the lease's already.
    from: Position,
    /// The ring entry the GDP state goes to.
    state: Dev,
    /// The positions gathered: from the start of a strip to the end of one.
    start: Position,
    end: Position,
}

impl SlotSink<'_> {
    fn flush(&mut self) -> Result<(), String> {
        let (start, n) = (self.start, (self.end - self.start) as usize);
        self.start = self.end;
        self.staging.copy_to_slot(&self.view, start, self.from, n, self.backend).map_err(|e| e.to_string())
    }
}

impl RestoreSink for SlotSink<'_> {
    fn strip(&mut self, position: u64, state: &[u8]) -> Result<(), String> {
        let stride = self.staging.stride;
        if (self.end - self.start) as usize == self.staging.capacity * stride {
            self.flush()?;
        }
        let first = strip_start(position, stride as u64);
        if self.start == self.end {
            self.start = first;
        }
        self.staging.strip_from_record((first - self.start) as usize / stride, (position - first) as usize, state);
        self.end = position;
        Ok(())
    }

    fn checkpoint(&mut self, _position: u64, state: &[u8]) -> Result<(), String> {
        self.flush()?;
        self.backend.write(self.state, state).map_err(|e| e.to_string())
    }
}

/// An idle slot on its way to the SSD.
struct Spill {
    slot: SlotId,
    /// Its history up to the deepest restore point, as it is filed ([`Pictures::filed`]).
    filed: Filed<'static>,
    /// The prefix key of every grid position of it.
    keys: Vec<Key>,
    root: Key,
    grid: Position,
    view: SpkSlotView,
    /// The restore points still to write, ascending, and where their GDP state is.
    points: VecDeque<(Position, Dev)>,
    /// The grid position up to which the KV strips of the path are in the index or on their way there.
    written: Position,
    /// The transaction of the first of `points`, up to where it has brought the path, and the chunk
    /// being filled for it.
    next: Position,
    txn: Option<SpillTxn>,
    chunk: Option<Chunk>,
    /// The transactions of the restore points before it.
    sent: Vec<Receipt>,
    /// What the records copied so far take on the drive.
    bytes: u64,
    /// [`Ssd::epoch`] when the slot was last known to hold all this.
    epoch: u64,
}

enum Progress {
    More,
    WriterIsBehind,
    /// The writer has everything.
    Done,
    /// The writer could not take a transaction, or has given one up.
    Lost,
}

impl Spill {
    /// The key of the node at `at`, on the grid or not.
    fn node(&self, at: Position) -> Key {
        let past = at % self.grid;
        let above = match (at / self.grid) as usize {
            0 => self.root,
            strips => self.keys[strips - 1],
        };
        if past == 0 {
            above
        } else {
            self.filed.name().link(&above, (at - past) as usize..at as usize)
        }
    }

    fn is_still_there<P: StatePool>(&self, inner: &P, pictures: &Pictures) -> bool {
        let held = inner.checkpoints(self.slot);
        self.points.iter().all(|&(at, dev)| held.iter().any(|c| c.0 == at && c.2 == dev))
            && pictures.filed(inner, self.slot, self.filed.tokens.len()).as_ref() == Some(&self.filed)
    }

    /// The chunk being filled, if another record of `kind` fits, or a fresh one. `None` while the
    /// writer has them all.
    fn chunk_for(&mut self, kind: Kind, cache: &SsdPrefixCache) -> Option<Chunk> {
        match self.chunk.take() {
            Some(chunk) if chunk.fits(kind) => return Some(chunk),
            Some(full) => {
                if let Some(txn) = &mut self.txn {
                    txn.submit(full);
                }
            }
            None => {}
        }
        cache.chunk()
    }

    /// One unit: a batch of KV strips, or one GDP checkpoint. One transaction per restore point,
    /// with the KV strips that no earlier one brought.
    fn advance(&mut self, cache: &SsdPrefixCache, staging: &mut Staging, backend: &mut dyn Backend) -> Result<Progress, BackendError> {
        let grid = self.grid;
        if self.txn.is_none() {
            // Written by an earlier run, or from another slot that shares the prefix.
            while self.points.front().is_some_and(|p| cache.has_checkpoint(&self.node(p.0))) {
                self.points.pop_front();
            }
        }
        let Some(&(at, state)) = self.points.front() else { return Ok(Progress::Done) };
        // The writer has given this one up, or one that it hangs from.
        if self.txn.as_ref().is_some_and(SpillTxn::refused) || self.sent.iter().any(Receipt::refused) {
            return Ok(Progress::Lost);
        }
        if self.txn.is_none() {
            // Below the last KV strip that is there. If they all are, the GDP checkpoint hangs on its
            // own node, and one off the grid brings the strip that leads to it.
            self.next = self.written.min(at - at % grid);
            self.txn = cache.begin_sized(self.node(self.next), cache.layout().path_bytes(self.next, at));
            if self.txn.is_none() {
                return Ok(Progress::WriterIsBehind);
            }
        }
        if self.next < at {
            let Some(mut chunk) = self.chunk_for(Kind::Kv, cache) else { return Ok(Progress::WriterIsBehind) };
            let first = self.next;
            let batch = staging.capacity.min(chunk.room(Kind::Kv)) as Position * grid;
            let n = (at - first).min(batch);
            let before = chunk.bytes();
            staging.copy_from_slot(&self.view, first, n as usize, backend)?;
            for (i, start) in (first..first + n).step_by(grid as usize).enumerate() {
                let end = (start + grid).min(at);
                let Some(payload) = chunk.push(Kind::Kv, self.node(end), self.node(start), end) else { break };
                let (ids, state) = payload.split_at_mut(grid as usize * 4);
                for (b, t) in ids.chunks_exact_mut(4).zip(&self.filed.tokens[start as usize..end as usize]) {
                    b.copy_from_slice(&t.to_le_bytes());
                }
                staging.strip_to_record(i, (end - start) as usize, state);
                self.next = end;
            }
            self.written = self.written.max(self.next - self.next % grid);
            self.bytes += chunk.bytes() - before;
            self.chunk = Some(chunk);
            return Ok(Progress::More);
        }
        let Some(mut chunk) = self.chunk_for(Kind::Checkpoint, cache) else { return Ok(Progress::WriterIsBehind) };
        let before = chunk.bytes();
        if let Some(payload) = chunk.push(Kind::Checkpoint, self.node(at), self.node(strip_start(at, grid)), at) {
            backend.read(state, payload)?;
        }
        self.bytes += chunk.bytes() - before;
        let Some(mut txn) = self.txn.take() else { return Ok(Progress::Lost) };
        txn.submit(chunk);
        match txn.commit() {
            Some(receipt) => self.sent.push(receipt),
            None => return Ok(Progress::Lost),
        }
        self.points.pop_front();
        Ok(if self.points.is_empty() { Progress::Done } else { Progress::More })
    }
}

//! A driver for `SsdStatePool`: enough of an engine to use a state pool exactly as the engine does,
//! with a stand-in for the model.
//!
//! Every byte the stand-in leaves in a slot — KV row, indexer key, GDP state — is a function of the
//! tokens up to its position. So the driver can tell whether a slot holds exactly the state of its
//! history, whoever put it there: a prefill pass, the prefix cache in RAM or the drive. It checks
//! that for every lease and after every request, and it checks every record on the drive against the
//! layout ADR-008 gives.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use sparkplug_core::arch::{PrefillFp8, StateGeometry};
use sparkplug_core::backend::{Backend, Buf, BufSlice, DemandMemoryStats, Dev, DeviceCaps, GraphId, KernelCall, MemClass, SpkSlotView};
use sparkplug_core::engine::RouterConfig;
use sparkplug_core::error::{BackendError, StateError};
use sparkplug_core::ids::{ArchId, Position, RecipeId, SlotId, TokenId};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::state::{CachePolicy, CheckpointKind, HostStatePool, Outcome, PoolConfig, SlotLease, StatePool};
use sparkplug_core::telemetry::RestoreSource;
use sparkplug_core::testing::DemandBackend;
use sparkplug_core::weights::HostRegion;

use sparkplug_ssd_cache::format::{segment_file_name, strip_start, RECORD_HEADER_BYTES};
use sparkplug_ssd_cache::key::{chain, key_of};
use sparkplug_ssd_cache::pool::namespace;
use sparkplug_ssd_cache::sim::SimFs;
use sparkplug_ssd_cache::testing::Rng;
use sparkplug_ssd_cache::{Entry, Key, Kind, Namespace, SsdCacheConfig, SsdCacheError, SsdPoolStats, SsdPrefixCache, SsdStatePool};

pub const DIR: &str = "/ssd";
pub const GRID: Position = 64;
pub const WAIT: Duration = Duration::from_secs(60);

// ---- the model ---------------------------------------------------------------------------------

pub fn geometry() -> StateGeometry {
    // A GDP state that is no whole number of anything.
    StateGeometry { kv_layers: 2, kv_row_bytes: 72, index_key_bytes: 20, recurrent_bytes: 5_000, checkpoint_grid: 64, ring_entries: 4 }
}

/// The digest of a prefix and one more token.
pub fn extend(digest: u64, token: TokenId) -> u64 {
    Rng::new(digest ^ token as u64).next_u64()
}

/// One digest per prefix: `[p]` covers the tokens before position `p`.
pub fn digests(tokens: &[TokenId]) -> Vec<u64> {
    let mut out = Vec::with_capacity(tokens.len() + 1);
    out.push(0x5350_4152_4b21);
    for &t in tokens {
        out.push(extend(out[out.len() - 1], t));
    }
    out
}

pub fn bytes_of(digest: u64, part: u64, out: &mut [u8]) {
    let mut rng = Rng::new(digest ^ (part + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for chunk in out.chunks_mut(8) {
        chunk.copy_from_slice(&rng.next_u64().to_le_bytes()[..chunk.len()]);
    }
}

/// What the KV arena of one layer holds for the positions `[from, to)`: the KV rows, and the
/// indexer keys. A row depends on every token up to its own.
pub fn rows_of(g: &StateGeometry, digests: &[u64], layer: usize, from: Position, to: Position) -> (Vec<u8>, Vec<u8>) {
    let (row, key) = (g.kv_row_bytes as usize, g.index_key_bytes as usize);
    let after = &digests[from as usize + 1..=to as usize];
    let (mut rows, mut keys) = (vec![0; after.len() * row], vec![0; after.len() * key]);
    for (i, &d) in after.iter().enumerate() {
        bytes_of(d, 1 + 2 * layer as u64, &mut rows[i * row..(i + 1) * row]);
        bytes_of(d, 2 + 2 * layer as u64, &mut keys[i * key..(i + 1) * key]);
    }
    (rows, keys)
}

/// The GDP state after the first `at` tokens. A cold start has zeros.
pub fn state_of(g: &StateGeometry, digests: &[u64], at: Position) -> Vec<u8> {
    let mut out = vec![0; g.recurrent_bytes as usize];
    if at > 0 {
        bytes_of(digests[at as usize], 0, &mut out);
    }
    out
}

/// `n` tokens of stream `id`: streams share no token.
pub fn stream(id: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| id * 100_000 + i).collect()
}

pub fn cat(parts: &[&[TokenId]]) -> Vec<TokenId> {
    parts.concat()
}

// ---- the device --------------------------------------------------------------------------------

/// In such pieces a device with memory on demand gives it.
const MEMORY_CHUNK: u64 = 1_024;

/// The reference backend, which also remembers what the host transferred and fails a chosen call.
pub struct Device {
    pub inner: DemandBackend<ReferenceBackend>,
    /// Whether the slots get their memory on demand.
    on_demand: bool,
    /// `(address, bytes)` of every host write and every host read.
    pub written: Vec<(Dev, u64)>,
    pub read: Vec<(Dev, u64)>,
    /// Host writes, host reads and copies until one fails.
    pub fail_in: Option<u64>,
}

impl Device {
    pub fn new() -> Device {
        Device { inner: DemandBackend::new(ReferenceBackend::new(), MEMORY_CHUNK, u64::MAX), on_demand: false, written: vec![], read: vec![], fail_in: None }
    }

    /// Gives the slots memory on demand, `bytes` of it and no more.
    pub fn with_memory(bytes: u64) -> Device {
        Device { inner: DemandBackend::new(ReferenceBackend::new(), MEMORY_CHUNK, bytes), on_demand: true, ..Device::new() }
    }

    pub fn transfer(&mut self) -> Result<(), BackendError> {
        match &mut self.fail_in {
            Some(0) => {
                self.fail_in = None;
                Err(BackendError::Device("injected".into()))
            }
            Some(n) => {
                *n -= 1;
                Ok(())
            }
            None => Ok(()),
        }
    }

    pub fn peek(&self, at: Dev, bytes: u64) -> Vec<u8> {
        self.inner.inner.mem().read(at, bytes as usize).unwrap()
    }
}

impl Backend for Device {
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn alloc_demand(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        if self.on_demand {
            self.inner.alloc_demand(bytes, class)
        } else {
            self.inner.alloc(bytes, class)
        }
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
        if self.on_demand {
            self.inner.demand_memory_stats()
        } else {
            DemandMemoryStats::default()
        }
    }
    fn free(&mut self, buf: Buf) {
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.transfer()?;
        self.inner.copy(dst, src)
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
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.transfer()?;
        self.written.push((dst, data.len() as u64));
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.transfer()?;
        self.read.push((src, out.len() as u64));
        self.inner.read(src, out)
    }
}

// ---- the engine --------------------------------------------------------------------------------

#[derive(Clone)]
pub struct Setup {
    pub geometry: StateGeometry,
    pub pool: PoolConfig,
    pub anchor_interval: u32,
    /// Rows of a prefill pass.
    pub max_rows: u32,
    /// Bytes of the inner pool's RAM tier.
    pub ram_tier: u64,
    /// Bytes there are for the KV rows and indexer keys of all slots, which get them on demand. `None`: every slot has its
    /// own from the start.
    pub memory: Option<u64>,
    pub ssd: SsdCacheConfig,
}

impl Default for Setup {
    fn default() -> Self {
        let geometry = geometry();
        Setup {
            geometry,
            pool: PoolConfig { slots: 2, capacity_tokens: 2_048, checkpoint_budget: 32 * geometry.recurrent_bytes, turn_keep: 8 },
            anchor_interval: 4_096,
            max_rows: 8_192,
            ram_tier: 0,
            memory: None,
            ssd: SsdCacheConfig {
                budget_bytes: 64 << 20,
                min_free_bytes: 0,
                segment_bytes: 1 << 20,
                chunk_bytes: 128 << 10,
                read_buffer_bytes: 256 << 10,
                hash_threads: 2,
                idle_delay: Duration::ZERO,
                staging_bytes: 64 << 10,
                ..SsdCacheConfig::default()
            },
        }
    }
}

/// Whether a KV layer is the drafter's: the last of several.
fn is_drafters(g: &StateGeometry, layer: usize) -> bool {
    layer > 0 && layer + 1 == g.kv_layers as usize
}

/// Set in the first token id of a prefix that is filed without the drafter's KV rows.
const BARE: TokenId = 1 << 31;

/// The name such a prefix has on the drive.
pub fn bare(tokens: &[TokenId]) -> Vec<TokenId> {
    let mut name = tokens.to_vec();
    name.iter_mut().take(1).for_each(|first| *first |= BARE);
    name
}

/// The tokens a prefix key stands for: a sequence, and how many of them.
pub type Paths = HashMap<Key, (Arc<Vec<TokenId>>, Position)>;

/// Enough of an engine to use a pool exactly as the engine does.
pub struct Engine {
    pub setup: Setup,
    pub fs: SimFs,
    pub device: Device,
    pub pool: SsdStatePool<HostStatePool>,
    /// Where the memory of each slot is, once a lease showed it.
    pub views: Vec<Option<SpkSlotView>>,
    pub paths: Paths,
    /// Records a test damaged: they may be unreadable. What can be read must still be right.
    pub damaged: HashSet<(Kind, Key)>,
    /// Whether the requests from now on draft. One that does not leaves rubbish for the drafter's KV rows.
    pub drafts: bool,
}

/// A request between `acquire` and `release`.
pub struct Request {
    pub lease: SlotLease,
    pub prompt_len: Position,
    /// The prompt, and what was decoded.
    pub tokens: Vec<TokenId>,
    pub digests: Vec<u64>,
    /// Positions the slot has state for.
    pub len: Position,
    pub restored: Position,
    pub ring_base: u32,
    pub drafts: bool,
}

impl Engine {
    pub fn new() -> Engine {
        Engine::with(Setup::default())
    }

    pub fn with(setup: Setup) -> Engine {
        Engine::on(SimFs::new(), setup)
    }

    pub fn on(fs: SimFs, setup: Setup) -> Engine {
        Engine::try_on(fs, setup).unwrap()
    }

    pub fn try_on(fs: SimFs, setup: Setup) -> Result<Engine, SsdCacheError> {
        let mut device = setup.memory.map_or_else(Device::new, Device::with_memory);
        let (cache, _) = SsdPrefixCache::open_on(Arc::new(fs.clone()), Path::new(DIR), &names(&setup.geometry), setup.ssd.clone())?;
        let inner = HostStatePool::new(setup.geometry, setup.pool, &mut device).unwrap().with_policy(setup.anchor_interval, 0.5);
        let inner = inner.with_ram_tier(setup.ram_tier, &mut device).unwrap();
        let pool = SsdStatePool::new(inner, cache, &setup.ssd)?;
        let views = vec![None; setup.pool.slots as usize];
        Ok(Engine { views, setup, fs, device, pool, paths: Paths::new(), damaged: HashSet::new(), drafts: true })
    }

    /// Stops this engine and starts another one on the same drive, with nothing in RAM.
    pub fn restart(self) -> Engine {
        let (fs, setup) = (self.fs.clone(), self.setup.clone());
        self.restart_on(fs, setup)
    }

    /// Stops this engine and starts one on another drive or with another configuration.
    pub fn restart_on(self, fs: SimFs, setup: Setup) -> Engine {
        let (paths, damaged) = (self.paths.clone(), self.damaged.clone());
        drop(self);
        Engine { paths, damaged, ..Engine::on(fs, setup) }
    }

    pub fn cache(&self) -> &SsdPrefixCache {
        self.pool.cache().unwrap()
    }

    pub fn ssd(&self) -> SsdPoolStats {
        self.pool.monitor().unwrap().stats().unwrap()
    }

    /// Learns the prefix keys of `tokens`: at every grid position, and at their end.
    pub fn learn(&mut self, tokens: &[TokenId]) {
        self.learn_name(tokens);
        self.learn_name(&bare(tokens));
    }

    fn learn_name(&mut self, tokens: &[TokenId]) {
        let root = self.cache().root();
        let all = key_of(root, tokens, GRID as usize);
        if all == root || self.paths.contains_key(&all) {
            return;
        }
        let shared = Arc::new(tokens.to_vec());
        for (i, key) in chain(root, tokens, GRID as usize).enumerate() {
            self.paths.entry(key).or_insert_with(|| (shared.clone(), (i as Position + 1) * GRID));
        }
        self.paths.insert(all, (shared, tokens.len() as Position));
    }

    /// Restoring. The lease holds exactly the state of the prefix it says it restored.
    pub fn acquire(&mut self, prompt: &[TokenId], policy: CachePolicy) -> Result<Request, StateError> {
        self.learn(prompt);
        // Prefill ends before the last token, and the state there is kept.
        self.learn(&prompt[..prompt.len() - 1]);
        let drafts = self.drafts;
        let before = self.ssd().restores;
        let lease = self.pool.acquire_for(prompt, policy, drafts, &mut self.device)?;
        let (view, at) = (self.pool.slot_view(&lease), lease.restored_to);
        self.views[lease.slot as usize] = Some(view);
        assert_eq!((lease.from == RestoreSource::Nothing, lease.from == RestoreSource::Ssd), (at == 0, self.ssd().restores > before), "{lease:?}");
        assert!(at < prompt.len() as Position && lease.shared_prefix >= at, "{lease:?}");
        assert_eq!(self.pool.history(lease.slot), prompt[..at as usize], "the history of a fresh lease is what it restored");
        self.check_slot(lease.slot);
        let (g, digests) = (self.setup.geometry, digests(prompt));
        let state = self.device.peek(view.ring + lease.ring_base as u64 * g.recurrent_bytes, g.recurrent_bytes);
        assert!(state == state_of(&g, &digests, at), "the GDP state of the lease is not the state after {at} tokens");
        let ring_base = lease.ring_base;
        let mut r = Request { lease, prompt_len: prompt.len() as Position, tokens: prompt.to_vec(), digests, len: at, restored: at, ring_base, drafts };
        if r.len + 1 == r.prompt_len {
            self.prefilled(&mut r)?;
        }
        Ok(r)
    }

    pub fn write_rows(&mut self, r: &Request, to: Position) -> Result<(), BackendError> {
        let (g, view) = (self.setup.geometry, self.views[r.lease.slot as usize].unwrap());
        for l in 0..g.kv_layers as usize {
            let (mut rows, mut keys) = rows_of(&g, &r.digests, l, r.len, to);
            if is_drafters(&g, l) && !r.drafts {
                rows.fill(0xBB);
                keys.fill(0xBB);
            }
            self.device.write(view.kv_rows[l] + r.len * g.kv_row_bytes as u64, &rows)?;
            self.device.write(view.index_keys[l] + r.len * g.index_key_bytes as u64, &keys)?;
        }
        Ok(())
    }

    /// The GDP state moves to the next ring entry.
    pub fn write_state(&mut self, r: &mut Request, to: Position) -> Result<(), BackendError> {
        let (g, view) = (self.setup.geometry, self.views[r.lease.slot as usize].unwrap());
        r.ring_base = (r.ring_base + 1) % g.ring_entries as u32;
        self.device.write(view.ring + r.ring_base as u64 * g.recurrent_bytes, &state_of(&g, &r.digests, to))
    }

    /// One prefill pass. Prefill ends before the prompt's last token. Returns whether there was one
    /// to do.
    pub fn pass(&mut self, r: &mut Request) -> Result<bool, StateError> {
        let end = r.prompt_len - 1;
        if r.len >= end {
            return Ok(false);
        }
        let g = self.setup.geometry;
        let max = (end - r.len).min(self.setup.max_rows as Position) as u32;
        let rows = self.pool.prefill_pass_rows(&r.lease, r.len, max).clamp(1, max);
        let to = r.len + rows as Position;
        self.pool.ensure_kv(&r.lease, to, &mut self.device)?;
        self.write_rows(r, to)?;
        let wanted = self.pool.wanted_checkpoints(&r.lease, r.len, rows).positions(r.len);
        for (k, &at) in wanted.iter().enumerate() {
            self.device.write(self.pool.checkpoint_staging() + k as u64 * g.recurrent_bytes, &state_of(&g, &r.digests, at))?;
        }
        self.write_state(r, to)?;
        self.pool.absorb_checkpoints(&mut r.lease, &wanted, &mut self.device)?;
        self.pool.commit(&mut r.lease, &r.tokens[r.len as usize..to as usize], to);
        r.len = to;
        if r.len == end {
            self.prefilled(r)?;
        }
        Ok(true)
    }

    /// The state before the prompt's last token is kept, on the grid or not.
    pub fn prefilled(&mut self, r: &mut Request) -> Result<(), StateError> {
        if r.lease.restored_to < r.len {
            self.pool.store_checkpoint(&mut r.lease, r.len, CheckpointKind::Turn, r.ring_base as u8, &mut self.device)?;
        }
        Ok(())
    }

    /// One decode step after the prefill: the last token goes in, `next` comes out.
    pub fn step(&mut self, r: &mut Request, next: TokenId) -> Result<(), StateError> {
        let to = r.len + 1;
        self.pool.ensure_kv(&r.lease, to, &mut self.device)?;
        self.write_rows(r, to)?;
        self.write_state(r, to)?;
        self.pool.commit(&mut r.lease, &[r.tokens[r.len as usize]], to);
        r.len = to;
        if to % GRID == 0 {
            self.pool.store_checkpoint(&mut r.lease, to, CheckpointKind::Tail, r.ring_base as u8, &mut self.device)?;
        }
        r.tokens.push(next);
        r.digests.push(extend(r.digests[r.digests.len() - 1], next));
        Ok(())
    }

    pub fn release(&mut self, r: Request, outcome: Outcome) {
        self.learn(&r.tokens[..r.len as usize]);
        self.pool.release_with_backend(r.lease, outcome, &mut self.device);
        self.check();
    }

    /// Prefills and decodes the whole request, and releases its slot.
    pub fn finish(&mut self, mut r: Request, response: &[TokenId], outcome: Outcome) {
        while self.pass(&mut r).unwrap() {}
        for &t in response {
            self.step(&mut r, t).unwrap();
        }
        self.release(r, outcome);
    }

    /// One request from start to end; returns the position it resumed at.
    pub fn run(&mut self, prompt: &[TokenId], response: &[TokenId], policy: CachePolicy) -> Position {
        let r = self.acquire(prompt, policy).unwrap();
        let restored = r.restored;
        self.finish(r, response, Outcome::Ok);
        restored
    }

    pub fn request(&mut self, prompt: &[TokenId], response: &[TokenId]) -> Position {
        self.run(prompt, response, CachePolicy::UseAndStore)
    }

    pub fn unit(&mut self) -> Option<Duration> {
        self.pool.maintain(&mut self.device)
    }

    /// All the idle work there is, on the drive when this returns. Returns the units it took.
    pub fn idle(&mut self) -> usize {
        let started = Instant::now();
        let mut units = 0;
        while let Some(wait) = self.unit() {
            assert!(started.elapsed() < WAIT, "idle work without end");
            std::thread::sleep(wait);
            units += 1;
        }
        assert!(self.cache().flush(WAIT));
        self.audit();
        units
    }

    /// The restore points on the drive, by position.
    pub fn restore_points(&self) -> Vec<Position> {
        let mut at: Vec<Position> = self.cache().entries().iter().filter(|e| e.kind == Kind::Checkpoint).map(|e| e.position).collect();
        at.sort_unstable();
        at
    }

    /// Every KV row, indexer key and GDP checkpoint of a slot is the state of its history, the drafter's rows and
    /// keys as far as the pool says that they are there.
    pub fn check_slot(&self, slot: SlotId) {
        let Some(view) = self.views[slot as usize] else { return };
        let g = self.setup.geometry;
        let history = self.pool.history(slot);
        let (digests, len) = (digests(&history), history.len() as Position);
        for l in 0..g.kv_layers as usize {
            let (rows, keys) = rows_of(&g, &digests, l, 0, if is_drafters(&g, l) { self.pool.drafted(slot) } else { len });
            assert!(self.device.peek(view.kv_rows[l], rows.len() as u64) == rows, "KV rows of slot {slot}, layer {l}, are not those of its {len} tokens");
            assert!(
                self.device.peek(view.index_keys[l], keys.len() as u64) == keys,
                "indexer keys of slot {slot}, layer {l}, are not those of its {len} tokens"
            );
        }
        for (at, kind, dev) in self.pool.checkpoints(slot) {
            assert!(at <= len, "slot {slot}: a checkpoint at {at} of {len} tokens");
            assert!(self.device.peek(dev, g.recurrent_bytes) == state_of(&g, &digests, at), "slot {slot}: the {kind:?} checkpoint at {at} holds another state");
        }
    }

    pub fn check(&self) {
        (0..self.views.len() as SlotId).for_each(|slot| self.check_slot(slot));
    }

    /// Every record on the drive holds the state its prefix key stands for, laid out as the ADR
    /// says: 64 token ids, then for every KV layer 64 KV rows and 64 indexer keys; or a GDP state.
    /// Where a prompt ended there are fewer tokens, rows and keys, and zeros in place of the others:
    /// whatever the slot had there belongs to another prefix. The last layer, the drafter's, counts for nothing in
    /// a prefix filed without it.
    pub fn audit(&self) {
        self.cache().check().unwrap();
        for e in self.cache().entries() {
            self.audit_record(&e);
        }
    }

    pub fn audit_record(&self, e: &Entry) {
        let g = self.setup.geometry;
        let payload = match self.cache().read(e.kind, &e.key) {
            Ok(payload) => payload,
            Err(_) if self.damaged.contains(&(e.kind, e.key)) => return,
            Err(err) => panic!("{} at {}: {err}", e.kind.name(), e.position),
        };
        let (tokens, at) = self.paths.get(&e.key).unwrap_or_else(|| panic!("a {} at {} of a prefix nobody asked for", e.kind.name(), e.position));
        assert_eq!(e.position, *at);
        let bare = tokens[0] & BARE != 0;
        let digests = digests(&[&[tokens[0] & !BARE], &tokens[1..*at as usize]].concat());
        let want = match e.kind {
            Kind::Checkpoint => state_of(&g, &digests, *at),
            Kind::Kv => {
                let from = strip_start(*at, GRID);
                let whole = |mut bytes: Vec<u8>, each: u32| {
                    bytes.resize(GRID as usize * each as usize, 0);
                    bytes
                };
                let mut want = whole(tokens[from as usize..*at as usize].iter().flat_map(|t| t.to_le_bytes()).collect(), 4);
                for l in (0..g.kv_layers as usize).filter(|&l| !(bare && is_drafters(&g, l))) {
                    let (rows, keys) = rows_of(&g, &digests, l, from, *at);
                    want.extend(whole(rows, g.kv_row_bytes));
                    want.extend(whole(keys, g.index_key_bytes));
                }
                want
            }
        };
        let checked = if bare { &payload[..want.len()] } else { &payload[..] };
        assert!(checked == want, "the {} at {at} holds other bytes than its prefix implies", e.kind.name());
    }

    /// Flips a byte of the state in a record on the drive.
    pub fn damage(&mut self, e: &Entry) {
        self.damaged.insert((e.kind, e.key));
        let path = Path::new(DIR).join(names(&self.setup.geometry).dir_name()).join(segment_file_name(e.loc.segment));
        let mut bytes = self.fs.read_file(&path).unwrap();
        bytes[e.loc.offset as usize + RECORD_HEADER_BYTES + 300] ^= 1;
        self.fs.overwrite(&path, bytes);
    }

    /// The drive cannot read a sector of a record any more.
    pub fn spoil(&mut self, e: &Entry) {
        self.damaged.insert((e.kind, e.key));
        let path = Path::new(DIR).join(names(&self.setup.geometry).dir_name()).join(segment_file_name(e.loc.segment));
        self.fs.spoil(&path, e.loc.offset..e.loc.offset + 1, std::io::ErrorKind::Other);
    }
}

pub fn names(g: &StateGeometry) -> Namespace {
    namespace([7; 16], ArchId::TINY_FIXTURE, RecipeId::W25_INT4_MXFP8, g, Device::new().caps(), "test", &RouterConfig::default(), PrefillFp8::NONE).unwrap()
}

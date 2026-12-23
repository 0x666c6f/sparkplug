//! Random histories (ADR-008, "Opening"): what one run committed, the next one finds.
//!
//! The crash matrix crashes one workload everywhere. This runs many workloads: spills of prompts
//! that share prefixes under budgets of one to three paths, so that making room for a transaction
//! evicts what hangs beside it below the node it holds; restores held across spills; abandoned
//! transactions; damaged records; and, between them, clean restarts and power cuts. After every
//! open:
//!
//! - every GDP checkpoint that was acknowledged and not deleted since is there, and with it, the
//!   tree being prefix-closed, every KV strip that leads to it;
//! - after a clean shutdown the index is the one that was closed, record for record;
//! - every record reads back verified and byte-identical to what was spilled.
//!
//! The default run is sized for a few seconds. For a long one:
//! `SPARKPLUG_SSD_HISTORIES=60000 cargo test -p sparkplug-ssd-cache --test histories -- --nocapture`
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sparkplug_ssd_cache::format::{segment_file_name, RECORD_HEADER_BYTES};
use sparkplug_ssd_cache::key::chain;
use sparkplug_ssd_cache::sim::{DirOps, SimFs, Unsynced};
use sparkplug_ssd_cache::testing::{audit, exact, exact_up_to, fill_payload, prompt, restore, spill, Collected};
use sparkplug_ssd_cache::{Entry, Key, Kind, Namespace, NamespaceBuilder, Observer, Restore, SsdCacheConfig, SsdPrefixCache};

const STRIDE: u64 = 8;
const BLOCK: u64 = 4096;
/// Four KV strips of one block and a GDP checkpoint of two.
const PATH: u64 = 6 * BLOCK;
const WAIT: Duration = Duration::from_secs(30);
const DEFAULT_HISTORIES: u64 = 1500;

fn root() -> PathBuf {
    PathBuf::from("/ssd")
}

fn ns() -> Namespace {
    NamespaceBuilder::new([5; 16], 1, 1).geometry(1, 24, 8, 5000, STRIDE as u32).build().unwrap()
}

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn within(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }
}

/// What the store acknowledged and has not since begun to delete.
#[derive(Default)]
struct Acks(Mutex<HashSet<(Kind, Key)>>);

impl Observer for Acks {
    fn committed(&self, records: &[(Kind, Key)]) {
        self.0.lock().unwrap().extend(records.iter().copied());
    }

    fn deleting(&self, records: &[(Kind, Key)]) {
        let mut g = self.0.lock().unwrap();
        for r in records {
            g.remove(r);
        }
    }
}

/// How much of what the histories are for they did.
#[derive(Default)]
struct Coverage {
    restarts: AtomicU64,
    cuts: AtomicU64,
    committed: AtomicU64,
    evicted: AtomicU64,
    aborted: AtomicU64,
    corrupt: AtomicU64,
    restores: AtomicU64,
}

struct History<'a> {
    rng: Rng,
    sim: SimFs,
    acks: Arc<Acks>,
    cfg: SsdCacheConfig,
    prompts: Vec<Vec<u32>>,
    cache: Option<SsdPrefixCache>,
    held: Option<(Restore, Vec<u32>)>,
    cover: &'a Coverage,
}

/// Prompts of two to five strips, most of which leave an earlier one after a strip or more.
fn prompts(rng: &mut Rng, seed: u64) -> Vec<Vec<u32>> {
    let mut all: Vec<Vec<u32>> = vec![];
    for i in 0..rng.within(3, 6) {
        let strips = rng.within(2, 5);
        let mut p = prompt(seed.wrapping_mul(64).wrapping_add(i), (strips * STRIDE) as usize + 3);
        if !all.is_empty() && rng.below(4) > 0 {
            let from = &all[rng.below(all.len() as u64) as usize];
            let shared = (rng.within(1, 4) * STRIDE) as usize;
            let shared = shared.min(from.len() - 3).min(p.len() - 3 - STRIDE as usize);
            p[..shared].copy_from_slice(&from[..shared]);
        }
        all.push(p);
    }
    all
}

/// Every record without its place in the LRU order, sorted.
fn records(cache: &SsdPrefixCache) -> Vec<Entry> {
    let mut all: Vec<Entry> = cache.entries().into_iter().map(|e| Entry { tick: 0, ..e }).collect();
    all.sort_by_key(|e| e.seq);
    all
}

/// The GDP checkpoints, least recently used first.
fn lru(cache: &SsdPrefixCache) -> Vec<Key> {
    let mut all: Vec<Entry> = cache.entries().into_iter().filter(|e| e.kind == Kind::Checkpoint).collect();
    all.sort_by_key(|e| e.tick);
    all.into_iter().map(|e| e.key).collect()
}

impl History<'_> {
    fn new(seed: u64, cover: &Coverage) -> History<'_> {
        let mut rng = Rng(seed ^ 0x5EED_0FD1_5C0F_FEE5);
        let prompts = prompts(&mut rng, seed);
        // The manifest counts against the budget and keeps a few frames of history, each on a
        // block of its own, before it is rewritten.
        let slack = rng.within(2, 8) * BLOCK;
        let budget = rng.within(PATH / BLOCK, 3 * PATH / BLOCK) * BLOCK + slack + 2 * BLOCK;
        let acks = Arc::new(Acks::default());
        let cfg = SsdCacheConfig {
            budget_bytes: budget,
            min_free_bytes: 0,
            segment_bytes: 48 << 10,
            chunk_bytes: rng.within(2, 6) * BLOCK,
            chunks: 2,
            read_buffer_bytes: 16 << 10,
            hash_threads: 1,
            manifest_slack_bytes: slack,
            observer: Some(acks.clone()),
            ..Default::default()
        };
        History { rng, sim: SimFs::new(), acks, cfg, prompts, cache: None, held: None, cover }
    }

    fn cache(&self) -> &SsdPrefixCache {
        self.cache.as_ref().expect("the store is open")
    }

    fn any_prompt(&mut self) -> Vec<u32> {
        let i = self.rng.below(self.prompts.len() as u64) as usize;
        self.prompts[i].clone()
    }

    /// Opens the store and checks it against what was acknowledged before.
    fn open(&mut self, what: &str) -> Result<(), String> {
        let (cache, report) = SsdPrefixCache::open_on(Arc::new(self.sim.clone()), &root(), &ns(), self.cfg.clone()).map_err(|e| format!("{what}: {e}"))?;
        audit(&cache).map_err(|e| format!("{what}: {e}"))?;
        let present: HashSet<(Kind, Key)> = cache.entries().iter().map(|e| (e.kind, e.key)).collect();
        let mut acked = self.acks.0.lock().unwrap();
        let lost: Vec<String> = acked.iter().filter(|r| r.0 == Kind::Checkpoint && !present.contains(*r)).map(|r| format!("{:?}", r.1)).collect();
        if !lost.is_empty() {
            return Err(format!("{what}: {} acknowledged GDP checkpoints of {} are gone: {lost:?}; {report:?}", lost.len(), acked.len()));
        }
        // What a power cut left is durable from here on, acknowledged or not.
        *acked = present;
        drop(acked);
        self.cache = Some(cache);
        Ok(())
    }

    fn close(&mut self) {
        self.held = None;
        if let Some(cache) = self.cache.take() {
            cache.flush(WAIT);
            let s = cache.stats();
            self.cover.committed.fetch_add(s.txns_committed, Ordering::Relaxed);
            self.cover.evicted.fetch_add(s.evicted_checkpoints, Ordering::Relaxed);
            self.cover.aborted.fetch_add(s.txns_aborted, Ordering::Relaxed);
            self.cover.corrupt.fetch_add(s.corrupt_records, Ordering::Relaxed);
            self.cover.restores.fetch_add(s.restores, Ordering::Relaxed);
        }
    }

    fn spill(&mut self) {
        let p = self.any_prompt();
        let strips = p.len() as u64 / STRIDE;
        let last = self.rng.within(1, strips);
        let mut points = vec![last * STRIDE];
        if last > 1 && self.rng.below(3) == 0 {
            points.insert(0, self.rng.within(1, last - 1) * STRIDE);
        }
        spill(self.cache(), &p, &points);
    }

    fn restore(&mut self) -> Result<(), String> {
        let p = self.any_prompt();
        match restore(self.cache(), &p, 0, p.len() as u64 - 1, STRIDE) {
            None => Ok(()),
            Some(Ok((position, got))) => exact(self.cache(), &p, 0, position, &got),
            Some(Err(e)) => Err(format!("a restore failed: {e}")),
        }
    }

    /// Keeps a restore point pinned until a later step (or the end of this run) lets it go.
    fn hold(&mut self) -> Result<(), String> {
        if let Some((held, tokens)) = self.held.take() {
            let (position, mut sink) = (held.position(), Collected::default());
            let reached = held.run(&tokens, &mut sink).map_err(|e| format!("a held restore failed: {e}"))?;
            if reached != position {
                return Err(format!("a held restore ended at {reached}, before {position}"));
            }
            return exact(self.cache(), &tokens, 0, position, &sink);
        }
        let p = self.any_prompt();
        self.held = self.cache().find(&p, 0, p.len() as u64 - 1, STRIDE).map(|r| (r, p));
        Ok(())
    }

    /// Starts a transaction below some node of a prompt, writes a strip and gives up.
    fn abandon(&mut self) {
        let p = self.any_prompt();
        let cache = self.cache().clone();
        let keys: Vec<Key> = chain(cache.root(), &p, STRIDE as usize).collect();
        let present = cache.present(&keys);
        let i = self.rng.below(present.min(keys.len() - 1) as u64 + 1) as usize;
        let parent = if i == 0 { cache.root() } else { keys[i - 1] };
        let (Some(mut txn), Some(mut chunk)) = (cache.begin(parent), cache.chunk()) else { return };
        let s = STRIDE as usize;
        fill_payload(Kind::Kv, &keys[i], &p[i * s..(i + 1) * s], chunk.push(Kind::Kv, keys[i], parent, ((i + 1) * s) as u64).unwrap());
        txn.submit(chunk);
        drop(txn);
        cache.flush(WAIT);
    }

    /// Flips a bit of a stored KV strip, then restores every prompt: one of them reads it, and the
    /// store drops it with everything below. The restore goes on from before it if it can.
    fn damage(&mut self) -> Result<(), String> {
        self.held = None;
        let cache = self.cache().clone();
        cache.flush(WAIT);
        let strips: Vec<Entry> = records(&cache).into_iter().filter(|e| e.kind == Kind::Kv).collect();
        if strips.is_empty() {
            return Ok(());
        }
        let loc = strips[self.rng.below(strips.len() as u64) as usize].loc;
        let path = root().join(ns().dir_name()).join(segment_file_name(loc.segment));
        let mut bytes = self.sim.read_file(&path).unwrap();
        bytes[loc.offset as usize + RECORD_HEADER_BYTES + self.rng.below(200) as usize] ^= 1 << self.rng.below(8);
        self.sim.overwrite(&path, bytes);
        for p in &self.prompts {
            if let Some(Ok((position, got))) = restore(&cache, p, 0, p.len() as u64 - 1, STRIDE) {
                exact_up_to(&cache, p, 0, position, &got).map_err(|e| format!("after damage: {e}"))?;
            }
            cache.flush(WAIT);
        }
        audit(&cache).map(drop).map_err(|e| format!("damage that was read is still there: {e}"))
    }

    fn restart(&mut self) -> Result<(), String> {
        self.held = None;
        self.cache().flush(WAIT);
        let (before, order) = (records(self.cache()), lru(self.cache()));
        self.close();
        self.open("after a clean restart")?;
        self.cover.restarts.fetch_add(1, Ordering::Relaxed);
        if records(self.cache()) != before {
            return Err(format!("a clean restart changed the index: {} records before, {} after", before.len(), records(self.cache()).len()));
        }
        if lru(self.cache()) != order {
            return Err("a clean restart changed the LRU order".into());
        }
        Ok(())
    }

    /// The power goes in the middle of the next spills, or right after them.
    fn power_cut(&mut self) -> Result<(), String> {
        let at = self.rng.below(24);
        self.sim.crash_at(at);
        for _ in 0..self.rng.within(1, 3) {
            self.spill();
        }
        let image = self.sim.crash_image().unwrap_or_else(|| self.sim.image());
        self.close();
        let bytes = match self.rng.below(4) {
            0 => Unsynced::Kept,
            1 => Unsynced::Dropped,
            2 => Unsynced::Torn(self.rng.next()),
            _ => Unsynced::Noise(self.rng.next()),
        };
        let dirs = match self.rng.below(3) {
            0 => DirOps::Kept,
            1 => DirOps::Undone,
            _ => DirOps::Prefix(self.rng.next()),
        };
        self.sim = image.materialize(bytes, dirs);
        self.cover.cuts.fetch_add(1, Ordering::Relaxed);
        self.open(&format!("after a power cut ({bytes:?}, {dirs:?})"))
    }

    fn run(&mut self) -> Result<(), String> {
        self.open("the first open")?;
        for _ in 0..self.rng.within(8, 24) {
            match self.rng.below(20) {
                0..=9 => self.spill(),
                10..=11 => self.restore()?,
                12..=13 => self.hold()?,
                14 => self.abandon(),
                15 => self.damage()?,
                16..=17 => self.restart()?,
                _ => self.power_cut()?,
            }
        }
        self.restart()?;
        self.close();
        Ok(())
    }
}

#[test]
fn no_history_of_spills_evictions_and_restarts_loses_a_committed_entry() {
    let histories = std::env::var("SPARKPLUG_SSD_HISTORIES").map_or(DEFAULT_HISTORIES, |v| v.parse().expect("SPARKPLUG_SSD_HISTORIES is a number"));
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4);
    let (next, failures, cover) = (AtomicU64::new(0), Mutex::new(vec![]), Coverage::default());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let seed = next.fetch_add(1, Ordering::Relaxed);
                if seed >= histories {
                    return;
                }
                if let Err(e) = History::new(seed, &cover).run() {
                    failures.lock().unwrap().push((seed, e));
                }
            });
        }
    });
    let of = |c: &AtomicU64| c.load(Ordering::Relaxed);
    eprintln!(
        "{histories} histories: {} clean restarts, {} power cuts, {} transactions committed and {} aborted, {} restore points evicted, {} corrupt records, {} restores",
        of(&cover.restarts),
        of(&cover.cuts),
        of(&cover.committed),
        of(&cover.aborted),
        of(&cover.evicted),
        of(&cover.corrupt),
        of(&cover.restores)
    );
    let mut failures = failures.into_inner().unwrap();
    failures.sort();
    let first: Vec<String> = failures.iter().take(5).map(|(seed, e)| format!("history {seed}: {e}")).collect();
    assert!(failures.is_empty(), "{} of {histories} histories failed; the first of them:\n{}", failures.len(), first.join("\n"));
    for (what, c) in [
        ("clean restarts", &cover.restarts),
        ("power cuts", &cover.cuts),
        ("evictions", &cover.evicted),
        ("aborted transactions", &cover.aborted),
        ("corrupt records", &cover.corrupt),
        ("restores", &cover.restores),
    ] {
        assert!(of(c) * 20 > histories, "only {} {what} in {histories} histories", of(c));
    }
}

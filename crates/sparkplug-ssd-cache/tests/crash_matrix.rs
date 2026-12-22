//! Gate G-K2 (ADR-008): the crash matrix.
//!
//! A reference workload (spills that share a prefix, on the grid and to where a prompt ended, a
//! restore, a stale namespace emptied for room, evictions, manifest rewrites, a restart) runs on the simulated filesystem and is crashed
//! at *every* mutating file operation in turn. Each crash image is then materialized with the
//! unsynced bytes of every file kept, dropped, torn block by block and overwritten with noise,
//! and with unsynced directory operations kept, undone or applied up to a point. Every one of
//! those states must:
//!
//! - open;
//! - hold only records that read back verified and byte-identical to what was spilled, in a tree
//!   that is prefix-closed and checkpoint-terminated;
//! - hold every record whose transaction was acknowledged and that was not deleted since;
//! - keep its log segments within the budget;
//! - accept a new spill and restore it.
//!
//! A second matrix crashes the recovery itself, at every operation of opening a torn crash state,
//! and checks the same of what that leaves.
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sparkplug_ssd_cache::sim::{CrashImage, DirOps, OpKind, SimFs, Unsynced};
use sparkplug_ssd_cache::testing::{audit, exact, prompt, restore, spill};
use sparkplug_ssd_cache::vfs::Vfs;
use sparkplug_ssd_cache::{IoMode, Key, Kind, Namespace, NamespaceBuilder, Observer, SsdCacheConfig, SsdPrefixCache, Stats};

const STRIDE: u64 = 8;
/// A KV strip of one layer of 24 + 8 B per position is one stored block; a GDP checkpoint of
/// 5,000 B is two.
const STRIP: u64 = 4096;
const CKPT: u64 = 8192;
/// Four KV strips and the GDP checkpoint at their end.
const PATH: u64 = 4 * STRIP + CKPT;
/// Room for about three restore paths, the stale namespace and the manifests: the workload has to
/// empty the stale namespace and then evict.
const BUDGET: u64 = 3 * PATH;
/// Seeded crash states per crash point, on top of the four deterministic ones.
const RANDOM_VARIANTS: u64 = 6;
const WAIT: Duration = Duration::from_secs(30);

fn root() -> PathBuf {
    PathBuf::from("/ssd")
}

fn ns(tag: &str) -> Namespace {
    NamespaceBuilder::new([7; 16], 1, 1).geometry(1, 24, 8, 5000, STRIDE as u32).label("build", tag).build().unwrap()
}

fn cfg(budget: u64, observer: Option<Arc<dyn Observer>>) -> SsdCacheConfig {
    SsdCacheConfig {
        budget_bytes: budget,
        min_free_bytes: 0,
        // Two paths fill a log segment, so the workload also opens and empties log segments.
        segment_bytes: 48 << 10,
        chunk_bytes: 16 << 10,
        chunks: 2,
        read_buffer_bytes: 16 << 10,
        hash_threads: 1,
        // A few appended frames (each on its own block), then a rewrite.
        manifest_slack_bytes: 3 * 4096,
        // An eviction takes more than one of them, and a crash comes in between.
        deletions_per_frame: 2,
        io: IoMode::Auto,
        observer,
        ..SsdCacheConfig::default()
    }
}

/// What the store acknowledged and has not since begun to delete: every crash state must hold
/// all of it.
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

impl Acks {
    fn get(&self) -> HashSet<(Kind, Key)> {
        self.0.lock().unwrap().clone()
    }
}

/// A prompt of `strips` whole strips and a tail.
fn path(seed: u64, strips: u64) -> Vec<u32> {
    prompt(seed, (strips * STRIDE) as usize + 3)
}

/// `p1` and `p2` share their first two strips.
fn prompts() -> [Vec<u32>; 5] {
    let p1 = path(1, 4);
    let mut p2 = p1[..2 * STRIDE as usize].to_vec();
    p2.extend(path(2, 2));
    [p1, p2, path(3, 4), path(4, 4), path(5, 3)]
}

/// The filesystem every run starts from: a namespace of an older build, holding one path, that
/// nobody serves any more.
fn base() -> CrashImage {
    let sim = SimFs::new();
    let (old, _) = SsdPrefixCache::open_on(Arc::new(sim.clone()), &root(), &ns("an older build"), cfg(1 << 20, None)).unwrap();
    assert_eq!(spill(&old, &path(9, 4), &[32]), 1);
    drop(old);
    sim.image()
}

fn open(sim: &SimFs, acks: &Arc<Acks>) -> Option<SsdPrefixCache> {
    let observer: Arc<dyn Observer> = acks.clone();
    SsdPrefixCache::open_on(Arc::new(sim.clone()), &root(), &ns("live"), cfg(BUDGET, Some(observer))).ok().map(|(c, _)| c)
}

/// The deepest restore of `tokens`, checked byte for byte when it succeeds.
fn restore_checked(cache: &SsdPrefixCache, tokens: &[u32]) -> Option<u64> {
    let (position, got) = restore(cache, tokens, 0, tokens.len() as u64 - 1, STRIDE)?.ok()?;
    exact(cache, tokens, 0, position, &got).unwrap();
    Some(position)
}

/// What the uninterrupted workload did, for the calibration run to check the matrix's coverage.
struct Ran {
    first: Stats,
    second: Stats,
}

/// The reference workload. It asserts nothing: a crash makes any of it fail, and the matrix
/// judges what is left on disk.
fn workload(sim: &SimFs, acks: &Arc<Acks>) -> Option<Ran> {
    let [p1, p2, p3, p4, p5] = prompts();
    let cache = open(sim, acks)?;
    // Its first two strips and a GDP checkpoint, then the rest up to its end, between two strips.
    spill(&cache, &p1, &[16, 34]);
    // Its first two strips are there: one transaction of two strips and a GDP checkpoint.
    spill(&cache, &p2, &[32]);
    // Already there: nothing is written.
    spill(&cache, &p1, &[34]);
    // `p1` becomes the most recently used restore point.
    restore_checked(&cache, &p1);
    // The stale namespace goes first, then the least recently used restore point.
    spill(&cache, &p3, &[32]);
    let first = cache.stats();
    drop(cache);

    // A restart: recovery, a new manifest generation, a new log segment.
    let cache = open(sim, acks)?;
    restore_checked(&cache, &p2);
    spill(&cache, &p4, &[32]);
    spill(&cache, &p5, &[26]);
    let second = cache.stats();
    drop(cache);
    Some(Ran { first, second })
}

/// Allocated bytes of every log segment of every namespace under `dir`.
fn log_bytes(sim: &SimFs, dir: &Path) -> u64 {
    let Ok(entries) = sim.list(dir) else { return 0 };
    entries
        .iter()
        .map(|e| {
            if e.is_dir {
                log_bytes(sim, &dir.join(&e.name))
            } else if e.name.starts_with("seg-") {
                e.allocated
            } else {
                0
            }
        })
        .sum()
}

/// Everything a crash state must satisfy. `acked` is what had been acknowledged when it crashed.
fn check_state(sim: &SimFs, acked: &HashSet<(Kind, Key)>, what: &str) {
    let fresh = Arc::new(Acks::default());
    let cache = open(sim, &fresh).unwrap_or_else(|| panic!("{what}: does not open"));
    audit(&cache).unwrap_or_else(|e| panic!("{what}: {e}"));
    let present: HashSet<(Kind, Key)> = cache.entries().iter().map(|e| (e.kind, e.key)).collect();
    let lost: Vec<_> = acked.difference(&present).collect();
    assert!(lost.is_empty(), "{what}: {} acknowledged records are gone: {lost:?}", lost.len());
    let s = cache.stats();
    assert!(s.live_bytes <= BUDGET, "{what}: {} live bytes over a budget of {BUDGET}", s.live_bytes);
    assert!(log_bytes(sim, &root()) <= BUDGET, "{what}: log segments occupy {} B, over the budget of {BUDGET}", log_bytes(sim, &root()));
    // Every restore point the workload made and the state still holds restores exactly.
    for p in prompts() {
        restore_checked(&cache, &p);
    }
    // It still takes and returns new spills.
    let new = path(77, 4);
    assert_eq!(spill(&cache, &new, &[34]), 1, "{what}: a new spill was not taken");
    assert_eq!(restore_checked(&cache, &new), Some(34), "{what}: a new spill does not restore");
    assert!(!cache.stats().writes_disabled, "{what}: writes disabled after reopening");
    assert!(cache.flush(WAIT));
    audit(&cache).unwrap_or_else(|e| panic!("{what}, after a new spill: {e}"));
}

/// Runs the workload with a crash at operation `op` and returns the image and what had been
/// acknowledged by then.
fn crashed_run(base: &CrashImage, op: u64) -> (CrashImage, HashSet<(Kind, Key)>) {
    let sim = base.materialize(Unsynced::Kept, DirOps::Kept);
    sim.crash_at(op);
    let acks = Arc::new(Acks::default());
    workload(&sim, &acks);
    let image = sim.crash_image().unwrap_or_else(|| panic!("crash at operation {op} never happened"));
    (image, acks.get())
}

/// The operations of the uninterrupted workload, having checked that it covers what the matrix is for.
fn calibrate(base: &CrashImage) -> Vec<(OpKind, String)> {
    let sim = base.materialize(Unsynced::Kept, DirOps::Kept);
    let acks = Arc::new(Acks::default());
    let ran = workload(&sim, &acks).expect("the workload runs without a crash");
    let (a, b) = (&ran.first, &ran.second);
    assert_eq!(a.stale_namespaces_removed, 1, "the stale namespace is emptied: {a:?}");
    assert!(a.evicted_checkpoints >= 1 && b.evicted_checkpoints >= 1, "both halves evict: {a:?} {b:?}");
    assert!(a.manifest_rewrites + b.manifest_rewrites >= 1, "the manifest is rewritten while serving: {a:?} {b:?}");
    assert!(a.duplicate_records == 0 && a.txns_committed == 4, "{a:?}");
    assert!(b.txns_committed == 2 && !b.writes_disabled, "{b:?}");
    // The uninterrupted end state passes the same checks as a crashed one.
    check_state(&base.materialize(Unsynced::Kept, DirOps::Kept), &HashSet::new(), "the starting state");
    let mut finished = sim.image().materialize(Unsynced::Kept, DirOps::Kept);
    check_state(&finished, &acks.get(), "the uninterrupted run");
    finished = sim.image().materialize(Unsynced::Dropped, DirOps::Undone);
    check_state(&finished, &acks.get(), "the uninterrupted run, unsynced state lost");
    let trace = sim.trace();
    for kind in [OpKind::Create, OpKind::Write, OpKind::Sync, OpKind::Punch, OpKind::Reserve, OpKind::Rename, OpKind::Remove, OpKind::SyncDir] {
        assert!(trace.iter().any(|(k, _)| *k == kind), "the workload never does a {kind:?}");
    }
    trace
}

#[test]
fn g_k2_every_crash_point_of_the_workload_recovers_to_a_correct_store() {
    let base = base();
    let trace = calibrate(&base);
    let mut states = 0;
    for op in 0..trace.len() as u64 {
        let (image, acked) = crashed_run(&base, op);
        assert_eq!(image.interrupted.as_ref().map(|(k, _)| *k), Some(trace[op as usize].0), "the workload is deterministic");
        for (bytes, dirs) in image.variants(RANDOM_VARIANTS) {
            let what = format!(
                "crash before operation {op} ({:?} {}), unsynced bytes {bytes:?}, directory operations {dirs:?}",
                trace[op as usize].0, trace[op as usize].1
            );
            check_state(&image.materialize(bytes, dirs), &acked, &what);
            states += 1;
        }
    }
    eprintln!("G-K2: {} crash points, {states} crash states, all recovered", trace.len());
}

#[test]
fn g_k2_a_crash_during_recovery_is_recovered_from_too() {
    let base = base();
    let trace = calibrate(&base);
    let mut states = 0;
    // Every other crash point of the workload, torn: the recovery that follows has the most to do.
    for op in (0..trace.len() as u64).step_by(2) {
        let (image, acked) = crashed_run(&base, op);
        let torn = image.materialize(Unsynced::Torn(op), DirOps::Prefix(op));
        // How many operations the recovery of that state does.
        let probe = torn.image().materialize(Unsynced::Kept, DirOps::Kept);
        let before = probe.ops();
        drop(open(&probe, &Arc::new(Acks::default())).expect("a crash state opens"));
        let recovery_ops = probe.ops() - before;
        for r in 0..recovery_ops {
            let sim = torn.image().materialize(Unsynced::Kept, DirOps::Kept);
            sim.crash_at(r);
            let fresh = Arc::new(Acks::default());
            if let Some(cache) = open(&sim, &fresh) {
                // The crash hit the writer's first work or the shutdown: let it run into it.
                drop(cache);
            }
            let second = sim.crash_image().unwrap_or_else(|| panic!("crash {r} of the recovery after {op} never happened"));
            for (bytes, dirs) in [(Unsynced::Kept, DirOps::Kept), (Unsynced::Dropped, DirOps::Undone), (Unsynced::Noise(r), DirOps::Prefix(r))] {
                let what = format!("crash before operation {op}, then before operation {r} of its recovery, {bytes:?}, {dirs:?}");
                check_state(&second.materialize(bytes, dirs), &acked, &what);
                states += 1;
            }
        }
    }
    eprintln!("G-K2: {states} crash states of a recovery, all recovered");
}

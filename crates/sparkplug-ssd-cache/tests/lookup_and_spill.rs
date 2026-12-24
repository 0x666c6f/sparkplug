//! Gate G-K4 (ADR-008): a lookup is cheap enough to make for every request, and a spill keeps up
//! with the drive.
//!
//! The gate is about a release build, and prints its figures there:
//! `cargo test --release -p sparkplug-ssd-cache --test lookup_and_spill -- --nocapture`
#![cfg(unix)]

use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sparkplug_ssd_cache::key::chain;
use sparkplug_ssd_cache::os::OsVfs;
use sparkplug_ssd_cache::sim::SimFs;
use sparkplug_ssd_cache::testing::{fill_payload, prompt, spill};
use sparkplug_ssd_cache::vfs::{DirEntry, OpenOpts, VFile, Vfs};
use sparkplug_ssd_cache::{sha256, Chunk, Key, Kind, NamespaceBuilder, SsdCacheConfig, SsdPrefixCache};

const GRID: usize = 64;

/// With debug assertions, this crate is hardly optimized either. There the test does not judge the
/// gate; it still notices a lookup or a spill that costs several times what it should.
const SLACK: u32 = if cfg!(debug_assertions) { 4 } else { 1 };

/// The tests of this file take turns: each would slow the other down.
static MEASURING: Mutex<()> = Mutex::new(());

// ---- lookups -----------------------------------------------------------------------------------

/// The longest prompt the gate is about.
const LONGEST: usize = 131_072;

/// The time this thread has spent on a CPU. A lookup waits for nothing, so this is what it costs,
/// whatever else the machine is doing.
fn cpu_time() -> Duration {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `t` is writable storage of the right type for the duration of the call.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    assert_eq!(rc, 0);
    Duration::new(t.tv_sec as u64, t.tv_nsec as u32)
}

/// The 99th percentile of `samples` calls. Other work on the machine can make a round slow, and
/// nothing can make one fast: if it is over `limit`, up to nine more get their chance, and the best
/// one counts. `before` runs ahead of each call and is not counted.
fn p99(samples: usize, limit: Duration, mut before: impl FnMut(), mut call: impl FnMut(usize)) -> Duration {
    let mut best = Duration::MAX;
    for _ in 0..10 {
        let mut took: Vec<Duration> = (0..samples)
            .map(|i| {
                before();
                let started = cpu_time();
                call(i);
                cpu_time() - started
            })
            .collect();
        took.sort_unstable();
        best = best.min(took[(samples * 99).div_ceil(100) - 1]);
        if best <= limit {
            break;
        }
    }
    best
}

/// A miss, however long the prompt, takes at most 10 µs, and the full walk of a prompt of 131,072
/// tokens at most 1 ms, both at the 99th percentile. Neither touches the drive.
#[test]
fn a_lookup_takes_no_time_and_no_io() {
    let _turn = MEASURING.lock().unwrap_or_else(|e| e.into_inner());
    let sim = SimFs::new();
    // The index knows a record by its key, whatever its size. Here each takes one block.
    let ns = NamespaceBuilder::new([7; 16], 1, 1).geometry(1, 8, 4, 256, GRID as u32).build().unwrap();
    let cfg = SsdCacheConfig { chunk_bytes: 4 << 20, ..Default::default() };
    let (cache, _) = SsdPrefixCache::open_on(Arc::new(sim.clone()), Path::new("/ssd"), &ns, cfg).unwrap();
    // Several paths, taken in turn: no walk repeats the one before it.
    let known: Vec<_> = (0..8).map(|i| prompt(i, LONGEST + 1)).collect();
    for tokens in &known {
        spill(&cache, tokens, &[LONGEST as u64]);
    }
    let unknown: Vec<_> = (100..108).map(|i| prompt(i, LONGEST + 1)).collect();
    assert_eq!(cache.stats().live_strips, (known.len() * LONGEST / GRID) as u64);

    let before = (sim.ops(), sim.reads());
    let find = |tokens: &[u32]| cache.find(tokens, 0, LONGEST as u64, 128).map(|found| found.position());
    let (short, long) = (SLACK * Duration::from_micros(10), SLACK * Duration::from_millis(1));
    // The request that walks this far is the first one after a restart, or after a long time: what
    // it needs is in none of the CPU's caches. Filling them with something else takes them there. The
    // gate wants the miss with cold caches too.
    let mut other = vec![0u8; 48 << 20];
    let mut flush = || other.iter_mut().step_by(64).for_each(|b| *b = b.wrapping_add(1));
    let miss = p99(200, short, &mut flush, |i| assert_eq!(find(&unknown[i % unknown.len()]), None));
    let walk = p99(200, long, &mut flush, |i| assert_eq!(find(&known[i % known.len()]), Some(LONGEST as u64)));
    assert_eq!((sim.ops(), sim.reads()), before, "a lookup did I/O");

    println!("G-K4: p99 of a miss {miss:?} ({short:?}), of a walk over {LONGEST} tokens {walk:?} ({long:?})");
    assert!(miss <= short, "a miss takes {miss:?}");
    // The gate counts on the SHA-256 instructions, which every core of the GB10 has.
    if sha256::hardware_accelerated() {
        assert!(walk <= long, "the walk takes {walk:?}");
    }
}

// ---- spills ------------------------------------------------------------------------------------

/// A filesystem call that costs the drive something: what it was, its bytes, how long it took.
type Call = (&'static str, u64, Duration);

/// The real filesystem, with a log of what a spill asks of it.
#[derive(Clone, Default)]
struct Metered(Arc<Mutex<Vec<Call>>>);

struct MeteredFile {
    file: Arc<dyn VFile>,
    log: Metered,
}

impl Metered {
    fn time<T>(&self, call: &'static str, bytes: u64, run: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let done = run();
        self.0.lock().unwrap().push((call, bytes, started.elapsed()));
        done
    }
}

impl Vfs for Metered {
    fn create_dir_all(&self, dir: &Path) -> io::Result<()> {
        OsVfs.create_dir_all(dir)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<DirEntry>> {
        OsVfs.list(dir)
    }
    fn open(&self, path: &Path, opts: OpenOpts) -> io::Result<Arc<dyn VFile>> {
        let file = self.time("open", 0, || OsVfs.open(path, opts))?;
        Ok(Arc::new(MeteredFile { file, log: self.clone() }))
    }
    fn on_drive(&self, path: &Path, offset: u64, bytes: &[u8]) -> io::Result<Option<bool>> {
        OsVfs.on_drive(path, offset, bytes)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        OsVfs.rename(from, to)
    }
    fn remove_file(&self, path: &Path) -> io::Result<()> {
        OsVfs.remove_file(path)
    }
    fn remove_dir(&self, dir: &Path) -> io::Result<()> {
        OsVfs.remove_dir(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.time("sync_dir", 0, || OsVfs.sync_dir(dir))
    }
    fn free_bytes(&self, dir: &Path) -> io::Result<u64> {
        OsVfs.free_bytes(dir)
    }
}

impl VFile for MeteredFile {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.log.time("read", buf.len() as u64, || self.file.read_at(offset, buf))
    }
    fn write_at(&self, offset: u64, data: &[u8]) -> io::Result<()> {
        self.log.time("write", data.len() as u64, || self.file.write_at(offset, data))
    }
    fn sync_data(&self) -> io::Result<()> {
        self.log.time("flush", 0, || self.file.sync_data())
    }
    fn set_len(&self, len: u64) -> io::Result<()> {
        self.file.set_len(len)
    }
    fn size(&self) -> io::Result<u64> {
        self.file.size()
    }
    fn allocated(&self) -> io::Result<u64> {
        self.file.allocated()
    }
    fn punch(&self, offset: u64, len: u64) -> io::Result<bool> {
        self.file.punch(offset, len)
    }
    fn reserve(&self, offset: u64, len: u64) -> io::Result<bool> {
        self.file.reserve(offset, len)
    }
    fn try_lock(&self) -> io::Result<bool> {
        self.file.try_lock()
    }
    fn drop_cache(&self, offset: u64, len: u64) {
        self.file.drop_cache(offset, len)
    }
    fn is_direct(&self) -> bool {
        self.file.is_direct()
    }
}

/// What the system has counted of a thread, by its directory in `/proc`: its time on a CPU, and how long it was ready to run
/// while others had them. Nothing where the system does not count.
fn counted(thread: &Path) -> [Duration; 2] {
    let says = std::fs::read_to_string(thread.join("schedstat")).unwrap_or_default();
    let mut numbers = says.split_whitespace().map(|ns| Duration::from_nanos(ns.parse().unwrap()));
    [(); 2].map(|()| numbers.next().unwrap_or_default())
}

/// The same for all threads of the store whose names begin with `name`.
fn of_the_store(name: &str) -> [Duration; 2] {
    let threads = std::fs::read_dir("/proc/self/task").into_iter().flatten().map(|thread| thread.unwrap().path());
    let named = threads.filter(|thread| std::fs::read_to_string(thread.join("comm")).is_ok_and(|n| n.starts_with(name)));
    named.map(|thread| counted(&thread)).fold([Duration::ZERO; 2], |sum, one| [sum[0] + one[0], sum[1] + one[1]])
}

/// The gate for a spill, and the raw rate of Spark A's drive it was derived from, in bytes per
/// second.
const SPILL: f64 = 1.5e9;
const RAW: f64 = 3.2e9;

/// From filled chunks to the durable commit, a spill runs at 1.5 GB/s on a drive that writes
/// 3.2 GB/s. How fast this drive is, today, is not the store's doing. So the test holds the store to
/// what is: it asks the drive for one write per chunk and two flushes per restore point, and
/// everything else it does — hashing above all — fits in the time the gate leaves it.
///
/// Where others have the CPUs all the time, no spill may do so. Then two things still say that it is the store: a spill that
/// takes too long without all that its threads have waited for a CPU, and threads that compute for too long.
#[test]
fn a_spill_keeps_up_with_the_drive() {
    let _turn = MEASURING.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    // The slots of the reference model. Its bench conversation has two restore points, 88 and 92 KV
    // strips deep, and fills the three chunks a store has.
    let ns = NamespaceBuilder::new([7; 16], 1, 1).geometry(9, 528, 132, 28_409_856, GRID as u32).build().unwrap();
    let (first, second) = (88, 92);
    // One log segment holds all rounds: a restore point in two of them takes one flush more.
    let cfg = SsdCacheConfig { min_free_bytes: 0, segment_bytes: 2 << 30, ..Default::default() };
    let drive = Metered::default();
    let (cache, _) = SsdPrefixCache::open_on(Arc::new(drive.clone()), &dir.path().join("ssd"), &ns, cfg).unwrap();

    let hash_threads = SsdCacheConfig::default().hash_threads as u32;
    let this_one = || counted(Path::new("/proc/thread-self"));
    let so_far = || [this_one(), of_the_store("spk-ssd-writer"), of_the_store("spk-ssd-hash")];
    let ([mut best, mut computed], mut undisturbed) = ([Duration::MAX; 2], vec![]);
    let mut limit = Duration::ZERO;
    // Other work on the machine can make a round slow, and nothing can make one fast: the best counts.
    for round in 0..20 {
        let tokens = prompt(round, second * GRID);
        let keys: Vec<Key> = chain(cache.root(), &tokens, GRID).collect();
        let node = |strips: usize| if strips == 0 { cache.root() } else { keys[strips - 1] };
        let fill = |strips: std::ops::Range<usize>, checkpoint: Option<usize>| {
            let mut chunk = cache.chunk().unwrap();
            for (kind, n) in strips.map(|n| (Kind::Kv, n + 1)).chain(checkpoint.map(|n| (Kind::Checkpoint, n))) {
                let payload = chunk.push(kind, node(n), node(n - 1), (n * GRID) as u64).unwrap();
                fill_payload(kind, &node(n), &tokens[(n - 1) * GRID..n * GRID], payload);
            }
            chunk
        };
        let chunks = [fill(0..first, None), fill(0..0, Some(first)), fill(first..second, Some(second))];
        let sizes: Vec<u64> = chunks.iter().map(Chunk::bytes).collect();
        let bytes: u64 = sizes.iter().sum();
        drive.0.lock().unwrap().clear();

        let [strips, checkpoint, more] = chunks;
        let before = so_far();
        let started = Instant::now();
        let mut txn = cache.begin(cache.root()).unwrap();
        txn.submit(strips);
        txn.submit(checkpoint);
        let one = txn.commit().unwrap();
        let mut txn = cache.begin(node(first)).unwrap();
        txn.submit(more);
        let two = txn.commit().unwrap();
        let handed_over = this_one()[1];
        // Of all the looks at the receipt, only the one that finds it can be late.
        let mut last_look = handed_over;
        while two.committed().is_none() {
            last_look = this_one()[1];
            std::thread::sleep(Duration::from_micros(50));
        }
        let took = started.elapsed();
        let mut after = so_far();
        after[0][1] -= last_look - handed_over;
        assert_eq!((one.committed(), two.committed()), (Some(true), Some(true)));

        let calls = std::mem::take(&mut *drive.0.lock().unwrap());
        let (data, small): (Vec<&Call>, Vec<&Call>) = calls.iter().filter(|c| c.0 == "write").partition(|c| c.1 >= sizes[1]);
        assert_eq!(data.iter().map(|c| c.1).collect::<Vec<_>>(), sizes, "one write per chunk");
        assert!(small.len() == 2 && small.iter().all(|c| c.1 <= 32 << 10), "the manifest's share is small: {small:?}");
        assert_eq!(calls.iter().filter(|c| c.0 == "flush").count(), 4, "the records and the manifest, for each restore point");
        assert!(!calls.iter().any(|c| c.0 == "read"));

        let waited: Duration = calls.iter().map(|c| c.2).sum();
        let own = took.saturating_sub(waited);
        limit = SLACK * Duration::from_secs_f64(bytes as f64 / SPILL - bytes as f64 / RAW);
        let rate = |t: Duration| bytes as f64 / t.as_secs_f64() / 1e9;
        println!(
            "G-K4: a spill of {bytes} bytes at {:.2} GB/s, the drive's part at {:.2} GB/s; the store's own part {own:?} ({limit:?}): {:.2} GB/s on a drive that writes 3.2",
            rate(took),
            rate(waited),
            rate(own + Duration::from_secs_f64(bytes as f64 / RAW)),
        );
        best = best.min(own);
        if best <= limit {
            return;
        }
        let [test, writer, hashing] = [0, 1, 2].map(|n| [0, 1].map(|what| after[n][what] - before[n][what]));
        undisturbed.push(own.saturating_sub(test[1] + writer[1] + hashing[1]));
        computed = computed.min(writer[0] + hashing[0] / hash_threads);
        // What slowed this one down may be over soon.
        std::thread::sleep(Duration::from_millis(100));
    }
    undisturbed.sort_unstable();
    // Not the least of them: that is the one that was held up the most, and says the least.
    let undisturbed = undisturbed[undisturbed.len() / 2];
    assert!(
        undisturbed <= limit && computed <= limit,
        "besides writing, a spill takes {best:?}, mostly {undisturbed:?} without all waiting for a CPU, and computes for {computed:?}: \
         more than the {limit:?} that make 1.5 GB/s of 3.2"
    );
    println!("G-K4: too busy a machine to tell by the clock; a spill computes for {computed:?} ({limit:?})");
}

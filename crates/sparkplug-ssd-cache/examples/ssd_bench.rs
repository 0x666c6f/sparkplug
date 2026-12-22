//! What the SSD prefix cache costs on this machine: the figures of ADR-008, "Measured on Spark A".
//!
//! `cargo run --release -p sparkplug-ssd-cache --example ssd_bench -- DIR [open] [restore] [lookup] [hash]`
//!
//! `DIR` is a directory on the drive to measure. The bench works in a new directory inside it, which it
//! removes, and writes about 2 GB. Without a list it measures everything. The records are those of
//! NemoChonk-Nano; only for `open` and `lookup`, where nothing but the number of records counts, each
//! takes one block, so that an index as large as that of a full 64 GiB takes 0.7 GB to make.
//!
//! No GPU is involved: a restore ends in host memory, and a spill starts there.
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use sparkplug_ssd_cache::key::chain;
use sparkplug_ssd_cache::pool::this_build;
use sparkplug_ssd_cache::testing::{prompt, spill};
use sparkplug_ssd_cache::{sha256, NamespaceBuilder, RestoreSink, SsdCacheConfig, SsdPrefixCache};

const GRID: usize = 64;

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(dir) = args.next() else {
        eprintln!("usage: ssd_bench DIR [open] [restore] [lookup] [hash]");
        std::process::exit(2);
    };
    let only: Vec<String> = args.collect();
    let wanted = |section: &str| only.is_empty() || only.iter().any(|o| o == section);
    let tmp = tempfile::Builder::new().prefix("ssd-bench-").tempdir_in(&dir).expect("a directory on the drive to measure");
    println!("load average: {}", std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim());
    if wanted("open") || wanted("lookup") {
        for strips in [20_000, 180_000] {
            large_index(&tmp.path().join(format!("index-{strips}")), strips, wanted("open"), wanted("lookup"));
        }
    }
    if wanted("restore") {
        restore_and_spill(&tmp.path().join("records"));
    }
    if wanted("hash") {
        hash();
    }
    println!("load average: {}", std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim());
}

/// The middle one and the largest of several times.
fn spread(mut took: Vec<Duration>) -> String {
    took.sort_unstable();
    format!("{:.1?}, at most {:.1?}", took[took.len() / 2], took[took.len() - 1])
}

/// How long each of `n` calls takes, without dropping what it returns.
fn times<T>(n: usize, mut run: impl FnMut() -> T) -> Vec<Duration> {
    let once = |_| {
        let started = Instant::now();
        let made = std::hint::black_box(run());
        let took = started.elapsed();
        drop(made);
        took
    };
    (0..n).map(once).collect()
}

/// The bytes of RAM this process holds, without what the allocator keeps of memory that was freed.
fn resident() -> u64 {
    // SAFETY: a call without pointers.
    unsafe { libc::malloc_trim(0) };
    let statm = std::fs::read_to_string("/proc/self/statm").unwrap();
    // SAFETY: a call without pointers.
    statm.split(' ').nth(1).unwrap().parse::<u64>().unwrap() * unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64
}

/// Takes the files of a directory out of the page cache, as after a boot.
fn forget(dir: &Path) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            forget(&path);
        } else {
            use std::os::fd::AsRawFd;
            let file = File::open(&path).unwrap();
            // SAFETY: a call on an open descriptor, without pointers.
            unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
    }
}

/// Opening a store with this many KV strips in 256 log segments, and lookups in it.
fn large_index(dir: &Path, strips: usize, open: bool, lookup: bool) {
    const PATH: usize = 2_048;
    let ns = NamespaceBuilder::new([7; 16], 1, 1).geometry(1, 8, 4, 256, GRID as u32).build().unwrap();
    let cfg = SsdCacheConfig { min_free_bytes: 0, ..Default::default() };
    let reopen = || SsdPrefixCache::open(dir, &ns, cfg.clone()).expect("the store opens");
    let empty = times(1, reopen)[0];

    // Conversations of 131,072 tokens with a restore point every 4,096.
    let paths = strips / PATH;
    let points: Vec<u64> = (1..=32).map(|i| i * 4_096).collect();
    let segment_bytes = strips as u64 * 4096 / 256;
    let small = SsdCacheConfig { segment_bytes, chunk_bytes: segment_bytes / 4, ..cfg.clone() };
    let (cache, _) = SsdPrefixCache::open(dir, &ns, small).unwrap();
    for path in 0..paths {
        spill(&cache, &prompt(path as u64, PATH * GRID + 1), &points);
    }
    let stats = cache.stats();
    drop(cache);
    println!("\n{} KV strips and {} GDP checkpoints in {} log segments:", stats.live_strips, stats.live_checkpoints, stats.segments);
    if open {
        println!("  opening an empty directory: {empty:.1?}");
        let manifest = || {
            let files = std::fs::read_dir(dir.join(ns.dir_name())).unwrap().map(|e| e.unwrap());
            files.filter(|e| e.file_name().to_string_lossy().starts_with("MANIFEST-")).map(|e| e.metadata().unwrap().len()).max().unwrap()
        };
        println!("  its manifest: {:.1} MB", manifest() as f64 / 1e6);
        println!("  opening it: {}", spread(times(7, reopen)));
        let before = resident();
        let store = reopen();
        println!("  its index in RAM: {:.0} MB", resident().saturating_sub(before) as f64 / 1e6);
        drop(store);
        let cold = (0..7).map(|_| {
            forget(dir);
            times(1, reopen)[0]
        });
        println!("  the same after a boot: {}", spread(cold.collect()));
        let exe = std::env::current_exe().unwrap();
        println!("  naming this build of {:.1} MB: {}", exe.metadata().unwrap().len() as f64 / 1e6, spread(times(7, || this_build().unwrap())));
    }
    if lookup {
        let (cache, _) = reopen();
        let known: Vec<_> = (0..paths.min(8)).map(|i| prompt(i as u64, PATH * GRID + 1)).collect();
        let mut other = vec![0u8; 48 << 20];
        for tokens in [4_096, 16_384, 65_536, 131_072] {
            let mut took: Vec<Duration> = (0..200)
                .map(|i| {
                    // What a request after a long time finds: nothing of it in the CPU's caches.
                    other.iter_mut().step_by(64).for_each(|b| *b = b.wrapping_add(1));
                    let started = Instant::now();
                    let found = cache.find(&known[i % known.len()], 0, tokens, 128);
                    let took = started.elapsed();
                    assert_eq!(found.unwrap().position(), tokens);
                    took
                })
                .collect();
            took.sort_unstable();
            println!("  looking up {tokens} tokens: p50 {:.1?}, p99 {:.1?}", took[100], took[197]);
        }
    }
}

/// Where a restore ends: a slot, but in host memory.
struct Slot(Vec<u8>, usize);

impl Slot {
    fn put(&mut self, bytes: &[u8]) -> Result<(), String> {
        if self.1 + bytes.len() > self.0.len() {
            self.1 = 0;
        }
        self.0[self.1..self.1 + bytes.len()].copy_from_slice(bytes);
        self.1 += bytes.len();
        Ok(())
    }
}

impl RestoreSink for Slot {
    fn strip(&mut self, _: u64, state: &[u8]) -> Result<(), String> {
        self.put(state)
    }
    fn checkpoint(&mut self, _: u64, state: &[u8]) -> Result<(), String> {
        self.put(state)
    }
}

/// Records of NemoChonk-Nano: 9 KV layers of 528 + 132 B a token, and a GDP state of 28.4 MB.
fn restore_and_spill(dir: &Path) {
    let ns = NamespaceBuilder::new([7; 16], 1, 1).geometry(9, 528, 132, 28_409_856, GRID as u32).build().unwrap();
    let (cache, report) = SsdPrefixCache::open(dir, &ns, SsdCacheConfig { min_free_bytes: 0, ..Default::default() }).unwrap();
    println!("\nRecords of {} and {} B, direct I/O: {}", ns.layout().strip_bytes, ns.layout().checkpoint_bytes, report.direct_io);
    let mut slot = Slot(vec![1; 64 << 20], 0);
    for (i, tokens) in [300u64, 2_048, 8_192, 32_768].into_iter().enumerate() {
        let conversation = prompt(i as u64, tokens as usize);
        let started = Instant::now();
        spill(&cache, &conversation, &[tokens - 1]);
        let spilled = started.elapsed();
        let mut bytes = 0;
        let took = times(9, || {
            let found = cache.find(&conversation, 0, tokens - 1, 128).unwrap();
            bytes = found.bytes();
            found.run(&conversation, &mut slot).unwrap();
        });
        let rate = |t: Duration| bytes as f64 / 1e9 / t.as_secs_f64();
        let best = *took.iter().min().unwrap();
        println!(
            "  {tokens} tokens, {:.1} MB: restored in {} ({:.1} GB/s at best); made and written in {spilled:.1?} ({:.1} GB/s)",
            bytes as f64 / 1e6,
            spread(took),
            rate(best),
            rate(spilled)
        );
    }
    let s = cache.stats();
    assert_eq!((s.restore_failures, s.corrupt_records), (0, 0));
}

fn hash() {
    println!("\nHashing (SHA-256 instructions: {}):", sha256::hardware_accelerated());
    let bytes = vec![7u8; 380_160 + 256];
    for threads in [1usize, 2, 4, 8] {
        let (n, next) = (2_000, AtomicUsize::new(0));
        let started = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    while next.fetch_add(1, Ordering::Relaxed) < n {
                        std::hint::black_box(blake3::hash(&bytes));
                    }
                });
            }
        });
        println!("  BLAKE3 of KV strips, {threads} threads: {:.1} GB/s", (n * bytes.len()) as f64 / 1e9 / started.elapsed().as_secs_f64());
    }
    let tokens = prompt(1, 131_072);
    let root = NamespaceBuilder::new([7; 16], 1, 1).geometry(1, 8, 4, 256, GRID as u32).build().unwrap().key();
    let took = times(9, || chain(root, &tokens, GRID).count());
    println!("  prefix keys of 131,072 tokens: {}", spread(took));
}

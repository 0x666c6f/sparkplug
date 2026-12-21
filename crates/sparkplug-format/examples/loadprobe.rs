//! `loadprobe`: times the load path of WEIGHT_FORMAT.md §7.4 on the CPU, on a scaled copy of the
//! tiny fixture (the reference artifact's index size and section sizes, none of its weights).
//!
//! ```text
//! loadprobe make <OUT.splug> [--index-mib 36] [--sections 28] [--section-mib 128] [--materialize]
//! loadprobe open <FILE.splug> [--repeat 3] [--threads 8] [--willneed] [--no-populate] [--full]
//!                             [--mlock] [--verify-payload] [--drop-cache] [--baseline]
//! ```
//!
//! `make` writes a sparse file: its extra sections hold no disk blocks, so `open --drop-cache`
//! measures what the kernel spends instantiating page cache and page tables, not a disk. With
//! `--materialize` the extra sections are written as noise and a cold open reads them from disk.
//! `--drop-cache` advises the kernel to drop *that file's* pages before each open. `--baseline`
//! also times what the M1 reader did for the index: one `pread` of the region, one BLAKE3 over
//! it on one thread, and the CRC32C and BLAKE3 of every metadata blob.
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use sparkplug_core::RecipeId;
use sparkplug_format::checksum::{blake3, crc32c};
use sparkplug_format::fixture::{self, Scale};
use sparkplug_format::reader::{MlockPolicy, MmapStore, OpenOptions, Validation};
use sparkplug_format::{pagecache, Artifact};

fn value<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn make(out: &Path, args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile_dir()?;
    let (_, report) = fixture::build_artifact(&dir, 7, RecipeId::W25_INT4_MXFP8)?;
    let scale = Scale {
        index_bytes: value(args, "--index-mib", 36u64) << 20,
        extra_sections: value(args, "--sections", 28u32),
        extra_section_bytes: value(args, "--section-mib", 128u64) << 20,
        materialize: args.iter().any(|a| a == "--materialize"),
    };
    let bytes = fixture::inflate(&report.output, out, scale)?;
    std::fs::remove_dir_all(&dir)?;
    println!(
        "{}: {bytes} bytes ({:.2} GiB), index region {} MiB, {} extra sections of {} MiB",
        out.display(),
        bytes as f64 / (1u64 << 30) as f64,
        scale.index_bytes >> 20,
        scale.extra_sections,
        scale.extra_section_bytes >> 20
    );
    Ok(())
}

fn tempfile_dir() -> std::io::Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("loadprobe-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// What the M1 reader spent on the index: `pread` into a vector, BLAKE3 on one thread, then the
/// CRC32C and BLAKE3 of each metadata section.
fn baseline(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let (art, file) = Artifact::open(path)?;
    let n = (art.header.payload_offset - 4096) as usize;
    let t = Instant::now();
    let mut index = vec![0u8; n];
    file.read_exact_at(&mut index, 4096)?;
    let pread_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let d = blake3(&index);
    let hash_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut meta_bytes = 0u64;
    for s in art.sections.iter().filter(|s| s.kind().is_some_and(|k| k.is_meta())) {
        let b = &index[(s.offset - 4096) as usize..(s.offset - 4096 + s.bytes) as usize];
        assert!(crc32c(b) == s.crc32c && blake3(b) == s.blake3);
        meta_bytes += s.bytes;
    }
    let meta_s = t.elapsed().as_secs_f64();
    assert_eq!(d, art.header.index_blake3);
    println!(
        "baseline (M1 reader): index {} B · pread {:.1} ms · blake3 on one thread {:.1} ms · metadata crc32c+blake3 over {} B {:.1} ms · sum {:.1} ms",
        n,
        pread_s * 1e3,
        hash_s * 1e3,
        meta_bytes,
        meta_s * 1e3,
        (pread_s + hash_s + meta_s) * 1e3
    );
    Ok(())
}

fn open(path: &Path, args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let has = |f: &str| args.iter().any(|a| a == f);
    let opts = OpenOptions {
        populate: !has("--no-populate"),
        populate_threads: value(args, "--threads", 8usize),
        willneed: has("--willneed"),
        validation: if has("--full") { Validation::Full } else { Validation::Serving },
        mlock: if has("--mlock") { MlockPolicy::On } else { MlockPolicy::Auto },
        verify_payload: has("--verify-payload"),
        ..OpenOptions::default()
    };
    if has("--baseline") {
        baseline(path)?;
    }
    println!(
        "{:>3} {:>9} {:>9} {:>11} {:>9} {:>9} {:>9} {:>10} {:>9}",
        "run", "verify_ms", "map_ms", "populate_ms", "mlock_ms", "payld_ms", "total_ms", "pmd_GiB", "smaps_ms"
    );
    for run in 0..value(args, "--repeat", 3u32) {
        if has("--drop-cache") {
            pagecache::drop_file(&std::fs::File::open(path)?);
        }
        let (store, rep) = MmapStore::open_host(path, opts)?;
        let t = Instant::now();
        let pmd = store.pmd_mapped_bytes();
        let smaps_s = t.elapsed().as_secs_f64();
        println!(
            "{:>3} {:>9.2} {:>9.2} {:>11.2} {:>9.2} {:>9.2} {:>9.2} {:>10.3} {:>9.2}",
            run,
            rep.verify_s * 1e3,
            rep.map_s * 1e3,
            rep.populate_s * 1e3,
            rep.mlock_s * 1e3,
            rep.verify_payload_s * 1e3,
            rep.total_s * 1e3,
            pmd as f64 / (1u64 << 30) as f64,
            smaps_s * 1e3
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match (args.first().map(String::as_str), args.get(1)) {
        (Some("make"), Some(out)) => make(Path::new(out), &args[2..]),
        (Some("open"), Some(file)) => open(Path::new(file), &args[2..]),
        _ => {
            eprintln!("usage: loadprobe make <OUT.splug> [--index-mib N] [--sections N] [--section-mib N] [--materialize]\n       loadprobe open <FILE.splug> [--repeat N] [--threads N] [--willneed] [--no-populate] [--full] [--mlock] [--verify-payload] [--drop-cache] [--baseline]");
            std::process::exit(2);
        }
    }
}

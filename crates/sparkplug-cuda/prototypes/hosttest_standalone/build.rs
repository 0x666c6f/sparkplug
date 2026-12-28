//! Compiles the kernels of ../hosttest under the emulator in `SPARKPLUG_CUDA_SIM_ROOT`, a checkout of
//! https://github.com/0x666c6f/cuda-emulator, through the headers and the runtime shim in `adapter`. It stops if the checkout
//! is not the pinned content, and if a file was compiled with a header of another emulator.
use std::path::{Path, PathBuf};
use std::{env, fs};

/// The two change together. The commit is for people; what is compared is `content`.
const COMMIT: &str = "44f784fd47c6f0e4522c19ff15ec2c5df9906b1f";
const CONTENT: &str = "d6877c12c2c0a847733b4a52433a64256632638f84dc6552b647781d8f1939a3";

const HOST: &str = "../hosttest";
const PARTS: [&str; 1] = ["emu"];
/// What Sparkplug's kernels need between them and the emulator: common.cuh with its PTX replaced, and a runtime.
const ADAPTER: &str = "adapter";
/// The files of ../hosttest/emu that are not its emulator.
const UNITS: [&str; 7] = ["barrier_fixture.cpp", "k03_emu.cpp", "k08_columns_emu.cpp", "k08_emu.cpp", "k08_prefill_emu.cpp", "k11_emu.cpp", "p1_emu.cpp"];
const UNIT_HEADERS: [&str; 1] = ["k08_emu_common.h"];

/// Every file below `dir`, in the order of the paths.
fn files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let entry = entry.unwrap();
        let (path, kind) = (entry.path(), entry.file_type().unwrap());
        if kind.is_dir() {
            out.extend(files(&path));
        } else {
            assert!(kind.is_file(), "{} is not a regular file", path.display());
            out.push(path);
        }
    }
    out.sort();
    out
}

fn name(path: &Path) -> &str {
    path.file_name().unwrap().to_str().unwrap()
}

/// One hash over the path, the length and the bytes of each file, so that a file too many counts as well.
fn content(root: &Path, files: &[PathBuf]) -> String {
    let mut hash = blake3::Hasher::new();
    for path in files {
        let (rel, bytes) = (path.strip_prefix(root).unwrap().to_str().unwrap(), fs::read(path).unwrap());
        hash.update(format!("{rel}\0{}\0", bytes.len()).as_bytes()).update(&bytes);
    }
    hash.finalize().to_hex().to_string()
}

/// The files that a rule of make names behind its target, as g++ -MD writes it.
fn dependencies(rule: &str) -> Vec<PathBuf> {
    let rule = rule.replace("\\\n", " ").replace("\\ ", "\0");
    rule.split_whitespace().skip(1).map(|p| PathBuf::from(p.replace('\0', " "))).collect()
}

/// Quoted includes look beside the file first, and an environment variable may add a directory: ask the compiler what it read.
/// A header with the name of one of theirs has to come from the pinned emulator or the adapter. Nothing may come from
/// ../hosttest/emu, or from a part of the checkout that is not pinned.
fn check_headers(rule: &Path, root: &Path, adapter: &Path, known: &[&str]) {
    let host = fs::canonicalize(HOST).unwrap().join("emu");
    let core = root.join("emu/cuda_emu.h");
    let mut found = false;
    for path in dependencies(&fs::read_to_string(rule).unwrap()) {
        let real = fs::canonicalize(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let ours = PARTS.iter().any(|part| real.starts_with(root.join(part))) || real.starts_with(adapter);
        let other = real.starts_with(&host) || !ours && (real.starts_with(root) || known.contains(&name(&real)));
        assert!(!other, "{}: {} is not of the pinned emulator or its adapter", rule.display(), real.display());
        found |= real == core;
    }
    assert!(found, "{}: compiled without the pinned emulator", rule.display());
}

fn main() {
    println!("cargo:rerun-if-env-changed=SPARKPLUG_CUDA_SIM_ROOT");
    for d in [
        "build.rs",
        "Cargo.toml",
        ADAPTER,
        "../hosttest/emu",
        "../hosttest/tests",
        "../p1_mxf4",
        "../k03_small_m",
        "../../kernels",
        "../../shim",
        "../../include",
    ] {
        println!("cargo:rerun-if-changed={d}");
    }

    let root = env::var_os("SPARKPLUG_CUDA_SIM_ROOT").map(PathBuf::from).expect("SPARKPLUG_CUDA_SIM_ROOT has to name a checkout of the emulator");
    assert!(root.is_absolute(), "SPARKPLUG_CUDA_SIM_ROOT has to be an absolute path");
    let root = fs::canonicalize(&root).unwrap_or_else(|e| panic!("{}: {e}", root.display()));
    let mut pinned = Vec::new();
    for part in PARTS {
        println!("cargo:rerun-if-changed={}", root.join(part).display());
        pinned.extend(files(&root.join(part)));
    }
    let found = content(&root, &pinned);
    assert!(found == CONTENT, "{} has the content {found}. The pin is {CONTENT}, commit {COMMIT}", root.display());
    println!("cargo:warning=emulator {COMMIT}, content {found}, in {}", root.display());

    // Nothing of ../hosttest may be left out in silence.
    let emulator: Vec<&str> = pinned.iter().map(|p| name(p)).collect();
    for path in files(&Path::new(HOST).join("emu")) {
        let n = name(&path);
        assert!(UNITS.contains(&n) || UNIT_HEADERS.contains(&n) || emulator.contains(&n), "{n} is new in ../hosttest/emu: add it to UNITS or UNIT_HEADERS");
    }
    let manifest = fs::read_to_string("Cargo.toml").unwrap();
    for path in files(&Path::new(HOST).join("tests")) {
        assert!(manifest.contains(&format!("\"{}\"", path.display())), "{} is not in Cargo.toml", path.display());
    }

    let adapter = fs::canonicalize(ADAPTER).unwrap();
    // Copies, because a quoted include takes the file beside it first: there is no cuda_emu.h beside these.
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("standalone");
    if out.exists() {
        fs::remove_dir_all(&out).unwrap();
    }
    let units = out.join("units");
    fs::create_dir_all(&units).unwrap();
    for n in UNITS.iter().chain(&UNIT_HEADERS) {
        fs::copy(Path::new(HOST).join("emu").join(n), units.join(n)).unwrap();
    }

    cc::Build::new()
        .cpp(true)
        .out_dir(&out)
        .std("c++17")
        .opt_level(2)
        .warnings(false)
        // As in ../hosttest/build.rs, which has the reasons. -MD is for check_headers.
        .flags(["-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off", "-Wno-unknown-pragmas", "-Wno-attributes", "-MD"])
        // The adapter first: its cuda_emu.h and mxf4_emu.h stand before the emulator's, which it names "emu/…" from the root.
        .includes([adapter.clone(), root.clone(), root.join("emu"), root.join("emu/include")])
        // The units say "../../../kernels/…": from ../hosttest/src that is the same file as from ../hosttest/emu.
        .includes(["../../kernels", "../../shim", "../../include", "../hosttest/src"])
        .files([root.join("emu/cuda_emu.cpp"), adapter.join("runtime.cpp")])
        .files(UNITS.iter().map(|n| units.join(n)))
        .compile("prototypes_emu");

    let rules: Vec<PathBuf> = files(&out).into_iter().filter(|p| p.extension().is_some_and(|e| e == "d")).collect();
    assert_eq!(rules.len(), UNITS.len() + 2, "a list of headers for each compiled file");
    let local = files(&adapter);
    let known: Vec<&str> = emulator.iter().copied().chain(local.iter().map(|p| name(p))).collect();
    for rule in &rules {
        check_headers(rule, &root, &adapter, &known);
    }
}

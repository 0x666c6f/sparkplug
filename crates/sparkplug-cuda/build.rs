//! The ABI checks run separately in sparkplug-cuda-abi so changes to sparkplug-core
//! do not rerun nvcc.
//!
//! With the `cuda` feature: compiles `shim/rt.cpp` and every `kernels/*.cu` with nvcc
//! (`-arch=sm_121a -O3 -std=c++17`), archives them into `libsparkplug_kernels.a` and links
//! `cudart`. `SPARKPLUG_CUDA_CHECK_ONLY=1` skips nvcc and only type-checks the FFI layer
//! (`cargo check --features cuda` on a machine without the toolkit).
//!
//! Every kernel object is then disassembled (`cuobjdump -sass`) and checked for a known ptxas
//! miscompile, see `sass_uniform_lea_hazards`.
//!
//! Environment: `NVCC` (compiler path), `CUDA_HOME` / `CUDA_PATH` (toolkit root, default
//! `/usr/local/cuda`), `SPARKPLUG_CUDA_ARCH` (default `sm_121a`), `SPARKPLUG_NVCC_FLAGS` (extra flags),
//! `SPARKPLUG_SKIP_SASS_LINT` (skip the machine-code check).
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=include/sparkplug_cuda.h");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=include/sparkplug_m2.h");
    println!("cargo:rerun-if-changed=include/sparkplug_s2.h");
    println!("cargo:rerun-if-changed=include/sparkplug_vision.h");
    println!("cargo:rerun-if-changed=include/sparkplug_columns.h");
    println!("cargo:rerun-if-env-changed=SPARKPLUG_CUDA_CHECK_ONLY");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        if std::env::var("SPARKPLUG_CUDA_CHECK_ONLY").as_deref() == Ok("1") {
            println!("cargo:warning=sparkplug-cuda: check-only build of the cuda feature (no kernels linked)");
            return;
        }
        build_kernels(&out);
    } else {
        // Cargo runs the same build script for the library and its unit tests. Only the
        // tests link the stub archive or require a host C++ compiler.
        // The stubs disable cc's Cargo metadata, so supply just their search path.
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rerun-if-changed=shim");
        println!("cargo:rerun-if-changed=tests/capture");
        println!("cargo:rerun-if-changed=kernels/k08_s2.cuh");
        println!("cargo:rerun-if-changed=tests/mxfp4_s2");
        host_test_library("capture_test", "capture_stub_failed", "tests/capture/shim.cpp", &["tests/capture", "include"]);
        host_test_library("s2_scales_test", "s2_scales_failed", "tests/mxfp4_s2/scales.cpp", &["kernels"]);
    }
}

/// Compiles a C++ file that only tests link. Where that fails the crate still builds, with `failed` set: the
/// tests that need the library say so instead of compiling.
fn host_test_library(name: &str, failed: &str, file: &str, include: &[&str]) {
    println!("cargo:rustc-check-cfg=cfg({failed})");
    if let Err(e) = cc::Build::new().cpp(true).std("c++17").includes(include).file(file).cargo_metadata(false).try_compile(name) {
        println!("cargo:warning=Could not build {file} for the tests: {e}");
        println!("cargo:rustc-cfg={failed}");
    }
}

fn cuda_home() -> PathBuf {
    ["CUDA_HOME", "CUDA_PATH"].iter().find_map(std::env::var_os).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/usr/local/cuda"))
}

/// The instruction text of one `cuobjdump -sass` line (`/*0120*/  UIADD3.64 UR44, … ;  /* … */`). The address
/// has at least four digits, and five past 64 KiB, where the largest kernels end.
fn sass_instruction(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix("/*")?;
    let (addr, rest) = rest.split_once("*/")?;
    if addr.len() < 4 || !addr.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(rest.split(';').next()?.trim())
}

/// Finds 64-bit uses of a 32-bit uniform LEA in SASS text: `(function, instruction)` pairs.
///
/// ptxas 13.0.88 for sm_121a can lower `pointer + index · scale`, when both operands are kernel
/// parameters held in uniform registers, to a single `ULEA` (32 bits, no `.HI` half) and then use
/// the register pair, whose high word it zeroed, as a 64-bit address: the kernel reads below
/// 4 GiB and faults (M1_NOTES.md, "ptxas uniform LEA"). Legitimate `ULEA`s either compute 32-bit
/// values (in practice shared-memory addresses), which no 64-bit integer instruction consumes, or
/// are the low half of a 64-bit LEA completed by a `ULEA.HI.X` on the next register.
fn sass_uniform_lea_hazards(sass: &str) -> Vec<(String, String)> {
    let mut found = vec![];
    let mut function = String::new();
    let mut narrow: Vec<String> = vec![]; // uniform registers holding a 32-bit LEA result
    for line in sass.lines() {
        if let Some((_, f)) = line.split_once("Function :") {
            function = f.trim().to_string();
            narrow.clear();
            continue;
        }
        let Some(ins) = sass_instruction(line) else { continue };
        let body = if ins.starts_with('@') { ins.split_once(' ').map_or("", |x| x.1).trim_start() } else { ins };
        let (mnemonic, operands) = body.split_once(' ').unwrap_or((body, ""));
        let ops: Vec<&str> = operands.split(',').map(str::trim).collect();
        let dest = ops.first().copied().unwrap_or("");
        let reads = |reg: &str| ops.iter().skip(1).any(|o| o.trim_matches(|c| c == '[' || c == ']').split(['.', '+', '-']).next() == Some(reg));
        let wide_int = mnemonic.contains(".64") && !["LDS", "STS", "LDL", "STL", "LDG", "STG", "LDC", "LDCU"].iter().any(|m| mnemonic.starts_with(m));
        for reg in &narrow {
            if (wide_int && reads(reg)) || operands.contains(&format!("{reg}.64")) {
                found.push((function.clone(), ins.to_string()));
            }
        }
        // An instruction overwrites every register it writes, not only the one named: `.64`/`.WIDE`
        // forms write a pair and `.128` forms (CUDA 13.5 emits `LDCU.128 UR4, c[0x0][…]`) write
        // four consecutive registers. Forgetting the higher ones left a stale ULEA mark on, e.g.,
        // UR5 and raised a false alarm on the next 64-bit use of UR4 (k_expert_line<0,1,3,2>).
        let written = sass_written_registers(mnemonic, dest);
        narrow.retain(|r| !written.contains(r));
        if mnemonic == "ULEA" && dest.starts_with("UR") {
            narrow.push(dest.to_string());
        }
        // `ULEA URn, UPc, …` followed by `ULEA.HI.X URn+1, …, UPc` is the correct 64-bit form:
        // the high half arrives with the carry, so URn is the low word of a full address.
        if mnemonic.starts_with("ULEA.HI") {
            if let Some(low) = dest.strip_prefix("UR").and_then(|n| n.parse::<u32>().ok()).and_then(|n| n.checked_sub(1)) {
                let low = format!("UR{low}");
                narrow.retain(|r| *r != low);
            }
        }
    }
    found
}

/// The registers an instruction writes: its destination, widened to the pair (`.64`, `.WIDE`) or
/// quad (`.128`) the mnemonic names. Non-register destinations (predicates, memory) give one entry.
fn sass_written_registers(mnemonic: &str, dest: &str) -> Vec<String> {
    let width = if mnemonic.contains(".128") {
        4
    } else if mnemonic.contains(".64") || mnemonic.contains(".WIDE") {
        2
    } else {
        1
    };
    let (prefix, digits) = if let Some(n) = dest.strip_prefix("UR") {
        ("UR", n)
    } else if let Some(n) = dest.strip_prefix('R') {
        ("R", n)
    } else {
        ("", "")
    };
    match digits.parse::<u32>() {
        Ok(n) => (n..n + width).map(|i| format!("{prefix}{i}")).collect(),
        Err(_) => vec![dest.to_string()],
    }
}

#[cfg(test)]
mod sass_tests {
    use super::*;

    #[test]
    fn ldcu_128_clears_all_four_registers() {
        let sass = "Function : k
        /*0010*/  ULEA UR5, UR6, UR7, 0x2 ;
        /*0020*/  LDCU.128 UR4, c[0x0][0x380] ;
        /*0030*/  UIADD3.64 UR8, UR4, UR10, URZ ;
";
        assert!(sass_uniform_lea_hazards(sass).is_empty());
    }

    #[test]
    fn truncated_ulea_still_detected() {
        let sass = "Function : k
        /*0010*/  ULEA UR4, UR6, UR7, 0x2 ;
        /*0020*/  LDG.E R2, desc[UR8][UR4.64] ;
";
        assert_eq!(sass_uniform_lea_hazards(sass).len(), 1);
    }

    #[test]
    fn code_past_64_kib_is_checked_too() {
        let sass = "Function : k
        /*fff0*/  ULEA UR4, UR6, UR7, 0x2 ;
        /*10000*/  LDG.E R2, desc[UR8][UR4.64] ;
";
        assert_eq!(sass_uniform_lea_hazards(sass).len(), 1);
    }

    #[test]
    fn written_register_widths() {
        assert_eq!(sass_written_registers("LDCU.128", "UR4"), ["UR4", "UR5", "UR6", "UR7"]);
        assert_eq!(sass_written_registers("LDCU.64", "UR4"), ["UR4", "UR5"]);
        assert_eq!(sass_written_registers("IMAD.WIDE.U32", "R2"), ["R2", "R3"]);
        assert_eq!(sass_written_registers("ULEA", "UR9"), ["UR9"]);
        assert_eq!(sass_written_registers("ISETP.GE.AND", "P0"), ["P0"]);
    }
}

/// Disassembles a kernel object and fails the build on the uniform-LEA hazard.
/// `SPARKPLUG_SKIP_SASS_LINT=1` skips the check (for toolkits without `cuobjdump`).
fn sass_lint(nvcc: &Path, src: &Path, obj: &Path) -> Option<String> {
    if std::env::var_os("SPARKPLUG_SKIP_SASS_LINT").is_some() {
        return None;
    }
    let tool = nvcc.with_file_name("cuobjdump");
    let out = match Command::new(&tool).arg("-sass").arg(obj).output() {
        Ok(o) if o.status.success() => o,
        Ok(o) => return Some(format!("{}: {} failed: {}", src.display(), tool.display(), String::from_utf8_lossy(&o.stderr))),
        Err(e) => {
            return Some(format!(
                "{}: cannot run {} ({e}); set SPARKPLUG_SKIP_SASS_LINT=1 to build without the machine-code check",
                src.display(),
                tool.display()
            ))
        }
    };
    let hazards = sass_uniform_lea_hazards(&String::from_utf8_lossy(&out.stdout));
    if hazards.is_empty() {
        return None;
    }
    let mut msg = format!(
        "{}: ptxas emitted a 32-bit uniform LEA whose result is used as a 64-bit value (truncated address).\n\
         Resolve the pointer on the host and pass it as a kernel parameter (see SpkGroupsView in kernels/common.cuh).\n",
        src.display()
    );
    for (function, ins) in hazards.iter().take(8) {
        let _ = writeln!(msg, "  {function}: {ins}");
    }
    Some(msg)
}

/// Keep the compiler and its machine-code check in the same worker. Sources take very
/// different times to compile, so each free worker takes the next one.
pub(crate) fn run_jobs<T: Sync>(jobs: &[T], limit: usize, run: impl Fn(&T) -> Option<String> + Sync) -> Vec<String> {
    use std::sync::Mutex;

    let pending = Mutex::new(jobs.iter().enumerate());
    let errors = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..limit.max(1).min(jobs.len()) {
            scope.spawn(|| loop {
                let next = pending.lock().unwrap().next();
                let Some((index, job)) = next else { break };
                if let Some(message) = run(job) {
                    errors.lock().unwrap().push((index, message));
                }
            });
        }
    });
    let mut errors = errors.into_inner().unwrap();
    errors.sort_unstable_by_key(|e| e.0);
    errors.into_iter().map(|(_, message)| message).collect()
}

/// Compiles the shim and the kernels with at most Cargo's `NUM_JOBS` concurrent nvcc calls and links them with cudart.
fn build_kernels(out: &Path) {
    for v in ["NVCC", "CUDA_HOME", "CUDA_PATH", "SPARKPLUG_CUDA_ARCH", "SPARKPLUG_NVCC_FLAGS", "SPARKPLUG_SKIP_SASS_LINT"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let home = cuda_home();
    let nvcc = std::env::var_os("NVCC").map(PathBuf::from).unwrap_or_else(|| home.join("bin/nvcc"));
    let arch = std::env::var("SPARKPLUG_CUDA_ARCH").unwrap_or_else(|_| "sm_121a".into());
    let extra: Vec<String> = std::env::var("SPARKPLUG_NVCC_FLAGS").map(|s| s.split_whitespace().map(String::from).collect()).unwrap_or_default();

    let mut sources = vec![PathBuf::from("shim/rt.cpp")];
    let mut kernels: Vec<PathBuf> =
        std::fs::read_dir("kernels").expect("kernels/").filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "cu")).collect();
    kernels.sort();
    sources.extend(kernels);
    for dir in ["shim", "kernels", "include"] {
        println!("cargo:rerun-if-changed={dir}");
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            println!("cargo:rerun-if-changed={}", e.path().display());
        }
    }

    let jobs: Vec<(PathBuf, PathBuf)> = sources
        .iter()
        .map(|src| {
            let stem = src.file_stem().unwrap().to_string_lossy().into_owned();
            (src.clone(), out.join(format!("spk_{stem}.o")))
        })
        .collect();
    let limit = std::env::var("NUM_JOBS").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
    let failures = run_jobs(&jobs, limit, |(src, obj)| {
        let mut cmd = Command::new(&nvcc);
        cmd.arg(format!("-arch={arch}")).args(["-O3", "-std=c++17", "-Xcompiler", "-fPIC", "-Iinclude", "-Ishim", "-Ikernels"]);
        cmd.args(&extra).arg("-c").arg(src).arg("-o").arg(obj);
        match cmd.output() {
            Ok(o) if o.status.success() => {
                let warn = String::from_utf8_lossy(&o.stderr);
                for l in warn.lines().filter(|l| l.contains("warning")) {
                    println!("cargo:warning={l}");
                }
                if src.extension().is_some_and(|x| x == "cu") {
                    sass_lint(&nvcc, src, obj)
                } else {
                    None
                }
            }
            Ok(o) => Some(format!("{}:\n{}{}", src.display(), String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))),
            Err(e) => Some(format!("{}: cannot run {}: {e}", src.display(), nvcc.display())),
        }
    });
    if !failures.is_empty() {
        panic!("sparkplug-cuda: nvcc failed\n{}", failures.join("\n"));
    }
    let lib = out.join("libsparkplug_kernels.a");
    let _ = std::fs::remove_file(&lib);
    let status = Command::new("ar").arg("crs").arg(&lib).args(jobs.iter().map(|j| &j.1)).status().expect("ar");
    assert!(status.success(), "sparkplug-cuda: ar failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=sparkplug_kernels");
    for d in ["lib64", "targets/sbsa-linux/lib", "targets/x86_64-linux/lib"] {
        let p = home.join(d);
        if p.is_dir() {
            println!("cargo:rustc-link-search=native={}", p.display());
        }
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

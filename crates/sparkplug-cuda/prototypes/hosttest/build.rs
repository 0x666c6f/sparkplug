//! Compiles the prototypes for the host. `CUDA_HOME` / `CUDA_PATH` as in ../../build.rs: only headers are used.
use std::path::PathBuf;

fn main() {
    let cuda = ["CUDA_HOME", "CUDA_PATH"].iter().find_map(std::env::var_os).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(2)
        .warnings(false)
        // Kernels read shared memory as bytes, words and floats; a fiber's longjmp leaves its stack; a
        // kernel's `extern __shared__` array is a thread_local without an initialiser to call.
        .flags(["-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-Wno-unknown-pragmas", "-Wno-attributes"])
        .includes(["emu", "../../kernels", "../../shim", "../../include"])
        .include(cuda.join("include"))
        .files(["emu/cuda_emu.cpp", "emu/p1_emu.cpp", "emu/k03_emu.cpp"])
        .compile("prototypes_emu");
    for d in ["emu", "../p1_mxf4", "../k03_small_m", "../../kernels", "../../shim/rt_internal.h", "../../include"] {
        println!("cargo:rerun-if-changed={d}");
    }
}

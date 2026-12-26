//! Compiles the prototypes for the host. It takes a C++ compiler and nothing of CUDA: emu/include has what the sources
//! name of the toolkit's headers.
fn main() {
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(2)
        .warnings(false)
        // Kernels read shared memory as bytes, words and floats; a fiber's longjmp leaves its stack; a
        // kernel's `extern __shared__` array is a thread_local without an initialiser to call; and g++ may
        // make one instruction of a product and a sum that the device rounds apart (emu/arith.h).
        .flags(["-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off", "-Wno-unknown-pragmas", "-Wno-attributes"])
        .includes(["emu", "emu/include", "../../kernels", "../../shim", "../../include"])
        .files([
            "emu/cuda_emu.cpp",
            "emu/p1_emu.cpp",
            "emu/k03_emu.cpp",
            "emu/k11_emu.cpp",
            "emu/k08_emu.cpp",
            "emu/k08_columns_emu.cpp",
            "emu/k08_prefill_emu.cpp",
            "emu/barrier_fixture.cpp",
        ])
        .compile("prototypes_emu");
    for d in ["emu", "../p1_mxf4", "../k03_small_m", "../../kernels", "../../shim/rt_internal.h", "../../include"] {
        println!("cargo:rerun-if-changed={d}");
    }
}

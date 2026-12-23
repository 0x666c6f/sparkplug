# ADR-001: Rust host, minimal CUDA behind a tiny C interface

**Status:** accepted (2026-12-20)

sparkplug is a Rust workspace that owns everything except arithmetic on the GPU; CUDA is confined to
fourteen `.cu` files (one per kernel family) and one runtime shim, compiled by `build.rs` with
`nvcc -arch=sm_121a` and reached through a single C header of 30 functions (16 runtime, 14 launchers;
29 as first designed, the 16th runtime function is the residency probe's streaming read). As built in
M1 the fourteen families live in ten kernel files plus `stream.cu`, families that share operand decode
sharing a file; the confinement is what the decision is about, and it holds. It has grown since to 21 `.cu`
files and 36 functions (20 runtime, 16 launchers), with two small headers beside the first
([ARCHITECTURE.md](../ARCHITECTURE.md) §5).
The host emits kernel calls; it never contains CUDA API calls, and the `.cu` files never contain policy.

## Context

The baseline spends 5.83 ms of a 23.06 ms decode step outside memory traffic `[STUDY §1.7]`, in a Python
step loop, a scheduler and a sampler built for many tenants. The native alternative that exists,
spark.cu, puts host and kernels in one C++/CUDA code base. This project is also a public showcase: the
host must be readable and testable by people without a GB10.

## Considered options

| Option | Why not |
|---|---|
| Keep optimising inside vLLM | The study's best stack projects to 101–104 tok/s and a ceiling of 107 at peak bandwidth "with today's residual" `[STUDY §1.7]`; the residual is structural to the host. |
| One C++/CUDA program (the spark.cu shape) | Works, but host logic — state machines, prefix cache, HTTP, parsers, converter — gains nothing from C++ and loses memory safety and the test tooling. Kernels and host cannot be tested apart. |
| Rust with a CUDA binding crate (`cust`, `cudarc`) calling the driver API from Rust | Puts graph capture, registration and stream management — the parts most sensitive to driver behaviour on the GB10 — behind a third-party abstraction, and still needs `.cu` files for kernels. |
| Rust host generating kernels (Triton-like or a Rust GPU DSL) | No mature path to hand-tuned `sm_121a` tensor-core kernels; the baseline's fastest kernels are hand-written CUDA. |
| **Rust host + hand-written `.cu` + hand-written C header** | Chosen. |

## Decision details

- The C interface is plain data: fixed-layout structs, device addresses, one status code. No callbacks,
  no ownership transfer except opaque runtime and graph handles.
- `build.rs` generates size and offset assertions so that a mismatch between the header and the Rust
  `#[repr(C)]` mirrors fails the build.
- The interface is the `Backend` seam: `CudaBackend` forwards calls to the launchers; `ReferenceBackend`
  executes the same calls in scalar Rust. Two adapters make the seam real and make the reference backend
  the definition of each kernel family's result.
- All FFI calls are made from one engine thread.

## Consequences

- Everything above the FFI builds and tests without a GPU; this is what allowed M0 to be planned while
  the GPU of Spark A was busy.
- Adding a kernel family means touching exactly three places: a `.cu` file, the header, and the
  reference implementation. (2026-12-23: and the Rust side of the header: the call and its arguments in
  `sparkplug-core/src/backend.rs`, the declaration and the launch in `sparkplug-cuda/src/{ffi,device}.rs`, and its
  tolerances in `shadow.rs`.)
- The project needs `nvcc` and a C++ toolchain at build time when the `cuda` feature is on.
- Hand-written kernels are the project's main cost and its main asset; there is no escape hatch to a
  generic library when a kernel is slow.
- Kernels ported from spark.cu carry its MIT notice (© 2026 André Ginja) inside an Apache-2.0 project.

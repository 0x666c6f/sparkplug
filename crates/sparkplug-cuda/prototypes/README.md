# Prototypes: MXFP4 prefill on the FP4 tensor core, and K03 for small matrices

Compiled for sm_121a and tested on the CPU. **Nothing here has run on a GPU.** Nothing here is part of the build: `build.rs`
compiles `kernels/*.cu` only, and no production file includes anything from this directory.

What the prototypes are worth, and why, is in [docs/P1_P2_P3_PREP.md](../../../docs/P1_P2_P3_PREP.md).

| Path | What it is |
|---|---|
| `p1_mxf4/mxf4.cuh` | An MXFP4 record of the checkpoint as the operand of `mma…kind::mxf4.block_scale`: fragments, UE8M0 scale words, selectors; FP16 activations as exact FP4 digits |
| `p1_mxf4/groups.cuh` | Routes grouped by expert, padded to 16 (or 32) lanes |
| `p1_mxf4/p1_experts.{h,cu}` | `spk_p1_mxfp4_prefill`: K08 for a prefill window, in three block shapes |
| `p1_mxf4/probe.cuh` | Operands read back through the instruction, on the CPU and on the device |
| `k03_small_m/` | `spk_small_linear`: K03 for few tiles and up to 8 rows, with column slices summed in the block, split K without atomics, stagger |
| `hosttest/` | The CPU tests. They run the kernel sources above under an emulation of the instruction and compare with `sparkplug-core` |
| `bench/bench.cu` | `proto_bench`, for the lane that owns the GPU |
| `patches/` | Changes to production files, ready for `git apply`: two for K06 and K08, three for P2, one for P3 (`patches/README.md`) |

## Without a GPU

```
./check.sh        # CPU tests; 0 spill, 0 stack, no 32-bit ULEA; the FP4 MMA in every GEMM of P1
./build.sh        # compiles and links proto_bench into /tmp/sparkplug-prototypes; runs nothing
```

Both use `/usr/local/cuda-13.0` and wait for `/tmp/sparkplug-quiet`. Whoever raised that flag runs them with `P1_QUIET=0`.

A file that uses the FP4 instruction needs the guard `P1_HAS_MXF4` of `mxf4.cuh`. `-arch=sm_121a` also makes PTX for plain
compute_121, which does not have the instruction, and nvcc stops there.

## On the GPU, in this order

Only the owner of the GPU, with the quiet flag up and no server running. All data is synthetic and at most 3 GB; no artifact is opened.

| Step | Command | Goes on if |
|---|---|---|
| 1 | `proto_bench check` | it prints `pass`. Otherwise the instruction is not what the CPU tests take it for, and no other result of P1 counts |
| 2 | `proto_bench rate` | `mxf4` makes at least as many MMAs a nanosecond as `f16`. At a ratio r the tensor time of P1 is 1/r of K08's |
| 3 | `proto_bench experts --alone` | a profile beats `K08`, its errors are within 5e-3, and no row differs from the same row alone |
| 4 | `proto_bench small`, also `--rows 3` | a cut beats `K03`. Only those of 8 slices and 1 part keep its bits. Independent of steps 1 to 3 |

- Apply `patches/k08-prefill-grid.patch` before step 3. Without it production's K08 launches more blocks than fit, and P1 would look
  better than it is.
- `--digits 3` and less are for timing only: their errors are outside the parity bound.
- Step 3 compares P1 with K08 for MXFP4 experts. **It says nothing about G-P1 and G-P2 as they stand**: those gates run the recipe
  `w25-int4-mxfp8`, whose trunk has no MXFP4 expert.

# Prototypes: prefill on the FP4 and FP8 tensor cores, and K03 for small matrices

Compiled for sm_121a and tested on the CPU. The two tensor-core prototypes (`p1_mxf4`, `p1_mxf8`) have run on a DGX Spark
(GB10) on 2026-12-23; `k03_small_m` has not run on a GPU. Nothing here is part of the build: `build.rs` compiles `kernels/*.cu`
only, and no production file includes anything from this directory.

What the prototypes are worth, and what was measured, is in [docs/P1_P2_P3_PREP.md](../../../docs/P1_P2_P3_PREP.md) §2.

| Path | What it is |
|---|---|
| `p1_mxf4/mxf4.cuh` | An MXFP4 record of the checkpoint as the operand of `mma…kind::mxf4.block_scale`: fragments, UE8M0 scale words, selectors; FP16 activations as exact FP4 digits |
| `p1_mxf4/groups.cuh` | Routes grouped by expert, padded to 16 (or 32) lanes |
| `p1_mxf4/p1_experts.{h,cu}` | `spk_p1_mxfp4_prefill`: K08 for a prefill window, in three block shapes |
| `p1_mxf4/probe.cuh` | Operands read back through the instruction, on the CPU and on the device |
| `p1_mxf8/mxf8.cuh` | A stored tile as the A operand of `mma…kind::mxf8f6f4.block_scale…m16n8k32`, with no copy of the matrix: MXFP8_T16 by two byte permutations a lane; INT4G32_T16 by a row's 16 values of code minus zero point, exact in E4M3, held in four registers and picked by byte permutations. BF16 activations as E4M3 with one UE8M0 scale a row |
| `p1_mxf8/p1_linear.{h,cu}` | `spk_p1_mxf8_quant` and `spk_p1_mxf8_linear`: K04 (a dense matrix over a prefill window) on the FP8 tensor core, in four cuts and three diagnostic ones. An INT4 group scale is applied by four multiply-adds an MMA, as K04 does. **Not K04's bits**: the activations are rounded to E4M3; the weights are the stored ones |
| `k03_small_m/` | `spk_small_linear`: K03 for few tiles and up to 8 rows, with column slices summed in the block, split K without atomics, stagger |
| `hosttest/` | The CPU tests of `p1_mxf4` and `k03_small_m`, of K03's `k_linear_decode` beside the second, and of K11's scan and selection for a step. They also check which positions K11 selects for prefill windows. They run the kernel sources under an emulation of the instructions and compare with `sparkplug-core`. No toolkit needed; `tools/ci/ci.sh kernels` runs them |
| `hosttest_standalone/` | The same tests under the published emulator, by hand only: [tools/ci/README.md](../../../tools/ci/README.md#the-published-emulator) |
| `bench/bench.cu`, `bench/mxf8.cuh` | `proto_bench`, for the lane that owns the GPU |
| `bench/splug_slice.py` | Cuts tiles or expert records out of an artifact, read-only, for `proto_bench accuracy` and `experts --slice` |
| `run_gpu.sh` | Runs one command on the GPU under the lane's rules: the lock, 60 GiB of free memory, 60 seconds, and the SM clock it ran at. Without the lock it runs nothing. `tools/test_run_gpu.py` tests it without a GPU |
| `patches/` | Changes to production files, ready for `git apply`: two for K06 and K08, three for P2, one for P3 (`patches/README.md`) |

## Without a GPU

```
./check.sh        # CPU tests; 0 spill, 0 stack, no 32-bit ULEA; the FP4 MMA in every GEMM of P1, the FP8 MMA in every FP8 GEMM
./build.sh        # compiles and links proto_bench into /tmp/sparkplug-prototypes; runs nothing
```

`P1_REF=DIR ./build.sh` links the production kernels of another commit instead of the checkout's: DIR holds `kernels/`,
`include/` and `shim/` of that commit (`git archive COMMIT:crates/sparkplug-cuda kernels include shim | tar -x -C DIR`). The figures of
P1_P2_P3_PREP.md §2.7 and §2.8 are against #121 (K04 and K07 after the cold-prefill work), built that way.

Both use `/usr/local/cuda-13.0` and wait for `/tmp/sparkplug-quiet`. Whoever raised that flag runs them with `P1_QUIET=0`.

A file that uses the FP4 instruction needs the guard `P1_HAS_MXF4` of `mxf4.cuh`. `-arch=sm_121a` also makes PTX for plain
compute_121, which does not have the instruction, and nvcc stops there.

## On the GPU, in this order

`run_gpu.sh` takes `/tmp/sp-gpu.lock`, or the file that `P1_LOCK` names, and waits while another run has it. The file must exist
and be readable; write access is not needed. If it is missing, cannot be opened or cannot be locked, nothing starts and the exit
status is 75, as with too little memory. Every user of the GPU must name the same file. Do not wrap the script in
`flock /tmp/sp-gpu.lock`: it would wait for its own caller. The status of the command is passed on, and is 124 after
`P1_SECONDS`. A process that the command leaves behind keeps the lock until it ends.

Only the owner of the GPU, with the quiet flag up and no server running, or through `./run_gpu.sh proto_bench …` where the
GPU is shared. Activations and routes are always synthetic, and so are the weights unless `--slice` names a file of
`splug_slice.py`; at most 3 GB of device memory, and no artifact is opened by `proto_bench` itself.

| Step | Command | Goes on if |
|---|---|---|
| 1 | `proto_bench check` | it prints `pass`. Otherwise the instruction is not what the CPU tests take it for, and no other result of P1 counts |
| 2 | `proto_bench rate` | `mxf4` makes at least as many MMAs a nanosecond as `f16`. At a ratio r the tensor time of P1 is 1/r of K08's |
| 3 | `proto_bench experts --alone` | a profile beats `K08`, its errors are within 5e-3, and no row differs from the same row alone |
| 4 | `proto_bench small`, also `--rows 3` | a cut beats `K03`. Only those of 8 slices and 1 part keep its bits. Independent of steps 1 to 3 |
| 5 | `proto_bench linear --rows N --shape NAME` | `quant + gemm` beats `K04` by 15%: the column `x K04`, a median of ratios taken turn by turn. `--copy` times the MXFP8 copy of an INT4 matrix in the same turns, for comparison only |
| 6 | `proto_bench accuracy --slice FILE` | never by itself: it prints what the FP8 path costs in accuracy on real weights, about 2.7% of a matrix's output (3.8% with an MXFP8 copy of an INT4 matrix), which is a decision and not a bound |

- `patches/k08-prefill-grid.patch` was meant to be applied before step 3. Measured: K08 takes the same time with and without it
  (16.0 and 16.0 ms a layer at 512 rows, 112.7 and 113.6 ms at 8,192).
- Steps 3 and 5 run their lines in turns and print the fastest pass beside the median, because the device's clock moves
  between 1,900 and 2,500 MHz while other jobs use the machine. Compare ratios, not times of different runs.
- Slices for step 6 and for `experts --slice`: `bench/splug_slice.py ARTIFACT` lists the tensors, `… NAME 32 OUT` writes the
  first 32 tiles or records.
- `--digits 3` and less are for timing only: their errors are outside the parity bound.
- Step 3 compares P1 with K08 for MXFP4 experts. **It says nothing about G-P1 and G-P2 as they stand**: those gates run the recipe
  `w25-int4-mxfp8`, whose trunk has no MXFP4 expert.

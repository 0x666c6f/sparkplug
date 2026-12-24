# Registers, shared memory and spills of the CUDA kernels on sm_121a

What the compiler does with every kernel in `crates/sparkplug-cuda/kernels/*.cu`, at `main` 816f28d (2026-12-22), CUDA 13.0
(ptxas V13.0.88), with the flags of `build.rs`. Nothing here ran on the GPU. Numbers without a tag are `[MEASURED-COMPILE]`;
`[REPORTED]` ones come from M1_NOTES.md or M2_NOTES.md, `[ESTIMATE]` ones are arithmetic. §9 has what `main` changed since.

## 1. Result

- **109 kernels in 17 files** (`l4_fused.cu` has none). **12 spill registers, 2 more keep a small array on the stack.** The
  other 95 have no stack frame, no spill and no access to local memory.
- **One of them matters: W2 of the W25 experts in prefill, `k_expert_gemm<2, 2, 256, 1>`.** Every pass of its tensor-core loop
  has 36 loads and stores of spilled accumulators. One pragma removes all 36 and leaves 7% fewer instructions an MMA (§2). The
  patch is ready and has not been run.
- **One launch asks for more blocks than an SM holds:** the MXFP4 experts in prefill, recipe `mxfp4` only (§4). There is a patch
  for it as well. Since then such a pass runs `k_expert_mxfp4_gemm` (`k08_prefill.cu`), one block an SM.
- The spills of K04 cost at most one load in 213 instructions. Those of the others lie outside the loops that do the work, or in
  kernels the model does not use.
- No kernel has the 32-bit uniform `LEA` that `build.rs` refuses.
- **ptxas 13.5 is no reason to change the toolkit:** 98 kernels come out with the same registers and spills, and of the other 11
  it spills more in 4 and less in none (§5).

## 2. Kernels with a spill or a stack frame

`LDL`/`STL` are the instructions that access local memory, counted in the machine code. A loop runs far more often than what is
around it, so the last column decides.

| Kernel | Used for | Registers | Stack | Spill st/ld (B) | Inside its tensor-core or innermost loops |
|---|---|---:|---:|---:|---|
| **`k_expert_gemm<2, 2, 256, 1>`** | W25 experts, W2, prefill | 80 of 80 | 48 | 188 / 172 | **20 LDL + 16 STL in 1,715 instructions (192 MMA)** |
| `k_expert_gemm<1, 1, 256, 1>` | W25 experts, W1, prefill | 80 of 80 | 40 | 76 / 44 | 1 LDL + 1 STL in 280 (48 MMA) |
| `k_linear_gemm<2>` | K04, BF16 | 80 of 80 | 16 | 32 / 24 | 1 LDL in 213 (48 MMA) |
| `k_linear_gemm<1>` | K04, MXFP8 | 80 of 80 | 16 | 24 / 24 | 1 LDL in 280 (24 MMA) |
| `k_linear_gemm<0>` | K04, INT4 | 80 of 80 | 8 | 8 / 8 | none |
| `k_head_screen<4>`, `<3>` | K13, 4 and 3 rows | 64 of 64 | 16 | 16 / 16 | 2 LDL in 1,054 to 1,378 |
| `k_head_screen<2>` | K13, 2 rows | 64 of 64 | 8 | 8 / 8 | 1 LDL in 896 to 1,049 |
| `k_linear_u4_batch<4, 24>` | K03, INT4, a batch | 80 of 80 | 8 | 8 / 12 | none |
| `k_router_gate<1, 12>` | K05, 1 row | 64 of 255 | 8 | 12 / 16 | none |
| `k_router_gate_rows` | K05, a window | 64 of 128 | 16 | 12 / 16 | 2 LDL in 1,532 |
| `k_dsa_scan<3>` | K11, 3 rows; clean since 6562d82 (§9) | 64 of 255 | 8 | 8 / 8 | none |
| `k_smqa` | K12, a head dimension that is no multiple of 32: not this model | 128 of 128 | 64 | 0 / 0 | array `acc[16]`, 9 LDL |
| `k_dsa_select` | K11 | 62 of 128 | 32 | 0 / 0 | array `c[8]`; one warp, four times a row |

**W2, the one worth a run.** Two tiles times six batches times four values are 48 accumulators. With the 16 registers of decoded
weights and the operands of an MMA that leaves about 8 of the 80 for addresses. The compiler unrolls the loop over scale groups
fourfold on top, and then keeps the four accumulators of one batch on the stack.

| Variant of `k_expert_gemm<2, 2, 256, 1>` | Stack | Spill st/ld (B) | LDL + STL in the loop | Instructions an MMA |
|---|---:|---:|---:|---:|
| as it is | 48 | 188 / 172 | 36 | 8.93 |
| **`#pragma unroll 1` on the loop over scale groups** | 16 | 32 / 16 | **0** | **8.33** |
| the scales loaded after the MMAs | 40 | 116 / 108 | 20 | 9.14 |
| the window width a constant | 40 | 148 / 136 | 28 | 8.88 |
| both of these | 32 | 112 / 104 | 20 | 9.02 |

The patch is `crates/sparkplug-cuda/prototypes/patches/k06-w2-no-spill.patch`. It changes no operation and no order of sums, so
every bit stays. What to expect: the local accesses are 2.1% of the instructions of a loop that takes about 198 ms of a
5,961-token prefill `[REPORTED]`, so about 4 ms, and up to 7% if instruction issue is what bounds it `[ESTIMATE]`. When the head
screen's shapes lost their spills they became 3 to 10% faster, although their warps changed too `[REPORTED]`.

```
git apply crates/sparkplug-cuda/prototypes/patches/k06-w2-no-spill.patch
tools/ptxas_spill_audit.py crates/sparkplug-cuda/kernels/k06_experts.cu     # stack 16, no local access in the loop
# then the device tests of the experts, G-P1 and G-P2 with --warm-passes 4, against the same commit without the patch
```

Splitting the block (two blocks of 12 warps) was tried in M1: it spilled the route pointers and was slower `[REPORTED,
M1_NOTES.md §5.7]`.

## 3. At the limit without a spill

"Cap" is the number of registers a thread can have with the threads and blocks an SM the launch bounds ask for. These kernels
are within the last unit of 8 below it. A few more live values and they spill, so run the audit after any edit:

| Kernels | Registers |
|---|---|
| K02 `k_resid_norm<4>` | 64 of 64 |
| K03 `k_linear_decode<0>`, `<1>`, `<2>` | 64 of 64 |
| K03 `k_linear_u4`, two blocks an SM | 40 of 40 |
| K03 `k_linear_u4_rows<4>`, `k_linear_u4_batch<2, 24>`, `<3, 24>` | 75, 78, 80 of 80 |
| K03 `k_linear_u4_batch<12, 16>`, `k_linear_fp16_batch<0, 2, 16>`, `<0, 3, 16>` | 125, 127, 128 of 128 |
| K09 `k_gdp_step<…>`, all four | 64 of 64 |
| K10 `k_gdp_scan`, `k_gdp_scan_rows<0>`, `<16>` | 63 of 64, 124 and 123 of 128 |
| K12 `k_smqa_tc`, two blocks an SM | 128 of 128 |
| K13 `k_head_screen<1>`; `k_head_screen_rows<8>`, `<12>`, `<16>` | 64 of 64; 168, 168, 167 of 168 |
| L1 `k_q2_screen<…>`, all five | 63 or 64 of 64 |

## 4. Where registers limit the blocks an SM holds

An SM has 65,536 registers, 1,536 threads and 102,400 B of shared memory; registers come in units of 8 a thread. `fit/SM` in the
table of §7 is how many blocks the registers allow, of how many the thread slots would. It is for a block as large as the launch
bounds permit, and it does not know the shared memory a launch asks for. So this is what the launches of this model make of it:

| Kernels | Registers allow / thread slots | The launch |
|---|---|---|
| **K08 `k_expert<1, 1, 4>`, `<1, 2, 4>`: MXFP4 experts in prefill** | 7 and 6 of 12 | **asks for 8 blocks an SM; 4 (shared memory) and 6 fit: see below** |
| K10 `k_gdp_gates`, 128 registers | 2 of 6 | thousands of blocks of 17,408 B: registers are the limit. 28 ms of the 5,961-token prefill `[REPORTED]` |
| K12 `k_smqa_tc`, 128 registers | 2 of 6 | the source asks for 2; its 26,440 B would let 3 in |
| K10 `k_gdp_scan_rows`, 124 registers | 1 of 3 at 512 threads | launched with 256 threads: two blocks an SM, so its 96 blocks fill the 48 SMs once. Every register is in use |
| K04 and the W25 experts in prefill, 80 registers | 1 of 2 | one block an SM by design; its shared memory (71,680 B in K04, 83,976 B in W2) would keep a second one out anyway |
| K03's batch kernels and `k_linear_u4_rows`, K13 `k_head_screen_rows` | 1 of 2 to 6 | one block an SM by design (`min/SM` 1) |
| K06 batch `k_expert_batch_w1`, `_w2` | 7 of 12, 3 of 6 | launched with 4 and with 1 |
| K06/K08 decode `k_expert_line` | 8 to 12 of 12 | the launch asks the device how many fit |

The launch bound of 512 threads on `k_gdp_scan_rows` is what holds ptxas to 128 registers. Without it a 129th would leave room
for one block an SM, and the scan (195 ms `[REPORTED]`) would take two rounds.

**The one launch that asks for more than fits.** `launch_stage` in `k06_experts.cu` starts 8 blocks an SM and deals the items
out in advance (`item += gridDim.x`). Over more than 8 rows of MXFP4 experts (16 since c533a09) six blocks of W2 fit, so the
other two on each SM
do their whole share after those have left. `launch_line_ep` in the same file describes the effect and asks the device for the
number. `prototypes/patches/k08-prefill-grid.patch` does the same here. It could save up to a third of W2's time if a block's
time does not depend on its neighbours, and nothing if the SM was saturated `[ESTIMATE]`. Only the recipe `mxfp4` takes this
path in prefill. It is the baseline of P1, so measure that baseline with the patch.

## 5. ptxas 13.5 on the same PTX

A read-only comparison: V13.5.79 compiled the PTX that nvcc 13.0 had made. The default toolkit was not touched. The differences
are a few registers or bytes, and none of them removes a spill.

| Kernel | 13.0 | 13.5 |
|---|---|---|
| `k_linear_u4_batch<4, 24>` | spill 8 / 12, stack 8 | spill 12 / 20, stack 16 |
| `k_linear_u4_batch<3, 24>` | no spill | **spill 4 / 12, stack 8** |
| `k_linear_gemm<0>` | spill 8 / 8, stack 8 | spill 12 / 12, stack 8 |
| `k_dsa_scan<3>` | spill 8 / 8, stack 8 | spill 12 / 12, stack 16 |
| `k_linear_u4_batch<12, 16>`, `<6, 16>`, `<2, 24>` | 125, 119, 78 registers | 126, 123, 79 |
| `k_dsa_scan<1>`, `<4>` | 40, 74 registers | 47, 77 |
| `k_head_screen_rows<24, 2, 8>` | 240 registers | 242 |
| `k_smqa_merge` | 64 registers | 63 |

## 6. How it was made, and how to run it again

`tools/ptxas_spill_audit.py` compiles each file as `build.rs` does (`nvcc -arch=sm_121a -O3 -std=c++17`) plus `-Xptxas -v`, with
`CUDA_VISIBLE_DEVICES` empty, and reads four sources: what ptxas prints (registers, stack frame, spills), `cuobjdump -res-usage`
(static shared memory, constants, the stack frame again: the tool stops if the two differ), the PTX (launch bounds) and the
machine code (`LDL`, `STL`, loops, `ULEA`). "0 bytes spill" is not enough by itself: an array indexed at run time lives on the
stack without counting as a spill.

```
tools/ptxas_spill_audit.py --md table.md --json audit.json                          # all files, about 4 minutes
tools/ptxas_spill_audit.py --compare /usr/local/cuda-13.5/bin/ptxas                 # with the comparison of §5
tools/ptxas_spill_audit.py --fail-on-spill path/to/kernel.cu                        # a gate for one file
```

It waits while `/tmp/sparkplug-quiet` is fresh; `--no-quiet` turns that off.

## 7. All kernels

`regs`: registers a thread. `cap`: the most it can have under its launch bounds. `min/SM`: blocks an SM the source asks for.
`fit/SM`: see §4. `smem`: static shared memory in bytes, 1,024 of them reserved by the system. `cmem[0]`: constant bank 0, the
parameters included. **Bold** kernels are those of §2. The row marked (function) is not a kernel but a function that was not
inlined; it is not counted among the 109.

| file | kernel | regs | cap | threads | min/SM | fit/SM | smem | cmem[0] | stack | spill st/ld | LDL/STL | instr | V13.5.79 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| k01_embed.cu | `k_embed_gather` | 30 | 255 | 256 | – | 6 | 0 | 960 | 0 | 0 / 0 | 0 / 0 | 397 | = |
| k02_resid_norm.cu | `k_resid_norm<2>` | 49 | 64 | 1024 | – | 1 | 1280 | 1012 | 0 | 0 / 0 | 0 / 0 | 918 | = |
| k02_resid_norm.cu | `k_resid_norm<4>` | 64 | 64 | 1024 | – | 1 | 1280 | 1012 | 0 | 0 / 0 | 0 / 0 | 1454 | = |
| k03_batch.cu | `k_linear_fp16_batch<1, 3, 16>` | 103 | 128 | 512 | 1 | **1** of 3 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 1177 | = |
| k03_batch.cu | `k_linear_fp16_batch<0, 3, 16>` | 128 | 128 | 512 | 1 | **1** of 3 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 1566 | = |
| k03_batch.cu | `k_linear_fp16_batch<1, 2, 16>` | 90 | 128 | 512 | 1 | **1** of 3 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 1128 | = |
| k03_batch.cu | `k_linear_fp16_batch<0, 2, 16>` | 127 | 128 | 512 | 1 | **1** of 3 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 1492 | = |
| k03_batch.cu | `k_linear_fp16_batch<1, 1, 16>` | 72 | 128 | 512 | 1 | **1** of 3 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 1079 | = |
| k03_batch.cu | `k_linear_fp16_batch<0, 1, 16>` | 102 | 128 | 512 | 1 | **1** of 3 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 1423 | = |
| k03_batch.cu | `k_linear_u4_batch<12, 16>` | 125 | 128 | 512 | 1 | **1** of 3 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 2379 | 126 regs |
| k03_batch.cu | `k_linear_u4_batch<8, 16>` | 120 | 128 | 512 | 1 | **1** of 3 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 1986 | = |
| k03_batch.cu | `k_linear_u4_batch<6, 16>` | 119 | 128 | 512 | 1 | **1** of 3 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 1936 | 123 regs |
| k03_batch.cu | **`k_linear_u4_batch<4, 24>`** | 80 | 80 | 768 | 1 | **1** of 2 | 1024 | 1016 | 8 | 8 / 12 | 3 / 2 | 1912 | spill 12 / 20, stack 16 |
| k03_batch.cu | `k_linear_u4_batch<3, 24>` | 80 | 80 | 768 | 1 | **1** of 2 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 1816 | spill 4 / 12, stack 8 |
| k03_batch.cu | `k_linear_u4_batch<2, 24>` | 78 | 80 | 768 | 1 | **1** of 2 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 1741 | 79 regs |
| k03_batch.cu | `k_linear_parts` | 40 | 128 | 512 | – | 3 | 7168 | 1016 | 0 | 0 / 0 | 0 / 0 | 1214 | = |
| k03_linear.cu | **`k_linear_gemm<2>`** | 80 | 80 | 768 | 1 | **1** of 2 | 1024 | 992 | 16 | 32 / 24 | 6 / 8 | 1211 | = |
| k03_linear.cu | `k_linear_decode<2>` | 64 | 64 | 1024 | – | 1 | 1024 | 992 | 0 | 0 / 0 | 0 / 0 | 1245 | = |
| k03_linear.cu | **`k_linear_gemm<1>`** | 80 | 80 | 768 | 1 | **1** of 2 | 1024 | 992 | 16 | 24 / 24 | 6 / 6 | 1144 | = |
| k03_linear.cu | `k_linear_decode<1>` | 64 | 64 | 1024 | – | 1 | 1024 | 992 | 0 | 0 / 0 | 0 / 0 | 1513 | = |
| k03_linear.cu | **`k_linear_gemm<0>`** | 80 | 80 | 768 | 1 | **1** of 2 | 1024 | 992 | 8 | 8 / 8 | 2 / 2 | 1086 | spill 12 / 12, stack 8 |
| k03_linear.cu | `k_linear_decode<0>` | 64 | 64 | 1024 | – | 1 | 1024 | 992 | 0 | 0 / 0 | 0 / 0 | 1459 | = |
| k03_linear.cu | `k_linear_u4_rows<4>` | 75 | 80 | 768 | 1 | **1** of 2 | 1024 | 992 | 0 | 0 / 0 | 0 / 0 | 1465 | = |
| k03_linear.cu | `k_linear_u4_rows<3>` | 71 | 80 | 768 | 1 | **1** of 2 | 1024 | 992 | 0 | 0 / 0 | 0 / 0 | 1421 | = |
| k03_linear.cu | `k_linear_u4_rows<2>` | 64 | 80 | 768 | 1 | **1** of 2 | 1024 | 992 | 0 | 0 / 0 | 0 / 0 | 1351 | = |
| k03_linear.cu | `k_linear_decode_bf16` | 40 | 255 | 256 | – | 6 | 3072 | 992 | 0 | 0 / 0 | 0 / 0 | 1319 | = |
| k03_linear.cu | `k_linear_u4` | 40 | 40 | 768 | 2 | 2 | 1024 | 992 | 0 | 0 / 0 | 0 / 0 | 1240 | = |
| k05_router.cu | `k_router_gate<8, 6>` | 64 | 255 | 128 | – | **8** of 12 | 1024 | 1076 | 0 | 0 / 0 | 0 / 0 | 1700 | = |
| k05_router.cu | `k_router_gate<3, 12>` | 72 | 255 | 128 | – | **7** of 12 | 1024 | 1076 | 0 | 0 / 0 | 0 / 0 | 1395 | = |
| k05_router.cu | **`k_router_gate<1, 12>`** | 64 | 255 | 128 | – | **8** of 12 | 1024 | 1076 | 8 | 12 / 16 | 2 / 2 | 830 | = |
| k05_router.cu | `k_router_fill` | 34 | 255 | 256 | – | 6 | 1024 | 1072 | 0 | 0 / 0 | 0 / 0 | 632 | = |
| k05_router.cu | `k_router_select` | 40 | 255 | 256 | – | 6 | 1024 | 1080 | 0 | 0 / 0 | 0 / 0 | 2610 | = |
| k05_router.cu | **`k_router_gate_rows`** | 64 | 128 | 512 | – | **2** of 3 | 1024 | 1072 | 16 | 12 / 16 | 3 / 2 | 2470 | = |
| k06_batch.cu | `k_expert_batch_w2` | 80 | 255 | 256 | – | **3** of 6 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1604 | = |
| k06_batch.cu | `k_expert_batch_w1` | 72 | 255 | 128 | – | **7** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 2743 | = |
| k06_experts.cu | `k_expert<1, 2, 4>` | 80 | 255 | 128 | – | **6** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 865 | = |
| k06_experts.cu | `k_expert<1, 1, 4>` | 68 | 255 | 128 | – | **7** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1112 | = |
| k06_experts.cu | `k_expert<1, 2, 1>` | 48 | 255 | 128 | – | **10** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 711 | = |
| k06_experts.cu | `k_expert<1, 1, 1>` | 48 | 255 | 128 | – | **10** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 979 | = |
| k06_experts.cu | `k_expert_line<1, 2, 1, 1>` | 40 | 255 | 128 | – | 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 956 | = |
| k06_experts.cu | `k_expert_line<1, 2, 1, 2>` | 40 | 255 | 128 | – | 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 964 | = |
| k06_experts.cu | `k_expert_line<1, 1, 1, 1>` | 40 | 255 | 128 | – | 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1228 | = |
| k06_experts.cu | `k_expert_line<1, 1, 1, 2>` | 40 | 255 | 128 | – | 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1238 | = |
| k06_experts.cu | `k_expert_line<1, 1, 3, 1>` | 48 | 255 | 128 | – | **10** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1310 | = |
| k06_experts.cu | `k_expert_line<1, 1, 3, 2>` | 56 | 255 | 128 | – | **9** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1324 | = |
| k06_experts.cu | `k_expert<0, 2, 4>` | 80 | 255 | 128 | – | **6** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 894 | = |
| k06_experts.cu | `k_expert<0, 1, 4>` | 72 | 255 | 128 | – | **7** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1208 | = |
| k06_experts.cu | **`k_expert_gemm<2, 2, 256, 1>`** | 80 | 80 | 768 | 1 | **1** of 2 | 1024 | 1064 | 48 | 188 / 172 | 39 / 43 | 4019 | = |
| k06_experts.cu | **`k_expert_gemm<1, 1, 256, 1>`** | 80 | 80 | 768 | 1 | **1** of 2 | 1024 | 1064 | 40 | 76 / 44 | 7 / 11 | 1486 | = |
| k06_experts.cu | `k_expert<0, 2, 1>` | 48 | 255 | 128 | – | **10** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 680 | = |
| k06_experts.cu | `k_expert<0, 1, 1>` | 48 | 255 | 128 | – | **10** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1036 | = |
| k06_experts.cu | `k_expert_line<0, 2, 1, 1>` | 40 | 255 | 128 | – | 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 961 | = |
| k06_experts.cu | `k_expert_line<0, 2, 1, 2>` | 40 | 255 | 128 | – | 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 970 | = |
| k06_experts.cu | `k_expert_line<0, 1, 1, 1>` | 40 | 255 | 128 | – | 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1317 | = |
| k06_experts.cu | `k_expert_line<0, 1, 1, 2>` | 40 | 255 | 128 | – | 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1325 | = |
| k06_experts.cu | `k_expert_line<0, 1, 3, 1>` | 56 | 255 | 128 | – | **9** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1418 | = |
| k06_experts.cu | `k_expert_line<0, 1, 3, 2>` | 64 | 255 | 128 | – | **8** of 12 | 1024 | 1064 | 0 | 0 / 0 | 0 / 0 | 1461 | = |
| k06_experts.cu | `k_expert_reduce` | 64 | 255 | 256 | – | **4** of 6 | 1024 | 936 | 0 | 0 / 0 | 0 / 0 | 1010 | = |
| k09_decode.cu | `k_gdp_step<0, 0>` | 64 | 64 | 1024 | – | 1 | 1024 | 1184 | 0 | 0 / 0 | 0 / 0 | 3922 | = |
| k09_decode.cu | `k_gdp_step<16, 3>` | 64 | 64 | 1024 | – | 1 | 1024 | 1184 | 0 | 0 / 0 | 0 / 0 | 3822 | = |
| k09_decode.cu | `k_gdp_step<16, 2>` | 64 | 64 | 1024 | – | 1 | 1024 | 1184 | 0 | 0 / 0 | 0 / 0 | 3466 | = |
| k09_decode.cu | `k_gdp_step<16, 1>` | 64 | 64 | 1024 | – | 1 | 1024 | 1184 | 0 | 0 / 0 | 0 / 0 | 3049 | = |
| k10_prefill.cu | `k_gdp_scan_rows<0>` | 124 | 128 | 512 | – | **1** of 3 | 1024 | 1096 | 0 | 0 / 0 | 0 / 0 | 2034 | = |
| k10_prefill.cu | `k_gdp_scan_rows<16>` | 123 | 128 | 512 | – | **1** of 3 | 1024 | 1096 | 0 | 0 / 0 | 0 / 0 | 1877 | = |
| k10_prefill.cu | `k_gdp_norm` | 39 | 255 | 256 | – | 6 | 1024 | 1096 | 0 | 0 / 0 | 0 / 0 | 538 | = |
| k10_prefill.cu | `k_gdp_scan` | 63 | 64 | 1024 | – | 1 | 1024 | 1096 | 0 | 0 / 0 | 0 / 0 | 1485 | = |
| k10_prefill.cu | `k_gdp_prep_rows` | 56 | 255 | 256 | – | **4** of 6 | 1024 | 1096 | 0 | 0 / 0 | 0 / 0 | 1433 | = |
| k10_prefill.cu | `k_gdp_prep` | 40 | 255 | 256 | – | 6 | 3088 | 1096 | 0 | 0 / 0 | 0 / 0 | 1298 | = |
| k10_prefill.cu | `k_gdp_gates` | 128 | 255 | 256 | – | **2** of 6 | 17408 | 1096 | 0 | 0 / 0 | 0 / 0 | 2310 | = |
| k11_dsa.cu | `k_dsa_scan<1>` | 40 | 255 | 256 | – | 6 | 1024 | 1096 | 0 | 0 / 0 | 0 / 0 | 984 | 47 regs |
| k11_dsa.cu | **`k_dsa_scan<3>`** | 64 | 255 | 256 | – | **4** of 6 | 1024 | 1096 | 8 | 8 / 8 | 2 / 2 | 1401 | spill 12 / 12, stack 16 |
| k11_dsa.cu | `k_dsa_scan<4>` | 74 | 255 | 256 | – | **3** of 6 | 1024 | 1096 | 0 | 0 / 0 | 0 / 0 | 1581 | 77 regs |
| k11_dsa.cu | `k_smqa_merge` | 64 | 255 | 256 | – | **4** of 6 | 1024 | 992 | 0 | 0 / 0 | 0 / 0 | 843 | 63 regs |
| k11_dsa.cu | `k_smqa_tc` | 128 | 128 | 256 | 2 | **2** of 6 | 1024 | 992 | 0 | 0 / 0 | 0 / 0 | 2142 | = |
| k11_dsa.cu | **`k_smqa`** | 128 | 128 | 256 | 2 | **2** of 6 | 1024 | 992 | 64 | 0 / 0 | 15 / 12 | 3311 | = |
| k11_dsa.cu | **`k_dsa_select`** | 62 | 128 | 512 | – | **2** of 3 | 2192 | 1096 | 32 | 0 / 0 | 1 / 2 | 979 | = |
| k11_dsa.cu | `k_dsa_append` | 64 | 255 | 256 | – | **4** of 6 | 2224 | 1096 | 0 | 0 / 0 | 0 / 0 | 1779 | = |
| k11_dsa.cu | `k_dsa_dots_rows` | 40 | 255 | 256 | – | 6 | 1024 | 1096 | 0 | 0 / 0 | 0 / 0 | 739 | = |
| k11_dsa.cu | `k_dsa_dots` | 40 | 255 | 256 | – | 6 | 1024 | 1096 | 0 | 0 / 0 | 0 / 0 | 423 | = |
| k13_head.cu | `k_head_post` | 30 | 64 | 1024 | – | 1 | 1280 | 944 | 0 | 0 / 0 | 0 / 0 | 278 | = |
| k13_screen.cu | `k_head_screen_rows<24, 2, 8>` | 240 | 255 | 256 | 1 | **1** of 6 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 3406 | 242 regs |
| k13_screen.cu | `k_head_screen_rows<16, 2, 12>` | 167 | 168 | 384 | 1 | **1** of 4 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 2595 | = |
| k13_screen.cu | `k_head_screen_rows<12, 2, 12>` | 168 | 168 | 384 | 1 | **1** of 4 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 2179 | = |
| k13_screen.cu | `k_head_screen_rows<8, 2, 12>` | 168 | 168 | 384 | 1 | **1** of 4 | 1024 | 1016 | 0 | 0 / 0 | 0 / 0 | 2483 | = |
| k13_screen.cu | **`k_head_screen<4>`** | 64 | 64 | 480 | 2 | **2** of 3 | 1264 | 1016 | 16 | 16 / 16 | 2 / 2 | 1832 | = |
| k13_screen.cu | **`k_head_screen<3>`** | 64 | 64 | 480 | 2 | **2** of 3 | 1216 | 1016 | 16 | 16 / 16 | 2 / 2 | 1642 | = |
| k13_screen.cu | **`k_head_screen<2>`** | 64 | 64 | 480 | 2 | **2** of 3 | 1152 | 1016 | 8 | 8 / 8 | 1 / 1 | 1386 | = |
| k13_screen.cu | `k_head_screen<1>` | 64 | 64 | 480 | 2 | **2** of 3 | 1088 | 1016 | 0 | 0 / 0 | 0 / 0 | 1129 | = |
| k13_screen.cu | `k_head_order` | 41 | 64 | 1024 | – | 1 | 33936 | 992 | 0 | 0 / 0 | 0 / 0 | 1125 | = |
| k13_screen.cu | `k_head_collect` | 26 | 64 | 1024 | – | 1 | 5408 | 1000 | 0 | 0 / 0 | 0 / 0 | 340 | = |
| k13_screen.cu | `k_rescore_mma` | 48 | 255 | 256 | – | **5** of 6 | 10784 | 1000 | 0 | 0 / 0 | 0 / 0 | 987 | = |
| k13_screen.cu | `k_rescore_u4` | 80 | 168 | 384 | – | **2** of 4 | 37568 | 1000 | 0 | 0 / 0 | 0 / 0 | 1232 | = |
| k14_sample.cu | `k_sample_weights` | 24 | – | – | – | – | 0 | 924 | 0 | 0 / 0 | 0 / 0 | 237 | = |
| k14_sample.cu | `exp64` (function) | – | – | – | – | – | 0 | 0 | 0 | 0 / 0 | 0 / 0 | – | = |
| k14_sample.cu | `k_sample_verify` | 49 | 64 | 1024 | – | 1 | 42248 | 972 | 0 | 0 / 0 | 0 / 0 | 1577 | = |
| k14_sample.cu | `k_pick_parts` | 22 | 64 | 1024 | – | 1 | 1280 | 920 | 0 | 0 / 0 | 0 / 0 | 283 | = |
| l1_draft_screen.cu | `k_q2_screen<8>` | 64 | 64 | 1024 | – | 1 | 2048 | 968 | 0 | 0 / 0 | 0 / 0 | 1620 | = |
| l1_draft_screen.cu | `k_q2_screen<4>` | 63 | 64 | 1024 | – | 1 | 1536 | 968 | 0 | 0 / 0 | 0 / 0 | 1054 | = |
| l1_draft_screen.cu | `k_q2_screen<3>` | 64 | 64 | 1024 | – | 1 | 1408 | 968 | 0 | 0 / 0 | 0 / 0 | 939 | = |
| l1_draft_screen.cu | `k_q2_screen<2>` | 63 | 64 | 1024 | – | 1 | 1280 | 968 | 0 | 0 / 0 | 0 / 0 | 769 | = |
| l1_draft_screen.cu | `k_q2_screen<1>` | 64 | 64 | 1024 | – | 1 | 1152 | 968 | 0 | 0 / 0 | 0 / 0 | 614 | = |
| l1_draft_screen.cu | `k_pick` | 30 | 255 | 128 | – | 12 | 1280 | 984 | 0 | 0 / 0 | 0 / 0 | 413 | = |
| l1_draft_screen.cu | `k_q2_select` | 53 | 64 | 1024 | – | 1 | 1936 | 952 | 0 | 0 / 0 | 0 / 0 | 530 | = |
| l1_draft_screen.cu | `k_rescore_mma` | 48 | 255 | 256 | – | **5** of 6 | 10784 | 1000 | 0 | 0 / 0 | 0 / 0 | 987 | = |
| l1_draft_screen.cu | `k_rescore_u4` | 80 | 168 | 384 | – | **2** of 4 | 37568 | 1000 | 0 | 0 / 0 | 0 / 0 | 1232 | = |
| l2_sparse_w2.cu | `k_w2_sparse` | 64 | 128 | 512 | – | **2** of 3 | 1024 | 1008 | 0 | 0 / 0 | 0 / 0 | 4384 | = |
| step_graph_ffi.cu | `k_sg_end` | 36 | 255 | 256 | – | 6 | 5120 | 944 | 0 | 0 / 0 | 0 / 0 | 429 | = |
| step_graph_ffi.cu | `k_sg_begin` | 19 | 255 | 256 | – | 6 | 5120 | 944 | 0 | 0 / 0 | 0 / 0 | 141 | = |
| stream.cu | `k_stream_crc` | 40 | 255 | 256 | – | 6 | 5124 | 1080 | 0 | 0 / 0 | 0 / 0 | 1321 | = |
| stream.cu | `k_stream_read` | 23 | 255 | 256 | – | 6 | 1040 | 928 | 0 | 0 / 0 | 0 / 0 | 173 | = |

## 8. Where the local accesses are

The 14 kernels of §2 again, by loop: an access outside every loop runs once a block or a thread, one in an innermost loop runs
all the time.

| kernel | LDL/STL | in no loop | in innermost loops | innermost loops with local accesses |
|---|---:|---:|---:|---|
| `k_linear_u4_batch<4, 24>` | 3 / 2 | 1 | 0 | – |
| `k_linear_gemm<2>` | 6 / 8 | 3 | 1 | 1 / 0 in 213 instructions, 48 of them MMA |
| `k_linear_gemm<1>` | 6 / 6 | 2 | 1 | 1 / 0 in 280 instructions, 24 of them MMA |
| `k_linear_gemm<0>` | 2 / 2 | 1 | 0 | – |
| `k_router_gate<1, 12>` | 2 / 2 | 4 | 0 | – |
| `k_router_gate_rows` | 3 / 2 | 3 | 2 | 2 / 0 in 1532 instructions |
| `k_expert_gemm<2, 2, 256, 1>` | 39 / 43 | 0 | 36 | 20 / 16 in 1715 instructions, 192 of them MMA |
| `k_expert_gemm<1, 1, 256, 1>` | 7 / 11 | 1 | 2 | 1 / 1 in 280 instructions, 48 of them MMA |
| `k_dsa_scan<3>` | 2 / 2 | 2 | 0 | – |
| `k_smqa` | 15 / 12 | 4 | 9 | 4 / 0 in 145 instructions; 4 / 0 in 109 instructions; 1 / 0 in 13 instructions |
| `k_dsa_select` | 1 / 2 | 0 | 0 | – |
| `k_head_screen<4>` | 2 / 2 | 2 | 10 | 2 / 0 in 1195 instructions; 2 / 0 in 1346 instructions; 2 / 0 in 1355 instructions; 2 / 0 in 1366 instructions; 2 / 0 in 1378 instructions |
| `k_head_screen<3>` | 2 / 2 | 2 | 10 | 2 / 0 in 1054 instructions; 2 / 0 in 1185 instructions; 2 / 0 in 1193 instructions; 2 / 0 in 1204 instructions; 2 / 0 in 1215 instructions |
| `k_head_screen<2>` | 1 / 1 | 1 | 5 | 1 / 0 in 896 instructions; 1 / 0 in 1018 instructions; 1 / 0 in 1027 instructions; 1 / 0 in 1038 instructions; 1 / 0 in 1049 instructions |

## 9. `main` since 816f28d

`main` has since changed five of the kernel files (6562d82; its head 9563432 changes documents only). They were compiled again.
In registers, spills and shared memory they differ from the table in K11's scan alone, which now has launch bounds of four
blocks an SM, or two for four rows:

| Kernel | At 816f28d | At 6562d82 |
|---|---|---|
| `k_dsa_scan<1>` | 40 registers of 255 | 63 of 64 |
| `k_dsa_scan<2>` | – | 64 of 64 |
| `k_dsa_scan<3>` | 64 of 255, spill 8 / 8, stack 8 | 63 of 64, **no spill** |
| `k_dsa_scan<4>` | 74 of 255 | 80 of 128 |

So `main` had 110 kernels: 11 spill, and 2 more keep an array on the stack. The scans of one to three rows now belong in §3.
ptxas 13.5 gives 101 of the 110 the same registers and spills, and spills more in 3.

Later commits added `eagle3.cu`, `k07_ring.cu` and `k08_s2.cu`, and shapes for steps of 32 rows. Today's kernels are in
`tools/kernel_lab/budget.json`, to which `tools/kernel_lab/report.py --check` holds the build: 129 at 359a852. 9 spill:
`k_head_screen` no longer does, and `k_expert_ring` is new. The same 2 keep an array on the stack.

**The prefill kernels since #121.** K04, K07 and K10 were rewritten in part ([CUDA_KERNELS.md](CUDA_KERNELS.md)):

| Kernel | At 02575bf | At #121 |
|---|---|---|
| `k_linear_gemm<0>`, `<1>`, `<2>` | 80 of 80, spill 8 / 8, 24 / 24, 32 / 24 | 512 threads a block: 128, 128 and 126 of 128, **no spill** |
| `k_expert_gemm<2, 2, 256, 1>` | 80 of 80, spill 188 / 172, stack 48; 36 local accesses in the loop of 192 MMAs | 80 of 80, spill 52 / 36, stack 24; 10 in the loop |
| `k_expert_gemm<1, 1, 256, 1>` | 80 of 80, spill 76 / 44, stack 40 | 80 of 80, spill 72 / 40, stack 40 |
| `k_gdp_scan_rows` | `<0>` 124 and `<16>` 123 of 128 | one kernel, 123 of 128; only for other geometries |
| `k_gdp_prep_scan` | – | 225 of 255, no spill, one block of 256 threads an SM |
| `k_gdp_norm` | 39 of 255 | 58 of 255 |

It is 129 kernels still. 6 spill, and the same 2 keep an array on the stack. `k_linear_gemm` now belongs in §3: a value more
a thread and it spills.

M2_NOTES.md §14 (9563432) said that an SM offers its blocks 2,048 threads. The device reports 1,536 (M0_NOTES.md §4.2), and
`fit/SM` is computed with that.

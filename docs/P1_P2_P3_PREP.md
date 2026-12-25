# P1, P2 and P3: what is ready for the GPU lane

Written on 2026-12-22, on branch `feat/w7-p1-ptx` from `main` 816f28d. Everything here is compiled for sm_121a with
CUDA 13.0 and tested on the CPU. **On 2026-12-22 nothing had run on a GPU. On 2026-12-23 the prototypes of §2 ran on
the device, as kernels alone and not in the engine: §2.7 to §2.10, and the first row of §1. Nothing else below is
measured.** Tags: `[MEASURED]` timed or compared on the device (a DGX Spark, GB10, 48 SMs, CUDA 13.0; the machine was
shared with builds, so ratios are taken turn by turn), `[MEASURED-COMPILE]` read from the compiler's output,
`[ROOFLINE]` bytes divided by 233 GB/s, `[REPORTED]` from the notes named, as they are in `main` 9563432 (gates on
6562d82), `[ESTIMATE]` arithmetic with an assumption.

## 1. In short

| Lead | Finding | Ready | Expected |
|---|---|---|---|
| **P1**, prefill on the FP4 tensor core | **It cannot move G-P1 or G-P2 as they stand.** Those gates run `w25-int4-mxfp8`, whose prefill contains no MXFP4 matrix. It applies to the recipe `mxfp4`. There it is within the parity bound only with four FP4 digits per activation, and then it needs as many MMAs as the FP16 path | prototype, 30 kernels, 0 spill; CPU tests; benchmark; **run on the device** | `[MEASURED]` the `mxf4` MMA is issued as fast as an FP16 one. P1 takes 0.30 to 0.45 of K08's time from 2,048 rows on, within the parity bound. **Against the production recipe it loses**: K07 on W25Q2 records takes 0.42 to 0.59 of P1's time, and an MXFP4 copy of the experts would be 47.9 GB (§2.8) |
| **P1b**, K04 on the FP8 tensor core (new, §2.9) | One `mxf8f6f4` MMA per 32 columns where K04 needs two FP16 ones. Stored MXFP8 tiles are the operand as they are; INT4 matrices need an MXFP8 copy. **It is not K04's result**: the activations become E4M3, and a matrix's output is off by 2.7% (3.8% with requantised weights) where the parity bound is 0.5% | prototype, 15 kernels, 0 spill; benchmark; run on the device | `[MEASURED]` 1.18 to 1.95 times K04 on nine of eleven matrices, quantisation included. All of them: 203 of K04's 604 ms at 5,960 rows, a prefill 18% faster `[ESTIMATE]`, for 3.06 GB of copies. A quality decision, not a free gain (§2.10) |
| **P1c**, the same with no copy, in the engine behind `--prefill-fp8` (new, §2.11) | INT4 tiles are the FP8 operand as stored: a code minus its zero point is exact in E4M3. No MXFP8 copy, no weight error; the activations still become E4M3. Off by default, lossy by design: prefill only, nine classes of matrices | kernels with 0 spill, device and host tests, the switch through CLI, engine, reference backend and cache namespace | `[MEASURED]` on the production artifact: cold prefill **12.9 % shorter** at 5,960 and at 8,139 tokens; the likelihood of 76,481 tokens of the harness's texts moves by −0.0006 ± 0.0003 nat a token; 18 of 22 greedy answers take other tokens. Not yet judged by the evaluation harness |
| **P2**, the drafter's indexer | Three patches. The emitted tokens cannot change (§4.3); the first patch does not even change a draft | patches with CPU tests | about 0.4%, 0.2% and, for short contexts, 0.8% of a step `[ESTIMATE]` |
| **P3**, one K02 launch that writes and reads twice | **Already in `main`** since the first GPU commit (8b70b3f); the backlog's "absent" is wrong. One step further is ready: a prefill stores the wide residual once a block instead of twice | patch with CPU tests | 10.5 ms of G-P1's 1.624 s, 14.4 ms of G-P2's 2.235 s `[ROOFLINE]` |
| **K03**, small matrices | Cutting K finer and dropping a barrier should halve `dsa.indexer.wq_b`, but the finer cuts change a row's last bits. The stagger gives nothing here | sketch, 2 kernels, 0 spill; CPU tests; benchmark | about 10 of 20 µs a launch, 10 launches a K = 2 step: at most 0.5% `[ESTIMATE]` |
| **Spill audit** | One spill matters: W2 of the W25 experts in prefill | one-pragma patch | 4 to 14 ms of G-P1 `[ESTIMATE]` |

**What I would run, in this order:**

1. `k06-w2-no-spill.patch` and `p3-one-store.patch`, one at a time. They aim at G-P1 and G-P2 on the production recipe
   and change no bit.
2. `p2-1-verify-first.patch` for G-D1.
3. `proto_bench check`, `rate` and `small`. They need no artifact. If `mxf4` is slower than FP16 there, P1 is finished
   for this chip. *Done on 2026-12-23 except `small`:* `check` passes, the rates are equal (§2.7).

**Since #121** both gates have about 20% to spare ([M2_NOTES.md](M2_NOTES.md) §1), and W2 is another kernel: it spills
52 and 36 bytes instead of 188 and 172, with 10 accesses to the stack in its loop of 192 MMAs instead of 36.
`k06-w2-no-spill.patch` still applies and takes away those 10, too; 32 and 16 bytes are left `[MEASURED-COMPILE]`. It has
not been timed.

The patches are in
[`crates/sparkplug-cuda/prototypes/patches`](../crates/sparkplug-cuda/prototypes/patches/README.md), the prototypes
and their commands in [`crates/sparkplug-cuda/prototypes`](../crates/sparkplug-cuda/prototypes/README.md), the audit
in [PTXAS_SPILL_AUDIT_SM121A.md](PTXAS_SPILL_AUDIT_SM121A.md).

**On `main` of 2026-12-23 (359a852)** a plain `git apply` takes only the patches for K06 and K08. Those for P2 and P3 were
made against 6562d82 and have to be brought up to date first. P3's bit 64 of K02's `ops`, `SPK_RN_HOLD` (§5.2), is
`SPK_RN_TAP` since 6a232c7.

## 2. P1: MXFP4 on the FP4 tensor core

The instruction is `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0`:
16 rows of weights times 8 columns of activations over 64 values of K, both sides E2M1, one UE8M0 scale per 32 values.

### 2.1 Which weights it can take

| Stored format | Where | As an operand |
|---|---|---|
| MXFP4 | trunk experts of recipe `mxfp4`; the drafter's experts in every recipe, which a prefill does not run | **exactly, without touching a bit** |
| W25Q2 | trunk experts of `w25-int4-mxfp8` | not representable: its levels are ±0.4529 and ±1.5107, a ratio of 3.34 that no two E2M1 values have. It would be a requantisation |
| INT4G32 | GDP, dense and head matrices | only as two E2M1 digits: a code minus its zero point is an integer up to ±15. That makes 8 MMAs per 64 columns where FP16 needs 4 |
| MXFP8 | DSA and latent matrices | not E2M1. `kind::mxf8f6f4` with `m16n8k32` takes E4M3: one MMA per 32 columns if the activations are E4M3 as well, which is another result (§2.9); with two digits per activation, the count of FP16 (§2.4) |

### 2.2 The operand maps

`p1_mxf4/mxf4.cuh` holds them as `constexpr` functions, checked at compile time and by the CPU tests.

- **Weights.** A row of a record's code plane is 8 words per 64 columns, the even column in the low nibble. **A stored
  `u32` is a fragment register as it is.** Lane *l* takes in register *r* the word `4 (r / 2) + l % 4` of row `8 (r %
  2) + l / 4`.
- **Scales.** One UE8M0 byte per 32 columns, as stored. A lane loads two words for a window of 512 columns, once; the
  byte and thread selectors of the instruction then pick the scales of each MMA.
- **Activations.** Register *r* of lane *l* is word `4 r + l % 4` of column `l / 4` of a digit plane.

The test `a_stock_record_is_the_operand` puts whole records of the model's geometry through the kernel's addressing
and an emulation of the instruction written from the PTX ISA, and compares every element with `sparkplug-core`'s
decode: all 16 codes and all 256 scale bytes, NaN and overflow included.

### 2.3 Why four digits

The instruction wants E2M1 activations as well. NVIDIA's MoE kernel (cuda-rust, `nvfp4_moe.rs`) quantises them, which
is W4A4 and **not zero-KL**: in the CPU tests the experts' output is then off by 42%. The prototype instead writes a
block of 32 activations as a sum of FP4 digits: balanced radix 8, digits −4 to 4, each digit an operand whose scale is
an eighth of the one before. The weights stay exact, and the error is that of rounding the activations to a grid.

| Digits | Grid | L2 error, small windows (`y` / normed output) | At the model's matrix sizes, three kinds of activations | MMAs per 64 columns |
|---:|---|---|---|---:|
| 1 | FP4 | 0.43 / 0.42 | – | 1 |
| 2 | | 0.07 / 0.07 | – | 2 |
| 3 | a BF16 ulp of the block's maximum | 9.1 to 9.6e-3 | 5.4 to 8.9e-3 | 3 |
| **4** | **an FP16 ulp of the block's maximum** | **1.2e-3 / 2.0e-3** | **0.7 to 1.1e-3 / 1.6 to 2.0e-3** | 4 |

The device tests hold K06 to K08 to 5e-3 (`src/shadow.rs`). Three digits miss it, four keep it with a margin of 2.5.
Rows are independent: a row's bits do not depend on the window, the tile or the grid it runs in
(`a_row_has_the_bits_it_has_alone`), which is what G-X1 needs. Digits below four are in the prototype for timing only.

### 2.4 What it can be worth

Four digits make 4 MMAs per 64 columns. So do FP16 (`m16n8k16`) and `mxf8f6f4` with two E4M3 digits. **P1 wins nothing
in multiplications; it can win only if an `mxf4` MMA is issued faster than an FP16 one**, plus the decode of the
weights that it does not need.

- NVIDIA states "up to 1 PFLOP at FP4 precision with sparsity" for the chip ([DGX Spark hardware
  overview](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)) `[REPORTED]`. Taken as 2:1 for sparsity, that is 250
  T multiply-adds a second, 4.1 times the 61 T of FP16, for an MMA that does four times as many: the same number of
  MMAs a second `[ESTIMATE]`.
- The one 4-bit rate that has been measured here is bad: `u4·s4` took 13.7 ns where `u8·s8` takes 1.2 ns `[REPORTED,
  M2_NOTES.md §6]`. If `mxf4` runs on that path, P1 is lost.

For recipe `mxfp4` and 5,960 tokens `[ROOFLINE]`:

| | |
|---|---:|
| The experts, read once from DRAM (28 × 512 × 3,342,336 B = 47.9 GB) | 206 ms |
| Tensor core, FP16 at 61 T multiply-adds a second | 146 ms |
| Tensor core, `mxf4`, per digit / four digits, if NVIDIA's figure holds | 36 / 142 ms |

So DRAM is the floor there, and no kernel gets the experts of that recipe under 206 ms. The W25 experts read 25.4 GB
(109 ms) and took 418 ms in M1's profile `[REPORTED, M1_NOTES.md §3]`: **the production recipe has more to gain from
its own W1 and W2 than from P1.**

Both open points are settled by §2.7: an `mxf4` MMA is issued at the rate of an FP16 one, 245 T multiply-adds a
second, and it is not on the path of `u4·s4`. NVIDIA's figure holds. §2.8 confirms the last sentence above.

### 2.5 The kernel, and the grouping

Launches: `k_p1_pad<W>` → `k_p1_digits<D>` → `k_p1_fc` for W1 → `k_p1_fc` for W2 → production's `k_expert_reduce`.

**Grouping, padded to TILE_N.** `k_p1_pad` turns K05's record into groups of exactly 16 lanes: an expert with *c*
routes gets ⌈c / 16⌉ groups, live lanes first, and group *g* owns lanes 16g to 16g + 15 of `token`, `slot` and
`weight`. It is the `group_tokens` / `group_experts` / `group_limits` layout of `nvfp4_moe.rs` in the arrays the
engine already has: a second record of the same size always holds it. The fourth table, `expanded_to_permuted`, is not
needed, because a lane stores its result where the slot reduction reads it.

| Profile | Tile M × N, W1 / W2 | Threads | Blocks an SM | K window | Shared memory | Registers W1 / W2, four digits |
|---|---|---:|---:|---|---:|---:|
| `SM121`, NVIDIA's | 128 × 16 | 256 | 2 | 384 (512 up to three digits) | 38,784 B | 65 / 56 |
| `WIDE` | 128 × 32 | 512 | 1 | 2 of 256 | 68,480 B | 72 / 64 |
| `TALL` | 256 × 16 / 384 × 16 | 512 / 768 | 1 | 2 of 256 / 1 of 256 | 86,464 / 60,736 B | 68 / 54 |

`[MEASURED-COMPILE]`: all 30 kernels have 0 bytes of spill and no stack frame. NVIDIA's profile is there as asked,
with one change: its window of 512 columns does not leave room for four digits and two blocks. The other two exist
because **16 lanes are narrow for this model**: 98 routes an expert make every weight cross from L2 to an SM 6.7
times, 319 GB a pass, against 171 GB at 32 lanes `[ESTIMATE]`. `WIDE` is the one I expect to win.

**Taken from cuda-rust** (commit 42786cc, Apache-2.0): the SM121 profile and the padded groups. **Not taken:** its
W4A4 activations, its quantised FC1 output, and its code. Its production entry has two 8-warp blocks an SM and no
cluster; the prototype does the same.

### 2.6 A build trap

`-arch=sm_121a`, the flag of `build.rs`, also makes PTX for plain `compute_121`, where ptxas rejects the instruction,
and nvcc stops. The guard `P1_HAS_MXF4` in `mxf4.cuh` leaves the instruction out of that pass. `-gencode
arch=compute_121a,code=sm_121a` compiles without the guard. Both command lines give the same machine code on sm_121a.

### 2.7 Measured: the instructions

Everything from here to §2.10 is `[MEASURED]` on 2026-12-23 unless tagged otherwise: `proto_bench` of
`crates/sparkplug-cuda/prototypes`, linked with the production kernels of #121 (K04 and K07 after the
cold-prefill work), every run through `run_gpu.sh`. Times are medians of 5 to 15 passes, each from an L2 that holds
none of the data. The SM clock read 2,400 to 2,490 MHz in the medians and dipped to 1,900 while other jobs ran, so the
lines of a table take turns pass by pass, and a ratio is the median of the ratios of a turn.

`proto_bench check` passes with 0 wrong values in all 15 lines: fragments, scale words and selectors of both
instructions, every FP4 scale code, FP32 to E4M3 for every code and every tie, the activation quantiser bit for bit
against the host, and the FP8 GEMM within 2.8e-7 of the FP64 product of its own operands. **The instructions are what
the CPU tests take them for.**

`proto_bench rate`, 24 warps on each of 48 SMs, operands in registers:

| Operands | MMAs a ns and SM | T multiply-adds a second | TFLOP/s (twice that) |
|---|---:|---:|---:|
| f16 or bf16, `m16n8k16` | 0.623 | 61.3 | 123 |
| e4m3, `m16n8k32`, plain and `mxf8f6f4` block-scaled | 0.623 | 122.5 | 245 |
| e2m1, `mxf4` block-scaled, `m16n8k64` | 0.623 | 245.1 | 490 |
| u8 · s8, `m16n8k32` | 0.623 | 122.6 | 245 |
| u4 · s4, `m16n8k64` | 0.072 | 28.5 | 57 |

**Every floating-point MMA is issued at the same rate, whatever its K.** With 8, 16 or 24 warps an SM the figures are
the same. An inner loop that loads B from shared memory before every MMA, as a GEMM must, makes 54.1 T with bf16, 50.5
T with K04's four multiply-adds per two MMAs, 96.7 T with `mxf8` (92.5 T if the scale comes in the same 16-byte load),
191.5 T with `mxf4`. So the FP8 loop can do 1.9 times what K04's loop does, and no more.

### 2.8 Measured: P1, the MXFP4 experts

One layer's experts, 512 records, 8 routes a row dealt evenly over the experts (the model's routing is not even:
this is the case with the most bytes), random records, latent uniform in −2 to 2. Milliseconds a layer:

| Rows | K07, W25Q2 records | K08, MXFP4 | P1 `SM121` | P1 `WIDE` | P1 `TALL` | `WIDE` against K08 | `WIDE` against K07 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4.78 | 16.04 | 12.26 | 11.51 | 12.00 | 1.39 times as fast | 0.42 |
| 2,048 | 6.60 | 31.73 | 16.10 | 14.08 | 14.47 | 2.22 | 0.47 |
| 4,096 | 11.18 | 57.87 | 26.41 | 19.88 | 21.21 | 2.96 | 0.59 |
| 5,960 | 14.25 | 85.69 | 36.80 | 26.64 | 29.06 | 3.22 | 0.54 |
| 8,192 | 17.99 | 112.70 | 50.47 | 34.12 | 37.95 | 3.30 | 0.53 |

P1 with four digits and `k_p1_pad` and `k_p1_digits` included. K07 runs the production recipe's own records, which
are another product: it is there for scale.

- **Digits hardly matter.** `WIDE` at 8,192 rows: 31.3, 28.2, 30.9 and 34.1 ms with one to four digits. The kernel is
  not bound by its tensor core, so the equal rate of §2.7 costs P1 nothing, and one digit (W4A4) would buy nothing.
- **Errors.** Random records, four digits against K08: 7.1e-4 (`y`) and 1.6e-3 (normed output), as the CPU tests
  said. The drafter's real records (32 experts, 512 rows) against FP64: K08 6e-6 to 8e-6; P1 with four digits 4.7e-4
  to 6.6e-4, with three 3.7e-3 to 4.8e-3, with two 2.8e-2 to 3.9e-2, with one 0.22 to 0.29. Four digits keep the
  parity bound of 5e-3 with a margin of 3 (random records) to 7 (real ones); three keep it barely on real records and miss it on random ones.
- **A row alone** has the bits it has in the window: 0 of 3 rows differ, in every profile and digit count.
- **`k08-prefill-grid.patch` changes nothing**: 16.0 and 16.0 ms at 512 rows, 112.7 and 113.6 ms at 8,192. The SMs
  were saturated.

**Verdict.** For the recipe `mxfp4`, P1 `WIDE` is 2.2 to 3.3 times as fast as K08 from 2,048 rows on and within the
parity bound: it passes the 15% rule there. Most of that is not the instruction: K08's prefill path never had the work
K07 got, and K07 needs half of P1's time on records 1.89 times smaller. **For the production recipe P1 is dropped**:
it would need an MXFP4 copy of the trunk's experts, 28 × 1,711,276,032 B = 47.9 GB, and would then take 1.7 to 2.4
times K07's time. The experts are bound by the bytes they move, and W25Q2 moves fewer.

### 2.9 Measured: K04 on the FP8 tensor core

`p1_mxf8/` is K04 for more than 8 rows with `mma…kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32…e4m3.e4m3…ue8m0`:

- **Weights.** A stored MXFP8_T16 tile is the A operand: a lane's 8 bytes of a group become two registers by two byte
  permutations, and the tile's UE8M0 scales go into the instruction. No table, no conversion, no copy. An INT4G32
  matrix has to be requantised to MXFP8 first, by the rule of WEIGHT_FORMAT.md §6.4.
- **Activations.** `k_mxf8_quant` writes each block of 32 BF16 values as E4M3 with one UE8M0 scale, in the
  instruction's K order. This is the step that changes the result.
- **The GEMM** has K04's shape: 16 warps and tiles a block, 18 batches of 8 rows, K04's grid and slab of 6 MiB,
  activations staged by `cp.async` in two windows of 128 columns. One MMA a batch and group where K04 needs two and
  four multiply-adds. 15 kernels, 0 bytes of spill `[MEASURED-COMPILE]`.

At 5,960 rows, the cut of 18 batches and two windows of 128 columns. K04 runs the matrix in the format the artifact
stores; TFLOP/s counts two operations a multiply-add:

| Matrix | Stored | In the trunk | K04 ms | K04 TFLOP/s | Quantiser ms | GEMM ms | GEMM TFLOP/s | Both ms | K04's time by both |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gdp.wqkv_gate` [18,432 × 3,072] | INT4 | 32 | 10.425 | 65 | 0.329 | 5.720 | 118 | 6.008 | **1.72** |
| `gdp.o_proj` [3,072 × 1,536] | INT4 | 32 | 0.824 | 68 | 0.143 | 0.516 | 109 | 0.664 | **1.24** |
| `mlp.w1` [12,288 × 3,072] | INT4 | 4 | 7.678 | 59 | 0.329 | 4.266 | 105 | 4.653 | **1.65** |
| `mlp.w2` [3,072 × 12,288] | INT4 | 4 | 7.360 | 61 | 1.467 | 3.972 | 113 | 5.257 | **1.39** |
| `dsa.qkv_proj` [4,608 × 3,072] | MXFP8 | 8 | 2.462 | 69 | 0.321 | 1.338 | 126 | 1.769 | **1.47** |
| `dsa.o_proj` [3,072 × 4,096] | MXFP8 | 8 | 2.344 | 64 | 0.448 | 1.264 | 119 | 1.761 | **1.34** |
| `dsa.indexer.wq_b` [512 × 3,072] | MXFP8 | 8 | 0.375 | 50 | 0.323 | 0.269 | 70 | 0.614 | 0.61 |
| `moe.latent_down` [768 × 3,072] | MXFP8 | 28 | 0.513 | 55 | 0.326 | 0.327 | 86 | 0.691 | 0.74 |
| `moe.latent_up` [3,072 × 768] | MXFP8 | 28 | 0.505 | 56 | 0.056 | 0.334 | 84 | 0.396 | **1.28** |
| `moe.shared.w1` [4,096 × 3,072] | INT4 | 28 | 2.004 | 75 | 0.321 | 1.180 | 127 | 1.522 | **1.33** |
| `moe.shared.w2` [3,072 × 4,096] | INT4 | 28 | 2.065 | 73 | 0.442 | 1.237 | 121 | 1.734 | **1.21** |

"Both" is one timed call of quantiser and GEMM, not the sum of the two columns: the GEMM finds the operands in L2.
The quantiser costs what it costs to read K and write 2 K bytes a row, so **a matrix with few outputs loses**: the
two with N below 1,024. K04's times add up to 604 ms for the trunk, where the engine's profile has about 624 ms.

Over the window size, the same cut, K04's time by that of quantiser and GEMM:

| Rows | `gdp.o_proj` | `mlp.w1` | `mlp.w2` | `dsa.qkv_proj` | `dsa.o_proj` |
|---:|---:|---:|---:|---:|---:|
| 512 | 1.57 | 1.72 | 1.59 | 1.95 | 1.87 |
| 2,048 | 1.40 | 1.52 | 1.40 | 1.58 | 1.50 |
| 4,096 | 1.25 | 1.60 | 1.39 | 1.46 | 1.35 |
| 5,960 | 1.24 | 1.65 | 1.39 | 1.47 | 1.34 |
| 8,192 | 1.18 | 1.60 | 1.36 | 1.45 | 1.33 |

The cut with 24 batches is better by up to 0.13 on `mlp.w2` and `dsa.o_proj` from 2,048 rows on; a window of 256
columns and 12 batches are never better by more than the noise. Where the GEMM's time goes, on `mlp.w1`: 124 TFLOP/s
as it is, 149 without the reads of W after the first group, 144 without staging activations after the second window,
168 without both, against 193 for the bare loop of §2.7. A slab larger than 6 MiB is slower (12 MiB: 1 to 7%; 24 MiB: 1.5
times the time).

**What it costs in accuracy.** The first 512 rows of real matrices of the production artifact, 432 rows of
**synthetic** activations, against the FP64 product of the stored weights and the BF16 activations. Relative L2 error
of the output, and the largest absolute error with the largest |y| in brackets:

| Matrix (layer) | Activations | K04 | FP8 path | of which weights | of which activations |
|---|---|---:|---:|---:|---:|
| `gdp.o_proj` (0, 20), INT4 | N(0, 1) | 1.3e-7 | 3.8e-2, 0.27 (8.1) | 2.7e-2 | 2.7e-2 |
| `gdp.wqkv_gate` (20), INT4 | N(0, 1) | 1.8e-7 | 3.8e-2, 0.43 (8.6) | 2.7e-2 | 2.7e-2 |
| `mlp.w1` (0, 1), INT4 | N(0, 1); with gains | 1.8e-7 | 3.8e-2, 0.27 (8.0); 3.8e-2, 0.41 (10.6) | 2.7e-2 | 2.7e-2 |
| `mlp.w2` (0, 1), INT4 | N(0, 1); ReLU² | 3.5e-7 | 3.8e-2, 0.48 (11.7); 2.5e-2 to 2.9e-2, 0.56 (51.8) | 1.8e-2 to 2.7e-2 | 1.7e-2 to 2.7e-2 |
| `moe.shared.w1` (20), INT4 | N(0, 1); with gains | 1.8e-7 | 3.8e-2, 0.28 (7.2) | 2.7e-2 | 2.7e-2 |
| `dsa.qkv_proj` (3, 27), MXFP8 | N(0, 1); with gains | 1.5e-7 | 2.7e-2, 0.16 (6.0) | 0 | 2.7e-2 |
| `dsa.o_proj` (3, 27), MXFP8 | N(0, 1); with gains | 1.8e-7 | 2.7e-2, 0.26 (9.9) | 0 | 2.7e-2 |

"With gains": N(0, 1) times a log-normal gain per column (σ 0.5). "ReLU²": the clamped square of the positive part of
N(0, 1), half zeros and a long tail. **No hidden state of the model was read**: what real activations do to the 2.7%
is not known. The kernel itself is within 3e-7 of the FP64 product of its operands (2e-6 with the long tail); the whole error is
the format. E4M3 has three bits
of mantissa, and a BF16 scale per group of INT4 is not a power of two. Two E4M3 digits per activation would bring the
error to about 1e-3 `[ESTIMATE]`, and then the loop makes 48 T against K04's 50.5 T (§2.7): no gain.

### 2.10 Memory, the whole prefill, and what to do

**Memory.** An MXFP8_T16 copy takes 16.5 bytes per 16 weights, 1.784 times the INT4G32 original:

| Matrices | Copies | Bytes | MB (MiB) |
|---|---:|---:|---:|
| DSA and latent matrices, stored as MXFP8 | none | 0 | 0 |
| `gdp.wqkv_gate` | 32 × 58,392,576 | 1,868,562,432 | 1,868.6 (1,782.0) |
| `gdp.o_proj` | 32 × 4,866,048 | 155,713,536 | 155.7 (148.5) |
| `mlp.w1` and `mlp.w2` | 4 × 38,928,384 each | 311,427,072 | 311.4 (297.0) |
| `moe.shared.w1` and `.w2` | 28 × 12,976,128 each | 726,663,168 | 726.7 (693.0) |
| **all dense INT4 matrices of the trunk** | | **3,062,366,208** | **3,062.4 (2,920.5)** |
| MXFP4 experts, recipe `mxfp4` | none | 0 | 0 |
| MXFP4 experts beside W25Q2, production recipe | 28 × 1,711,276,032 | 47,915,728,896 | 47,915.7 (45,696.0) |

The artifact has 32 GDP blocks, 8 DSA blocks and 4 dense MLPs. With 35 GDP blocks the first two lines would be
2,043.7 and 170.3 MB.

**The whole prefill** `[ESTIMATE]`, from the table of §2.9 at 5,960 rows and a prefill of about 1,340 ms of which K04
is about 624 ms and the experts about 300 ms:

| Set | Copies | K04 time saved | Prefill |
|---|---:|---:|---:|
| what is stored as MXFP8 and wins: `dsa.qkv_proj`, `dsa.o_proj`, `moe.latent_up` | 0 MB | 14 ms | 1.1% faster |
| and `gdp.wqkv_gate` | 1,869 MB | 154 ms | 13% |
| and `gdp.o_proj`, `mlp.w1`, `mlp.w2` | 2,336 MB | 179 ms | 15% |
| and the shared experts: all nine winners | 3,062 MB | 203 ms | **18%** |
| P1 for the experts, production recipe | 47,916 MB | −256 ms | 16% slower |

An estimate from outside this repository put the dense matrices at 35 to 45% and the experts at 15 to 20%, both
unverified. Measured kernels give half of the first and the opposite sign for the second. Two reasons: the GEMM makes
105 to 127 of the instruction's 245 TFLOP/s, because the weights and activations it needs come at the speed of memory, and
K04 is only 47% of a prefill; the experts never were bound by the tensor core.

**The 15% rule, per variant.** Kept: the FP8 GEMM for the nine matrices in bold in §2.9, at every window size
measured (the smallest margin is `gdp.o_proj` at 8,192 rows, 18%). Dropped: the FP8 GEMM for `dsa.indexer.wq_b` and
`moe.latent_down`; P1 for the production recipe. Kept for the recipe `mxfp4` only: P1 `WIDE` with four digits.

**Stage 2, if the owner wants it.** The FP8 GEMM is a W8A8 path. It is not within the parity bound, it is not the
bits of K03, and so a row prefilled is not the row decoded: G-X1 as a bit comparison cannot hold with it on. It can
only be a mode of its own, off by default.

1. A switch, off by default (`--prefill-fp8`, a list of matrix classes), on `SpkLinearArgs`: K04 for more than 8
   rows takes the FP8 path for a matrix of the list with N of 1,024 or more. Everything else, decode included, keeps
   its code. The quantised activations are a scratch buffer of 2 K bytes a row, 36.6 MB for 5,960 rows of 3,072.
2. First the matrices stored as MXFP8, which need no copy and no change to loading. That alone is 1% of a prefill:
   its purpose is the quality run, with the smallest change.
3. The quality run decides, not the timings: NLL and the evaluation set with the switch on and off, per class of
   matrix, on real prompts. 2.7% a matrix on synthetic activations is the only figure there is.
4. Only if step 3 allows it: MXFP8 copies of INT4 matrices made at load, `gdp.wqkv_gate` first (140 of the 203 ms,
   1.87 GB), inside the memory plan. An alternative worth a prototype before that: an INT4 code minus its zero point
   is exact in E4M3, so the stored codes could be the operand with K04's multiply-adds for the group scales: no copy
   and no weight error, at a rate between the two loops of §2.7. Not written, not measured.
5. Gates: G-P1 and G-P2 with the switch off must not move; with it on they are new figures, not comparable with
   today's. Parity tests for the mode need a bound of their own.
6. P1 for the recipe `mxfp4`: K08's prefill path has had K07's treatment since (`k_expert_mxfp4_gemm`,
   [CUDA_KERNELS.md](CUDA_KERNELS.md) K08): 17.8 ms for a layer of 5,960 rows of real records `[MEASURED]`, without
   rounding an activation. P1 is to be measured against that, not against the K08 of §2.8.

### 2.11 Stage 2: INT4 tiles as stored, and the switch `--prefill-fp8`

Stage 2 took the alternative of §2.10, item 4, and then built items 1 to 5 around it. Measured on the GB10 on
2026-12-23, against the K04 of #121 (16 warps a block, 18 batches of 8 rows) on main.

**No copy.** An INT4G32_T16 code minus its zero point is an integer from −15 to 15, and E4M3 holds each of them
exactly. So the stored tile is the operand: a lane turns its 4-bit codes into E4M3 bytes with four byte permutations
from a 16-byte table for the group's zero point, the MMA's block scale is the unit, and the group's BF16 scale meets
the result in four multiply-adds, as in K04. The weights are K04's to the bit; the 3.06 GB of MXFP8 copies of §2.10
are not needed, and neither is their 2.7 % of weight error. The activations changed layout as well: one E4M3 byte a
value and **one** UE8M0 scale a row, applied after the sums, K + 16 bytes a row where Stage 1 wrote 2 K. 29 prototype
kernels and the 7 of `kernels/k04_fp8.cu`: 0 bytes of spill, 126 to 128 registers `[MEASURED-COMPILE]`.

Quantiser and GEMM together against K04, K04's time by theirs `[MEASURED]`, three sweeps taken in turns (nine runs
for the first matrix at 5,960 rows), the SM clock between 2,145 and 2,489 MHz in the median of a run; in brackets
Stage 1's variant with an MXFP8 copy, from the same runs:

| Matrix | 512 rows | 2,048 | 5,960 | 8,192 | K04 and FP8 ms at 5,960 |
|---|---:|---:|---:|---:|---:|
| `gdp.wqkv_gate` [18,432 × 3,072] | 1.61 (1.68) | 1.49 (1.58) | **1.54** (1.78) | 1.54 (1.75) | 10.130, 6.482 |
| `mlp.w1` [12,288 × 3,072] | 1.59 (1.71) | 1.45 (1.53) | 1.51 (1.74) | 1.52 (1.72) | 7.653, 5.074 |
| `mlp.w2` [3,072 × 12,288] | 1.58 (1.71) | 1.45 (1.47) | 1.38 (1.55) | 1.42 (1.43) | 8.167, 5.850 |
| `moe.shared.w1` [4,096 × 3,072] | 1.58 (1.78) | 1.36 (1.49) | 1.30 (1.41) | 1.30 (1.42) | 1.993, 1.531 |
| `moe.shared.w2` [3,072 × 4,096] | 1.50 (1.68) | 1.42 (1.59) | 1.29 (1.38) | 1.29 (1.37) | 2.290, 1.805 |
| `gdp.o_proj` [3,072 × 1,536] | 1.36 (1.47) | 1.39 (1.51) | 1.22 (1.32) | 1.18 (1.28) | 0.823, 0.689 |

The copy was faster by 0.07 to 0.24, because its group scale is inside the instruction; it costs 3.06 GB and a second
source of error. The matrices stored as MXFP8, with the new activation layout, at 5,960 rows: `dsa.qkv_proj` 1.65,
`dsa.o_proj` 1.52, `moe.latent_up` 1.39; `moe.latent_down` 1.08 and `dsa.indexer.wq_b` 0.93 stay out. The lowest
single run of the gate's cell, `gdp.wqkv_gate` at 5,960 rows, is 1.51.

**Accuracy on synthetic activations**, as in §2.9 (first 512 rows of real matrices, 432 rows, against FP64)
`[MEASURED]`: 2.65e-2 to 2.68e-2 for N(0, 1) with and without gains, 1.6e-2 to 2.4e-2 behind ReLU², where the copy
variant has 3.74e-2 to 3.77e-2. The weights are off by 0. The kernel is within 7.8e-8 to 3.1e-7 of the FP64 product
of its own operands.

**The switch** is what §2.10 sketched. `--prefill-fp8 off|all|copy-free|CLASSES` (`SPARKPLUG_PREFILL_FP8`), off by
default; nine classes, the nine matrices in bold in §2.9. The model marks the prefill calls of the classes named
(bit 0 of `SpkLinearArgs.reserved`); K04's launcher takes a marked call with N of 1,024 or more and an epilogue the
path has (at first only one of more than 8 rows, which made a row depend on the length of its pass); everything else,
K03 and so every decode step included, runs the code it ran. The engine plans the operand scratch (K + 16 bytes a row
of the longest pass: 101 MB for `all` at 8,192 rows) and
hands it to the backend once. The reference backend computes a taken call by the same rounding, so the shadow
comparison keeps its bound of 2e-3; against the exact product the path is outside every bound of CUDA_KERNELS.md
§6.1, and a row prefilled is not the row decoded: I8 and G-X1 hold within one setting of the switch and not across
it. The SSD prefix cache names the classes in its namespace, so state computed with the switch on does not continue
without it. A configuration with the switch on reports itself as lossy.

**In the engine, on the production artifact** (`nemochonk-nano.splug`, recipe `w25-int4-mxfp8`), `--prefill-fp8 all`
against `off`, one engine at a time under the GPU lock `[MEASURED]`:

- *Cold prefill*, `sparkplug bench --suite prefill` (never-seen prompts of exactly 5,960 and 8,139 tokens, one
  generated token, time to it), 12 runs an arm in four rounds, the arms of a round one after the other, the SM clock
  2,242 to 2,366 MHz in the median of a process:

  | Probe | Tree before the switch | `off` | `all` | `all` against `off` |
  |---|---:|---:|---:|---:|
  | 5,960 tokens | 1,334.2 ms | 1,330.3 ms, 4,480 tok/s | 1,158.9 ms, 5,143 tok/s | **12.9 % shorter** (12.7 to 13.1 a round) |
  | 8,139 tokens | 1,825.5 ms | 1,826.7 ms, 4,455 tok/s | 1,591.2 ms, 5,115 tok/s | **12.9 % shorter** (11.6 to 13.2 a round) |

  The estimate from the kernels alone was 13.8 % (185 of 1,340 ms). With the switch off the time is that of the tree
  before it (−0.3 % and +0.1 %, inside the spread of a round), and six greedy answers of 256 tokens are the same
  tokens as that tree's.
- *What each class does to real activations.* A report of the evaluation harness, 5,082 tokens, prefilled; every
  call of the path computed twice more on its own input, by K04 and by the FP8 path. Relative L2 error of the
  output, all rows of all layers, and the range over the layers:

  | Class | Calls | Error | Layers | Worst row |
  |---|---:|---:|---:|---:|
  | `gdp.wqkv_gate` | 32 | 0.74 % | 0.41 to 1.02 % | 1.8 % |
  | `mlp.w2` (behind ReLU²) | 4 | 1.28 % | 1.27 to 1.97 % | 4.1 % |
  | `mlp.w1` | 4 | 1.64 % | 1.52 to 1.99 % | 3.5 % |
  | `moe.shared.w1` | 28 | 1.87 % | 1.64 to 2.08 % | 4.2 % |
  | `dsa.qkv_proj` | 8 | 1.93 % | 1.82 to 2.07 % | 3.2 % |
  | `gdp.o_proj` | 32 | 2.89 % | 2.34 to 3.79 % | 5.8 % |
  | `moe.shared.w2` (behind ReLU², the product without its addend) | 28 | 3.15 % | 2.42 to 3.84 % | 6.9 % |
  | `moe.latent_up` (the product without its addend) | 28 | 3.16 % | 2.68 to 5.29 % | 8.2 % |
  | `dsa.o_proj` | 8 | 4.27 % | 3.36 to 5.52 % | 8.0 % |

  The activations themselves are 2.66 % from their E4M3 codes in every class (2.5 to 3.7 % for `moe.latent_up`), as
  on synthetic ones. What it does to an output is not one figure: the widest matrix loses a quarter of it, the
  attention's output projection gains half. The pass that goes on from the FP8 results has the same errors to the
  third digit.
- *Likelihood of text.* The texts of `tools/sparkplug-eval/suites.py` (its seed, 240 questions a suite): the
  questions of the suites `json` and `quote` as chat prompts, each with the right answer the harness has for it
  (`Item.solution()`), the 20 reports of `quote` as running text, and `bench/baseline_c1.txt`. A context is
  prefilled cold, with the switch on or off, and the text behind it is said token by token by decode steps, which
  the switch does not change; each token has its log-probability. 670 contexts, 1,807,422 tokens prefilled,
  **76,481 tokens scored**: 0.54730 nat a token with the switch off, 0.54672 with it on, a difference of
  **−0.0006 ± 0.0003** (one standard error, the requests as clusters). Without the first token of each answer, which
  the model gives 14 to 21 nat because it wants to open its reasoning first: −0.0004 ± 0.0002. By set: `json`
  −0.0007, `quote` +0.0001, reports −0.0005, c1 −0.0031 ± 0.0024. No loss can be told from none. A single token
  moves by 0.013 nat in the mean and by more than 0.1 in 3 % of the cases, in both directions.
- *Greedy answers*, 22 prompts (8 questions each of `json` and `quote`, prod-bench's five kinds, the c1 prompt),
  192 tokens: **18 differ** from the answers with the switch off, from token 2, 2, 2, 3, 3, 6, 6, 9, 12, 28, 33, 40,
  43, 56, 58, 66, 93 and 155 on. All open with the model's reasoning, where one changed word leads another way.
  Whether the answers are as often right has not been measured: no suite of the harness has run against either arm.

**What it is, then.** A prefill 12.9 % shorter for no weight memory, 101 MB of scratch and no measurable change of the
likelihood of text, in exchange for a state that is not the default path's: other greedy tokens after a few, G-X1 and
I8 only within one setting, a cache namespace of its own. It stays off by default. Before it is recommended for
serving, the evaluation harness has to judge its answers (`paired_eval.py --before`, [EVAL_HARNESS.md](EVAL_HARNESS.md)
§2) and G-Q1 and G-Q2 have to be run with it on; neither has been.

## 3. K03 for small matrices

`k_linear_decode` gives a matrix of 32 tiles 256 warps, and memory serves a warp one line per about 190 ns `[REPORTED,
M1_NOTES.md §5.2]`. For `dsa.indexer.wq_b`, [512 × 3072] in 1,622,016 bytes:

| | |
|---|---:|
| DRAM | 7.0 µs `[ROOFLINE]` |
| 256 warps × 49.5 lines × 190 ns | 9.4 µs `[ESTIMATE]` |
| as it runs, at the 80 GB/s of the kernel profile | 20 µs `[REPORTED]` |

| Idea of cuda-rust | In the sketch | Worth it here? |
|---|---|---|
| reduction of K inside a block (`gemm_narrow_nt.rs`) | a block is one tile, its warps are up to 32 column slices whose sums meet in shared memory | yes: 1,024 warps instead of 256, and the staging of the activations with its barrier is gone. About 10 µs `[ESTIMATE]` |
| split K without atomics (`gemm_split_k.rs`) | each block writes FP32 partial sums to a slice of its own; a second launch adds the slices in their order | only if one block a tile is too few; it costs a launch |
| stagger (`gemm_narrow_nt.rs`) | tiles start at different columns | no: K03 reads every weight line once, so there is no contention to spread. It is there to be measured |

**Their stagger adds the panels in rotated order, so a result depends on the block that made it.** That would break
G-X1. The sketch rotates only the requests and adds in the order of the record. A row's bits are a function of the
matrix, the activations and `(slices, parts)`, and the tests show that neither `stagger` nor `split` changes one. With
eight slices and one part they are production's bits.

`[MEASURED-COMPILE]` `k_small_rows` 64 registers (its limit), `k_small_finish` 40, no spill, no stack. `proto_bench
small` compares five cuts with production's K03. Two of them keep its bits; they lack only the staging with its
barrier.

**The finer cuts come last, for two reasons.** They are another order of sums. Every kernel that serves the matrix
(one row, a window, a batch, prefill) would have to change together, and beyond 2,048 tokens of context the selection
can change, and the text with it. A change of K12 was dropped for exactly that: less than 1% was not worth other texts
`[REPORTED, M2_NOTES.md §14]`. And 0.5% is an upper bound: the mixer's lane is the longer one in the eight attention
blocks (§9 there), but such a block has since been measured to take the same time whichever lane ends first (§14).

## 4. P2: the drafter's indexer

### 4.1 What `main` does, and what is redundant

In a step with K drafts the drafter's attention block runs K times: once for the K + 1 rows of the window before K14
verifies them, then once for each draft after the first. Each run appends a KV row and an indexer key, projects the
query (`wq_b`), scores every key of the context, selects 2,048 positions and attends to them. Three things there are
not needed:

1. of the window's rows only the commit row drafts, and K14 knows which one it is;
2. draft pass *j* ≥ 1 repeats a selection over a context that has grown by one draft;
3. while the context is at most 2,048 tokens the selection is every position, whatever the query says.

### 4.2 The patches

| Patch | What it changes | Bytes saved | Expected at K = 2 |
|---|---|---|---|
| **1, verify first** | K14 runs before the drafter's attention, which then has one row (`SPK_ROWS_COMMIT`), beside draft 0's experts. All rows still append their KV rows and keys. Programs of several slots keep the old order | K rows of K12 at 1,081,344 B and K scans of the keys at 132 B a position: 3.48 MB at 5,000 tokens, 15 µs `[ROOFLINE]` | about 80 µs, 0.4%, most of it from the overlap `[ESTIMATE, M2_NOTES.md §9]` |
| **2, reuse the selection** (`--mtp-reuse-selection`, off) | passes *j* ≥ 1 call `SPK_DSA_EXTEND`: the KV row, and as selection what the commit row selected plus the drafts since. One launch where there were five | per pass: `wk_wp` 811,008 B, `wq_b` 1,622,016 B, 132 B a position: 3.09 MB at 5,000 tokens, 13 µs `[ROOFLINE]` | one such pass: about 0.2% `[ESTIMATE]`; it grows with K and with the context |
| **3, skip the unread query** | K03 returns before it asks for a line of `wq_b` while no row of the window sees more than 2,048 positions | 1,622,016 B a launch: 16.2 MB for the 10 launches of a K = 2 step, 70 µs; 13.0 MB, 56 µs at K = 0 `[ROOFLINE]` | 0.7 to 0.9% for contexts under 2,048 tokens `[ESTIMATE]`. **Nothing on G-D1**, whose prompt has 4,961 |

A step at a context of 5,000 tokens `[ROOFLINE]`:

| Drafts K | Patch 1 saves | Patch 2 saves on top |
|---:|---:|---:|
| 2 | 3.48 MB, 15 µs | 3.09 MB, 13 µs |
| 3 | 5.22 MB, 22 µs | 6.19 MB, 27 µs |
| 5 | 8.71 MB, 37 µs | 12.37 MB, 53 µs |
| 7 | 12.19 MB, 52 µs | 18.56 MB, 80 µs |

**Patch 2 is in the production code**, behind `--mtp-reuse-selection` and off by default. It is not the patch as it lies in
the folder: since then the KV rows can lie in shared pages (`put_kv` in `k11_dsa.cu` finds the row's record), the dual stream
asks what a call touches (`backend/lanes.rs`), and a selection of 2,080 slots goes to scratch of its own (`mtp_sel`). Patches 1
and 3 are not in it.

Patches 1 and 3 change no bit of anything that is read. Patch 2 can change a draft once the context is longer than
2,048 tokens, so **its gain has to be judged with the tokens a step it leaves** (2.12 today on the c1 prompt). That is
why it is behind a switch.

### 4.3 The emitted tokens cannot change

Row 0 of a step's window holds the last token the request has emitted, rows 1 … K hold the drafts d₁ … d_K. From row
*i* the target samples sᵢ, the token that follows it.

1. **A row's logits are a function of the tokens up to its position**, with the bits it has in a step of its own. That
   is G-X1, which the device passes (32 of 32) and each kernel's tests repeat.
2. **K14 accepts a draft only if it equals what the target sampled.** `verify_commit` (`sampler.rs`) keeps dᵢ if and
   only if dᵢ = sᵢ₋₁, the sample of the row before, and stops at the first that differs. By induction over *i*, every
   row up to the commit row had exactly the tokens a K = 0 run would have had, so its sample is K = 0's: same logits,
   same seed, same position.
3. **A wrong draft leaves nothing behind.** The next step reads the trunk's state of committed rows only: KV rows and
   keys below its position, and the recurrent state of the commit row. Rows past it are written again before any
   launch can see them.
4. **The drafter writes nothing the target reads**: its own KV layer and keys, scratch that the trunk overwrites, and
   `window_ids[1 … K]`. Those enter the target only through 2.

So the way a draft is made decides how many tokens a step commits, and never which ones. Patches 1 and 2 touch only
what makes drafts. Patch 3 also touches the trunk, and needs one more step:

5. K11 reads `q_idx` of a row only if the row sees more than `topk` positions. Patch 3 skips `wq_b` exactly when no
   row of the window does. The reference backend writes NaN into every query it skips, and all tests pass: nothing
   reads one.

What the proof does not cover is a kernel that breaks step 1 on the device. G-X1 is the test for that.

### 4.4 Test plan

| Where | What | State |
|---|---|---|
| CPU, `tests/speculation.rs` | X-2, X-4, X-14, X-16 with the switch on and off; x18 (one row attends), x19 (same drafts alone and beside another request), x20 (reuse is exact up to the top-k), x21 (the query is skipped exactly while nobody reads it) | pass (§7) |
| Device, `tests/dsa.rs` | `an_extended_selection_is_exact_and_can_be_attended_to` | pass on the GB10; `from_ctl = 2` belongs to patch 1 |
| Device, `bench --suite parity --mtp-k 2` and `7` | every launch against the reference | to do |
| G-X1, `bench --suite exactness` | with the switch on and off, K = 2 and 7 | to do; must be 32 of 32 |
| Drafts | acceptance by draft position and tokens a step on the bench prompt and on two long ones, patch 2 on and off | tokens a step on three long texts: below; patch 1 must leave them unchanged to the last digit |
| G-D1, G-D2 | `bench --suite decode --mtp-k 2 --warm-passes 5 --prompt-file prompt0.txt`, A/B/A | to do |

**Patch 2 at 130,000 tokens** `[MEASURED: 4-bit experts, one stream, greedy, K = 2, 256 tokens, the switch by turns in one
process over the same cached prompt, 3 pairs]`. The base has the index kernels a step has now:

| Text | Step, median of the pairs | Tokens a step, off and on | tok/s, off and on |
|---|---:|---:|---:|
| Documents | −0.55 % | 2.116, 2.098 | 103.3, 103.1 |
| Source code | −0.53 % | 1.910, 1.910 | 93.0, 93.4 |
| Server log | −0.43 % | 2.169, 2.188 | 106.1, 107.4 |

Every text came out the same with and without. The steps are shorter by what one launch of the index costs, and a few
drafts more or fewer weigh as much. So the switch stays off. At 522,013 tokens, over the first of the texts alone, a step
takes 24.85 ms with it and 25.33 without, for the same 2.065 tokens: 83.9 tok/s and 81.8.

**Patch 1 is not ported.** With the kernels a step has now, one row in place of three saves about 7 µs of K11 and 17 of K12 at
130,000 positions, once a step of 20.5 ms `[MEASURED: the kernels alone]`. The overlap with the experts, the larger part of
what §4.2 expects, does not grow with the context and has not been measured.

## 5. P3: K02

### 5.1 What was asked for is there

`k_resid_norm` applies the pending update to the three streams, stores them, forms one or two read mixes from the
values in its registers, norms both and stores them: one launch, one read and one write of the streams. `trunk` has
used it that way since 8b70b3f, with the second read for the 28 blocks with experts. What it saves against separate
launches, per row (d = 3,072, a BF16 row is 6,144 B):

| | Separate | Fused, as in `main` | Saved |
|---|---:|---:|---:|
| write, then one read | 67,584 B | 49,152 B | 18,432 B |
| write, then two reads | 92,160 B | 55,296 B | 36,864 B |
| the trunk: 73 launches, 72 with a write, 28 with two reads | 5,578,752 B in 173 launches | 3,735,552 B | **1,843,200 B** `[ROOFLINE]` |

In a prefill of 5,961 rows that is 11.0 GB, 47 ms. In a K = 2 step it is 5.5 MB, which stays in the L2. K02 has 49
registers of 64 and no spill; the variant for d > 4,096 is at its limit of 64.

**K02 cannot be folded into K03 or K04** the same way: RMSNorm needs the whole row before its first output, and
scaling the product afterwards changes its bits.

### 5.2 One step further: a prefill stores the streams once a block

K02 is at the roofline in a prefill: 22.27 GB are 95.6 ms, and it takes 95 ms `[REPORTED]`. The streams of 5,961 rows
(110 MB) do not fit the L2, and **storing them is 36% of those bytes**. The FFN's read needs them with the mixer's
update, but the next launch overwrites what it stored.

`p3-one-store.patch` leaves that store out. It adds two modes to K02:

- **HOLD** (`SPK_RN_HOLD = 64`, with `WRITE`): the reads see the streams as written; nothing is stored.
- **CARRY** (`SPK_RN_CARRY = 128`, with `WRITE`): the launch first makes the write an earlier one held back, from
  `carry`, `carry_gain` and `carry_retain`, then its own. Both round as they always did, and it stores once.

In `trunk`, for a prefill only: the mixer's `o_proj` writes its update to `x_ln`, which has a row's size and is free
until the next attention mixer; the FFN's read holds; the next block's read carries; the final read holds, because
nothing reads the streams after it. No buffer is added. Steps are unchanged, since their streams stay in the L2.

| A prefill, per row | `main` | With the patch |
|---|---:|---:|
| stores of the streams | 72 | 39 |
| reads of an update | 72 | 104 |
| bytes | 3,735,552 | 3,323,904 (**−411,648, −11%**) |

By layer: 12,288 B a row for each of the 32 blocks with an FFN (a store of 18,432 less, a read of 6,144 more), and the
18,432 B of the last store.

| `[ROOFLINE]` | Rows | Saved | Time | Of the TTFT |
|---|---:|---:|---:|---:|
| G-P1 | 5,961 | 2.45 GB | 10.5 ms | 0.65% of 1.624 s |
| G-P2 | 8,139 | 3.35 GB | 14.4 ms | 0.64% of 2.235 s |

Holding every second write, across blocks without an FFN as well, would save 49,152 B a row more (1.3 ms of G-P1) for
a second update buffer of 50 MB. Holding three at a time saves no more than two: each held update is read again by
every launch that still needs it.

### 5.3 Test plan

| Where | What | State |
|---|---|---|
| CPU, `sparkplug-core` | two writes with two stores against hold and carry: streams and three reads, bit for bit; a forgotten update shows | pass (§7) |
| CPU, `sparkplug-models` | which launches of a prefill store, hold and carry, and that each held update is carried with its own gains; X-5: a prefill leaves the KV rows and keys of decode steps, in the trunk and in the drafter | pass (§7) |
| Compiler | registers and spills of the new variants; what runs today keeps its machine code | done (§7) |
| Device, `tests/linear.rs` | `a_held_write_of_k02_is_made_by_the_launch_that_carries_it`: both block shapes, 1, 5 and 131 rows, against two storing launches and the reference's streams | compiled, not run |
| Device | `bench --suite parity`, G-X1, then G-P1 and G-P2 with 4 warm passes, A/B/A | to do. Expect 10 and 14 ms. Four passes spread by 12 and 14 ms even on a calm host `[REPORTED]`, so take K02's own time from a trace as well |

## 6. Measuring without spoiling G-P1 and G-P2

**The baselines.** `[REPORTED, M2_NOTES.md]`, both with recipe `w25-int4-mxfp8`:

| | G-P1, 5,960 tokens, gate 1.703 s | G-P2, 8,139 tokens, gate 2.325 s |
|---|---|---|
| e9a437f | 1.644 s, 3,625 tok/s | 2.270 s, 3,585 tok/s |
| dbc4368 | 1.618 s, 3,684 tok/s | 2.231 s, 3,648 tok/s |
| **6562d82**, a calm host | **1.624 s, 3,670 tok/s** | **2.235 s, 3,642 tok/s** |
| a busy host | 1.714 to 1.792 s: **fails** | 2.440 to 2.445 s: **fails** |

**None of these may be compared with a P1 figure.** They belong to a recipe without MXFP4 matrices in its prefill. A
P1 result needs a baseline of its own: recipe `mxfp4`, the same binary, the switch off.

1. **Alone on the machine.** One GPU user, `/tmp/sparkplug-quiet` raised and renewed, no server (each holds about 44
   GB), no build, load under 2. Write 64 MB as a check: 2.5 ms on a quiet host, 7 to 9 beside a GPU job.
2. **Without the engine first.** The prototypes need no artifact and at most 3 GB:

   ```
   # from the root of the repository; P1_QUIET=0 because you raised the flag yourself
   P=crates/sparkplug-cuda/prototypes B=/tmp/sparkplug-prototypes/proto_bench
   P1_QUIET=0 $P/check.sh                                # CPU tests, 0 spill, the FP4 MMA is in the code
   git apply $P/patches/k08-prefill-grid.patch           # production's K08 at its best: the baseline
   P1_QUIET=0 $P/build.sh
   $B check                                              # must print pass
   $B rate                                               # stop P1 here if mxf4 makes fewer MMAs a nanosecond than f16
   $B experts --alone                                    # stop if no profile beats K08, or a row differs from the row alone
   $B small; $B small --rows 3                           # K03, independent of P1
   git apply -R $P/patches/k08-prefill-grid.patch        # unless it is to stay
   ```
   On 359a852 `build.sh` has to link `k07_ring.cu` and `k08_s2.cu` as well: `k06_experts.cu` calls both (3198d6b, 7e57e95).
3. **Only then in the engine**, behind a switch and only for MXFP4 experts over more than 8 rows, so that decode and
   the production recipe keep their code. That is now the calls with `SPK_EXPERT_PREFILL`: K08's line kernels take
   every step, of up to 32 rows.
4. **A/B/A with one binary**: `bench --suite prefill --warm-passes 4` with the switch off, on, off. If the two outer
   runs differ by more than the effect, the host was not quiet.
5. **After every merge the gates again**, on the production artifact: G-P1, G-P2, G-X1 and G-D1. P1 must change none
   of them; P3 and the W2 patch should improve the first two.

## 7. What has been checked, and what has not

All of it on the CPU, on the reference backend, on 2026-12-22.

| What | Result |
|---|---|
| **P1 and K03**, `prototypes/check.sh` | 12 and 9 tests pass. 32 kernels: no spill, no stack frame. The FP4 MMA is in the machine code of all 24 GEMMs (`OMMA…E2M1.E2M1.E8`), and in no PTX for plain compute_121 |
| Six rules of P1's operand maps and of its grouping, broken one at a time | five fail the tests, one does not compile |
| `proto_bench` | compiles and links without a warning |
| **P2 and P3 together** on `main` 6562d82 | all 91 tests of `sparkplug-models` and all 135 of `sparkplug-core` pass |
| P2 alone, on 816f28d | `sparkplug-core`, and of the models' tests batching, long windows, the drafter and step graphs (43) pass |
| P3 alone, on 816f28d | `sparkplug-core`, and of the models' tests the engine, generation, long windows, the prefix cache, the drafter and step graphs (53) pass |
| Three faults put into P2 and four into P3 | each fails at least one of the new tests |
| `cargo fmt --check` and `cargo clippy -D warnings`, whole workspace and CUDA crate, after each of the four patches and for P3 alone | clean |
| Kernels with P2 | on `main` K03 and K11 keep their registers and spills, and the new `k_dsa_extend` has 30 registers and no spill. On 816f28d K11's scan of three rows, which spills there already, goes from 8 to 16 bytes |
| Kernel with P3 | no spill in any variant: 54 registers for the new one, 63 for d above 4,096. **The one a step runs is the same machine code as today**, line for line |
| The device tests that come with the patches | compile (types only) |

P3 changes one more thing: for d above 4,096, which the model does not have, K02 takes the block's width as a constant. The
new variant spilled 12 bytes there without it.

**Not done, because it needs the GPU:** any run of a kernel, a prototype or a device test; any time; G-X1, parity, the
drafts' acceptance; whether `mxf4` rounds as the CPU tests assume (`proto_bench check` is the first thing to run for
that reason). *Since 2026-12-23* the prototypes of P1 and the FP8 GEMM have run, alone and not in the engine (§2.7 to
§2.10); `prototypes/check.sh` then counts 12 and 9 tests and 47 kernels without spill. `proto_bench small`, the
patches and every device test are still not run. *Stage 2, the same day:* the 12 device tests of K04 and its FP8 path pass on the GB10, and the path has run in the engine on the production artifact (§2.11); what is open there is said at its end. Also not run: the tests of `sparkplug-format` and `sparkplug-server`, which open files outside this
lane's permission. The patches do not touch those two crates.

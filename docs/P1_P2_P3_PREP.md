# P1, P2 and P3: what is ready for the GPU lane

Written on 2026-12-22, on branch `feat/w7-p1-ptx` from `main` 816f28d. Everything here is compiled for sm_121a with
CUDA 13.0 and tested on the CPU. **Nothing has run on a GPU, so no gain below is measured.** Tags:
`[MEASURED-COMPILE]` read from the compiler's output, `[ROOFLINE]` bytes divided by 233 GB/s, `[REPORTED]` from the
notes named, as they are in `main` 9563432 (gates on 6562d82), `[ESTIMATE]` arithmetic with an assumption.

## 1. In short

| Lead | Finding | Ready | Expected |
|---|---|---|---|
| **P1**, prefill on the FP4 tensor core | **It cannot move G-P1 or G-P2 as they stand.** Those gates run `w25-int4-mxfp8`, whose prefill contains no MXFP4 matrix. It applies to the recipe `mxfp4`. There it is within the parity bound only with four FP4 digits per activation, and then it needs as many MMAs as the FP16 path | prototype, 30 kernels, 0 spill; CPU tests; benchmark | open. It hangs on the rate of the `mxf4` MMA, which NVIDIA's peak figure alone does not settle (§2.4) |
| **P2**, the drafter's indexer | Three patches. The emitted tokens cannot change (§4.3); the first patch does not even change a draft | patches with CPU tests | about 0.4%, 0.2% and, for short contexts, 0.8% of a step `[ESTIMATE]` |
| **P3**, one K02 launch that writes and reads twice | **Already in `main`** since the first GPU commit (8b70b3f); the backlog's "absent" is wrong. One step further is ready: a prefill stores the wide residual once a block instead of twice | patch with CPU tests | 10.5 ms of G-P1's 1.624 s, 14.4 ms of G-P2's 2.235 s `[ROOFLINE]` |
| **K03**, small matrices | Cutting K finer and dropping a barrier should halve `dsa.indexer.wq_b`, but the finer cuts change a row's last bits. The stagger gives nothing here | sketch, 2 kernels, 0 spill; CPU tests; benchmark | about 10 of 20 µs a launch, 10 launches a K = 2 step: at most 0.5% `[ESTIMATE]` |
| **Spill audit** | One spill matters: W2 of the W25 experts in prefill | one-pragma patch | 4 to 14 ms of G-P1 `[ESTIMATE]` |

**What I would run, in this order:**

1. `k06-w2-no-spill.patch` and `p3-one-store.patch`, one at a time. They aim at G-P1 and G-P2 on the production recipe
   and change no bit.
2. `p2-1-verify-first.patch` for G-D1.
3. `proto_bench check`, `rate` and `small`. They need no artifact. If `mxf4` is slower than FP16 there, P1 is finished
   for this chip.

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
| MXFP8 | DSA and shared-expert matrices | not E2M1. `kind::mxf8f6f4` with `m16n8k32` takes E4M3, and has the same count as FP16 (§2.4) |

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
| Device, `tests/dsa.rs` | `an_extended_selection_is_exact_and_can_be_attended_to`; `from_ctl = 2` through the shadow backend | compiled, not run |
| Device, `bench --suite parity --mtp-k 2` and `7` | every launch against the reference | to do |
| G-X1, `bench --suite exactness` | with the switch on and off, K = 2 and 7 | to do; must be 32 of 32 |
| Drafts | acceptance by draft position and tokens a step on the bench prompt and on two long ones, patch 2 on and off | to do; patch 1 must leave them unchanged to the last digit |
| G-D1, G-D2 | `bench --suite decode --mtp-k 2 --warm-passes 5 --prompt-file prompt0.txt`, A/B/A | to do |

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
   the production recipe keep their code. Since c533a09 that is more than 16: K08's line kernels take up to 16 rows.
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
that reason). Also not run: the tests of `sparkplug-format` and `sparkplug-server`, which open files outside this
lane's permission. The patches do not touch those two crates.

# M2 step graph and levers L1–L4: implementation notes

Status of the step-graph items of Milestone M2 ([ROADMAP.md](ROADMAP.md) §5 items 3, 3a, 3b) and of the
four levers (items 7–10), as of branch `feat/m2-stepgraph-scaffold` on 2026-12-21. Same conventions as
[M1_NOTES.md](M1_NOTES.md), with one difference that governs everything below: **this work was done
without the GPU** (another worker had it exclusively). Nothing here was executed on the device. The CPU
side is tested; the CUDA side is compiled by nvcc for `sm_121a`, passes the SASS lint of `build.rs`, and
has device tests that were written and type-checked but not run.

**Merged into `main` on 2026-12-21** (merge commit b89fecb). The device tests ran for the first time then,
on the GB10. The merge commit records `m2_glue` 3, `m2_l1` 13, `m2_l2` 5 (plus one timing aid) and `m2_l3` 4,
all passing, and `cargo test --release -p sparkplug-cuda --features cuda` at 122 passed, 2 ignored. This
file records no timing from that run.

Three `m2_l1` tests failed on the device at first. L1's rescore of one row (§3) copied K03's integer path as
it was before the M1 performance pass, which put candidate logits 1–2 ulp off the full head's. The merge
brought the rescore up to date with `k_linear_u4` and added two cases. Later, 408e7b2 put K03's decode
windows of 2 … 4 rows on the integer path too (`k_linear_u4_rows`), and the rescore followed. Since 0c38706 its
kernels are in `kernels/head_rescore.cuh`, for K13's screen of the LM head as well. The header of
`kernels/l1_draft_screen.cu` describes the rescore as it is now; §3 describes it as the branch built it.

**What became of it (2026-12-22, [M2_NOTES.md](M2_NOTES.md)).** The step on the device uses two of the
levers:

- **L1** as it is described here (§3).
- **L3**, which moved into K09 itself. The entry points and the ring bookkeeping of §5 are gone; what is
  left of them is the flag `SPK_GDP_FACTOR_COMMIT` (411c82a).

L2 is not in the step because nothing makes its sparse copy: the artifact carries none, and the engine does not
build one when it loads the drafter (§4). L4 is not in it because a replayed
graph gains nothing from the fused entry points (§6). The engine captures its step graphs itself
(`Runner::run_step`, since 9f6d1cd), one a step shape, with one entry a decoding slot and no padding entries
([CUDA_KERNELS.md](CUDA_KERNELS.md) §1.4). It does not drive the control memory, graph keys and graph table
of §2, and their graph sizes 1, 2, 4, 8 and 16 are not the engine's. The rest of this document describes the
parts as they were built.

| Part | CPU definition and tests | CUDA | Device test |
|---|---|---|---|
| Glue: `spk_sg_begin`, `spk_sg_end` | `step_graph/glue.rs` | `kernels/step_graph_ffi.cu` | `tests/m2_glue.rs` (run at the merge: 3 pass) |
| Control memory, graph keys and policy, graph table | `step_graph/{control,key,table}.rs` | backend-agnostic Rust, runs on any `M2Backend` | covered through the glue test; no end-to-end device run |
| L1 `spk_m2_draft_head_screen` | `levers/l1_draft_screen.rs` | `kernels/l1_draft_screen.cu` | `tests/m2_l1.rs` (run at the merge: 13 pass) |
| L2 `spk_m2_mxfp4_w2_sparse` | `levers/l2_sparse_w2.rs` | `kernels/l2_sparse_w2.cu` | `tests/m2_l2.rs` (run at the merge: 5 pass, plus a timing aid) |
| L3, since 411c82a a flag of K09 (§5) | `sparkplug-core/src/reference/k09.rs` | `kernels/k09_decode.cu` | `tests/gdp_factor.rs` |
| L4 `spk_m2_router_latent`, `spk_m2_dsa_select`, `spk_m2_experts_latent_up` | `levers/l4_fusion.rs`, `levers/sink.rs` | `kernels/l4_fused.cu` | identical by construction (§6) |
| `M2Backend` for `CudaBackend` | `step_graph/launch.rs` (trait), `step_graph/reference.rs` (`RefM2`) | `step_graph/ffi.rs` | through the tests above |

No gate of ROADMAP §5 is claimed here. On the branch, G-X1, G-D1 and G-D2 needed the engine to drive
`StepGraphs` with the drafter program on the device. That is still not wired (§9), and `main` has since
reached the device by another path (see the note above).

## 1. The interface

Everything is additive. `include/sparkplug_cuda.h` is unchanged, its 30 functions keep their meaning and
`SPK_ABI_VERSION` stays 1. (2026-12-23: that header has 36 functions by now. The version is 2 since the slot
record names a page table, [ADR-017](ADRs/ADR-017-shared-paged-kv-pool.md).)
`include/sparkplug_m2.h` declares seven new functions for this (it was nine
before L3 moved into K09) and two new structs:

| Function | Arguments | Section |
|---|---|---|
| `spk_sg_begin`, `spk_sg_end` | `SpkSgArgs` (48 B) | §2 |
| `spk_m2_draft_head_screen` | `SpkHeadArgs` | §3 |
| `spk_m2_mxfp4_w2_sparse` | `SpkExpertArgs` | §4 |
| `spk_m2_router_latent`, `spk_m2_dsa_select`, `spk_m2_experts_latent_up` | two launcher structs each | §6 |

`SpkSgRecord` (128 B, one line) is what the host reads per slot and step. Every other entry point takes
the argument struct of the launcher it stands in for, so a call site changes its function and nothing
else. Every function follows CUDA_KERNELS.md §1.2 (no host synchronisation, no allocation, no host branch
on device data, engine-lifetime pointers), so each can be captured into a step graph.

The layouts are held equal three ways: `SPK_M2_ASSERT`s in the header, which the Rust tests parse and
compare with the `#[repr(C)]` mirrors in `step_graph/glue.rs` (so they hold without nvcc); `static_assert`s
in `step_graph_ffi.cu`; and `spk_m2_abi_table`, nvcc's own `sizeof`/`offsetof`, which `tests/m2_glue.rs`
compares with `glue::abi_layout()`. The constants of the header (`SPK_NO_DRAFT`, `SPK_SG_*`,
`SPK_BV_FIRST_*`, `SPK_CTL_IN_PADDING`, `SPK_SG_RING_OFFSET`, `SPK_SG_MAX_ENTRIES`, the L1 and L2 constants)
are parsed out of the header by unit tests and compared with the Rust ones; another test checks that every
`M2Call` has exactly one declaration and every declaration an `M2Call`, but for `spk_m2_sample_weights`
(5b86c77), with which the tests read K14's weights.

On the Rust side the M2 calls are their own type (`M2Call`) and their own trait (`M2Backend: Backend`)
rather than new variants of `sparkplug-core`'s `KernelCall`: nothing in `sparkplug-core` changed, and a
backend that implements only `Backend` still runs every M1 program. `RefM2` (CPU) and `CudaBackend`
(feature `cuda`, `step_graph/ffi.rs`) implement it. In profiling mode the CUDA backend times M2 calls like
launcher calls, under the C function's name.

## 2. The step graph (items 3, 3a, 3b)

### 2.1 Control memory (`step_graph/control.rs`)

A captured graph bakes every pointer. What changes between steps reaches the kernels through records at
fixed addresses, allocated once by `StepControl`:

| Record | Size | Written by |
|---|---|---|
| working control blocks `SpkStepCtl[16]` | 8,192 B | the graph; entry 0 is the fast path's own block |
| working slot records `SpkSlotView[16]` | 4,736 B | `spk_sg_begin`; the host for entry 0 on the fast path |
| batch control blocks `SpkStepCtl[16]` | 8,192 B | `spk_sg_end`; the host when a slot joins |
| slot table `SpkSlotView[slots]` | 296 B per slot | the host, once per slot |
| batch view `SpkBatchView` | 256 B | the host when the batch changes; `spk_sg_end` (window) |
| staging: `SpkStagingView`, then the record ring | 128 B + 128 B per record (1,023 by default) | `spk_sg_end`; pinned, read in place |

Between two steps of an unchanged batch the host writes none of it. It reads one `SpkSgRecord` per slot
(`StepControl::poll`, which checks sequence numbers and reports a ring overrun).

### 2.2 The glue (`step_graph/glue.rs`, `kernels/step_graph_ffi.cu`)

```text
fast path (B = 1)                      batched (B = 2, 4, 8, 16)
─────────────────                      ─────────────────────
                                       spk_sg_begin   batch window → working records 0..B
program of entry 0 on ctls[0]          program of entry b on ctls[b], b < B
spk_sg_end     advance, publish        spk_sg_end     advance, store back, publish, next window
```

* `spk_sg_begin` loads the window `[first, first + B)` of the batch view into the working records. A
  padding entry repeats the window's first entry and gets `SPK_CTL_IN_PADDING` (bit 31 of `flags_in`).
  Each window is trimmed or padded to the `verify` drafts of the graph; a pad repeats the previous
  window token, a guess that verification accepts or rejects like any other.
* `spk_sg_end` moves the leading proposals of `next_drafts[]` (at most K, none after a stop) into the
  window, stores the live blocks back into the batch, appends one record per live entry to the ring and
  moves the window by B (back to 0 after the last). Padding entries are dropped. For 9 to 16 slots the
  B = 16 graph covers every live slot in one launch.
* On the fast path there is no `spk_sg_begin`: the working block is the slot's block, and K14 advances
  position, context length and ring base in it as in M1.

Both kernels are one block of one warp per entry. A control block (128 words) goes through shared memory,
lane 0 does the scalar bookkeeping, and a record is the 32 words of one line, one per lane. Everything is
integer logic transcribed from `glue.rs`, which is the definition. `tests/m2_glue.rs` compares the two
byte for byte: every record, every working and batch control block (with the one stored device address,
`ctl.batch`, cleared) and the batch window, for B = 1 at K, L ∈ {0, 1, 2}, B = 2 at K = 2, L ∈ {0, 1, 2},
B = 4 and 8 at K = 0, B = 16 at K = L = 1, on 1 to 16 slots over 6 steps; and the pair captured once and replayed for 11
slots on the B = 8 graph.

### 2.3 Which graph runs a step (`step_graph/key.rs`)

`GraphKey` is `(B, K, L, head, part)`. `GraphPolicy` captures at start-up, default first
(ARCHITECTURE.md §9.3):

* the default graph, B = 1 with K = 2 and L = 2, and the fast path at every shorter draft length
  L = 1, 0 (item 3a: a short draft does not pay for unused verify rows; the record's `next_rows` says
  which the next step needs);
* with `--max-concurrency > 1`, B = 2 with K = 2, B = 4 with K = 2 (three slots and a padding entry) and
  with K = 1 (four slots), and B = 8 and 16 with K = 1 (item 3b; `drafts_for_batch`, ADR-003, the engine's rule
  where it does not pick K itself);
* with `Precapture::All`, every smaller K of the fast path and every shorter L of B = 2.

A batch runs the smallest captured size that holds it, padding up to that size (`plan`). A batch verifies the longest of its drafts, the shorter ones padded by `spk_sg_begin`.
Host-sampler shapes (`Full`, `TargetOnly` + `DraftOnly`) are captured on first use.

### 2.4 The table (`step_graph/table.rs`)

`StepGraphs` captures a shape as `begin_graph`, `[spk_sg_begin]`, the emitter's program through the lever
sink, `spk_sg_end`, `end_graph`, and replays it. A shape whose capture fails runs as the same launch
list, eagerly. For the default graph that is an error unless the policy's `allow_eager` is set (the binary
has no flag for it). An error of the program itself is reported as such and is not mistaken for a capture
failure. The CPU tests run all of this on `RefM2`, which records and replays launch lists exactly like a
device graph (host reads, writes and syncs are refused inside a capture): first-use capture, the eager
fallback giving the same results, padding leaving no trace, 9 to 16 slots as one launch, the
fast path following the draft length, B = 2 keeping MTP, host-sampler steps as two graphs.

## 3. L1: Q2 screen for the draft head (item 7)

The drafter takes its proposal greedily from the draft head (`[44,800 × 3,072]` INT4-g32 for
NemoChonk-Nano, 79.6 MB per draft step). The screen streams a Q2G64 copy instead (34.4 MB of codes,
8.6 MB of parameters), built at load time from the INT4 tiles by `build_q2`, which a test holds byte for
byte to the converter's row search. Per row it keeps the rows whose approximate logit is within a margin
of the best, halving the margin (m, m/2 … m/16, then 0) until at most `cap` remain, and picks the argmax
of their exact INT4 logits, ties to the lower id, through the shortlist. A wrong screen costs an accepted
draft, never an emitted token: the trunk verifies every draft, so the call never reports an overflow.

`kernels/l1_draft_screen.cu` is four launches:

| Kernel | Grid | Work |
|---|---|---|
| `k_q2_screen<R>` | 64 blocks, one thread per head row | approximate logits of all rows, one running maximum per block |
| `k_q2_select` | one 1,024-thread block per row | best of the 64 maxima, counts at all six levels, the level, candidate ids in increasing order |
| `k_rescore_u4` / `k_rescore_mma` | one block per candidate (≤ 128, looping) | the exact logit of each candidate |
| `k_pick` | one block per row | argmax, shortlist, `NUMERIC_FAULT` on no candidate or a non-finite logit |

Numbers, as designed (not yet measured on the device):

* The approximate logits are bit-identical to the CPU definition: each weight is FP16 of code·step +
  offset (separate multiply and add, as `q2_decode`), activations are FP16, and an FP16 × FP16 product is
  exact in FP32, so the column-order `fmaf` chain is the CPU's sum. The candidate lists are therefore the
  CPU's.
* The exact logits are meant to be bit-identical to the device full head (K13 → `spk_linear_launch`) on
  the same call. The rescore copies K03's arithmetic for the path K03 would take: the INT4 integer
  tensor-core path for one row (integer group sums are exact in any order; the FP32 steps after them
  copied operation for operation, with K03's split of the columns), the FP16 `mma.m16n8k16` path
  otherwise (same fragments, same B column, the two fused multiply-adds ptxas emits for K03's
  dequantisation). This is a copy, not a call: a change of K03's order or split breaks it, and
  `tests/m2_l1.rs` compares the two directly. Against the CPU's `exact_logit` the tolerance is K13's
  (rel ≤ 2e-3).
* `SPK_E_INVALID` for every contract violation the CPU rejects; `SPK_E_UNSUPPORTED` only for misaligned
  buffers (head and Q2 codes 16 B, the rest 4 B).

For the first device run: bit identity with the full head on the tensor-core path; the
`cudaFuncSetAttribute` for more than 48 KB of shared memory happens on first use, as in K03, which may fall
inside a capture; the speed of `k_q2_screen` (about 160 µs for 43 MB is the target; 64 blocks on 48 SMs
may balance badly); and the rescore at large candidate counts (the worst case, cap 512 × 4 rows, reads
about 58 MB).

**In the engine's step** (02f3a8b; measured in [M2_NOTES.md](M2_NOTES.md) §9). The step runs L1 for
every draft. It does not use this scaffold's `StepGraphs`: it uses the engine's own step graphs.

- **The Q2 copy.** The draft head is the LM head's rows at the shortlist's ids, so its Q2 copy is the
  LM head's Q2 copy gathered at those ids (`layouts::q2_gather_rows`). It is gathered once at start-up
  (`BoundArch::enable_draft_screen`), instead of being searched again with `build_q2`.
- **The call.** `mtp_head` launches K13 tagged `SPK_M2_HEAD_DRAFT`, and the CUDA backend routes it to
  `spk_m2_draft_head_screen`.
- **Speed.** Measured with `tests/m2_l1.rs`'s timing aid:
  - one row: 226–236 µs a call, against 378–399 µs for the full draft head and the 160 µs target;
  - three rows: 274–291 µs.

  The copy streams at about 205 GB/s. A grid of 48 blocks measured the same as 64.
- **Tokens.** G-X1 passes: 32 of 32 prompts identical, 1.959 tokens a step.
- **Batches** (234f9ff, c533a09). A call takes the rows of up to 16 entries of a step program, one each, and a
  launch of `k_q2_screen` streams the copy once for up to eight of them. With more than four rows its grid has 48
  blocks.
- **How sure the drafter is** (ba361fc). `k_pick` also stores the probability of the draft it picks, over the exact
  logits of the candidates, in `draft_confidence` of the entry's control block. The engine asks for it where it picks
  K itself ([CUDA_KERNELS.md](CUDA_KERNELS.md) K13). As of a88a2a9 (2026-12-23) no GPU has run this part.

## 4. L2: sparse-W2 copy of the drafter's experts (item 8)

An MXFP4 expert's mid activations `h = clamped_relu2(W1·a)/4` are mostly zero, and `W2·h` only needs
the columns of `W2` where `h` is not. A transposed copy, `SPK_M2_FMT_MXFP4_W2T` (1,671,168 B per expert,
855.6 MB for the drafter's 512 experts), lets the kernel stream just those rows. It is built at load time
from the artifact's MXFP4 records (`levers/l2_sparse_w2.rs`, `build`), so the artifact does not change.

`kernels/l2_sparse_w2.cu` is two launches:

* `k_w2_sparse`, grid `(rows·top_k, ⌈k_lat/256⌉)`, 512 threads, `4·n_mid` + 32 KiB of dynamic shared
  memory (48 KiB at the largest n_mid, no opt-in). A block finds its route from the Groups record on the
  device. A slot without a route writes zeros, so every slot of `y` is written once. Otherwise the block
  compacts the route's active rows (FP16 bits other than ±0) in increasing order, streams those rows of
  W2ᵀ (a full line per row per warp, four rounds of loads in flight) and adds each column's products in
  increasing row order, then `y = (acc·weight)·4`. The grid depends only on `rows·top_k`, which the host
  knows.
* The slot reduction and latent RMSNorm are K08's own `k_expert_reduce`, now reached through
  `spk_expert_reduce_launch` (declared in `common.cuh`, defined in `k06_experts.cu`; K06–K08 call it with
  the same grid, block, shared memory and arguments as before). It is skipped with flags bit 0.

Numbers, as designed: `y` is bit-identical to the CPU definition, signs of zero included (the same
`__fmul_rn` / `__fadd_rn` sequence; the SASS has no FFMA and no flush to zero). Only NaN payloads may
differ. `out` is within one BF16 step of the CPU, because the device reduction orders its mean square
differently. Against the device K08, which adds 16 products at a time on the tensor core, `y` is not
bit-identical and is held to the K06–K08 tolerance of CUDA_KERNELS.md §6.1 (rel ≤ 5e-3). `SPK_E_INVALID`
covers the geometry and argument checks; `SPK_E_UNSUPPORTED` covers misalignment and k_lat > 8,192 with
the reduction.

For the first device run: compute-sanitizer on `tests/m2_l2.rs` (the compaction and the per-round reuse of
shared memory), and the ignored `time_one_token` against the dense W2 stage. At Nano decode about 30 blocks
of 16 warps stream, which may be latency-bound (M1_NOTES.md §5.2); smaller column tiles or more warps per
route are the first knob.

## 5. L3: factor commit of the GDP state ring (item 9)

**Replaced (411c82a).** Factor commit is now a flag of K09, `SPK_GDP_FACTOR_COMMIT`, which every step
program sets; [CUDA_KERNELS.md](CUDA_KERNELS.md) K09 describes it. The entry points, the files
`levers/l3_factor_commit.rs` and `kernels/l3_gdp_factor.cu` and the test `tests/m2_l3.rs` that this section
names no longer exist. `kernels/k09_gdp.cu` is `k10_prefill.cu` now and holds K10 alone. The decode step is one
kernel, `k_gdp_step` in `kernels/k09_decode.cu`, and `kernels/k09_gdp.cuh` still has the factor layout and
`gdp::replay`. `tests/gdp_factor.rs` has taken the place of `m2_l3.rs`.
A later step needs no materialised state: a state on the checkpoint grid is always
stored in full, and those are the only ones the engine copies out. The section stays because its argument
for bit identity is still the kernel's.

K09 writes the whole recurrent state of every row to the ring (786 KB per mixer and row for
NemoChonk-Nano). A draft row's state is read again only if the draft is accepted, and it differs from the
state before it by a decay and `nh` rank-one updates. With factor commit, row 0 still stores its full state,
and rows r ≥ 1 store only the factors `k̂[nh][dk] | v'[nh][dv] | e` of their update (55 KB) at the start of
each head's share of the entry, plus their conv window in full. The next step rebuilds its start state from
the last full entry, `ring_base − commit_row`, by replaying the accepted entries. The replay performs the
original update's multiplications and fused multiply-adds on the same operands in the same order, so the
state is bit for bit the one K09 would have stored. The CPU tests hold `step_recording` to the reference
K09 step bit for bit, and a factor ring to a full-state ring over 40 steps of mixed draft lengths in a
4-entry ring.

On the device, K09's scan is shared rather than copied. `k_gdp_scan` in `k09_gdp.cu` became
`template <bool kFactor>`, with every difference behind `if constexpr`; `kernels/k09_gdp.cuh` holds the
factor layout, `gdp::replay` and the internal launcher `spk_gdp_decode_launch`. The SASS of
`k_gdp_scan<false>` and of `k_gdp_prep` is instruction for instruction the SASS of the M1 kernels (1,448
and 1,200 instructions), so K09 itself did not change.

* `spk_m2_gdp_decode_factor`: K09's prep kernel, then `k_gdp_scan<true>`, one block per head. A block
  loads its head's share of the full entry, replays the factor entries in order, synchronises, and only
  then runs the rows and stores. That is how every load precedes every store although the destinations
  overlap the sources (4 entries, K = 2). A block touches only its own head's shares and conv channels,
  and the conv source `ring_base` is never a destination. A `SPK_CTL_IN_PADDING` entry stores nothing.
* `spk_m2_gdp_materialize`: one block per head; load, replay up to the target row, synchronise, store into
  `out` or in place at `ring_base`.
* The device bit-identity argument is the CPU's, per backend: the scan computes
  `S = __fmul_rn(S, e)`, then for each j `S = __fmaf_rn(v', k̂[i], S)` with
  `v' = __fmul_rn(__fsub_rn(v, sk), β)`. The record stores those `e`, `k̂` and `v'`, and `gdp::replay`
  issues the same operations in the same order.
* Host checks: `SPK_E_UNSUPPORTED` when the factors do not fit a head's share or rows > 8. The ring size is
  in device memory, so a ring too small for the step, an impossible `commit_row`, a materialisation past
  the commit row, or an in-place one of another row is detected on the device: nothing is stored and
  `NUMERIC_FAULT` is raised (`sparkplug_m2.h` says so). The CPU definition reports these as errors, and it
  returns `Invalid` where the device returns `Unsupported` for a geometry that does not fit.

For the first device run: `tests/m2_l3.rs` drives plain K09 and the factor decode side by side for 40 steps
at Nano geometry and requires bit identity of the outputs and of every materialised state. If it fails,
look first at the factor-store indexing in `k_gdp_scan<true>`. Against `RefM2` it allows the existing K09
tolerances. Its CPU side runs the reference at full geometry, so it may be slow.

## 6. L4: launch fusion (item 10)

`levers/l4_fusion.rs` recognises the three runs by the buffers they read and write, not by position in a
program, and `levers/sink.rs` (`LeverSink`) rewrites them as the program emits:

| Fused call | Run it replaces | Kernels behind it today |
|---|---|---|
| `spk_m2_router_latent` | K05 `router_topk`, K03 `latent_down` on the same input rows | `spk_k_router_topk`, then `spk_k_linear_decode` |
| `spk_m2_dsa_select` | K11 append, K03 `wq_b`, K11 top-k of the same mixer | `spk_k_dsa_index` (APPEND), `spk_k_linear_decode`, `spk_k_dsa_index` (TOPK) |
| `spk_m2_experts_latent_up` | K06 / K08 with reduction and norm, K03 `latent_up` | `spk_k_w25_decode` or `spk_k_mxfp4_moe`, then `spk_k_linear_decode` |

`kernels/l4_fused.cu` calls the same launchers in the same order as `l4_fusion::expand`, which is what
`RefM2` executes, so the result is the run's by construction. The launcher checks the preconditions the
classifier relies on (the router computes its gate, `wq_b` reads `x_ln` and writes `q_idx`, the experts
reduce into the buffer `latent_up` reads, the sparse-W2 copy is not fused here).

What this buys today is launcher calls, not kernels: the step program makes 396 calls in M1 and 324 with
L4, and the design count of CUDA_KERNELS.md §4.1 drops from 526 to 446, but the device still executes as
many kernels, because the kernel bodies live in anonymous namespaces of `k03_linear.cu`, `k05_router.cu`,
`k06_experts.cu` and `k11_dsa.cu`. Merging each run into one kernel is a change inside those files and
the −0.19 ms of SPEC.md §4.5 is not yet earned. Inside a captured graph a launcher call costs nothing at
replay, so until the kernels merge, L4's effect on a graph replay is nil; its effect is on eager steps.

## 7. Files

| File | What |
|---|---|
| `include/sparkplug_m2.h` | the seven functions, `SpkSgArgs`, `SpkSgRecord`, constants, layout asserts |
| `kernels/step_graph_ffi.cu` | `k_sg_begin`, `k_sg_end`, `spk_m2_abi_table` |
| `kernels/l1_draft_screen.cu`, `l2_sparse_w2.cu`, `l4_fused.cu` | the lever entry points |
| `kernels/k06_experts.cu`, `common.cuh` (additive) | K08's reduction shared with L2 |
| `src/step_graph/{glue,control,key,table,launch,reference,ffi}.rs` | §1, §2 |
| `src/levers/{l1_draft_screen,l2_sparse_w2,l4_fusion,sink}.rs` | §3, §4, §6 |
| `tests/m2_glue.rs`, `tests/m2_l1.rs`, `tests/m2_l2.rs` | device tests (feature `cuda`) |

## 8. How it was checked

On this branch, without the GPU:

* `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`;
* `cargo check --workspace --features cuda`, which runs nvcc on every kernel file (`-arch=sm_121a -O3`)
  and the SASS lint for the ptxas uniform-LEA miscompile (M1_NOTES.md §5.1) on each object;
* `cargo clippy --workspace --all-targets --features sparkplug-cuda/cuda -- -D warnings`, which builds the
  kernels again and type-checks the device tests;
* `cargo test --workspace` (CPU): 71 unit tests in `sparkplug-cuda`, among them every CPU claim made
  above.

Not done on the branch: any run of a device test, any timing. The merge into `main` ran the device
tests (the note at the top has the counts and the L1 fix). This file records no timing.

## 9. What is owed, in order

Items 1, 2, 3 and 5 are settled ([M2_NOTES.md](M2_NOTES.md)): the device tests pass, the engine runs
graphs with the drafter program, the levers were measured in the step, and L3 no longer has the limit of
item 5. Item 4 was not built (§6).

1. Run the device tests on the GPU: `cargo test -p sparkplug-cuda --features cuda --test m2_glue --test
   m2_l1 --test m2_l2 --test m2_l3`. Each file's header says what it compares; §3–§5 say what to look at
   first if one fails. *Done when the branch was merged into `main` (see the note at the top).
   `gdp_factor` has taken the place of `m2_l3` (§5).*
2. Wire the engine to `StepGraphs` with the drafter program (items 1, 2), so that G-X1 can run: K = 2
   against K = 0 at temperature 0 on the full head. *Still open for `StepGraphs`. On `main`, G-X1 runs
   without it (408e7b2, `bench --suite exactness`), and step shapes are captured as CUDA graphs by
   `Runner::run_step` (9f6d1cd).*
3. Measure graph replay against eager steps (item 6, the step trace) and the lever deltas against
   SPEC.md §4.5.
4. L4 proper: merge the kernels of each fused run (§6).
5. L3 and the speculative-launch undo: `prev_ring_base` is unavailable with fewer than 2K + 2 ring
   entries (`levers/l3_factor_commit.rs`); the engine must not offer it then.

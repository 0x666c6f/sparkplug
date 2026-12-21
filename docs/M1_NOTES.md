# M1 implementation notes

Status of Milestone M1 ([ROADMAP.md](ROADMAP.md) §4: exact c1 decode, K = 0, eager, with kernel parity) as
implemented and measured on Spark A (DGX Spark, GB10, `sm_121a`, CUDA 13.0.88, 48 SMs, 121 GiB unified
memory, the GPU dedicated to sparkplug) on 2026-12-21. Same conventions as [M0_NOTES.md](M0_NOTES.md):
every number below was measured on that machine with the code of this commit unless it says otherwise,
and every deviation names the code that carries it.

**M1 is not finished.** All 14 kernel families run on the GPU and meet their kernel tolerances against
the reference backend, on the tiny fixture and on the real 31.8 GB artifact, and the real model generates
text end to end. The performance gates are not met: exact decode runs at 45.8 tok/s against a gate of 60,
and cold prefill is 6.5 times slower than its gate. Model parity against baseline dumps (P-10) has not
been run.

## 1. Gates

| Gate | Requirement | Measured | Verdict |
|---|---|---|---|
| G-N1 | KP-01…KP-14 at the tolerances of [CUDA_KERNELS.md](CUDA_KERNELS.md) §6.1; P-11 | 0 failed comparisons on the tiny fixture (W25 and MXFP4 variants, chunked prefill) and on the real artifact (§4); P-11 holds per kernel and per token, not bit for bit across the whole model (§6.4) | **pass at kernel level; P-11 needs a decision** |
| G-N2 | P-10 against baseline dumps at calibrated thresholds | not run: no baseline dumps exist yet | **owed** |
| G-D0 | exact decode ≥ 60 tok/s at c1; K03, K06, K13 ≥ 200 GB/s | 45.8 tok/s (256 tokens after a 38-token prompt); K03 173 GB/s, K06 110 GB/s, K13 211 GB/s | **fail** |
| G-P1 | cold prefill, 5,960 tokens: TTFT ≤ 1.703 s | 11.02 s (5,961 tokens, 541 tok/s) | **fail** |
| G-P2 | cold prefill, 8,139 tokens: TTFT ≤ 2.325 s | 15.61 s (8,138 tokens, 521 tok/s) | **fail** |

ROADMAP §8 says what a G-D0 failure means: stop and fix the kernels before any M2 work. §7 below is the
ordered list of what that takes, with the measurements behind each estimate.

## 2. What exists

`crates/sparkplug-cuda` now builds a kernel library with `--features cuda` (`build.rs`: nvcc
`-arch=sm_121a`, one object per file, a SASS lint, static library; `SPARKPLUG_CUDA_CHECK_ONLY=1` still
type-checks without nvcc).

| Family | File | Device kernels | Design in one line |
|---|---|---|---|
| runtime | `shim/rt.cpp` | — | probe, create/destroy, register/unregister, alloc/free by memory class, copy, advise, graph capture/launch, sync, last error |
| probe | `kernels/stream.cu` | `k_stream_read` | streaming read with checksum, optional copy: the residency probe and the loader's bulk copy |
| K01 | `k01_embed.cu` | `k_embed_gather` | one block per row |
| K02 | `k02_resid_norm.cu` | `k_resid_norm` | residual write and up to two RMSNorm reads in one launch |
| K03 | `k03_linear.cu` | `k_linear_u4`, `k_linear_decode<FMT>`, `k_linear_decode_bf16` | single-row INT4 through the 4-bit integer tensor core (§5.3); MXFP8, wide-K INT4 and M > 1 through FP16 `mma.m16n8k16` |
| K04 | `k03_linear.cu` | `k_linear_prefill<FMT>` | FP16 tensor core, 16-row tiles × 8-column batches |
| K05 | `k05_router.cu` | `k_router_gate`, `k_router_select`, `k_router_fill` | gate logits, exact top-k with pruning and softmax, `Groups` record |
| K06–K08 | `k06_experts.cu` | `k_expert<FMT, STAGE, NB>`, `k_expert_reduce` | persistent blocks pull (expert, route chunk, rows) items; W1, W2, then slot reduction with the latent norm |
| K09, K10 | `k09_gdp.cu` | `k_gdp_prep`, `k_gdp_scan` | decode and prefill launch the same two kernels, so they are bit-identical by construction |
| K11 | `k11_dsa.cu` | `k_dsa_dots`, `k_dsa_append`, `k_dsa_scan`, `k_dsa_select` | append: E4M3 KV row and indexer key; top-k: scores, then an exact four-pass radix select |
| K12 | `k11_dsa.cu` | `k_smqa` | one block per (row, head) over the selected positions |
| K13 | `k13_head.cu` | K03's kernels, `k_head_post` | full INT4 head through `k_linear_u4`, then argmax; the Q2 screen is M2 |
| K14 | `k14_sample.cu` | `k_sample_verify` | greedy sample, verify, commit bookkeeping; integer logic |

Host side: `CudaBackend` (`src/lib.rs`, `src/device.rs`), the `shadow` parity backend (`src/shadow.rs`),
`HybridArch` scratch planning for the device (`sparkplug-models/src/hybrid.rs`), residency tiers and the
loader (`sparkplug-format/src/reader.rs`), and the CLI: `--backend auto|reference|cuda|shadow`,
`--residency auto|hybrid|registered|pageable|pinned|device`, `bench --suite decode|kernels|parity|residency`.

Tests on the GPU (`cargo test --release -p sparkplug-cuda --features cuda`: 17 device tests and the 2
ABI layout tests):

| File | What it checks |
|---|---|
| `tests/smoke.rs` | probe, memory classes round trip, zeroed scratch and control memory, an empty graph, the streaming probe |
| `tests/parity.rs` | every launch of a tiny generation against the reference, W25 and MXFP4 experts; chunked prefill |
| `tests/gdp.rs` | K10 at model geometry; state drift over 256 free-running steps; K10 ≡ repeated K09, bit for bit |
| `tests/dsa.rs` | K11 and K12 at model geometry: KV rows, keys, head weights, selection exact; attention within tolerance |
| `tests/linear.rs` | `k_linear_u4` at the five INT4 shapes of the model, each epilogue it supports, commit rows, exponent-range edges, NaN/Inf |
| `tests/e2e.rs` | greedy generation on the device equals the reference token for token; prefilling a generated prefix continues like decode |

## 3. Measured performance

Real artifact (`payload_blake3 552eac35…`, [M0_NOTES.md](M0_NOTES.md) §4), residency `device`, exact K = 0,
full head, eager, one request. Reports: `bench --suite decode|kernels --report`.

**Cold start.** `ready in 1.80–1.91 s`: CUDA context 0.2–0.3 s, weights 1.35–1.45 s (map 0.05 s, device
allocation 0.96–1.07 s, copy 0.31 s), state pool 0.07 s, tokenizer and engine 0.10 s. `sparkplug run`
with a 13-token prompt and 160 generated tokens takes 5.9 s of wall time in total.

**Decode** (38-token bench prompt, warm mean of 3 passes):

| Generated | tok/s | ITL p50 | ITL p95 | ITL p99 |
|---:|---:|---:|---:|---:|
| 256 | 45.8 | 21.8 ms | 22.4 ms | 22.8 ms |
| 512 | 44.7 | 22.4 ms | 23.3 ms | 23.5 ms |
| 2,048 | 38.9 | 25.7 ms | 29.5 ms | 30.2 ms |
| after a 5,961-token prompt | 29.9 | 33.5 ms | — | — |

Decode slows with context because K12 walks the selected positions (up to 2,048) with one thread per
position; this is the first thing to fix for real use (§7.2). TTFT for the 38-token prompt is 127 ms.

Progression during this pass, same bench: 40.8 tok/s with the first complete kernel set, 43.2 after
`k_linear_u4`, 45.7–46.5 after the K11 rework.

**Decode by family** (`bench --suite kernels`, one sync per launcher call, 255 steps, 22.98 ms/step in
kernels; a step is 396 launcher calls and 529 kernel launches):

| Family | Calls/step (kernels per call) | ms/step | Weight MB/step | GB/s |
|---|---:|---:|---:|---:|
| K03 trunk linears | 208 (1) | 12.05 | 2,086.4 | 173.2 |
| K06 routed experts | 28 (3) | 3.71 | 407.5 | 109.8 |
| K13 head | 1 (2) | 2.21 | 465.6 | 210.7 |
| K12 attention | 8 (1) | 1.35 | — | — |
| K09 GDP | 32 (2) | 1.18 | — | — |
| K05 router | 28 (2) | 1.11 | (88 MB of gates, not counted) | — |
| K02 norms | 73 (1) | 0.93 | — | — |
| K11 append, top-k | 16 (2) | 0.38 | — | — |
| K14, K01 | 2 (1) | 0.06 | — | — |

By weight matrix (µs per launch → GB/s): INT4 `[18432×3072]` 162.0 → 202; `[12288×3072]` 111.2 → 196;
`[4096×3072]` 44.7 → 163; `[3072×4096]` 45.7 → 159; `[3072×1536]` 25.4 → 107; `[3072×12288]` (FP16 path)
148.1 → 147; MXFP8 `[4608×3072]` 74.1 → 197; `[3072×4096]` 72.7 → 178; `[3072×768]` 18.9 → 128;
`[768×3072]` (WHT epilogue) 21.9 → 111; `[512×3072]` 20.2 → 80; one K06 call (3 kernels, 14.6 MB)
132.5 µs → 110; the head 2,210 µs → 211. Large matrices are near the DRAM bound of 233 GB/s; small ones
are dominated by the fixed cost of a launch (§5.2).

**Where the gate is.** A K = 0 step streams 2,959.5 MB of weights through K03, K06 and K13: 12.7 ms at
233 GB/s, against 18.0 ms measured. The other families take 5.0 ms in the profile (about 4.4 ms without
the profiler's syncs), of which only the router's 88 MB of gates is streaming. So even with every
weight at the DRAM bound a step would take about 17 ms, 58 tok/s, and the gate is 16.7 ms: G-D0 needs
the remaining bandwidth and a smaller fixed part as well (fewer launches, fused norms, a K12 that does
not grow with context). §7 lists the pieces.

**Prefill** (cold, raw prompt of documentation text):

| Prompt | TTFT | tok/s | Gate |
|---:|---:|---:|---:|
| 38 tokens | 0.127 s | — | — |
| 5,961 tokens | 11.02 s | 541 | 1.703 s |
| 8,138 tokens | 15.61 s | 521 | 2.325 s |

Kernel trace of the 5,961-token pass (`SPARKPLUG_KERNEL_TRACE=1`): K04 3.46 s (708 launches), K12 3.31 s
(8 launches of 0.41 s), K07 2.50 s (W2 1.45 s, W1 1.05 s), K10 1.09 s (scan 0.93 s), K11 top-k scan
0.41 s, K02 0.10 s. No prefill tuning was done in this pass; the kernels are correct, not fast.

## 4. Parity

**The shadow backend** (`sparkplug-cuda/src/shadow.rs`, `--backend shadow`) runs every launch twice, on
CUDA and on the reference backend, over the same memory: the artifact is registered (`--residency
registered`) and every memory class is allocated host-visible, so both sides read identical inputs.
Before a launch it snapshots the ranges the call writes, runs the device, saves the device's output,
restores the snapshot, runs the reference, compares, and leaves the device's bytes in place so that the
generation continues on the device path. `bench --suite parity` prints one line per (family, output).

Judges (`shadow::Check`): `Exact` (bytes); `Bf16 { rel, cos, ulp }`, `F16`, `F32` (L2 relative error and
cosine against the reference); `Stored { pre, ulp }` (below); `Opaque` for scratch with a
backend-specific layout. Selected sets and ids are compared exactly unless the reference's own margin is
below 1e-4, which is counted as a tie; no tie occurred in any run.

**Stored BF16 outputs.** §6.1 states several tolerances before the BF16 store (K02: "rel ≤ 1e-5 before the
BF16 store, stored ≤ 1 ulp"). The first real-artifact run failed 87 comparisons on exactly these outputs:
K02 `out_a`/`out_b` with a stored L2 rel of 1.2e-5…1.6e-4 and at most one BF16 step per value, and two
K11 `x_ln` rows at 2.75e-4. The cause is arithmetic, not a kernel: two FP32 values that agree to 1e-7 can
round to neighbouring BF16 numbers, 2⁻⁸ apart in relative terms, and one such flip in a 3,072-value row
is a stored rel between 1e-5 and 1e-3. `Check::Stored` therefore judges what the pre-store bound implies
for stored values: the part of each difference that one BF16 step cannot explain must stay within `pre`
as an L2 norm relative to the reference; at most `max(3, 1000 · pre · n)` values may differ at all; with
`ulp > 0` no value may be further than `ulp` steps. It is used for K02 (`pre` 1e-5, 1 step), K09/K10
`out` and K11 `x_ln` (1e-5), K12 `out` (1e-4). K03/K04 outputs keep the plain `rel ≤ 2e-3, cos ≥ 0.99999`.
This is a reading of §6.1, recorded here and in CUDA_KERNELS.md §6.1; no threshold was loosened.

**Real artifact**, prompt "Paris is the capital of" (8 tokens), 6 tokens generated, 127 s, final binary:
**PASS, 0 failed comparisons, no family on the reference only.** Worst values over all launches:

| Family | Output | Compared | Worst |
|---|---|---:|---|
| K01 | streams | 6 | exact |
| K02 | out_a, out_b | 606 | stored rel 3.0e-4, 1 BF16 step |
| K03 | y | 1,040 | rel 3.3e-4 |
| K04 | y | 208 | rel 1.8e-4 |
| K05 | ids, ctl | 308 | exact |
| K05 | logits, weights, groups | 504 | rel 7.4e-7 |
| K06 | h, y, out | 420 | rel 1.1e-4, 8.2e-5, 6.2e-4 |
| K07 | h, y, out | 84 | rel 3.4e-5, 2.4e-5, 2.7e-4 |
| K09 | state, conv window, out | 480 | rel 1.2e-6, exact, stored 3.3e-4 |
| K10 | state, conv window, out | 96 | rel 3.1e-7, exact, stored 1.3e-4 |
| K11 | head weights, index keys, KV rows, selection | 192 | exact |
| K11 | x_ln | 48 | stored rel 1.1e-4, 1 step |
| K12 | out | 48 | stored rel 1.4e-4 |
| K13 | logits | 6 | rel 1.9e-7 |
| K14 | sampled, ctl | 12 | exact |

K08 (MXFP4 experts) is covered by the tiny fixture only: the real recipe uses W25.

**Model geometry, synthetic tensors**: `tests/linear.rs` FP32 rel 1.1e-7…1.7e-7 at all five INT4 shapes
(the bound is 2e-3); `tests/dsa.rs` KV rows, keys, head weights and selection exact, attention rel 6.2e-5
over 7 rows; `tests/gdp.rs` prefill within tolerance, the state after 256 free-running steps within 1e-4.

**Generated text.** `sparkplug run` on the real artifact produces coherent English and French (the
model reasons at length before it answers); greedy output is reproducible from run to run.

**Not done:** P-10 (teacher-forced logits against baseline dumps), so nothing here proves that the
program in `HybridArch` equals the baseline model; the assumption of M0_NOTES §3.4 about the routing
inputs of a latent MoE block is still an assumption. Coherent text is weak evidence, not parity.

## 5. Findings

### 5.1 ptxas uniform LEA

ptxas 13.0.88 for `sm_121a` miscompiles one address pattern. When a pointer and a 32-bit count are both
kernel parameters (uniform across the grid) and the kernel computes `pointer + count · 4`, the SASS holds
the sum in a uniform register as a single 32-bit `ULEA` with a zero high word; the address is truncated
to 4 GiB and the load faults. It was found in the first expert kernel, where the `Groups` record's
arrays were located by `base + rows · top_k · 4` (compute-sanitizer for the fault, `cuobjdump -sass` for
the instruction). Workaround: the launcher resolves such pointers on the host and passes them as
parameters (`SpkGroupsView`, `kernels/common.cuh`). Tripwire: `build.rs` disassembles every kernel object
and fails the build when a 32-bit uniform `ULEA` result is used as a 64-bit address
(`sass_uniform_lea_hazards`); the correct 64-bit form, `ULEA URn` completed by `ULEA.HI.X URn+1`, is
recognised and allowed (it appears in `k_gdp_scan`).

### 5.2 What a warp can stream

Measured with standalone prototypes on device memory; these rules explain every bandwidth figure in §3.

1. **The memory system charges per request, not per byte.** Only full 128-byte loads that a warp issues
   as one coalesced instruction stream at the DRAM bound (codes only: 232.6 GB/s). A load that uses 32
   bytes of a line costs like the whole line: reading INT4 codes plus per-group scales (32 B) and zero
   points (8 B) with partial loads gave 212–216 GB/s; reading the scales as one full line per 4 groups
   and the zero points as one line per 16 groups gave 230–231 GB/s.
2. **A warp is served about one line per 190 ns** (0.6–0.74 GB/s per warp), whatever the load width
   (128-bit loads cover four lines and take four times as long) and whatever the code does to hide it:
   register-level software pipelining, touch-prefetching ahead, and wide loads bounced through shared
   memory all gained nothing. Dead ends, recorded so they are not retried.
3. **Bandwidth is therefore a count of streaming warps.** 192 warps gave 107–142 GB/s on 8, 24 or 48
   SMs alike; reaching 233 GB/s takes about 1,500–2,300 warps (the device holds 2,304: 48 SMs × 1,536
   threads). A small matrix has to be split by columns as well as rows to occupy them.
4. **A launch has a fixed cost.** An empty kernel costs 2.0 µs when launches are queued back to back
   and 4.9 µs with a sync each; a 96-block kernel that returns at once costs the same; the prologue of
   `k_linear_u4` (activation staging) adds 4–9 µs. A 7 MB matrix needs 31 µs at the DRAM bound and
   takes 45 µs: the difference is this fixed part, and an eager decode step is 396 launcher calls
   and 529 kernel launches.

### 5.3 INT4 through the 4-bit integer tensor core

The FP16 tensor-core path decodes INT4 nibbles to FP16 through a lookup and was compute-bound at about
190 GB/s. `mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32` exists on `sm_121a` and takes the stored tile
word as its A operand unchanged: with nibbles 0, 1, 4, 5 of a word belonging to row `g` and 2, 3, 6, 7 to
row `g + 8`, A is `{w0, w0 >> 8, w1, w1 >> 8}` and B is zero in the slots A does not own. The
activations become integers: each BF16 value is scaled to a 30-bit fixed-point number against the row's
largest exponent and split into eight balanced base-16 digits (`s4`), one digit per B column. Zero
points fold exactly, `Σ code·x − zp · Σ x`, with `Σ x` from one more MMA against ones in the prologue.
Per group the integer result is exact; the group scale and the sum over groups are FP32 with fused
multiply-add; a non-finite activation poisons the row with NaN as the reference does. Loads follow §5.2:
whole code lines, one scale line per 4 groups, one zero-point line per 16 groups, the next group's words
issued before the current group is consumed, and the matrix split over up to 2,304 warps.

Measured against the FP16 path: `[18432×3072]` 188.4 → 162.0 µs, the head 2,453 → 2,210 µs; error against
a double-precision reference 3.4e-8…4.1e-8. Limits (`u4_applies`): one row (decode), `K/32` a multiple
of 16, activations staged in shared memory (so not `[3072×12288]`), not the WHT64 epilogue. Everything
else stays on `k_linear_decode<FMT>`.

### 5.4 The K11 indexer projection has a defined summation order

The append computes `idx_dim + idx_heads` dot products of 3,072 terms against a RAW_BF16 matrix. With
one thread per output walking a 6 KB row, the loads were partial lines from 132 threads and the kernel
took 247 µs per mixer. The order of that sum is now defined, in the reference and on the device, as
`dot_lanes64` (`sparkplug-core/src/reference/common.rs`): 64 strided partial sums (sum `j` adds elements
`j, j + 64, …` in order), sums `2l` and `2l + 1` added, then the 32 values reduced pairwise at strides
16, 8, 4, 2, 1. One warp per output reproduces it bit for bit with one full-line load per 64 elements
(`k_dsa_dots`): 26 µs for the dots and 15 µs for the append. **This changes the oracle**: the reference
backend's K11 now sums in this order (`Matrix::matvec_lanes64`), which is why index keys stay bit-exact
between the backends. It requires `d_model` to be a multiple of 64.

### 5.5 Zeroing a cold slot on the device

TTFT for the same prompt was 0.13 s or 0.33–0.35 s at random. `strace` showed the engine thread holding
a 28.4 MB anonymous mapping for 11 ms or 196 ms: a cold `acquire` zeroed the slot's recurrent state by
writing a freshly allocated host buffer of zeros to the device, and the time depended on how those
pages faulted. The pool now keeps one zeroed block (scratch class, never written) and copies it device
to device (`HostStatePool::zero`, `sparkplug-core/src/state.rs`). TTFT is 0.115–0.119 s in 10 of 10 runs.

### 5.6 Other device facts

Launch-to-first-result after the device has been idle for up to 2 s costs at most 0.14 ms: there is no
wake-up penalty to design around. `cudaMalloc` is not parallel and costs about 1.0–1.2 s for 32 GiB; it
is the largest part of the cold start ([M0_NOTES.md](M0_NOTES.md) §4.2).

## 6. Deviations and decisions

1. **File and kernel counts.** CUDA_KERNELS.md plans 14 `.cu` files and 30 `__global__` kernels; there
   are 10 files (K03/K04, K06–K08, K09/K10 and K11/K12 share one each, plus `stream.cu`) and 21
   kernels, several of them templates. The launcher count is 14 as specified.
2. **ABI** (version still 1; every size, offset and constant asserted at build time and compared at run
   time): a 16th runtime function, `spk_rt_stream_read`; `SpkGdpDecodeArgs.records` (f32 scratch,
   67,968 B per row at model geometry) and `SpkDsaIndexArgs.{scores, scores_stride,
   scores_rows}`; named constants `SPK_FMT_*` and `SPK_CTL_*`; `SpkDeviceInfo.reserved[0..5]` carry
   registers/SM, shared memory/SM, shared memory/block, threads/SM and L2 bytes.
3. **Memory classes.** STATE, SCRATCH and CONTROL are `cudaMalloc` memory, not host-readable: launchers
   cannot read the step control block, the slot record or bitmaps, and everything data-dependent is
   decided on the device. STAGING is pinned. `CudaBackend::new_host_visible()` maps every class to
   pinned memory for the shadow harness only.
4. **P-11.** SPEC §8 words it as "GDP state and KV rows bit-identical between one prefill pass and
   repeated decode steps". What holds: K10 is bit-identical to repeated K09 given bit-equal inputs (same
   kernels; `tests/gdp.rs`), K11 appends through one kernel in both modes, and a prefilled prefix
   continues with the same tokens as decode (`tests/e2e.rs`). What does not hold: whole-model bit
   identity, because the activations that reach the mixers come from K03 in decode (integer tensor
   core) and K04 in prefill (FP16 tensor core), which agree to 3e-4, not bit for bit. Making them
   identical means one arithmetic for both paths, a constraint on the prefill kernel that is still to be
   written for speed. **Decision needed** before G-N1 is declared: accept the kernel-level reading, or
   require identical arithmetic.
5. **The oracle changed once**: the K11 indexer projection order (§5.4). Nothing else in
   `sparkplug-core::reference` changed semantics.
6. **Residency.** `auto` selects `device` on CUDA ([ADR-002](ADRs/ADR-002-gb10-unified-memory-mmap-format.md),
   M0 update); a `hybrid` tier exists. On the reference backend a device tier is refused (exit 4).
7. **Eager only.** No CUDA graphs yet; `begin_graph`/`end_graph` work (smoke test) but the engine does
   not use them. Stochastic sampling runs on the host from the full logits (`in_graph_stochastic =
   false`); K14 on the device is greedy and reports NUMERIC_FAULT if asked for more.
8. **K13** implements the full head only; `SPK_HEAD_SCREEN` and `SPK_HEAD_RESCORE` return
   `SPK_E_UNSUPPORTED` (M2), so `--no-head-screen` is effectively always on.
9. **Device-side requirements beyond the reference**: a logits buffer for the router; the `h` and `y`
   scratch for experts; `records` for K09/K10; the scores scratch for K11 (top-k and append). Limits:
   ≤ 1,024 experts and top-k ≤ 32 (K05, K06); GDP key dimension a multiple of 16; DSA `head_dim` ≤ 256 and `idx_dim + idx_heads` ≤ 256; `wk_wp` in RAW_BF16;
   `d_model` a multiple of 64 (K11) and at most 256 × `kMaxCols` (K02); K01 window ids and K14 at most 8
   rows; INT4/MXFP8 matrices with N a multiple of 16 and K of 32. A geometry outside these returns
   `SPK_E_UNSUPPORTED` or `SPK_E_INVALID` with a message; none is silently mishandled.
10. **Errors the device cannot report.** The reference rejects a route outside the window, a ring
    entry out of range, or a checkpoint without a buffer; on the device these depend on control memory
    the launcher cannot read, so the kernels skip the offending item instead. The engine never
    produces them; the negative tests of K09 exist for the reference only.
11. **Debugging aids.** `SPARKPLUG_KERNEL_TRACE=1` makes the shim sync after every launch and print time
    per kernel name at exit (host gaps are charged to the next kernel, so the first kernel of a request
    absorbs the load). `bench --suite kernels` profiles by family and by weight matrix through
    `CudaBackend::profile()`.
12. **Removed**: the shim's lookup tables (`SpkTables`: INT4 pair and E4M3 tables); every kernel now
    decodes in registers.
13. **`tests/cli.rs`** asserts `cuda=on` in a CUDA build and keeps the "cannot run here" exit codes for
    builds without it.
14. **CV-4** stayed partial; see [M0_NOTES.md](M0_NOTES.md) §4.3.

## 7. What is owed, in order

Estimates are from the profile of §3 and the rules of §5.2; none is a promise.

1. **K06/K07 experts** (3.7 ms/step, 110 GB/s; gate 200). The kernel reads two-bit codes row-major with
   every lane on a different row and per-(row, group) scales: partial lines throughout. A design that
   fits §5.2: a warp loads whole code lines, each lane keeps its own word, and `mma.m16n8k16` runs with
   the eight B columns indexing the line's eight 64-column groups instead of routes, so that the
   diagonal of the result is the group sums and no data moves between lanes; scales come as whole
   lines (one line per W2 row). Expected: about 90 µs per call instead of 132, 1.2 ms per step.
2. **K12 decode** (1.35 ms/step at 300 positions, about 9 ms at 2,048). Position-major blocks that read
   KV rows as whole lines, per-block maxima and partial sums combined in a fixed order (no floating
   atomics, so results stay deterministic). Needs scratch fields in `SpkSmqaArgs`. This is the fix for
   the 38.9 and 29.9 tok/s rows of §3.
3. **Fixed cost per step**: 529 kernel launches. Merge `k_gdp_prep` and `k_gdp_scan`, `k_router_gate` and
   `k_router_select`, fuse K02 into its neighbours, shorten `k_head_post` (100 µs); then CUDA graphs
   (M2's item, but the launch overhead is already visible here).
4. **Small and MXFP8 matrices in K03** (`[3072×1536]` 107 GB/s, `[512×3072]` 80, `[768×3072]` 111): scale
   reads as whole lines on the FP16 path, and launch plans that fit the fixed cost of §5.2.4.
5. **P-10 and the P-11 decision** (§6.4): baseline dumps, calibrated thresholds, `N₀` (G-N2).
6. **Prefill** (G-P1, G-P2): K04 and K07 as real GEMMs (dequantise a tile once, then FP16 tensor core at
   full occupancy), K12 prefill on tensor cores, K10's scan. A factor of 6.5 is missing.
7. K09 negative tests on the device, NVTX ranges, device-side stochastic sampling, the Q2 screen (M2).

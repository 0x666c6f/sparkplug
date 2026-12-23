# M1 implementation notes

Status of Milestone M1 ([ROADMAP.md](ROADMAP.md) §4: exact c1 decode, K = 0, eager, with kernel parity) as
implemented and measured on Spark A (DGX Spark, GB10, `sm_121a`, CUDA 13.0.88, 48 SMs, 121 GiB unified
memory, the GPU dedicated to sparkplug) on 2026-12-21. Same conventions as [M0_NOTES.md](M0_NOTES.md):
every number below was measured on that machine with the code of this commit unless it says otherwise,
and every deviation names the code that carries it.

**M1 is not finished.** All 14 kernel families run on the GPU and meet their kernel tolerances against
the reference backend, on the tiny fixture and on the real 31.8 GB artifact, and the real model generates
text end to end. Exact decode runs at 60.9 tok/s against a gate of 60, and cold prefill meets both TTFT
gates, with 5–11 ms to spare. Still open: model parity against baseline dumps (P-10, G-N2), and the
bandwidth clause of G-D0, which K03 and K06 do not meet in the profile.

## 1. Gates

| Gate | Requirement | Measured | Verdict |
|---|---|---|---|
| G-N1 | KP-01…KP-14 at the tolerances of [CUDA_KERNELS.md](CUDA_KERNELS.md) §6.1; P-11 | 0 failed comparisons on the tiny fixture (W25 and MXFP4 variants, chunked prefill) and on the real artifact (§4); P-11 holds per kernel and per token, which is the accepted reading (§6.4) | **pass** |
| G-N2 | P-10 against baseline dumps at calibrated thresholds | not run: no baseline dumps exist yet | **owed** |
| G-D0 | exact decode ≥ 60 tok/s at c1; K03, K06, K13 ≥ 200 GB/s | 60.9 tok/s warm mean (256 tokens after a 38-token prompt; 60.7–60.9 at 512 and 2,048); in the profile K03 189 GB/s, K06 149 GB/s, K13 224 GB/s | **pass** on tok/s; the bandwidth clause is **not met** for K03 and K06 |
| G-P1 | cold prefill, 5,960 tokens: TTFT ≤ 1.703 s | 1.692–1.698 s (5,961 tokens, 4 runs, 3,520 tok/s) | **pass** |
| G-P2 | cold prefill, 8,139 tokens: TTFT ≤ 2.325 s | 2.314–2.319 s (8,138 tokens, 4 runs, 3,515 tok/s) | **pass** |

ROADMAP §9 makes the tok/s condition of G-D0 the stop sign for M2; it passes. The bandwidth clause is
measured with a sync after every launch (§3), which charges each launch its fixed cost; whether it binds
as written is for the M1 exit review. §7 is the ordered list of what is left.

## 2. What exists

`crates/sparkplug-cuda` now builds a kernel library with `--features cuda` (`build.rs`: nvcc
`-arch=sm_121a`, one object per file, a SASS lint, static library; `SPARKPLUG_CUDA_CHECK_ONLY=1` still
type-checks without nvcc).

| Family | File | Device kernels | Design in one line |
|---|---|---|---|
| runtime | `shim/rt.cpp` | — | probe, create/destroy, register/unregister, alloc/free by memory class, copy, advise, graph capture/launch, sync, last error |
| probe | `kernels/stream.cu` | `k_stream_read` | streaming read with checksum, optional copy: the residency probe and the loader's bulk copy |
| K01 | `k01_embed.cu` | `k_embed_gather` | one block per row |
| K02 | `k02_resid_norm.cu` | `k_resid_norm` | residual write and up to two RMSNorm reads in one launch; a thread owns whole words, so a warp reads and writes whole lines |
| K03 | `k03_linear.cu` | `k_linear_u4`, `k_linear_decode<FMT>`, `k_linear_decode_bf16` | single-row INT4 through the 4-bit integer tensor core (§5.3); MXFP8, wide-K INT4 and M > 1 through FP16 `mma.m16n8k16` |
| K04 | `k03_linear.cu` | `k_linear_gemm<FMT>` | blocked GEMM on the BF16 tensor core: a block owns 24 tiles × 96 activation rows, stages a 256-column window of activations as B fragments, builds exact A fragments through a table (INT4, MXFP8) or takes them as stored (BF16); the WHT64 epilogue as butterfly stages across a warp. Since #121 16 tiles × 144 rows, and INT4 without a table ([CUDA_KERNELS.md](CUDA_KERNELS.md) K04) |
| K05 | `k05_router.cu` | `k_router_gate`, `k_router_select`, `k_router_fill` | gate logits, exact top-k with pruning and softmax, `Groups` record |
| K06–K08 | `k06_experts.cu` | `k_expert<FMT, STAGE, NB>`, `k_expert_line<STAGE>`, `k_expert_gemm<STAGE, TPW, KW, NBUF>`, `k_expert_reduce` | persistent blocks pull (expert, route chunk, rows) items; W1, W2, then slot reduction with the latent norm. W25 with one token reads whole code lines and takes the group sums from the diagonal of the tensor core's result (§5.2.6); a W25 window is a blocked GEMM per expert, staged by `cp.async` (W1 one tile per warp × 96 routes, W2 two tiles per warp × 48 routes so that an item covers all 768 rows and reads a route's `h` once) |
| K09, K10 | `k09_gdp.cu` (since 411c82a `k10_prefill.cu`, with the decode step in `k09_decode.cu`) | `k_gdp_prep`, `k_gdp_scan`; a window: `k_gdp_gates`, `k_gdp_prep_rows`, `k_gdp_scan_rows<TPR>`, `k_gdp_norm`; since #121 `k_gdp_prep_scan` for the middle two | decode: eight warps per (head, token, role) in prep, a strided state mapping in the scan (§5.2.7). A window: the gates as one launch over (8 tokens × 8 gates) blocks, prep one warp per item, the scan as four row parts per head reading records through an 8-stage `cp.async` ring, the gated norm as its own launch. Every operation runs in decode's order, so K10 equals repeated K09 bit for bit (`tests/gdp.rs`, 70 rows) |
| K11 | `k11_dsa.cu` | `k_dsa_dots`, `k_dsa_dots_rows`, `k_dsa_append`, `k_dsa_scan<R>`, `k_dsa_select` | append: E4M3 KV row and indexer key (a window's projection four rows per block, each dot in `k_dsa_dots`'s order); top-k: scores from key records copied line by line into shared memory, four query rows per copy in a window, in groups of 256 rows, then an exact four-pass radix select |
| K12 | `k11_dsa.cu` | `k_smqa_tc`, `k_smqa`, `k_smqa_merge` | position-major: a block copies 32 selected KV rows into shared memory as whole lines and scores them for all heads; a running softmax per block, merged in block order when a row is split over blocks (§5.2.5). `k_smqa_tc` (head_dim a multiple of 32, the model's case) computes QKᵀ and PV on the BF16 tensor core, P as a BF16 high and low part; `k_smqa` is the scalar kernel for other head sizes |
| K13 | `k13_head.cu` | K03's kernels, `k_head_post` | full INT4 head through `k_linear_u4`, then the finiteness check on many blocks and the argmax on request; the Q2 screen is M2 |
| K14 | `k14_sample.cu` | `k_sample_verify` | greedy sample, verify, commit bookkeeping; integer logic |

Every launch goes through `spk_launch` (`kernels/common.cuh`): `cudaLaunchKernelEx` with programmatic
stream serialization. A kernel begins with `griddepcontrol.wait` and then releases the next launch, so
the next grid's launch and prologue overlap this one's tail; decode kernels whose weights do not depend
on the previous launch build their tables and request their weight lines into L2 before the wait.
`SPARKPLUG_NO_PDL=1` launches without the attribute. Since aff17de some launches never have it, among them
the expert stages over several rows (`spk_launch_alone`, [M2_NOTES.md](M2_NOTES.md) §7).

Host side: `CudaBackend` (`src/lib.rs`, `src/device.rs`), the `shadow` parity backend (`src/shadow.rs`),
`HybridArch` scratch planning for the device (`sparkplug-models/src/hybrid.rs`), residency tiers and the
loader (`sparkplug-format/src/reader.rs`), and the CLI: `--backend auto|reference|cuda|shadow`,
`--residency auto|hybrid|registered|pageable|pinned|device`, `bench --suite decode|kernels|parity|residency`.

Tests on the GPU (`cargo test --release -p sparkplug-cuda --features cuda`: 21 device tests and the 2
ABI layout tests; one more, ignored by default, times a K06 call in isolation):

| File | What it checks |
|---|---|
| `tests/smoke.rs` | probe, memory classes round trip, zeroed scratch and control memory, an empty graph, the streaming probe |
| `tests/parity.rs` | every launch of a tiny generation against the reference, W25 and MXFP4 experts; chunked prefill |
| `tests/gdp.rs` | K10 at model geometry; state drift over 256 free-running steps; K10 ≡ repeated K09, bit for bit |
| `tests/dsa.rs` | K11 and K12 at model geometry: KV rows, keys, head weights, selection exact; attention within tolerance with one block per row and with rows split over blocks. K12 on the shadow backend with selections the top-k never produces (holes, any order, partial chunks, a single position) at four geometries |
| `tests/linear.rs` | `k_linear_u4` at the five INT4 shapes of the model, each epilogue it supports, commit rows, exponent-range edges, NaN/Inf. K13: one non-finite logit anywhere in a 40,960-row head raises NUMERIC_FAULT, a clean head does not, the argmax equals the reference's |
| `tests/experts.rs` | K06 at model geometry on the shadow backend: one token through the line kernel (7 routes with an expert routed twice and three pruned slots; 10 routes; 1 route), and the same records off a line boundary through the general kernel |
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
| 256 (5 warm passes) | 60.9 | 16.37 ms | 16.7–16.8 ms | 17.0–17.3 ms |
| 512 (2 warm passes) | 60.7, 60.8 | 16.43 ms | 16.7–16.8 ms | 17.1–17.2 ms |
| 2,048 (2 warm passes) | 60.6, 60.6 | 16.47 ms | 16.8 ms | 17.1 ms |
| 48, after a 5,961-token prompt | 58.2 | 17.05 ms | — | 18.60 ms |
| 48, after an 8,138-token prompt | 57.9 | 17.10 ms | — | 19.39 ms |

The two long-prompt rows are `sparkplug run --raw --temperature 0 --prompt-file … --max-tokens 48
--stats`. `run` samples with its default temperature on the host from the full logits (§6.7): that adds
about 17 ms to every step (33 ms ITL at any context) and to the TTFT. Decode slows by 0.7 ms per step at
6,000–8,000 positions. TTFT for the 38-token bench prompt is 68–70 ms.

Progression, same bench: 40.8 tok/s with the first complete kernel set, 43.2 after `k_linear_u4`,
45.7–46.5 after the K11 append rework, 48.1 after the K12 rework, 50.1 after the expert line kernel
(§5.2.6), 51.9 after the K02 and GDP reworks (§5.2.7), 52.1 with the head's check on many blocks; 55.3
after `k_linear_u4` staged per 32-column group, 58.6 with programmatic dependent launch (§2), 58.9 with
weight prefetches before the wait, 59.5 with the router's select ranking every key at once, 59.9 with
`k_dsa_dots` keeping eight lines in flight, 60.8 with `k_linear_decode` issuing four groups' loads
before converting any.

**Decode by family** (`bench --suite kernels`, one sync per launcher call, 255 steps, 18.51 ms/step in
kernels against 16.4 ms unprofiled; a step is 396 launcher calls):

| Family | Calls/step (kernels per call) | ms/step | Weight MB/step | GB/s |
|---|---:|---:|---:|---:|
| K03 trunk linears | 208 (1) | 11.05 | 2,086.6 | 188.9 |
| K06 routed experts | 28 (3) | 2.73 | 407.2 | 149.0 |
| K13 head | 1 (2) | 2.08 | 465.6 | 224.0 |
| K05 router | 28 (2) | 0.98 | (88 MB of gates, not counted) | — |
| K02 norms | 73 (1) | 0.64 | — | — |
| K09 GDP | 32 (2) | 0.60 | — | — |
| K11 append, top-k | 16 (2) | 0.23 | — | — |
| K12 attention | 8 (2) | 0.14 | — | — |
| K14, K01 | 2 (1) | 0.06 | — | — |

By weight matrix (calls per step × µs per call → GB/s): INT4 `[18432×3072]` 32 × 153.5 → 213;
`[12288×3072]` 4 × 104.9 → 208; `[4096×3072]` 28 × 40.1 → 181; `[3072×4096]` 28 × 39.3 → 185;
`[3072×1536]` 32 × 18.8 → 145; `[3072×12288]` (FP16 path) 4 × 130.4 → 167; MXFP8 `[4608×3072]`
8 × 71.3 → 205; `[3072×4096]` 8 × 68.2 → 190; `[3072×768]` 28 × 18.1 → 135; `[768×3072]` (WHT epilogue)
28 × 21.2 → 115; `[512×3072]` 8 × 19.1 → 85; one K06 call (3 kernels, 14.5 MB) 28 × 97.6 → 149; the
head 2,078 µs → 224. Large matrices are near the DRAM bound of 233 GB/s; small ones are dominated by
the fixed cost of a launch (§5.2), which the profile's syncs charge in full and PDL hides in part.

Per kernel, with a sync after every launch (`SPARKPLUG_KERNEL_TRACE=1`, µs per launch): `k_linear_u4`
81.9 (124 per step), `k_linear_decode` 34.7 (83), expert W1 51.6 and W2 44.7 and the reduction 11.9 (28
each), router gate 21.6 and select 18.7 (28 each), K02 8.9 (73), GDP scan 13.0 and prep 10.9 (32 each),
`k_dsa_dots` 12.0, append 15.5, K12 13.3 and its merge 8.4 (8 each), K14 50.9, `k_head_post` 10.4.

**Where the gate is.** A K = 0 step streams 2,958.8 MB of weights through K03, K06 and K13: 12.7 ms at
233 GB/s, against 15.9 ms in the profile. An unprofiled step is 16.4 ms and the gate is 16.7 ms. The
bandwidth clause would need K03 and K06 within about 2.5 ms of the bound; §7 lists the pieces.

**Prefill** (cold, raw prompt of documentation text, `sparkplug run --raw --prompt-file …
--max-tokens 1 --stats`, residency `auto`):

| Prompt | TTFT | tok/s | Gate |
|---:|---:|---:|---:|
| 38 tokens | 0.068 s | — | — |
| 5,961 tokens | 1.692–1.698 s (4 runs) | 3,520 | 1.703 s |
| 8,138 tokens | 2.314–2.319 s (4 runs) | 3,515 | 2.325 s |

The TTFT includes the first token, sampled on the host at `run`'s default temperature (decode, above);
with `--temperature 0` the same prompts take 1.675 s and 2.299 s.

Kernel trace of the 5,961-token pass (`SPARKPLUG_KERNEL_TRACE=1`, ms): K04 623 (236 launches), expert
W1 220 and W2 198, K10 scan 195, K02 95, K12 94, K10 prep 88, K11 top-k scan 48, K10 gates 28, expert
reduction 24, `k_dsa_dots_rows` 12, K10 norm 10, K11 select 6.4. TTFT on the way, at 5,961 tokens:
7.91 s at the start of the prefill work; 5.0 s with K04 as a blocked GEMM; 3.0 s with K07 as one;
2.46 s with K10's scan in row blocks; 2.15 s with K12 on the tensor core (426 → 94 ms); 1.92 s with the
K11 scan taking four query rows per copy (301 → 66 ms); 1.84 s with the scan in four row parts and a
`cp.async` ring; 1.805 s with the gates as their own launch; 1.750 s with prep one warp per item;
1.730 s with the expert stages through `cp.async` and W2 over every row at once; 1.71 s with score
groups of 256 rows; 1.70 s with the K11 scan's sums in registers (§5.7); 1.695 s with the indexer
projection four rows per block. At 8,138 tokens: 11.03 s → 3.54 s (with the K10 row blocks) → 2.390 s
→ 2.314–2.319 s.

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

**Real artifact**, prompt "Paris is the capital of" (8 tokens), 6 tokens generated, 129 s, final binary:
**PASS, 0 failed comparisons, no family on the reference only.** Worst values over all launches:

| Family | Output | Compared | Worst |
|---|---|---:|---|
| K01 | streams | 6 | exact |
| K02 | streams | 432 | exact |
| K02 | out_a, out_b | 606 | stored rel 3.0e-4, 1 BF16 step |
| K03 | y | 1,040 | rel 2.9e-4 |
| K04 | y | 208 | rel 1.6e-4 |
| K05 | ids, ctl | 308 | exact |
| K05 | logits, weights, groups | 504 | rel 7.2e-7 |
| K06 | h, y, out | 420 | rel 4.8e-5, 6.2e-5, 6.4e-4 |
| K07 | h, y, out | 84 | rel 4.7e-5, 4.5e-5, 2.9e-4 |
| K09 | state, conv window, out | 480 | rel 7.4e-7, exact, stored 1.1e-4 |
| K10 | state, conv window, out | 96 | rel 4.7e-7, exact, stored 6.1e-5 |
| K11 | head weights, index keys, KV rows, selection | 192 | exact |
| K11 | x_ln | 48 | stored rel 1.4e-4 |
| K12 | out | 48 | stored rel 2.2e-4 |
| K13 | logits | 6 | rel 1.8e-7 |
| K14 | sampled, ctl | 12 | exact |

**After the performance pass** (`bench --suite parity --residency registered --max-tokens 3`, a prompt
that renders to 35 tokens, so every window kernel above runs except the K11 scan, which a window of
fewer than 2,048 positions does not need; `tests/dsa.rs` holds the scan exact at 2,304 rows): **PASS, 0
failed comparisons, no family on the reference only.** Worst rel: K02 3.8e-4 (stored), K03 5.4e-4, K04
1.5e-4, K06 `h`/`y`/`out` 8.3e-5/1.0e-4/8.6e-4, K07 2.7e-5/2.6e-5/2.7e-4, K09 `out` 2.0e-4, K10 `out`
5.4e-5, K11 `x_ln` 1.9e-4, K12 2.4e-4, K13 2.4e-7; K09/K10 state 7.8e-7; K11 keys, KV rows, head weights
and selection, K05 ids, K14 exact.

K08 (MXFP4 experts) is covered by the tiny fixture only: the real recipe uses W25.

**Model geometry, synthetic tensors**: `tests/linear.rs` FP32 rel 1.1e-7…1.7e-7 at all five INT4 shapes
(the bound is 2e-3); `tests/dsa.rs` KV rows, keys, head weights and selection exact, attention rel 7.8e-5
over 7 rows with one block per row and 7.2e-5 with rows split over blocks; `tests/gdp.rs` prefill within
tolerance, the state after 256 free-running steps within 1e-4; `tests/experts.rs` through the line
kernel `h` rel 2.3e-5, `y` 2.4e-5, `out` 1.9e-4 (the bounds are 5e-3), through the general kernel
2.4e-5, 2.5e-5, 3.8e-4.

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
   and 537 kernel launches.
5. **The rules hold outside the weight kernels.** The first K12 ran one block per head with one thread
   per selected position: every lane read a different KV row, word by word, and the 16 head blocks
   read the same rows again. It took 168 µs per mixer at 300 positions and about 1 ms at 2,048. The
   present K12 gives a block 32 selected positions: eight warps copy their KV rows (528 B each, five
   lines) into shared memory with one coalesced load per line, and scores, softmax and value sums for
   all 16 heads are computed from there. A decode row is split over one block per 32 positions and a
   second small kernel merges the blocks' (maximum, sum, partial sums) in block order, so the result
   does not depend on timing. It takes about 28 µs per mixer at 300 positions (per launch, with a
   sync each: 25.6 µs for the blocks, of which 8 µs is loading and 9 µs arithmetic, and 8.7 µs for
   the merge) and about 45 µs once all 2,048 selections are in use. In prefill, where the rows fill
   the device by themselves, K12 uses one block per row and no merge: 3.31 s became 0.43 s at 5,961
   tokens. The same change to the K11 scan — a block's 256 key records are contiguous and are copied
   as 264 whole lines instead of 33 word loads per lane — gained much less, because a scan thread
   already read its own 132-byte record from at most two lines: 55 → 41 µs per launch in decode at
   6,000 positions (no measurable change in ITL), 0.39 → 0.30 s in the 5,961-token prefill, scores
   bit-identical. What costs is many lanes re-reading many lines, not an uncoalesced load as such.
6. **Whole lines are necessary for K06, not sufficient.** The m16 expert kernel (every lane a word of
   a different row per MMA) took 62.0 µs for W1 and 70.3 µs for W2 at one token, for 7.2 MB each. The
   line kernel (`k_expert_line`: one coalesced load per code line, the lane's word as A row q, the
   activations of the same columns as B column q, the group sums on the diagonal of the result) takes
   51.8 and 45.7 µs. Cuts of that kernel in isolation (`tests/experts.rs`, the ignored timing test:
   eight routes over 516 records) say where the rest is. Per launch with a sync each, W1 / W2: the
   whole kernel 49.3 / 44.7 µs; without the tensor-core work and the code decode 39.6 / 38.9 µs, which
   is the launch, 4 µs of prologue and epilogue and 7.1 MB at the DRAM bound; without the weight loads
   as well 14.3 / 11.9 µs. With synthetic codes instead of loads, the decode of 2-bit codes to FP16
   pairs (eight `__byte_perm` chains per line and lane) costs 11 µs over that floor and the four
   HMMAs per line 7 µs, each with the activation loads from shared memory. So the kernel is bound by
   instructions per line (141 in the generated loop, among them 24 `LOP3`, 21 `IMAD`, 21 `MOV`, 8
   `PRMT`, 8 shared-memory loads and 4 `HMMA`), and only part of that hides behind the loads. Blocks that pull two items are the other half of the
   story: the grid is sized to what an SM holds (12 blocks of 128 threads at 42 registers) so that
   nearly every item has its own block. What would close the gap is fewer instructions per line (a
   second line in A rows 8–15 of the same MMA, a table for the decode), worth about 15 µs per call if
   all of it went away.
7. **Fixed-cost kernels obey the same rules.** K02 and both GDP kernels stream nothing, and each spent
   its time on requests. K02 gave every thread 12 single columns: half-line requests in a chain 12
   deep; with u32 words on a 768-thread block it went from 12.7 to 8.9 µs per launch. The GDP scan
   held 16 contiguous state values per thread, so one load instruction of a warp touched 16 lines and
   a warp issued 256 partial-line requests for its 16 lines; with 8 values per thread strided by the
   16 threads of a row it issues 16, and went from 23.8 to 13.1 µs. The GDP prep gave one warp a
   3,072-term dot product (96 half-line pairs, one after the other) and then the role's vectors; with
   eight warps per role, the dot product in eight fixed segments and the vectors in chunks, it went
   from 16.0 to 11.4 µs. The head's finiteness check read 1 MB of logits with 32 warps: 101 µs; on 32
   blocks, 10.7 µs. Together 0.86 ms per step in the profile and 0.77 ms of the unprofiled step
   (19.96 → 19.19 ms). An empty launch with a sync is 4.9 µs, so these four are now within 4–8 µs of
   it.
8. **A second stream buys little on a DRAM-bound sequence.** The shared FFN path of a MoE block does
   not depend on its expert path, so the two could overlap on two streams. A standalone prototype of
   a MoE block's nine launches (43 MB of streaming, two small kernels) took 208 µs per block on one
   stream, 203 µs with the shared matrix on a second stream, 195 µs with the router on a third, and
   214 µs with the fork and join but no overlap: 5.5 µs per fork/join pair, at most 6% gained. Not
   built. The real sequence has more idle bandwidth than the prototype (§3), so the question is open
   until CUDA graphs (M2) express the same dependency for free. (Built in M2: since dbc4368 a step's
   routed experts run on a second stream, [M2_NOTES.md](M2_NOTES.md) §9.)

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

### 5.7 Prefill GEMMs: what moved and what did not

ncu cannot read the counters here (`ERR_NVGPUCTRPERM`), so what follows is from timing cuts.

1. **Register arrays indexed by a run-time bound live in local memory, with no spill reported.** The K11
   scan kept `acc[R][heads]` in registers through its main loop, but the final loop ran
   `for (h = 0; h < ih; h++)` over it; ptxas placed the array on the stack (128 bytes for R = 4) and
   reported "0 bytes spill". Unrolling to `kMaxIdxHeads` with `if (h < ih)` took the scan from 56 to 48
   ms. `ptxas -v`'s *stack frame*, not only its spill count, is the thing to read.
2. **Staging and MMAs of the expert GEMM add up.** W2, cut by cut: the MMAs alone 106–128 ms, staging
   alone 119–141 ms (about the DRAM bound for the weights, `h` and `y`), both 198–211 ms. A `cp.async`
   double buffer of 128-column windows did not overlap them (W1 243 ms, W2 207–211 ms against 228 and
   209), and neither did two 12-warp blocks per SM (W1 255, W2 225: the route pointers spilled at 80
   registers). What helped was less traffic: W2 two tiles per warp over 48 routes, so a route's `h`
   (8 KB) is read once instead of once per tile group (209 → 198 ms), and `cp.async` staging without
   the register round trip (W1 228 → 220 ms). The DRAM floor of both stages is about 240 ms.
3. **Prep is at the DRAM bound.** A window's prep writes 405 MB of records and reads 220 MB of `u` per
   layer in 2.75 ms. Run in chunks whose records fit L2 (measured on prompts of 90 and 186 tokens) it
   would cost 0.36 µs per row instead of 0.47: at most 20 ms, against the launches it adds. What would
   remove the traffic is computing records inside the scan. (That is what `k_gdp_prep_scan` does since
   #121: it takes a bit more than a quarter of the time of the two kernels before it,
   [CUDA_KERNELS.md](CUDA_KERNELS.md) K10.)
4. **Tried and dropped**: K04 with a `cp.async` double buffer of 128-column windows (625 → 677 ms, also
   with three buffers) and with `cp.async` single-buffered staging (626–646 ms); K12 with register
   pipelining (94 → 101 ms); the K11 scan with eight rows over 512 positions on one block per SM (50.6
   ms against 48); score groups of 512 rows (no change against 256); a second L2 prefetch for
   `k_linear_u4` (decode 59.7 against 59.9 tok/s) and the expert weights prefetched before the wait
   (59.2). PDL itself moves prefill by nothing measurable (1.858 s with `SPARKPLUG_NO_PDL=1` against
   1.836 s).

## 6. Deviations and decisions

1. **File and kernel counts.** CUDA_KERNELS.md plans 14 `.cu` files and 30 `__global__` kernels; there
   are 10 files (K03/K04, K06–K08, K09/K10 and K11/K12 share one each, plus `stream.cu`) and 30
   kernels, several of them templates. The launcher count is 14 as specified. (2026-12-23: 21 files, 61
   kernels and 16 launchers, listed in [CUDA_KERNELS.md](CUDA_KERNELS.md) §2.)
2. **ABI** (version still 1; every size, offset and constant asserted at build time and compared at run
   time): a 16th runtime function, `spk_rt_stream_read`; `SpkGdpDecodeArgs.records` (f32 scratch,
   67,968 B per row at model geometry), `SpkDsaIndexArgs.{scores, scores_stride, scores_rows}` and
   `SpkSmqaArgs.{parts, parts_floats}` (f32 scratch for K12's per-block partial sums, sized by
   `backend::smqa_parts_floats`; 4.2 MB at model geometry for 4 rows of 64 blocks; without it K12 runs
   one block per row); named constants `SPK_FMT_*` and `SPK_CTL_*`; `SpkDeviceInfo.reserved[0..5]` carry
   registers/SM, shared memory/SM, shared memory/block, threads/SM and L2 bytes.
3. **Memory classes.** STATE, SCRATCH and CONTROL are `cudaMalloc` memory, not host-readable: launchers
   cannot read the step control block, the slot record or bitmaps, and everything data-dependent is
   decided on the device. STAGING is pinned. `CudaBackend::new_host_visible()` maps every class to
   pinned memory for the shadow harness only.
4. **P-11.** SPEC §9 worded it as "GDP state and KV rows bit-identical between one prefill pass and
   repeated decode steps". What holds: K10 is bit-identical to repeated K09 given bit-equal inputs (its
   own kernels, with decode's operations in decode's order; `tests/gdp.rs` at 70 rows), K11 appends through one kernel in both modes, and a prefilled prefix
   continues with the same tokens as decode (`tests/e2e.rs`). What does not hold: whole-model bit
   identity, because the activations that reach the mixers come from K03 in decode (integer tensor
   core) and K04 in prefill (FP16 tensor core), which agree to 3e-4, not bit for bit. Making them
   identical means one arithmetic for both paths, a constraint on the prefill kernel that is still to be
   written for speed. **Decision (maintainer, 2026-12-21): the kernel-level reading is accepted.** P-11 is
   "K10 ≡ repeated K09 and one K11 append kernel, bit for bit, given bit-equal inputs"; decode and
   prefill linears may use different arithmetic within the K03/K04 tolerance. SPEC §9 carries the
   same wording.
5. **The oracle changed once**: the K11 indexer projection order (§5.4). Nothing else in
   `sparkplug-core::reference` changed semantics.
6. **Residency.** `auto` selects `device` on CUDA ([ADR-002](ADRs/ADR-002-gb10-unified-memory-mmap-format.md),
   M0 update); a `hybrid` tier exists. On the reference backend a device tier is refused (exit 4).
7. **Eager only.** No CUDA graphs yet; `begin_graph`/`end_graph` work (smoke test) but the engine does
   not use them. Stochastic sampling runs on the host from the full logits (`in_graph_stochastic =
   false`); K14 on the device is greedy and reports NUMERIC_FAULT if asked for more. M2 changed both: the
   engine replays captured step graphs (9f6d1cd, [M2_NOTES.md](M2_NOTES.md) §5), and K14 draws on the
   device (5b86c77, §4 there).
8. **K13** implements the full head only; `SPK_HEAD_SCREEN` and `SPK_HEAD_RESCORE` return
   `SPK_E_UNSUPPORTED` (M2), so `--no-head-screen` is effectively always on. Since 0c38706 the screen
   runs on the device ([M2_NOTES.md](M2_NOTES.md) §8).
9. **Device-side requirements beyond the reference**: a logits buffer for the router; the `h` and `y`
   scratch for experts; `records` for K09/K10; the scores scratch for K11 (top-k and append). Limits:
   ≤ 1,024 experts and top-k ≤ 32 (K05, K06); GDP key dimension 8 times a power of two, at most 256,
   with `value_dim × key_dim / 8` ≤ 1,024, an even `d_model` and conv weights on 8-byte boundaries
   (K09, K10); DSA `head_dim` ≤ 256
   and a multiple of 4, at most 16 query heads (K12), `idx_dim + idx_heads` ≤ 256; `wk_wp` in RAW_BF16;
   `d_model` a multiple of 64 (K11), even and at most 8,192 with 4-byte aligned buffers (K02); K01
   window ids and K14 at most 8
   rows; INT4/MXFP8 matrices with N a multiple of 16 and K of 32. A geometry outside these returns
   `SPK_E_UNSUPPORTED` or `SPK_E_INVALID` with a message; none is silently mishandled.
10. **Errors the device cannot report.** The reference rejects a route outside the window, a ring
    entry out of range, or a checkpoint without a buffer; on the device these depend on control memory
    the launcher cannot read, so the kernels skip the offending item instead. The engine never
    produces them; the negative tests of K09 exist for the reference only. (Since 411c82a
    `tests/gdp_factor.rs` has some for the device.)
11. **Debugging aids.** `SPARKPLUG_KERNEL_TRACE=1` makes the shim sync after every launch and print time
    per kernel name at exit (host gaps are charged to the next kernel, so the first kernel of a request
    absorbs the load, and K01 the host's sampling of every step). `SPARKPLUG_NO_PDL=1` launches without
    programmatic dependent launch. `bench --suite kernels` profiles by family and by weight matrix through
    `CudaBackend::profile()`.
12. **Removed**: the shim's lookup tables (`SpkTables`: INT4 pair and E4M3 tables); every kernel now
    decodes in registers.
13. **`tests/cli.rs`** asserts `cuda=on` in a CUDA build and keeps the "cannot run here" exit codes for
    builds without it.
14. **CV-4** stayed partial and is accepted as it is for now (decision of 2026-12-21: INT4 equal except
    in exact-tie cells); see [M0_NOTES.md](M0_NOTES.md) §4.3.

## 7. What is owed, in order

Estimates are from the profile of §3 and the rules of §5.2; none is a promise.

1. **P-10**: baseline dumps, calibrated thresholds, `N₀` (G-N2). The P-11 reading is decided (§6.4).
2. **The bandwidth clause of G-D0**, if it binds as written: K03 at one row (11.05 ms of the profiled
   step, 189 GB/s) and K06 (2.73 ms, 149 GB/s). K03's large matrices are at 205–213 GB/s; the small
   ones (`[3072×1536]` 145, `[3072×768]` 135, `[768×3072]` 115, `[512×3072]` 85) pay the launch, the
   activation staging and the ramp. K06 needs fewer instructions per code line (§5.2.6) and the
   reduction fused into W2. Fewer launches (the router pair, K02 into its neighbours) and CUDA graphs
   (M2) for the rest.
3. **Prefill margin** (5–11 ms on both gates): the GDP records through the scan instead of DRAM
   (§5.7.3, up to the 88 ms of prep), the expert stages overlapped (§5.7.2, 418 ms against a floor of
   about 240), K04 at 35 T MAC/s of the 61 the tensor core gives. Done since #121 but for the
   overlap, and the margin is about 20 % ([M2_NOTES.md](M2_NOTES.md) §1).
4. K09 negative tests on the device, NVTX ranges, device-side stochastic sampling (17 ms per step and
   in the TTFT with `run`'s defaults, §3), the Q2 screen (M2). All but the NVTX ranges are done since
   (§6, items 7, 8 and 10).

Done since the first version of this list: the K12 rework and the K11 scan (§5.2.5); the expert line
kernel (§5.2.6); K02, both GDP kernels and the head's check (§5.2.7); the decode items (PDL, prefetches,
the router's select, `k_dsa_dots`, `k_linear_decode`'s loads: 52.1 → 60.9 tok/s); prefill as GEMMs on
the tensor core with the K10, K11 and K12 window kernels (7.91 → 1.69 s).

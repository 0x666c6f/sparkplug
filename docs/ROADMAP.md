# sparkplug — Roadmap

Four milestones. Each one ends on gates defined in [SPEC.md](SPEC.md) §10 and is verified at the seams
of [SPEC.md](SPEC.md) §6.2 (S1 engine, S2 kernel call, S3 artifact, and the HTTP surface).

Tags as in [SPEC.md](SPEC.md): `[MEASURED: src]`, `[STUDY §n]`, `[TOOL]`, `[ESTIMATE: derivation]`,
`[ASSUMPTION]`, `[UNVERIFIED]`, `[GATE]`.

**Status (2026-12-23, `main` at `359a852`).** The plan below is unchanged; what has been built and measured against it:

| Milestone | State | Gates | Notes |
|---|---|---|---|
| M0 | done | G-F2 pass; G-F1 pass with CV-4 read as "INT4 equal except in exact-tie cells" (accepted for now, decision of 2026-12-21); G-C0 pass by re-plan (device tier, weights load in 1.35–1.45 s) | [M0_NOTES.md](M0_NOTES.md) |
| M1 | in progress | G-N1 pass (P-11 read at kernel level, decision of 2026-12-21); G-N2 owed (no baseline dumps); G-D0 pass on tok/s (72.4 against 60 on 6562d82 on a calm host; 68.0 on e9a437f at a host load of 8–11; 60.9 at M1), its bandwidth clause not met (K03 187.7 GB/s, K06 165.8, K13 221.6 in the profile of 6562d82 on a calm host); G-P1 pass (1.624 s against 1.703 s on 6562d82; 1.692–1.698 s at M1); G-P2 pass (2.235 s against 2.325 s on 6562d82, a 4% margin that a busy host loses: e9a437f took 2.440 s at a load of 20, and 1.792 s for G-P1; 2.314–2.319 s at M1). Since #121 1.35 s and 1.84 s, about 20% under both | [M1_NOTES.md](M1_NOTES.md), [M2_NOTES.md](M2_NOTES.md) §1 |
| M2 | G-Q2 owed | G-X1 pass (32 of 32 prompts identical); **G-D1 pass** (118.2 tok/s incl. TTFT against 110 on the baseline's c1 prompt, decode 118.6, on a calm host; e9a437f made 112.8 at a load of 4–6 and 105.6 on a fully busy host; baseline 92.94); G-D2 pass (112.9 against 79.74) — on 6562d82; G-Q1 pass (290 of 300, exact McNemar p = 1.0 against the baseline's 289, through the server on 0c41466, not repeated since); G-Q2 not run (the baseline's three `spark-real-bench` runs do not exist, §8) | [M2_NOTES.md](M2_NOTES.md) (device), [M2_CPU_NOTES.md](M2_CPU_NOTES.md), [M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md); L1 (02f3a8b) and L3 (411c82a) in the step, routed experts on a second stream (dbc4368, 5150fc1, 7b47199), step programs over up to eight slots (3682102 … d97241c), sixteen since c533a09, windows of up to eight rows (3a718e6), experts read once for several slots (bbb05c4), the memory kept busier in batches (5b6fe71 … 6562d82). L2 needs a second copy of the drafter's experts in the artifact; L4 saves nothing in a replayed graph (M2_NOTES.md §9) |
| M3 | in progress | G-A2 pass (Needle at 32K, 3 of 3, through the server on 6562d82). G-C3 pass (2.50 s, median of 5, recipe `w25-int4-mxfp8`). G-S1 fails in recipe `mxfp4`: no error, no broken invariant and no memory lost in 30 minutes, but 9.9 % more tok/s at the end than at the beginning, where 2 % either way are allowed ([OPS_DEPLOY.md](OPS_DEPLOY.md) §11). No run is recorded of G-A1's `validate.py` checks or of E-10 on the device (G-K1) | the server, its OpenAI contract, the prefix cache and the remaining `bench` suites, built and tested on the reference backend ([M3_SERVER_NOTES.md](M3_SERVER_NOTES.md)). On the device through prod-bench (6562d82, calm host), incl. TTFT on distinct prompts: c1 117.54 tok/s, c4 250.07 and c8 345.65 aggregate; on its bench prompt, the same text in every stream, 113.06, 318.71 and 505.06 ([M2_NOTES.md](M2_NOTES.md) §10) |

M1 work items: 1–13, 15 and 17 are built and pass kernel parity on the real artifact; 14 runs on the
device, the Q2 screen and rescore included (0c38706); 19 has `decode`, `prefill`, `exactness`,
`kernels` and the kernel half of `parity` (plus `residency`); 20 is under way (K = 0 profile on
4e4c3c1: K13 212.1 GB/s, K03 188.8, K06 158.7); 21 is done to the gate with 79 and 90 ms to spare on a calm host; 16, 18
and 22 are not started (a per-kernel trace and profile exist in place of NVTX and `--profile-kernels`); 23
exists as a memory class but token readback goes through `spk_rt_copy`; 24 is done: a step program advances up
to sixteen slots, 32 rows in all and up to eight of one slot, in one pass over the weights (M2 item 3b), and
`tests/batch.rs` holds every kernel to the bits a slot's rows have alone; 25 is done (`serve --otlp-endpoint`).

---

## 1. At a glance

| | Outcome | GPU needed | Exit gates | Effort `[ESTIMATE]` (§7) |
|---|---|---|---|---|
| **M0** | Scaffolding, `.splug` format, converter, reference backend, tiny fixture, default-on telemetry, multi-slot engine, residency spike | only the spike | G-F1, G-F2, G-C0 | 7–18 weeks, midpoint 13 |
| **M1** | All 14 kernel families, exact c1 decode (K = 0, eager), kernel and model parity, cold prefill | yes | G-N1, G-N2, G-D0, G-P1, G-P2 | 13–36 weeks, midpoint 24 |
| **M2** | MTP K = 2, fused step graph, levers L1–L4, **≥ 110 tok/s**, quality parity | yes | G-X1, G-D1, G-D2, G-Q1, G-Q2 | 7–19 weeks, midpoint 13 |
| **M3** | Full OpenAI contract, prefix cache, cold start, soak, release | yes | G-A1, G-A2, G-C3, G-K1, G-S1 | 5–12 weeks, midpoint 9 |

Weeks are single-engineer working weeks; the ranges are sums of per-item ranges, not confidence
intervals. Method and arithmetic: §7.

```
M0  format ─ converter ─ reference backend ─ engine (K=0, tiny fixture, 8 slots) ─ telemetry
     │                                   └── residency spike (GPU) ── G-C0
     ▼
M1  runtime shim ─ K01…K14 + kernel parity (NVTX, --profile-kernels) ─ NemoChonk-Nano program ─ exact decode ─ model parity
     │                                                             └── cold prefill ── G-P1, G-P2
     ▼
M2  drafter ─ verification graphs per L ─ step graphs B=1,2,4,8 ─ trace ─ L1…L4 ─ G-D1 (≥ 110 tok/s)
     │        chat-completions slice ─ GSM8K-300, spark-real-bench ── G-Q1, G-Q2
     ▼
M3  full HTTP contract ─ prefix cache ─ long context ─ cold start ─ soak ─ release
```

---

## 2. Ordering rules

1. **Measure the unknown first.** The three largest unknowns each get a measurement before the work that
   depends on them: zero-copy residency in M0 (before any kernel), effective bandwidth per kernel family
   in M1 (before the graph), per-launch cost and the step residual in M2 (before the levers).
2. **One seam at a time, bottom up.** S3 (bytes) in M0, S2 (kernel outputs) in M1, S1 (tokens) from M0 on
   the reference backend and from M1 on the GPU, HTTP last.
3. **No kernel in a model-level test before its kernel-parity test passes** ([SPEC.md](SPEC.md) §9.4).
4. **Exact before fast** ([ADR-005](ADRs/ADR-005-two-milestone-m1-m2-mtp-cuda-graph.md)).
5. **Nothing that changes model outputs is on by default.** Levers L6–L8 stay behind G-Q1 and G-Q2.
6. **Spark A is a shared machine.** Every timed run needs the GPU to itself. Parity work does not: with
   the baseline serving, `MemAvailable` is 60.05 GiB `[STUDY §4.1]` and sparkplug plans 29.611 GiB of
   artifact in recipe `w25-int4-mxfp8` `[TOOL]` plus about 13.6 GiB of state and scratch ([ARCHITECTURE.md](ARCHITECTURE.md) §6), about
   43.2 GiB `[ESTIMATE: 29.611 + 13.6]`, so both can be resident for comparisons — never for a measurement.
   An artifact of the default recipe `mxfp4` is 21 GiB larger and does not fit beside it.

---

## 3. M0 — Scaffolding, format and converter

**Goal.** A workspace that builds without CUDA, a converter that writes the exact artifact, a reference
backend that defines what every kernel must compute, and a measured answer to "can the GB10 read a
memory-mapped file from a kernel without a copy".

**GPU.** None, except item 12.

| # | Work item | Seam / tests | Class |
|---|---|---|---|
| 1 | Workspace: six crates, the `cuda` feature, a build and test job without CUDA, licence and NOTICE files | G-F2 | L |
| 2 | `.splug` structures, writer, reader, conformance checklist; two adapters of the weight store (memory-mapped file, in-memory image) | S3; CV-3 | M |
| 3 | Layout planner; `convert --dry-run` reproduces `tools/byte_budget.py` | S3; CV-1 | M |
| 4 | INT4-g32 quantizer (MSE clip) and the 16-row tile packer, transcribed from the baseline | S3; CV-4 | M |
| 5 | MXFP8 path, including the baseline's online scale rule for latent projections (transcribed since, R-7) and the E4M3-grid check | S3; CV-4 | M |
| 6 | W25 import (CHW25V01 validation and copy) and MXFP4 expert repack | S3; CV-5 | M |
| 7 | Q2 screen builder and draft-head shortlist | S3; CV-2 | M |
| 8 | Tokenizer table (`META_TOKTAB`), Tekken encode and decode | S3; unit tests against `tekken.json` | M |
| 9 | Tiny fixture: generator, `TinyFixture` architecture adapter (built as `HybridArch`), the test vectors of [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §10 | S3, S1; CV-2 | M |
| 10 | Reference backend: the 14 kernel families in scalar FP32 | S2 (it is the oracle) | H |
| 11 | Engine at K = 0 on the reference backend: FIFO queue, request state machine, slots, cancellation | S1; E-1…E-8 | H |
| 12 | Residency spike: the runtime functions needed to probe, register, allocate and copy, plus one streaming-read kernel; every tier of [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.3 timed on the real artifact | G-C0 | M |
| 13 | Converter end to end on the real inputs: determinism, atomic write, `--verify`, `--inspect` | S3; CV-2, CV-6; G-F1 | M |
| 14 | **Telemetry, default on** ([ADR-007](ADRs/ADR-007-telemetry.md)): `sparkplug-core::telemetry` (lock-free span ring, sub-ms histograms, exact quantiles, mode tag, `mean_a`, per-position MTP counters, prefix-cache outcome and exact cached tokens, KV and unified-memory gauges), Prometheus `/metrics`, `--trace-out` JSONL flight recorder on `run`/`serve`/`bench`, `bench --suite decode` with client-side event gaps | S1, HTTP; T-1…T-5 | M |
| 15 | **Multi-slot continuous batching** ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md), revised): `--max-concurrency` 1..16 (default 8), slot leases and prefix fork from busy slots, per-slot GDP rings, `BatchPlan` with graph sizes 1, 2, 4, 8 and the MTP policy (K = 2 at B ≤ 2, K = 0 above; since 2026-12-22 a graph per size up to 16, and `serve` picks K for each program by what it is worth; with `--k-policy fixed` K = 2 up to three slots, one draft above), `slot_ids[]`/`batch_size` in the C ABI and `SpkBatchView`/`SpkStagingView`; the B = 1 fast path unchanged | S1, S2; B-1…B-6 | M |
| 16 | Spark A trio carried in: `posix_fadvise(DONTNEED)` on every streamed converter read and on the sealed output (Track 2, −22.06 GiB page cache), prefill chunk default 8,192 rows (Track 2, +4.25 % at 8K), `TCP_NODELAY` on by default | S3, HTTP | L |

Items 14–16 were added in M0 pass 2. They put the instruments in place *before* the first GPU number,
so that every M1–M3 measurement arrives already decomposed (queue wait, restore, per-chunk prefill,
per-step decode, ITL percentiles, client-visible gaps) and tagged with its mode.

**Exit gates.**

| Gate | Criterion (full text in [SPEC.md](SPEC.md) §10) |
|---|---|
| G-F1 | the converted file is exactly 31,794,925,568 bytes `[TOOL]`, layout equal to the planner's; `convert --verify` passes; CV-1…CV-6 pass |
| G-F2 | workspace builds and every GPU-free test passes with the `cuda` feature off |
| G-C0 | device attributes recorded; load time and streaming bandwidth measured per residency tier; a tier loads in ≤ 1.2 s, or the cold-start gate is re-planned in writing |

**Risks retired.** R-1 (zero-copy loading), R-7 (quantizer equality), part of R-10 (GPU time).

**Decisions due at exit.** The preferred residency tier, recorded as an update to
[ADR-002](ADRs/ADR-002-gb10-unified-memory-mmap-format.md). The maintainer's answers to Q-1…Q-10
([SPEC.md](SPEC.md) §12.2) — Q-1 (seams), Q-4 (W25 import) and Q-5 (router) change M0 and M1 work if
answered differently.

**Housekeeping.** The baseline's per-item GSM8K results and serving evidence (`gsm.jsonl`, `paired.json`
and `serving.md` in `<baseline-run>/evidence/`) are not part of this repository; G-Q1 pairs against them.
They should be archived somewhere durable.

---

## 4. M1 — Exact c1 decode and parity

**Goal.** Every kernel family exists and agrees with the reference backend; the 40-block program runs on
the GPU in eager mode at K = 0 with the full head; its logits agree with the baseline's within calibrated
thresholds; cold prefill meets its gate.

**GPU.** Required throughout. A baseline instance is needed for items 16 and 18.

| # | Work item | Seam / tests | Class |
|---|---|---|---|
| 1 | Runtime shim complete (16 runtime functions, 20 by now), CUDA backend in eager mode, device state memory | S2 | M |
| 2 | K01 `embed_gather` | KP-01 | L |
| 3 | K02 `resid_norm` | KP-02 | M |
| 4 | K03 `linear_decode` (INT4-g32, MXFP8, BF16) — 2,086.6 MB of the 3,907.9 MB of weights per step `[TOOL]` | KP-03 | H |
| 5 | K04 `linear_prefill` (tensor cores, register-resident dequantisation) | KP-04 | H |
| 6 | K05 `router_topk` | KP-05 | M |
| 7 | K06 `w25_decode`, including the small-row dispatch (lever L5) | KP-06 | M |
| 8 | K07 `w25_prefill`, one 8,192-row chunk | KP-07 | M |
| 9 | K08 `mxfp4_moe` | KP-08 | M |
| 10 | K09 `gdp_decode` | KP-09 | H |
| 11 | K10 `gdp_prefill`, bit-identical to repeated K09 steps | KP-10, P-11 | H |
| 12 | K11 `dsa_index` | KP-11 | M |
| 13 | K12 `smqa_attend` | KP-12 | M |
| 14 | K13 `head_screen` (full head, Q2 screen, rescore) | KP-13 | H |
| 15 | K14 `sample_verify` | KP-14 | M |
| 16 | Baseline dump harness: teacher-forced logits, per-block tensors, drafter vectors; self-noise `N₀`; calibrated thresholds ([CUDA_KERNELS.md](CUDA_KERNELS.md) §6.2) | P-10 | M |
| 17 | `NemoChonkNano` architecture adapter (built as `HybridArch`): prefill pass and K = 0 step as kernel calls | S1; P-10, P-11 | H |
| 18 | `spark-real-bench` measured three times on the baseline (R-6) | input to G-Q2 | L |
| 19 | `bench` suites `kernels`, `parity`, `prefill`, `decode` (local) | bench | M |
| 20 | Decode bandwidth tuning until K03, K06 and K13 stream at ≥ 200 GB/s | G-D0 | M |
| 21 | Prefill tuning to the gate (R-3) | G-P1, G-P2 | H |
| 22 | GPU instrumentation: NVTX ranges compiled into every launcher (per kernel family and layer; zero overhead with no profiler attached); `--profile-kernels`: CUDA-event µs breakdown per family K01–K14 and per layer, reported by `run --stats`, `bench` and `--trace-out` | bench | M |
| 23 | 16 MiB pinned host staging buffer (`SPK_MEM_STAGING`, `SpkStagingView`): per-step token records for the streamer, host-sampler logits | S2 | L |
| 24 | Batched decode kernels: every per-row access through `slot_of_row[]` / `SpkBatchView.slot_ids[]`, eager runs at B = 1…16; KP tests at B = 1, 2, 4, 8 | KP-03, KP-09, KP-12, KP-14 | M |
| 25 | OTLP exporter (`--otlp-endpoint HOST:PORT`, crate `sparkplug-otlp`): a trace of each request over HTTP with JSON, part of the caller's trace if it sends a `traceparent` | — | L |

**Exit gates.**

| Gate | Criterion |
|---|---|
| G-N1 | KP-01…KP-14 pass at the tolerances of [CUDA_KERNELS.md](CUDA_KERNELS.md) §6.1; P-11 passes |
| G-N2 | P-10 passes at the calibrated thresholds; `N₀` and the final thresholds are recorded |
| G-D0 | exact decode at c1 ≥ 60 tok/s decode-only (projection: 66 tok/s `[ESTIMATE, SPEC.md §4.7]`); K03, K06, K13 ≥ 200 GB/s effective |
| G-P1 | cold prefill, 5,960 tokens: TTFT ≤ 1.703 s (baseline 1.811 s `[STUDY §1.4]`) |
| G-P2 | cold prefill, 8,139 tokens: TTFT ≤ 2.325 s (baseline 2.485 s `[STUDY §1.4]`) |

**Risks retired.** R-3 (prefill), R-4 (model parity), R-6 (no real-bench baseline), R-8 (sizing
assumptions: SM count and register budget are read from the device and re-derived).

**Decisions due at exit.** A new ADR recording `N₀` and the binding model-parity thresholds. If G-P1
fails after item 21, the fallbacks are, in order: the register-resident expert kernel
([CUDA_KERNELS.md](CUDA_KERNELS.md) K07, "P2"), then a chunked GDP formulation, then a written decision on
the prefill gate.

---

## 5. M2 — MTP K = 2, the step graph and ≥ 110 tok/s

**Goal.** The headline number, without changing what the model says.

**GPU.** Required; every timed run exclusive.

| # | Work item | Seam / tests | Class |
|---|---|---|---|
| 1 | Drafter program: the MTP block, its input pairing and norm pairing transcribed from the baseline | S1; P-12 | M |
| 2 | Speculation in the engine: windows of 1 + K rows, verification by equality, state-ring commit and rollback, position-keyed randomness; first on the reference backend | S1; G-X1 logic on the tiny fixture | M |
| 3 | Step graph: capture and replay, step control block, slot records and batch views, fused and split shapes, start-up capture, eager fallback; the **B = 1 full-step graph with K = 2** is the default | S2, S1 | H |
| 3a | **MTP verification graph per draft length L** (L = 0, 1, 2), captured as a continuation of the full-step K = 2 graph, so a short draft does not pay for unused verify rows | S2; G-X1 | M |
| 3b | **Per-batch-size step graphs** B = 1, 2, 4, 8 (B = 2 with K = 2; B ≥ 3 with K = 0, the oMLX finding), padding to the next captured size, two launches above 8. As built: B = 1 … 16 without padding; K = 2 up to three slots and K = 1 above, by measurement, or the engine's choice for each program (`--k-policy auto`, the default of `serve`; [ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)) | S2, S1; B-tests on GPU | M |
| 4 | Q2 screen in the step, with its audit | P-13 | M |
| 5 | Host sampler: logprobs, logit bias, penalties, temperature above 1 | S1 | M |
| 6 | Step trace: time per kernel family, per-launch cost inside a graph, attribution of the residual — built on the M0 telemetry and the M1 `--profile-kernels` / NVTX instruments | bench | M |
| 7 | Lever L1: Q2 screen for the draft head (−0.32 ms) | P-13 variant | M |
| 8 | Lever L2: sparse-W2 copy of the drafter's experts (−0.13 ms, +855.6 MB) | KP-08 | M |
| 9 | Lever L3: factor commit of the GDP state ring (−0.19 ms) | KP-09, bit-identical | M |
| 10 | Lever L4: launch fusion, 526 → ≤ 450 (−0.19 ms) | KP tests of the fused entry points | M |
| 11 | Golden corpus and prompt renderer for conversations without tools | T-TOK (subset) | M |
| 12 | Chat-completions slice: non-streaming and SSE with usage, reasoning split | HTTP; the 2 harnesses run | M |
| 13 | Quality runs and paired analysis | G-Q1, G-Q2 | L |
| 14 | Decode tuning to the gate | G-D1, G-D2 | H |

Lever deltas are the `[ESTIMATE]`s of [SPEC.md](SPEC.md) §4.5 at 225 GB/s. Measured in the step
([M2_NOTES.md](M2_NOTES.md) §9): L1 took 0.30 ms off the ITL p50, L3 0.29 ms. L2 and L4 are not in the step.

**The arithmetic M2 has to make true** `[ESTIMATE, SPEC.md §4.3–4.5]`:

| | Step | tok/s at 57.14% acceptance | at 52.71% (live) |
|---|---:|---:|---:|
| Required for 110 tok/s | ≤ 19.48 ms / ≤ 18.67 ms | 110 | 110 |
| Design as specified, x = 0, 225 GB/s | 19.31 ms | 111.0 | 106.4 |
| With L1–L4 | 18.48 ms | 116.0 | 111.1 |

**Exit gates.**

| Gate | Criterion |
|---|---|
| G-X1 | temperature 0, full head: K = 2 and K = 0 emit identical tokens on 32 prompts × 256 tokens |
| G-D1 | decode at c1 ≥ 110 tok/s on the baseline's protocol (temperature 0, K = 2 or the K the engine chooses, 256 tokens, seeds 42–46, mean of 5 warm passes, TTFT included); baseline 92.94 `[STUDY §1.7]` |
| G-D2 | the same at temperature 0.6: ≥ 79.74 tok/s |
| G-Q1 | GSM8K-300: McNemar p ≥ 0.05 against the baseline's per-item results and ≥ 285 correct |
| G-Q2 | `spark-real-bench`: ≥ the baseline's median of three runs − 2, and McNemar p ≥ 0.05 |

**Notes on the quality runs.** The GSM8K harness posts non-streaming chat completions and defaults to 16
concurrent requests; sparkplug serves up to 8 at once by default, but the gated runs use `--concurrency 1` so that
every item runs on the B = 1 fast path with MTP K = 2, the configuration the gate measures. The baseline
generated 92,777 tokens on this set `[MEASURED: <baseline-run>/SUMMARY.md:14]`; at
110 tok/s that is about 14 minutes of decode `[ESTIMATE: 92,777 ÷ 110 = 843 s]`. `spark-real-bench`
streams and already defaults to concurrency 1.

**Risks retired.** R-2 (margin), R-5 (visible quality drift), R-13 (graph capture), R-14 (which
acceptance rate applies).

**Decisions due at exit.** If G-D1 fails with L1–L4 in place, the trace of item 6 says which term is
over: bandwidth (kernel work), launches (more fusion) or the residual. Only then, and only through G-Q1
and G-Q2, L6 or L7 — with both, the projection is 16.97 ms, 126.3 tok/s `[ESTIMATE, SPEC.md §4.5]`.
Q-8 (which acceptance rate judges the gate) must be answered before this milestone is called.

---

## 6. M3 — OpenAI server, prefix cache and release

**Goal.** The product: the whole HTTP contract, multi-turn reuse, long contexts, a start in under three
seconds, and a tagged release.

**GPU.** Required for the gates; the HTTP surface and the prefix-cache logic are developed on the
reference backend.

| # | Work item | Seam / tests | Class |
|---|---|---|---|
| 1 | Full request contract: every field, every error, stop strings, usage, `/v1/models`, `/healthz` | HTTP; A-tests | M |
| 2 | Tool calling: tool rendering, tool-call parser, forced tool choice by prompt prefix; the rest of the golden corpus | T-TOK (100%); A-tests | M |
| 3 | Reasoning parser across stream boundaries, all five states | A-tests | M |
| 4 | Prefix cache: checkpoint retention (tail, turn, branch, anchor), longest-common-prefix matching at 64-token sub-block granularity (Spark A Track 1: repeat TTFT 369 → 234 ms), fork or in-place, eviction under budget, shared across slots | S1; E-9, E-10 | H |
| 5 | Long contexts up to 524,288 tokens: slot sizing, indexer selection at length, Needle at 32K | G-A2 | M |
| 6 | Structured logs; `/metrics` and per-request timings exist from M0 (item 14) — M3 audits the series against the GPU build and adds the release dashboards | HTTP | L |
| 7 | `run` (interactive) and the remaining `bench` suites (`cold-start`, `soak`, `--url`, `--gate`, reports) | bench | M |
| 8 | Cold-start work: the start-up sequence of [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.4 against its budget | G-C3 | H |
| 9 | Faults and lifecycle under load at `--max-concurrency 8`: cancellation, disconnects, drain, soak | E-tests on GPU; G-S1 | M |
| 10 | Release: documentation with measured numbers, NOTICE, tag | — | L |

**Exit gates.**

| Gate | Criterion |
|---|---|
| G-A1 | T-TOK at 100% of the golden corpus; the 6 chat-completions checks of `validate.py`; A-tests |
| G-A2 | Needle at 32K: 3 / 3 |
| G-C3 | cold start < 3 s, artifact in the page cache, median of 5; baseline 86.07 s `[MEASURED: <baseline-run>/SUMMARY.md:24]` |
| G-K1 | every turn of a growing conversation recomputes ≤ 63 tokens + the tokens added; resumed ≡ uninterrupted |
| G-S1 | 30-minute soak: no errors, no invariant violations, no memory growth, tok/s drift within 2% |

**Risks retired.** R-9 (licensing, by the NOTICE and by distributing no weights), R-12 (prompt
rendering).

**Release contents.** Source, documentation, the tools, the tiny fixture. No model weights and no
`.splug` artifact of the real model are distributed ([SPEC.md](SPEC.md) §12.1, R-9).

---

## 7. Effort estimate — method and derivation

All of this section is `[ESTIMATE]`.

**Classes.** The study sized comparable kernel and serving work on this code base in three classes
`[STUDY §5]`: Low ("hours", "half a day", "about a day"), Medium ("2–4 days", "3–5 days"), High ("1–2
weeks", "2–3 weeks"). This roadmap uses the same classes with these ranges:

| Class | Range (working days) | Midpoint |
|---|---|---:|
| L | 0.5–1 | 0.75 |
| M | 2–5 | 3.5 |
| H | 5–15 | 10 |

**Assignment.** Each work item above carries one class. The assignment is a judgement
`[ASSUMPTION]`: a kernel family or host module with a baseline implementation to transcribe is M; one
that is new, numerically delicate or open-ended tuning is H.

**Arithmetic.** Five working days per week, one engineer, items in sequence.

| | L | M | H | Low (days) | High (days) | Midpoint (days) | Weeks low–high (midpoint) |
|---|---:|---:|---:|---:|---:|---:|---|
| M0 | 2 | 12 | 2 | 1 + 24 + 10 = 35 | 2 + 60 + 30 = 92 | 1.5 + 42 + 20 = 63.5 | 7.0–18.4 (12.7) |
| M1 | 4 | 14 | 7 | 2 + 28 + 35 = 65 | 4 + 70 + 105 = 179 | 3 + 49 + 70 = 122 | 13.0–35.8 (24.4) |
| M2 | 1 | 13 | 2 | 0.5 + 26 + 10 = 36.5 | 1 + 65 + 30 = 96 | 0.75 + 45.5 + 20 = 66.25 | 7.3–19.2 (13.3) |
| M3 | 2 | 6 | 2 | 1 + 12 + 10 = 23 | 2 + 30 + 30 = 62 | 1.5 + 21 + 20 = 42.5 | 4.6–12.4 (8.5) |
| **Total** | 9 | 45 | 13 | 159.5 | 429 | 294.25 | 31.9–85.8 (58.9) |

**How to read it.**

- The low and high columns add every item's best and worst case; the real spread is narrower. The
  midpoint is the planning figure.
- The study's classes describe changes to existing code by someone who knows it. Here most items are new
  code, so the H midpoint is more likely low than high, particularly for M1 items 4, 5, 10 and 11.
- M1 is 41% of the midpoint total `[ESTIMATE: 122 ÷ 294.25]` and the only milestone that parallelises
  cleanly: the kernel families are independent behind the S2 seam, each with its own parity test.
- The estimate counts engineering days, not waiting for the GPU. Spark A's availability (R-10) adds
  calendar time to M1 and M2 and none to most of M0.
- M0 items 1–11 and 13–16 are built on the CPU ([M0_NOTES.md](M0_NOTES.md)); the table keeps the
  estimates as planned and is not a measurement of progress. Items 14–16 (telemetry, multi-slot
  batching, trio findings) and M1 items 22–25, M2 items 3a/3b were added by M0 pass 2.

---

## 8. Baseline measurements still owed

sparkplug's gates compare against the baseline, vLLM at commit `f3884eb`. Of these reference data the first row's, made
on the CPU, and the golden corpus exist by now; the others do not.

| What | Needed by | Needs the baseline on the GPU |
|---|---|---|
| INT4-g32 and MXFP8 tensors quantized by the baseline's own code, for a sample of layers (CV-4) | M0 | no: `tools/cv4_baseline_quant.py` runs its quantizers on CPU tensors. Only the order in which the GPU adds one sum is left to see ([M0_NOTES.md](M0_NOTES.md) §4.3) |
| Teacher-forced logits and per-block tensors; drafter vectors and draft tokens (P-10, P-12) | M1, M2 | yes |
| Self-noise `N₀`: the baseline's prefill path against its own decode path | M1 | yes |
| `spark-real-bench`, three runs (`results/` is empty today) | M1 (for G-Q2 in M2) | yes |
| Golden prompt-rendering corpus from `mistral_common` (T-TOK) | M2, M3 | no (CPU); it is in `tests/golden/ttok/` |
| The baseline measured through `sparkplug bench --url`, same protocol, same session | M2 (G-D1 report) | yes |

Already available: GSM8K-300 per-item results, c1/c4/c8 throughput, cold prefill probes, start-up time,
Needle at 32K `[MEASURED: <baseline-run>/SUMMARY.md and evidence/]`.

---

## 9. Re-plan triggers

| If… | Then |
|---|---|
| G-C0: no tier loads in ≤ 1.2 s | re-plan G-C3 in writing before M1; the decode and prefill gates are unaffected |
| G-C0: registered or pageable weights stream below 200 GB/s | weights go to the device tier; cold start pays a copy; M1 proceeds |
| G-D0 below 60 tok/s | stop; the bandwidth assumption behind G-D1 is false for these kernels — fix kernels before any M2 work |
| G-N2 cannot be met with calibrated thresholds | bisect by block in eager mode; M2 does not start on an unexplained mismatch |
| G-X1 fails | a correctness defect in verification, rollback or randomness; no performance work until it passes |
| G-D1 fails after L1–L4 | §5, "Decisions due at exit" |
| G-Q1 or G-Q2 fails with recipe `w25-int4-mxfp8` and the default router | a defect, not a trade-off: the weights and router are the baseline's ([ADR-004](ADRs/ADR-004-w25-int4-mxfp8-quantization-recipe.md)) |

---

## 10. After version 1

Not planned, not estimated; listed so that version 1 does not close them off
([SPEC.md](SPEC.md) §11). [V2_IDEAS.md](V2_IDEAS.md) ranks them, together with the tracks of §11, by tok/s
and utility on the two Sparks.

- Pre-emption, priorities and more than 16 concurrent requests: the slot table and the FIFO are the only
  scheduler in version 1 ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md), revised).
- Further architectures behind `ModelArch`. Dense GQA models (the Llama family), Muse-Glimmer and Qwen4 MoE run on the
  reference backend since ([ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md),
  [ADR-014](ADRs/ADR-014-muse-qwen4.md)); on the device their kernels (K15–K19) do not exist.
- Quality-gated byte reductions: L6, L7, L8.
- A coarser indexer for very long contexts (R-11).
- Vision input. Built since, as `serve --vision` ([P6_VISION_GPU.md](P6_VISION_GPU.md)).

---

## 11. Version 2 tracks

Directions decided enough to name, not yet estimated. Each needs its own ADR before work starts; none of
them changes a version 1 interface. All five have one, and each track says what of it is built.

1. **TP = 2 over ConnectX-7 (two GB10s).** Tensor parallelism across Spark A and Spark B on the 200 Gb/s
   ConnectX-7 link with RoCE, **GPU-driven RDMA**: kernels publish partial sums with `st.release.sys` and
   wait on peers with `ld.acquire.sys` flags in registered memory, so a layer's all-reduce needs no host
   round trip. `libnccl` and `libibverbs` are loaded with `dlopen` at run time — the single-node build
   keeps no link-time dependency on them. The TP = 2 step is captured as one CUDA Graph per batch size,
   like the TP = 1 graphs. Gate to define: tok/s at c1 and c8 against TP = 1, with the same
   `lossless_k0`/`speculative` mode tags. → [ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md) (proposed);
   CPU side in `crates/sparkplug-tp`: rank views, collectives, the tiny fixture's step on two ranks and the
   step's timing in [V2_TP2_NOTES.md](V2_TP2_NOTES.md); the TCP transport, the RDMA data plane (on mock
   adapters so far) and the link benchmark in [V2_RDMA_TRANSPORT.md](V2_RDMA_TRANSPORT.md). A step seals every
   message it sends, and the leader finishes a request alone if it loses its follower. The engine does not use the
   crate.
2. **Crash-safe persistent SSD prefix cache** (`--ssd-cache DIR`). The 64-token prefix grid and its GDP
   checkpoints spill to a radix tree on SSD, keyed by the SHA-256 of the token prefix (and the artifact
   UUID), written append-only with checksums and an fsync'd index so a crash loses at most the last
   unsynced entries and never yields a wrong restore. A restart then serves repeat prompts at repeat TTFT
   instead of cold prefill. Decided in [ADR-008](ADRs/ADR-008-ssd-prefix-cache.md): hash-chained prefix
   nodes, an append-only log behind an fsync'd manifest, LRU over restore points, spills at idle time.
   **Built** (`crates/sparkplug-ssd-cache`), off without the flag.
3. **Optional EXL3 half-bit quantization.** An EXL3-style trellis quantizer for the routed experts at
   fractional bit rates (≈ 0.5-bit steps), as an alternative recipe next to W25/INT4-g32/MXFP8. Optional,
   behind the same quality gates as L6–L8 (G-Q1, G-Q2); attention and latent projections stay at their
   protected precision ([ADR-004](ADRs/ADR-004-w25-int4-mxfp8-quantization-recipe.md), Track 3).
   → [ADR-010](ADRs/ADR-010-exl3-trellis-quantization.md) (proposed); prototype of the quantizer, the decoder and
   the tensor format on the CPU, which the engine does not use: `crates/sparkplug-exl3`.
4. **Two runtime profiles, `moe` and `dense`**
   ([ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md)). The execution path over an artifact:
   the sparse routed-expert path, where a verified row costs routed experts and must pay for itself, or
   the dense path, where a row costs no weight bytes and the activation operand is filled.
   `--profile auto|moe|dense` on `serve`, `run` and `bench`; `auto` follows the tensor table. The profile
   type, its resolution, the validation and the telemetry label are built (CPU side, additive); what a
   profile does differently on the device is specified and waits for the gates of track 5. The dense
   architecture runs on the reference backend only: the device has no kernels for its attention (K15, K16).
5. **200 tok/s at c1: roofline and R&D plan**
   ([ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md), gate G-200). One calculator
   (`tools/roofline_200tps.py`) for one Spark, TP = 2 and dense models. With the shipped MTP block one
   Spark's ceiling is 143–150 tok/s `[ROOFLINE: ADR-012 §7]`; 200 needs a one-pass drafter at a
   per-position acceptance ≥ 0.84 on one Spark, or TP = 2 with a drafter at ≥ 0.66–0.71 `[ESTIMATE:
   ADR-012 §3]`. An experiment matrix with go/no-go thresholds fixed in advance — speculation shape,
   byte levers, zero-bubble execution — two classes of quality gates, and a written rule for when one
   Spark is at its limit. Phase 0 (dead-unit census, lookup-draft replay) is CPU work and needs no
   engine change; every later phase waits for a version 1 gate, M1's exit first, then G-X1 and G-D1.
   Of phase 0 the replay is done ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md)), and the census for 64 of the
   512 experts of each layer ([V2_DEAD_NEURON_PRUNING.md](V2_DEAD_NEURON_PRUNING.md)). Windows of up to eight rows and
   the routed experts on a second stream are in the step and timed on the device ([M2_NOTES.md](M2_NOTES.md) §9, §12).
   Two things are in the engine and have not run on a GPU: lookup drafts beside those of the MTP block
   (`--drafter hybrid`), and from [ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) packed scales for the MXFP4
   experts (`--packed-scales`). That ADR's drafter with three taps has run there since 2026-12-23
   ([V2_MTP_DRAFTER.md](V2_MTP_DRAFTER.md) §9.2). `tools/eagle3_hass_train` trains such a drafter, and
   `sparkplug export-taps` records the trunk for it. Since #119 the trainer's tools write trajectories as the input of
   `export-taps`, turn its shards into the trainer's own files, and load the trunk from a `.splug` artifact. All of
   that has been tested on tiny synthetic models. On the real one the trajectories, the capture and the loader have run,
   and no training step of full size has.
   **Decision of 2026-12-23** ([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §12): the drafter of this
   track is the MTP block that ships in the checkpoint, realigned to the trunk that is served, and I train no
   3-tap EAGLE-3 drafter of my own. The trainer and the capture stay, as the tools of such a realignment; a published
   3-tap file can still be grafted. [V2_MTP_DRAFTER.md](V2_MTP_DRAFTER.md) has the study of the realignment, which
   recommends none for the present checkpoint, a small first trial with its gates, and three drafters measured on the same model.

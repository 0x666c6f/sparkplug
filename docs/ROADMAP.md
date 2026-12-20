# sparkplug — Roadmap

Four milestones. Each one ends on gates defined in [SPEC.md](SPEC.md) §10 and is verified at the seams
of [SPEC.md](SPEC.md) §6.2 (S1 engine, S2 kernel call, S3 artifact, and the HTTP surface).

Nothing below has been built or measured. Tags as in [SPEC.md](SPEC.md): `[MEASURED: src]`, `[STUDY §n]`,
`[TOOL]`, `[ESTIMATE: derivation]`, `[ASSUMPTION]`, `[UNVERIFIED]`, `[GATE]`.

---

## 1. At a glance

| | Outcome | GPU needed | Exit gates | Effort `[ESTIMATE]` (§7) |
|---|---|---|---|---|
| **M0** | Scaffolding, `.splug` format, converter, reference backend, tiny fixture, residency spike | only the spike | G-F1, G-F2, G-C0 | 6–16 weeks, midpoint 11 |
| **M1** | All 14 kernel families, exact c1 decode (K = 0, eager), kernel and model parity, cold prefill | yes | G-N1, G-N2, G-D0, G-P1, G-P2 | 12–33 weeks, midpoint 23 |
| **M2** | MTP K = 2, fused step graph, levers L1–L4, **≥ 110 tok/s**, quality parity | yes | G-X1, G-D1, G-D2, G-Q1, G-Q2 | 7–17 weeks, midpoint 12 |
| **M3** | Full OpenAI contract, prefix cache, cold start, soak, release | yes | G-A1, G-A2, G-C3, G-K1, G-S1 | 5–13 weeks, midpoint 9 |

Weeks are single-engineer working weeks; the ranges are sums of per-item ranges, not confidence
intervals. Method and arithmetic: §7.

```
M0  format ─ converter ─ reference backend ─ engine (K=0, tiny fixture)
     │                                   └── residency spike (GPU) ── G-C0
     ▼
M1  runtime shim ─ K01…K14 + kernel parity ─ NemoChonk-Nano program ─ exact decode ─ model parity
     │                                                             └── cold prefill ── G-P1, G-P2
     ▼
M2  drafter ─ verification ─ step graph ─ trace ─ L1…L4 ─ G-D1 (≥ 110 tok/s)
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
   artifact `[TOOL]` plus about 9.4 GiB of state ([ARCHITECTURE.md](ARCHITECTURE.md) §6), about 39.0 GiB
   `[ESTIMATE: 29.611 + 9.4]`, so both can be resident for comparisons — never for a measurement.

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
| 5 | MXFP8 path, including the baseline's online scale rule for latent projections (still to be transcribed, R-7) and the E4M3-grid check | S3; CV-4 | M |
| 6 | W25 import (CHW25V01 validation and copy) and MXFP4 expert repack | S3; CV-5 | M |
| 7 | Q2 screen builder and draft-head shortlist | S3; CV-2 | M |
| 8 | Tokenizer table (`META_TOKTAB`), Tekken encode and decode | S3; unit tests against `tekken.json` | M |
| 9 | Tiny fixture: generator, `TinyFixture` architecture adapter, the test vectors of [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §10 | S3, S1; CV-2 | M |
| 10 | Reference backend: the 14 kernel families in scalar FP32 | S2 (it is the oracle) | H |
| 11 | Engine at K = 0 on the reference backend: FIFO queue, request state machine, slots, cancellation | S1; E-1…E-8 | H |
| 12 | Residency spike: the runtime functions needed to probe, register, allocate and copy, plus one streaming-read kernel; every tier of [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.3 timed on the real artifact | G-C0 | M |
| 13 | Converter end to end on the real inputs: determinism, atomic write, `--verify`, `--inspect` | S3; CV-2, CV-6; G-F1 | M |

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

**Housekeeping.** The baseline's per-item GSM8K results and serving evidence live under
`/tmp/spark-cu-exploration/stage3-v3/evidence/` (`gsm.jsonl`, `paired.json`, `serving.md`); G-Q1 pairs
against them. They should be archived somewhere durable before `/tmp` is cleared.

---

## 4. M1 — Exact c1 decode and parity

**Goal.** Every kernel family exists and agrees with the reference backend; the 40-block program runs on
the GPU in eager mode at K = 0 with the full head; its logits agree with the baseline's within calibrated
thresholds; cold prefill meets its gate.

**GPU.** Required throughout. A baseline instance is needed for items 16 and 18.

| # | Work item | Seam / tests | Class |
|---|---|---|---|
| 1 | Runtime shim complete (15 runtime functions), CUDA backend in eager mode, device state memory | S2 | M |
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
| 17 | `NemoChonkNano` architecture adapter: prefill pass and K = 0 step as kernel calls | S1; P-10, P-11 | H |
| 18 | `spark-real-bench` measured three times on the baseline (R-6) | input to G-Q2 | L |
| 19 | `bench` suites `kernels`, `parity`, `prefill`, `decode` (local) | bench | M |
| 20 | Decode bandwidth tuning until K03, K06 and K13 stream at ≥ 200 GB/s | G-D0 | M |
| 21 | Prefill tuning to the gate (R-3) | G-P1, G-P2 | H |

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
| 3 | Step graph: capture and replay, step control block, active-slot record, fused and split shapes, start-up capture, eager fallback | S2, S1 | H |
| 4 | Q2 screen in the step, with its audit | P-13 | M |
| 5 | Host sampler: logprobs, logit bias, penalties, temperature above 1 | S1 | M |
| 6 | Step trace: time per kernel family, per-launch cost inside a graph, attribution of the residual | bench | M |
| 7 | Lever L1: Q2 screen for the draft head (−0.32 ms) | P-13 variant | M |
| 8 | Lever L2: sparse-W2 copy of the drafter's experts (−0.13 ms, +855.6 MB) | KP-08 | M |
| 9 | Lever L3: factor commit of the GDP state ring (−0.19 ms) | KP-09, bit-identical | M |
| 10 | Lever L4: launch fusion, 526 → ≤ 450 (−0.19 ms) | KP tests of the fused entry points | M |
| 11 | Golden corpus and prompt renderer for conversations without tools | T-TOK (subset) | M |
| 12 | Chat-completions slice: non-streaming and SSE with usage, reasoning split | HTTP; the 2 harnesses run | M |
| 13 | Quality runs and paired analysis | G-Q1, G-Q2 | L |
| 14 | Decode tuning to the gate | G-D1, G-D2 | H |

Lever deltas are the `[ESTIMATE]`s of [SPEC.md](SPEC.md) §4.5 at 225 GB/s.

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
| G-D1 | decode at c1 ≥ 110 tok/s on the baseline's protocol (temperature 0, K = 2, 256 tokens, seeds 42–46, mean of 5 warm passes, TTFT included); baseline 92.94 `[STUDY §1.7]` |
| G-D2 | the same at temperature 0.6: ≥ 79.74 tok/s |
| G-Q1 | GSM8K-300: McNemar p ≥ 0.05 against the baseline's per-item results and ≥ 285 correct |
| G-Q2 | `spark-real-bench`: ≥ the baseline's median of three runs − 2, and McNemar p ≥ 0.05 |

**Notes on the quality runs.** The GSM8K harness posts non-streaming chat completions and defaults to 16
concurrent requests; sparkplug serves one and queues 8, so the run uses `--concurrency 1`. The baseline
generated 92,777 tokens on this set `[MEASURED: /tmp/spark-cu-exploration/stage3-v3/SUMMARY.md:14]`; at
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
| 4 | Prefix cache: checkpoint retention (tail, turn, anchor), longest-common-prefix matching, fork or in-place, eviction under budget | S1; E-9, E-10 | H |
| 5 | Long contexts up to 524,288 tokens: slot sizing, indexer selection at length, Needle at 32K | G-A2 | M |
| 6 | `/metrics`, logs, per-request timings | HTTP | M |
| 7 | `run` (interactive) and the remaining `bench` suites (`cold-start`, `soak`, `--url`, `--gate`, reports) | bench | M |
| 8 | Cold-start work: the start-up sequence of [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.4 against its budget | G-C3 | H |
| 9 | Faults and lifecycle under load: cancellation, disconnects, drain, soak | E-tests on GPU; G-S1 | M |
| 10 | Release: documentation with measured numbers, NOTICE, tag | — | L |

**Exit gates.**

| Gate | Criterion |
|---|---|
| G-A1 | T-TOK at 100% of the golden corpus; the 6 chat-completions checks of `validate.py`; A-tests |
| G-A2 | Needle at 32K: 3 / 3 |
| G-C3 | cold start < 3 s, artifact in the page cache, median of 5; baseline 86.07 s `[MEASURED: /tmp/spark-cu-exploration/stage3-v3/SUMMARY.md:24]` |
| G-K1 | every turn of a growing conversation recomputes ≤ 63 tokens + the tokens added; resumed ≡ uninterrupted |
| G-S1 | 30-minute soak: no errors, no invariant violations, no memory growth, tok/s drift within 2% |

**Risks retired.** R-9 (licensing, by the NOTICE and by distributing no weights), R-12 (prompt
rendering).

**Release contents.** Source, documentation, the two tools, the tiny fixture. No model weights and no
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
| M0 | 1 | 10 | 2 | 0.5 + 20 + 10 = 30.5 | 1 + 50 + 30 = 81 | 0.75 + 35 + 20 = 55.75 | 6.1–16.2 (11.2) |
| M1 | 2 | 12 | 7 | 1 + 24 + 35 = 60 | 2 + 60 + 105 = 167 | 1.5 + 42 + 70 = 113.5 | 12.0–33.4 (22.7) |
| M2 | 1 | 11 | 2 | 0.5 + 22 + 10 = 32.5 | 1 + 55 + 30 = 86 | 0.75 + 38.5 + 20 = 59.25 | 6.5–17.2 (11.9) |
| M3 | 1 | 7 | 2 | 0.5 + 14 + 10 = 24.5 | 1 + 35 + 30 = 66 | 0.75 + 24.5 + 20 = 45.25 | 4.9–13.2 (9.1) |
| **Total** | 5 | 40 | 13 | 147.5 | 400 | 273.75 | 29.5–80.0 (54.8) |

**How to read it.**

- The low and high columns add every item's best and worst case; the real spread is narrower. The
  midpoint is the planning figure.
- The study's classes describe changes to existing code by someone who knows it. Here most items are new
  code, so the H midpoint is more likely low than high, particularly for M1 items 4, 5, 10 and 11.
- M1 is 41% of the midpoint total `[ESTIMATE: 113.5 ÷ 273.75]` and the only milestone that parallelises
  cleanly: the kernel families are independent behind the S2 seam, each with its own parity test.
- The estimate counts engineering days, not waiting for the GPU. Spark A's availability (R-10) adds
  calendar time to M1 and M2 and none to most of M0.
- No item has been started; none of these figures is a measurement of progress.

---

## 8. Baseline measurements still owed

sparkplug's gates compare against vLLM W25 v3 (`f3884eb`). These reference data do not exist yet.

| What | Needed by | Needs the baseline on the GPU |
|---|---|---|
| INT4-g32 and MXFP8 tensors quantized by the baseline's own code, for a sample of layers (CV-4) | M0 | to be confirmed — the quantizers are Python functions and may run on CPU tensors `[UNVERIFIED]` |
| Teacher-forced logits and per-block tensors; drafter vectors and draft tokens (P-10, P-12) | M1, M2 | yes |
| Self-noise `N₀`: the baseline's prefill path against its own decode path | M1 | yes |
| `spark-real-bench`, three runs (`results/` is empty today) | M1 (for G-Q2 in M2) | yes |
| Golden prompt-rendering corpus from `mistral_common` (T-TOK) | M2, M3 | no (CPU) |
| The baseline measured through `sparkplug bench --url`, same protocol, same session | M2 (G-D1 report) | yes |

Already available: GSM8K-300 per-item results, c1/c4/c8 throughput, cold prefill probes, start-up time,
Needle at 32K `[MEASURED: /tmp/spark-cu-exploration/stage3-v3/SUMMARY.md and evidence/]`.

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
| G-Q1 or G-Q2 fails with the default recipe and router | a defect, not a trade-off: the weights and router are the baseline's ([ADR-004](ADRs/ADR-004-w25-int4-mxfp8-quantization-recipe.md)) |

---

## 10. After version 1

Not planned, not estimated; listed so that version 1 does not close them off
([SPEC.md](SPEC.md) §11).

- Two active requests (c2): slots are already independent ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)).
- Further architectures behind `ModelArch`: Qwen3 MoE, Llama.
- Quality-gated byte reductions: L6, L7, L8.
- A coarser indexer for very long contexts (R-11).
- Vision input.

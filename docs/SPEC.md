# sparkplug — Master specification

Status: the specification that the project was built from, brought up to `main` at `359a852`: what was built
otherwise says so where it stands. Date: 2026-12-23. Licence of the project: Apache-2.0.
Vocabulary: [GLOSSARY.md](GLOSSARY.md). Companion documents: [ARCHITECTURE.md](ARCHITECTURE.md),
[WEIGHT_FORMAT.md](WEIGHT_FORMAT.md), [CUDA_KERNELS.md](CUDA_KERNELS.md),
[API_AND_CLI.md](API_AND_CLI.md), [ROADMAP.md](ROADMAP.md), [ADRs/](ADRs/).

**How to read the numbers.** Nothing here is invented. Every figure is one of:

| Tag | Meaning |
|---|---|
| `[MEASURED: source]` | read from a file or instrument on Spark A |
| `[STUDY §n]` | `STUDY.md`, section n: a study of the baseline that is not part of this repository (itself tagged measurement by measurement) |
| `<baseline-run>/` | the recorded benchmark run of the baseline (`SUMMARY.md`, `evidence/`), which is not part of this repository either |
| `[CKPT]` | `/path/to/nemochonk-nano/` (`params.json`, SafeTensors headers, `tekken.json`, model README) |
| `[W25BIN]` | `/path/to/moe_wht64_ldlq_225.bin` |
| `[WT:path]` | baseline source tree `<baseline-vllm-tree>/` at commit `f3884eb` |
| `[SCU:path]` | spark.cu source tree `<spark-cu-tree>/` |
| `[TOOL]` | computed by `tools/byte_budget.py` from `[CKPT]` and `[W25BIN]` headers |
| `[ESTIMATE]` | a projection; its derivation from measured numbers is given in place |
| `[ASSUMPTION]` | relied upon, read from no source, not yet measured |
| `[UNVERIFIED]` | GB10/CUDA behaviour that could not be probed: the GPU of Spark A was running another benchmark while this was written, so no CUDA call was made |
| `[GATE]` | a threshold chosen by this specification |

---

## 1. Problem statement

The target deployment is one model, for one user, on one machine: **NemoChonk-Nano** on **Spark A**, a
DGX Spark whose **GB10** has 128 GB of **unified memory** and a 273 GB/s **peak bandwidth**. The stack serving it
today — the **baseline**, vLLM at commit `f3884eb` with W25 routed experts — is a general, multi-tenant,
Python-hosted server. On this machine and this workload it shows four problems:

1. **It is far from the roofline at c1.** A decode step streams 3.88 GB of weights, 17.23 ms at the
   practical bandwidth, but takes 23.06 ms; 5.83 ms per step — a quarter of the step — is not memory
   traffic `[STUDY §1.7]`. The result is 92.94 tok/s. The study's best stack of changes inside vLLM
   projects to 101–104 tok/s and its ceiling "with today's residual" at the peak bandwidth is 107 tok/s
   `[STUDY §1.7]`.
2. **It takes 86 seconds to start.** Launch to healthy is 86.07 s, of which 58.60 s is loading weights
   `[MEASURED: <baseline-run>/SUMMARY.md:9,24]`, on a machine where the weights are already in the
   same physical memory the GPU reads.
3. **Its prefix cache wastes work on a hybrid model.** Hits land on 1,344-token blocks, forced by the
   layout of the GDP state; a warm request recomputes 672 tokens on average `[STUDY §4.3]`.
4. **It carries what a single user does not need.** A scheduler for 16 sequences, 65 captured graphs, a
   12 GiB paged KV pool, a second copy of the LM head, a vision tower: 34.87 GiB of model memory and
   51.1 GiB of GPU memory in the engine process `[STUDY §2.1, §4.1, §4.4]`.

None of this is a defect of vLLM as a general server. It is the cost of generality on a machine and a
workload that are completely specific.

## 2. Solution

**sparkplug** is a single-purpose inference engine: a Rust host and fourteen CUDA kernel families, built
for the GB10 and nothing else, serving one user's requests with multi-slot continuous batching (up to
16 concurrent requests, default 8) behind a dedicated zero-overhead single-request fast path.

- **A file that is the model.** The **artifact** (`.splug`) stores every tensor in the byte order its
  kernel reads, aligned for the GB10, memory-mapped and handed to the GPU without a copy, or copied into device
  memory at start: that streams faster and is what `--residency auto` came to choose
  ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.6). 54,343,503,872 bytes for the default recipe, `mxfp4`, and
  31,794,925,568 for `w25-int4-mxfp8` `[TOOL]`.
- **A step that is one graph.** A decode **step** — trunk over the window, LM head, sampling,
  verification, drafting — is a single CUDA Graph whose only host interaction is launching it, in two parts so
  that the device starts while the rest is submitted ([M2_NOTES.md](M2_NOTES.md) §5), and reading a 512-byte
  control block for each slot ([ARCHITECTURE.md](ARCHITECTURE.md) §9).
- **Weight-stationary kernels.** Each weight byte is read once per step and applied to all rows of the
  window, so K = 2 drafting costs the dense trunk once ([CUDA_KERNELS.md](CUDA_KERNELS.md)).
- **State shaped for a hybrid model.** Position-indexed KV arenas plus sparse GDP checkpoints on a
  64-token grid give prefix hits to within 63 tokens ([ARCHITECTURE.md](ARCHITECTURE.md) §8).
- **The interface people already use.** An OpenAI-compatible HTTP server with streaming, reasoning and
  tool calls, and a CLI of six commands ([API_AND_CLI.md](API_AND_CLI.md)).
- **Same quality by construction.** The same quantized weights as the baseline (W25 routed experts,
  INT4-g32 and MXFP8 trunk), the same router, the same drafter, exact verification — and gates that
  measure it.

Success is defined by four numbers against the baseline (§10): **decode ≥ 110 tok/s at c1, cold prefill
≥ 3,500 tok/s, cold start < 3 s, quality parity.**

---

## 3. Hardware and baseline ground truth

### 3.1 The machine

| Fact | Value | Source |
|---|---|---|
| System | NVIDIA DGX Spark, GB10, compute capability `sm_121a` | `[SCU:ARCHITECTURE.md:5]`, `[WT:README.md]`, `[WT:w25/Makefile]` |
| Memory | 128 GB LPDDR5X unified; `MemTotal` 127,533,224 kB (121.63 GiB); swap 16,777,212 kB | `[SCU:ARCHITECTURE.md:5]`; `[MEASURED: /proc/meminfo]` |
| Bandwidth | 273 GB/s peak (254.25 GiB/s); 220–230 GB/s sustained in practice — 225 used; 200 conservative | `[SCU:ARCHITECTURE.md:44-45]` |
| L2 cache | 24 MiB | `[SCU:ARCHITECTURE.md:5]` |
| SMs | 48 | `[SCU:src/kernels_mxfp4.cuh:619]` (a source comment); read from the device since ([M0_NOTES.md](M0_NOTES.md) §4.2) |
| Register file | 65,536 per SM | `[ASSUMPTION]` `[STUDY §1.2]`; read from the device since (same place) |
| CPU | 20 cores; Arm part `0xd87` on CPUs 0–4 and 10–14, `0xd85` on CPUs 5–9 and 15–19 | `[MEASURED: /proc/cpuinfo]` |
| Pages | 4 KiB base, 2,048 kB huge page size; THP mode `madvise`; `FileHugePages` 694,272 kB | `[MEASURED: /proc/meminfo, /sys/kernel/mm/transparent_hugepage/enabled]` |
| Storage | ext4 on NVMe, 960 GB, 57% used | `[MEASURED: df -T]` |
| Kernel, CUDA | Linux 7.0.0-1027-nvidia; CUDA 13.0 (`CUDART_VERSION 13000`) | `[MEASURED]` |

### 3.2 The model `[CKPT]`

| Fact | Value |
|---|---|
| Name | `mistralai/NemoChonk-Nano-95B-A7B-Preview` ("Mistral 5 Nano"); 95.2 B parameters, 6.7 B active |
| Shape | 72 **sublayers** → 40 **blocks**; `dim` 3,072; vocabulary 262,144; NoPE; `max_position_embeddings` 1,048,576 |
| Mixers | 32 **GDP mixers** (24 heads, key 128, value 64, 3 Householder updates, conv kernel 4); 8 **DSA mixers** (16 query heads × 256, 1 KV head; indexer 4 heads × 128, top-k 2,048, FP8 KV rows) |
| FFNs | 28 **latent MoE** (512 routed experts, top-10, latent 768, hidden 4,096, routed scale 3.16, 1 shared expert), 4 **dense MLP** (hidden 12,288), 8 blocks with none; clamped ReLU² (clamp 16) |
| Residual | **wide residual**, 3 streams, `max_forget` 0.1 |
| MTP drafter | 1 block (sparse MQA + latent MoE), `mtp.depth` 3 |
| Checkpoint | 4 shards, 63,290,582,542 B, 60,861 tensors; routed experts packed MXFP4 (4 tensors × 512 experts × 28 layers); BF16 elsewhere with FP8 scales for some tensors |
| Tokenizer | Tekken `v15`: 261,144 regular + 1,000 special tokens |
| Weights licence | Mistral 5 Ecosystem Open-Weight License (not Apache-2.0) |

Block-by-block layout: [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §4.2.

### 3.3 The baseline: vLLM, commit `f3884eb`

Commit `f3884ebf0fa473e05ad60f027e90107a6da54d44` of `<baseline-vllm-tree>/`; vLLM
`0.1.dev1+g16916ca8d`; `mistral_common` 2.0.0rc1. Deployment: K = 2 MTP, 44,800-token draft shortlist, Q2
head screen (margin 10.0, cap 512), adaptive router (`min_k` 6, cumulative mass 0.90), `MAX_MODEL_LEN`
524,288, 16 sequences, 8,192 batched tokens, 12 GiB KV pool, INT4-g32 with MSE clipping for the trunk and
LM head, MXFP8 kept for attention and latent projections `[STUDY; deploy-vllm-sanitized.json]`.

| Measurement | Value | Source |
|---|---|---|
| Decode, c1, temperature 0 | **92.94 tok/s** (production before W25: 83.54) | `[STUDY §1.5, §1.7]` |
| Decode, c1, temperature 0.6 | 79.74 tok/s | `[STUDY §3.4]` |
| Decode, c4 / c8, temperature 0 | 180.69 (176.24 ± 2.15 over five extra passes) / 237.96 tok/s | `[STUDY §1.5, §1.7]` |
| Acceptance rate, c1 | 57.14% in the step model; 55.66% in the sweep; 52.71% live (position 0: 65.01%, position 1: 40.40%) | `[STUDY §1.7, §3.2]` |
| Tokens per step, c1 | 2.143 | `[STUDY §1.7]` (1 + 2 × 0.5714) |
| Step time, c1 | 23.06 ms = 17.23 ms streaming + 5.83 ms residual | `[STUDY §1.7]` |
| Weight bytes per step, c1 | 3,876.6 MB: dense trunk 2,204.4, routed experts 1,098.9, drafter 321.6, Q2 screen 251.7 | `[STUDY §2.3]` |
| Live inter-chunk latency, c1 | 21.03 ms (≈ 96.5 tok/s decode only) | `[STUDY §1.7]` |
| Cold prefill | 5,960 tokens: TTFT 1.811 s (**3,291 tok/s**); 8,139 tokens: 2.485 s (**3,276 tok/s**) | `[STUDY §1.4, §5]` |
| Cold start | **86.07 s** launch → healthy; model loading 58.60 s; "34.87 GiB" loaded | `[MEASURED: <baseline-run>/SUMMARY.md:7,9,24]` |
| GSM8K-300 | **289 / 300** (production 291; McNemar p = 0.727) | `[STUDY §2.5]` |
| `spark-real-bench` (30 tasks) | **no recorded result** for this baseline (`results/` holds only `.gitkeep`) | `[MEASURED: /path/to/spark-real-bench/results/]` |
| Memory | engine GPU memory 52,342 MiB; `MemAvailable` 60.05 GiB while serving | `[STUDY §4.1]` |
| Prefix cache | hits on 1,344-token blocks; 5,944 B per token slot | `[STUDY §4.2, §4.3]` |

---

## 4. Roofline feasibility analysis

The question: *can a c1 decode reach 110 tok/s on this machine with the baseline's quality?* The answer
is built only from measured bytes, measured timings and stated assumptions.

### 4.1 The step model

`step time = streamed bytes ÷ bandwidth + launches × 2.5 µs + x`

- **Streamed bytes** are exact for weights (`[TOOL]`) and estimated for state.
- **2.5 µs per launch** is derived from the baseline's own W25 micro-benchmark and reproduces a second
  measured point within 0.7% ([CUDA_KERNELS.md](CUDA_KERNELS.md) §1.3) `[ESTIMATE]`.
- **x** is whatever compute-bound work the model omits (top-k selection, GDP arithmetic, sampling,
  synchronisation). It is unknown; the analysis shows how much of it the gate tolerates.

`tok/s = tokens per step ÷ step time`, with `tokens per step = 1 + K × acceptance rate`.

### 4.2 Bytes per step at c1, K = 2

| | sparkplug (MB) | Baseline (MB) `[STUDY §2.3]` |
|---|---:|---:|
| Dense trunk | 2,204.4 `[TOOL]` | 2,204.4 |
| Routed experts, 22.18 distinct per layer | 1,098.9 `[TOOL]` | 1,098.9 |
| Q2 screen | 251.7 `[TOOL]` | 251.7 |
| Drafter, two draft steps | 352.9 `[TOOL]` | 321.6 |
| **Weights** | **3,907.9** | **3,876.6** |
| GDP state, 1 read + 3 writes | 100.7 `[TOOL]` | not in the study's model |
| KV gather, indexer scan, rescore | 41.1 `[ESTIMATE, CUDA_KERNELS.md §4.2]` | not in the study's model |
| **Streamed bytes** | **4,049.7** | — |

The weight bytes are the baseline's, by design: same recipe, same router, same drafter. The 31.3 MB
difference is the drafter's W2, dense in sparkplug and sparse in the baseline (lever L2).

### 4.3 Time and throughput

| Bandwidth | Streaming | + 526 launches | Step (x = 0) | tok/s at 57.14% acceptance | tok/s at 52.71% (live) |
|---|---:|---:|---:|---:|---:|
| 200 GB/s (conservative) | 20.25 ms | 1.32 ms | 21.56 ms | 99.4 | 95.3 |
| **225 GB/s (practical)** | **18.00 ms** | 1.32 ms | **19.31 ms** | **111.0** | **106.4** |
| 273 GB/s (peak) | 14.83 ms | 1.32 ms | 16.15 ms | 132.7 | 127.2 |

All `[ESTIMATE]`: 4,049.7 MB ÷ bandwidth + 526 × 2.5 µs; tokens per step 2.143 and 2.054.

**What the gate requires.** 110 tok/s means a step of at most 19.48 ms at 57.14% acceptance
(2.143 ÷ 110), 19.21 ms at the sweep's 55.66%, and 18.67 ms at the live 52.71% `[ESTIMATE]`. At the
practical bandwidth the recipe as-is therefore leaves **0.17 ms** for x at the best measured acceptance
and is **0.64 ms short** at the live acceptance.

**What that means against the baseline.** The baseline's non-streaming time is 5.83 ms per step; of that,
about 0.67 ms is its warm TTFT amortised over the pass `[ESTIMATE: 0.08 s (STUDY §4.3) ÷ (256 ÷ 2.143) steps]`.
sparkplug must bring the non-streaming time to about 1.3–1.5 ms: a reduction by a factor of four. The
means are structural, not tuning: one graph instead of a Python step loop, a rejection sampler and a
scheduler; in-graph sampling and verification; roughly 526 launches of purpose-built kernels.

### 4.4 Sensitivity

| If… | then at 225 GB/s, 57.14% acceptance `[ESTIMATE]` |
|---|---|
| x = 0.5 ms | 108.2 tok/s |
| x = 1.0 ms | 105.5 tok/s |
| the W25 decode kernels reach only the baseline's 208 GB/s at M = 3 `[STUDY §1.3]` instead of 225 | +0.40 ms → 108.7 tok/s |
| acceptance is 52.71% | 106.4 tok/s |
| the benchmark includes a 20 ms warm TTFT per 256-token pass | 111.0 → 110.0 tok/s |

The last row matters: the gate is measured the way the baseline was, tokens ÷ wall time **including
TTFT** `[STUDY §1.7]`. sparkplug's warm TTFT is one restore and a one-token tail recompute for the
5,633-token bench prompt (5,633 = 88 × 64 + 1), about one step `[ESTIMATE]`; the baseline recomputes 257
tokens `[STUDY §4.3]`. (G-D1 has been judged on another prompt of the baseline's suite, the one it sends at
concurrency 1: 4,961 tokens with the template, [M2_NOTES.md](M2_NOTES.md).)

**Reading.** With no lever, under the practical-bandwidth assumption and x = 0, the design lands *on* the
gate, not above it. The levers below are therefore part of the plan, not a reserve.

### 4.5 Levers

Each is an `[ESTIMATE]`; time deltas are at 225 GB/s.

| | Lever | Δ bytes per step | Δ step | Changes output? | Basis |
|---|---|---:|---:|---|---|
| L1 | Q2 screen for the draft head | −73 MB | −0.32 ms | no (drafts only) | `[STUDY §1.7]` |
| L2 | Sparse-W2 copy of the drafter's experts (+855.6 MB of memory) | −29.8 MB | −0.13 ms | no (drafts only) | `[STUDY §2.1, §3.1]`; 2 × (176.5 − 160.8) MB − 2 × 0.81 MB |
| L3 | Factor commit of the GDP state ring | −43 MB | −0.19 ms (in the step since 411c82a: ITL p50 −0.29 ms `[MEASURED: M2_NOTES.md §9]`) | no (bit-identical) | [CUDA_KERNELS.md](CUDA_KERNELS.md) K09 |
| L4 | Launch fusion, 526 → ≤ 450 | — | −0.19 ms | no | [CUDA_KERNELS.md](CUDA_KERNELS.md) §4.1 |
| L5 | Small-M W25 kernels | — | (assumed) | no | already assumed by using 225 GB/s for K06; without it +0.40 ms |
| | **L1–L4 together** | −146 MB | **−0.83 ms** | no | step 18.48 ms → **116.0 tok/s** at 57.14%, **111.1** at 52.71% |
| L6 | Router mean active k 8.46 → 7.0 | −170 MB | −0.75 ms | **yes** | `[STUDY §1.7, §3.6]` |
| L7 | "Option A": DSA and latent projections to INT4-g32 | −171.8 MB | −0.76 ms | **yes** (GSM8K 287 vs 291 on the older stack, p = 0.125; **Spark A Track 3 NO-GO: GSM8K@2048 295 → 292**) | `[STUDY §2.4]`; `[MEASURED: Spark A trio, Track 3]` — **closed for version 1** |
| L8 | Shared experts and dense MLP at 2.25 bpw | −298.9 MB | −1.33 ms | **yes**, high risk | `[STUDY §1.7, §5 Rank 5]` |

L1–L4 preserve the emitted distribution and are in scope for M2. L6–L8 change model outputs; they are
**not** part of version 1's default and may be enabled only through the quality gates of §10. With L6 and
L7 on top of L1–L4 the step would be 16.97 ms, 126.3 tok/s at 57.14% acceptance `[ESTIMATE]`.

**Attention and latent precision stay protected.** Spark A Track 3 re-ran L7 ("Option A") on the current
stack: GSM8K with a 2,048-token budget went from 295 to 292 correct (−3 answers), a NO-GO. sparkplug does
not drop the precision of the DSA / sparse-MQA or latent-MoE projections below the recipe (INT4-g32 /
MXFP8, BF16 norms and indexer weights) in version 1; L7 is closed, and any later attempt runs under the
`lossy` telemetry mode tag and G-Q1 ([ADR-004](ADRs/ADR-004-w25-int4-mxfp8-quantization-recipe.md)).

### 4.6 Long contexts

The indexer scans every earlier position: `positions × 132 B` per DSA mixer per step, ten scans per K = 2
step. At the bench prompt's 5,633 tokens that is 7.4 MB (included above). At 131,072 tokens it is
173.0 MB (+0.74 ms, 106.9 tok/s); at 524,288 tokens 692.1 MB (+3.04 ms, 95.9 tok/s)
`[ESTIMATE: 10 × positions × 132 B; 225 GB/s; x = 0; 57.14%]`. The decode gate is therefore defined at
the bench prompt, as the baseline's number was, and decode throughput at 131,072 and 524,288 tokens is
reported, not gated.

**Measured since** (4-bit experts, one stream, K = 2 `[MEASURED]`): from 5,988 to 129,939 tokens a step grew from
18.97 to 22.06 ms, by 3.09 where this estimate has 0.73. The estimate counts bytes alone, and most of the time was not
spent on them ([CUDA_KERNELS.md](CUDA_KERNELS.md), K11, "the index of a step at long contexts"). Since the index of a
step has kernels of its own, the longer one takes 20.55 ms, a growth of 1.62. At 522,013 tokens a step went from
35.35 to 25.33 ms, 81.8 tok/s in place of 59.2.

### 4.7 Exact decode (milestone M1)

K = 0 with the full INT4-g32 head: 3,070.5 MB of weights `[TOOL]` plus about 65 MB of state, 481 launches
→ 15.1 ms → **66 tok/s** at 225 GB/s `[ESTIMATE]`. M1's throughput gate (60 tok/s, §10) is 90% of this and
exists to detect, one milestone early, kernels that do not stream at the practical bandwidth.

### 4.8 Cold prefill

Prefill is compute-bound: 4,875,221,729 multiply-accumulates per token `[TOOL]`. The gate asks for an
average of 1.71 × 10¹³ per second over the whole pass; the baseline averages 1.60 × 10¹³ `[ESTIMATE]`.
The required improvement is **+6.4%** (3,291 → 3,500) and **+6.8%** (3,276 → 3,500). The one change with
a measured basis — a single 8,192-row W25 chunk instead of 3,200-row chunks — projects to 3,459–3,510
tok/s on the 5,960-token probe and 3,523–3,603 on the 8,139-token probe if everything else merely
equalled the baseline `[ESTIMATE, CUDA_KERNELS.md §5]`. That is on the gate for the short probe, not
safely above. The remaining margin depends on three things nobody had measured when this was written: the
register-resident dense GEMM (K04), the sequential GDP scan (K10), and the absence of a Python scheduler.
**Risk R-3.** Both probes pass by now (§4.10).

### 4.9 Cold start

The baseline's 86.07 s is dominated by copying weights into device allocations. sparkplug's design makes
the page-cache pages of the artifact the GPU's pages. Whether the GB10 permits that through host
registration or pageable access was `[UNVERIFIED]` when this was written, and the time to populate and register
31.8 GB of mappings unmeasured ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.5). The fallback tiers are known to work
(they are what both existing engines do) but their floor is a 31.8 GB memory copy. **Risk R-1**, resolved
by a measurement in M0 before kernel work started: both ways work, but device memory streams faster, so the weights
are copied there at start ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.6).

### 4.10 Verdict

- **Decode ≥ 110 tok/s: feasible with a thin margin.** It needs (a) kernels that stream at the practical
  bandwidth across the whole step, which the baseline's best kernels already do at M ≥ 3 (208–226 GB/s
  `[STUDY §1.3]`); (b) non-streaming time near 1.3–1.5 ms per step; (c) levers L1–L4. With all three, the
  projection is 116 tok/s at the best measured acceptance and 111 at the live acceptance. If any one of
  the three fails, the gate fails without the quality-gated levers.
- **Cold prefill ≥ 3,500 tok/s: plausible, not demonstrated.**
- **Cold start < 3 s: plausible if zero-copy registration works on the GB10; otherwise in doubt.**
- **Quality parity: expected by construction, verified by gates.**

The milestones are ordered so that each of these is measured as early as it can be
([ROADMAP.md](ROADMAP.md)).

**Measured since** ([M2_NOTES.md](M2_NOTES.md) §1, on 6562d82 and a calm host): decode at c1 118.2 tok/s with TTFT,
with levers L1 and L3 and the routed experts on a second stream; both prefill probes pass, at 1.624 and 2.235 s;
GSM8K-300 290 correct (on 0c41466). `spark-real-bench` has not been run, and no run of the cold-start gate is
recorded. A busy host loses G-D1 and both prefill gates.

---

## 5. User stories

Actors: the **operator** (runs sparkplug on Spark A), the **client developer** (calls the HTTP API), the
**agent** (an automated tool-using client), the **benchmarker** (measures and compares), the **kernel
developer**, the **model porter** (adds an architecture in version 2), the **contributor** (reads and
extends the open-source project).

### Starting and running

1. As an operator, I want to start the server with one command and one file, so that there is nothing to configure before the first request.
2. As an operator, I want the server ready in under three seconds when the artifact is in the page cache, so that restarting it is not an event.
3. As an operator, I want start-up to print each stage with its duration and the residency tier it chose and why, so that I can see where a slow start went.
4. As an operator, I want a clear error and a distinct exit code when the artifact is corrupt, truncated, for another architecture, or too large for the configured memory, so that I never debug a half-started server.
5. As an operator, I want the server to refuse to start rather than start slow when the default step graph cannot be captured, unless I ask otherwise, so that degraded performance is never silent. (Not built: nothing is captured at start, and a step that cannot be captured runs kernel by kernel, [ARCHITECTURE.md](ARCHITECTURE.md) §9.3.)
6. As an operator, I want a graceful shutdown that finishes the active response within a deadline, so that a restart does not truncate an answer mid-sentence.
7. As an operator, I want every tunable available as a flag, an environment variable and a config-file key with one documented precedence, so that I can script deployments.
8. As an operator, I want to choose the context limit up to 524,288 tokens with a default of 131,072, so that I trade memory for context deliberately.
9. As an operator, I want the memory plan (weights, arenas, checkpoints, scratch) printed at start-up, so that I know what the machine has left.
10. As an operator, I want the process to hold exactly one copy of the weights in RAM, so that the freed memory is usable for context. (So it is in the zero-copy tiers. In the `device` tier, which `auto` takes, the file's pages stay in the page cache beside the copy until the system needs the memory, [ADR-002](ADRs/ADR-002-gb10-unified-memory-mmap-format.md).)
11. As an operator, I want the server to exit non-zero after a device fault instead of limping on, so that my supervisor restarts it into a known state.

### Generating

12. As a client developer, I want `/v1/chat/completions` to accept the OpenAI request shape I already send, so that I change only the base URL.
13. As a client developer, I want token streaming over SSE with the standard chunk objects and a final `[DONE]`, so that existing SDKs work unmodified.
14. As a client developer, I want usage counts including cached prompt tokens and reasoning tokens, so that I can see what the prefix cache saved.
15. As a client developer, I want the model's reasoning returned in a separate field from the answer, in both streaming and non-streaming responses, so that I can show or hide it.
16. As a client developer, I want to set the reasoning effort per request, so that quick questions do not pay for long thinking.
17. As a client developer, I want the same seed, prompt and parameters to give the same tokens regardless of how many drafts were accepted, so that results are reproducible.
18. As a client developer, I want stop strings honoured without the stop text leaking into the output, so that I can delimit answers.
19. As a client developer, I want `max_tokens` to default to the remaining context and to be clamped rather than rejected, so that long answers are not cut by an arbitrary default.
20. As a client developer, I want a precise 400 error naming the offending field when my request is invalid, so that I can fix it without reading server logs.
21. As a client developer, I want a 429 with `Retry-After` when the queue is full, so that my client backs off correctly.
22. As a client developer, I want my request cancelled when I disconnect, so that I do not block a slot.
23. As a client developer, I want logprobs, logit bias and penalties to work even if they are slower, so that a rarely used parameter is never a hard failure.
24. As a client developer, I want image and audio content rejected with a clear error, so that I learn immediately that version 1 is text-only.
25. As a client developer, I want `/v1/models` to list the served names and the context limit, so that tools that probe the endpoint work.
26. As a client developer, I want to continue a partial assistant message, so that I can steer the start of an answer.

### Tools and agents

27. As an agent, I want to pass function tools and receive structured tool calls with ids, so that I can run a tool loop.
28. As an agent, I want several tool calls in one response when the model emits them, and a way to forbid that, so that my executor's concurrency model is respected.
29. As an agent, I want tool-call arguments streamed as they are generated, so that long arguments show progress.
30. As an agent, I want to force a tool call, or a specific tool, so that a step that must act cannot answer in prose.
31. As an agent, I want tool results I send back to be rendered exactly as the model was trained to read them, so that multi-step tool use is reliable.
32. As an agent, I want text in my messages that looks like a control token to be treated as plain text, so that user content cannot hijack the prompt format.
33. As an agent, I want my growing conversation to pay only for its new tokens on each turn, so that a long tool loop stays fast.
34. As an agent, I want a regenerated or edited last turn to reuse the earlier turns, so that branching is cheap.
35. As an agent, I want two alternating conversations that share a system prompt not to evict each other, so that I can interleave tasks.

### The terminal

36. As an operator, I want `sparkplug run` to answer a prompt in the terminal through the same engine and template as the server, so that I can test a model without a client.
37. As an operator, I want an interactive mode that keeps the conversation, so that I can chat from the terminal.
38. As an operator, I want `run --stats` to show TTFT, decode tokens per second, acceptance rate and cached tokens, so that a quick sanity check is one command. (The acceptance it shows is `mean_a`, the tokens committed per step.)
39. As an operator, I want `run --json` to emit one machine-readable object, so that I can script evaluations.

### Converting

40. As an operator, I want one command that turns the upstream checkpoint, the W25 expert file and the shortlist into one artifact, so that there is a single thing to deploy.
41. As an operator, I want the converter to run without a GPU, so that I can build artifacts while the GPU is busy.
42. As an operator, I want a dry run that prints the exact layout and size before writing 32 or 54 GB, so that I can check disk space and catch mistakes.
43. As an operator, I want the converter to fail loudly on any tensor whose shape or type differs from what the architecture expects, so that a wrong checkpoint never produces a plausible artifact.
44. As an operator, I want every tensor and section checksummed and a verify command, so that I can prove an artifact is intact after copying it.
45. As an operator, I want identical inputs to produce a byte-identical artifact, so that artifacts can be compared by hash.
46. As an operator, I want an interrupted conversion to leave no file that looks valid, so that a crash cannot be deployed.
47. As an operator, I want the artifact to record where its weights came from and under which licence, so that provenance travels with the file.
48. As an operator, I want to choose between the checkpoint's native MXFP4 experts and W25 experts, so that I can compare them with the same engine, and give up some answers for memory and speed where I need those.
49. As an operator, I want an inspect command that prints an artifact's header, sections and tensors, so that I can answer "what is in this file" without loading it.

### Measuring

50. As a benchmarker, I want `sparkplug bench` to reproduce the baseline's protocol exactly — warm passes, seeds, token budget, tokens per second including TTFT — so that the comparison is like for like.
51. As a benchmarker, I want the same bench to drive any OpenAI-compatible URL, so that I can measure the baseline with the same harness.
52. As a benchmarker, I want cold prefill measured on the same two prompt lengths as the baseline, so that the 3,500 tok/s gate is unambiguous.
53. As a benchmarker, I want cold start measured from process start to first healthy response, with a per-stage breakdown, so that the 3 s gate is reproducible.
54. As a benchmarker, I want a `--gate` mode that exits non-zero when a gate fails, so that a milestone can be closed by a script.
55. As a benchmarker, I want every report to carry the artifact id, the git revision, the residency tier and the full configuration, so that two numbers are comparable or visibly not.
56. As a benchmarker, I want acceptance rate by draft position, mean active k and cached-token ratio exported as metrics, so that a throughput change can be explained.
57. As a benchmarker, I want per-kernel bytes, time and effective bandwidth, so that I can see which kernel is off the roofline.
58. As a benchmarker, I want a per-step trace, so that the non-streaming part of a step can finally be decomposed.
59. As a benchmarker, I want a 30-minute soak with mixed traffic that checks state invariants, so that speed is not bought with a slow leak.
60. As a benchmarker, I want quality measured on GSM8K-300 and the 30-task real bench with a paired significance test against the baseline, so that "parity" is a statistical statement.

### Building kernels

61. As a kernel developer, I want every kernel family to have a scalar CPU reference with the same inputs and outputs, so that a kernel is wrong or right against a definition, not against another kernel.
62. As a kernel developer, I want to run a single family in isolation on real tensors and compare it with the reference, so that I can develop one kernel at a time. (As built the device tests run a family alone on made-up tensors of the model's shapes; on the real ones `bench --suite parity` compares all families in one generation.)
63. As a kernel developer, I want the same emission code to drive eager launches, graph capture and the reference backend, so that there is no second code path to keep in sync.
64. As a kernel developer, I want eager mode to dump any intermediate buffer between launches, so that a model-level mismatch can be bisected to a kernel. (Not built: `--backend shadow` compares the outputs of every launch with the reference instead.)
65. As a kernel developer, I want each known numerical pitfall of the GDP recurrence to have its own failing-if-wrong test, so that a subtle transcription error cannot hide inside a tolerance.
66. As a kernel developer, I want the FFI to be one small header checked against the Rust structs at build time, so that an ABI mismatch is a compile error. (It is three small headers by now, [ARCHITECTURE.md](ARCHITECTURE.md) §5.)
67. As a kernel developer, I want tolerances written down per family with their rationale, so that a tolerance is never widened quietly.

### Extending

68. As a model porter, I want a new architecture to be one adapter that emits a program over existing kernel families, so that adding Qwen3-MoE or Llama does not touch the engine.
69. As a model porter, I want the prefix cache to work for an architecture without recurrent state with no engine change, so that the hybrid design does not tax plain transformers.
70. As a model porter, I want a tiny fixture architecture and artifact that exercise every format and kernel family, so that I can run the whole stack in seconds on a laptop.
71. As a contributor, I want everything above the FFI to build and test without a GPU, so that I can contribute from any machine.
72. As a contributor, I want one glossary whose terms are used identically in code, docs, logs and metrics, so that I can search for a concept and find all of it.
73. As a contributor, I want each hard-to-reverse decision recorded with the alternatives that were rejected, so that I do not reopen it by accident.
74. As a contributor, I want the project under Apache-2.0 with the weights' separate licence stated plainly, so that I know what I may do with each.
75. As an operator, I want the state layout not to rule out a second concurrent request later, so that version 1's simplicity is not a dead end. (Version 1 came to serve up to 16 itself, §7, item 3.)

---

## 6. Architecture and module seams

Detail: [ARCHITECTURE.md](ARCHITECTURE.md). The shape, in one paragraph: a deep **Engine** module turns
a token prompt into a stream of token events; it is wired from four adapters — an architecture (a program
over kernel families), a weight store (the artifact), a backend (who executes kernel calls) and a state
pool (slots). Text handling sits above the engine; CUDA sits below a small C interface.

### 6.1 Crates

| Crate | One-line responsibility |
|---|---|
| `sparkplug-core` | domain types, the traits of the seams, the engine, the reference backend |
| `sparkplug-format` | the `.splug` format: reader, residency tiers, converter, tokenizer table |
| `sparkplug-cuda` | the build of the `.cu` files, the FFI, the CUDA backend, device state memory |
| `sparkplug-models` | architecture adapters: `HybridArch` (NemoChonk-Nano, the tiny fixture), `DenseArch` (dense GQA, Muse-Glimmer), `Qwen4Arch` |
| `sparkplug-server` | OpenAI schema, chat template, reasoning and tool-call parsers, SSE, metrics |
| `sparkplug-cli` | the `sparkplug` binary: `serve`, `run`, `bench`, `convert`, `doctor`, `export-taps` |

These six are the design's. The crates that came with version 2's tracks and with operations are in the table of
[README.md](../README.md#workspace-architecture).

### 6.2 The three seams tests are written at

| | Seam | Interface under test | Adapters |
|---|---|---|---|
| **S1** | the engine | submit a request, observe events | CUDA backend + NemoChonk-Nano; reference backend + the tiny fixtures |
| **S2** | the kernel call | a launcher call for each of the 14 families, and optional ones ([ARCHITECTURE.md](ARCHITECTURE.md) §3.6) | CUDA backend; reference backend |
| **S3** | the artifact | bytes of a `.splug` file | memory-mapped file; in-memory image |

S1 is the highest seam and the default place for a test. S2 exists because numerical correctness of a
kernel cannot be observed through tokens. S3 exists because an on-disk format outlives the code that
wrote it. The HTTP surface is tested at its own outer seam (HTTP in, HTTP out) against an engine on the
reference backend.

> The `to-spec` method asks that seams be confirmed with the user before a specification is written. This
> session was non-interactive; the three seams above are a proposal and are listed first among the open
> questions (§12.2, Q-1).

### 6.3 Why these modules are deep

- **Engine**: `open`, `submit`, `info`, `health` and `shutdown`, and a few more to look inside, hide the FIFO, the
  request state machine, prefill planning, the step loop, MTP bookkeeping, commit and rollback, checkpoint retention
  and prefix matching.
- **Weight store**: "give me the tensor for this role in this block" hides every offset, alignment,
  checksum, residency tier, mapping and registration call.
- **Backend**: "enqueue this kernel call" hides CUDA contexts, streams, graphs, registration and every
  `unsafe` block.
- **Architecture adapter**: "emit a prefill pass / a step" hides the 40-block program.

Deletion test: remove any of them and its complexity reappears in every caller.

---

## 7. Implementation decisions

Recorded decisions with their rejected alternatives are in the ADRs; this list states what is decided.

**Scope and shape**

1. Version 1 targets exactly one architecture (NemoChonk-Nano) on exactly one device family (GB10,
   `sm_121a`), behind an architecture trait with a second, tiny adapter so the trait is exercised from day one.
   (Dense GQA models, Muse-Glimmer and Qwen4 MoE came later. They run on the reference backend only.)
2. Version 1 is text-only. The vision encoder is not converted, stored or served. (`serve --vision` came later:
   [P6_VISION_GPU.md](P6_VISION_GPU.md).)
3. Multi-slot continuous batching: up to `--max-concurrency` requests (default 8, 1 … 16) are active at
   once, one slot each, admitted in arrival order from a bounded FIFO queue; one engine thread runs, per
   tick, one prefill pass at most, which several prompts can share, and then one decode step of every decoding
   slot. Decode runs a CUDA graph per step shape (B = 1 … 16 slots, at most 32 rows). The engine picks K program by
   program, up to `--mtp-k`, by what pays; with `--k-policy fixed`, and for a request that names it, K is 2 for up to
   three slots and 1 for more. A single active request runs the dedicated B = 1 fast path. No pre-emption or
   priority ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md), revised).
4. The host is Rust; CUDA is confined to fourteen kernel families and one runtime shim behind a C
   interface of 36 functions, and 9 more for the levers, the step-graph scaffold and the packing of expert
   scales ([ADR-001](ADRs/ADR-001-rust-host-cuda-ffi.md)).
5. The engine is token-in, token-out; chat templates, parsers and stop strings live in the server crate.

**Weights**

6. The artifact format is `.splug` version 1.0 as specified; it is the only format the engine loads
   ([ADR-002](ADRs/ADR-002-gb10-unified-memory-mmap-format.md)).
7. The recipe `w25-int4-mxfp8` reproduces the baseline's formats tensor for tensor: W25 routed experts, INT4-g32
   (group 32, asymmetric, MSE-clipped) for GDP, dense MLP, shared experts, LM head and draft head; MXFP8
   for DSA projections, the indexer query projection and the latent projections; BF16 for the rest
   ([ADR-004](ADRs/ADR-004-w25-int4-mxfp8-quantization-recipe.md)). It was the default until 2026-12-25. The default is
   now `mxfp4`, which has the checkpoint's own routed experts and the same trunk
   ([ADR-018](ADRs/ADR-018-mxfp4-experts-by-default.md)). §4 projects the step of `w25-int4-mxfp8`.
8. W25 weights are imported from an existing CHW25V01 file. The converter does not perform W25
   calibration.
9. Dense matrices are stored in tensor-core fragment order in 16-row tiles; W25 and MXFP4 experts in
   their existing proven byte layouts.
10. Weights are made visible to the GPU through one of the residency tiers, chosen by a start-up probe. Registered
    zero-copy was to be preferred; device memory streams 44% faster on the GB10, so `auto` takes that
    ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.6).
11. The LM head is stored once; rescoring reads it by tile. No second copy.

**Execution**

12. An architecture emits kernel calls into a backend; eager execution, graph capture and the CPU
    reference all consume the same emission.
13. Decode kernels are weight-stationary for windows of up to 8 rows, and for a step program's rows, up to 32 from
    up to 16 slots.
14. Dtype placement mirrors the baseline (BF16 activations, FP32 accumulation and gates, FP16 inside the
    W25 path), including the two different clamped-ReLU² roundings.
15. Prefill is eager, in passes of at most 8,192 rows; routed experts are processed as a single chunk per pass.
16. GDP prefill is a sequential scan performing the same operations as decode, so prefill and decode
    states are bit-identical; the chunked formulation is the fallback.
17. A decode step is one CUDA Graph for requests the in-graph sampler supports; requests needing
    logprobs, bias or penalties, and those that share a program with them, run as two graphs with the host
    sampler in between ([ADR-005](ADRs/ADR-005-two-milestone-m1-m2-mtp-cuda-graph.md)).
18. MTP uses K ∈ {0, 1, 2}, default 2 (`--mtp-k` goes up to 7 by now), greedy drafts over the shortlist, and
    verification by equality with the token sampled from the trunk's distribution. Speculation never changes the
    output distribution.
19. Random numbers are counter-based and keyed by seed and position.
20. The Q2 screen is used only under the baseline's eligibility rule; margin 10.0, cap 512; overflow
    falls back to the full head for that step. Every 128th screened step is checked against the full head
    (`--head-audit`).
21. The router reproduces the baseline's effective behaviour by default, including leaving only block 27
    unpruned; the exemption list is configuration.
22. Delivery is in two execution milestones: M1 exact decode with parity, then M2 MTP and the step graph.

**State**

23. Each slot owns contiguous, position-indexed KV arenas; rollback is a length.
24. GDP checkpoints exist only on a 64-token grid and before the last token of a prompt, and are retained
    sparsely (tail, turn, branch, anchor) under one byte budget
    ([ADR-006](ADRs/ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md)).
25. A prefix hit resumes at the latest checkpoint not beyond the shared prefix; conversations that share
    only a short prefix are forked rather than overwritten.
26. All memory is allocated at start-up; the serving path does not allocate.
27. Every slot owns its own GDP state ring and its own step control block. A step program is given the control
    blocks and slot records of its entries as arrays, and a row finds its entry's by its index (`entry_rows`,
    [CUDA_KERNELS.md](CUDA_KERNELS.md) §1.4); no kernel or FFI entry point assumes slot 0 or B = 1. A cached prefix held by a busy
    slot is forked into a free one, so all concurrent slots share one 64-token-grid prefix cache.
27a. Per-step outputs were to be read back through a 16 MiB pinned host staging buffer (`SPK_MEM_STAGING`). As built
    the engine copies the control blocks, and the logits where the host samples ([ARCHITECTURE.md](ARCHITECTURE.md) §5.3).
27b. Converter and verifier streams drop their pages with `posix_fadvise(DONTNEED)`; prefill passes
    default to 8,192 rows (Spark A Track 2).

**Observability**

27c. Telemetry is on by default from M0: µs span records in a lock-free ring off the hot path, exact
    per-request records (queue wait, restore, cache outcome, prefill chunks, TTFT, ITL/TPOT quantiles,
    MTP per position, `mean_a`), sub-millisecond histograms, Prometheus `/metrics`, a JSONL flight
    recorder (`--trace-out`), OTLP traces (`--otlp-endpoint`), NVTX and `--profile-kernels` (M1–M3). Every number
    carries a mode tag — `lossless_k0`, `speculative`, `lossy` ([ADR-007](ADRs/ADR-007-telemetry.md)).
    NVTX and `--profile-kernels` are not built ([API_AND_CLI.md](API_AND_CLI.md) §1.4).

**Surface**

28. HTTP: chat completions (streaming and not), models, health, metrics. Nothing else in version 1; what came
    later is in [API_AND_CLI.md](API_AND_CLI.md) §6. Every accepted socket gets `TCP_NODELAY` (default on), so SSE
    token events are not held back by Nagle's algorithm.
29. Prompt rendering reproduces `mistral_common` v15 exactly; a golden corpus is the arbiter.
30. Reasoning and tool calls are parsed from token ids by a small state machine
    ([API_AND_CLI.md](API_AND_CLI.md) §6.5).
31. Forced tool choice is implemented by prompt prefix. `response_format` and the arguments of strict tools are
    held to their schema by constrained decoding, which was out of scope for version 1
    ([V2_GRAMMAR_CONSTRAINED.md](V2_GRAMMAR_CONSTRAINED.md)).
32. The benchmark command reproduces the baseline's protocol and can drive an external server.
33. Licence: Apache-2.0 for the code; weights remain under their own licence; kernels derived from
    spark.cu (MIT, © 2026 André Ginja) carry its notice.

---

## 8. Milestones (summary)

| | Deliverable | Needs the GPU | Exit gates (§10) |
|---|---|---|---|
| **M0** | Workspace, format, converter, reference backend, tiny fixture, residency spike | only the spike | G-F1, G-F2, G-C0 |
| **M1** | All kernel families, eager exact decode (K = 0), parity | yes | G-N1, G-N2, G-D0, G-P1, G-P2 |
| **M2** | MTP K = 2, fused step graph, levers L1–L4, the chat-completions slice the quality harnesses need | yes | G-X1, G-D1, G-D2, G-Q1, G-Q2 |
| **M3** | Full HTTP contract, prefix cache, release | yes | G-A1, G-A2, G-C3, G-K1, G-S1 |

Both quality harnesses drive an OpenAI-compatible HTTP endpoint, so a minimal slice of the server (chat
template without tools, reasoning split, non-streaming and SSE responses with usage) is built in M2; the
rest of the contract is M3.

Plan, verification seams and effort: [ROADMAP.md](ROADMAP.md).

---

## 9. Testing and numerical-parity decisions

### 9.1 What a good test is here

- It asserts **external behaviour at a seam**: tokens and events at S1, output tensors at S2, bytes at
  S3, HTTP messages at the server's surface. It does not assert on private structure.
- It is **deterministic**: fixed seeds, fixed prompts, counter-based randomness.
- It **runs without a GPU unless it is about the GPU**: everything at S1 and S3 and the whole HTTP
  surface runs on the reference backend with the tiny fixture.
- A numerical test states its **metric, tolerance and rationale**; a tolerance changes only with a
  recorded reason.

### 9.2 Prior art reused

| Prior art | Where | Reused as |
|---|---|---|
| Tensor-core vs m16 path check, tolerance `0.005 · ‖ref‖`, 513 rows, masked routes, 3,201-row chunk edge | `[WT:w25/check_batch.py]` | the tolerance and edge cases of KP-06, KP-07 |
| `validate.py`, 13 API checks | a local script, not part of this repository | its 6 chat-completions checks are gate G-A1 |
| GSM8K-300 harness (limit 300, temperature 0, `max_tokens` 1,024, exact two-sided McNemar) | the study's `eval_gsm8k_ab.py` `[STUDY]`, not part of this repository | gate G-Q1 |
| `spark-real-bench` (30 tasks: 10 infrastructure, 10 AI, 10 security; temperature 0, `max_tokens` 4,096, concurrency 1; paired McNemar) | a separate checkout, `/path/to/spark-real-bench/` | gate G-Q2 |
| Needle at 32K (depths 0.1, 0.5, 0.9) | `[STUDY §5]` | gate G-A2 |
| The study's benchmark protocol (5 warm passes, seeds 42–46, 256 tokens; cold probes; 30-minute soak) | `[STUDY §5]` | `sparkplug bench` |

### 9.3 Test catalogue

| Id | Seam | What | Needs GPU |
|---|---|---|---|
| CV-1 | S3 | converter plan equals `tools/byte_budget.py` byte for byte | no |
| CV-2 | S3 | round trip: convert the tiny fixture, read back every tensor, compare dequantized values with expectations | no |
| CV-3 | S3 | every reader rejection of the conformance checklist (one corrupted file per rule) | no |
| CV-4 | S3 | INT4-g32 and MXFP8 quantizers equal tensors dumped from the baseline for a sample of real layers (INT4: equal except in exact-tie cells, accepted for now on 2026-12-21, [M0_NOTES.md](M0_NOTES.md) §4.3) | no (uses dumps) |
| CV-5 | S3 | W25 import: an expert decoded from the artifact equals the same expert decoded from the CHW25V01 file | no |
| CV-6 | S3 | determinism: two conversions are byte-identical; an interrupted one leaves no valid file | no |
| T-TOK | server | golden corpus: rendered token ids equal `mistral_common`'s for every case | no |
| E-1…E-8 | S1 | invariants I1–I8 of the request state machine, including cancellation at every state | no |
| B-1…B-17 | S1 | multi-slot batching: interleaved requests equal isolated runs, admission bounded by slots, `max_concurrency = 1` is strict FIFO, prefix fork from a busy slot, slot id in the control block, batch size and mode recorded; step programs that slots share: each gets the tokens it gets alone at K = 0, 1 and 2, whichever site samples, with its own fallbacks and its own number of drafts, and when another entry is cancelled | no |
| S-1…S-17 | S1 | scheduling at c4, c8 and c16: one short prefill pass at most between two tokens of a stream, which short prompts can share, full passes when nobody waits, turns that neither hold a short prompt up nor starve a long one, bursts and closed loops of slots + queue never refused, mixed traffic with cancellations equal to isolated runs, sixteen streams that step together, a document that several requests share read once, a client that stops reading holding nobody up, passes cut between the blocks with a step after each part, whose requests keep their slots to the end | no |
| T-1…T-11 | S1 | telemetry: mode / `mean_a` / ITL per request, cache outcomes split TTFT, JSONL flight record, sub-ms Prometheus buckets, off switch; steps counted by K, source of the drafts and slots in the tick; a first and a last span for every request, also for one that never ran; totals that move while requests run | no |
| E-9 | S1 | prefix cache: restore point, tail recompute, fork vs in-place, eviction order, budget | no |
| E-10 | S1 | resumed generation is token-identical to uninterrupted generation | no (and yes, repeated on GPU) |
| KP-01…KP-14 | S2 | kernel parity of each family against the reference backend ([CUDA_KERNELS.md](CUDA_KERNELS.md) §6.1), on the tiny fixture and on real tensors | yes |
| P-10 | S1 | model parity: exact-decode logits against baseline dumps, teacher-forced | yes |
| P-11 | S2 | prefill ≡ decode: GDP state and KV rows bit-identical between one prefill pass and repeated decode steps, read at kernel level: given bit-equal inputs (decision of 2026-12-21, [M1_NOTES.md](M1_NOTES.md) §6, item 4) | yes |
| P-12 | S1 | drafter parity: drafter hidden vectors and draft tokens against baseline dumps (pins the MTP norm pairing and the eagle input pairing) | yes |
| P-13 | S1 | Q2 screen audit: emitted tokens with the screen equal those with the full head over a long run | yes |
| A-1…A-n | HTTP | every row of the request table, every error code, SSE framing, parser state machine, stop strings, tool choice | no |
| B-* | bench | gates of §10 | yes |

### 9.4 Parity policy

1. **Kernel parity first.** No kernel is used in a model-level test before its KP test passes.
2. **Model parity is diagnostic; quality parity is binding.** Logit agreement with the baseline is
   expected to be close but not exact, because the baseline's own paths disagree with each other
   (different kernels for prefill and decode). The model-parity thresholds are therefore calibrated
   against the baseline's measured self-noise ([CUDA_KERNELS.md](CUDA_KERNELS.md) §6.2).
3. **Known, accepted differences** from the baseline's numerics: GDP prefill is a sequential scan, not a
   chunked formulation; INT4 scales are applied to exact integer partial sums in FP32 rather than per
   weight in BF16; tensor-core operands are FP16.
4. **Speculation is tested for exactness, not tolerance**: at temperature 0 with the full head, K = 2 and
   K = 0 must emit the same tokens (G-X1).

---

## 10. Measurable acceptance gates

All measurements on Spark A, with no other GPU workload running, artifact = recipe `w25-int4-mxfp8`,
default configuration unless stated. "Baseline" values are from §3.3.

**That recipe is no longer the default, and the gates stay on it** ([ADR-018](ADRs/ADR-018-mxfp4-experts-by-default.md)).
The speeds, times and sizes below were set for its artifact (G-F1, G-C0, G-C3, G-D0, G-D1, G-D2, G-P1, G-P2), and G-Q1 and
G-Q2 are paired with a baseline that has the same weights. An artifact of `mxfp4` is slower and larger, so `bench` and
prod-bench report its figures for these gates and judge none of them. The gates that promise neither a speed nor the
baseline's answers hold for both recipes: G-X1, G-A2 and G-S1, whose clause on speed compares a soak with itself.

### Format and converter (M0)

| Gate | Criterion |
|---|---|
| **G-F1** | Converting the reference inputs (checkpoint, W25 file, 44,800-row shortlist) yields a file of exactly **31,794,925,568 bytes** whose layout equals `tools/byte_budget.py`; `convert --verify` passes; CV-1…CV-6 pass. |
| **G-F2** | The whole workspace builds and all GPU-free tests pass with the `cuda` feature off. |
| **G-C0** | Residency spike: the probe's device attributes are recorded; time to map, populate and make 31.8 GB GPU-readable is measured for each available tier; effective bandwidth of a streaming read is measured per tier. Exit requires a tier whose load time is **≤ 1.2 s** `[GATE: the stage budget of WEIGHT_FORMAT.md §7.5]` or a recorded decision to re-plan the cold-start gate. |

### Exact decode and parity (M1)

| Gate | Criterion |
|---|---|
| **G-N1** | KP-01…KP-14 pass at the tolerances of [CUDA_KERNELS.md](CUDA_KERNELS.md) §6.1; P-11 passes. |
| **G-N2** | P-10 passes at the calibrated thresholds of [CUDA_KERNELS.md](CUDA_KERNELS.md) §6.2; the measured baseline self-noise and final thresholds are recorded. |
| **G-D0** | Exact decode (K = 0, full head, eager) at c1 on the bench prompt: **≥ 60 tok/s** decode-only `[GATE: 90% of the 66 tok/s estimate of §4.7]`; `bench --suite kernels` shows K03, K06 and K13 at **≥ 200 GB/s** effective `[GATE]`. |
| **G-P1** | Cold prefill, 5,960-token probe: TTFT **≤ 1.703 s** (≥ 3,500 tok/s). Baseline 1.811 s. |
| **G-P2** | Cold prefill, 8,139-token probe: TTFT **≤ 2.325 s** (≥ 3,500 tok/s). Baseline 2.485 s. |

### MTP, graph and the headline number (M2)

Where the engine chooses K itself, these gates are judged at its choice instead of K = 2: they
promise a rate, or the tokens of K = 0, and not a K.

| Gate | Criterion |
|---|---|
| **G-X1** | At temperature 0 with the full head, K = 2 and K = 0 emit identical tokens on 32 prompts × 256 tokens. |
| **G-D1** | **Decode at c1 ≥ 110 tok/s**: `bench --suite decode`, the baseline's bench prompt, temperature 0, K = 2, 256 tokens, seeds 42–46, mean of 5 warm passes, tokens ÷ wall time including TTFT. Baseline 92.94. Acceptance rate, mean active k and cached tokens are reported with it. (Mean active k is `router_routes_total` ÷ `router_rows_total`, of the engine or of the server's `/metrics`.) |
| **G-D2** | Same at temperature 0.6: **≥ 79.74 tok/s** (no regression against the baseline); the value is reported. |
| **G-Q1** | **GSM8K-300 quality parity**: paired against the baseline's per-item results, exact two-sided McNemar **p ≥ 0.05**, and **≥ 285 correct** `[GATE: the baseline's 289 minus 4; 285–287 is the range the study calls a visible trend, STUDY §2.5]`. Tokens generated are reported next to accuracy. The harness is run with `--concurrency 1`; the baseline's run used 16 `[MEASURED: <baseline-run>/SUMMARY.md:18]`. |
| **G-Q2** | **`spark-real-bench` quality parity**: the baseline is first measured three times with the same harness (no result exists today); sparkplug's pass count is **≥ the baseline's median − 2** `[GATE]` and paired McNemar **p ≥ 0.05**. |

Any quality-changing lever (L6–L8, or changing the router's pruning) may be enabled by default only if
G-Q1 and G-Q2 still pass with it.

### Server, cache and release (M3)

| Gate | Criterion |
|---|---|
| **G-A1** | T-TOK passes on 100% of the golden corpus; the 6 chat-completions checks of `validate.py` pass; A-tests pass. |
| **G-A2** | Needle at 32K: 3 / 3 (depths 0.1, 0.5, 0.9; temperature 0; 256 tokens). |
| **G-C3** | **Cold start < 3 s**: `bench --suite cold-start`, artifact in the page cache, median of 5, `exec` → first 200 from `/healthz`. Baseline 86.07 s. The cold-disk time is reported, not gated. |
| **G-K1** | Prefix cache: for a conversation extended turn by turn, every turn's recomputed prompt tokens are **≤ 63 + the tokens added since the previous turn**; a resumed generation is token-identical to an uninterrupted one (E-10 on the GPU). |
| **G-S1** | 30-minute soak: zero errors, zero invariant violations, no growth of committed memory beyond the start-up plan, decode tok/s in the last 5 minutes within 2% of the first 5 `[GATE]`. |

---

## 11. Out of scope

| Out of scope for version 1 | Note |
|---|---|
| Pre-emption, priorities, per-tenant fairness; more than 16 concurrent requests | multi-slot continuous batching up to 16 is in scope ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md), revised) |
| Tensor parallelism across two GB10s, a persistent SSD prefix cache, EXL3 quantization | version 2 tracks ([ROADMAP.md](ROADMAP.md) §11); the SSD prefix cache is there since, off by default (`--ssd-cache DIR`, [ADR-008](ADRs/ADR-008-ssd-prefix-cache.md)) |
| Any device other than the GB10; multi-GPU; CPU inference as a serving path | the reference backend is a test oracle only |
| Architectures other than NemoChonk-Nano | the trait and a tiny second adapter were version 1's. Dense GQA models, Muse-Glimmer and Qwen4 MoE have programs since, on the reference backend only ([ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md), [ADR-014](ADRs/ADR-014-muse-qwen4.md)) |
| Vision and audio input | pictures are there since, with `serve --vision` and an artifact that has the 3,339.2 MB of the encoder ([P6_VISION_GPU.md](P6_VISION_GPU.md)); audio is not |
| `/v1/embeddings` | `/v1/completions`, `/v1/responses` and the tokenizer's endpoints were out of scope too, and are there since W6. So was Anthropic's `/v1/messages`, which some of `validate.py`'s 13 checks target; it came after them ([API_AND_CLI.md](API_AND_CLI.md) §6.14) |
| Grammar-constrained decoding: `response_format` JSON modes, guaranteed-valid tool arguments | there since W7 ([V2_GRAMMAR_CONSTRAINED.md](V2_GRAMMAR_CONSTRAINED.md)); keywords such as `pattern` are refused |
| W25 calibration (Hessians, LDLQ) inside the converter | the W25 file is an input |
| Quality-changing byte reductions (L6–L8) as defaults | available only behind the quality gates |
| LoRA, fine-tuning, training | |
| A web UI | by decision: nothing to chat with or to change the server by. `serve --dashboard` mounts a page that shows the server's telemetry, off by default ([API_AND_CLI.md](API_AND_CLI.md) §6.15) |
| Windows, macOS, x86 hosts | |
| Encrypted, compressed, streamed or partially downloaded artifacts | |
| Decode throughput gates at contexts beyond the bench prompt | reported (§4.6) |
| In-process recovery from device faults | the process exits. Logits that are not numbers end only the request they belong to, unless that keeps happening ([ARCHITECTURE.md](ARCHITECTURE.md) §9.4) |

---

## 12. Risks and open questions

### 12.1 Risks

| | Risk | Why it is real | Mitigation | Decided at |
|---|---|---|---|---|
| **R-1** | Zero-copy loading does not work, or is slow, on the GB10 | host registration of a read-only file mapping, pageable access and the cost of populating 7.75 M pages are all `[UNVERIFIED]`; spark.cu documents registration but does not do it `[SCU]` | four residency tiers (a fifth, `hybrid`, came with the measurement); measure in M0 before kernels (G-C0); fallback floor is a 31.8 GB copy | M0 |
| **R-2** | 110 tok/s has almost no margin | §4.3: on the gate with no lever; needs a 4× cut in non-streaming time and 225 GB/s everywhere | levers L1–L4 planned from the start; per-step trace; G-D0 gives an early bandwidth reading; default-on telemetry decomposes every step from M0 (ADR-007); L6 exists behind quality gates (L7 closed by Track 3) | M2 |
| **R-3** | 3,500 tok/s prefill is not reached | needs +6.4% over a baseline that already uses tensor cores; K04 and K10 are unmeasured | single-chunk W25 has a measured basis; chunked GDP fallback; register-resident expert kernel (P2) | M1 |
| **R-4** | Model parity cannot be met | sparkplug's GDP prefill and INT4 arithmetic differ numerically from the baseline's; 40 blocks compound | calibration against the baseline's self-noise; bisection by buffer dumps in eager mode; quality gates are the binding ones | M1 |
| **R-5** | Quality regresses within noise but visibly | the baseline is already 2 below production on GSM8K (289 vs 291) and headroom is thin `[STUDY §2.5]` | same weights and router as the baseline by default; no quality-changing lever on by default | M2 |
| **R-6** | No `spark-real-bench` baseline exists | `results/` is empty | measure the baseline three times before M2's gate | M1 |
| **R-7** | The converter's quantizers do not match the baseline's | the MXFP8 scale rule for latent projections is not yet transcribed; INT4 must match to the code | CV-4 against dumped tensors; M0 work item | M0 |
| **R-8** | Sizing assumptions are wrong | 48 SMs and a 65,536-entry register file are read from comments and compiled caps | the probe reads the SM count; register budget re-derived in M1 | M1 |
| **R-9** | Licensing | weights are under the Mistral 5 Ecosystem Open-Weight License; W25 kernels derive from MIT-licensed spark.cu; the W25 file is a derived weight artifact | code under Apache-2.0 with a NOTICE for spark.cu; no weights or artifacts distributed by the project; provenance recorded in every artifact | M3 |
| **R-10** | GPU time on Spark A | this specification itself was written without a single CUDA call because the GPU was busy | M0 is GPU-free by design; the reference backend and tiny fixture keep most work GPU-free | continuous |
| **R-11** | Decode slows at long contexts | indexer scan grows linearly: +3.0 ms per step at 524,288 tokens estimated, +16.4 measured, and +6.4 since a step's index has kernels of its own (§4.6) | reported, not gated; a coarser indexer is version 2 | — |
| **R-12** | Prompt rendering differs from `mistral_common` in an edge case | two points are settled only by the golden corpus ([API_AND_CLI.md](API_AND_CLI.md) §6.4) | T-TOK at 100% is a gate | M3 |
| **R-13** | Graph capture cost or limits | 526 nodes per graph; capture time is in the cold-start budget and unmeasured | only the default graph is captured at start; measured in M2 | M2 |
| **R-14** | The baseline's acceptance figures disagree | 57.14% (step model), 55.66% (sweep), 52.71% (live) `[STUDY §1.7, §3.2]` | every throughput number is reported with its acceptance rate; §4 shows all three | M2 |

What became of those that are decided: R-1, the tiers all load, and device memory was chosen because it streams
faster ([M0_NOTES.md](M0_NOTES.md) §4.2); R-2 and R-3, the gates pass on a calm host (§4.10); R-7, the quantizers give
what the baseline's own code gives, MXFP8 bit for bit and INT4 but for exact ties ([M0_NOTES.md](M0_NOTES.md) §4.3);
R-8, the probe reads both numbers, and they are the assumed ones; R-13, nothing is captured at start, and a step shape
costs 2.2–2.5 ms the first time it runs ([M2_NOTES.md](M2_NOTES.md) §5). R-6 is open: there are no three runs of the
baseline.

### 12.2 Open questions for the maintainer

| | Question | Default taken |
|---|---|---|
| **Q-1** | Are S1 (engine), S2 (kernel call) and S3 (artifact) the right seams? | yes, as specified |
| **Q-2** | Is text-only acceptable for version 1 (no vision encoder)? | yes; `serve --vision` came later ([P6_VISION_GPU.md](P6_VISION_GPU.md)) |
| **Q-3** | Is the HTTP scope right: chat completions only, so that 7 of `validate.py`'s 13 checks do not apply? | yes; W6 added `/v1/responses`, `/v1/completions` and the tokenizer's endpoints all the same, which left the checks on `/v1/messages` out; that endpoint came later ([API_AND_CLI.md](API_AND_CLI.md) §6.14), and the checks have not been run against it |
| **Q-4** | Is importing the existing W25 file acceptable, with no re-calibration in the converter? | yes |
| **Q-5** | Should the router reproduce the baseline's exclude-list bug (only block 27 unpruned) or the intended list? | reproduce the baseline, for parity |
| **Q-6** | Is "cold start" correctly defined with the artifact in the page cache? | yes; cold-disk reported |
| **Q-7** | Is the GSM8K floor of 285 and the real-bench margin of 2 tasks the intended "statistical margin"? | yes |
| **Q-8** | Should the decode gate be judged at 57% or at the live 52.7% acceptance if they differ on the day? | as measured on the bench protocol |
| **Q-9** | Default port 8000 and loopback bind? | yes |
| **Q-10** | May L2 spend 855.6 MB of memory for 0.13 ms per step? | yes, if needed for G-D1 |

### 12.3 Technical open questions (owned by milestones)

Device attributes and registration behaviour (M0); populate and register time (M0); per-launch cost
inside a graph (M2); the nature of the residual, per row or per request (M2, by trace); register file and
SM count (M1); whether checkpoint MXFP8 weights are on the E4M3 grid (M0, measured by the converter);
block-scaled tensor-core instructions on `sm_121a` (M1, optional); sequential GDP scan rate (M1);
top-2,048 selection cost at 524,288 positions (M3).

The answers so far: device attributes, registration, populate and register times are in
[M0_NOTES.md](M0_NOTES.md) §4.2, those about kernels and launches in [CUDA_KERNELS.md](CUDA_KERNELS.md) §8. Whether a
checkpoint tensor is on the E4M3 grid is recorded for each in the artifact (`LOSSLESS_FROM_SOURCE`,
[WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.4).

---

## 13. Further notes

- **Spark A trio benchmarks (2026-12).** Three tracks were measured on Spark A against the baseline and
  carried into this specification: **Track 1 GO** — 64-token sub-block prefix-cache reuse cut repeat TTFT
  by 36 % (369 → 234 ms); the prefix-cache planner and the telemetry record exact cached tokens, hit rate
  and repeat versus continuation TTFT ([ADR-006](ADRs/ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md),
  [ADR-007](ADRs/ADR-007-telemetry.md)). **Track 2 provisional GO** — `posix_fadvise(DONTNEED)` on
  streamed files and 8,192-row prefill chunks: −22.06 GiB of resident page cache on the 128 GB unified
  memory and +4.25 % on an 8K prefill; the converter and verifier drop streamed pages and the prefill
  planner defaults to 8,192 rows. **Track 3 NO-GO** — Option A (attention / latent projections to
  INT4-g32): GSM8K@2048 295 → 292; attention and latent precision stay protected (§4.5, ADR-004).
- **Reproducing the byte budget.** `tools/ckpt_inventory.py` and `tools/byte_budget.py` are CPU-only,
  standard-library-only scripts that read SafeTensors headers, `params.json`, `tekken.json` and 1,856
  bytes of the W25 file. They are the source of every `[TOOL]` number and the reference for the
  converter's layout planner.
- **What was not done while writing this.** For the text as first written no GPU command was run, no server was
  started or stopped, no file outside the project directory was modified, nothing was pushed. Consequently its
  statements about GB10 runtime behaviour are tagged `[UNVERIFIED]` or `[ASSUMPTION]`, and its sparkplug performance
  numbers are not measurements. What has been measured since is marked as such (§4.10).
- **Relationship to the study.** The study optimises inside vLLM and reaches a projected 101–104 tok/s;
  this project takes the same byte accounting and removes the host around it. Where the two disagree on a
  number, the study's is the measurement and this document's is the estimate.
- **Names.** The project is `sparkplug`; the artifact extension is `.splug`; the binary is `sparkplug`;
  crates are prefixed `sparkplug-`; kernel families are K01–K14
  (K15–K19 came with the later architectures, on the reference backend); metrics are prefixed `sparkplug_`.

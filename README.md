# sparkplug

**A single-user, ultra-low-latency inference engine for the NVIDIA DGX Spark — Rust host, minimal CUDA,
one binary, one file.**

sparkplug runs one model for one person as fast as a GB10's memory bus allows. It targets
`NemoChonk-Nano-95B-A7B` on the DGX Spark (GB10, `sm_121a`, 128 GB LPDDR5X unified memory) and nothing
else: no general-purpose scheduler, no Python, no framework — a memory-mapped weight file whose bytes
are already in the order the kernels read them, a decode step replayed as CUDA graphs, multi-slot
continuous batching for a single user's concurrent requests, and an OpenAI-compatible HTTP server in
front.

> **Status (2026-12-22): the tok/s and TTFT gates of M1 and M2 pass on a DGX Spark** whose CPUs are not busy
> with other work (they share the memory with the GPU). Measured with the stock model
> ([docs/M2_NOTES.md](docs/M2_NOTES.md)):
>
> - one stream, temperature 0: **118.2 tok/s** including TTFT (gate 110, baseline 92.94);
> - cold prefill of 5,960 tokens: TTFT 1.624 s (gate 1.703 s, baseline 1.811 s);
> - through the server, on different prompts: 250 tok/s in all for 4 streams, 346 for 8 and 365 for 16;
> - GSM8K-300: 290 correct against the baseline's 289 (on an earlier commit, 4c5d14a).
>
> Still owed are the two comparisons that need new runs of the baseline (model parity, `spark-real-bench`),
> the bandwidth clause of one M1 gate, and four of M3's five gates. [docs/ROADMAP.md](docs/ROADMAP.md) has the
> state of every milestone. Figures below that are tagged `[ESTIMATE]` are the projections the design
> started from. Start with [docs/SPEC.md](docs/SPEC.md).

---

## Why

On a DGX Spark, single-stream decoding of a 95B-parameter MoE is limited by how many weight bytes each
step pulls across the memory bus: 273 GB/s on paper, about 225 GB/s in practice
([SPEC §3.1](docs/SPEC.md)). The best current stack on this machine — a vLLM fork with 2.25-bit routed
experts, "W25 v3", commit `f3884eb` — has been measured carefully:

| Baseline (vLLM W25 v3) | | |
|---|---:|---|
| Decode, one stream, temperature 0 | **92.94 tok/s** | measured; 23.06 ms per step |
| …of which streaming weights | 17.23 ms | 3,876.6 MB per step (the study's step model) |
| …of which everything else | 5.83 ms | Python step loop, sampler, scheduler, launches (the study's step model) |
| Cold prefill | **3,291 tok/s** | measured; 5,960-token prompt, TTFT 1.811 s |
| Cold start | **86.07 s** | measured; launch → healthy |
| Prefix-cache granularity | 1,344 tokens | measured; 672 tokens recomputed per turn on average follows from it |

Sources: [SPEC §3.3](docs/SPEC.md), which cites the study and the log each number comes from. The split
of the step into streaming and everything else is a model fitted to end-to-end numbers — no per-kernel
trace of the baseline's decode step exists.

A quarter of every decode step is not memory traffic. sparkplug keeps the baseline's weights, router and
drafter — so the bytes per step and the model's outputs stay the same — and removes the host around
them.

## Targets

Gates for version 1, each against the baseline above ([SPEC §10](docs/SPEC.md)):

| | Baseline | sparkplug gate |
|---|---:|---:|
| Decode at c1 | 92.94 tok/s | **≥ 110 tok/s** |
| Cold prefill | 3,291 / 3,276 tok/s | **≥ 3,500 tok/s** |
| Cold start | 86.07 s | **< 3 s** |
| Quality | GSM8K-300: 289 / 300 | **parity** on GSM8K-300 and on the 30 tasks of `spark-real-bench` |

## The roofline, in six lines

```
step time   = streamed bytes ÷ bandwidth + launches × 2.5 µs + x
streamed    = 4,049.7 MB      (weights 3,907.9 + state 141.8)                  K = 2
launches    = 526             → 1.32 ms
step        = 4,049.7 MB ÷ 225 GB/s + 1.32 ms = 19.31 ms                       x = 0
tok/s       = 2.143 tokens per step ÷ 19.31 ms = 111.0                         57.14% acceptance
with L1–L4  = 18.48 ms → 116.0 tok/s   (111.1 at the live acceptance of 52.71%)
```

All `[ESTIMATE]`; derivation, sensitivity and the levers L1–L4 are in [SPEC §4](docs/SPEC.md).

The honest reading: **110 tok/s is feasible with a thin margin.** The design lands on the gate, not
comfortably above it; it needs kernels that stream at 225 GB/s across the whole step and a non-streaming
cost four times smaller than the baseline's. Cold prefill has since met its gate. Zero-copy works on the
GB10 but streams at about 162 GB/s, so the weights are copied into device memory at start-up and the engine
is ready in 1.80–1.91 s ([M0_NOTES.md](docs/M0_NOTES.md) §4). The specification says what is unknown in each
place and orders the work so that each unknown is measured as early as possible.

## How

- **One file, already laid out.** `sparkplug convert` turns the upstream SafeTensors checkpoint, the W25
  expert file and the draft shortlist into one `.splug` artifact of 31,794,925,568 bytes: 2 MiB-aligned
  sections, 4 KiB-aligned tensors, weights pre-tiled in the order the kernels consume them. Loading is
  `mmap` plus one copy into device memory — no parsing, no quantizing. The zero-copy tiers of `--residency`
  skip the copy and stream slower.
  → [WEIGHT_FORMAT.md](docs/WEIGHT_FORMAT.md), [ADR-002](docs/ADRs/ADR-002-gb10-unified-memory-mmap-format.md)
- **The baseline's recipe, byte for byte.** W25 routed experts at 2.25 bpw, INT4-g32 and MXFP8 for the
  dense trunk and the head; pure MXFP4 as a secondary recipe.
  → [ADR-004](docs/ADRs/ADR-004-w25-int4-mxfp8-quantization-recipe.md)
- **14 kernel families, one launcher each.** A decode step is a fixed program over them, about 600 kernel
  launches at K = 2 (526 in the design), captured as CUDA graphs the first time its shape runs and replayed
  after that.
  → [CUDA_KERNELS.md](docs/CUDA_KERNELS.md)
- **Speculation that cannot change the answer.** A multi-token-prediction drafter proposes K = 2 tokens;
  the trunk verifies them by equality with its own sampled token, inside the graph.
  → [ADR-005](docs/ADRs/ADR-005-two-milestone-m1-m2-mtp-cuda-graph.md)
- **A prefix cache built for a hybrid model.** Position-indexed KV rows plus sparse checkpoints of the
  recurrent state on a 64-token grid: a follow-up turn recomputes at most 63 tokens plus what is new.
  Context up to 524,288 tokens, 131,072 by default.
  → [ADR-006](docs/ADRs/ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md)
- **Multi-slot continuous batching with a B = 1 fast path.** Up to `--max-concurrency` requests
  (default 8, 1 … 16) decode together, one slot each: up to 8 slots share one step program, captured as a
  CUDA graph per batch size, with K = 2 drafts a slot for up to three slots and one draft for more.
  Concurrent slots share one 64-token prefix cache. A lone
  request runs the dedicated full-step graph with K = 2, so the c1 number pays nothing for batching.
  → [ADR-003](docs/ADRs/ADR-003-strict-c1-v1-fifo.md) (revised)
- **Telemetry on by default, from M0.** µs span records in a lock-free ring off the hot path, exact
  per-request records (TTFT by cache outcome, ITL/TPOT p50/p95/p99, MTP acceptance by position,
  `mean_a`), sub-millisecond Prometheus histograms, a JSONL flight recorder (`--trace-out`), OpenTelemetry
  traces (`--otlp-endpoint`), and a mode tag (`lossless_k0` / `speculative` / `lossy`) on every number.
  → [ADR-007](docs/ADRs/ADR-007-telemetry.md), [Grafana dashboard and alerts](deploy/observability/README.md)

## Architecture

```
  HTTP clients ──►  sparkplug-server   OpenAI schema · chat template · parsers · SSE
  terminal     ──►  sparkplug-cli      serve · run · bench · convert
                          │  Engine: token prompt in, token events out            seam S1
                    sparkplug-core     engine · slots · batch step · prefix cache · telemetry
                                       traits · reference backend (CPU oracle)
            ┌─────────────┼──────────────────────┐
     sparkplug-models   sparkplug-format      sparkplug-cuda                      seam S2
     NemoChonkNano      .splug · converter    build.rs · 14 kernel families · extern "C"
     TinyFixture        Tekken tokenizer      43 C functions in two headers
                              │  .splug file                                      seam S3
```

A Rust workspace: the six crates above, the version 2 tracks and the tools. Everything above the C headers
builds and tests without a GPU, against a scalar reference backend and a tiny synthetic model; CUDA is
confined to one crate.
→ [ARCHITECTURE.md](docs/ARCHITECTURE.md), [ADR-001](docs/ADRs/ADR-001-rust-host-cuda-ffi.md)

## Quickstart

> The commands below run today, on a build with the `cuda` feature ("What runs today").
> [API_AND_CLI.md](docs/API_AND_CLI.md) specifies the whole interface; its §1.4 lists the flags that are not
> built.

Convert once (CPU only):

```
sparkplug convert --from-safetensors ~/hf/nemochonk-nano \
    --w25 ~/spark-cu/moe_wht64_ldlq_225.bin --shortlist shortlist_union_fr_44800.json \
    -o nemochonk-nano.splug
```

Serve:

```
sparkplug serve nemochonk-nano.splug
```

```
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano","stream":true,
       "messages":[{"role":"user","content":"Why is single-stream decoding bandwidth-bound?"}]}'
```

Generate in the terminal, or chat there (`-i`):

```
sparkplug run nemochonk-nano.splug -p "Explain the bandwidth roofline in two sentences." --stats
sparkplug run nemochonk-nano.splug -i
```

Before a first start, ask what would stop the server on this machine, or slow it down:

```
sparkplug doctor nemochonk-nano.splug
```

Measure the gates, or the baseline with the same protocol:

```
sparkplug bench nemochonk-nano.splug --suite all --prompt-file bench-prompt.txt --gate
sparkplug bench --url http://127.0.0.1:18001 --model spark --suite decode --prompt-file bench-prompt.txt
```

### What runs today

Without a GPU: the whole workspace and its tests, on the reference backend and a tiny synthetic model.

```
cargo test --workspace
tools/ci/ci.sh          # format, clippy, the `cuda` type check and the tests, with skips as failures (tools/ci/README.md)
```

On a DGX Spark (CUDA 13, `nvcc` on the path or `CUDA_HOME` set), with the kernels:

```
cargo build --release -p sparkplug-cli --features cuda
cargo test --release -p sparkplug-cuda --features cuda          # kernel parity on the device
target/release/sparkplug convert --from-safetensors <checkpoint-dir> --w25 <moe_wht64_ldlq_225.bin> \
    --shortlist <shortlist_union_fr_44800.json> -o nemochonk-nano.splug     # verifies what it wrote
target/release/sparkplug run nemochonk-nano.splug -p "Why is the sky blue?" --temperature 0 --stats
target/release/sparkplug bench nemochonk-nano.splug --suite decode     # also: kernels, residency
target/release/sparkplug bench nemochonk-nano.splug --suite parity --residency registered
```

Measured numbers and what is still missing: [docs/M2_NOTES.md](docs/M2_NOTES.md), and for M1
[docs/M1_NOTES.md](docs/M1_NOTES.md).

Two CPU-only, standard-library-only scripts read file headers and reproduce every byte count in the
specification, and a third checks the converter's quantizers against the baseline's own code (CV-4):

```
python3 -I tools/ckpt_inventory.py <checkpoint-dir>
python3 -I tools/byte_budget.py <checkpoint-dir> --w25 <moe_wht64_ldlq_225.bin>
<venv>/bin/python -B tools/cv4_baseline_quant.py …   # torch, numpy, safetensors and a baseline source tree; usage in its header
```

The [Kernel Lab](docs/KERNEL_LAB.md) (`tools/kernel_lab`) looks at the CUDA kernels without a GPU: registers and
spills against a budget, shared memory by rows, the launches and bytes of a step, and where a traced step's
time went.

[prod-bench](tools/prod_bench/README.md) measures any OpenAI-compatible server, `sparkplug serve` or the
vLLM baseline, with the W25 v3 protocol (decode at c1/c4/c8, GSM8K-300, Needle 32K) and reports the gates
of SPEC §10. It is a standalone Rust binary, and its tests run CPU-only against a mock server:

```
cargo build --release -p prod-bench
target/release/prod-bench suite --url http://127.0.0.1:8000 --gsm8k-dataset <test.jsonl> --out-dir results/sparkplug --gate
```

## Documentation

| Document | What it settles |
|---|---|
| [docs/SPEC.md](docs/SPEC.md) | Master specification: problem, ground truth, roofline analysis, user stories, decisions, tests, gates, risks, open questions |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Crates, traits, the C interface, memory plan, state machines, prefix cache, the decode step |
| [docs/WEIGHT_FORMAT.md](docs/WEIGHT_FORMAT.md) | The `.splug` format byte by byte, tensor formats, zero-copy loading, the converter, the exact byte budget |
| [docs/CUDA_KERNELS.md](docs/CUDA_KERNELS.md) | The 14 kernel families, the step as a kernel program, streamed bytes, parity tolerances |
| [docs/API_AND_CLI.md](docs/API_AND_CLI.md) | `serve`, `run`, `bench`, `convert`, `doctor`; the HTTP contract; prompt rendering; metrics; errors |
| [docs/SDK.md](docs/SDK.md) | Using the server from Python: the client in `sdk/python`, its examples, what differs from OpenAI's API |
| [docs/OPS_DEPLOY.md](docs/OPS_DEPLOY.md) | `sparkplug serve` as a systemd service on a DGX Spark; operating it; benchmarking it against the baseline with prod-bench |
| [docs/GLOSSARY.md](docs/GLOSSARY.md) | The project's vocabulary |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Milestones M0–M3, work items, exit gates, effort estimate |
| [docs/V2_IDEAS.md](docs/V2_IDEAS.md) | What could follow version 1, ranked by tok/s and utility on two DGX Sparks |
| [docs/M0_NOTES.md](docs/M0_NOTES.md), [docs/M1_NOTES.md](docs/M1_NOTES.md), [docs/M2_NOTES.md](docs/M2_NOTES.md), [docs/M3_SERVER_NOTES.md](docs/M3_SERVER_NOTES.md) | What was built, what was measured, every deviation from the documents above |

Decision records:

| | |
|---|---|
| [ADR-001](docs/ADRs/ADR-001-rust-host-cuda-ffi.md) | Rust host, CUDA kernels behind a small C interface |
| [ADR-002](docs/ADRs/ADR-002-gb10-unified-memory-mmap-format.md) | A dedicated memory-mapped format for unified memory |
| [ADR-003](docs/ADRs/ADR-003-strict-c1-v1-fifo.md) | Multi-slot continuous batching with a dedicated B = 1 fast path (revised; was strict c1) |
| [ADR-004](docs/ADRs/ADR-004-w25-int4-mxfp8-quantization-recipe.md) | Default recipe: W25 experts, INT4-g32 and MXFP8 trunk |
| [ADR-005](docs/ADRs/ADR-005-two-milestone-m1-m2-mtp-cuda-graph.md) | Exact decode first (M1), then MTP and the step graph (M2) |
| [ADR-006](docs/ADRs/ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md) | Prefix cache: positional KV plus GDP checkpoints on a 64-token grid |
| [ADR-007](docs/ADRs/ADR-007-telemetry.md) | High-precision telemetry, on by default from M0, with a mode tag on every number |
| [ADR-008](docs/ADRs/ADR-008-ssd-prefix-cache.md) | The prefix cache continued on an SSD, off by default (`--ssd-cache DIR`): a conversation resumes after a restart |
| [ADR-009](docs/ADRs/ADR-009-tp2-connectx7-gpu-rdma.md) | Version 2, proposed: TP = 2 over ConnectX-7 — rank views of one artifact, all-reduce inside the step graph, fallback to TP = 1 |
| [ADR-010](docs/ADRs/ADR-010-exl3-trellis-quantization.md) | Version 2, proposed: optional trellis recipes for routed experts, in half-bit steps |
| [ADR-011](docs/ADRs/ADR-011-dual-runtime-profiles-moe-dense.md) | Version 2, proposed: two runtime profiles, `moe` and `dense`, resolved once per engine (`--profile`; the CPU-side plumbing is built) |
| [ADR-012](docs/ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md) | Version 2, proposed: the GB10 roofline for 200 tok/s at c1 and the R&D plan towards it |
| [ADR-013](docs/ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) | Version 2, proposed: an EAGLE-3 3-tap drafter, dual-stream MoE ∥ mixer step graphs, L2 load hints and MXFP4-S2 expert scales (the M2 step runs dual stream and the load hints, [M2_NOTES](docs/M2_NOTES.md) §9; the drafter and MXFP4-S2 are CPU halves) |
| [ADR-014](docs/ADRs/ADR-014-muse-qwen4.md) | Version 3, proposed: Muse-Glimmer-1.5-30B under the `dense` profile, and Qwen4-35B-A3B's artifact and CPU reference (both on the CPU only) |

## Roadmap

| | Outcome | Exit gates |
|---|---|---|
| **M0** | Workspace, `.splug` format, converter, reference backend, residency measurement, telemetry core, multi-slot seams | G-F1, G-F2, G-C0 |
| **M1** | All kernel families, exact c1 decode, numerical parity, cold prefill | G-N1, G-N2, G-D0, G-P1, G-P2 |
| **M2** | MTP K = 2, full-step CUDA Graph, ≥ 110 tok/s, quality parity | G-X1, G-D1, G-D2, G-Q1, G-Q2 |
| **M3** | OpenAI-compatible server, prefix cache, cold start, release | G-A1, G-A2, G-C3, G-K1, G-S1 |

Details: [docs/ROADMAP.md](docs/ROADMAP.md).

## Not in version 1

More than 16 concurrent requests, pre-emption or priorities; tensor parallelism across two Sparks, a
persistent SSD prefix cache, EXL3 quantization, what the `dense` runtime profile executes and the
200 tok/s programme (version 2 tracks; `--profile` itself is built and labels every number, and the SSD
prefix cache is built behind `--ssd-cache`); any device other than the GB10; architectures other than NemoChonk-Nano
(the `ModelArch` trait is there for Qwen3 MoE and Llama later); vision input; a web UI; endpoints beyond
chat completions, models, health and metrics. Full list: [SPEC §11](docs/SPEC.md).

## Licence

Code and documentation: **Apache-2.0** — see [LICENSE](LICENSE).

- Model weights are not part of this project and are not distributed with it. `NemoChonk-Nano` is under
  the Mistral 5 Ecosystem Open-Weight License; a `.splug` artifact is a derivative of those weights and
  stays under that licence.
- The W25 expert format and the kernels that read it derive from [spark.cu](https://github.com/andginja/spark.cu)
  (MIT, © 2026 André Ginja); files derived from it will carry its notice.

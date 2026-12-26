# sparkplug

**High-throughput, low-latency LLM inference engine for the NVIDIA DGX Spark (GB10, `sm_121a`) — Rust host, minimal CUDA, single binary, single-file `.splug` weights.**

`sparkplug` runs released open-weight checkpoints with zero-KL engine-side optimizations: a memory-mapped `.splug` weight layout ordered for kernel streaming, full-step CUDA Graphs, Multi-Token Prediction (MTP) speculative decoding, prefix caching, and an OpenAI-compatible HTTP server with a zero-dependency Python client.

> **Status:** Active development (`v0.1.0`). Verified end-to-end on a single **NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB LPDDR5X unified memory)** running `NemoChonk-Nano-95B-A7B`, with its routed experts at 4 bits per weight as released (the default) and at 2.25 bits (W25). CPU-only builds and the scalar reference backend run on any Linux host without a GPU.

---

## Key Capabilities

- **Single-file `.splug` artifacts** — convert SafeTensors checkpoints once; inspect or verify integrity with `sparkplug convert --inspect` / `--verify`.
- **Full-step CUDA Graphs & custom `sm_121a` kernels** — minimal host overhead in Rust (`sparkplug-core`, `sparkplug-cuda`), keeping decode bound by GB10 memory bandwidth.
- **Exact speculative decoding** — MTP (`--mtp-k 0..=7`), adaptive `--k-policy auto`, and optional `--drafter hybrid` (zero-KL: identical output tokens at `T = 0`).
- **Continuous batching & prefix cache** — up to 16 concurrent slots (`--max-concurrency`), in-memory KV checkpoints, optional RAM tier (`--ram-tier`) and SSD prefix cache (`--ssd-cache-*`).
- **OpenAI-compatible HTTP server** — `/v1/chat/completions` (SSE streaming, reasoning, tool calls, structured output), `/v1/completions`, `/v1/responses`, Anthropic's `/v1/messages`, `/v1/models`, `/tokenize`, `/detokenize`, `/healthz`, `/metrics` (Prometheus), and `/openapi.json`.
- **Built-in diagnostics & observability** — `sparkplug doctor` preflight checks, Prometheus metrics, OTLP traces (`--otlp-endpoint`), and production self-check guards (`--self-check`).
- **Zero-dependency Python SDK** — stdlib-only `sparkplug-client` (Python ≥ 3.10) under `sdk/python`.

---

## Verified Benchmarks

All figures below are `[MEASURED]` on one **NVIDIA DGX Spark (GB10, `sm_121a`)** running `NemoChonk-Nano-95B-A7B`, with CUDA 13.0.88 and the kernels of commit `51221117`, on 2026-12-25. They are medians of five runs, with the lowest and the highest in brackets. Both recipes ran in turns with the same build. These runs used an unpublished shortlist of 44,800 IDs. Draft acceptance and speed can differ with the public tokenizer prefix below.

### The default: the checkpoint's own experts at 4 bits (`mxfp4`)

| Workload | Configuration | Result | Latency / Notes |
|---|---|---:|---|
| **Decode `c1`** | One stream, `K = 2` | **112.9 tok/s** (112.8–113.7) | ITL p50 **18.96 ms** |
| **Decode `c4`** | 4 streams, `K = 1` | **235.1 tok/s** (223.6–236.2) | ITL p50 **28.37 ms** |
| **Decode `c8`** | 8 streams, `K = 1` | **315.9 tok/s** (313.2–316.7) | ITL p50 **42.21 ms** |
| **Decode `c16`** | 16 streams, `K = 1` | **397.2 tok/s** (378.3–398.8) | ITL p50 **67.93 ms** |
| **Cold prefill** | Never-seen prompt of 5,960 tokens | **4,315 tok/s** | First token after **1.38 s** (1.376–1.385) |
| **Cold prefill** | Never-seen prompt of 8,139 tokens | **4,349 tok/s** | First token after **1.87 s** (1.867–1.879) |
| **Memory** | Weights in device memory | **50.6 GiB** | Artifact of 54 GB |

### Which recipe

- **`mxfp4`, the default, when the answers matter most.** It keeps the routed experts as they were released. Of 240 questions that ask for strict JSON it got 225 right and the other recipe 197, with none right only there; 17 of the 28 are variants of one question. Tool calls (239 of 240) and quotes from a long text (240 of 240) came out level `[MEASURED]`.
- **`w25-int4-mxfp8` for many streams at once, or when other programs need the memory.** `convert --w25 FILE` makes it.
- **The price of 4 bits:** 21 GiB more memory, and about 4 to 6 % less speed with one stream and 10 to 12 % with eight. A start takes longer too: 6 to 7 s when it was started before and 12 to 15 s with nothing of the file in the page cache, against 2.4 to 2.8 s for the smaller file when it is all there.

[ADR-018](docs/ADRs/ADR-018-mxfp4-experts-by-default.md) has all that was measured for and against.

### The option: experts at 2.25 bits (`w25-int4-mxfp8`)

| Workload | Configuration | Result | Latency / Notes |
|---|---|---:|---|
| **Decode `c1`** | One stream, `K = 2` | **117.9 tok/s** (117.6–118.3) | ITL p50 **18.13 ms** |
| **Decode `c4`** | 4 streams, `K = 1` | **255.9 tok/s** (254.9–256.8) | ITL p50 **26.15 ms** |
| **Decode `c8`** | 8 streams, `K = 1` | **355.7 tok/s** (354.3–357.3) | ITL p50 **37.83 ms** |
| **Decode `c16`** | 16 streams, `K = 1` | **438.1 tok/s** (435.7–441.0) | ITL p50 **62.20 ms** |
| **Cold prefill** | Never-seen prompt of 5,960 tokens | **4,498 tok/s** | First token after **1.33 s** (1.319–1.340) |
| **Cold prefill** | Never-seen prompt of 8,139 tokens | **4,503 tok/s** | First token after **1.81 s** (1.801–1.826) |
| **Memory** | Weights in device memory | **29.6 GiB** | Artifact of 32 GB |

- **How it was measured:** with `prod-bench decode --prompts suite` against `serve --max-concurrency 16`, one warm-up and five warm passes a run, every stream with a prompt of its own, at `T = 0`, 256 tokens an answer with one stream and 128 with more. The rates are of the decode alone; `c4` to `c16` are of all streams together. Cold prefill is `bench --suite prefill` (G-P1, G-P2), the median of 4 prompts a run.
- **The figures that stood here before**, from 22 and 23 December (`6562d82`, `baffcc4`, #121), were 118.4, 258.6, 362.5 and 430.3 tok/s, and 1.35 and 1.84 s. So one to eight streams are now 0.5 to 2 % slower, and 16 streams and cold prompts 2 % faster. Part of the difference is the client: the old figures of `c4` and `c8` come from another one.
- **With `K` chosen by the engine**, which is what `serve` does unless told otherwise: 112.4, 249.1 and 340.7 tok/s with 1, 4 and 8 streams, and 107.7, 225.5 and 305.7 with `mxfp4`. These are of commit `9896308`, with 256 tokens an answer and another prompt at one stream; the first three are of a single run.
- **Other settings**, on `6562d82`, with the time to the first token: 118.45 tok/s at `K = 4` and 98.10 at `K = 7` with one stream, and 505 tok/s with 8 streams that share one prompt.

**Verification gates on `6562d82`, with this recipe `[MEASURED]`:**
- Numerical parity: **5,542 / 5,542** comparisons passed (0 failures).
- Long-context retrieval (Needle 32K, G-A2): **3 / 3** pass (31,729–31,730 prompt tokens per case).
- Cross-build determinism: **1,768** identical generated texts across `K`, batch sizes, and 7 builds.
- Test suite: **727** CPU tests and **156** GPU tests passing, `clippy` clean.

---

## Requirements

- **OS:** Linux (`aarch64` tested on DGX Spark; CPU-only builds work on standard Linux x86_64 / aarch64).
- **Rust:** **1.85+** (`rust-version = "1.85"`, edition 2021).
- **CUDA (for GPU inference):**
  - **CUDA Toolkit 13.0** (default tested toolchain for `sm_121a`, expected at `/usr/local/cuda` or via `CUDA_HOME` / `NVCC`).
  - **CUDA Toolkit 13.5** side-by-side is also supported by `crates/sparkplug-cuda/build.rs` (pass `CUDA_HOME=/usr/local/cuda-13.5`).
  - Target architecture defaults to `SPARKPLUG_CUDA_ARCH=sm_121a`.
  - To type-check the FFI crate without `nvcc`, set `SPARKPLUG_CUDA_CHECK_ONLY=1`.
- **Hardware (GPU runtime):** NVIDIA DGX Spark (GB10, 128 GB unified memory). Disk space depends on the model checkpoint and converted `.splug` artifact.
- **Python (optional, for the SDK & eval tools):** Python **3.10+** (no third-party packages required for `sparkplug-client`).

---

## Installation & Build

Clone the repository:

```bash
git clone https://github.com/0x666c6f/sparkplug.git
cd sparkplug
```

### GPU Build (DGX Spark / CUDA)

```bash
cargo build --release -p sparkplug-cli --features cuda
```

The binary is written to `target/release/sparkplug`. To pin a specific CUDA toolkit:

```bash
CUDA_HOME=/usr/local/cuda cargo build --release -p sparkplug-cli --features cuda
```

### CPU-Only Build (No GPU Required)

Builds the converter, `doctor`, CLI, HTTP server, and scalar reference backend without `nvcc`:

```bash
cargo build --release -p sparkplug-cli
```

### Optional Tools

```bash
# Production benchmark runner (target/release/prod-bench)
cargo build --release -p prod-bench

# Python client (stdlib-only, install locally)
pip install ./sdk/python
# Or use directly without installing:
export PYTHONPATH="$PWD/sdk/python"
```

---

## Quickstart

### 1. Convert a Checkpoint to `.splug` (CPU only)

Either build can convert and verify on the CPU. For GPU inference, use the CUDA build above and check that `--version` says `cuda=on`. Both builds write to the same path. Allow about 118 GB [ESTIMATE] for the checkpoint and one converted file, plus build and temporary space.

```bash
SP=./target/release/sparkplug
"$SP" --version
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./checkpoint
```

To opt into speculative decoding, give the same shortlist option to both commands. `--shortlist-first 44800` uses the public checkpoint's tokenizer IDs 0 through 44,799, including special tokens. It needs no separate list or training data.

```bash
# Plan the conversion, then write and verify the artifact
"$SP" convert --from-safetensors ./checkpoint --shortlist-first 44800 -o nemochonk-nano.splug --dry-run
"$SP" convert --from-safetensors ./checkpoint --shortlist-first 44800 -o nemochonk-nano.splug

# Optional checks on an existing artifact
"$SP" convert --inspect nemochonk-nano.splug
"$SP" convert --verify nemochonk-nano.splug
```

#### Where the inputs come from

- The checkpoint includes the tokenizer and routed experts. The default recipe keeps the experts at their released precision.
- If you have your own list, replace `--shortlist-first 44800` with `--shortlist FILE.json`. Supply a JSON array of strictly increasing token IDs in the vocabulary. The length must be a positive multiple of 256.
- **Omit both options and the artifact runs with MTP K = 0.** The dry run still budgets for an assumed shortlist for comparison and shows the actual file size separately. `--shortlist-rows` changes the budget only. To enable drafting later, convert again with a list. A serving flag cannot supply the missing draft head.

#### Optional smaller recipe

For W25, download the routed experts with `hf download andginja/Mistral-5-Nano-95B-A7B-WHT64-LDLQ-2.25bpw moe_wht64_ldlq_225.bin --local-dir .`. The author of [spark.cu](https://github.com/andginja/spark.cu) publishes this file under the licence of the weights. Sparkplug can import it but cannot make it.

On 2026-12-22 Hugging Face lists it with 25,367,181,120 bytes and the SHA-256 `d58c8434686697d03febe30220b7c1012bd8f3db1103b4fa64bef95a345beadc`.

```bash
"$SP" convert --from-safetensors ./checkpoint --shortlist-first 44800 \
  --w25 ./moe_wht64_ldlq_225.bin -o nemochonk-nano-w25.splug
```

> `--recipe auto`, the default, takes `mxfp4` for NemoChonk-Nano, or `w25-int4-mxfp8` when `--w25` names a file; `convert` says which one it took and why. The other values are `int4`, `packed-int4` (Muse-Glimmer's INT4 release), `fp8`, `nvfp4` (Qwen4's NVFP4 release), or `int4-fp8`.

### 2. Preflight Check (`doctor`)

Check system settings and memory before loading weights. The artifact line shows the requested and maximum MTP K. A maximum of zero means the model cannot draft.

```bash
"$SP" doctor nemochonk-nano.splug --mtp-k 2
```

### 3. Run Directly in the Terminal

```bash
# One-shot prompt
"$SP" run nemochonk-nano.splug --prompt "Explain CUDA Graphs in three sentences." --stats

# Interactive chat session
"$SP" run nemochonk-nano.splug -i
```

### 4. Start the OpenAI-Compatible Server

```bash
"$SP" serve nemochonk-nano.splug \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name nemochonk-nano \
  --max-concurrency 8 \
  --mtp-k 2
```

### 5. Query the Server

**With `curl`:**

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nemochonk-nano",
    "messages": [{"role": "user", "content": "Why is the sky blue?"}],
    "temperature": 0,
    "max_completion_tokens": 256
  }'
```

**With the Python SDK (`sparkplug-client`):**

```python
from sparkplug_client import Client

client = Client("http://127.0.0.1:8000")
answer = client.chat("Why is the sky blue?", temperature=0, max_completion_tokens=256)
print(answer.text)

# Streaming
with client.chat_stream("Write a haiku about bandwidth.") as stream:
    for piece in stream:
        print(piece.reasoning or piece.text, end="", flush=True)
print("\n", stream.answer.usage)
```

> **No model weights on hand?** Generate a tiny synthetic `.splug` fixture to exercise the server and Python SDK on CPU:
> ```bash
> cargo run -p sparkplug-format --example loadprobe -- make tiny.splug --index-mib 1 --sections 0
> target/release/sparkplug serve tiny.splug
> ```

---

## Configuration & Common Flags

Every flag can also stand in a TOML file (`--config FILE` / `SPARKPLUG_CONFIG`). The global flags and all flags of `serve` have an environment variable as well, which `run`, `bench` and `doctor` read for the flags they share with `serve`. The flags of `convert` and `export-taps` have none. Precedence: **CLI flag > environment variable > config file**.

### Global Flags

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--config FILE` | `SPARKPLUG_CONFIG` | — | TOML config file with per-subcommand sections (e.g. `[serve]`) |
| `--log-level` | `SPARKPLUG_LOG_LEVEL` | `info` | `error`, `warn`, `info`, `debug`, `trace` (written to stderr) |
| `--log-format` | `SPARKPLUG_LOG_FORMAT` | `text` | `text` or `json` |
| `--color` | `SPARKPLUG_COLOR` | `auto` | `auto`, `always`, `never` |

### Common `serve` & Engine Flags

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `ARTIFACT.splug` | `SPARKPLUG_MODEL` | *(required)* | Path to the `.splug` weight artifact |
| `--host` / `--port` | `SPARKPLUG_HOST` / `SPARKPLUG_PORT` | `127.0.0.1` / `8000` | HTTP bind address and port |
| `--served-model-name` | `SPARKPLUG_SERVED_MODEL_NAME` | `nemochonk-nano` | Model ID(s) advertised on `/v1/models` |
| `--api-key` | `SPARKPLUG_API_KEY` | — | Require Bearer authentication |
| `--backend` | `SPARKPLUG_BACKEND` | `auto` | Execution backend: `auto`, `cuda`, `reference`, or `shadow`, which runs both and compares them |
| `--max-context` | `SPARKPLUG_MAX_CONTEXT` | `131072` | Tokens per slot, at least 64. Rounded down to a multiple of 64 within the model and storage limits. Up to 524,288 with private slots or 1,048,576 with `--kv-pool` |
| `--max-concurrency` | `SPARKPLUG_MAX_CONCURRENCY` | `8` | Concurrent active requests (`1..=16`) |
| `--mtp-k` | `SPARKPLUG_MTP_K` | `2` | MTP draft depth (`0..=7`; `0` disables speculative decoding) |
| `--k-policy` | `SPARKPLUG_K_POLICY` | `auto` (`serve`) / `fixed` (`run`, `bench`) | Adaptive (`auto`) or fixed draft count per step |
| `--drafter` | `SPARKPLUG_DRAFTER` | `mtp` | Who drafts: the MTP drafter alone, or also the text a request has seen so far (`mtp` or `hybrid`) |
| `--step-batch` | `SPARKPLUG_STEP_BATCH` | `16` | Maximum streams per decode program (`1..=16`) |
| `--checkpoint-budget` | `SPARKPLUG_CHECKPOINT_BUDGET` | `4GiB` | In-memory prefix-cache checkpoint budget |
| `--ram-tier` | `SPARKPLUG_RAM_TIER` | `0` | Optional host-RAM prefix-cache tier size |
| `--self-check` | `SPARKPLUG_SELF_CHECK` | `auto` | Periodic health self-check (`auto`, `off`, or path) |
| `--otlp-endpoint` | `SPARKPLUG_OTLP_ENDPOINT` | — | OpenTelemetry OTLP trace export endpoint |
| `--warmup` | `SPARKPLUG_WARMUP` | `false` | Run one decode step before reporting ready |

Full CLI and HTTP contract: [docs/API_AND_CLI.md](docs/API_AND_CLI.md) · Python client guide: [docs/SDK.md](docs/SDK.md) · Claude Code and Codex CLI: [docs/CODING_AGENTS.md](docs/CODING_AGENTS.md).

### Exporting Training Data for a Drafter (`export-taps`)

```bash
sparkplug export-taps --model nemochonk-nano.splug --input sequences.jsonl --output taps/
```

An EAGLE-3 drafter learns from what the model computes in a prefill. For each line of `--input`, an object with exactly one of `token_ids`, `tokens`, `prompt` or `text`, the engine reads the sequence and the command writes the hidden states after three trunk layers (`--taps`, default `2,20,39`) and the `--top-k` best predictions of every token (default 64) to SPK3TAPS shards in `--output` (`shard_000000.spk3taps` and so on), which `sparkplug_eagle3::TapShardReader` reads ([ADR-013](docs/ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §2.1). It runs on the reference backend and on the GPU with the same engine flags as `run`; an `--output` that already holds a shard is refused. Flags and exit codes: [docs/API_AND_CLI.md](docs/API_AND_CLI.md) §5.1.

### HTTP Endpoints

| Method & Path | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions (SSE streaming, tools, reasoning) |
| `POST /v1/completions` | OpenAI legacy text completions |
| `POST /v1/responses` | OpenAI Responses API |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic Messages API, for Claude Code and the Anthropic SDKs |
| `GET /v1/models`, `GET /v1/models/{id}` | List or inspect served models |
| `POST /tokenize`, `POST /detokenize` | Tokenizer utilities |
| `POST /selfcheck` | Run the self-check now (`404` where the server has no known answers) |
| `GET /health`, `GET /healthz` | Liveness and readiness probe |
| `GET /metrics` | Prometheus metrics scrape endpoint |
| `GET /openapi.json` | OpenAPI schema |

---

## Workspace Architecture

```
HTTP clients ──► sparkplug-server    OpenAI API · chat templates · SSE · tool calls
terminal     ──► sparkplug-cli       serve · run · bench · convert · export-taps · doctor
                       │
                 sparkplug-core      engine · scheduler · prefix cache · reference backend
          ┌────────────┼────────────────────┐
   sparkplug-models  sparkplug-format  sparkplug-cuda
   model programs &  .splug layout,    build.rs · sm_121a kernels · C FFI
   configurations    converter &       (CUDA isolated to this crate)
                     Tekken tokenizer
```

| Crate / Directory | Role |
|---|---|
| `crates/sparkplug-cli` | Main `sparkplug` binary (`serve`, `run`, `bench`, `convert`, `export-taps`, `doctor`) |
| `crates/sparkplug-server` | Axum HTTP server, OpenAI-compatible routes, SSE, parsers |
| `crates/sparkplug-core` | Inference engine, continuous batching, prefix cache, telemetry, CPU reference backend |
| `crates/sparkplug-cuda` | CUDA C++ kernels for `sm_121a`, `build.rs` nvcc + SASS lint, C FFI shim |
| `crates/sparkplug-cuda-abi` | Build-time checks of the C headers against the Rust layouts and constants |
| `crates/sparkplug-format` | `.splug` binary container format, converter, checksums, Tekken tokenizer |
| `crates/sparkplug-models` | Model programs: `HybridArch` (NemoChonk-Nano and the tiny fixture), `DenseArch` (dense GQA, Muse-Glimmer's text model), `Qwen4Arch` (Qwen4 MoE) |
| `crates/sparkplug-grammar` | Constrained decoding for JSON and JSON Schema: `response_format` and strict tools |
| `crates/sparkplug-spec` | Speculative decoding policies and hybrid host drafter |
| `crates/sparkplug-ssd-cache` | Optional SSD-backed prefix cache |
| `crates/sparkplug-dashboard`, `sparkplug-live` | The live page of `serve --dashboard` and the figures behind it |
| `crates/sparkplug-otlp` | OTLP trace export |
| `crates/sparkplug-diag` | Diagnostic bundles: the page's `/debug/bundle` writes one, `doctor --bundle FILE.tar.gz` reads it |
| `crates/sparkplug-eagle3` | EAGLE-3 drafter: grafting one onto an artifact (`convert --eagle3`), training shards (`export-taps`) |
| `crates/sparkplug-tp`, `sparkplug-exl3`, `sparkplug-mxfp4s2`, `sparkplug-prune`, `sparkplug-shortlist`, `sparkplug-dualstream` | Version-2 / experimental tracks (TP2 RDMA, quantization, pruning, a two-stage LM head, dual-stream steps) |
| `sdk/python` | Zero-dependency Python client (`sparkplug-client`) |
| `tools/prod_bench` | `prod-bench` HTTP load, decode, prefill, and Needle-in-a-Haystack benchmark tool |
| `tools/agent_replay.py` | Replays recorded coding-agent sessions against two servers by turns and compares what the prefix cache kept |
| `tools/speed_bench` | Runner for NVIDIA's SPEED-Bench: draft acceptance and decode rate for each task category |
| `deploy/` | Systemd / observability configs (Grafana dashboard & alerts in `deploy/observability/`) |

Architecture details and ADRs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/SPEC.md](docs/SPEC.md) · [docs/ROADMAP.md](docs/ROADMAP.md).

---

## Benchmarks & Verification

### CPU Test Suite (No GPU Required)

```bash
cargo test --workspace
```

### GPU Gate Suites (DGX Spark)

```bash
# Run individual or all SPEC §10 gate suites. Those with a speed or a time (decode, prefill, cold-start) are judged on an
# artifact of recipe w25-int4-mxfp8, which their limits were set on; with the default one they only measure.
sparkplug bench nemochonk-nano-w25.splug --suite decode --gate
sparkplug bench nemochonk-nano-w25.splug --suite prefill --gate
sparkplug bench nemochonk-nano.splug --suite exactness --gate
sparkplug bench nemochonk-nano-w25.splug --suite all --gate --report-md bench-report.md
```

Available `--suite` values: `decode`, `prefill`, `cold-start`, `kernels`, `parity`, `residency`, `soak`, `exactness`, `all`.

Measured numbers, each with its commit and the load of the machine: [docs/PERF_LEDGER.md](docs/PERF_LEDGER.md). What can be checked of the CUDA kernels without a GPU: [docs/KERNEL_LAB.md](docs/KERNEL_LAB.md).

---

## Limitations & Scope

- **Hardware target:** GPU kernels are built and tuned for **NVIDIA DGX Spark (GB10, `sm_121a`)**. Other CUDA architectures are not tested.
- **Model scope:** End-to-end GPU inference is currently verified on `NemoChonk-Nano-95B-A7B` only. Additional architectures (dense GQA for Muse-Glimmer, Qwen4 MoE) are in CPU/spec stages.
- **Pictures:** `serve --vision` takes PNG and JPEG pictures in base64, for an artifact that has the image encoder ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.16). It is off by default, and how well the model answers about pictures has not been measured against anything.
- **Concurrency:** Up to 16 concurrent requests per instance (`--max-concurrency 1..=16`).
- **Structured output:** `response_format` and tools with `strict: true` hold the answer to JSON Schema (Draft 7). A schema with a keyword that cannot be enforced, such as `pattern`, is refused with an error that names it ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.5). It has been tested on the CPU reference backend, not yet with a real model on the GPU.
- **Live page:** `serve --dashboard` shows the server's speed, pauses, requests and memory at `/dashboard`, on the machine it runs on. It is off by default: what it costs beside GPU steps has not been measured yet. A server whose engine fails does not write a diagnostic bundle by itself.
- **Weights not included:** Model weights are not distributed with this repository.

---

## Contributing

Bug reports, benchmarks on DGX Spark hardware, and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers the workflow, the engine policy (released checkpoints, zero KL), and how to report benchmarks. Before opening a PR:

1. Run `cargo test --workspace` (CPU tests pass without a GPU).
2. Run `cargo clippy --workspace --all-targets` and `cargo fmt --check`.
3. Run `tools/ci/ci.sh --no-model-files` for all that CI checks, or name some of its stages, such as `tools hygiene`, which take seconds and need no Rust ([tools/ci/README.md](tools/ci/README.md)).
4. Keep engine optimizations **zero-KL** (verified against the scalar reference / `K = 0` exactness gate) and include hardware/commit details for any benchmark claims.

Participation is covered by the [Code of Conduct](CODE_OF_CONDUCT.md). Please report vulnerabilities privately, as described in [SECURITY.md](SECURITY.md). Release notes are in [CHANGELOG.md](CHANGELOG.md).

---

## License

Code and documentation are licensed under **Apache-2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- Model weights are not part of this project. `NemoChonk-Nano` is subject to the Mistral 5 Ecosystem Open-Weight License; converted `.splug` artifacts remain derivatives of those weights under that license.
- The W25 expert format and kernels reading it derive from [spark.cu](https://github.com/andginja/spark.cu) (MIT, © 2026 André Ginja); derived files carry its notice.

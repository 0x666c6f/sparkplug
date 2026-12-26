# sparkplug

**LLM inference on one NVIDIA DGX Spark (GB10, `sm_121a`). Rust host, CUDA kernels, one binary and a single `.splug` file.**

`sparkplug` serves open-weight models over HTTP or runs them in the terminal. It maps the weights into memory, replays whole decode steps with CUDA Graphs and reuses prompt prefixes across requests.

> **Status** · Active development (`v0.1.0`). The GPU target is `NemoChonk-Nano-95B-A7B` on a DGX Spark with 128 GB of unified memory. The converter, HTTP server and scalar reference backend also build on Linux without CUDA.

[Quickstart](#quickstart) · [Benchmarks](#verified-benchmarks) · [HTTP endpoints](#http-endpoints) · [Python SDK](docs/SDK.md) · [Release notes](CHANGELOG.md)

---

## Key Capabilities

- **Speculative decoding.** With a draft head, `serve` chooses how many tokens to draft per step (`--k-policy auto`, up to `--mtp-k 2` by default). For Nano, `convert --shortlist-first 44800` builds one from public tokenizer IDs. Without a shortlist, Nano runs at `K = 0`. See [conversion](#where-the-inputs-come-from).
- **Batching and context.** The server decodes up to 8 requests at once by default, configurable to 16. Private slots default to 131,072 tokens each and allow up to 524,288. On a Nano artifact that declares the native window, `serve --max-context 1048576 --kv-pool 2097152` enables 1,048,576 tokens per conversation, including the answer. The [paged KV pool](docs/ADRs/ADR-017-shared-paged-kv-pool.md#146-what-stage-3-has-to-know) is shared across slots and off by default.
- **Prefix cache.** Prompts that diverge at a checkpoint can each resume from their own state. The shared pool keeps checkpoint space for active slots, so older histories may be evicted sooner. The optional [SSD cache](docs/ADRs/ADR-008-ssd-prefix-cache.md) requires private slots.
- **Chat and tools.** Stream OpenAI-compatible Chat, Completions and Responses. On Chat, `x-sparkplug-require-complete-batch: true` reports `length` if a token limit cuts short multiple automatic tool calls. The client can retry the batch.
- **[Messages](docs/API_AND_CLI.md#614-post-v1messages-post-v1messagescount_tokens).** Request thinking-token counts with `anthropic-beta: thinking-token-count-2026-05-13`. On Nano, enable tool changes with `x-sparkplug-tool-changes: true`. Per-turn effort requires adaptive thinking, the per-message beta and `x-sparkplug-turn-effort: true`. Send the same options when counting tokens. Both options can change the answer.
- **[Pictures](docs/API_AND_CLI.md#616-pictures) and [structured output](docs/API_AND_CLI.md#65-parsing-the-models-output).** With vision enabled, `--vision-cache-next-use` protects picture rows needed again. Separately, `--vision-repetition-penalty` counts image placeholders for an active penalty and can change the answer. `--cache-grammars` reuses compiled response schemas and strict tool grammars for trusted traffic only. All three are off by default.
- **Clients and diagnostics.** The [Python SDK](docs/SDK.md) needs only the standard library. Check a machine with `sparkplug doctor`, scrape `/metrics` or opt into OTLP traces. [Verification](#benchmarks--verification) covers SDK retry deadlines, token comparisons across builds and benchmark coverage.

---

## Verified Benchmarks

### Historical MXFP4 results, 25 December 2026

`[MEASURED]` One DGX Spark (GB10), Nano `mxfp4`, CUDA 13.0.88, kernels of `51221117`. These are medians of **five runs** with an **unpublished 44,800-ID shortlist**. The public `--shortlist-first 44800` takes the first tokenizer IDs, so acceptance and speed can differ. No matching sweep on `5484bc86` is reported here.

| Streams | Expected input tokens per stream | Output per stream | K | Decode tok/s across all streams (range) | p50 chunk gap |
|---|---:|---:|---:|---:|---:|
| `c1` | 4,973 | 256 | 2 | **112.9** (112.8–113.7) | 18.96 ms |
| `c4` | 4,973–5,954 | 128 | 1 | **235.1** (223.6–236.2) | 28.37 ms |
| `c8` | 4,973–7,254 | 128 | 1 | **315.9** (313.2–316.7) | 42.21 ms |
| `c16` | 4,972–7,258 | 128 | 1 | **397.2** (378.3–398.8) | 67.93 ms |

The [published protocol](docs/ADRs/ADR-018-mxfp4-experts-by-default.md#context) used `prod-bench decode --prompts suite` against `serve --max-concurrency 16` at temperature 0. Each run warmed up once on the same prompts, then measured five passes. The [decode rate](https://github.com/0x666c6f/sparkplug/blob/5122111780225ca16f863d452443021e605b61a2/tools/prod_bench/src/decode.rs#L400-L417) divides total output tokens minus one per stream by the time between the first and last content chunks across all streams. The p50 gap is the median interval between content chunks within a stream. A chunk can carry several tokens.

At `c` streams the [client](https://github.com/0x666c6f/sparkplug/blob/5122111780225ca16f863d452443021e605b61a2/tools/prod_bench/src/decode.rs#L149-L189) takes the first `c` prompts in this [token inventory](https://github.com/0x666c6f/sparkplug/blob/5122111780225ca16f863d452443021e605b61a2/tools/prod_bench/src/prompts.rs#L52-L61) in order. The rendered lengths below are those expected by the pinned protocol. The five runs have no published per-request logs to confirm server counts or cache hits. These prompts do not fill a 32K or larger context. The suite defaults to 4, 8 and 16 streams. Specify `--concurrency 1` for `c1`.

`4973, 5295, 5633, 5954, 6272, 6626, 6932, 7254, 4972, 5293, 5632, 5953, 6269, 6626, 6933, 7258`

**Cold prompts.** [The original report](https://github.com/0x666c6f/sparkplug/blob/ce1e23f135265118539f3989a1ebb21151d89f38/README.md#verified-benchmarks) used `bench --suite prefill` with four unseen prompts per length per run. The rate is input tokens divided by median time to first token (TTFT).

| Input tokens | Input tok/s | TTFT (range across five runs) |
|---:|---:|---:|
| 5,960 | **4,315** | 1.381 s (1.376–1.385) |
| 8,139 | **4,349** | 1.871 s (1.867–1.879) |

### What the newer checks cover

- **Context capacity and retrieval.** [ADR-018](docs/ADRs/ADR-018-mxfp4-experts-by-default.md) records successful MXFP4 retrieval at G-L128 and G-L512 (one run each on 25 December, build unspecified). A [G-L1024 pass](tools/prod_bench/README.md#long-contexts) requires all three identifiers and a complete 256-token decode. No such result is recorded here. Cold latency requires an explicit zero cached-token count.
- **Single-row router (#248).** `[MEASURED]` On Nano MXFP4, median paired in-process `c1` decode throughput changed by **+0.685% at K = 2** and **+1.641% at K = 7**. At 8,194 input tokens the last one-row chunk took **7.05% less time**. Whole-prompt engine prefill throughput changed by **+0.250%**. These changes apply only to the paired workloads below.
- **Prompt scoring (#247).** With `echo`, `logprobs` and `max_tokens: 0`, [eligible windows](crates/sparkplug-core/src/engine/host.rs) skip redundant masks and redraws. A within-build check matched token IDs and scores. It did not measure latency.

<details>
<summary>Paired workloads and exactness checks, 26 December 2026</summary>

`[MEASURED]` One DGX Spark (GB10, `sm_121a`), NemoChonk-Nano MXFP4. For the [single-row BF16 router](docs/CUDA_KERNELS.md#k05-router_topk), A was `48801e08` and B was that base with the [#248 change](https://github.com/0x666c6f/sparkplug/commit/5484bc86fe8b05f52f309ba73f20450071a1d85d) (tree `fdac4b35e9ab`). Whether the measured shortlist matches the public `--shortlist-first 44800` recipe is unverified. Three pairs ran in order AB, BA, AB at temperature 0, with a 131,072-token limit and no concurrent builds. The median is taken over three within-pair changes in tok/s.

| Workload | Pair 1 | Pair 2 | Pair 3 | Median |
|---|---:|---:|---:|---:|
| `c1` decode, K = 2 | +0.927% | +0.665% | +0.685% | +0.685% |
| `c1` decode, K = 7 | +1.684% | +1.402% | +1.641% | +1.641% |
| Cold engine prefill, 8,194 tokens | −0.137% | +0.250% | +0.551% | +0.250% |

- `bench --suite decode` used [baseline_c1.txt](crates/sparkplug-cli/src/bench/baseline_c1.txt), 4,961 tokens in process. HTTP adds 12 settings tokens to the same text. Each run averaged five warm passes of 256 output tokens after one cold pass. Separate [HTTP suite](tools/prod_bench/README.md#batches) controls used the first 2 or 8 inputs listed above, K = 2, one warm-up and five warm passes of 256 output tokens per stream. Aggregate decode changed by +0.158% at `c2` and −0.083% at `c8`.
- `bench --suite prefill --prefill-tokens 5960,8139,8194 --warm-passes 3` used the median of three uncached prompts per length per run. At 8,194 tokens it processed 8,192 rows and then one row before the first token. Median time for that last chunk across nine samples per build fell from 29.861 to 27.755 ms. Whole-prompt engine rates at 5,960 and 8,139 tokens changed by −0.166% and +0.204%.
- Separately, G-X1 compared K = 2 with K = 0 on each build. All 32 built-in prompts (18–60 input tokens, 256 output tokens each) matched token for token. Input and greedy output digests also matched across builds.
- [#247](https://github.com/0x666c6f/sparkplug/commit/1cd53b71c200021ec9377c54f6c02caac07c0dbb) compared two paths in one instrumented A/B run based on `295be6ca`. Both scored the same 192 tokens after the first token of [CONTRIBUTING.md](CONTRIBUTING.md) at K = 2, seed 41, with caching bypassed. Across `(temperature, min_p)` settings `(0, 0.005)`, `(1, 0.005)` and `(1, 0)`, all 576 chosen log probabilities matched bit for bit. All 576 ordered top-1 results matched on token ID and log-probability bits. Usage and finish reasons also matched.

</details>

**Still to measure on `5484bc86`** · Long-code exactness and elapsed time at K = 0, 1 and 2, filled-window performance at 32K, 64K, 128K and 262K, and physical DRAM bandwidth. The paired changes cannot be applied to the historical table.

### Which recipe

`mxfp4` is the default for Nano and preserves the released experts. For a smaller artifact, `convert --w25 FILE` selects `w25-int4-mxfp8`. [ADR-018](docs/ADRs/ADR-018-mxfp4-experts-by-default.md) compares quality, memory use and speed for the two recipes.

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

Either build can convert and verify on the CPU. The download example uses the Hugging Face CLI (`hf`). For GPU inference, use the CUDA build above and check that `--version` says `cuda=on`. Both builds write to the same path. Allow about 118 GB [ESTIMATE] for the checkpoint and one converted file, plus build and temporary space.

```bash
SP=./target/release/sparkplug
"$SP" --version
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./checkpoint
```

To enable speculative decoding, give the same shortlist option to the plan and the conversion. `--shortlist-first 44800` uses the public checkpoint's tokenizer IDs 0 through 44,799, including special tokens. It needs no separate list or training data.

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

For pictures, include `--vision` in the conversion and start the resulting artifact with `serve --vision`. See [picture inputs and limits](docs/API_AND_CLI.md#616-pictures).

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

**With `curl`**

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

**With the Python SDK (`sparkplug-client`)**

```python
from sparkplug_client import Client

client = Client("http://127.0.0.1:8000")
answer = client.chat("Why is the sky blue?", temperature=0, max_completion_tokens=256)
print(answer.text)

# Streaming
with client.chat_stream("Write a haiku about bandwidth.") as stream:
    for piece in stream:
        print(piece.reasoning + piece.text, end="", flush=True)
print("\n", stream.answer.usage)
```

> **No model weights on hand?** Generate a tiny synthetic `.splug` fixture to exercise the server and Python SDK on CPU:
> ```bash
> cargo run -p sparkplug-format --example loadprobe -- make tiny.splug --index-mib 1 --sections 0
> target/release/sparkplug serve tiny.splug
> ```

---

## Configuration & Common Flags

Flags take precedence over environment variables, then TOML (`--config FILE`), then built-in defaults. Global and `serve` flags have `SPARKPLUG_` variables. Other commands inherit them for shared engine flags, including `export-taps`. See [configuration precedence and exceptions](docs/API_AND_CLI.md#11-configuration-precedence).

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
| `--max-context` | `SPARKPLUG_MAX_CONTEXT` | `131072` | Tokens per slot, at least 64. Rounded down to a multiple of 64 within the model and storage limits. Up to 524,288 with private slots or 1,048,576 with enough shared pages |
| `--kv-pool` | `SPARKPLUG_KV_POOL` | `0` (off) | Token positions shared by all slots. Setting this alone leaves the window at 131,072. Incompatible with `--ssd-cache` and `--on-demand-kv` |
| `--max-concurrency` | `SPARKPLUG_MAX_CONCURRENCY` | `8` | Concurrent active requests (`1..=16`) |
| `--mtp-k` | `SPARKPLUG_MTP_K` | `2` | MTP draft depth (`0..=7`; `0` disables speculative decoding) |
| `--k-policy` | `SPARKPLUG_K_POLICY` | `auto` (`serve`) / `fixed` (`run`, `bench`) | Adaptive (`auto`) or fixed draft count per step |
| `--drafter` | `SPARKPLUG_DRAFTER` | `mtp` | Who drafts: the MTP drafter alone, or also the text a request has seen so far (`mtp` or `hybrid`) |
| `--step-batch` | `SPARKPLUG_STEP_BATCH` | `16` | Maximum streams per decode program (`1..=16`) |
| `--checkpoint-budget` | `SPARKPLUG_CHECKPOINT_BUDGET` | `4GiB` | In-memory prefix-cache checkpoint budget |
| `--ram-tier` | `SPARKPLUG_RAM_TIER` | `0` | Optional host-RAM prefix-cache tier size |
| `--ssd-cache` | `SPARKPLUG_SSD_CACHE` | off | Directory for persistent prefix caching with private KV slots |
| `--self-check` | `SPARKPLUG_SELF_CHECK` | `auto` | Use a matching `.selfcheck.json` beside the artifact if present, or specify `off` or a file |
| `--otlp-endpoint` | `SPARKPLUG_OTLP_ENDPOINT` | — | OpenTelemetry OTLP trace export endpoint |
| `--warmup` | `SPARKPLUG_WARMUP` | `false` | Run one decode step before reporting ready |

If successive device copies fail checksum verification in different ways, startup exits with a device fault (9). An identical failure indicates an invalid artifact (3). Neither case starts serving.

Full CLI and HTTP contract: [docs/API_AND_CLI.md](docs/API_AND_CLI.md) · Python client guide: [docs/SDK.md](docs/SDK.md) · Claude Code and Codex CLI: [docs/CODING_AGENTS.md](docs/CODING_AGENTS.md).

### Exporting Training Data for a Drafter (`export-taps`)

```bash
"$SP" export-taps --model nemochonk-nano.splug --input sequences.jsonl --output taps/
```

An EAGLE-3 drafter learns from what the model computes in a prefill. For each line of `--input`, an object with exactly one of `token_ids`, `tokens`, `prompt` or `text`, the engine reads the sequence and the command writes the hidden states after three trunk layers (`--taps`, default `2,20,39`) and the `--top-k` best predictions of every token (default 64) to SPK3TAPS shards in `--output` (`shard_000000.spk3taps` and so on), which `sparkplug_eagle3::TapShardReader` reads ([ADR-013](docs/ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §2.1). It runs on the reference backend and on the GPU with the same engine flags as `run`; an `--output` that already holds a shard is refused. Flags and exit codes: [docs/API_AND_CLI.md](docs/API_AND_CLI.md) §5.1.

### HTTP Endpoints

| Method & Path | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions (SSE streaming, tools, reasoning) |
| `POST /v1/completions` | OpenAI legacy text completions |
| `POST /v1/responses` | OpenAI Responses API |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic Messages and token counting. Both require `anthropic-version` |
| `GET /v1/models`, `GET /v1/models/{id}` | List or inspect served models |
| `POST /tokenize`, `POST /detokenize` | Tokenizer utilities |
| `POST /selfcheck` | Run the self-check now (`404` where the server has no known answers) |
| `GET /health`, `GET /healthz` | Readiness aliases. Both return 200 when ready or busy and 503 otherwise |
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
cargo test --workspace --locked
```

The [SDK tests](CONTRIBUTING.md#testing) check retries against a single deadline. `SPARKPLUG_TEST_QUICK=1` selects the quick build profile for local SDK tests. It does not change the client.

### GPU Checks (DGX Spark)

Use the CUDA build and the Nano artifact with a draft head from the quickstart. Run each check on an idle machine.

```bash
SP=./target/release/sparkplug
"$SP" bench nemochonk-nano.splug --suite exactness --gate
"$SP" bench nemochonk-nano.splug --suite decode --prompt-file crates/sparkplug-cli/src/bench/baseline_c1.txt
"$SP" bench nemochonk-nano.splug --suite prefill --report prefill.json
```

- **Exactness.** G-X1 compares greedy token IDs at K = 2 and K = 0 on the built-in prompts. For matched builds, verify the artifact separately and use [`--exactness-digests` and `--compare`](docs/API_AND_CLI.md#4-sparkplug-bench) to check rendered inputs and greedy outputs.
- **Performance.** The decode and prefill speed thresholds were set for W25. MXFP4 reports rates without judging those thresholds. `--suite all` runs decode, prefill, cold-start, exactness and soak locally. Run `kernels`, `parity`, `residency` and `smoothness` separately. `smoothness` requires `--url`.
- **Reports.** [`prod-bench matrix-coverage`](tools/prod_bench/README.md#the-matrix) checks reference coverage offline. For earlier measurements by commit and machine load, see the [performance ledger](docs/PERF_LEDGER.md). For CPU checks of CUDA kernels, see [Kernel Lab](docs/KERNEL_LAB.md).

---

## Limitations & Scope

- **Hardware target:** GPU kernels are built and tuned for **NVIDIA DGX Spark (GB10, `sm_121a`)**. Other CUDA architectures are not tested.
- **Model scope:** End-to-end GPU inference is currently verified on `NemoChonk-Nano-95B-A7B` only. Additional architectures (dense GQA for Muse-Glimmer, Qwen4 MoE) are in CPU/spec stages.
- **Pictures.** Vision is off by default. Supply base64 PNG or JPEG data. The server does not fetch remote images.
- **Structured output.** `response_format` and strict tools support a subset of JSON Schema Draft 7. Unsupported constraints such as `pattern` are rejected. The optional grammar cache retains schema text and cache keys provide no authenticated tenant isolation. See [the schema rules](docs/API_AND_CLI.md#65-parsing-the-models-output).
- **Live page:** `serve --dashboard` shows the server's speed, pauses, requests and memory at `/dashboard`, on the machine it runs on. It is off by default: what it costs beside GPU steps has not been measured yet. A server whose engine fails does not write a diagnostic bundle by itself.
- **Weights not included:** Model weights are not distributed with this repository.

---

## Contributing

Bug reports, benchmarks on DGX Spark hardware, and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers the workflow, the engine policy (released checkpoints, zero KL), and how to report benchmarks. Before opening a PR:

1. Run `cargo test --workspace --locked` for the CPU tests.
2. Run `cargo clippy --workspace --all-targets --locked -- -D warnings` and `cargo fmt --all -- --check`.
3. Run `tools/ci/ci.sh --no-model-files` for all that CI checks, or name some of its stages, such as `tools hygiene`, which take seconds and need no Rust ([tools/ci/README.md](tools/ci/README.md)).
4. Keep engine optimizations **zero-KL** (verified against the scalar reference / `K = 0` exactness gate) and include hardware/commit details for any benchmark claims.

Participation is covered by the [Code of Conduct](CODE_OF_CONDUCT.md). Please report vulnerabilities privately, as described in [SECURITY.md](SECURITY.md). Release notes are in [CHANGELOG.md](CHANGELOG.md).

---

## License

Code and documentation are licensed under **Apache-2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- Model weights are not part of this project. `NemoChonk-Nano` is subject to the Mistral 5 Ecosystem Open-Weight License; converted `.splug` artifacts remain derivatives of those weights under that license.
- The W25 expert format and kernels reading it derive from [spark.cu](https://github.com/andginja/spark.cu) (MIT, © 2026 André Ginja); derived files carry its notice.

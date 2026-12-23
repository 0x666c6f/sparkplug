# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and version numbers follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Structured output: `response_format` (`text.format` of `/v1/responses`) with `json_object` and `json_schema`, and tools
  with `strict: true`, for the chat formats of Mistral, Qwen4 and Muse-Glimmer. The answer conforms to the schema, or the
  request is refused with the keyword that cannot be enforced.
- `ignore_eos` for measurements, on the three endpoints that generate.
- `usage.completion_tokens_details` says how many tokens of a `prediction` the answer had, and how many not.
- A `prediction` is drafted from the first token of the answer on. Its drafts have a `source` of their own in the
  metrics.
- `/v1/completions` answers `echo` with `logprobs`: how likely the model finds the tokens of a prompt.
- `/metrics` has totals that move while a request runs: `decode_tokens_total`, `prefill_rows_total`,
  `router_routes_total` and `router_rows_total`. `panics_total` says where a thread panicked.
- A flight record and an exported trace have the moment a request came in and the moment it ended (`submitted` and
  `finished`), also for one that never ran.
- `sparkplug-server` serves a program's own routes beside the API (`serve_with`, `router_with`), as the dashboard needs
  it, and has the text of `/metrics` for the program itself (`metrics::render`).
- `GET /openapi.json`: a server gives its own description, for tools that know only its address. It needs the key, where
  the server has one.
- `--step-costs` also takes a file: the times of a machine's decode steps, which `--k-policy auto` goes by.
- `sparkplug doctor --bundle FILE.tar.gz [--json]` reads a diagnostic bundle on any machine: the state of the server that
  it is from, what was wrong with it, and how long its last steps took.
- Muse-Glimmer-1.5-30B from Meta's INT4 release with every number unchanged, as the recipe `packed-int4`. With
  `sparkplug convert --drafter DIR` the artifact also has Meta's DFlash-2 drafter, for up to 7 drafts in a step
  (`--mtp-k 7 --k-policy fixed`). Both run on the reference backend; there are no GPU kernels for them yet
  ([docs/MUSE_W7.md](docs/MUSE_W7.md)).
- `--packed-scales` packs the scales of MXFP4 experts in device memory at start-up, so that a step reads 4% fewer bytes
  of them. The tokens are the same either way. It is off by default and has not run on a GPU yet
  ([docs/P4_P5_SPECS.md](docs/P4_P5_SPECS.md)).
- MXFP4 experts whose scales are packed in the artifact itself (weight format 22, `MXFP4_S2`) have CUDA kernels, and the
  reference backend reads them too: 4% fewer bytes an expert, and the same results bit for bit. The kernels have not run
  on a GPU yet. No command makes such an artifact so far, and the engine does not open one
  ([ADR-013](docs/ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §8.5).
- `--expert-ring` sends the experts' hidden activations of a prefill pass through a ring that fits the L2 cache: 622 MiB
  less scratch memory, and the same tokens. It is off by default until its order in memory has been reviewed, and has
  not run on a GPU yet ([docs/P4_P5_SPECS.md](docs/P4_P5_SPECS.md)).
- [docs/PERF_LEDGER.md](docs/PERF_LEDGER.md) lists what was measured, each number with its commit and the load of the
  machine. `tools/prod_bench/ledger.py` makes a row from a report.
- `tools/step_sim` tells how long a decode step takes, from the bytes it reads and the kernels it launches.
- `prod-bench load` sends requests at random times, so many a second, and looks for the highest rate that keeps a limit
  for the first token and one for the time between tokens.
- The reports of `sparkplug bench` and `prod-bench` have the load averages of the machine before and after the run, and
  `bench --url` names the commit that the server was built from.
- Qwen4-35B-A3B from NVIDIA's NVFP4 release with its codes unchanged, as the recipe `nvfp4`. It runs on the reference
  backend; there are no GPU kernels for it yet ([ADR-016](docs/ADRs/ADR-016-qwen4-release.md)).
- The Qwen4 program can draft one or two tokens a step with the model's own draft layer (`with_drafts`). No command uses
  it yet. `sparkplug convert --shortlist` says which tokens the layer may draft.
- `sparkplug-prune calibrate` finds the `--router-min-k` and `--router-cum-mass` that keep fewer routes a row, 7 unless
  told otherwise, at the least divergence of the route weights. It needs the recorded routes of a run. sparkplug does not
  record them yet, so there is no such setting for a model so far
  ([docs/V2_DEAD_NEURON_PRUNING.md](docs/V2_DEAD_NEURON_PRUNING.md) §11).
- `--cpu-affinity off|auto|LIST` (`SPARKPLUG_CPU_AFFINITY`) says which CPUs the threads of `serve`, `run` and `bench` run
  on. `auto` finds the fast ones of a machine that has slower ones too and gives the engine thread a cluster of its own:
  15-19 on a GB10, and 5-9 to all other threads. It is off by default, and what it is worth has not been measured on a
  GPU yet ([docs/OPS_DEPLOY.md](docs/OPS_DEPLOY.md) §4).

### Changed

- When its memory is full, the prefix cache keeps longest what the next request with the same beginning resumes from: the
  points where requests have parted from a cached conversation go after its regular checkpoints, and the deepest
  checkpoint before the end of its last prompt goes last.
- `--host-drafter off|hybrid` is now `--drafter mtp|hybrid`. The old flag still works. The variable is now
  `SPARKPLUG_DRAFTER`, and the key in a configuration file `drafter`.
- `--k-policy auto` plans the steps of all requests together: which of them share a step, and how many drafts it checks.
- A request with `logprobs`, `logit_bias`, a penalty, a temperature above 1 or a small `min_p` no longer makes the other
  requests wait for a step of its own: they share its step when that is faster. Every request gets the same tokens as
  before.
- Up to four threads draw the tokens of a step whose sampling the CPU does, and find their log-probabilities: for eight
  requests with `logprobs` in 1.5 ms instead of 5.1, on the fast cores of a DGX Spark. The results are the same.
- Diagnostic bundles hold no IP address and no name given with `--host` any more: they become `address` and `host`. The
  addresses that every machine has stay, such as 127.0.0.1 and 0.0.0.0.
- A bundle that is written after a fault has 6 s to get to the disk, not 2 s (`Shelf::FAULT_GRACE` in `sparkplug-diag`),
  as the disk may be busy.
- `sparkplug convert` refuses the BF16 release of Muse-Glimmer, which it used to quantize to `int4` itself, and names
  the INT4 release instead. Artifacts made that way still open.
- The warning `gpu_throttled` of `sparkplug-live`, and the finding of that name in a diagnostic bundle, leave out the
  software power limit, which many discrete GPUs reach under full load. `/metrics` still has it as a reason.
- `sparkplug-live` holds a server for not ready until its next start once the head screen was wrong about three tokens
  within a minute. After a single one it is ready again in ten seconds, as before.
- `prod-bench gsm8k --gsm8k-concurrency 8 --gate` has a verdict: gate `G-Q1@c8`, with the limits of G-Q1, which stays
  the one for one question at a time.
- A stop has 20 s to save conversations to the SSD (`--ssd-cache`), not 10 s: a drive that others keep busy needs them.
- `sparkplug doctor` warns when so little of the drive is free that the SSD prefix cache would save nothing.
- Two more kinds of loads tell the L2 cache what they read: the router's weights, and the rows that sparse attention
  gathers from the KV cache, as the weight matrices, the experts and the screen of the LM head did before. Building with
  `SPARKPLUG_NVCC_FLAGS=-DSPK_L2_HINTS=0` leaves all of these hints out. What the new ones are worth has not been
  measured on a GPU yet ([ADR-013](docs/ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §8.6).
- A request whose logits are not numbers ends alone, with 500 `numeric_fault`, and the others go on. It used to end them
  all, and the server with them. The server asks for its known answers at once (`--self-check`), and still exits with
  code 9 if one of them is wrong, or with the fourth such request within five minutes. `/metrics` counts them in
  `numeric_faults_total`.

### Fixed

- A float in a tool's schema or arguments that lies exactly between two shortest forms is written as Python writes
  it, so that the prompt is what the model's own template makes.
- The counters of the experts' line kernels are zeroed on the stream of the launches, which then waits for it, and no
  longer on the default stream, which nothing orders before the first launch.
- `sparkplug bench --suite exactness` keeps the draft head on its screen, as every user's engine has it, and turns only
  the screen of the LM head off. It had turned off both, so gate G-X1 did not cover the drafts that users get.
- A full drive keeps no server from starting, and ends the saving to the SSD (`--ssd-cache`) only for as long as it is
  full: what found no room is saved within 30 s once there is some. The start used to fail with exit code 6, and the
  first write that found no room ended the saving until a restart.
- `POST /selfcheck` gets its answer also when the check takes longer than `--client-timeout`. While the server stops it
  is refused with 503 `shutting_down`: its prompts could have pushed out conversations that were still to be saved.
- A stop no longer gives an engine that hangs time to save.
- A stop lets the engine finish every request that it has taken. One that it had taken a moment before was refused with
  503 `shutting_down`, or its stream ended with that error, as if it still waited for a slot.
- A request with drafts reuses a cached prefix only as far as it has the drafter's KV rows, and computes the rest again.
  A request at K = 0 writes none, and nothing said so of the prefix that it left in a slot, in the RAM tier or on the
  SSD. A request with drafts went on from there, and its drafter attended to rows that nobody had written. That can cost
  accepted drafts, and so speed; no token was wrong.
- `prod-bench decode --k 0,…` runs its reference at K = 0 outside the prefix cache, and ends with exit code 1 if the
  server resumes a setting with drafts from what only K = 0 has computed. Sweeps with K = 0 first may show too few
  accepted drafts, and too low a rate, for the other K where the server is an earlier one.
- `Bearer` in `Authorization: Bearer KEY` may be written in any case, as RFC 9110 has it. `bearer` was refused with 401.
- An artifact names the commit of the `sparkplug` that wrote it (`converter.git_sha` in its provenance, and
  `eagle3.grafted_by.git_sha` after a graft), which was always `unknown`. With `--reproducible`, two commits that convert
  alike therefore write files that differ there; the payload, its digest and the `uuid` are the same.
- An error of the CUDA backend gives the shim's reason also for a call that is invalid or not supported. It had named
  the kernel alone.
- The files derived from spark.cu carry its copyright and licence at their head, and NOTICE lists them. It also names the
  projects whose prompts, tokens, numbers and file formats sparkplug reproduces.
- `AsyncStream.close()` of the Python client gives up a request that has no answer yet: while it connects, while it waits
  for the server, and in the pause before it asks a full one again. It had no effect before the answer began. The client
  went on asking, and whoever read the stream waited for that and could get an error for a stream that was closed.
- An `AsyncStream` of the Python client that two tasks begin at the same time is one request. It was sent twice, and the
  server wrote an answer that nobody read.
- A second thread that reads a `Stream` of the Python client at the same time gets a `RuntimeError`, as a second task
  does. The two had got parts of each other's pieces.

## [0.1.0] - 2026-12-22

First public version.

### Added

Engine:

- The `sparkplug` binary with the commands `serve`, `run`, `bench`, `convert` and `doctor` (`sparkplug-cli`).
- An engine with continuous batching for up to 16 concurrent requests, an in-memory prefix cache and a scalar
  reference backend that needs no GPU (`sparkplug-core`).
- CUDA kernels for the GB10 (`sm_121a`) behind a C interface, with decode steps captured as CUDA Graphs
  (`sparkplug-cuda`).
- Speculative decoding that leaves the output unchanged: Multi-Token Prediction with `--mtp-k` from 0 to 7, a draft
  count chosen per step with `--k-policy auto`, and an optional host drafter, `--host-drafter hybrid`
  (`sparkplug-spec`).
- Optional prefix-cache tiers in RAM (`--ram-tier`) and on an SSD, where they outlive a restart (`--ssd-cache`,
  `sparkplug-ssd-cache`).

Artifacts and models:

- The single-file `.splug` format with checksums, its converter from SafeTensors, and the Tekken tokenizer
  (`sparkplug-format`). Recipes: `w25-int4-mxfp8`, `mxfp4`, `int4`, `fp8` and `int4-fp8`.
- NemoChonk-Nano on the GPU; dense GQA and Qwen4 MoE programs on the reference backend (`sparkplug-models`).
- `sparkplug convert --eagle3`, which grafts an EAGLE-3 drafter onto an artifact (`sparkplug-eagle3`,
  `sparkplug-mxfp4s2`).

Server and client:

- An OpenAI-compatible HTTP server (`sparkplug-server`): chat completions with SSE streaming, reasoning and tool
  calls, completions, responses, models, tokenizer utilities, health checks and an OpenAPI description.
- Prometheus metrics, request traces over OTLP (`sparkplug-otlp`) and a self-check of the running engine.
- A Python client that needs only the standard library (`sdk/python`).

Tools:

- `prod-bench`, which measures speed and quality gates against any OpenAI-compatible server (`tools/prod_bench`).
- An evaluation harness for the answers before and after a change (`tools/sparkplug-eval`), and the Kernel Lab for
  launch plans and register budgets of the CUDA kernels (`tools/kernel_lab`).
- A systemd unit, Prometheus rules and a Grafana dashboard (`deploy/`).

Libraries and prototypes that `sparkplug serve` does not offer yet:

- Constrained decoding for JSON and JSON Schema (`sparkplug-grammar`).
- A live dashboard, live metrics and diagnostic bundles (`sparkplug-dashboard`, `sparkplug-live`, `sparkplug-diag`).
- Tensor parallelism over two machines (`sparkplug-tp`), trellis quantization of experts (`sparkplug-exl3`), pruning
  of dead neurons (`sparkplug-prune`), a certified two-stage LM head (`sparkplug-shortlist`) and checked dual-stream
  step programs (`sparkplug-dualstream`).

### Measured

`[MEASURED]` on one calm NVIDIA DGX Spark (GB10, `sm_121a`) with stock `NemoChonk-Nano-95B-A7B`, CUDA 13.0.88, commit
`6562d82`. Throughput is the total over all streams.

| Workload | Configuration | Throughput | ITL p50 |
|---|---|---:|---:|
| Decode, 1 stream | K = 2 | 118.02 tok/s | 17.96 ms |
| Decode, 1 stream | K = 4 | 118.45 tok/s | |
| Decode, 1 stream | K = 7 | 98.10 tok/s | |
| Decode, 4 streams | K = 1, T = 0 | 258.7 tok/s | 25.97 ms |
| Decode, 8 streams | K = 1, T = 0 | 362.5 tok/s | 37.18 ms |
| Decode, 8 streams | 24 rows, `--mtp-full-batch 8` | 347.8 tok/s | |
| Decode, 16 streams | distinct prompts, K = 1, T = 0 | 366.5 tok/s | 74.37 ms |
| `prod-bench`, 8 streams | one prompt shared by all streams | 505 tok/s | |

On the same commit:

- Numerical parity: 5,542 of 5,542 comparisons passed.
- Needle in a haystack at 32K tokens: 3 of 3 found.
- Determinism: 1,768 generated texts were identical across K, batch sizes and 7 builds.
- Tests: 727 on the CPU and 156 on the GPU passed.

### Known limitations

- GPU inference has been verified with NemoChonk-Nano on a DGX Spark only.
- `sparkplug serve` refuses every `response_format` but `text`.
- The quality gate G-Q2 (`spark-real-bench`) has not been run.
- The server has no TLS and listens on `127.0.0.1` by default ([SECURITY.md](SECURITY.md)).

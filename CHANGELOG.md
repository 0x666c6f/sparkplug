# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and version numbers follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Structured output: `response_format` (`text.format` of `/v1/responses`) with `json_object` and `json_schema`, and tools
  with `strict: true`, for the chat formats of Mistral, Qwen4 and Muse-Glimmer. The answer conforms to the schema, or the
  request is refused with the keyword that cannot be enforced.
- Structured output takes more of what Pydantic and Zod write: a `oneOf` whose branches differ in a tag or in the names of
  their members, tuples (`prefixItems`), records (`propertyNames` with a list of names), and `not` with `{}` or `true`.
  `discriminator` is an annotation, so a schema that has one can be strict
  ([docs/V2_GRAMMAR_CONSTRAINED.md](docs/V2_GRAMMAR_CONSTRAINED.md) §4).
- `--on-demand-kv`, off by default: on CUDA the KV rows and indexer keys of the slots get their address space at the
  start and their device memory in chunks when requests reach them. A slot that is released gives back the chunks it does
  not keep for the prefix cache. A request for which the device has no memory gets 429 `memory_full` and ends alone, and
  the other streams go on. `/metrics` has what is reserved, what is mapped and the requests refused
  (`kv_on_demand_reserved_bytes`, `kv_on_demand_mapped_bytes`, `kv_out_of_memory_total`), and
  `memory_plan_on_demand_bytes` for the part of the plan that the start only reserves.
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
  machine. `tools/prod_bench/ledger.py` makes a row from a report. Its rows of 2026-12-23 hold 6562d82 against baffcc4:
  with 16 streams of a prompt each, 367.09 and 430.33 tok/s decode, 17.2 % more; with 8 streams no difference
  `[MEASURED]`. The machine was busy, and which step program the 16 streams ran was not verified.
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
- Artifacts with a 3-tap EAGLE-3 drafter (`sparkplug convert --eagle3`) run its fusion, in the CUDA graphs and on the
  reference backend. It used to be left out with a warning, and the drafter went on from the last layer alone. It has not
  been checked or measured on a GPU yet ([ADR-013](docs/ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §8.4).
- `sparkplug export-taps` writes what a 3-tap EAGLE-3 drafter is trained on: the hidden states after three layers of the
  model, and what the model predicts, in SPK3TAPS shards. The engine reads the sequences, with the engine flags of
  `run`, and the capture reads what its launches leave: the same code on the reference backend and on a device. On a
  GB10 it writes about 1,100 tokens a second and 17.5 GiB for a million tokens of NemoChonk-Nano
  ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §5.1).
- `tools/eagle3_hass_train` makes a set of prompts, collects a running server's answers to them, and trains a 3-tap
  EAGLE-3 drafter on them, for `sparkplug convert --eagle3`. Its drafts are those of the engine, and `--resume` goes on
  with a run that broke off. It turns the shards of `export-taps` into its own and loads the trunk from a `.splug`
  artifact, tested on tiny synthetic models only: no drafter of a model of full size has been trained with it yet.
- `sparkplug-eagle3` replays exported texts with a drafter and counts the drafts that the model would have accepted, at a
  fixed K and at the one that the engine picks (`examples/replay.rs`).
- `sparkplug-dashboard` says what keeps the server from being faster, and what requests waited for before their first
  token: on its page, and at `GET /v1/telemetry/bottlenecks`.
- `sparkplug-tp` goes on alone when the second machine or the link is lost in the middle of an answer: from the last state
  that both machines had, and with the same tokens. The messages of a step have a checksum and a digest of what both must
  have computed alike, so a damaged message and a machine that is out of step end the same way. This has been tested on a
  CPU and on mock adapters only ([ADR-009](docs/ADRs/ADR-009-tp2-connectx7-gpu-rdma.md)).
- `sparkplug-exl3` has a tensor for experts with a bit rate each, `TRELLIS_T16`. No kernel reads it yet
  ([ADR-010](docs/ADRs/ADR-010-exl3-trellis-quantization.md)).
- The certified LM head of `sparkplug-shortlist` can bound the weight of all rows left out together (`with_joint_radius`)
  and begin with a probe of 16 rows (`TwoStageHead::with_probe`). On made-up contexts fewer steps need the full head then,
  and a step rescores fewer rows.
- `sparkplug-shortlist` refuses tiers of a `TieredScreen` that have more rows together than can be counted, or that
  reach beyond any head, with a `Shape` error. `ByteModel::full` and `Geometry::weights` have a value for sides whose
  product is beyond a count, and a hidden vector of zeros has a `cos_top` of 0. `Basis::calibrate` says that it returns
  fewer directions than the rank it is asked for where the samples span fewer.
- `sparkplug-dualstream` says what is wrong with the form of a step program before it looks for races, when each launch
  runs and which lane waits (`schedule`), and which launch wrote what another one reads (`sources`).
- `sparkplug-otlp` can send header fields of the caller's, such as a key for the collector (`ExporterConfig::headers`).
  No command sets them yet.
- `paired_eval.py --resume` goes on with a run that was cut off, and asks only what has no answer yet
  ([docs/EVAL_HARNESS.md](docs/EVAL_HARNESS.md)).
- An alert for requests that end badly, `SparkplugRequestsFailed`, and a panel with the reasons in the Grafana dashboard.
- The Python clients take `keep_alive`, the number of connections kept for the next requests, and `deadline`, the seconds
  a whole request may take, repeats and streaming included. Both are off by default. New with them: `DeadlineExceeded`,
  `close()`, and `with` for both clients ([docs/SDK.md](docs/SDK.md)).
- `sparkplug-core` has the CPU half of a pool of KV pages that all slots would share: the allocator, and the kernels K11
  and K12 for the CPU that read through a page table. It is a proposal. Nothing of it runs in the engine, and a slot
  keeps its rows as before ([ADR-017](docs/ADRs/ADR-017-shared-paged-kv-pool.md)).
- A CPU reference of NemoChonk-Nano's vision encoder and of its preprocessing, with the encoder's contract read from
  the checkpoint. The engine does not read images yet: there is no converter change, no server change and no device
  code ([docs/P6_PIXTRAL_VISION_SPEC.md](docs/P6_PIXTRAL_VISION_SPEC.md)).
- `--prefill-fp8 CLASSES` (off by default) lets a prefill pass multiply the named classes of dense
  matrices on the FP8 tensor core, with the activations rounded to E4M3. **It is lossy**: a prompt's state is no longer
  the one the default path computes, the tokens may differ, and a row prefilled is not the row a decode step computes.
  No weight is copied or requantised: INT4 tiles are the operand as stored. Decode steps and every
  other matrix keep their code, and with the switch off nothing changes. With `all` on the GB10 a cold prefill of
  5,960 or of 8,139 tokens is 12.9 % shorter, and the likelihood of 76,481 tokens of the evaluation harness's texts is
  the same within 0.001 nat a token; 18 of 22 greedy answers take other tokens, and the harness has not judged the
  answers yet. The SSD prefix cache keeps the state of each setting apart
  ([docs/CUDA_KERNELS.md](docs/CUDA_KERNELS.md) K04, [docs/P1_P2_P3_PREP.md](docs/P1_P2_P3_PREP.md) §2.11).
- `sparkplug-core`: `reference::vision::encode_images_traced` shows the rows of every stage of the vision encoder
  (`VisionStage`); `encode_images` is unchanged.
- `sparkplug-format`: example `vision_reference` runs the CPU reference of the vision encoder on a directory of
  published tensors and compares every stage with files of another implementation.
- docs: `P6_PIXTRAL_VISION_SPEC.md` now holds the reference against the published code on the published weights,
  the size of the adapter's two GELUs, the precision a device encoder needs and the reference's CPU times.
- `POST /v1/messages` and `POST /v1/messages/count_tokens`: Anthropic's Messages API over the chat, so that Claude Code and
  the Anthropic SDKs can use the server as it is. Content blocks in both directions (`text`, `thinking`, `tool_use`,
  `tool_result`), tools of the client with every `tool_choice`, `thinking` as a reasoning effort, the API's named SSE
  events and its error envelope, `anthropic-version`, and the key as `x-api-key` or as a bearer token. The usage reports
  the prefix cache (`cache_read_input_tokens`, `cache_creation_input_tokens`). `cache_control` is checked and changes what
  the usage says. Images, documents and Anthropic's own tools are refused by their type
  ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.14).
- `sparkplug export-taps --streams-after L[,L…] --streams-out DIR` also writes the wide residual behind those layers, for
  measuring a drafter that reads other taps than a shard has ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §5.1). The
  `replay` example of `sparkplug-eagle3` takes the lengths of the prompts from the trainer's manifest (`--manifest`).
- [docs/V2_MTP_DRAFTER.md](docs/V2_MTP_DRAFTER.md): how the built-in MTP drafter could be improved, and three drafters
  measured on the same model. The MTP block stays the drafter, and training an EAGLE-3 drafter is set aside
  ([ADR-013](docs/ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §12).
- A request can say how long its cached state is worth keeping once it has ended, and how much it matters beside that of
  others: `prompt_cache_key`, `prompt_cache_retention`, `x_cache_ttl_s` and `x_cache_priority` on the chat, completions
  and responses endpoints. It is a preference: no request waits for it, and one key keeps half of the slots at most.
  `serve --cache-retention-max` bounds the time (an hour); 0 ignores the hints. On a DGX Spark the next turn of an agent's
  conversation of 11,000 tokens has its first token after 0.21 s instead of 2.7 s when ten sub-agents ran in between
  ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.1).
- `cache_control` on `/v1/messages` asks for the same, for five minutes or an hour. The marks of Claude Code's
  sub-agents, which name themselves in a header, keep nothing: so the conversation that waits for them stays
  ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.14).
- `--draft-rule residual` samples the MTP drafter's drafts at a temperature above 0 and keeps them by rejection
  sampling, which keeps more of them than the default, `greedy`: +6.0 % tok/s at c1 and temperature 1.0 over 13
  alternated pairs on the GB10, +5.6 % with an earlier pair of +0.7 % that the main series left out `[MEASURED]`.
  About 92 % of those tokens were reasoning text; answer text gains less. It preserves the distribution of the
  text, and not the tokens of a seed, which also depend on the requests decoded beside it: invariant I8 does not
  hold with it. `--draft-temp-scale` sets the drafter's temperature. At temperature 0, and without the flag,
  every token is as before ([docs/V2_SPEC_TREE.md](docs/V2_SPEC_TREE.md) §5.3).
- `tools/agent_replay.py` replays the recorded coding-agent sessions of TraceBench Agentic (Apache-2.0, downloaded at a pinned
  commit, nothing of it is in the repository) against two servers by turns and compares TTFT, the share of the input read from
  the prefix cache and what became of each conversation's beginning. The prompts are random ids: it says nothing about drafts,
  decode speed or answers, and what it prints is not a TraceBench score.
- The image encoder of the published checkpoint runs on the GPU, in FP32 over its BF16 weights, and is checked on the
  published weights ([docs/P6_VISION_GPU.md](docs/P6_VISION_GPU.md)).
- `/v1/messages` takes tools with `defer_loading: true` and the `tool_reference` blocks that name them in a `tool_result`.
  The model reads the definition of such a tool where it was found, so the prompt before it stays as the cache has it. Claude
  Code finds its tools that way; it needs no `ENABLE_TOOL_SEARCH=false` any more ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.14).
- `/v1/responses` takes `namespace` tools, in which Codex CLI has the functions of its features and of MCP servers. The model
  knows the function `f` of the namespace `ns` as `ns__f`, and the client gets `name` and `namespace` apart. Every request of
  Codex CLI 0.178.0 was refused without them ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.11).
- [docs/CODING_AGENTS.md](docs/CODING_AGENTS.md): how to use Claude Code and Codex CLI with a Sparkplug server.
- `cargo run -p sparkplug-server --example scripted`: a server whose answers come from a file, for trying a client without a
  model. No program that is built for use has any of it.
- `/metrics` says why streams pause: `stream_pauses_total` and `stream_pause_lost_seconds_total` divide the long gaps between
  two tokens (0.1 s or more) by what the engine did meanwhile: read another prompt, gave out a slot, restored from RAM or
  the SSD, captured a graph, ran a slow step or the steps of others, waited for the client, or unknown. The page of a
  request has its worst pauses with their causes, the bottleneck answer has a part `pauses`, and the spans `restore`,
  `first_token` and `decode_step` of the flight record have `from`, `graph_us` and `client_waited` where they apply
  ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.8).
- `/metrics` says how evenly streams write, by how many write at once: `stream_gap_seconds`, `stream_gap_max_seconds`,
  `stream_piece_tokens_total` and, for the slowest stream against the median one, `stream_fairness_ratio`. The Speed page of
  the dashboard has the same as a table, with exact percentiles of the last minute.
- `/metrics` says why prompt tokens were read and not restored: `prefix_cache_read_tokens_total` and
  `prefix_cache_losses_total` tell apart new text, tokens behind the last checkpoint, tokens that a slot, the RAM tier or the SSD
  gave up, and a prompt that leaves the closest cached one at some position. The record of a request has the split and the
  position as `cache_loss`, the `restore` span the main reason, and the dashboard shows both
  ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.8).
- `sparkplug-live` and the Speed page of the dashboard: whether the engine still writes as it did at first. For each number of
  streams and drafts, the rate and the pauses of the first ten minutes against the latest, and how far apart the periods of the last
  24 hours are. The Grafana dashboard has the step time and the pauses against the same hour of the day before.
- `sparkplug bench --suite smoothness --url URL`: 1, 4 and 8 streams (`--streams`) write while never-seen prompts of four lengths,
  the turns of a growing conversation and a prompt with a changing beginning arrive. It reports the pauses between two pieces of text, the
  time lost by cause, the slowest stream against the median one, the time to the first token by what the cache had, and why the
  other tokens were read, in both reports and for `--compare`. The same seed sends the same requests. It judges no gate
  ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §4).
- `serve --dashboard`, off by default: a live page at `/dashboard` with the speed of the server, its pauses and their
  causes, its requests, its memory and its warnings, and the figures behind it as JSON. It answers only to the machine it
  runs on; `--dashboard-allow-other-machines` lets others see it, and with `--api-key` the figures need the key. No
  prompt, output or token id is in it, and no viewer holds up a request or the end of the server. What it costs beside
  steps on the GPU has not been measured ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.15).
- `/debug/bundle` of a server with `--dashboard` writes the diagnostic bundle that `sparkplug doctor --bundle` reads.
- `serve --vision`, off by default: NemoChonk-Nano answers questions about pictures. They come with the request, in base64
  as PNG or JPEG files, in `/v1/chat/completions` and in `/v1/messages`; the server never fetches a URL. `run --vision
  --image FILE` asks about a file.
  `--vision-max-pixels` is the size above which a picture is scaled down, 1,036 x 1,036 unless said otherwise. The image
  encoder runs on the GPU between the decode steps of other requests, and the prefix cache tells pictures apart by their
  pixels in every tier ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.16).
- `sparkplug convert --vision` writes the image encoder into the artifact, and `--base FILE --vision-from DIR` adds it to
  an artifact that is there. Without them an artifact has the bytes it always had
  ([docs/WEIGHT_FORMAT.md](docs/WEIGHT_FORMAT.md) §4.7).
- With `--vision`, another question about a recent picture does not encode it again. What the encoder made of it is
  kept in host memory, up to `--vision-cache-budget`, 256 MiB unless said otherwise, which is 31 pictures of the
  default size. Several requests that bring the same new picture at once have it encoded once.
  `picture_cache_hits_total`, `picture_cache_misses_total` and `picture_cache_bytes` in `/metrics` say what that
  brings ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.16).
- With `--vision`, pictures in the results of tools, in `/v1/messages`, `/v1/responses` and `/v1/chat/completions`,
  and `input_image` in `/v1/responses`. So the model sees a picture file that Claude Code reads, one that Codex looks
  at with `view_image`, and one that is attached with `codex exec -i`.
- The live page of `serve --dashboard --vision` has a card for pictures: what the rows that are kept and the pictures of
  requests take and may take, and the settings that they go by. The two have rows of their own in the plan of memory, and
  the row of the process's memory (`host_anon`) has the rest. `/debug/config` has these settings, and `/metrics` has them as
  `picture_…` gauges, with `picture_request_bytes` for what requests hold now.
- `serve --kv-pool POSITIONS`, off by default: the slots share one pool of KV memory instead of having memory for
  `--max-context` tokens each. A prefix that conversations have in common is held once, and a conversation stays when its
  slot goes to another one, until its pages are needed. A request waits while the pool has no room for it, `doctor`
  counts the pool, and `/metrics` says what is in it (`kv_pool_*`). The tokens are the same either way
  ([ADR-017](docs/ADRs/ADR-017-shared-paged-kv-pool.md) §14).
- `tools/speed_bench`: a runner for NVIDIA's SPEED-Bench against a running server. For each task category it reports the
  acceptance rate of every draft position, the acceptance length and the decode rate, and `compare_outputs.py` says whether
  two runs gave the same answers. The dataset is downloaded at a pinned revision when a run needs it; none of it is in the
  repository ([tools/speed_bench/README.md](tools/speed_bench/README.md)).
- `/metrics` says how many step programs the engine keeps as CUDA graphs (`step_graphs`) and what they take of the host's
  memory (`step_graph_host_bytes`): an estimate, by what the process grew while each was captured. The dashboard shows
  both with the memory, and their growth no longer counts as a leak there. There are at most as many graphs as shapes of
  a step ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §9.3).
- `tools/agent_replay.py` asks for `/metrics` every 15 s while a leg runs (`--scrape`), keeps the page before and the one after
  it, and its table says why the server read tokens again and why streams paused, where the server counts that. Asked only at the
  end of a leg, a server knew the pauses of the last minute alone.
- `--mtp-reuse-selection`, off by default: the drafter's passes after the first attend to what the first pass selected
  and to the drafts since, instead of scoring the whole context again. The drafts may differ, the emitted tokens do not
  ([docs/P1_P2_P3_PREP.md](docs/P1_P2_P3_PREP.md) §4).
- `--layered-prefill-rows N`, off by default: a pass over long prompts beside running streams may have N rows in place of
  the 1,024 of `--interleaved-prefill-rows`, cut between the layers of the model into parts of about the same length as
  before. The streams have a step after each part, so they pause no longer at a time, and the prompts are read in less
  time altogether, because each layer's weights are read once for all of these rows. The answers do not change
  ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §7.3).
- `x_named_tool_only` for chats, `/v1/responses` and `/v1/messages`, off by default: with a function named in
  `tool_choice`, every call of the answer is of that function. Without it only the first one is, and those behind it
  can be of any tool of the request.
- `x_resume_items` for `/v1/responses`, off by default: the items of an answer that was cut go on exactly where it
  was, also after a second cut. A thought that the model had closed is `completed`, so it is not opened again, and the
  pieces of one text are joined without the blank line that a string in a JSON answer cannot have.
- `x_require_prompt_scores` for `/v1/completions` with `echo` and `logprobs`, off by default: a prompt whose tokens
  cannot all be listed, because other requests have the pages of `--kv-pool`, fails the request with 429
  `memory_full`. Without it the list ends early with `finish_reason: "length"`, and `best_of` can choose such an
  answer.
- `serve --effort-none hold`: an answer to `reasoning_effort: "none"` has no reasoning. NemoChonk-Nano has no such effort and
  reasons all the same if a prompt only leaves it out, so a short `max_tokens` could end before the first word of the
  answer. With the flag the prompt ends in an empty reasoning section, and the answer cannot open another. That also goes
  for requests to `/v1/messages` that do not turn `thinking` on. It is off by default (`ask`), since answers without
  reasoning are weaker ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.4).
- [Optional replica proxy](docs/OPS_DEPLOY.md#one-address-for-independent-replicas) for agent sessions. It
  prefers the server that handled the conversation and skips unavailable or full servers before dispatch.
- `serve --ordered-choice-roles`, off by default: a Chat stream sends the role chunk of its choices in index order, so a
  streaming client that stores choices by index, such as `client.chat.completions.stream()` of OpenAI Python, does not
  meet a later choice before an earlier one ([SDK](docs/SDK.md)).
- [Coding agents](docs/CODING_AGENTS.md) shows a Pi provider for `/v1/responses` whose thinking levels map to efforts
  that the default server accepts.
- `serve --fork-sub-agents`, off by default: a sub-agent of `/v1/messages` that begins with the whole conversation of its parent
  takes another idle slot, as long as a cache hint keeps the parent's. The parent's next request finds its state where it left it.
- With the optional `x-sparkplug-require-complete-batch: true` header, Chat reports `length` when a token limit cuts
  short a choice with several automatic tool calls. Clients such as Pi can then retry the whole batch.
- With the optional `x-sparkplug-size-errors: compact` header, Chat, Responses and Messages start the error message
  for an oversized body with `Input too large.` so clients such as Vibe can try a shorter history.
- `serve --parallel-encode` can use a spare request reader to tokenize long text chats in Mistral's format.
  It keeps the same token IDs and is off by default.
- `EngineConfig::retry_shared_pages` lets the head of the shared KV queue retry when a prefill pass
  completes a page it can inherit. It is off by default and requires room for each full answer.
- `/v1/messages` reports how many output tokens went to thinking when the request includes
  `thinking-token-count-2026-05-13` in `anthropic-beta`.
- NemoChonk-Nano can use the effort Pi selects for each turn on `/v1/messages` and `/v1/messages/count_tokens`.
  This requires adaptive thinking, the per-message effort beta and `x-sparkplug-turn-effort: true`. It is off by default.

- `serve --max-context 1048576 --kv-pool 2097152` opens the native window on artifacts that declare it.
  The default stays at 131,072 tokens with private slots. `prod-bench long --context 1048576` checks recall
  and decode there, and reports cold latency only when the server confirms zero cached tokens.
- `--vision-cache-next-use`, off by default, protects cached picture rows a prompt needs before its next use of
  a repeated picture, as well as rows other active cache readers still need. Benchmark reports record the option.
- `convert --shortlist-first N` enables MTP drafting from the first N tokenizer IDs of NemoChonk-Nano, without
  a list file. It is off by default. The plan distinguishes assumed rows from actual output, conversion warns
  before omitting the draft head, and `doctor` reports the requested and maximum MTP K.
- `serve --cache-grammars` reuses compiled response schemas and strict tool parameters across requests in the same
  cache group. It is off by default and intended for trusted traffic ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.5).
- `--vision-repetition-penalty`, off by default, counts marked prompt image tokens for an active repetition penalty.
  Benchmark reports record it separately from `--vision-cache-next-use`.
- Optional `x-sparkplug-tool-changes: true` on Messages and token counting for NemoChonk-Nano. Pi can add or
  remove client tools without rewriting the start of the prompt. This can change the answer and is off by default.
- Standalone CPU dry-run sprint tools propose queue order and record local experiment or gate state on explicit,
  disposable inputs; they do not authorize or launch work ([tools/sprint/README.md](tools/sprint/README.md)).
- Opt-in `bench --exactness-digests` records rendered input and greedy output token digests for the public
  built-in G-X1 prompts. `--compare` can surface changes across matched builds.
- `prod-bench matrix-coverage` reports gaps in the planned matrix's references offline, before a server is needed.
- `bench MODEL --suite decode --k 2 --record-decode-evidence --report FILE` records input and generated token IDs
  and per-pass decode windows for a local greedy run. The [agent harness](harness/README.md) uses these
  records to check token parity and match memory samples to warm passes against a frozen baseline.
- [DSA verification](tools/ci/README.md#selecting-a-backend-for-dsa-verification) reports tests that still need
  a GPU when the device is busy. The K11 scan test now also runs on the CPU in the kernel checks.
- [gpuq](tools/gpuq/README.md) queues local GPU commands by priority and runs benchmarks alone under the shared GPU lock.
- Python clients can opt into `require_complete_batch=True` to prevent `run_tools` and `arun_tools` from
  running the first tool of an unfinished Chat choice, Response or completion read with `prompt.read`.

### Changed

- Long prompts on GB10 use a dedicated selector above 4,608 visible positions and overlap KV and
  expert data copies with computation. The selection order and tie rule stay the same.
- A shared KV admission or growth with no source prefix now checks unreserved page availability directly, without
  allocating and scanning a vector of zero reference counts. Decisions and reservations are unchanged.

- A conversion of a hybrid checkpoint names the vision encoder that it leaves out, in the plan and in the notes of
  `META_PROVENANCE`.
- A conversion refuses what no runtime can use: a norm epsilon or a factor of Muse-Glimmer or of a drafter that is 0 or
  infinite in FP32, a context of 0 tokens, W25 experts with a side that is no multiple of 64, a `tekken.json` that does
  not load, and a shortlist for a hybrid checkpoint without a draft layer.
- When its memory is full, the prefix cache keeps longest what the next request with the same beginning resumes from: the
  points where requests have parted from a cached conversation go after its regular checkpoints, and the deepest
  checkpoint before the end of its last prompt goes last.
- `--host-drafter off|hybrid` is now `--drafter mtp|hybrid`. The old flag still works. The variable is now
  `SPARKPLUG_DRAFTER`, and the key in a configuration file `drafter`.
- `--k-policy auto` plans the steps of all requests together: which of them share a step, and how many drafts it checks.
- `--k-policy auto` also goes by how sure the draft head is of each draft, and not only by how often a request's drafts
  were right so far ([ADR-003](docs/ADRs/ADR-003-strict-c1-v1-fifo.md#what-a-row-is-worth)). The tokens are the same. What
  it gains has not been measured yet.
- One step program takes up to 16 requests and 32 rows, where 8 and 24 were the most, so 16 requests no longer need two of
  them for a token each. `--step-batch` is 16 by default, not 8. What it gains has not been measured on a GPU yet.
- Prompts that are ready at the same time are read in one prefill pass, up to `--max-prefill-rows` together, or
  `--interleaved-prefill-rows` while others decode. Each of them used to take a pass of its own, as it still does with
  the programs of Qwen4 and Muse-Glimmer.
- `--head-audit` is 128 by default, not 0: every 128th step that the screen of the LM head decides is checked against the
  full head, and finished from it where the two disagree. `--head-audit 0` turns this off.
- A request with `logprobs`, `logit_bias`, a penalty, a temperature above 1 or a small `min_p` no longer makes the other
  requests wait for a step of its own: they share its step when that is faster. Every request gets the same tokens as
  before.
- Up to four threads draw the tokens of a step whose sampling the CPU does, and find their log-probabilities: for eight
  requests with `logprobs` in 1.5 ms instead of 5.1, on the fast cores of a DGX Spark. The results are the same.
- With `--draft-rule residual`, a step that the CPU samples because a screen overflowed finds its tokens in less than a
  third of the time: 4.7 ms instead of 17 for the coupled rows of 16 requests that keep 700 of 131,072 tokens each, on one
  slow core of a DGX Spark. The tokens are the same.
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
- A prompt that is not in the prefix cache is read in about 20% less time: 5,960 tokens in 1.35 s instead of 1.68, 8,139
  in 1.84 s instead of 2.30, on a DGX Spark. The gates on these times, 1.703 and 2.325 s, were missed when other work
  kept the CPU busy; now a prompt takes a fifth less than they allow. The tokens and their log-probabilities are the
  same bit for bit ([M2_NOTES](docs/M2_NOTES.md) §1).
- A request whose logits are not numbers ends alone, with 500 `numeric_fault`, and the others go on. It used to end them
  all, and the server with them. The server asks for its known answers at once (`--self-check`), and still exits with
  code 9 if one of them is wrong, or with the fourth such request within five minutes. `/metrics` counts them in
  `numeric_faults_total`.
- With the dual stream, which `--no-dual-stream` turns off, a step runs experts on the second stream only where a check
  finds that the two streams touch different memory. The CUDA shim refuses a fork or a join out of order. Neither has run
  on a GPU yet.
- `sparkplug convert` refuses a checkpoint whose SafeTensors headers do not describe its files, with exit code 7 and the
  name of the file: tensors that share bytes, bytes that belong to none, a name that is there twice, a tensor in two
  shards. A directory with two sets of shards was converted before.
- An artifact that has a metadata section twice, or payload sections that overlap, is refused when it is opened. A section
  of a kind that this version does not know may start at any byte.
- `sparkplug bench` looks at its files and flags before the first suite. A run that fails later keeps what it has
  measured: `incomplete` in the report says why it ended, and its verdict is never `pass`.
- `sparkplug bench` holds each engine that it opens against the memory that is available, before it takes any, and
  leaves a twentieth of the machine free. A run over several K or suites that has no memory for its next engine ends
  there with exit code 5, keeps what it has measured, and names the `--k` that measure the rest in a process of
  their own ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §4).
- The systemd unit gives the server less: no capability, no home directories, no other user's processes, no core dumps, and
  only three directories of its own to write to. An artifact in a home directory and an SSD prefix cache on another drive
  need a drop-in ([docs/OPS_DEPLOY.md](docs/OPS_DEPLOY.md) §4).
- Libraries that do the same in less time on the CPU: `sparkplug-exl3` encodes three to five times as fast,
  `sparkplug-mxfp4s2` packs and checks experts in a tenth of the time, `sparkplug-prune repack` takes about half as long,
  and the verifier of `sparkplug-spec` takes less for long lists of candidates.
- The documents in `docs/` have been held against the code. Dated decisions keep their text and have notes on what has
  changed since.
- `sparkplug-grammar` refuses a name or constant that cannot be written between the tags of a call at its place in the
  schema, for example `#/properties/a>b`, and no longer at `#`. The refusal of a tool's name has no place in a schema
  and names none.
- The drafter trainer in `tools/eagle3_hass_train` does not step the optimizer for a step whose batches have no row to
  learn from (only prompt rows): it says so on stderr, and the log has `loss=none` for it. Not run yet with PyTorch.
- `run --backend shadow` exits 9 when a comparison is out of tolerance or the device did not run a kernel. It prints
  its answer first and puts the table and the verdict on stderr. It exited 0 before.
- `doctor --json`: the artifact check no longer has `unfused_drafter`, which was false for every artifact.
- A restore from the SSD prefix cache reads the next run of records while it checks the hashes of the current one. On the
  GB10 the median restore of 8,096 tokens went from 37.6 to 29.0 ms and that of 32,130 tokens from 98.2 to 78.3 ms, over
  7 pairs `[MEASURED]`. The store holds a second read buffer of 32 MiB
  ([ADR-008](docs/ADRs/ADR-008-ssd-prefix-cache.md)).
- The CUDA ABI is version 2: a slot record (`SpkSlotView`, 296 bytes) can name a page table, and K11 and K12 then find a
  position's KV row and indexer key through it. The engine names none, so its slots, its memory and its bits are what
  they were; only tests give a table ([docs/ADRs/ADR-017-shared-paged-kv-pool.md](docs/ADRs/ADR-017-shared-paged-kv-pool.md), stage 1).
- `prompt_cache_retention` has to be `in_memory` or a time such as `24h`, and `prompt_cache_key` a string. Anything else
  is refused with 400; it was ignored, or on `/v1/responses` accepted without effect.
- `sparkplug bench` ends with exit code 8 when a gate was judged and failed, without `--gate` too. It printed FAIL and ended
  with 0 unless `--gate` was given. A script that goes on after such a run has to accept 8, as `deploy/soak/soak.py` does.
  `--gate` still asks for more: that a gate was judged and passed.
- Some figures of `sparkplug bench --url` mean something else than before. TTFT is the time to the first token also where that
  has no text, as with a model that reasons, and decode-only tok/s counts from there; it was the first token with text.
  `decode` asks a sparkplug server for `ignore_eos`, so that every pass has `--max-tokens` tokens. `mean_accepted_tokens` is
  of the steps of the run and not of the server's life. A first pass whose prompt came from the prefix cache is `first` and
  not `cold`, and has no `cold.*` metrics. Reports name this as `figures` 2, and
  `--compare` lists it as a difference to an older one ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §4). The `windows` of a soak,
  in process too, count a request that was refused at first once, when it is answered.
- Every 503 (`not_ready`, `queue_timeout`, `shutting_down`), and the 529 that `/v1/messages` makes of it, has
  `Retry-After: 5`. Codex CLI asks again 30 times either way: that took 25 s without the header and 145 s with it
  `[MEASURED-CPU]`.
- `/v1/messages` ends an answer with `stop_reason: "model_context_window_exceeded"` where the context was over before
  `max_tokens`, as Anthropic does. It said `max_tokens`.
- Long prompts are read faster, with the same bits. The 4-bit experts have a prefill kernel of their own
  (`k_expert_mxfp4_gemm`), and passes of 32 rows or more scan the index of the sparse attention in tiles
  (`k_dsa_scan_rows`). On the GB10 a cold prompt of 8,192 tokens went from 4,209 to 1,930 ms with the 4-bit artifact and
  from 1,845 to 1,807 ms with the 2.25-bit one, and one of 32,768 tokens from 17.77 to 8.15 s and from 8.33 to 7.67 s,
  medians of 5 pairs `[MEASURED]`.
- The model with 4-bit experts decodes 14 to 15 % faster with one stream, 27 % with four and 30 % with eight, with the
  same bits, medians of 4 pairs on the GB10 `[MEASURED]`: the experts' second matrix is stored by column in device
  memory, and a step does not read the columns that a zero multiplies. A cold prefill takes 1 to 2 % less time. The
  artifact does not change, and the 2.25-bit version is computed as before. `--no-w2-columns` turns it off
  ([docs/CUDA_KERNELS.md](docs/CUDA_KERNELS.md), K08).
- The model with 4-bit experts decodes 1 % faster with one stream and 2 % faster with four and with eight, with the same bits,
  medians of 4 pairs on the GB10 `[MEASURED]`: a step reads the first matrix of an expert once for up to eight of the rows that
  chose it, and not for three. What a row computes does not depend on which rows share its step
  ([docs/CUDA_KERNELS.md](docs/CUDA_KERNELS.md), K08).
- With `--vision`, a request may have as many pictures as the context has room for. It was 8, those of earlier turns
  included, so an agent's session was refused from its ninth picture on. What is limited now are the pictures that the image
  encoder has to read for one request (`--vision-max-new-pictures`, 100) and the memory for the pictures of all requests
  (`--vision-request-budget`, 512 MiB, in the memory plan). A refusal names the option that sets its limit, that of
  a request larger than `--max-body-bytes` too. A picture that the server has seen before is not decoded again, and
  requests with new pictures take turns at the encoder ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.16).
- **`sparkplug convert` without `--w25` now makes a larger artifact.** The default recipe for NemoChonk-Nano is `mxfp4`, which
  keeps the checkpoint's own routed experts at 4 bits: a file of 54 GB, not 32, and 21 GiB more memory when it is
  served. It answers more questions right in strict JSON and is slower, by 4 to 6 % with one stream and 10 to 12 % with eight.
  Before, the command ended with an error that asked for the file. To get the artifact with the experts at 2.25 bits,
  give `--w25 FILE` as before: `--recipe auto` then picks `w25-int4-mxfp8`, and the file it writes has not changed.
  `convert` says on stderr which recipe it took and why. `bench` and `prod-bench` judge the gates of speed, time and size on
  `w25-int4-mxfp8` only, and G-X1, G-S1, G-I1, G-A2 and the long contexts on both
  ([ADR-018](docs/ADRs/ADR-018-mxfp4-experts-by-default.md)).
- Shapes of a step whose programs are the same launch for launch share one CUDA graph. The engine captures fewer of them, so
  it holds less host memory and fewer steps wait for a capture. The step costs and the telemetry still go by the shape
  ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §9.3).
- Decode over long contexts is faster, with the same tokens: the rows of a step have kernels of their own for the scan and the
  selection of the attention index (`k_dsa_scan_step`, `k_dsa_select_step`). At 129,939 tokens a step of one stream takes 20.55 ms
  instead of 22.06 with the 4-bit experts, which is 103.3 tok/s instead of 96.3. At 522,013 tokens it is 81.8 tok/s instead of
  59.2, and at 6,000 as much as before `[MEASURED]` ([docs/CUDA_KERNELS.md](docs/CUDA_KERNELS.md), K11).
- The server remembers how far each stop string has matched. When a long run of repeated text almost
  matches a stop, the server can release the text without searching it again at every position.
- The tokenizer can merge equal pairs together in a long run of the same byte, such as spaces.
  It keeps the same token IDs and avoids allocating a heap entry for every pair in the run.
- The server skips resizing pictures that already have the dimensions the encoder needs. It normalizes
  their bytes directly, saving a full copy of the pixels in floating point.
- With a presence or frequency penalty alone, the host sampler skips counting the prompt before the first draw.
  A repetition penalty still counts both the prompt and the answer.
- `serve --openai-effort-aliases` lets NemoChonk accept `minimal`, `medium` and `xhigh` from OpenAI clients as
  `low`, `high` and `max`. The option is off by default ([API and CLI](docs/API_AND_CLI.md) §6.1).
- A Rust-only change in `sparkplug-core` no longer recompiles the CUDA kernels. The build still checks the C headers
  against the Rust layouts and constants.
- For `echo` with `logprobs` and `max_tokens: 0`, the engine can score the supplied prompt tokens directly.
  Windows scored this way contribute no constraint masks or redraws to the counters.
- Single-row Nano router calls without a step control block (the MTP draft router at one stream and a one-row prefill)
  use a 32-block BF16 tile kernel with the prefill GEMM's accumulation order, leaving direct K04 linear prefill
  unchanged. Kernel Lab now accounts for the draft gate and the single-row gate separately from the trunk decode gate.
- `--layered-prefill-rows` also cuts passes over text with `--vision`, as long as no picture is encoded or waited for. A
  picture that arrives during such a pass waits for its last part.
- The CUDA image encoder loads each block of queries once and shares attention weights across lanes. This speeds up
  large images while keeping the same order of FP32 operations.

### Fixed

- `prod-bench matrix` refuses report paths that alias one another or a reference before connecting.
  An explicit refresh may still read and write the same reference.
- In an explicitly enabled shared KV pool, published conversations no longer fill the checkpoint budget that
  working slots need. Older histories may be evicted sooner; the shared pool remains off by default.
- SPEED-Bench saved answers keep token count provenance; estimated or legacy unknown counts cannot establish exact equality
  or count-only divergence.
- A start that finds two different checksum failures on successive device copies now reports a device fault (exit 9),
  allowing the bounded systemd restart policy. Identical failures still return invalid artifact (exit 3). Neither
  failure permits serving damaged weights.

- A device that runs out of memory or fails while weights are placed is no longer reported as an error of the file.
- `convert --verify` calls an artifact whose tokenizer does not parse an invalid artifact, and a W25 file that is cut
  short no W25 file, instead of an I/O error.
- `sparkplug export-taps --backend shadow` holds the capture to what it compares. It used to compare every launch and
  ask for none of it: an export ended with 0 and its shards, whatever the device had made. A comparison out of
  tolerance, or a kernel family that the device does not run, now ends it with 9 before the sequence is written, and
  the table and the verdict of `bench --suite parity` go to stderr
  ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §5.1).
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
- `close()` of a `Stream` of the Python client over https harms nothing else in the program when another thread is reading.
  It had closed the socket under that thread, which could then write to a file or a connection that the program had opened
  since.
- A schema with very many alternatives no longer holds up the other requests. What a step asks of the grammar took up to
  27 ms with one that keeps 4,913 alternatives open, and takes 0.4 ms now `[MEASURED-CPU]`.
- A schema can no longer cost the server far more than its length. One with a long constant behind 20,000 references took
  39 s to compile, another one 25 s and 11 GB. Such schemas are refused as too complex within 0.2 s `[MEASURED-CPU]`.
- `--max-body-bytes` bounds what request bodies take in memory on their way in. A body in small pieces took up to 91 times
  its size, and nothing bounded all of them together. Now they share room for four of the largest, and one that finds none
  waits until others have been read.
- A damaged record of the SSD prefix cache (`--ssd-cache`) costs a request only what hangs from it: the request goes on
  from an earlier restore point, where it used to compute its whole prompt again. A read that fails is tried once more.
  `sparkplug_ssd_prefix_cache_shortened_reads_total` and `sparkplug_ssd_prefix_cache_read_errors_total` count both.
- Traces (`--otlp-endpoint`) are no longer lost when many requests end at once, when the collector answers more slowly
  than they come, or when it is busy while the server stops. Those that cannot be delivered are counted, and the log says
  how many.
- A graph capture that breaks off is ended, and what follows runs on the main stream. It had left the device in the middle
  of the capture.
- `--trace-out` empties none of the files that a command reads. `run` and `serve` emptied the artifact if the flag named
  it, and `run` the prompt. Every command refuses such a call with exit code 2.
- `run`, `convert`, `doctor` and `serve --self-check-record` end with exit code 6 if what they print cannot be written, as
  on a full disk. `run` had ended with 0.
- `--router-cum-mass` has to be above 0 and at most 1, and `--router-min-k` at least 1. NaN cut the routes of every row to
  the fewest allowed, 0 for both left none, and the output was still called lossless.
- A variable of a flag that is on or off, such as `SPARKPLUG_NO_TELEMETRY`, only overrides the configuration file when it
  is 0. It had counted as the flag, and so excluded others, such as `--otlp-endpoint`.
- `sparkplug bench --suite cold-start` starts its servers with every flag that its report lists, also `--ram-tier`,
  `--ssd-cache` and `--k-policy auto`, and without the shell's variables that `serve` reads.
- A model that fails to load gives back the device memory it had taken.
- `sparkplug convert --eagle3` refuses a drafter with values that are not finite, or that its format has no value for. It
  had taken them, and written some as NaN. A drafter with a row of zeros is no longer refused.
- A reader refuses an artifact whose header promises less alignment than this version's, whose index region is longer
  than 1 GiB, whose footer has anything in its reserved bytes, or in which two tensors have one name, or names that
  are together longer than the string table. `sparkplug convert` refuses numbers of `params.json` and `config.json` that
  no model has, a `tekken.json` with a token in it twice, a second conversion into the same temporary file, and, where
  it verifies, the sources of another model ([docs/WEIGHT_FORMAT.md](docs/WEIGHT_FORMAT.md) §8.2, §9).
- `sparkplug doctor --bundle` tells steps apart by the window of their program, as `/metrics` does. It had called a step
  slow, or a stall several, only because the requests of the program had different numbers of drafts. A clock that was
  set, or a machine that slept, no longer makes up a hang or hides one.
- Diagnostic bundles leave out more secrets and more of what requests say: values in debug output of several lines, in
  JSON that is cut off, in URLs, and under more names. Bundles that are finished in the same millisecond no longer replace
  each other.
- `sparkplug-live` counts fast streams, late steps and shared prefill passes as they are, and goes on after a page of
  `/metrics` that it cannot read. It no longer warns of slow steps because of a long context, of a stall after one or two
  steps, of a stuck engine after a pause of the whole process, or of a wrong head screen before it has a first page.
- The page of `sparkplug-dashboard` copes with a bad connection. A stream that broke right after its start was asked for
  every second, a question without an answer was never asked again, and a broken frame took the place of the last good one.
  On a slow line, events no longer wait behind newer frames.
- `sparkplug-prune` writes over none of the files that it reads: `repack model.splug -o model.splug` had replaced the
  model with the pack. It called a pack lossless that left out a unit of a gated expert with an Inf or NaN in its weights,
  and keeps such units now. Checkpoints and artifacts that it had misread are refused.
- The verifier of `sparkplug-spec` never emits a token that the model rules out, at any temperature, and counts every
  entry of a token that a drafter declares twice. The steps of the engine did not reach these cases.
- `sparkplug-mxfp4s2` refuses descriptors and records of format 22 that contradict themselves, and says where. Sizes that
  do not fit 64 bits had wrapped.
- `sparkplug-tp`: timeouts without end no longer panic, a wait for a message that nobody can send is refused, and a machine
  that was started again may connect again.
- `sparkplug-tp-bench` refuses an option that its run would not use, with exit code 2 and the name of the option: its
  rows had been those of another run than the one asked for. The line of the pins names each rank that the run knows,
  under its own number. A rank that gives up, or that ends before it has dialed, no longer keeps the other one waiting
  ([docs/V2_RDMA_TRANSPORT.md](docs/V2_RDMA_TRANSPORT.md) §4.2).
- The alert `SparkplugStreamsStall` fires with Prometheus 3 too, and `SparkplugBacklog` no longer within a minute of a
  start. `sparkplug-wait-ready` asks this machine, whatever proxy is set. The soak ends its servers when it is stopped.
- In `prod-bench`, a request that the server gave up, or whose answer breaks off, has failed. It had counted as an answer,
  and a gate could pass on it. A run that the server, the disk or a closed pipe ends early keeps what it has measured, and
  flags that would measure nothing are usage errors.
- The tools of `tools/sparkplug-eval` give up a request that has no event for `--request-timeout`, also if the server
  keeps the connection alive with comments. A malformed reply costs its own question and not the whole run, and a gate
  that has nothing to judge no longer passes.
- `tools/step_sim --json` writes the costs of the kernels that `--build` names. It had written those of the newest for all
  of them. Steps that no program takes, and factors that make no sense, are refused.
- The checks of `tools/kernel_lab`, `tools/p4_p5_proto` and `tools/ci`, and those of the scripts that go through a
  checkpoint or the compiled kernels, fail where they could not look. Several had passed without having checked anything.
- `sparkplug-prune` takes an MXFP4 weight for non-finite also where its code and its scale give an infinity in FP32, and
  never drops the column of one. It numbers layers by the number in their name, so that block 10 comes after block 2,
  and reads a release that has its weights in two layouts from the consolidated shards alone. A SafeTensors header with
  a name in it twice, with tensors that overlap, or of more than 256 MiB is refused. A standard output that cannot be
  written is an error with exit code 1, and the file of `--json` is there all the same.
- A damaged block in the manifest of the SSD prefix cache (`--ssd-cache`) costs the transactions in it and what hangs
  from them, and no longer every transaction behind it. A write that finds no room where the store had seen some, under
  a quota or because another program was faster, costs its transaction and not the saving
  ([ADR-008](docs/ADRs/ADR-008-ssd-prefix-cache.md)).
- `tools/kernel_lab/plan.py --check` knows the steps that audit the head, finds prefill passes of any length and start,
  leaves out a last step that the trace cut off, and goes on after an export that it cannot read. An export that is
  still being written is refused ([docs/KERNEL_LAB.md](docs/KERNEL_LAB.md) §1.3).
- `tools/p4_p5_proto/patches/p4-compact.patch` applies to the crate as it is. It gives no entry to the routes of an
  expert that is not there, and `k_expert_batch_w1` takes 74 registers with it, 72 without.
- `paired_eval.py` compares Muse-Glimmer and Qwen4 under a constraint too. Their files still said that the server holds
  only NemoChonk's chat format to a schema, so the axis was skipped for them.
- The memory plan of `serve`, `run`, `bench` and `doctor` has the scratch memory of `--expert-ring` as the engine
  allocates it. It had planned 622 MiB more for the real model, the scratch without the ring, and could refuse a start
  that fits.
- `bench --suite decode` reports `mean_active_k`, the routes that a row takes in an expert layer: from the engine's
  counters, or between two readings of a server's `/metrics`. It had always been `null`.
- `sparkplug doctor --backend shadow` fails with a `--residency` that `serve` refuses for it (`device`, `pinned`,
  `hybrid`, `pageable`). It had said nothing of it, and a `serve` with the CUDA backend then ended with exit code 2.
- `sparkplug-exl3` refuses a recipe that does not have a rate for every routed expert of every MoE block, and a rate
  option whose bytes are not those of its rates: such a recipe was solved for one artifact and written as another. A
  size too large to count is the largest size and no longer what is left of it. Decoding with a code that the format
  does not have ends with what is wrong with the code, and no longer with states of zero
  ([ADR-010](docs/ADRs/ADR-010-exl3-trellis-quantization.md)).
- `sparkplug-grammar`: a refusal that ended at a `false` schema had an empty place, "(at )". With `max_depth` 65535,
  a bracket behind the last level overflowed the level count (a panic in debug builds).
- `sparkplug-prune`: `--epsilon inf` and `--epsilon NaN` are told that an epsilon is a finite non-negative number, by
  `analyze` and by `repack`. `calibrate` refuses a `--target-k` that no thresholds meet also with `--max-kl`, instead
  of reporting that the cap keeps it out of reach. A `.splug` of an unknown major version is refused as that, with its
  path, and not as a prune pack.
- `sparkplug-dualstream check` counts the findings beyond the 65,536 that the validator keeps.
- `sparkplug-tp`: a candidate from the other rank that is no token of the vocabulary is a protocol error, not the next
  token. With `rdma`, exchange windows that differ only in the sizes or rails of their mailboxes are no longer described
  twice with the same words.
- `taps_input.py` refuses an `--output` that names no file in one line instead of a traceback.
- A device that runs out of memory while the weights are placed on it exits 5, and one that fails there exits 9. Both
  exited 6, as if the file could not be read.
- `serve` counts the panics of its HTTP and background threads in `panics_total`; they stayed 0.
- With `serve --vision`, a damaged PNG or JPEG file that stops its decoder no longer counts in `panics_total`, and no
  longer prints a panic in the log. It is refused with 400, as before. Any client could raise that counter, which should
  stay at 0. A panic anywhere else still counts.
- `serve --backend shadow` warns in the log when more comparisons are out of tolerance, and prints the table when it
  stops. Nothing read the record before.
- The help of `convert --verify` names exit code 6 for a file that cannot be read.
- The documentation of `artifact_bytes` in `sparkplug-exl3` says that it is a lower bound of the file's size.
- `/metrics`: the `_count` of a histogram is its `+Inf` bucket also when the page is written while values are recorded.
- `logit_bias`: a key is digits only (`"+5"` is refused), and what several spellings of one token id (`"5"`, `"05"`) add
  up to has to be in [-100, 100].
- `/v1/completions` with `--strict-requests` takes `response_format` `{"type": "text"}` and `null` as it does without
  the option, and refuses a JSON format with the same error in both.
- `/v1/chat/completions` and `/v1/responses`: with `tool_choice: "required"` or a named function every call has the name of
  a tool of the request, also if none is `strict`. `ignore_eos` with such a request is 400 `invalid_value`; only a named
  function with `parallel_tool_calls: false` still takes it.
- `sdk/openapi.json` describes `/v1/messages` and `/v1/messages/count_tokens`, and all that a 429 can mean.
- `/v1/responses`: the `response.failed` of a request that found no memory has the code `memory_full`, and that of an answer
  that cannot go on `invalid_value`. Both were `server_error`.
- An error of an answer that has begun names the field of its endpoint: `text.format` in `/v1/responses`,
  `output_config.format` in `/v1/messages`.
- `/metrics`: `device_errors_total` no longer counts requests that were refused with 400 or 429 after they had begun.
- `/metrics`: a request that got 503 `queue_timeout` is `rejected` in `requests_total`, and no longer `cancelled`.
- `/v1/completions` takes `echo` with `logprobs` and `ignore_eos` together: the tokens of the prompt are listed, and the
  answer behind them goes on past its end.
- `/metrics` has `constraint_masks_total` and `constraint_mask_seconds_total`: the masks made for answers that are held to
  something, and the time that took.
- `--memory-reserve`: a prompt whose tokens are listed (`echo` with `logprobs`) counts in full. Of a longer one only 4,096
  tokens were counted.
- With hundreds of tools or types whose arguments may have names that the schema does not list, the mask at a parameter tag
  of Qwen4 and Muse-Glimmer is made about as fast as with one type. It grew with their number: 5.7 ms with 400 types.
- An artifact is refused when it loads if its `params.json` has sizes that leave 32 bits for a part that the model does not
  have (`n_heads` 0 beside a `head_dim` of 2^32 − 1), or more experts or routes for a token than a pass can count. The
  first panicked in a build with overflow checks.
- `sparkplug-prune` refuses `--threads 0` (exit status 1). It ran on one thread without a word, and 0 stands for all cores
  in other tools.
- `train_hass.py --resume` says in one line that there is no state to resume, or that the file is not one of this run, and
  exits 2 before it opens a shard if there is none. It was a traceback.
- The memory plan of `doctor`, `run`, `serve` and `bench` counts the buffers of an SSD prefix cache (`ssd_cache_bytes` in
  `doctor --json`). They were in no sum.
- A request that found no memory, or whose format allowed no further token, ends as `rejected` in the flight recorder, the
  diagnostics bundle and the traces. It was `failed`, as if the engine had a fault.
- A prompt's text no longer depends on the prompts that are read with it, nor on how much of it is cached. A prefill
  pass with few rows (48 or fewer for the attention, 8 or 16 for other kernels) added up a row's sums in another order
  than a longer one. Two cold prompts that left such a pass between them, or a prompt with so few tokens behind its
  cached prefix, could take another token at temperature 0 than the prompt alone and cold. A short tail behind a cached
  prefix is read up to 1.6 ms slower for it.
- `/v1/messages` says `prompt is too long: N tokens > M maximum` when a prompt does not fit, as Anthropic does. Claude Code
  reads these words: it sums the conversation up and goes on. With the server's own words it stopped.
- `/v1/responses` takes a `function_call_output` without `call_id` that has the `name` of its function, as OpenAI's API does.
  Codex CLI sends one after a goal was made, and every later request of that conversation was refused.
- The name of a tool may have 128 characters, as in the APIs of Anthropic and OpenAI. It was 64, and one MCP server with a
  longer name was enough for every request of Claude Code or Codex CLI to be refused.
- A request whose client left before a row of its prompt was computed no longer holds its slot against conversations, and
  neither does one with `x_cache: "use_only"` that started cold. The next cold start takes that slot, as it does after
  `bypass`. A conversation went first, and with a hint of the cache the slot stayed for as long as the hint lived.
- RAM tier: a restore point whose hint is renewed counts once against the share of its `prompt_cache_key`, and one that
  gets no share takes no hint from the others. In both cases restore points lost their hints though there was room.
- `x_cache_ttl_s: 0` asks for nothing with an `x_cache_priority` of `high` or `low` too. It was taken for five minutes.
- A conversation whose last message is to be continued is refused with 400 if the assistant has made a tool call right
  before it that has no result, on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`. Its prompt ended in the old
  call, so the answer could be a call that the model had not made; with `tools` it was a 500, or a 400 about
  `response_format`.
- `finish_reason` is `tool_calls` for a call that the budget has cut also where `tool_choice` asks for a call and no tool is
  strict, as API_AND_CLI.md §6.5 says. It was `length` where the answer is held to the names of the tools.
- `/v1/messages`: the `input` of a `tool_use` is what the model wrote, as in a stream. `{"x": NaN}` came as
  `{"x": null}`, and now comes as `_invalid_json`; a number too large for a double came as `null` too.
- `/v1/messages` takes 1,024 `stop_sequences` at most. Each one is looked for at every token, and a request could bring
  millions.
- `/v1/messages` refuses `output_format`, the earlier name of `output_config.format`, with 400. It was ignored, and
  nothing held the answer to the schema.
- SSD prefix cache: a read ahead that fails is counted in `read_errors` also where the restore ends before it needs it.
- The answers of `--self-check` belong to the `--prefill-fp8` they were recorded with. `auto` leaves out a file of another
  setting with a warning, and a named one exits 2. Prefill with that flag may choose other tokens, so a sound server could
  end with exit code 9.
- `export-taps --streams-out` that fails before the first row leaves no file behind. The same command then exited 6, since
  its own empty files were there.
- `run --backend shadow --ssd-cache` that ends with a comparison out of tolerance deletes what it has saved in the SSD
  prefix cache. The engine saves whenever it is idle, so a chat had left most of its state there.
- `sparkplug bench --suite soak --url` no longer takes two lengths of one answer for two answers when the model reasons. An
  answer of 12 tokens that was cut within its reasoning was compared with one of 24 as if its reasoning had ended there.
  Reasoning and content are compared apart now, to the last character where both answers are whole. So it finds what it
  missed: an answer that is shorter than it was, one that ends for another reason, a `finish_reason` `length` before
  `max_tokens`, and another beginning in a stream that the client left.
- `sparkplug bench --suite decode --warm-passes 0` reports no warm mean instead of 0 tok/s, and `--suite exactness` the mode
  that ran instead of always `speculative`.
- A tool call without its result is refused at once on `/v1/messages`, `/v1/responses` and `/v1/chat/completions`
  (Mistral's format), in the words of each API. It was answered as long as the assistant had not spoken again, and the
  same conversation was refused from the next turn on. `/v1/messages` also says in Anthropic's words, which Claude Code
  knows, that a `tool_result` has no `tool_use` or that an `id` is there twice.
- `/v1/responses` goes on with a finished `message` or `reasoning` of the assistant at the end of `input` (Mistral's
  format). Codex CLI sends it there when a stream broke off behind it, and the 400 ended its turn.
- The dashboard's list of requests names one that was refused after it had begun (no memory, no token allowed) `refused`
  also where its last records were lost. It was `failed` there.
- `serve` says why its engine failed also where the device does not shut down within 10 seconds of the fault. The log had
  only that it did not.
- `/debug/config` of `serve --dashboard`, and with it the settings in a diagnostic bundle, has every flag of `serve` with
  what it was given or its default, under `flags`. It had a list written by hand, without `--vision`, `--vision-max-pixels`,
  `--vision-cache-budget` and 33 more, and did not say so. A key, a path, an address or a name is only said to be
  `"set"` ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.15).
- `/v1/responses` refuses two functions that the model would know by one name, such as `f` of the namespace `ns` beside a
  plain `ns__f`, with a 400 that names both. A call of the plain one came back as one of the other.
- A model whose `n_heads`, `head_dim` and `dsa.topk` need more floats for the partial sums of the attention than 32
  bits count is refused when it is opened. 64 heads of 128 with a `topk` of 524,288 need 4,362,076,160, and the kernel
  was told 67,108,864. Models that run on the device are not affected: that kernel takes at most 16 heads.
- A stream of `/v1/messages` sends no `partial_json` for a call whose arguments are blanks alone. The same answer in
  one piece has `{}`, but blanks are no JSON to a client that puts the pieces together.
- A `$ref` in a schema with an escape such as `%+1` is refused as no reference. A sign was taken for a hexadecimal
  digit, and `%+1` for U+0001.
- A piece of text of 256 bytes or more that is a token of the vocabulary is encoded as that token, as shorter ones
  were. It was cut into the tokens that merges come to.
- A tokenizer with a token of 64 KB is refused when it is opened. A server started with it, but had no index of its tokens
  for structured output: making one panics.
- `/v1/chat/completions` also refuses a conversation with 400 if its last messages are all the assistant's, `prefix`
  stands on an earlier one than the last, and one of them has `tool_calls`. The template leaves such a turn open, but
  the check looked for `prefix` in the last message alone. The answer was a call that the model had not made, or a 500
  if the request had `tools` and the one called was not among them.
- `/v1/messages` refuses two tools of one name, as Anthropic does. A `tool_reference` to the first, one with
  `defer_loading`, took the definition of the other out of the prompt.
- A turn of the image encoder leaves a span, as a pass over the prompt does (`prefill_chunk` with 0 rows). Streams that
  stood still for a picture had the cause `unknown` in `sparkplug_stream_pauses_total`, and the dashboard said that no
  program ran although requests were there.
- The dashboard's warning about a memory leak does not count the rows of pictures that are kept
  (`--vision-cache-budget`). With the default budget a cache that only filled was as large as the growth it warns of.
- The live page's plan of memory has a row for the image encoder of `--vision`. Until now the plan left it out, and the
  page put its memory down to other programs.
- `sparkplug export-taps --on-demand-kv` gives the slots their memory on demand, as the other commands do. It allocated them
  whole, while its memory plan said that the start takes nothing for them.
- With an artifact of the recipe `mxfp4`, a step of 17 to 32 rows gives every row the bits it has alone, as a step of up to
  16 rows did. K08 changed to a kernel that adds in another order there, so what a stream got depended on how many others
  decoded beside it. The production recipe has these experts in its drafter only, which never has more than 16 rows.
- With `--vision`, a long conversation that was read anew had every picture encoded again once its pictures took more than
  `--vision-cache-budget`. Now the encoder reads only those whose rows are not kept.
- A start with the 4-bit artifact took up to a minute, and now and then one failed with `spk_rt_stream_read: … an illegal
  memory access`, most likely for the same reason. The whole file was read into memory beside the device's copy. A DGX Spark
  does not have room for both, so pages were gone again before they were copied, and the GPU waited for the drive. It
  cannot turn to another program meanwhile, such as the remote desktop, and the driver ends a load that keeps one waiting
  for 4 s (Xid 109). The file is now read in at most 2 GiB ahead of its copy. Where memory is short those pages are locked
  until they are copied, unless `--mlock off` or `RLIMIT_MEMLOCK` forbids it, and what was copied first makes room.
- `sparkplug bench --suite soak` no longer fails a healthy server because two tokens were as good as equally likely. What the
  prefix cache had of a prompt can decide between those (invariant I8), and with the 4-bit artifact three of the suite's
  own prompts have such a place: 47 of 6,337 answers were called violations. A difference is now looked up without the
  cache, and counted as `answers_undecided` if the model does not decide it. Any other is a violation as before.
- The kernels that read an expert's W2 by column no longer set their limit of shared memory by the size of each call. With
  two engines in one process, one could lower it just before the other's launch, which was then refused. A server has one.
- The workspace builds with all its tests on Rust 1.85 again, the oldest that `Cargo.toml` promises. Four test programs, of
  `sparkplug-server`, `sparkplug-format` and `sparkplug-cuda`, only compiled with a newer one. CI checks it now.
- `deploy/soak/soak.py` and the alert `SparkplugMemoryGrows` leave out what the captured step graphs take of the host's
  memory (`step_graph_host_bytes`): a new shape of a batch is no leak. A server without that series is judged as before.
- The live page of a DGX Spark with a remote desktop said for as long as the server ran that it had "started while other
  programs used the GPU". A program that holds a little memory and computes nothing is no load, and no longer counts. The
  warning (`started_under_pressure`) now goes by the share of the GPU that the driver reports for each process: it opens
  when others have had more than 13 % of it, names the process with the most, and ends once steps have been timed without
  them. From then on `step_slow` tells what another program costs. While the server computes, the driver counts too little
  for others, so that they have stopped shows only when they end, or when the server has no work for half a minute. Where
  the driver does not report shares, a note says so until the first steps have been timed.
- Conversations that are kept with `prompt_cache_retention`, `x_cache_ttl_s` or `cache_control` no longer slow down the
  agents that run beside them. They held on to every GDP checkpoint of their prompts, which filled `--checkpoint-budget`,
  so agents at work lost those they go on from and had their prompts read again. Now a hint keeps the checkpoints that
  the next turn of its conversation needs, and an agent that has lost its slot once does not lose it again to a
  conversation that waits ([docs/API_AND_CLI.md](docs/API_AND_CLI.md) §6.1).
- `prefix_cache_read_tokens_total` counted a prompt that had been evicted as `unknown` once another one had taken the entry of
  a single block of it, which a long prompt has hundreds of. Now any later block that is still known tells what was lost.
- With more conversations than slots, a conversation no longer loses the checkpoint its next turn resumes from while others
  still have some to spare. When `--checkpoint-budget` was used up, the conversation used longest ago gave up all but its
  last two checkpoints before the next one gave up its first anchor. So with `--kv-pool`, which keeps conversations beyond
  their slots, agents read long prompts again whose rows were still there. Now the older checkpoints of all conversations go
  first. An edit far back in a conversation may be read again from a point further back than before.
- With `--on-demand-kv` and `--ram-tier` together, a request that came back to a conversation in the RAM tier while memory was
  short could end the server. Its slot took the memory of an idle conversation, that one went into the tier, and the tier
  could give up the very restore point that was about to be read. That one now stays until it is in the slot.
- With `--on-demand-kv` and `--ssd-cache` together, one request that got 429 `memory_full` because its cached prefix found no
  memory stopped all saving to the SSD until the restart, without a word in the log. It was taken for a fault of the device.
  Now only a call that the device fails stops the saving.
- A server with the 54 GB artifact of the 4-bit experts that is started again takes 6.0 s and not 14.5 (medians of six starts
  each, with 30 GB of another file in the page cache). The GPU faulted on each small page of the file that the CPU had not
  read, the driver waited for memory that the file's pages held, the kernel took pages of the file just before they were
  copied, and the thread that copies also unlocked pages. `doctor` no longer calls small pages slow where the weights are copied into
  device memory.
- The dashboard says that the server has failed when it was a self-check, or an engine that stands still, that ended
  it. Its viewers only lost the connection, because the engine itself still said it was ready. A failure also stays on
  the page while the server cannot be reached, and goes when a new one answers.
- `--otlp-endpoint` reads the number of refused spans from `partialSuccess` in the collector's answer. It took the
  first `rejectedSpans` anywhere in it, also one in a message or in another object, so `trace_export_spans_total`
  could be wrong.
- `--backend shadow` reports outputs that differ beside an infinite value, compares every logit of a draft screen of several
  rows, and leaves the state of sampled drafts (`--draft-rule residual`) as the GPU wrote it.
- An `AsyncClient` of the Python client sends nothing once the deadline of its request has passed. It could still send it
  after looking whether a kept connection was open. A connection whose last answer did not come to its end is not used
  again: the next request on it failed with a `TransportError`.
- The loader of SPEED-Bench refuses a damaged local Parquet file. Where bytes of a page were missing it made up values, so
  questions could change their category.
- `sparkplug bench --url` keeps the path of a proxy that ends in the letters `v1`: `/dev1` became `/de`. Only a last part
  that is `/v1` is taken off.
- `/v1/completions` with `echo`, `logprobs` and `ignore_eos` answers a prompt of a single token. It was refused with
  400, and as a later prompt of a request it ended the answers to the others with 500.
- A request with several prompts hears 429 `memory_full` when a later one of them needs more memory than the machine
  has left beside `--memory-reserve` (reference backend). It waited for as long as its client did, and was refused
  again 20 times a second, each time in the log and in `memory_refused_total`. That metric now counts a refused
  request once. A later prompt still waits for memory that running requests were promised. The answers to the other
  prompts of that request are lost with it, as with any other failure of one prompt.
- `sparkplug-tp` labels the historical 2.25-bit study and reports the mapped file and registered window for
  both Nano recipes with `tp2_report --budget`. It flags windows beyond the wire limit. The tiny CPU decoder
  returns an error when asked for more drafts than it supports.
- With `serve --instruction-updates`, Codex can change mode after a reply or save an approval after a tool
  result without losing the conversation. The option is off by default ([API and CLI](docs/API_AND_CLI.md) §6.4).
- The Rust SSD cache wrapper (`SsdStatePool`) refuses a pool whose slots share their KV pages, as `serve` already did for
  `--kv-pool` with `--ssd-cache`. It copies rows by their position, and in a shared pool that is the place of another
  conversation: a restore overwrote a live one, and a save wrote one conversation's rows under the name of another.
- Two prompts that part exactly at a checkpoint, each with a slot of its own: when the first came again, the other slot kept it
  from its own checkpoint there, and it was read again from the one before.
- Tokens per decode step (`mean_a` and `mean_accepted_tokens`) now count emitted tokens, excluding the first-token step.
  A matched stop token counts once; accepted-draft counters no longer include matches after it. Answers are unchanged.
- With `serve --kv-grow-ready-only` (off by default), a paused stream cannot take more shared KV pages until it
  has room for another step. This can let another answer finish when the pool is tight.
- Paired cache evaluation requires complete prompt and cache counts on successful suite replies, including resumed
  ones. The cold comparison calls for explicit zero cached tokens to establish bypass.
- `prod-bench` reports ambiguous GSM8K controls in `compare` and refuses ambiguous `--gsm8k-baseline` inputs before a run.
- The Python SDK keeps the final output from `response.failed` on the stream exception. An interrupted tool call
  is now marked `incomplete` when the server reports it that way.
- Hybrid conversion now refuses unexpected checkpoint tensors by name before writing a file.
  The conversion log counts intentional omissions. With `--vision-from`, only encoder names are checked.
- `prototypes/run_gpu.sh` no longer runs its command when the GPU lock is missing, cannot be opened or cannot be taken: it
  exits with 75. It opened the lock for writing, which Linux can refuse for another user's file in `/tmp`, and went on without it.
  A clock sampler that outlives a killed run no longer keeps the lock.
- At extremely low positive temperatures, CPU residual sampling now chooses the best token when scaling the top logit overflows.
  This matches the GPU and prevents an incorrect token 0 after a sampled draft.
- With `--on-demand-kv`, a slot that found no memory for all its layers kept up to 2 MiB in each buffer that had already
  grown. No other conversation could use that memory, so a request that fitted could be refused. All of it now goes back.
- With `--on-demand-kv`, a device that does not take memory back after a slot failed to grow is now reported as a device
  fault, which stops the engine. The request heard "retry later", and idle conversations could lose their cached text.
- `/v1/messages` now reports `model_context_window_exceeded` when the shared KV pool runs out of pages before the
  answer spends its token budget. This applies to both the complete response and the final `message_delta`.
- Chat with `x-sparkplug-require-complete-batch: true` now reports `length` if a limit cuts a second automatic
  call before its arguments begin in Mistral, Qwen4 or Muse-Glimmer. The incomplete name stays out of the reply.
- In the Python SDK, `prompt.read` no longer returns an echoed question or tool definition as assistant text.
  It also keeps text hidden by a stop string out of the answer and refuses tool calls cut this way.
  The original completion and its scores stay intact.
- `paired_eval.py`, `needle_suite.py`, `prod-bench needle` and `prod-bench long` no longer count a reply as right that
  `max_tokens` or the context cut off, though what there is of it would be. `needle_suite.py` does not judge an answer
  that the server ended before `max_tokens`. A reply that ends by itself is whole, also with less room than was asked for.
- `paired_eval.py` does not judge a reply with calls that would be right but may have been cut off: `tool_calls` does not
  say so of one that has all of `max_tokens`, fills the context or comes without its `usage`. No comparison passes then.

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

`[MEASURED]` on one calm NVIDIA DGX Spark (GB10, `sm_121a`) with `NemoChonk-Nano-95B-A7B` in the quantized recipe
`w25-int4-mxfp8`, CUDA 13.0.88, commit `6562d82`. Throughput is the total over all streams.

| Workload | Configuration | Throughput | ITL p50 |
|---|---|---:|---:|
| Decode, 1 stream | K = 2 | 118.02 tok/s | 17.96 ms |
| Decode, 1 stream | K = 4 | 118.45 tok/s | |
| Decode, 1 stream | K = 7 | 98.10 tok/s | |
| Decode, 4 streams | K = 1, T = 0 | 258.6 tok/s | 25.97 ms |
| Decode, 8 streams | K = 1, T = 0 | 362.5 tok/s | 37.18 ms |
| Decode, 8 streams | 24 rows, `--mtp-full-batch 8` | 347.8 tok/s | |
| Decode, 16 streams | distinct prompts, K = 1, T = 0 | 366.1 tok/s | 74.37 ms |
| `prod-bench`, 8 streams | one prompt shared by all streams | 505 tok/s | |

The decode rows for 4, 8 and 16 streams are medians of three runs, which took turns with runs of commit `816f28d`. For
16 streams that is 366.14 tok/s (362.12 to 366.77), `fin16.s` in [docs/PERF_LEDGER.md](docs/PERF_LEDGER.md). A second
series there, `end16.s`, took turns with `eb5799b` and has a median of 366.04.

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

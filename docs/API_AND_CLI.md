# sparkplug — CLI and HTTP contract

Status: specification, implementation-ready. Date: 2026-12-20.
Vocabulary: [GLOSSARY.md](GLOSSARY.md). Engine behaviour behind these surfaces:
[ARCHITECTURE.md](ARCHITECTURE.md). Source tags: [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §0.

One binary, `sparkplug`, with four subcommands: `serve`, `run`, `bench`, `convert`. No web UI.

---

## 1. Conventions common to all subcommands

### 1.1 Configuration precedence

`command-line flag` > `environment variable` > `--config FILE` (TOML) > built-in default.

Every long flag `--some-flag` has the environment variable `SPARKPLUG_SOME_FLAG` and the TOML key
`some_flag` (under a table named after the subcommand, e.g. `[serve]`). Booleans accept `1/0`,
`true/false`. Sizes accept a plain byte count or the suffixes `KiB`, `MiB`, `GiB`.

### 1.2 Global flags

| Flag | Default | Meaning |
|---|---|---|
| `--config FILE` | none | TOML configuration file |
| `--log-level error\|warn\|info\|debug\|trace` | `info` | |
| `--log-format text\|json` | `text` | logs go to stderr; stdout is reserved for results |
| `--color auto\|always\|never` | `auto` | |
| `-V`, `--version` | | prints version, git sha, build features (`cuda`), ABI version |
| `-h`, `--help` | | |

### 1.3 Exit codes

| Code | Meaning |
|---:|---|
| 0 | success |
| 1 | unclassified failure |
| 2 | usage error (bad flag, bad value, missing file argument) |
| 3 | invalid artifact (magic, version, checksum, truncated, wrong architecture or recipe) |
| 4 | device unsupported or CUDA initialisation failed |
| 5 | insufficient memory for the requested configuration |
| 6 | I/O error |
| 7 | conversion source mismatch (shape, dtype, count or magic differs from what the architecture declares) |
| 8 | verification or gate failed (`convert --verify`, `bench --gate`) |
| 9 | device fault during serving |
| 130 / 143 | terminated by SIGINT / SIGTERM after a second signal |

The first SIGINT or SIGTERM starts a graceful drain (`serve`: stop admitting, finish the active request
within `--shutdown-grace`); the second exits immediately.

---

## 2. `sparkplug serve`

```
sparkplug serve <ARTIFACT.splug> [flags]
```

Loads the artifact, captures the default **step graph**, and serves the HTTP contract of §6.

| Flag | Default | Meaning |
|---|---|---|
| `<ARTIFACT.splug>` | required (`SPARKPLUG_MODEL`) | the artifact to serve |
| `--host ADDR` | `127.0.0.1` | bind address |
| `--port N` | `8000` | bind port (the baseline deployment uses 18001 `[STUDY]`) |
| `--served-model-name NAME…` | `nemochonk-nano` | names accepted in the `model` field and listed by `/v1/models`; repeatable (the baseline serves `spark` and `nemochonk-nano`) |
| `--api-key KEY` | none | if set, requests need `Authorization: Bearer KEY` |
| `--max-context N` | `131072` | tokens per slot; 64 ≤ N ≤ 524,288, multiple of 64 |
| `--mtp-k 0\|1\|2` | `2` | default K |
| `--slots N` | `4` | slots in the prefix cache (including the active one) |
| `--checkpoint-budget SIZE` | `4GiB` | bytes for GDP checkpoints |
| `--anchor-interval N` | `4096` | tokens between anchors; multiple of 64; 0 disables anchors |
| `--turn-keep N` | `8` | turn checkpoints kept per slot |
| `--fork-threshold F` | `0.5` | reuse a slot in place if the shared prefix is at least this fraction of it |
| `--queue-capacity N` | `8` | FIFO queue length; beyond it requests get 429 |
| `--max-prefill-rows N` | `8192` | rows per prefill pass |
| `--residency auto\|registered\|pageable\|pinned\|device` | `auto` | residency tier ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.3) |
| `--mlock auto\|on\|off` | `auto` | lock artifact pages |
| `--verify-payload` | off | verify every payload checksum at start (slow; breaks the cold-start gate by design) |
| `--precapture default\|all\|none` | `default` | which step graphs to capture at start |
| `--allow-eager` | off | start even if the default step graph cannot be captured |
| `--router-min-k N` | `6` | adaptive pruning: routes always kept |
| `--router-cum-mass F` | `0.90` | adaptive pruning: mass threshold |
| `--router-unpruned-blocks LIST` | `27` | blocks exempt from pruning (the baseline's effective setting `[STUDY §3.6]`) |
| `--no-router-pruning` | off | keep all 10 routes everywhere |
| `--head-margin F` | `10.0` | Q2 screen margin |
| `--head-cap N` | `512` | Q2 screen candidate cap |
| `--head-audit N` | `0` | re-score every N-th step with the full head and record disagreements |
| `--no-head-screen` | off | always use the full INT4-g32 head |
| `--default-temperature F` | `1.0` | applied when a request omits the field (model card: temperature 1.0, top_p 1.0, min_p 0.005 `[CKPT: README]`) |
| `--default-top-p F` | `1.0` | |
| `--default-min-p F` | `0.005` | |
| `--default-reasoning-effort none\|low\|high\|max` | `high` | the tokenizer's `model_settings_builder` default `[CKPT: tekken.json]` |
| `--reasoning-field reasoning\|reasoning_content\|both` | `reasoning` | response field name for reasoning text |
| `--stream-granularity step\|token` | `step` | one SSE chunk per step, or one per token |
| `--engine-cpu N` | unpinned | pin the engine thread to a CPU |
| `--max-body-bytes SIZE` | `32MiB` | request body limit |
| `--shutdown-grace SECS` | `30` | drain deadline |
| `--trace-steps FILE` | none | binary per-step trace |
| `--strict-requests` | off | reject unknown request fields instead of ignoring them |

Start-up prints one line per cold-start stage with its duration, the residency tier chosen and why, the
memory plan, and finally `ready in <t> s`. Failure to meet a stage's needs maps to exit codes 3, 4 or 5.

Example:

```
sparkplug serve /models/nemochonk-nano.splug --port 18001 --served-model-name spark nemochonk-nano
```

---

## 3. `sparkplug run`

```
sparkplug run <ARTIFACT.splug> [-p TEXT | --prompt-file FILE | (stdin)] [flags]
```

One-shot or interactive generation in the terminal, through the same engine and the same chat template
as the server.

| Flag | Default | Meaning |
|---|---|---|
| `-p`, `--prompt TEXT` | stdin if absent | the user message |
| `--prompt-file FILE` | | read the user message from a file |
| `--system TEXT` | none | system prompt |
| `--raw` | off | no chat template: `<s>` followed by the tokenised text |
| `-i`, `--interactive` | off | multi-turn chat; each turn reuses the slot through the prefix cache |
| `--max-tokens N` | `512` | |
| `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--seed` | server defaults; seed random | sampling |
| `--mtp-k 0\|1\|2` | `2` | |
| `--reasoning-effort none\|low\|high\|max` | `high` | |
| `--show-reasoning` | off | print reasoning (dimmed) before the answer |
| `--json` | off | print one JSON object: `text`, `reasoning`, `tool_calls`, `token_ids`, `usage`, `timings` |
| `--stats` | off | print TTFT, decode tok/s, acceptance rate and cached tokens to stderr |
| `--max-context`, `--residency`, `--mlock`, `--no-head-screen`, router flags | as `serve` | |

Output text goes to stdout as it is generated. Exit code 0 on a normal stop or length stop.

```
sparkplug run nemochonk-nano.splug -p "Explain the bandwidth roofline in two sentences." --stats
```

---

## 4. `sparkplug bench`

```
sparkplug bench <ARTIFACT.splug> --suite NAME [flags]
sparkplug bench --url http://HOST:PORT --model NAME --suite NAME [flags]
```

Measures the gates of [SPEC.md](SPEC.md) §10. With `--url` it drives any OpenAI-compatible server through
HTTP with the *same* protocol, which is how the baseline is measured for a like-for-like comparison.

| Flag | Default | Meaning |
|---|---|---|
| `--suite decode\|prefill\|cold-start\|kernels\|parity\|soak\|all` | required | |
| `--url URL`, `--model NAME`, `--api-key KEY` | | measure an external server (suites `decode`, `prefill`, `soak`) |
| `--prompt-file FILE` | required for `decode` | the benchmark prompt (the study's prompt is 5,633 tokens `[STUDY §4.3]`) |
| `--passes N` | `5` | warm passes |
| `--seeds LIST` | `42,43,44,45,46` | one seed per pass |
| `--max-tokens N` | `256` | |
| `--temperature F` | `0` | also run with `0.6` when `--suite all` |
| `--mtp-k 0\|1\|2` | `2` | |
| `--prefill-tokens LIST` | `5960,8139` | cold prefill probe lengths, the baseline's probes `[STUDY]` |
| `--duration SECS` | `1800` | soak length |
| `--ref-dir DIR` | | reference logits for `parity` |
| `--report FILE.json` | none | machine-readable results |
| `--compare FILE.json` | none | print deltas against a saved report |
| `--gate` | off | exit 8 if any gate of the selected suites fails |

| Suite | Protocol | Reports |
|---|---|---|
| `decode` | one cold pass, then N warm passes of the prompt at c1, `max_tokens` 256, seeds as given — the study's protocol `[STUDY §5, common protocol]` | per pass and mean: tok/s **including TTFT** (tokens ÷ wall time, as the baseline's harness computes it `[STUDY §1.7]`), decode-only tok/s, TTFT, ITL p50/p99, acceptance by position, mean active k, cached tokens |
| `prefill` | for each probe length: a never-seen prompt of exactly that many tokens, `max_tokens` 1 | TTFT, tok/s = prompt tokens ÷ TTFT |
| `cold-start` | (local only) spawns `sparkplug serve` 5 times with the artifact in the page cache, measures `exec` → first 200 from `/healthz`; then once after `posix_fadvise(DONTNEED)` on the artifact for the cold-disk figure | per-stage timings, min/median/max |
| `kernels` | (local only) each kernel family in isolation on real tensors | bytes, wall time, effective bandwidth per family and per tensor |
| `parity` | (local only) kernel parity against the reference backend; model parity against `--ref-dir` | the metrics and verdicts of [CUDA_KERNELS.md](CUDA_KERNELS.md) §6 |
| `soak` | continuous mixed traffic for `--duration` (short and long prompts, tools, stop strings, cancellations) | errors, state-invariant violations, memory growth, tok/s drift |

Everything `bench` prints is also in the JSON report, with the artifact UUID, the git sha, the residency
tier and the full configuration, so that two reports are comparable or visibly not.

---

## 5. `sparkplug convert`

```
sparkplug convert --from-safetensors DIR [--w25 FILE] [--shortlist FILE.json] [--recipe NAME] -o OUT.splug [flags]
sparkplug convert --verify  FILE.splug
sparkplug convert --inspect FILE.splug [--json]
```

Specified in [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §8. CPU only.

| Flag | Default | Meaning |
|---|---|---|
| `--from-safetensors DIR` | required | checkpoint directory (`params.json`, `tekken.json`, `consolidated-*.safetensors`) |
| `--w25 FILE` | required for recipe `w25-int4-mxfp8` | CHW25V01 routed-expert file |
| `--shortlist FILE.json` | none | draft-head shortlist; without it the artifact supports only K = 0 |
| `--recipe w25-int4-mxfp8\|mxfp4` | `w25-int4-mxfp8` | |
| `-o`, `--output FILE.splug` | required | must end in `.splug` |
| `--threads N` | all cores | worker pool size |
| `--dry-run` | off | print the layout plan and byte budget; write nothing |
| `--reproducible` | off | deterministic `uuid` and zero timestamp |
| `--no-verify` | off | skip the verification pass after writing |
| `--no-q2-screen` | off | omit the Q2 screen (the engine then always uses the full head) |
| `--force` | off | overwrite an existing output |
| `--verify FILE.splug` | | verify an existing artifact (all checksums, padding, tokenizer table, sampled dequantisation where sources are given); exit 0 or 8 |
| `--inspect FILE.splug` | | print header, sections, tensors, provenance |

```
sparkplug convert --from-safetensors ~/hf/nemochonk-nano \
    --w25 ~/spark-cu/moe_wht64_ldlq_225.bin --shortlist shortlist_union_fr_44800.json \
    -o nemochonk-nano.splug
```

---

## 6. HTTP contract

Base URL `http://<host>:<port>`. JSON bodies are UTF-8. If `--api-key` is set every endpoint except
`/healthz`, `/health` and `/metrics` requires `Authorization: Bearer <key>`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/chat/completions` | generation, streaming or not |
| GET | `/v1/models` | served model names |
| GET | `/healthz` (alias `/health`) | liveness and readiness |
| GET | `/metrics` | Prometheus text exposition |

Not provided in version 1: `/v1/completions`, `/v1/embeddings`, `/v1/responses`, Anthropic
`/v1/messages`, `/tokenize` ([SPEC.md](SPEC.md) §11).

### 6.1 `POST /v1/chat/completions` — request

| Field | Type | Support | Notes |
|---|---|---|---|
| `model` | string | required | must be a served model name, else 404 `model_not_found` |
| `messages` | array | required | roles `system`, `user`, `assistant`, `tool`; `content` is a string or an array of `{"type":"text","text":…}` parts (concatenated). Image, audio and file parts → 400 `unsupported_content` |
| `max_tokens`, `max_completion_tokens` | integer | yes | default: remaining context |
| `temperature` | number 0–2 | yes | default `--default-temperature` |
| `top_p` | number (0, 1] | yes | |
| `top_k` | integer ≥ 0 | extension | 0 = off |
| `min_p` | number [0, 1) | extension | |
| `seed` | integer | yes | same seed, prompt and parameters ⇒ same tokens (invariant I8) |
| `stop` | string or array of ≤ 4 strings | yes | matched on content text; the match is not returned |
| `stream` | boolean | yes | |
| `stream_options.include_usage` | boolean | yes | |
| `tools` | array of `{"type":"function","function":{name, description, parameters}}` | yes | |
| `tool_choice` | `"auto"` \| `"none"` \| `"required"` \| `{"type":"function","function":{"name":…}}` | yes | see §6.5 |
| `parallel_tool_calls` | boolean | yes | default true |
| `reasoning_effort` | `"none"` \| `"low"` \| `"high"` \| `"max"` | yes | rendered into the model settings (§6.3) |
| `logprobs`, `top_logprobs` (≤ 20) | boolean, integer | yes | host sampler, full head: slower |
| `logit_bias` | object | yes | host sampler |
| `presence_penalty`, `frequency_penalty` | number | yes | host sampler |
| `repetition_penalty` | number | extension | host sampler |
| `n` | integer | only 1 | else 400 `n_not_supported` |
| `response_format` | object | only `{"type":"text"}` | `json_object` / `json_schema` → 400 `unsupported_parameter` |
| `user`, `metadata`, `store` | | accepted, ignored | |
| `x_mtp_k` | 0 \| 1 \| 2 | extension | per-request K |
| `x_cache` | `"use_and_store"` \| `"use_only"` \| `"bypass"` | extension | prefix-cache policy |

Requests whose sampling parameters the in-graph sampler supports (temperature 0, or 0 < temperature ≤ 1
with `min_p ≥ 0.005`; no logprobs, bias or penalties) take the fast path: Q2 screen, fused step graph.
All others are correct but slower; the response does not say which path ran, `/metrics` does.

Validation happens before queueing: a prompt that renders to more than `max-context − 1` tokens is
rejected with 400 `context_length_exceeded`; `max_tokens` is clamped to the remaining context.

### 6.2 Response (non-streaming)

```json
{
  "id": "chatcmpl-9f3KQ0cT7mB2xLwZp1aYhD",
  "object": "chat.completion",
  "created": 1797724800,
  "model": "nemochonk-nano",
  "system_fingerprint": "spk-3f9a1c2e",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "…",
      "reasoning": "…",
      "tool_calls": [{"id": "a1B2c3D4e", "type": "function",
                      "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]
    },
    "logprobs": null,
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 5633, "completion_tokens": 256, "total_tokens": 5889,
    "prompt_tokens_details": {"cached_tokens": 5632},
    "completion_tokens_details": {"reasoning_tokens": 120}
  }
}
```

- `reasoning` is present only if the model produced reasoning; `tool_calls` only if it called tools;
  `content` is `null` when there are tool calls and no content.
- `finish_reason`: `stop` (EOS or a stop string), `length` (`max_tokens` or context exhausted),
  `tool_calls`.
- `completion_tokens` counts every emitted token, including reasoning and special tokens.
- `system_fingerprint` is `spk-` followed by the first 8 hex digits of the artifact UUID.

### 6.3 Streaming (SSE)

Response headers: `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`,
`X-Accel-Buffering: no`. Each event is `data: <json>\n\n`; the stream ends with `data: [DONE]\n\n`.

```
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":…,"model":"nemochonk-nano","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"id":"chatcmpl-…","object":"chat.completion.chunk",…,"choices":[{"index":0,"delta":{"reasoning":"Let me"},"finish_reason":null}]}

data: {"id":"chatcmpl-…",…,"choices":[{"index":0,"delta":{"content":"The roofline"},"finish_reason":null}]}

data: {"id":"chatcmpl-…",…,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a1B2c3D4e","type":"function","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}

data: {"id":"chatcmpl-…",…,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\": \"Par"}}]},"finish_reason":null}]}

data: {"id":"chatcmpl-…",…,"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}

data: {"id":"chatcmpl-…",…,"choices":[],"usage":{"prompt_tokens":…,"completion_tokens":…,"total_tokens":…}}

data: [DONE]
```

- The first chunk (role) is sent when the request is admitted and prefill has produced the first token.
- With `--stream-granularity step` (default) one chunk carries all text of one step (1 to 1 + K tokens);
  a step whose tokens span reasoning and content yields two chunks.
- Text is flushed only at complete UTF-8 sequences; a stop-string match holds back at most
  `longest stop − 1` characters.
- The usage chunk is sent only with `stream_options.include_usage`.
- While a request is queued or prefilling, a comment line `: keep-alive` is sent every 15 s.
- An error after streaming has begun is sent as `data: {"error":{…}}` and the connection is closed
  without `[DONE]`.
- Client disconnect cancels the request; its slot stays valid at the last committed step.

### 6.4 Prompt rendering — Tekken v15

The model's tokenizer is **Tekken** version `v15`: 261,144 byte-string tokens ranked by merge priority
plus 1,000 special tokens; a regular token's id is its rank + 1,000 `[CKPT: tekken.json; WT: mistral_common tokens/tokenizers/tekken.py]`.
Text is split with the tokenizer's regular expression (`config.pattern`) and each piece is merged by rank
(the tiktoken algorithm). **Special tokens are never produced from text**: a user who types `[INST]` gets
the ordinary tokens for those characters.

Special tokens used `[CKPT: tekken.json]`:

| Id | Token | Id | Token |
|---:|---|---:|---|
| 1 | `<s>` | 9 | `[TOOL_CALLS]` |
| 2 | `</s>` | 17 | `[SYSTEM_PROMPT]` |
| 3 | `[INST]` | 18 | `[/SYSTEM_PROMPT]` |
| 4 | `[/INST]` | 32 | `[ARGS]` |
| 5 | `[AVAILABLE_TOOLS]` | 33 | `[CALL_ID]` |
| 6 | `[/AVAILABLE_TOOLS]` | 34 | `[THINK]` |
| 7 | `[TOOL_RESULTS]` | 35 | `[/THINK]` |
| 8 | `[/TOOL_RESULTS]` | 36, 37 | `[MODEL_SETTINGS]`, `[/MODEL_SETTINGS]` |

Rendering reproduces `mistral_common`'s v15 instruct tokenizer
`[WT: mistral_common 2.0.0rc1, tokens/tokenizers/instruct.py]`. With `T(x)` the tokenisation of text `x`
and `J(v)` = Python `json.dumps(v, ensure_ascii=False)` (separators `", "` and `": "`):

```
prompt      := <s> message*
system      := [SYSTEM_PROMPT] T(content) [/SYSTEM_PROMPT]
user        := tools? settings? [INST] T(content) [/INST]        # tools and settings only on the FIRST user message
tools       := [AVAILABLE_TOOLS] T(J(tool list)) [/AVAILABLE_TOOLS]      # only if the request has tools
settings    := [MODEL_SETTINGS] T(J(settings, top-level keys sorted)) [/MODEL_SETTINGS]   # only if non-empty
assistant   := think? T(content) toolcall* </s>
think       := [THINK] T(reasoning) [/THINK]
toolcall    := [TOOL_CALLS] T(name) [ARGS] T(J(arguments))
tool        := [TOOL_RESULTS] T(content) [/TOOL_RESULTS]
```

- The tool list is serialised without `function.strict`. Tool-call ids are required by the schema but
  are not tokenised (v13 and later).
- `settings` is `{"reasoning_effort": <value>}` when reasoning effort applies.
- A final assistant message with `"prefix": true` is rendered without `</s>` and with trailing spaces
  removed, and generation continues it.
- A reasoning part inside a system message is rejected (400), as `mistral_common` does for v15.

**Arbiter.** The rules above are a transcription; the binding definition is a golden corpus of
(request → token ids) pairs produced offline with `mistral_common` 2.0.0rc1 on the CPU, covering every
role, tools, tool results, reasoning, settings present and absent, prefix messages and Unicode edge
cases. `ChatDialect::render` must reproduce every pair exactly (test T-TOK, [SPEC.md](SPEC.md) §9). Two
points are decided by that corpus rather than by this text: the exact key order and defaulting of the
serialised tool list, and whether `[MODEL_SETTINGS]` is emitted when the request does not set
`reasoning_effort` (the tokenizer's `model_settings_builder` declares a default of `"high"`; this
document assumes the default is applied, and `--default-reasoning-effort` exists so that the server can
match whichever behaviour the corpus shows for the baseline).

### 6.5 Parsing the model's output

The parser consumes **token ids**, not text, so content that merely looks like a marker cannot confuse it.

```
                 [THINK]                    [/THINK]
     ┌─────────► Reasoning ────────────────────────────┐
     │               │ [TOOL_CALLS]                     ▼
  Content ───────────┼──────────────► ToolName ──[ARGS]──► ToolArgs ──[TOOL_CALLS]──► ToolName …
     ▲  [TOOL_CALLS] │                    │ [CALL_ID]         │
     └───────────────┘                    ▼                   │ </s> or stop
                                      ToolCallId ──[ARGS]─────┘──────────► End
```

| State | Tokens go to | Leaves on |
|---|---|---|
| `Content` | `delta.content` | `[THINK]` → `Reasoning`; `[TOOL_CALLS]` → `ToolName`; `</s>` → `End` |
| `Reasoning` | `delta.reasoning` | `[/THINK]` → `Content`; `[TOOL_CALLS]` → `ToolName` (a tool call implicitly ends reasoning); `</s>` → `End` |
| `ToolName` | the name of tool call *i* | `[ARGS]` → `ToolArgs`; `[CALL_ID]` → `ToolCallId` |
| `ToolCallId` | discarded | `[ARGS]` → `ToolArgs` |
| `ToolArgs` | `delta.tool_calls[i].function.arguments` | `[TOOL_CALLS]` → `ToolName` for call *i+1*; `</s>` → `End` |

- Special tokens are never returned as text.
- A tool call's first delta (index, `id`, `type`, `function.name`, empty `arguments`) is sent when
  `[ARGS]` arrives; argument text follows as it is generated.
- Tool-call ids are 9 random alphanumeric characters, the format the baseline's Mistral parser produces
  `[WT: vllm tool parser]`.
- `finish_reason` is `tool_calls` if at least one tool call was parsed.
- Arguments are returned verbatim. If they are not valid JSON at the end of generation the response is
  still returned and `sparkplug_tool_call_invalid_json_total` is incremented.
- This mirrors the baseline's `--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice`
  configuration `[STUDY, deploy-vllm-sanitized.json]`.

`tool_choice`:

| Value | Behaviour |
|---|---|
| `"auto"` (default with tools) | tools rendered; the model decides |
| `"none"` (default without tools) | tools are not rendered |
| `"required"` | tools rendered; `[TOOL_CALLS]` is appended to the prompt, so the output starts in `ToolName` |
| named function | tools rendered; `[TOOL_CALLS] T(name) [ARGS]` appended, so the output starts in `ToolArgs` of that function |

Forcing is by prompt prefix, not by grammar: the function name is guaranteed, the JSON validity of the
arguments is not ([SPEC.md](SPEC.md) §11). With `parallel_tool_calls: false`, generation stops when a
second `[TOOL_CALLS]` is emitted.

### 6.6 `GET /v1/models`

```json
{"object": "list", "data": [{
  "id": "nemochonk-nano", "object": "model", "created": 1797724800, "owned_by": "sparkplug",
  "max_model_len": 131072,
  "x_sparkplug": {"arch": "nemochonk_nano", "recipe": "w25-int4-mxfp8",
                  "artifact_uuid": "3f9a1c2e-…", "mtp_k": 2, "residency": "registered"}
}]}
```

One entry per served model name; all entries describe the same artifact.

### 6.7 `GET /healthz`

| Engine state | Status | Body |
|---|---:|---|
| `Starting` | 503 | `{"status":"starting","stage":"register"}` |
| `Ready`, `Busy` | 200 | `{"status":"ready","state":"Ready","queue_depth":0,"uptime_s":12.3}` |
| `Draining` | 503 | `{"status":"draining"}` |
| `Failed` | 503 | `{"status":"failed","error":"…"}` |

The first 200 defines the end of a **cold start**.

### 6.8 `GET /metrics`

Prometheus text format 0.0.4. All series are prefixed `sparkplug_`.

| Series | Type | Labels | Meaning |
|---|---|---|---|
| `build_info` | gauge (1) | `version`, `git_sha`, `arch`, `recipe`, `artifact_uuid` | |
| `engine_state` | gauge (0/1) | `state` | one series per state |
| `cold_start_seconds` | gauge | `stage` (`total`, `verify`, `context`, `map`, `register`, `state`, `tokenizer`, `graph`, `warmup`) | |
| `weights_bytes` | gauge | `residency` | |
| `state_bytes` | gauge | `kind` (`kv`, `gdp_checkpoint`, `ring`, `scratch`) | committed bytes |
| `slots` | gauge | `state` (`active`, `cached`, `free`) | |
| `checkpoints` | gauge | `kind` (`tail`, `turn`, `anchor`) | |
| `requests_total` | counter | `outcome` (`stop`, `length`, `tool_calls`, `cancelled`, `rejected`, `failed`) | |
| `queue_depth` | gauge | | |
| `queue_wait_seconds` | histogram | | |
| `prompt_tokens_total` | counter | | |
| `prompt_tokens_cached_total` | counter | | |
| `generation_tokens_total` | counter | | emitted tokens |
| `ttft_seconds` | histogram | | |
| `inter_chunk_latency_seconds` | histogram | | ITL |
| `request_seconds` | histogram | | admission to finish |
| `step_seconds` | histogram | `phase` (`decode`, `prefill`) | |
| `decode_tokens_per_second` | gauge | | last finished request, decode only |
| `prefill_tokens_per_second` | gauge | | last finished request |
| `mtp_drafted_total` | counter | | |
| `mtp_accepted_total` | counter | `position` (`0`, `1`) | |
| `router_routes_total`, `router_rows_total` | counter | | mean active k = routes ÷ rows |
| `head_steps_total` | counter | `mode` (`screen`, `full`) | |
| `head_rescore_candidates` | histogram | | candidates per row |
| `head_screen_fallback_total` | counter | `reason` (`overflow`) | |
| `head_audit_disagreements_total` | counter | | |
| `sampler_steps_total` | counter | `site` (`graph`, `host`) | |
| `prefix_cache_lookups_total` | counter | `result` (`hit`, `fork`, `miss`) | |
| `prefix_cache_restored_tokens_total` | counter | | |
| `prefix_cache_recomputed_tokens_total` | counter | | tail recompute |
| `tool_call_invalid_json_total` | counter | | |
| `device_errors_total` | counter | | |

Histogram buckets (seconds): `ttft` and `request`: 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60,
120; `inter_chunk_latency` and `step{phase="decode"}`: 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05,
0.1, 0.25; `queue_wait`: 0.001, 0.01, 0.1, 1, 10, 60.

The acceptance rate (`mtp_accepted_total ÷ mtp_drafted_total`), the mean active k and the cached-token
ratio are the three numbers the study had to dig out of the baseline's counters to explain its
throughput `[STUDY §1.7, §3.2, §3.6, §4.2]`; here they are first-class.

### 6.9 Errors

```json
{"error": {"message": "prompt is 140213 tokens; the context limit is 131072", "type": "invalid_request_error",
           "param": "messages", "code": "context_length_exceeded"}}
```

| HTTP | `type` | `code` | When |
|---:|---|---|---|
| 400 | `invalid_request_error` | `invalid_json` | body is not JSON |
| 400 | `invalid_request_error` | `invalid_value` | a field has the wrong type or range (`param` names it) |
| 400 | `invalid_request_error` | `unsupported_parameter` | `response_format` other than text; unknown field with `--strict-requests` |
| 400 | `invalid_request_error` | `unsupported_content` | image, audio or file content part |
| 400 | `invalid_request_error` | `n_not_supported` | `n ≠ 1` |
| 400 | `invalid_request_error` | `context_length_exceeded` | rendered prompt does not fit |
| 401 | `authentication_error` | `invalid_api_key` | missing or wrong bearer token |
| 404 | `invalid_request_error` | `model_not_found` | `model` is not a served name |
| 404 | `invalid_request_error` | `not_found` | unknown path |
| 413 | `invalid_request_error` | `request_too_large` | body exceeds `--max-body-bytes` |
| 429 | `rate_limit_error` | `queue_full` | FIFO queue full; `Retry-After: 1` |
| 500 | `server_error` | `internal_error` | bug |
| 500 | `server_error` | `device_fault` | CUDA or numeric fault; the server then exits with code 9 |
| 503 | `server_error` | `not_ready` / `shutting_down` | engine `Starting` / `Draining` |

---

## 7. Compatibility with the baseline deployment

| Aspect | Baseline (`f3884eb`) `[STUDY, deploy-vllm-sanitized.json]` | sparkplug |
|---|---|---|
| Served names | `spark`, `nemochonk-nano` | `--served-model-name spark nemochonk-nano` |
| Port | 18001 | `--port 18001` |
| Context | `MAX_MODEL_LEN=524288` | `--max-context 524288` (default 131,072) |
| Concurrency | `MAX_NUM_SEQS=16` | 1 active, FIFO of 8 |
| K | 2 | 2 |
| Reasoning field | `reasoning` | `reasoning` (`--reasoning-field`) |
| Tool calls | Mistral parser, auto tool choice | §6.5 |
| Endpoints | chat completions, completions, responses, Anthropic messages, tokenise, … | chat completions, models, healthz, metrics |
| `validate.py` (13 checks) | 13 / 13 | the 6 checks that use `/v1/models` and `/v1/chat/completions` (`models`, `chat`, `chat_stream`, `tools`, `tools_roundtrip`, `tools_stream`); the other 7 exercise `/v1/messages` and `/v1/responses`, which are out of scope |

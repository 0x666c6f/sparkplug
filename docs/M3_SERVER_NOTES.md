# M3 server and prefix-cache notes

Status of the HTTP, server and prefix-cache items of Milestone M3 ([ROADMAP.md](ROADMAP.md) §6, items 1–4
and 6; M2 item 12), built on branch `feat/m3-server-prefix`, and every place where the code had to decide
something the documents leave open or differ from their text. Each item names the code that carries it.

**Everything here was developed and tested on the reference backend, on CPU.** The GB10 was reserved for
the M1 benchmarks while this was written: no CUDA test and no GPU benchmark was run. What that leaves
owed is in §4.

**Merged into `main` on 2026-12-21**, after the M3 CLI work (`feat/m3-cli-bench-coldstart`) and the two M2
branches. What the merge decided where the branches met:

- The CLI keeps `main`'s shape (the `bench/` modules, `open_ready`, the lifecycle of `serve`) and takes
  this branch's flags. `PoolArgs` carries both sides' fields (`verify_payload`; `anchor_interval`,
  `fork_threshold`), and `PoolArgs::single()` is the one-slot default with the default cache policy.
- `sampler_steps_total{site}` is the engine's own series (`Telemetry::render`, from the MTP branch); the
  copy this branch derived from `EngineStats` is gone. The head counters (`head_steps_total`,
  `head_screen_fallback_total`, `head_audits_total`, `head_audit_disagreements_total`) are on `/metrics`
  now, and the contract test lists them as present.
- The test rig of `sparkplug-server` pins `default_k = 0` and the full head, as the rig of
  `sparkplug-models` does: these tests are about the HTTP contract of exact decode, and the engine's
  defaults (K = 2, the Q2 screen) changed under them.
- `requests_total{outcome}` counts chat requests as the client saw them end, so the warm-up step of
  `serve --warmup` is no longer one of them; the lifecycle test reads it from
  `generation_tokens_total`.
- **An engine fault the merged server exposed:** a request cancelled inside its admission (the client
  gone between the queue and the slot lease) left the engine `Busy` while it waited for the next
  request, so `/healthz` and `engine_state` said busy on an idle server until another request came.
  This server cancels promptly enough to hit it about every other run of
  `clients_that_go_away_leave_the_server_whole`. `engine_thread` now returns to `Ready` before it
  blocks on the queue (`engine/step.rs`); the test polls for the settled state instead of sampling it
  once. 14 of 14 runs pass.

**Extended on 2026-12-22 on `feat/w6-openai-parity`**, on the CPU too: the other endpoints of OpenAI's API,
`n`, `prediction`, and models with a chat format of their own. What there is now is in §2.4, what was
decided on the way in §3.4 and §3.5, what is missing at the end of §4.

## 1. Status

| Item | What | State | Tests |
|---|---|---|---|
| 1 | Full request contract: every field of §6.1, every error of §6.9, stop strings, usage, `/v1/models`, `/healthz`; the response and SSE framing of §6.2–§6.3 | done (the `Starting` body has no `stage`, §4) | A01–A42 (`sparkplug-server/tests/chat.rs`, scripted model), `tests/http.rs` (real engine), unit tests of `schema`, `errors`, `stop`, `json` |
| 2 | Tool calling: tool rendering, tool-call parser, forced tool choice by prompt prefix; the whole golden corpus | done; **T-TOK 100 %** | `tests/ttok.rs` (485 chat cases — 400 rendered, 85 rejected — and 217 tokenizer cases, equal to `mistral_common` with both the mini and the model tokenizer), A06, A23–A25, A33 |
| 3 | Reasoning parser across stream boundaries, all five states | done | A22, A32, A34 (every way of cutting a scripted answer into steps), parser unit tests |
| 4 | Prefix cache: retention (tail, turn, anchor), longest-common-prefix match on the 64-token grid, fork or in place, eviction under the budget, shared across slots | done on the reference backend; `serve --anchor-interval`, `--fork-threshold` wired | E-9, E-10 (`sparkplug-models/tests/prefix_cache.rs`), policy unit tests (`sparkplug-core::state`), `metrics_follow_the_tokens_and_the_prefix_cache` (`tests/http.rs`) |
| 6 | Structured request log; `/metrics` with every series of §6.8 the CPU build can produce | done on CPU; the audit against the GPU build is owed (§4) | `tests/logs.rs`, `metrics_expose_the_series_of_the_contract` |

## 2. What exists

### 2.1 Prefix cache (`sparkplug-core::state`)

`HostStatePool` now carries the whole policy of ARCHITECTURE.md §8. It is still the pool of both backends
(M0 deviation 14): the policy is shared code, the backend's allocator provides the memory.

- **Matching.** `acquire` takes the longest common prefix `H` of the prompt and each slot's history. A
  slot's restore point is its largest checkpoint `≤ min(H, prompt.len − 1)`. The slot with the largest
  restore point wins; ties go to an idle slot, then the longer shared prefix, then the least recently
  used slot.
- **Fork or in place.** A slot another request holds is always forked. An idle slot is reused in place
  when the prompt continues its conversation (§3, decision 2) or when the slot is the one a cold start
  would evict anyway (decision 3); otherwise its prefix is forked into the least recently used idle slot.
  A fork copies KV rows and indexer keys `[0, R)`, puts the checkpoint at `R` into the new slot's ring
  entry 0 **and stores it as the new slot's own checkpoint** (decision 4).
- **Retention.** One record can be kept for several reasons (tail, turn, branch, anchor); it is freed when
  none is left. Two tails per slot; turn and branch checkpoints of the last `turn_keep` storing requests of a
  slot; an anchor at every multiple of `anchor_interval`.
- **Eviction.** A new checkpoint takes a free record; else, slot by slot from the least recently used
  (the requesting slot last): plain turn checkpoints oldest first, then anchors, finest spacing first (an
  anchor at an odd multiple of the interval goes before one at a multiple of 2, 4, 8 … intervals), then branch
  checkpoints oldest first, and last the deepest checkpoint before the end of the slot's last prompt
  (decision 8). A tail then replaces its own slot's older tail, and as the last resort evicts the least
  recently used *idle* slot whole. Anything else is dropped and counted (`PoolStats::checkpoints_dropped`).
- **Prefill.** `StatePool::prefill_pass_rows` (new, with a default) lets the pool end a pass early, so
  that a pass never crosses more checkpoints it must keep than there are staging records
  (`MAX_PASS_CHECKPOINTS` = 4). The engine plans its passes with it (`engine::prefill::pass_rows`).
  With the defaults (8,192-row passes, anchors every 4,096) no pass is ever cut.
- **Policies.** `use_only` restores and stores nothing; `bypass` starts cold, stores nothing, and leaves
  its slot first in line for reuse.
- **No recurrent state.** With `recurrent_bytes == 0` there is no grid: a prefix resumes at any position
  with the same matching rules (SPEC user story 69). At first only a pool-level test covered this. Since the dense
  profile (ADR-011) `the_prefix_cache_resumes_a_dense_slot` runs it at seam S1 (`sparkplug-models/tests/dense.rs`).

New knobs: `HostStatePool::with_policy(anchor_interval, fork_threshold)` (defaults 4,096 and 0.5).
`PoolConfig` is unchanged, so no caller had to change.

New counters in `PoolStats`: `tail_checkpoints`, `turn_checkpoints`, `anchor_checkpoints`,
`checkpoints_evicted`, `slots_evicted`, `in_place`, `cold` (next to `forks`, `checkpoints_dropped`).

**Tests.** E-9 and E-10 run the real engine on the tiny fixture and the reference backend. Every request
of every scenario is compared, token for token, with a second rig that only ever runs cold (E-10), and
has its prefill rows counted at the kernel seam: exactly `prompt.len − 1 − cached_tokens`, since the first
step reads the last token (c4dafdd). Every checkpoint left at the end of a scenario is compared byte for byte
with the state a cold prefill of its history leaves (I7). The scenarios: a growing conversation (G-K1: every
turn resumes at `floor64` of what the previous turn left, or later), restore-point edge cases, shared system
prompts over three slots with fork, in-place
continuation, regeneration and LRU reuse, `fork_threshold`, retention of each kind and what each kind
restores, a long prefill with anchors every 64 tokens, eviction under a six-record budget, three
requests running at once from one cached prefix, interruption at seven points relative to the grid
(greedy and seeded sampling), and the three cache policies. The pool's own unit tests drive it with
fingerprint states through the same protocol and pin the exact eviction order.


### 2.2 The HTTP contract (`sparkplug-server`)

| Module | Carries |
|---|---|
| `schema` | §6.1: the body is read once, every field parsed and range-checked into a `ChatRequest`, or the §6.9 error naming the field (`param`) |
| `template` | §6.4: the Tekken v15 renderer, step for step `mistral_common` 2.0.0rc1 (request reader, normaliser, settings builder, validator, layout); held to T-TOK |
| `prompt` | the server's use of the template: `--default-reasoning-effort`, `tool_choice` forcing, the state the output parser starts in, the error of a refused conversation |
| `parser` | §6.5: the five-state parser over token ids, one token at a time; tool-call ids |
| `stop` | stop strings on content text, holding back only what could still begin a match |
| `chat` | `POST /v1/chat/completions`: one `Run` per request (engine events in, pieces out, accounting), the JSON body of §6.2 and the SSE stream of §6.3 built from it |
| `errors`, `json`, `metrics` | the §6.9 table; compact JSON with the key order of §6.2–§6.3; `/metrics` (§6.8) |
| `lib` | routing, bearer authentication (constant-time compare), `/healthz` and `/health`, `/v1/models`, `TCP_NODELAY` on every accepted socket (now in `conn`) |

`AppState::new(engine, tokenizer, cfg)` takes the artifact's tokenizer (the server now renders and
parses itself). `AppState::with_source` puts any `TokenSource` behind the same HTTP layer: the
A-tests of `tests/chat.rs` script what the model says through `sparkplug_core::testing::scripted_generation`
(new), and see exactly the `GenerateRequest` the engine would have received. `tests/http.rs` runs the
real engine on the tiny fixture.

`sparkplug serve` gained the request-default flags of API_AND_CLI.md §2 (`--default-temperature`,
`--default-top-p`, `--default-min-p`, `--default-reasoning-effort`, `--reasoning-field`,
`--stream-granularity`, `--strict-requests`) and the prefix-cache flags `--anchor-interval` (multiple of
64, 0 disables anchors) and `--fork-threshold` (in [0, 1]); bad values exit 2 before the artifact opens.

### 2.3 Structured logs and `/metrics`

Every chat request that reaches the engine leaves **one** event of target `sparkplug::request`
(`--log-format json` makes its fields JSON keys): `id` (the response's `chatcmpl-…`), `model`,
`stream`, then either `finish_reason`, `prompt_tokens`, `cached_tokens`, `completion_tokens`,
`reasoning_tokens`, `tool_calls`, `tool_calls_invalid_json`, `queue_wait_ms`, `ttft_ms`, `total_ms`
(INFO), or `outcome` (`rejected`, `failed`, `cancelled`), `code` and `completion_tokens` (WARN; a client
disconnect is INFO). A request refused by validation (400) gets its answer and no event. (2026-12-23: the endpoints
of §2.4 leave the same event. It also has `choices`; `cut` where the server ended an answer itself, `stop_string` or
`tool_call`; and `trace_id` if the caller sent a `traceparent`. `failed` and `cancelled` come with `total_ms` too.)

`/metrics` carried every series of §6.8 except the seven the CPU build had nothing to report for, and has those since
(§4); `tests/http.rs` asserts each present series is declared once with HELP and TYPE, the labels of the
contract, and that the ones only `sparkplug serve` sets stay absent rather than being faked. New on this branch:
`requests_total{outcome}` with the six outcomes of the contract (the HTTP layer counts them; M0's
`completed` is gone), `checkpoints{kind}` by tail / turn / anchor, `tool_call_invalid_json_total`,
`request_seconds`, `decode_tokens_per_second`, `prefill_tokens_per_second`, and
`sse_event_gap_seconds` fed by chat streams.

### 2.4 The rest of OpenAI's API (W6)

| Module | Carries |
|---|---|
| `chat` | besides its own endpoint what the three that generate share: `answer` (from the body of a request to its response), `Run` (one request: its choices, their generations, the accounting), `Turn` (the tokens of one choice, read), and `Shape` (how an endpoint writes its answer, in one piece or as events) |
| `completions` | `POST /v1/completions`: a text, token ids, or a list of either; `n`, `best_of`, `echo`, `logprobs` in columns |
| `responses` | `POST /v1/responses`: turns the items of a request into the same chat, and the answer into items; the event stream |
| `tokenize` | `POST /tokenize` and `POST /detokenize`, in the shapes of vLLM's |
| `template::{format, calls, qwen4, muse}` | models that do not speak Mistral's format: the seam for their renderer (`ChatFormat`), and the readers of their answers |
| `lib` | `/v1/models/{id}`; a 405 in the format of the other errors; `ServerConfig::{format, end_tokens}` |

A new endpoint that generates is a `Shape` and a function from a body to an `Asked`. Streams, clients that
leave, keep-alives, the queue, metrics and the log are the same for all of them, and tested with the chat.

**Several choices, one evaluation of the prompt.** The first choice of a prompt goes to the engine alone.
When its first token is there, the state of the prompt is in its slot, and the other choices go on from a
copy of that: each recomputes at most the 64 tokens behind the last checkpoint (one, since c4dafdd). The engine
needs nothing new for this; to it, each choice is a request that finds its prompt in the cache. A request never has more
generations in the engine than the engine runs side by side (`--max-concurrency`). The rest wait in the
server, so that `n: 128` cannot fill the queue for everybody else.

**Every end token.** `eos_token_ids` of an artifact can have several, and `ModelInfo` has the first. The
server passes the engine all it knows of as `stop_token_ids`: the engine's own, those of
`ServerConfig::end_tokens`, and those the tokenizer has under a name that ends a turn in one of the formats
(`prompt::END_TOKENS`). The readers end at any of them.

**A model with a chat format of its own.** The renderers of Qwen4 and Muse-Glimmer live in
`sparkplug-format`, which this crate does not depend on. Whoever embeds the server hands it one: a function
from the text of a chat request to a prompt (`ServerConfig::format`). How the answers are read is here,
because that is part of the stream. Without a `format` everything is as before.

**`prediction`** is checked, turned into tokens and handed to `TokenSource::submit_predicted`. The engine
tells it to the host drafter it lends the request (`HostDrafter::predict`), if it was opened with one.

Tests: `tests/{completions,responses}.rs`; A29, A50–A58, A60–A63 and A70–A75 in `tests/chat.rs`;
`tests/http.rs` for `/v1/models/{id}`, the tokenizer's endpoints and the 405; answers of the two formats, and
what the references read in them, in `tests/common/answers`.

## 3. Deviations and decisions

### 3.1 Prefix cache

1. **The slot with the largest restore point, not the largest `H`.** ARCHITECTURE.md §8.3 step 2 chose
   the slot with the longest common prefix until 302828f. A slot can share more and still offer less (its checkpoints
   inside the shared part were evicted), so the pool ranks by the restore point, which is what the
   request pays for. With intact checkpoints the two rules pick the same slot. (`state::Match::rank`.)

2. **In place only if the prompt contains the conversation's first prompt.** The architecture's rule was
   `H ≥ fork_threshold × slot.len`. Alone, it rewinds a conversation whenever a *different* conversation
   shares a system prompt longer than half of it — two short conversations behind one large system prompt
   would rewind each other on every turn, which is what SPEC user story 35 asks not to happen. Each slot
   therefore remembers the length of the prompt its conversation started with; a prompt that does not
   share at least that much is another conversation and is forked, whatever the ratio. The threshold
   still applies on top (a regeneration of an early turn of a long conversation forks). Tests:
   `conversations_that_share_a_long_system_prompt_do_not_rewind_each_other`,
   `e9_shared_prefixes_fork_and_conversations_continue_in_place`.

3. **The least recently used idle slot is reused in place, never forked out of.** When the best slot is
   also the slot a cold start would take, forking would evict a *newer* conversation to preserve an older
   one, and pay a copy for it. The pool rewinds the slot instead.

4. **A fork owns a checkpoint at its restore point.** M0's fork only filled the ring. A forked request
   that ended before the next grid position then left a slot with no checkpoint at
   `floor64(context_len)` (I4) and could not be resumed. Cost: one more checkpoint copy per fork.

5. **Branch checkpoints.** When a prompt leaves the closest cached history at a point where no checkpoint
   exists (the usual case for the second conversation behind a system prompt: the first one kept nothing
   inside it), prefill keeps one more checkpoint at `floor64` of that point, as a turn checkpoint of the
   request. The second conversation still starts cold; from the third on the system prompt is cached.
   Cost: at most one extra record per request. `turn_keep` retires it like any turn checkpoint, but under the
   budget it outlives the anchors: of all checkpoints it is the one that two requests have already shared.
   That holds only where the history goes on without the prompt. The next turn of a conversation continues its
   history, and what it resumes from is a plain turn checkpoint.

6. **Turn checkpoints of a prompt that ends on the grid.** A repeat of a prompt of length `L` can resume
   no higher than `L − 1`. When `L` is a multiple of 64 the pool therefore also keeps `L − 64` as a turn
   checkpoint, and such a repeat recomputed 64 tokens. G-K1's bound (≤ 63 + tokens added) is stated for a
   conversation that grows, where at least one token is added; it holds there. Since c4dafdd the state at `L − 1`
   is kept as well, off the grid, so a repeat of any prompt recomputes its last token alone, in its first step
   ([ADR-006](ADRs/ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md)).

7. **A regeneration is a turn.** `turn_keep` counts storing requests on a slot. Regenerating the last
   turn eight times expires the first turn's checkpoint.

8. **Eviction details the text leaves open.** "Anchors, coarsest spacing last" is implemented as: by the
   number of times the anchor's position divides by two intervals, lowest first; among equals, the lowest
   position first. A checkpoint that is both a turn checkpoint and an anchor is evicted as an anchor, and a branch
   checkpoint as a branch checkpoint, also where there is an anchor. The deepest checkpoint before the end of
   a slot's last prompt goes last, whatever its kind: agents send long prompts that differ only near the end, and
   with that checkpoint gone such a prompt starts at a coarse anchor, or at 0. After a short answer it is the
   deepest one before the tails. An answer of more than 64 to 128 tokens has moved the tails on, and the deepest one
   before them is at the end of the prompt, where only a prompt that contains all of that one can resume. Eviction
   still goes slot by slot, so an idle slot gives up this checkpoint too before the next one gives up anything: of
   eight conversations of 131,008 tokens, the default budget leaves the three or four used longest ago only their
   tails.
   An anchor never evicts another checkpoint of its own slot. A leased slot's tails are never evicted;
   its other checkpoints can be. Tests: `sibling_divergence_retains_last_pre_tail_anchor_under_budget_pressure`,
   `sibling_branch_checkpoint_survives_anchor_eviction`,
   `sibling_divergence_with_zero_anchor_interval_keeps_branch`.

9. **`bypass` leaves its slot first in line.** Its history stays (I4) but has no checkpoint, so nothing
   can resume from it; `last_used` is reset so the next cold start takes that slot rather than a useful
   one.


### 3.2 HTTP server

10. **`finish_reason` is `tool_calls` whenever a call was parsed**, even if `max_tokens` cut the
    arguments (the baseline's parser reports it so). The cut arguments are returned and counted by
    `tool_call_invalid_json_total`. A call closed without `[ARGS]` gets arguments `{}`; a blank name is
    no call; a name still being read when the output is cut is dropped, not announced half-read.
    Since W7 one answer is an exception: of one that is held to a format or to strict tools, `tool_calls` says
    that every call is complete, so there a budget that ran out gives `length`, as at OpenAI.
11. **The server, not the engine, ends a generation at a stop string or at a second `[TOOL_CALLS]`**
    (`parallel_tool_calls: false`): it answers at once and drops the generation, which cancels it.
    `completion_tokens` counts the tokens read up to and including the one that matched.
12. **`reasoning_tokens` counts the reasoning text and its `[THINK]` / `[/THINK]` markers.** A response
    with reasoning only has `content: ""`, not `null` (`null` is kept for tool calls without content).
13. **Log-probabilities.** A special token is reported by name with `bytes: null`; a token the sampler
    had ruled out (`-inf`) is reported as `-9999.0`, as OpenAI does. In a stream the entries travel with
    the chunk of the step that produced them; those of tokens that produced no text (the EOS) with the
    final chunk.
14. **Outcomes.** `rejected` counts admission refusals (queue or memory full, not accepting), a client that leaves
    while it waits for a place, and an answer that cannot go on (item 52). A request the
    engine cancels while draining answers 503 `shutting_down` and counts as `cancelled`.
    `Rejected::Invalid` from the engine maps to 400 `invalid_value` without `param`.
15. **Context check.** A prompt fits if one generated token fits after it (`prompt + 1 ≤ max_context`),
    else 400 `context_length_exceeded`; `max_tokens` is then clamped to what is left.
16. **`reasoning_effort: "none"`** (and `--default-reasoning-effort none`) leaves the effort out of the
    model settings, and the block out of the prompt when nothing else is in it. `mistral_common` has no
    such prompt (its builder does not list `none`); the default `high` is what the corpus shows the
    reference renders for a request that names none (`single/hello`), so the default matches the baseline.
    `--effort-none hold` also puts an empty `[THINK][/THINK]` in front of the answer, and of every earlier one without
    reasoning (`MistralV15::empty_reasoning`), and takes the two marks from the answer as a constraint of the request
    (`no_reasoning`). Without the flag, the default, there is neither.
17. **Keep-alive.** `: keep-alive` comments are sent every `ServerConfig::keep_alive` (15 s) until the
    first token, as §6.3 says, and not after: once tokens flow, the chunks are the keep-alive.

### 3.3 Prompt rendering (T-TOK)

The renderer follows `mistral_common` 2.0.0rc1 and the corpus decides every point the transcription of
§6.4 left open (tool-list key order and defaults; `[MODEL_SETTINGS]` with the default effort when the
request names none). Five differences are deliberate; each is on input the reference treats in a way
the served model cannot use, or that no client sends by accident:

18. A message-level `"prefix": true` on the final assistant message is honoured (§6.4); `from_openai`
    drops it, the native model reads it.
19. Audio parts are refused as `unsupported_content`, and so are image parts unless `serve --vision` has opened the
    image encoder.
20. Booleans must be JSON booleans (pydantic also takes `1` and `"true"`).
21. A lone surrogate escape (`"\ud800"`) becomes U+FFFD when read. Python keeps the surrogate and
    tiktoken replaces it when it encodes: the tokens are the same.
22. JSON nesting stops at 256 levels with 400 `invalid_json`; CPython stops near 10,000 with a `RecursionError`
    whose depth depends on the interpreter build.

Since W5 (P2-6) the server also takes back as history what it answered itself, which the reference
refuses in three cases (API_AND_CLI.md §6.4). `MistralV15::own_answers` turns that on for the server; the
corpus is checked without it, rejections included.

`tool_choice` is sparkplug's rule (§6.5: `required` appends `[TOOL_CALLS]`, a named function
`[TOOL_CALLS] T(name) [ARGS]`); `mistral_common` ignores the field, so the corpus checks the layout
without it.

### 3.4 Reading the answers of Qwen4 and Muse-Glimmer (W6)

Each reader is held to a set of answers and to what the models' own code reads in them: transformers'
response templates for both, `encoding_qwen4.py` and SGLang's detector for Qwen4. 196 of 243 readings are
the same. The other 47 are listed one by one, with the reason, in `DIFFERENCES` (`template/format.rs`), and a
test fails if one more appears or one disappears. Behind them are these decisions:

23. **Text is returned as it was written.** transformers strips the whitespace around reasoning and content.
24. **Muse-Glimmer: whatever is not reasoning and not a call is content**, also a message sent as
    `commentary` and one that says no recipient. transformers has no field for them and drops them. Several
    messages of a kind are paragraphs of one text; transformers keeps the last.
25. **Qwen4: text after a call is dropped**, as `encoding_qwen4.py` does. transformers returns it.
26. **The schema of the tool says what an argument is.** Both formats write values bare, so `75001` may be a
    number or a string. It is of the first declared type that it is a value of, and any text is a string: a
    declared string is never read as something else. `null` (and Python's `None`) is null wherever the schema
    allows it, and that is looked at first. `$ref` and `allOf` are followed. Without a declared type, JSON is
    taken for what it says and any other text for a string.
27. **Numbers are read as leniently as the references read them** (`007`, `1.`, `+5`, and `3.0` for an
    integer) and written as JSON. `NaN` is a string.
28. **A call the budget cuts stays open.** Its arguments are then no valid JSON, which is how a client can
    tell. The references return the arguments that were complete as if they were all, leave the call out, or
    refuse the answer. Where the model itself ends its calls and only the closing tags are missing, the
    arguments are completed, unless it stopped in the middle of a value.
29. **A forced call is begun in the prompt**, as with Mistral's format. Muse-Glimmer says the function's name
    before anything else, so a prompt can begin a call of one that is named, or of the only one there is. For
    `required` with several functions the answer is held to a call of one of them instead (§3.6, item 49).
30. **The model's own default effort counts.** `--default-reasoning-effort` is not applied to these models:
    the flag always has a value, so the server cannot tell the operator's wish from the default.
31. **`prefix: true` and `continue_final_message` are refused**: the formats have no open messages.

### 3.5 The other endpoints, `n` and `prediction` (W6)

32. **Seeds.** The first choice has the request's `seed`: it is the answer the request would get with
    `n: 1`. The seeds of the others are derived from it, so a request with a seed can be repeated as a whole.
33. **A full queue** refuses a request at its first choice (429). A later choice that finds no room waits.
34. **One request is one request.** `n`, several prompts and `best_of` make one line in the log and one count
    in `requests_total`, with the usage of all choices. A prompt counts once.
35. **`/v1/completions`.** `max_tokens` is 16 unless given, as at OpenAI. A request can have 2,048 answers,
    prompts times candidates. `best_of` goes up to 128 (OpenAI: 20), ranks by the mean log-probability of the
    tokens, and in a stream cannot be more than `n`. `text_offset` counts characters of the returned text,
    the sampled token is always among `top_logprobs`, and a token that is half a character is
    `bytes:\xc3`. `suffix` is refused. With `echo` and `logprobs` together the tokens of the prompt are
    listed too: the engine reads the first and is made to say the others (`engine::Dictation`), which takes
    about as long as an answer of that length with every draft right.
36. **Control tokens in a text prompt.** `mistral_common` never reads the name of a control token as the
    token, so for its models a prompt that has some is sent as token ids. The tokenizers of the other two
    formats do, and so does the server for them.
37. **`/v1/responses` keeps nothing.** `store` is accepted and answered with `false`. What needs an earlier
    response is refused by name: `previous_response_id`, `conversation`, `prompt`, `background: true`, items
    of type `item_reference`. So are tools the server would have to run, and `truncation: "auto"`.
38. **A conversation in items is the same chat.** Reasoning, a message and calls that follow each other are
    one message of the assistant; anything out of that order begins the next, so that nothing is moved.
    Muse-Glimmer does speak after a call, and its template takes neighbouring messages for one turn. A test
    compares what the engine is asked with what the same chat asks, for all three formats.
39. **The items of an answer** come in the order they were generated, each with its status. Reasoning is
    returned in the open, as `reasoning_text`; `reasoning.summary` is accepted, and there is no summary. An
    answer that ran out of budget is `incomplete`, and so is its last item. Sent back as the last item of
    the next request, an unfinished text or reasoning is continued (Mistral's format only). With
    `x_resume_items` a closed thought is `completed` there, and the pieces of one text are joined.
40. **Log-probabilities of a response** are those of the tokens of its texts. A control token has
    `bytes: []`, since the field cannot be null there.
41. **The events of a response** have no `[DONE]` after them, as at OpenAI. A failure is `response.failed`
    with what there was of the answer.
42. **The end of a stream does not count as falling behind.** The last events of a response repeat all of it
    up to four times, which can be more than `max_stream_backlog_bytes` for a client that has kept up.
    Nothing comes after them, so what a client can make the server hold is bounded by its answer.
43. **`/tokenize` takes the body of a chat request as it is** and lays it out with the same code. It answers
    for prompts of any length: whoever asks may want to know by how much one is too long.
44. **405.** A known path with a method it does not have answers `method_not_supported` with `Allow`, behind
    the API key like everything else.

### 3.6 Structured output (W7)

How an answer is held to a format is in [V2_GRAMMAR_CONSTRAINED.md](V2_GRAMMAR_CONSTRAINED.md) §7.3. These are
the decisions a client meets:

45. **A `response_format` is kept or refused**, whatever its `strict` says: a schema that cannot be enforced, or
    is none, is a 400 with the keyword and its place. OpenAI takes `strict: false` for a wish that may be
    missed. Here it decides one thing only: words that hold nobody to anything in Draft 7
    (`format`, and those it does not know) are refused under `strict: true`, and logged otherwise. Words that
    begin with `x-` always pass.
46. **A tool is held to its parameters if it says `strict: true`,** and only then: clients send schemas today
    that nobody has ever checked. What cannot be enforced is a 400 there as well. That goes for
    `/v1/responses` too, where OpenAI's default is `true`; the response repeats what was sent.
    What would do nothing where it stands is a 400 too (`invalid_value`): every member of a format that means
    nothing here, such as a schema beside the type `json_object`, a `strict` beside the `json_schema` or one that
    is mistyped in it, and a `strict` beside the `function` of a tool. Fields that an endpoint does not know are
    ignored without `--strict-requests`, but not a format: a JSON `response_format` in `/v1/completions` or
    `/v1/responses`, a `text.format` in a chat, and the fields that vLLM, SGLang and llama.cpp have for it
    (`guided_json`, `structured_outputs`, `regex`, `grammar`, …) are a 400 (`unsupported_parameter`).
47. **Between tags the arguments of a strict tool are read by the rule they are written by.** A text is JSON if
    it is, exactly as it stands, the JSON text of a value of a kind that the argument may have, strings aside.
    Any other text is a string. The lenient readings of items 26 and 27 (`None`, `007`, whitespace around a
    number) are for tools that are not strict: the text of a strict one is never doubtful.
48. **`max_tokens` can still cut an answer.** Then `finish_reason` is `length`, and the JSON, or the last call,
    is not complete.
49. **`required` with several functions** needs nothing held where the prompt can begin a call without saying of
    which (Mistral, Qwen4). Muse-Glimmer's cannot, so the answer is held to a call of one of them, after
    reasoning if the model likes. The arguments of functions that are not strict stay free.
50. **`stop` does not go with a JSON format**: it would cut the JSON where the text stands in it. It does go
    with strict tools, since a stop string is looked for in the content alone (400 `invalid_value`).
51. **`ignore_eos`** is for measurements: the answer has as many tokens as its budget allows, whatever the
    model says, and only a stop string ends it before. It excludes everything an answer can be held to, which
    is over when it is complete (400 `invalid_value`). The prompt that `echo` and `logprobs` list (item 35) is
    a constraint for the engine too, and `ignore_eos` goes with that one: the answer behind the prompt is free.
52. **An answer that cannot go on** is a 400, or the error event of a stream that has begun. Schemas that lead
    there are refused before, so this is for want of a token: the model has none for a text that conforms. The
    engine goes on, and the request counts as `rejected`, though it was admitted.
53. **What the model is told.** Mistral's template shows it the schema, if the tokenizer has a setting for that;
    Muse-Glimmer's shows a `json_schema`. Qwen4's has no place for either: the answer conforms, but the prompt
    has to say what is wanted. `/tokenize` gives this prompt, and does not look whether the schema can be
    enforced.
54. **A message that is continued** (`prefix`, `continue_final_message`) may have been begun in another way than
    the model's: any JSON text goes on, and one that is no beginning of what the format asks for is refused.

## 4. What is owed

- **E-10 on the GPU** (SPEC: "no (and yes, repeated on GPU)", gate G-K1). The pool is the same code on
  both backends, but the CUDA path was not run here: the device suite
  (`cargo test --release -p sparkplug-cuda --features cuda`, M1_NOTES.md §2) has to be re-run on this
  branch, and the E-10 scenarios repeated on the device.
- **The `/metrics` audit against the GPU build** (item 6). A Grafana dashboard and alert rules are in
  `deploy/observability` since 4aeb2c7.
- **`/healthz` while `Starting`** answers `{"status":"starting"}` without a `stage`. No client of
  `sparkplug serve` sees either: it takes its port before the model is read and listens once the engine is open.
- **SSE gap and per-step chunks on the device** (§6.3): `sse_event_gap_seconds` is fed and tested on the
  reference backend only.

Since W6:

- **A drain while choices of a request still wait in the server** fails that request with `shutting_down`:
  the engine takes no more.
- **`n > 1` with `x_cache: "use_only"` or `"bypass"`** reads the prompt once per choice, since nothing of it
  is kept.

Done since, and once on this list:

- **JSON output and `strict` tools** (W7): §3.6.
- **Warm TTFT on the device** (ROADMAP item 4 quotes Spark A Track 1: repeat TTFT 369 → 234 ms): 40.1 ms p50
  at c1 through HTTP, on 2762403 ([M2_NOTES.md](M2_NOTES.md) §10 at 537703c).
- **`--shutdown-grace`** is applied (ab4ebb9). After the first signal the active requests get that long to
  finish and are then cancelled; connections still open 2 s later are dropped. A second signal exits at
  once (`sparkplug-cli/src/serve.rs`, `tests/lifecycle.rs`).
- **Five series** that were missing: `cold_start_seconds` and `weights_bytes`, which `sparkplug serve` sets
  (ab4ebb9), and `head_steps_total`, `head_screen_fallback_total` and `head_audit_disagreements_total`,
  which the engine counts (05a4e22).
- **Two more:** `router_routes_total` and `router_rows_total`, which the engine adds up in every step.
- **What came of a `prediction`**: `usage` has `accepted_prediction_tokens` and `rejected_prediction_tokens`.
  The engine's host drafter counts them, so both are 0 without `--drafter hybrid`.
- **`echo` with `logprobs`**, which evaluation harnesses use to score a text (item 35).

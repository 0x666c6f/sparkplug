# sparkplug — CLI and HTTP contract

Status: as built on `main` at `359a852`; what is specified and not built is in §1.4. Date: 2026-12-23.
Vocabulary: [GLOSSARY.md](GLOSSARY.md). Engine behaviour behind these surfaces:
[ARCHITECTURE.md](ARCHITECTURE.md). Source tags: [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §0.

One binary, `sparkplug`, with six subcommands: `serve`, `run`, `bench`, `convert`, `export-taps`, `doctor`. No web UI but the
page of `serve --dashboard`, which shows and changes nothing (§6.15).

---

## 1. Conventions common to all subcommands

### 1.1 Configuration precedence

`command-line flag` > `environment variable` > `--config FILE` (TOML) > built-in default.

Every long flag `--some-flag` has the TOML key `some_flag` (under a table named after the subcommand, e.g.
`[serve]`). The global flags and every flag of `serve` also have the environment variable
`SPARKPLUG_SOME_FLAG`. So has a flag that another subcommand shares with `serve`, such as `run --mtp-k` or
`bench --api-key`, or the engine flags of `export-taps`. Of the others only `bench --k` has one
(`SPARKPLUG_BENCH_K`): the flags of `convert` and those that only `export-taps` has have none, nor have
`bench --max-concurrency` and `bench --checkpoint-budget`, which are about what `bench` starts. `SPARKPLUG_MODEL` is the artifact of `serve`, `run` and `doctor`; `bench` wants it typed.
`--help` shows the variable of every flag that has one. One flag of `serve`, `run` and `bench` it leaves out:
`--serial-start` prepares the artifact after the device context and not beside it, to compare start-up times.

Boolean variables accept `1/0`, `true/false`, `yes/no` and `on/off`; anything else, an empty value included,
is a usage error. One that is off, such as `SPARKPLUG_NO_TELEMETRY=0`, overrides the key of the file and does
nothing else: it excludes no other flag. On the command line a boolean flag takes no value. Sizes accept a plain
byte count or the suffixes `KiB`, `MiB`, `GiB`.

A key of the file is a flag that nobody has to type, and takes the values that the flag takes:

```toml
log_level = "warn"                                  # a global flag: above the tables, or in one of them

[serve]
artifact = "/models/nemochonk-nano.splug"           # the positional argument
served_model_name = ["spark", "nemochonk-nano"]     # a flag that can be repeated
checkpoint_budget = "4GiB"
warmup = true
```

- Every command but `doctor` has a table; `doctor` reads `[serve]`.
- The file is TOML without dates, tables in tables and strings over several lines.
- The whole file is checked, whichever command runs. An unknown key or a value that the flag does not take
  is a usage error that names the line (exit 2). A file that cannot be read is exit 6.
- A key is ignored when its flag, or one that excludes it, is typed or set by a variable. The first line of
  the log names the keys that count and those that a variable overrides.
- The servers that `bench` starts read neither the file nor the variables of `serve`: the report lists all the
  flags they ran with.

### 1.2 Global flags

| Flag | Default | Meaning |
|---|---|---|
| `--config FILE` | none (`SPARKPLUG_CONFIG`) | TOML configuration file (§1.1) |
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
| 2 | usage error (bad flag, bad value, missing file argument, a result that would overwrite a file the command reads) |
| 3 | invalid artifact (magic, version, checksum, truncated, an architecture or recipe id that does not exist, a header that names another architecture than the parameters, a tensor missing or not the one its parameters call for) |
| 4 | device unsupported or CUDA initialisation failed. Also a model that the backend has no kernels for, a parameter, a recipe or a router setting that this version has no program for, and in `convert` a recipe that is not the checkpoint's and an architecture, a key or a tensor that it does not know ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §8.2) |
| 5 | insufficient memory for the requested configuration, `--memory-reserve` included. Also a device that runs out of memory while the weights are placed on it |
| 6 | I/O error: a file that cannot be read or written, a port that cannot be bound, a stdout that takes nothing |
| 7 | conversion source mismatch (shape, dtype, count or magic differs from what the architecture declares, a weight is NaN or infinite, or a quantisation scale does not fit its weights) |
| 8 | verification failed (`convert --verify`), or a gate of `bench` was judged and failed, with `--gate` or without it. With `--gate` also a gate that was not established |
| 9 | device fault during serving: a device error, a crash of the engine or non-finite logits that keep coming (the fourth request within 5 minutes, [ARCHITECTURE.md](ARCHITECTURE.md) §9.4), while answering requests or while draining; any fault in the `--warmup` step; an engine that hangs (`--stall-timeout`); a wrong answer in a self-check (`--self-check`). Also a device that fails while the weights are placed on it, or whose memory damages them in another way each time; a request of `run` or `bench` that the engine gave up, as for non-finite logits; and a kernel that `--backend shadow` finds out of tolerance or that the device does not run, in `bench --suite parity`, in `export-taps` and at the end of `run`, which has printed its answer by then and puts the table and the verdict on stderr. `serve --backend shadow` goes on and keeps its exit code: it warns in the log when it finds more comparisons out of tolerance, and puts the same table and verdict on stderr when it stops |
| 130 / 143 | terminated by SIGINT / SIGTERM after a second signal |

The first SIGINT or SIGTERM starts a graceful drain; the second exits immediately. While `serve` drains,
the active requests have `--shutdown-grace` seconds to finish and are then cancelled, the queued ones are
cancelled at once, and whoever comes is answered: 503 `shutting_down` to a chat request, 503 `draining`
from `/healthz`, and `Connection: close` with every response. When the drain is over the socket closes, and
the connections that are still open get 2 s to take what is left for them.

With `--ssd-cache`, what is in the slots is saved after the last request, for 20 s after the grace at most, also the
conversations whose answers were cut off. Then the self-check looks at the engine once more, if anything was saved that
none has vouched for, and what a wrong engine has saved is deleted. An engine that has not ended its requests some 10 s
after the grace hangs, and so does one that has not stopped soon after the save and the check: the exit code is 9. After
a fault the process ends within 10 s, whatever state the device is in. All in all a drain takes the grace and 20 s at
most, or 40 s with `--ssd-cache`.

### 1.4 Specified, not built

The binary answers each of these flags with a usage error, exit code 2.

| Flag | Command | Meant for | Today |
|---|---|---|---|
| `--head-margin F`, `--head-cap N` | `serve`, `run`, `bench` | margin and candidate cap of the Q2 screen | fixed at 10.0 and 512 |
| `--allow-eager` | `serve` | starting although the default step graph cannot be captured | not needed: starting does not depend on a capture, and a shape that cannot be captured runs kernel by kernel ([ARCHITECTURE.md](ARCHITECTURE.md) §9.3) |
| `--engine-cpu N` | `serve` | pinning the engine thread to a CPU | not needed: `--cpu-affinity` (§2) gives it a cluster of its own, or the CPUs of a list |
| `--profile-kernels` | `serve` | µs per kernel family and layer, from CUDA events | `bench --suite kernels`, or `SPARKPLUG_KERNEL_TRACE=1` on any command (§4) |
| `--show-reasoning` | `run` | the reasoning, dimmed, before the answer | the text is printed as it is generated, reasoning included; a chat (`-i`) prints the reasoning to stderr, dimmed |

---

## 2. `sparkplug serve`

```
sparkplug serve <ARTIFACT.splug> [flags]
```

Loads the artifact and serves the HTTP contract of §6. A **step graph** is captured when its shape first runs
(`--precapture`).

| Flag | Default | Meaning |
|---|---|---|
| `<ARTIFACT.splug>` | required (`SPARKPLUG_MODEL`) | the artifact to serve |
| `--host ADDR` | `127.0.0.1` | bind address |
| `--port N` | `8000` | bind port (the baseline deployment uses 18001 `[STUDY]`) |
| `--served-model-name NAME…` | `nemochonk-nano` | names accepted in the `model` field and listed by `/v1/models`, one word each; repeatable (the baseline serves `spark` and `nemochonk-nano`) |
| `--api-key KEY` | none | if set, requests need `Authorization: Bearer KEY`; visible ASCII, not empty |
| `--max-context N` | `131072` | tokens per slot, N ≥ 64. Rounded down to a multiple of 64 within the model and storage limits. Private slots allow up to 524,288 tokens. With `--kv-pool`, up to 1,048,576 tokens or the size of the whole pool, whichever is smaller (§6.1) |
| `--mtp-k N` | `2` | default K, 0 ≤ N ≤ 7, and the most drafts of a step where `--k-policy` is `auto`; 0 is exact decode without the drafter. With greedy drafting the tokens are the same at every K. Above 2 every slot keeps a state ring of N + 2 entries of 28.4 MB instead of 4, and a program of B slots makes at most 32 ÷ B − 1 drafts for each. The MTP drafter is fastest at 2 ([M2_NOTES.md](M2_NOTES.md) §12) |
| `--max-concurrency N` | `8` | requests decoded at once, 1 ≤ N ≤ 16 ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md), revised); 1 = the B = 1 fast path only |
| `--step-batch N` | `16` | the most decoding slots one step program advances together, 1 ≤ N ≤ 16; 1 = a program per slot, one after the other. With greedy drafting the tokens are the same either way. Also on `run` and `bench` |
| `--k-policy auto\|fixed` | `auto`; `fixed` on `run` and `bench` | who picks how many drafts a step verifies: the engine, for each step program, by what a row brings and costs ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)), or nobody. A request that names its K (`x_mtp_k`) has that one. With greedy drafting the tokens are the same either way |
| `--step-costs FILE\|NAME=MS,…` | a GB10's | what the steps take on this machine, for `--k-policy auto`: a JSON file with a time for every step program, as `tools/step_sim --json` writes it, or a line through them, any of `pass`, `row`, `batch`, `entry`, `draft`, `draft-entry` ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)). Also `SPARKPLUG_STEP_COSTS`, and on `run` and `bench` |
| `--mtp-full-batch N` | `3` | with `--k-policy fixed`, and for requests that name their K: the most slots of a step program that makes so many drafts for each, 0 ≤ N ≤ 16; a larger one makes one draft a slot, which is faster (ADR-003). With greedy drafting the tokens are the same either way. Also on `run` and `bench` |
| `--drafter mtp\|hybrid` | `mtp` | who drafts: the model's MTP drafter, or `hybrid`, beside it the text that a request has seen: where that repeats itself, or goes as the request's `prediction` has it, the host drafts how it goes on ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.4). With greedy drafting the tokens are the same either way. Also `SPARKPLUG_DRAFTER`, and on `run` and `bench`. Its earlier name, `--host-drafter off\|hybrid`, still works |
| `--host-drafts N` | `7` with `--drafter hybrid`; with `mtp` as many as `--mtp-k`, but at least 2 | the most drafts of a window that the host writes, 1 ≤ N ≤ 7: the host drafter's, and the text a response format leaves no choice about. Beyond 2, every slot keeps a state ring of N + 2 entries of 28.4 MB instead of 4. Also on `run` and `bench` |
| `--draft-rule greedy\|residual` | `greedy` | how the MTP drafter's drafts are made and kept. `greedy`: the draft head's most likely token, kept where the model samples the same one; the tokens of a seed are those of K = 0 (invariant I8). `residual`: at a temperature above 0 the draft is sampled and kept by rejection sampling against the model's distribution, which keeps more drafts. **It preserves the distribution of the text, exactly the one of K = 0, and not its tokens: I8 does not hold.** The tokens of a seed are others than with `greedy`, and they depend on K, and so on the requests decoded beside it. At temperature 0 the tokens are the same either way. A request stays with `greedy` if it has a response format, a grammar or strict tools, logprobs, a logit bias, penalties, a temperature above 1, a `min_p` under 0.005 or more than 16 stop tokens; so does every request with `--drafter hybrid`, `--no-head-screen` or `--no-draft-screen` ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §5.3). Also `SPARKPLUG_DRAFT_RULE`, and on `run` and `bench` |
| `--draft-temp-scale F` | `0.8` | with `--draft-rule residual`: the drafter's temperature as a factor of the request's, 0 < F ≤ 4. The distribution of the text is the same for every factor. Also `SPARKPLUG_DRAFT_TEMP_SCALE`, and on `run` and `bench` |
| `--slots N` | `--max-concurrency` | slots in the prefix cache, including the ones active requests hold; active requests ≤ min(max-concurrency, slots) |
| `--kv-pool POSITIONS` | `0` (off) | the slots share one pool of KV memory for so many tokens, all conversations together, in place of memory for `--max-context` tokens each ([ADR-017](ADRs/ADR-017-shared-paged-kv-pool.md)); 256 to 2,147,483,648, rounded up to whole pages of 256 tokens, 5,940 B a token. What prompts have in common is held once, and a conversation stays in the pool when its slot goes to another one, until its pages are needed: those of the least recently used conversation go first, and those that a request asked to keep (`prompt_cache_retention`, §6.1) last. Admission reserves the pages for the prompt plus one token, then another 16 pages (4,096 positions), up to the capacity of one conversation. Until there is room the request waits and nobody passes it. If the pool later has no page for the next row, the answer ends with `finish_reason: "length"`. On `/v1/messages` this counts as a context limit if the answer still has budget. A prompt that the whole pool cannot hold gets 400 `context_length_exceeded`: the context is never longer than the pool. The tokens are the same either way. Not with `--on-demand-kv` or `--ssd-cache`, and not for an artifact whose kernels read no page table: each exits 2. Also `SPARKPLUG_KV_POOL` |
| `--checkpoint-budget SIZE` | `4GiB` | bytes for GDP checkpoints |
| `--ram-tier SIZE` | `0` (off) | RAM, taken at start-up, for what the slots lose ([ADR-006](ADRs/ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md)): a conversation pushed out of its slot goes on where it was. What conversations share is kept once. `1GiB` holds 180,608 tokens of KV rows, or fewer and GDP checkpoints; a size too small for one restore point exits 2. Also `SPARKPLUG_RAM_TIER`, and on `run` and `bench` |
| `--ssd-cache DIR` | none | continue the prefix cache on an SSD, in `DIR` ([ADR-008](ADRs/ADR-008-ssd-prefix-cache.md)): a conversation resumes after a restart. A directory that cannot be used exits 6. A drive without room does not: `serve` tries again every 30 s to save what found none. A dense model has no GDP state and does not use it, with a warning. Also `SPARKPLUG_SSD_CACHE`, and on `run` and `bench` |
| `--ssd-cache-budget SIZE` | `64GiB` | bytes the SSD prefix cache may occupy in `DIR`; a size too small for one restore point exits 2 |
| `--ssd-cache-write-rate SIZE` | `256MiB` | the most a running server saves there in a second, so that others can use the drive as well; 0 is no limit. A server that shuts down saves as fast as it can |
| `--memory-reserve SIZE` | `2GiB`, or 1/32 of the machine's memory if that is less | memory that stays free. A start that would not leave it exits 5. On the reference backend, whose slots take their memory when they are used, a request that would not leave it gets 429 `memory_full` instead |
| `--anchor-interval N` | `4096` | tokens between anchors; multiple of 64; 0 disables anchors |
| `--turn-keep N` | `8` | turn checkpoints kept per slot |
| `--fork-threshold F` | `0.5` | reuse a slot in place if the shared prefix is at least this fraction of it |
| `--fork-sub-agents` | off | a sub-agent of `/v1/messages` that begins with a whole conversation kept by a cache hint takes another idle slot, and leaves that conversation where it is (§6.14) |
| `--cache-retention-max SECS` | `3600` | the longest a request can have its state kept in preference to that of others after it has ended (§6.1, `prompt_cache_retention`); 0 ignores what requests say about it |
| `--kv-grow-ready-only` | off | with `--kv-pool`, wait until a stream can accept another step before growing its KV cache. A paused reader keeps its current pages and reservations. If it resumes during a step, it can run in the next round. Also `SPARKPLUG_KV_GROW_READY_ONLY` |
| `--queue-capacity N` | `8` | requests that may wait beside the active ones, N ≥ 1. A request gets 429 only when there is one for every slot and N more wait ([ARCHITECTURE.md](ARCHITECTURE.md) §7.3) |
| `--queue-timeout SECS` | `0` | how long a request may wait there before it gets 503 `queue_timeout`; 0 is as long as its client waits |
| `--max-prefill-rows N` | `8192` | rows per prefill pass, 1 ≤ N ≤ 8,192 (Spark A Track 2: +4.25 % at 8K prefill against 4,096) |
| `--interleaved-prefill-rows N` | `1024` | rows of prompt read between two tokens of a stream, 1 ≤ N ≤ 8,192, `--max-prefill-rows` at most: one pass of N rows, about 0.4 s at 1,024 against 2.3 s at 8,192 `[ESTIMATE]`, or a few short prompts that take no longer together ([ARCHITECTURE.md](ARCHITECTURE.md) §7.3). Fewer rows keep the streams smoother, more read the prompts that arrive under load sooner. A request that has the engine to itself is read in full passes either way |
| `--layered-prefill-rows N` | `0` | rows of a pass over prompts that is cut between the layers while streams decode, 0 (off) ≤ N ≤ 8,192, `--max-prefill-rows` at most. The streams have a step after each part, and there are as many parts as there would be passes of `--interleaved-prefill-rows`: they wait no longer at a time, and long prompts beside them are read in less time altogether. No effect up to `--interleaved-prefill-rows`, nor, with `--vision`, while a picture is encoded or waited for. The answers are the same ([ARCHITECTURE.md](ARCHITECTURE.md) §7.3) |
| `--residency auto\|hybrid\|registered\|pageable\|pinned\|device` | `auto` | residency tier ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.3, §7.6); `auto` is `device` on CUDA; on the reference backend any tier but `auto` exits 4 |
| `--profile auto\|moe\|dense` | `auto` | **runtime profile** ([ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md)): the execution path over the weights. `auto` follows the artifact's tensor table — `moe` if any block holds a router or routed experts, `dense` otherwise. `dense` on an artifact with routed experts exits 2; so does a changed router flag where the resolved profile is `dense`; `moe` on an artifact without routed experts runs with a warning (a control arm). Fixed for the life of the engine; not the kernel profiler (`--profile-kernels`) |
| `--backend auto\|reference\|cuda\|shadow` | `auto` | `auto`: CUDA for NemoChonk-Nano, the reference backend for the tiny fixtures, for a dense GQA artifact and for a Qwen4 MoE one (their kernels, K15 and K16, K17 and K18, have no CUDA build: `cuda` and `shadow` exit 4 on one). `shadow` runs every launch on CUDA and on the reference backend over the same memory and holds each output to its tolerance ([CUDA_KERNELS.md](CUDA_KERNELS.md) §6.1); slow, and with it `--residency` can only be `registered`, which `auto` is there. Also on `run` and `bench` |
| `--mlock auto\|on\|off` | `auto` | lock artifact pages |
| `--cpu-affinity off\|auto\|LIST` | `off` | which CPUs the threads run on ([OPS_DEPLOY.md](OPS_DEPLOY.md) §4). `off` leaves that to the system. `auto` takes the fast ones of a machine that has slower ones too, the best cluster of them for the engine thread and the others for all other threads: 15–19 and 5–9 on a GB10. A list such as `5-9,15-19` is for all threads alike; one that is none exits 2. What cannot be had is no error: the log says what came of it. Linux only. The tokens are the same either way. Also `SPARKPLUG_CPU_AFFINITY`, and on `run` and `bench` |
| `--verify-payload` | off | verify every payload checksum at start (slow; breaks the cold-start gate by design) |
| `--warmup` | off | run one decode step before reporting ready, so that the first request does not pay for what the device loads lazily; the systemd unit sets it |
| `--self-check auto\|off\|FILE` | `auto` | prompts with known answers. The engine is asked for them before the server is ready, at every `POST /selfcheck` (§6.13), at intervals, and at once when a request has ended with `numeric_fault` (§6.9); a wrong answer is logged with the name of its prompt and ends the server with exit code 9. `auto` takes the file beside the artifact that has its name and ends in `.selfcheck.json`, if there is one for this artifact, these router flags and this `--prefill-fp8`. A `FILE` that is not for them exits 2 |
| `--self-check-interval SECS` | `3600` | seconds between two self-checks of a running server; 0 leaves the ones at the start, on request and after a numeric fault |
| `--self-check-record` | off | do not serve: verify the checksums of all weights, ask the engine for the answers, write them to the file of `--self-check` and exit. For a machine whose answers are known to be right. A file that is there keeps its prompts and gets new answers |
| `--stall-timeout SECS` | `120`; `0` on the reference backend | an engine that has work and gets nowhere for this long hangs: the open requests get 500 `device_fault`, and the exit code is 9; 0 waits for ever |
| `--precapture default\|all\|none` | `default` | `default` and `all` capture the program of a step shape as a CUDA graph the first time the shape runs and replay it afterwards; `none` launches every step kernel by kernel ([ARCHITECTURE.md](ARCHITECTURE.md) §9.3). Also `SPARKPLUG_PRECAPTURE`, and on `run` and `bench` |
| `--router-min-k N` | `6` | adaptive pruning: routes always kept, N ≥ 1 |
| `--router-cum-mass F` | `0.90` | adaptive pruning: mass threshold, 0 < F ≤ 1; 1 keeps all routes |
| `--router-unpruned-blocks LIST` | `27` | blocks exempt from pruning (the baseline's effective setting `[STUDY §3.6]`) |
| `--no-router-pruning` | off | keep all 10 routes everywhere |
| `--head-audit N` | `128` | Set `0` to disable or `1` to audit every screened step. `SPARKPLUG_HEAD_AUDIT` sets the same interval. Re-score every N-th screened step with the full head and record disagreements; as built, a disagreeing step is also finished from the full head ([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §2.4) |
| `--no-head-screen` | off | always use the full INT4-g32 head, for the drafts too. `--no-draft-screen` does it for the drafts alone |
| `--no-draft-screen` | off | the drafter reads its whole head instead of its Q2 screen (lever L1); with greedy drafting the emitted tokens stay the same. Disabling the screen also disables residual sampling |
| `--no-dual-stream` | off | run a step's routed experts on the mixer's stream instead of a second one ([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §3); the tokens are the same either way |
| `--mtp-reuse-selection` | off | the MTP drafter's passes after the first attend to the positions its first pass selected and to the drafts since, instead of scoring the context again ([P1_P2_P3_PREP.md](P1_P2_P3_PREP.md) §4); the drafts may differ, the tokens do not |
| `--packed-scales` | off | pack the scales of MXFP4 experts in device memory at start-up (MXFP4-S2, [ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §4): 4% fewer bytes an expert, the same tokens; without effect unless the weights are in device memory |
| `--no-w2-columns` | off | recipe `mxfp4`: leave the second matrix (W2) of the experts by row, as the artifact has it. Without the flag it is stored by column in device memory at start-up, and a step leaves out the columns that a zero multiplies ([CUDA_KERNELS.md](CUDA_KERNELS.md) K08): the same tokens, sooner. Without effect in recipe `w25`, and unless the weights are in device memory |
| `--expert-ring` | off | a prefill pass keeps the hidden activations of a few chunks of the experts' routes at a time instead of all of them ([CUDA_KERNELS.md](CUDA_KERNELS.md) K07): 622 MiB less scratch memory, the same tokens; W25 experts on the CUDA backend |
| `--on-demand-kv` | off | the KV rows and indexer keys of a slot get their addresses at start-up and their memory when a request reaches them, in chunks of 2 MiB (CUDA virtual memory); a slot gives back what it does not keep for the prefix cache. The start then takes none of that memory: `doctor` and the memory plan in the log name what is reserved and what is taken, and a start may reserve more than the machine has. A request that finds no memory for its state gets 429 `memory_full` and ends alone, after idle slots have given up their cached prefixes. `/metrics` has what is reserved, what has memory now and the requests that found none (`kv_on_demand_reserved_bytes`, `kv_on_demand_mapped_bytes`, `kv_out_of_memory_total`). The tokens are the same either way; without effect unless the state is in device memory, and where the device has no such memory the state is allocated whole |
| `--prefill-fp8 CLASSES` | `off` | **Lossy.** A prefill pass multiplies the named classes of matrices on the FP8 tensor core, with its activations rounded to E4M3 ([CUDA_KERNELS.md](CUDA_KERNELS.md) K04, "The FP8 path"). That is faster and it is another result: a prompt's state is no longer the one the default path computes, so the tokens may differ from a run without the flag, and a row prefilled is not the row a decode step would compute ([ARCHITECTURE.md](ARCHITECTURE.md) §7.2). `all`, `copy-free` (the three classes stored as MXFP8) or a list with commas of `gdp.wqkv_gate`, `gdp.o_proj`, `mlp.w1`, `mlp.w2`, `dsa.qkv_proj`, `dsa.o_proj`, `moe.latent_up`, `moe.shared.w1`, `moe.shared.w2`. Decode steps and every other matrix keep their code. Measured with `all` on the production artifact: a cold prefill 12.9 % shorter at 5,960 and at 8,139 tokens, the likelihood of text unchanged within 0.001 nat a token, 18 of 22 greedy answers with other tokens ([P1_P2_P3_PREP.md](P1_P2_P3_PREP.md) §2.11); the answers have not been judged by the evaluation harness. No copy of any weight; scratch of K + 16 bytes a row of the longest pass, 101 MB for `all` at 8,192 rows. `SPARKPLUG_PREFILL_FP8` sets the same. CUDA backend; the reference backend computes the same rounding |
| `--vision` | off | take pictures in the messages of a request (§6.16): opens the image encoder of the artifact beside the model. An artifact without one is refused with exit code 3; `sparkplug convert` writes one that has it with `--vision` or `--vision-from` (§5). The memory plan counts the encoder as `vision`: 3.1 GiB of weights, 0.2 GiB of scratch memory for pictures of the default size, and what `--vision-cache-budget` and `--vision-request-budget` may take. Without the flag nothing of the encoder is loaded, and a request with a picture is refused |
| `--vision-max-pixels N` | `1073296` | with `--vision`: the most pixels of a picture that the encoder is given, 1,036 x 1,036 unless said otherwise, which are 1,369 image tokens. A larger picture is scaled down, its proportions kept. `2371600`, 1,540 x 1,540, is all the encoder can take. The scratch memory and the time of the largest picture grow with it |
| `--vision-cache-budget SIZE` | `256MiB` | with `--vision`: host memory for what the encoder has made of recent pictures, so that another question about one of them does not encode it again (§6.16). A picture takes 6,144 bytes for each of its image tokens, 8.0 MiB at the default size: the default holds 31 of these, or 14 of the largest that the encoder can take. The least recently used goes first. The memory plan counts all of it in `vision`; it is taken as pictures come. `0` keeps nothing |
| `--vision-cache-next-use` | off | with `--vision`, protect the cached rows needed before the next use of the picture just encoded and those other active cache readers still need (§6.16). Also set by `SPARKPLUG_VISION_CACHE_NEXT_USE` |
| `--vision-repetition-penalty` | off | with `--vision`, count marked `[IMG]` tokens when `repetition_penalty` is active. Can change the answer. Also set by `SPARKPLUG_VISION_REPETITION_PENALTY` or `vision_repetition_penalty` in the command’s TOML table |
| `--vision-max-new-pictures N` | `100` | with `--vision`: maximum distinct pictures missing from the row cache at engine admission, after prefix restore. The HTTP server also uses this limit for unseen image files. Later evictions and repeated encodings can increase the encoder's work (§6.16) |
| `--vision-request-budget SIZE` | `512MiB` | with `--vision`: host memory for the pictures of all requests together that wait or are being read (§6.16). The memory plan counts all of it in `vision`, and with it the pixels of the one picture that the encoder is given; it is taken as pictures come |
| `--openai-effort-aliases` | off | translate extra OpenAI effort values for NemoChonk (§6.1) |
| `--default-temperature F` | `1.0` | applied when a request omits the field (model card: temperature 1.0, top_p 1.0, min_p 0.005 `[CKPT: README]`); each default is a value a request could give (§6.1) |
| `--default-top-p F` | `1.0` | |
| `--default-min-p F` | `0.005` | |
| `--default-reasoning-effort none\|low\|high\|max` | `high` | the tokenizer's `model_settings_builder` default `[CKPT: tekken.json]` |
| `--effort-none ask\|hold` | `ask` | what `reasoning_effort: "none"` does, in Mistral's format (§6.4). `ask`: the prompt names no effort, and the model may reason all the same. `hold`: the prompt also closes an empty reasoning section, and no answer to it has reasoning. That is also for every request to `/v1/messages` without `thinking` (§6.14) and, with `--default-reasoning-effort none`, for whoever names no effort. Answers without reasoning are weaker |
| `--reasoning-field reasoning\|reasoning_content\|both` | `reasoning` | response field name for reasoning text |
| `--stream-granularity step\|token` | `step` | one SSE chunk per step, or one per token |
| `--max-body-bytes SIZE` | `32MiB` | request body limit, 1 KiB at least. The bodies on their way in share room for four of this size, beside the first 16 KiB of each: one that finds none waits unread until others have been read |
| `--parallel-encode` | off | let a lone large-body reader use one spare thread to tokenize text in Mistral's chat format. It takes only whole segments with at least 64 KiB and a third of the text on each side. Pictures, raw prompts and native chat formats stay serial. Token IDs are unchanged. Also `SPARKPLUG_PARALLEL_ENCODE` and `[serve].parallel_encode` |
| `--client-timeout SECS` | `30` | a client that takes nothing of what is there for it for this long, stops in the middle of its request for this long, or is out of reach for this long, has given up its request (§6.3); 0 waits for ever |
| `--shutdown-grace SECS` | `30` | drain deadline, also for what `--ssd-cache` has not written yet |
| `--no-telemetry` | off | stop recording telemetry (on by default, [ADR-007](ADRs/ADR-007-telemetry.md)); `/metrics` then reports `sparkplug_telemetry_enabled 0` |
| `--trace-out FILE.jsonl` | none | JSONL flight recorder: every span and per-request record, written off the engine thread |
| `--otlp-endpoint ADDR` | none | send a trace of each request to the OpenTelemetry collector at `HOST[:PORT]` or `http://HOST[:PORT][/BASE]`: OTLP over HTTP with JSON, port 4318, `POST /v1/traces`. No TLS: run a collector on the same machine and let that one use it. A collector that is slow or gone does not slow serving. Not with `--no-telemetry` |
| `--dashboard` | off | serve a live page at `/dashboard`, and the figures behind it (§6.15): speed, pauses and their causes, requests, memory. It answers only to this machine, whatever `--host` says; with `--api-key` the figures need the key. One thread more, and nothing new in a step. Without it the server has none of these routes. Also `SPARKPLUG_DASHBOARD` |
| `--dashboard-allow-other-machines` | off | with `--dashboard`: other machines may see the page too, as far as `--host` lets them reach the server, and whoever comes through a proxy on this one. The page goes over the network without encryption; without `--api-key`, `serve` warns that everybody sees it. Without `--dashboard` it exits 2. Also `SPARKPLUG_DASHBOARD_ALLOW_OTHER_MACHINES` |
| `--ordered-choice-roles` | off | send the role chunks of Chat in index order for streaming clients (§6.3) |
| `--no-tcp-nodelay` | off | keep Nagle's algorithm on accepted sockets (`TCP_NODELAY` is set by default) |
| `--instruction-updates` | off | accept system and developer messages after a completed reply or tool results (§6.4) |
| `--strict-requests` | off | reject unknown request fields instead of ignoring them |
| `--cache-grammars` | off | reuse compiled JSON response and strict tool grammars in host memory for trusted traffic (§6.5). Also `SPARKPLUG_CACHE_GRAMMARS` and `[serve].cache_grammars` |

The configuration is checked before the artifact is read. One that would come up and then answer every
request with an error (an empty API key, a default no request could ask for, a body limit no request fits)
is a usage error, exit code 2, and so is a trace file that is the artifact or another file `serve` reads. A port
or an address that cannot be bound and a trace file that cannot be written are I/O errors, exit code 6. The port
is taken at that point, but connections are refused until the server is ready.

Start-up prints one line per cold-start stage with its duration, the residency tier chosen and why, the
runtime profile (what it resolved to, what was requested, and the routed and dense-MLP block counts it
was resolved from), the memory plan, and finally `ready in <t> s`. Failure to meet a stage's needs maps
to exit codes 3, 4 or 5.

Example:

```
sparkplug serve /models/nemochonk-nano.splug --port 18001 --served-model-name spark nemochonk-nano
```

### 2.1 `sparkplug doctor`

```
sparkplug doctor [ARTIFACT.splug] [--json] [flags of serve]
sparkplug doctor --bundle FILE.tar.gz [--json]
```

Says what would stop `serve` with these flags on this machine, or slow it down, without starting it. It
loads no weights and needs no GPU.

| Check | Looks at |
|---|---|
| `driver` | the NVIDIA driver, its device nodes, and that CUDA starts |
| `artifact` | the header and tables, plus the payload with `--verify-payload`. For NemoChonk-Nano, `requested_mtp_k` and `max_mtp_k` show the request and the architecture's limit for these flags. A missing draft head warns when K is positive |
| `page_cache` | how much of the weights is cached. Only the owner of the file, whoever may write it, and root can see it |
| `huge_pages` | the transparent huge page mode, and how much of the cached weights sits in 2 MiB folios |
| `memlock` | `RLIMIT_MEMLOCK` against what `--mlock` has to lock |
| `memory` | the available memory against weights, slots, checkpoints, RAM tier, the buffers of the SSD cache and scratch, and what has to stay free. With `--on-demand-kv` it names what the start reserves and what it takes (of the slots' KV: nothing), holds only the latter against the machine, and warns of a start that reserves more than there is. With `--kv-pool` the slots are the pool, their page tables and their state rings, and a flag that does not go with it fails this check |
| `ssd_cache` | with `--ssd-cache` only: whether that directory can be used, and whether 16 GiB are free on its drive, below which nothing is saved. It does not see that another server has the cache open |
| `trace_out` | with `--trace-out` only: whether that file can be written, and is none that `serve` reads |
| `port` | `--host` and `--port` |
| `self_check` | whether there are known answers, and whether they are those of this artifact, these router flags and this `--prefill-fp8` |

With `--vision`, the artifact check also matches the encoder's picture token IDs against the tokenizer.
Use `convert --vision` with the original checkpoint, or `convert --base FILE --vision-from DIR -o NEW`
to add a matching encoder to a text artifact. The shadow backend cannot serve images.

A nonzero `--ram-tier` and an enabled `--ssd-cache-budget` each need room for a restore point.
The minimum depends on the artifact. On failure, `memory` or `ssd_cache` reports the minimum in
bytes (`data.minimum_bytes` in JSON). The server checks these limits before placing weights or
starting the SSD worker. Explicit payload verification can still read the weights first.

A check is `ok`, `warn`, `fail` or `skipped`; what cannot be known without the artifact is skipped when none
is named. A finding comes with one line of advice. The checks run in the order in which `serve` meets what they
look at, `trace_out` and `port` first. The exit code is that of the first one that fails, which
is the one `serve` would end with, and 0 when none does. `--json` prints one object: `ok`, `exit_code`,
`version`, `git_sha`, and `checks`, each with `check`, `status`, `detail`, `advice` and `data`.

**`--bundle FILE`** reads a diagnostic bundle instead, which a server with `--dashboard` writes at `/debug/bundle` (§6.15), on
any machine, and checks nothing of this one. It prints
the state of the server that the bundle is from, what was wrong with it, the worst first, and how long its last
steps took. The exit code is about the file: 0 if it can be read, whatever it says, 3 if it is damaged or no
bundle, 6 if it cannot be opened. `--json` prints one object: `bundle`, `state`, `uptime_s`, `active`, `queued`,
`serves`, `trace_s`, `steps`, one entry for each shape, and `findings`, each with `kind`, `severity`, `text` and
`advice`. The kinds are the rules by which a server watches itself, such as `engine_stuck` or `step_slow`, and these:

| `kind` | Says |
|---|---|
| `request_failed` | how many requests failed, and which were the last ones |
| `trace_gap` | the trace has no span for 1 to 10 s while a request was open. From 10 s on it is `engine_stuck` |
| `doctor_<check>` | what the doctor found on the machine of the server. `memory` and `port` are left out once it has started |
| `unreadable` | a file of the bundle is not what this `sparkplug` can read |

---

## 3. `sparkplug run`

```
sparkplug run <ARTIFACT.splug> [-p TEXT | --prompt-file FILE | (stdin)] [flags]
```

One-shot or interactive generation in the terminal, through the same engine and the same chat template
as the server. `--show-reasoning` is not built (§1.4).

| Flag | Default | Meaning |
|---|---|---|
| `-p`, `--prompt TEXT` | stdin if absent | the user message |
| `--prompt-file FILE` | | read the user message from a file |
| `--image FILE` | none | with `--vision`: a PNG or JPEG file that the message is about, in front of its text; may be given more than once. The limits of a file are those of §6.16. Not with `--raw` or `-i` |
| `--system TEXT` | none | system prompt |
| `--raw` | off | no chat template: the token a text starts with (`<s>`; `<\|begin_of_text\|>` for Muse-Glimmer, `<\|endoftext\|>` for Qwen4), then the tokenised text |
| `-i`, `--interactive` | off | multi-turn chat; each turn reuses the slot through the prefix cache (below). Not with `--raw` or `--json` |
| `--max-tokens N` | `512`; with `-i` what the context leaves | the most tokens of an answer, N ≥ 1 |
| `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--seed` | server defaults; seed random | sampling: a finite temperature, 0 or more, 0 < top-p ≤ 1, 0 ≤ min-p ≤ 1 |
| `--mtp-k N` | `2` | as on `serve`, 0 ≤ N ≤ 7 |
| `--reasoning-effort none\|low\|high\|max` | `high` | `none` leaves the effort out of the prompt, and the model may reason all the same (§6.4) |
| `--json` | off | print one JSON object: `text`, `token_ids`, `finish_reason`, `usage`, `timings` (`ttft_s`, `total_s`, `mode`, `mean_a`, `runtime_profile`, `cache`, `itl_us`), and `reasoning` and `tool_calls`, which are always `null` and empty: `text` has all that was generated |
| `--stats` | off | print the runtime profile, the mode tag, TTFT, decode tok/s, `mean_a`, ITL p50/p99, prompt, cached and generated tokens and the finish reason to stderr |
| `--trace-out FILE.jsonl` | none | JSONL flight recorder, as `serve` |
| `--backend`, `--precapture`, `--step-batch`, `--mtp-full-batch`, `--k-policy` (`fixed`), `--step-costs`, `--drafter`, `--host-drafts`, `--draft-rule`, `--draft-temp-scale`, `--head-audit`, `--no-draft-screen`, `--no-dual-stream`, `--mtp-reuse-selection`, `--packed-scales`, `--no-w2-columns`, `--expert-ring`, `--on-demand-kv`, `--prefill-fp8`, `--vision`, `--vision-max-pixels`, `--vision-cache-budget`, `--vision-cache-next-use`, `--vision-max-new-pictures`, `--vision-repetition-penalty`, `--vision-request-budget` | as `serve` | |
| `--no-telemetry` | off | as `serve` |
| `--max-context`, `--residency`, `--mlock`, `--cpu-affinity`, `--ram-tier`, `--ssd-cache`, `--ssd-cache-budget`, `--no-head-screen`, `--profile`, router flags | as `serve` | |

Output text goes to stdout as it is generated, reasoning included. Exit code 0 on a normal stop or length stop.

**The chat (`-i`).** Every line of stdin is a message; `-p` or `--prompt-file` gives the first one. `"""` opens
and closes a message of several lines. `/reset` begins a new conversation, `/help` lists the commands, `/exit`
or the end of the input leaves. The answers go to stdout. The reasoning goes to stderr (dimmed, by `--color`),
as do hints and the `--stats` line of each answer. The conversation is kept as token ids, reasoning included,
so the prefix cache resumes it at most 63 tokens before its end. Answer n (from 0) draws with `--seed` + n.
At a terminal Ctrl-C stops the answer, and what there is of it stays in the conversation; a second one at the
prompt leaves. With messages from a file or a pipe Ctrl-C ends the program. When the context is full, a chat at
a terminal says so and goes on; one that reads a file or a pipe ends with exit 2.

```
sparkplug run nemochonk-nano.splug -p "Explain the bandwidth roofline in two sentences." --stats
```

---

## 4. `sparkplug bench`

```
sparkplug bench <ARTIFACT.splug> --suite NAME [flags]
sparkplug bench --url http://HOST:PORT [--model NAME] --suite NAME [flags]
```

Measures the gates of [SPEC.md](SPEC.md) §10. With `--url` it drives any OpenAI-compatible server through
HTTP with the *same* protocol, which is how the baseline is measured for a like-for-like comparison.

| Flag | Default | Meaning |
|---|---|---|
| `--suite decode\|prefill\|cold-start\|kernels\|parity\|residency\|soak\|smoothness\|exactness\|all` | required | |
| `--url URL`, `--model NAME`, `--api-key KEY` | | measure an external server (suites `decode`, `prefill`, `soak`, `smoothness`); without `--model` the first model it lists |
| `--prompt-file FILE` | a fixed text of 38 tokens | the benchmark prompt (the study's prompt is 5,633 tokens `[STUDY §4.3]`) |
| `--warm-passes N` (alias `--passes`) | `5` | warm passes after the cold one; also the timed starts of `cold-start` and the runs of each `prefill` probe, one at least |
| `--prompt TEXT` | | inline benchmark prompt instead of `--prompt-file` |
| `--seeds LIST` | `42,43,44,45,46` | one seed per warm pass, in turn; the cold pass has the first. The first is also the seed of the requests of `smoothness` |
| `--max-tokens N` | `256` | N ≥ 1 |
| `--temperature F` | `0` | a finite number, 0 or more; also run with `0.6` when `--suite all` |
| `--mtp-k N` | `2` | as on `serve`, 0 ≤ N ≤ 7 |
| `--profile auto\|moe\|dense` | `auto` | runtime profile, as `serve`: of the engine a local run opens, and of the `serve` that `cold-start` spawns. With `--url` the flag has no effect and the report names the profile the server's `/v1/models` gives, if any |
| `--k LIST` | none | K as an axis of `decode`, any of `0`, `1`, `2` and `auto`: it then runs once for each K of the list, as sections `decode-k0`, `decode-k2` and so on; `auto` is the engine's own choice, refused where it makes none. One of them carries the gate: `auto`, else 2, else 0. Also `SPARKPLUG_BENCH_K` |
| `--prefill-tokens LIST` | `5960,8139` | cold prefill probe lengths, the baseline's probes `[STUDY]` |
| `--duration SECS` | `1800` | soak length, 1 to 4,294,967,295 |
| `--max-concurrency N` | `8` | requests decoded at once in the soak and in the servers `cold-start` spawns; with `--url`, the client streams of the soak |
| `--streams LIST` | `1,4,8` | `smoothness`: how many streams write while other requests come, one stage for each; 1 to 64 |
| `--checkpoint-budget SIZE` | `4GiB` | checkpoint budget of the soak's engine and of the servers `cold-start` spawns |
| `--no-cold-disk` | off | `cold-start`: leave out the start after `posix_fadvise(DONTNEED)`, which evicts the artifact for everyone |
| `--serve-arg ARG` | none | `cold-start`: one more argument for the spawned `serve`; repeatable (`--serve-arg=--warmup`) |
| `--ref-dir DIR` | | reference logits for `parity`: owed (below), and exit 1 with it |
| `--report FILE.json` | none | machine-readable results |
| `--report-md FILE.md` | none | the same results as Markdown |
| `--trace-out FILE.jsonl` | none | JSONL flight record, as `serve`, of one engine of this process: with `--k` or `all` the first one. None with `--url`, `cold-start` and `residency` |
| `--compare FILE.json` | none | print deltas against a saved report |
| `--exactness-digests VERIFIED_PAYLOAD_BLAKE3` | off | local `exactness` or `all` at 256 tokens, public built-in exactness prompts only. The argument attests to an independently verified payload |
| `--gate` | off | exit 0 only when at least one gate was judged and all of them passed; 8 also when one was not established (the run left the gate's protocol, or no gate applies to it: those with a speed or a time in them are judged in recipe `w25-int4-mxfp8` only, G-X1 and G-S1 in the default `mxfp4` too, [SPEC.md](SPEC.md) §10); 4 when the backend cannot be judged (the reference backend). A gate that was judged and **failed** is exit 8 in every suite, without this flag too: a run that prints FAIL does not end with 0 |
| `--backend`, `--max-context`, `--residency`, `--mlock`, `--cpu-affinity`, `--ram-tier`, `--ssd-cache`, `--ssd-cache-budget`, `--vision`, `--vision-max-pixels`, `--vision-cache-budget`, `--vision-cache-next-use`, `--vision-max-new-pictures`, `--vision-repetition-penalty`, `--vision-request-budget`, `--precapture`, `--step-batch`, `--mtp-full-batch`, `--k-policy` (`fixed`), `--step-costs`, `--drafter`, `--host-drafts`, `--draft-rule`, `--draft-temp-scale`, `--head-audit`, `--no-head-screen`, `--no-draft-screen`, `--no-dual-stream`, `--mtp-reuse-selection`, `--packed-scales`, `--no-w2-columns`, `--expert-ring`, `--on-demand-kv`, `--prefill-fp8`, `--no-telemetry`, router flags | as `serve` | |

| Suite | Protocol | Reports |
|---|---|---|
| `decode` | one cold pass, then N warm passes of the prompt at c1, `max_tokens` 256, seeds as given — the study's protocol `[STUDY §5, common protocol]` | per pass and warm mean: tok/s **including TTFT** (tokens ÷ wall time, as the baseline's harness computes it `[STUDY §1.7]`), decode-only tok/s, TTFT, engine ITL p50/p95/p99, client-side event gap p50/p95/p99/max, `mean_a`, acceptance by position, mean active k (routes ÷ routed rows of the whole suite, the cold pass included; `null` with `--no-telemetry` and for a server whose `/metrics` lacks the two totals of §6.8), cached tokens, and the **mode tag** |
| `prefill` | for each probe length: a never-seen prompt of exactly that many tokens, `max_tokens` 1 | TTFT, tok/s = prompt tokens ÷ TTFT |
| `cold-start` | (local only) spawns `sparkplug serve` once to fill the page cache, then `--warm-passes` times (5) with the artifact in it, measures `exec` → first 200 from `/healthz`; then once after `posix_fadvise(DONTNEED)` on the artifact for the cold-disk figure | per-stage timings, min/median/max |
| `kernels` | (local only) each kernel family in isolation on real tensors | bytes, wall time, effective bandwidth per family and per tensor |
| `parity` | (local only) kernel parity against the reference backend; model parity against `--ref-dir` | the metrics and verdicts of [CUDA_KERNELS.md](CUDA_KERNELS.md) §6 |
| `residency` | (local only) loads the artifact in every residency tier and streams the whole payload once per pass | per tier: map, populate, register, allocate and copy times, 2 MiB-mapped bytes, first-pass and best bandwidth, checksum; gate G-C0 |
| `exactness` | (local only) 32 prompts, each at K = `--mtp-k` and at K = 0 on one engine, at temperature 0, with the LM head in full and the draft head on its screen, whatever `--no-head-screen` says | per prompt: the first token that differs, tok/s at both K, `mean_a`; which heads were screened; gate G-X1 |
| `soak` | continuous mixed traffic for `--duration` (short and long prompts, tools, stop strings, cancellations) | errors, state-invariant violations, memory growth, tok/s drift |
| `smoothness` | (`--url` only) 1, 4 and 8 streams write while other requests come one after the other: never-seen prompts of four lengths, a conversation that grows, and a prompt whose beginning changes (below) | pauses between two pieces of text p50/p95/p99/max, the time lost by cause, fairness, TTFT by cache outcome, cached tokens, why the others were read; no gate |

**Cross-build exactness diagnostic.** Verify the artifact separately with `sparkplug convert --verify` and take
its 64 lowercase hex digit `header.payload_blake3` from `sparkplug convert --inspect --json`. Pass that value
as `--exactness-digests` for both runs. The benchmark checks the value against the header of the artifact it
loaded and records its UUID and index digest. The verification applies to the same immutable artifact used
by both builds. Keep the hardware, toolchain and settings fixed and use pinned source revisions. The report
checks recorded host resources and settings, not the physical device identity, driver, clean checkout, or toolchain.

The JSON section has `exactness_digests.schema = 1` and two full BLAKE3 digests per prompt,
`input_ids_blake3` and `greedy_ids_blake3`. Each digest covers
the bytes `sparkplug.exactness.token-ids.v1` followed by a zero byte, a one-byte role (0 for rendered input,
1 for K = 0 output), a little-endian u64 token count and the ordered little-endian u32 token IDs. Digests
are recorded after both generation timers stop. Only the public built-in exactness prompts get these
fields, including in `all` when the other suites use a custom prompt.

`--compare` reads standalone and nested exactness sections. The diagnostic requires complete G-X1 passes at
fixed K = 2, matching artifact and recorded execution settings, and valid rows for all 32 prompt indices.
It lists changed rendered inputs first and changes in greedy output among prompts with matching inputs.
An unmatched or older report gives an unknown result. A digest difference identifies the prompt. Locating
the differing token requires the original IDs. G-X1 continues to compare the two arms directly.

**As built.** Every suite exists. `kernels`, `parity` and `residency` need a build with `--features cuda`
and exit 4 without it. `all` runs `decode` (at `--temperature`, then at 0.6), `prefill`, `cold-start`
and `exactness` (neither with `--url`) and `soak`; the other suites, `smoothness` among them, are run on their own. `kernels` profiles a real
generation with one sync per launch rather than each family in isolation: time, launches and weight
bytes per family for prefill and decode, and per weight matrix for decode. `parity` is the kernel half
only (the shadow backend on a short greedy generation); `--ref-dir` model parity is owed. `decode` judges, at
K = 2 or the K the engine chooses, G-D1 (temperature 0) or G-D2 (temperature 0.6), on the baseline's prompt
(`--prompt-file crates/sparkplug-cli/src/bench/baseline_c1.txt`). Of G-D0 (K = 0, temperature 0, the built-in
prompt) it measures the rate alone, and can fail that gate but not pass it: `kernels --gate` measures the
bandwidths too and judges it whole. Setting `SPARKPLUG_KERNEL_TRACE=1` on any command makes the CUDA shim sync
after every kernel launch and print time per kernel at exit (a debugging aid; it slows the run).

**`smoothness`.** For each number of `--streams` that many clients write without a break, each on a short prompt of its own,
and beside them 18 *visitors* send one request after the other, in an order that the seed decides: 8 `new` prompts (256,
1,024, 4,096 and 8,192 words, each twice), the 6 turns of a conversation (`turn`: 512 words, then 64 at every turn), and 4
`edited` prompts, of which the first 128 words and the last 1,024 are always the same and the 8 between them never. The
next visitor comes when the one before has its answer of 32 tokens and the streams have written 32 more pieces of text each, on
average. So the same seed sends the same requests in the same order however fast the server is; only how much the
streams write meanwhile depends on it. On a server with a context of less than 65,536 tokens all texts are shorter in
proportion, and the report says so. A visitor needs a place beside the streams: a server that decodes 8 requests at once
is refused for `--streams 8` (exit 2), and needs `--max-concurrency 9`.

What is reported of each stage, from the moment all streams write to the last visitor:

- *Pauses*, as the client sees them: the time between two pieces of text of one of the streams, over all of them. The
  time to a first token is none.
- *Time lost by cause*: `stream_pause_lost_seconds_total` by its causes (§6.8), and as a share of the time that the streams
  wrote, which is the sum of `stream_gap_seconds`. The answers to visitors are streams too, and count with their 32 tokens.
- *Fairness*: the mean of `stream_fairness_ratio`, the tokens of the slowest stream ÷ those of the median one over ten seconds; none
  for one stream, and none in a stage that is shorter. `pieces_least_of_median` is the same of the pieces that the client
  counted over the whole stage, which any server has.
- *TTFT by cache outcome* and the *cached-token ratio* of the visitors: `miss` if nothing was cached, `repeat` if all but the
  last token was, else `continuation`.
- *Why tokens were read*: `prefix_cache_read_tokens_total` and `prefix_cache_losses_total` by reason. The server counts a
  request when it ends, and the prompts of the streams count too.

What the server has to say comes from its `/metrics` before and after a stage, and the suite reads the page every two seconds so
that no step is forgotten in between. A server without these series gets a report without them. The prompts of a run stay in
the cache of the server: for a second run with the same seed start it again, or the report says how many of the new prompts it
knew. No limit is set on any figure: `--compare` holds a run against a saved report.

```
sparkplug serve MODEL.splug --port 8000 --max-concurrency 9
sparkplug bench --url http://127.0.0.1:8000 --suite smoothness --report before.json --report-md before.md
# the other build or setting, started anew
sparkplug bench --url http://127.0.0.1:8000 --suite smoothness --report after.json --compare before.json
```

The headers of `decode`, `prefill` and `soak`, and every report but those of `kernels`, `parity` and
`residency`, carry the **mode tag** — `lossless_k0` (K = 0, exact head, default router), `speculative` (MTP
K > 0, distribution-preserving) or `lossy` (a router or head setting more aggressive than the defaults) — so a
number measured under a lossy setting is never compared with a lossless one by accident
([ADR-007](ADRs/ADR-007-telemetry.md)). Several modes in one report are `mixed`, a server that names none is
`external`, and `cold-start`, which generates nothing, is `none`. They carry the **runtime profile** beside
it — in the header, in the report (`runtime_profile` and `runtime_profile_requested`, also under
`target`; what the command asked for under `config.engine.profile`), in every decode pass, and as a
difference in `--compare` when two reports disagree — so a `moe` number is never read as a `dense` one
([ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md)). Requests of `decode` and `prefill` use `ignore_eos` so every
pass emits exactly `--max-tokens` tokens; of the servers behind `--url` only sparkplug's are asked for it. On the reference backend `decode`'s gate line reads `not judged`
because the CPU oracle's speed is not a sparkplug number.

```
sparkplug bench · suite decode · backend reference (CPU FP32) · profile moe · mode lossless_k0 · k 0 · concurrency 1 · …
pass  kind  mode  seed  ttft_ms  tok_s  decode_tok_s  itl_p50/p95/p99_ms  gap_p50/p95/p99/max_ms  mean_a  host_steps  cached  tokens
```

Everything `bench` prints is also in the JSON report, with the artifact UUID, the git sha, the residency
tier and the full configuration, so that two reports are comparable or visibly not. It also has the load
averages of this machine before and after the run (`host_load`), and with `--url` the commit that the server
names (`target.git_sha`). `tools/prod_bench/ledger.py` turns a report into a row of
[PERF_LEDGER.md](PERF_LEDGER.md), and needs both. `kernels`, `parity` and `residency` write smaller reports of
their own, without the UUID and the configuration; of these only that of `kernels` has the git sha and
`host_load`. That of `cold-start` has no UUID.

**Over HTTP** a client sees events and not tokens, and what a figure means follows from that:

- TTFT is the time to the first token. The first token of a model that reasons is a mark without text; a sparkplug server
  sends the role with the first token whether it has text or not, and that is what is timed, as in process. Of another
  server it is the first event with text. If none comes, as with one token to a prompt, TTFT is the time to the end of the
  answer, and a note says so.
- Decode-only tok/s is the tokens of `usage` after the first ÷ the time after TTFT. Behind a server that is not sparkplug's
  the tokens before the first text are in the count and their time is not, so the rate of a model that reasons is a
  little too high there. Without `usage` tokens are counted as events, a lower bound; a note says that too.
- The first pass is `cold` only if the server restored less than 64 tokens of its prompt. Else it is `first`, and the
  report has no `cold.*` metrics. A server that does not report `cached_tokens` is taken at its word that there were none.
- `mean_accepted_tokens`, like mean active k, is of the decode steps between two reads of `/metrics`: those of these passes
  if nobody else asks the server.
- p95 and p99 are nearest-rank values: of fewer than 100 gaps, p99 is the largest one.

**What the soak compares.** Every answer is held against all the earlier ones to the same messages, temperature and seed.
Over HTTP its reasoning and its content are two texts. With the same `max_tokens`, or once the model was done, both have
to be equal to the last character, and `finish_reason` too. An answer that was cut at a lower `max_tokens`, or that the
client left, has to be the beginning of the longer one: cut within the reasoning it has no content, and says nothing
about where the reasoning ends. A half-sent character (U+FFFD) at such a cut is no difference. The report has
`answers_compared` and `answers_differing`. `finish_reason` `length` below `max_tokens` is a violation as well. The stop
scenario cuts its string from the content of an answer of 24 tokens; a note says how often a model that reasons had none. The
tokens of a request that the client left are counted as its events. A refused request is tried again, and is one request.

One difference is none: what the prefix cache had of a prompt may decide between two tokens that the model holds for as
good as equally likely, because a row that a decode step computed is not to the bit the row of a prefill (invariant I8,
[ARCHITECTURE.md](ARCHITECTURE.md) §7.2). So where two answers at temperature 0 differ and one of the prompts was cached
in part, a sparkplug server is asked once more, with `x_cache: "bypass"` and `logprobs`. Both have to be that answer, or go
another way at a token within 0.25 of the likeliest in log-probability. They are counted as `answers_undecided`. Everything
else is a violation: any difference between two answers without the cache, and one at a token that was less likely.

Reports over HTTP from before this (without `figures`) mean something else by TTFT and decode-only tok/s of a model that
reasons, by a cold pass, by `mean_accepted_tokens` and by a soak's violations. `--compare` lists that as a difference.

**Files and failures.** What is wrong with a file of the command is said before the first suite: a report of
`--compare` that cannot be read (exit 6) or is none (2), a `--report`, `--report-md` or `--trace-out` that cannot
be written (6), and one that would overwrite another file of the command (2). Only `--report` may name the file
of `--compare`. `--report-md` and `--compare` do not go with `kernels`, `parity` and `residency` (2), whose own
report is JSON. When a suite fails, the reports keep the suites before it and say under `incomplete` with what
`exit_code` the run ended, and `why`. A run that measured nothing writes no report, and one that ended early does
not replace the one it was compared with. The exit code is that of the suite that failed, else that of the
gates (8 where one failed; with `--gate` also as above), else 6 for a file that could not be written. A failed gate
costs no report: both files are written before the command ends with 8.

**Memory.** A local run opens an engine of its own, all in one process, for each suite but `cold-start` and
`residency`, and for each K of `--k`. Before each of them `bench` holds what the engine will take, by the memory plan
that `serve` starts by, against the memory that is available at that moment, and nothing of it is taken before that.
A twentieth of the machine's memory has to stay free beside it, whatever the engines before it gave back;
`--memory-reserve` is a flag of `serve` and has no part in it. On the reference backend, whose memory comes with
use, only that twentieth has to be available, and the plan without the weights has to fit into the machine. An
engine that does not fit ends the run with exit code 5, as a suite that fails does: the reports keep what was
measured and say so under `incomplete`, and the line that puts the K of an axis side by side is still printed for
those that ran. The message says what is needed and what is available; after the first engine of a run also what
was available before it, and for an axis the `--suite decode --temperature T --k LIST` that measures the rest of
it in a process of its own. If no engine was let in, nothing was measured and no report is written. Where
`/proc/meminfo` cannot be read, every engine is let in. `--url` opens no engine, and the servers that `cold-start`
spawns check their own start as `serve` does.

---

## 5. `sparkplug convert`

```
sparkplug convert --from-safetensors DIR [--drafter DIR] [--w25 FILE] [--shortlist FILE.json | --shortlist-first N] [--recipe NAME] -o OUT.splug [flags]
sparkplug convert --base BASE.splug --eagle3 DRAFTER.safetensors -o OUT.splug [--eagle3-fc F] [--eagle3-taps L0,L1,LAST] [flags]
sparkplug convert --base BASE.splug --vision-from DIR -o OUT.splug [flags]
sparkplug convert --verify  FILE.splug
sparkplug convert --inspect FILE.splug [--json]
```

Specified in [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §8. CPU only. The output is written under a temporary
name beside `OUT.splug` and renamed once it has verified: a conversion that fails changes nothing.

| Flag | Default | Meaning |
|---|---|---|
| `--from-safetensors DIR` | required | checkpoint directory (`params.json`, `tekken.json`, `consolidated-*.safetensors`; for a dense GQA model also Hugging Face's `config.json`, `tekken.json`, `model-*.safetensors`, [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §4.4; for Muse-Glimmer the INT4 release, whose tokenizer is its `tokenizer.json`, §4.5; for Qwen4 MoE a quantized release, Qwen's FP8 or NVIDIA's NVFP4, whose tokenizer is `tokenizer-compat/tokenizer.json`, §4.6) |
| `--drafter DIR` | none | checkpoint directory of Muse-Glimmer's DFlash-2 drafter, which then is a part of the artifact; with `--verify` and `--from-safetensors`, what the artifact's drafter is compared with ([MUSE_W7.md](MUSE_W7.md)) |
| `--w25 FILE` | none | CHW25V01 file with the routed experts at 2.25 bits per weight. `--recipe auto` then picks `w25-int4-mxfp8`, which needs it; with `--recipe mxfp4` it is refused |
| `--shortlist FILE.json` | none | a JSON array of strictly increasing token IDs in the vocabulary. For a hybrid the length must be a positive multiple of 256. Without a file or generated list a hybrid supports only K = 0, and Qwen4's draft layer drafts from the whole vocabulary |
| `--shortlist-first N` | off | generate IDs 0 through N−1 in the checkpoint's tokenizer order, including special tokens. Requires a hybrid with a draft layer. N must be a positive multiple of 256 within the vocabulary. Cannot be combined with a list file or `--shortlist-rows` |
| `--vision` | off | also write the image encoder of the checkpoint, for `serve --vision`: 3.3 GB behind everything else in the file ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §4.7). Without it the artifact is byte for byte what it was before there was the option |
| `--recipe auto\|mxfp4\|w25-int4-mxfp8\|int4\|packed-int4\|fp8\|nvfp4\|int4-fp8` | `auto` | `auto`: `int4` for a checkpoint without routed experts (dense GQA), `packed-int4` for Muse-Glimmer's INT4 release, the release's own type for Qwen4 MoE (`fp8` or `nvfp4`), and for the hybrid `mxfp4`, with the checkpoint's own routed experts at 4 bits ([ADR-018](ADRs/ADR-018-mxfp4-experts-by-default.md)), or `w25-int4-mxfp8` where `--w25` names a file with others; a name wins over all of that. A line on stderr says which recipe it is and why. A recipe of another model is refused, and Qwen4's `int4-fp8` is converted but not run ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §4.6) |
| `-o`, `--output FILE.splug` | required | must end in `.splug` |
| `--threads N` | all cores | worker pool size |
| `--dry-run` | off | print the layout plan and byte budget; write nothing |
| `--shortlist-rows N` | 44,800 for NemoChonk-Nano | with `--dry-run` only, budget for N rows without selecting any IDs |
| `--reproducible` | off | deterministic `uuid` and zero timestamp |
| `--no-verify` | off | skip the verification pass; refused together with `--force` when the output exists |
| `--no-q2-screen` | off | omit the Q2 screen (the engine then always uses the full head) |
| `--force` | off | replace an existing output, once the new artifact has verified under a temporary name: on any failure the old one stays ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §8.2) |
| `--verify FILE.splug` | | verify an existing artifact (every tensor its parameters call for, all checksums, padding, finite values, the tokenizer and its table, sampled dequantisation where sources are given); exit 0 or 8, or 6 if a file cannot be read |
| `--inspect FILE.splug` | | print header, sections, tensors, provenance |
| `--json` | off | JSON output for `--inspect`, `--dry-run` and `--eagle3` |

For NemoChonk-Nano, a dry run without a list still shows the reference budget. In JSON, `file_bytes`,
`shortlist_rows` and the tensor table describe that budget. When `shortlist_assumed` is true the rows are
hypothetical. Use `actual_file_bytes`, `actual_shortlist_rows` and `mtp_drafting` to see what the conversion
would write with the supplied inputs. Without a list, `convert` warns on stderr before writing. The artifact
keeps the draft layer but lacks the draft head, so serving uses MTP K = 0 even if you request a higher K.

```
sparkplug convert --from-safetensors ./checkpoint \
    --shortlist-first 44800 -o nemochonk-nano.splug          # mxfp4, 54 GB
sparkplug convert --from-safetensors ./checkpoint \
    --w25 ./moe_wht64_ldlq_225.bin --shortlist-first 44800 \
    -o nemochonk-nano-w25.splug                                                # w25-int4-mxfp8, 32 GB
sparkplug convert --from-safetensors ~/hf/Muse-Glimmer-1.5-30B-INT4 \
    --drafter ~/hf/Muse-Glimmer-1.5-30B-INT4-assistant -o muse-glimmer.splug
```

**Grafting an EAGLE-3 drafter** ([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §2.6,
§8.7). `--eagle3` takes a SafeTensors file of an MTP block under the Hugging Face names, for example
`andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap`'s `eagle3_v7_stock_wild_full3600.safetensors`, with
(3-tap) or without (plain) `mtp_fc_3tap.weight`. The output is `--base` with that MTP block: every
other section is copied byte for byte and keeps its digest. A 3-tap drafter adds `mtp.eagle3.fc_3tap`
and `mtp.eagle3.taps`, and the provenance records the file's SHA-256 and training metadata. It takes
`-o`, `--threads`, `--dry-run`, `--reproducible`, `--no-verify`, `--force` and `--json`, and conflicts
with the conversion's source flags.

| Flag | Default | Meaning |
|---|---|---|
| `--base FILE.splug` | required with `--eagle3` | the artifact whose trunk, head, embedding and experts the output keeps |
| `--eagle3 FILE.safetensors` | | the drafter |
| `--eagle3-fc int4\|mxfp8\|bf16` | `int4` | storage of `mtp_fc_3tap` (3-tap drafters only) |
| `--eagle3-taps L0,L1,LAST` | `2,20,39` on a 40-block NemoChonk-Nano base, else required | the trunk layers the 3-tap drafter reads (3-tap drafters only) |
| `--drop-base-cache` | off | drop the base's cached pages once copied; leave it off while a server maps the base |

Exit codes: 2 for options that cannot work (including a 3-tap drafter without taps, and taps or
`--eagle3-fc` given for a plain drafter); 3 for a damaged base; 6 for I/O, including an existing output
without `--force` or with `--no-verify`; 7 for a drafter whose names, shapes or scales do not fit the
base, or with a value that is not finite; 8 for a file that fails its verification, which leaves the
output as it was. Verify a grafted artifact without `--from-safetensors`: its MTP tensors
are no longer the checkpoint's.

```
sparkplug convert --base nemochonk-nano.splug \
    --eagle3 ~/.cache/sparkplug-eagle3-3tap/5d434e0318b4f472a320b29fa1c497232aeb57e4/eagle3_v7_stock_wild_full3600.safetensors \
    -o nemochonk-nano-eagle3.splug --reproducible
```

**Adding the image encoder.** `--vision-from DIR` takes the checkpoint directory of the model, or one with nothing but its
`params.json` and the shards of the encoder. The output is `--base` with the encoder behind it: every section of the
base is copied byte for byte and keeps its digest. It takes `-o`, `--threads`, `--reproducible`,
`--no-verify` and `--force`, and conflicts with the conversion's source flags. The exit codes are those of a conversion.

```
sparkplug convert --base nemochonk-nano.splug --vision-from ~/hf/nemochonk-nano -o nemochonk-nano-vision.splug
```

### 5.1 `sparkplug export-taps`

```
sparkplug export-taps --model FILE.splug --input FILE.jsonl --output DIR [flags]
```

Writes what a 3-tap EAGLE-3 drafter is trained on ([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md)
§2.1, §8.4): for every token of the input the hidden state after three layers of the trunk, and what the model
predicts next. The files are SPK3TAPS shards, which `sparkplug_eagle3::TapShardReader` reads.

The engine itself reads the sequences, each as a request of its own that starts at its first token and takes
nothing from the prefix cache. The taps are the three vectors that the engine's own 3-tap drafter reads: what the
mixers of the blocks behind the first two layers read, and the final readout. The predictions are those of the full
head on that readout. So a shard has the bits of an engine that was started with the same flags, on the reference
backend and on a device alike, and the artifact needs no drafter.

On a GB10 the capture of NemoChonk-Nano gives the same bits from one run to the next and with `--no-dual-stream`,
and every launch of three short sequences is within the tolerances of `--backend shadow`. A row takes 18,820 bytes
with the 64 predictions of the default, 17.5 GiB for a million tokens, and sequences of thousands of tokens are
written at about 1,100 tokens a second. All rows of a sequence but its last are rows of a prefill pass. A decode step
makes the same row with other kernels, so what the drafter of a running engine reads differs from a shard by about
3 % at layers 20 and 39 and 0.2 % at layer 2 (relative L2 norm, the mean of 155 rows), and by up to 31 % in a single
row. The best token is the same in all 155.

The model and the whole input are checked before the weights are loaded, and the input is held in memory. A
sequence has at most `--max-context` − 1 tokens: the engine keeps room for one token of an answer.

| Flag | Default | Meaning |
|---|---|---|
| `--model FILE.splug` | required | the teacher, a hybrid artifact |
| `--input FILE.jsonl` | required | one object per line with exactly one of `token_ids`, `tokens`, `prompt` or `text`; a text is tokenised as with `run --raw`. Empty lines are skipped |
| `--output DIR` | required | directory for the shards, `shard_000000.spk3taps` and so on. It is made if it is not there. One that has a shard already is refused: no shard is replaced or added to |
| `--taps L0,L1,LAST` | `2,20,39` | the three layers, counted from 0 and rising; the last is the last of the trunk |
| `--top-k N` | `64` | predictions kept for each token, best first; at most as many as the vocabulary has |
| `--logit-dtype bf16\|f16` | `bf16` | type of their logits |
| `--raw-taps` | off | leave out the normalisation of the hidden states to unit RMS |
| `--shard-tokens N` | `262144` | begin another shard after so many tokens; a sequence is not split |
| `--max-sequences N` | none | stop after N sequences |
| `--streams-after L[,L…]` with `--streams-out DIR` | none | also write the wide residual behind these layers, rising and up to the last, for a drafter that reads other taps than the three of a shard (DFlash-2 reads five readouts, [V2_MTP_DRAFTER.md](V2_MTP_DRAFTER.md) §9.3). `streams_after_LL.bf16` has the three streams of every token, 3 · `d_model` BF16 values, in the order of the input; `streams.json` has the three gains that the final readout reads them with. A directory that holds such an export is refused. The files are whole only if the export ends with 0: of a sequence that fails they keep the rows that were read |
| `--backend`, `--max-context`, `--residency`, `--mlock`, `--cpu-affinity`, `--packed-scales`, `--no-w2-columns`, `--expert-ring`, router flags and the other engine flags | as `run` | the engine that reads the sequences. The router flags decide which experts a row takes, and so its taps: they have to be those of the server that the drafter is for. `--mtp-k` and the drafter flags change nothing in a shard |

It prints a line for each shard and one with the totals. A shard gets its name when it is full, so an export that
fails leaves whole shards only: the sequences of the shard that was being written go with it.

With `--backend shadow` every launch of the capture runs on the device and on the reference backend, the K13 launches
that make the predictions too. After each sequence the export asks what was compared: a comparison out of tolerance, or
a kernel family that the device does not run, ends it with 9 before that sequence is written. The table of
`bench --suite parity` and its verdict go to stderr at the end, whatever the end is. The reference backend takes about
five seconds for a row of this model, so this is for a few short sequences.

Exit codes: 2 for a line that is none of the above or does not fit the context, for `--taps` that do not end at
the last layer, and for a model without taps (a dense one, Qwen4); 3 for an artifact that cannot be used; 4 for a
backend that this build or this machine does not have; 6 for I/O, which includes an `--output` with a shard in it;
9 for a capture that fails and for a comparison of `--backend shadow` that is out of tolerance, with the line of its
sequence.

---

## 6. HTTP contract

Base URL `http://<host>:<port>`. JSON bodies are UTF-8. If `--api-key` is set every endpoint except
`/healthz`, `/health` and `/metrics` requires `Authorization: Bearer <key>`. `Bearer` may be written in any
case; one space and the exact key follow. A W3C `traceparent` header makes the request part of the caller's
trace: `--otlp-endpoint` exports its spans there, and the request log (`trace_id`) and the flight record name
it. A malformed `traceparent` counts as none, and so do two.

The [optional replica proxy](OPS_DEPLOY.md#one-address-for-independent-replicas) accepts
`X-Sparkplug-Session` as a conversation identifier on generation requests. It can also use an agent's
session headers or `prompt_cache_key`. Direct `serve` ignores the proxy header. The proxy forwards full
histories and never retries a generation after dispatch.

The same contract is in [sdk/openapi.json](../sdk/openapi.json) (OpenAPI 3.1), which a test holds against the server, and
[SDK.md](SDK.md) shows how to use the server from Python.

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/chat/completions` | generation, streaming or not |
| POST | `/v1/responses` | the same in OpenAI's newer form: items in, items out (§6.11) |
| POST | `/v1/completions` | a text goes on, with no conversation around it (§6.10) |
| POST | `/v1/messages`, `/v1/messages/count_tokens` | the chat in the form of Anthropic's Messages API, for Claude Code and the Anthropic SDKs (§6.14) |
| POST | `/tokenize`, `/detokenize` | what a text or a conversation is in tokens, and back (§6.12) |
| GET | `/v1/models`, `/v1/models/{id}` | served model names |
| GET | `/healthz` (alias `/health`) | liveness and readiness |
| GET | `/metrics` | Prometheus text exposition |
| GET | `/openapi.json` | this contract as OpenAPI 3.1, the file [sdk/openapi.json](../sdk/openapi.json) |
| POST | `/selfcheck` | the engine is asked for its known answers (§6.13) |

Not provided: `/v1/embeddings` ([SPEC.md](SPEC.md) §11). With `--dashboard` there are the routes of §6.15 besides, which are no part of
`openapi.json`: they are for the page, and change with it.

### 6.1 `POST /v1/chat/completions` — request

| Field | Type | Support | Notes |
|---|---|---|---|
| `model` | string | required | must be a served model name, else 404 `model_not_found` |
| `messages` | array | required | roles `system`, `user`, `assistant`, `tool`, and `developer`, which counts as `system`; `content` is a string or an array of `{"type":"text","text":…}` parts (concatenated). With `serve --vision` a message of the user and the result of a tool also have pictures (§6.16). Audio and file parts, and pictures without that flag → 400 `unsupported_content` |
| `max_tokens`, `max_completion_tokens` | integer | yes | default: remaining context |
| `temperature` | number 0–2 | yes | default `--default-temperature` |
| `top_p` | number (0, 1] | yes | |
| `top_k` | integer ≥ 0 | extension | 0 = off |
| `min_p` | number [0, 1) | extension | |
| `seed` | integer | yes | same seed, prompt and parameters give the same tokens under greedy drafting (invariant I8). With residual sampling, draft depth and batch composition can change the tokens drawn |
| `stop` | string or array of ≤ 4 strings | yes | matched on content text; the match is not returned. Not together with a JSON `response_format` |
| `ignore_eos` | boolean | extension | for measurements: no token ends the answer, so it has as many tokens as its budget allows. Not together with anything the answer is held to (§6.5) |
| `stream` | boolean | yes | |
| `stream_options.include_usage` | boolean | yes | |
| `tools` | array of `{"type":"function","function":{name, description, parameters, strict}}` | yes | with `strict: true` the arguments of its calls conform to `parameters` (§6.5) |
| `tool_choice` | `"auto"` \| `"none"` \| `"required"` \| `{"type":"function","function":{"name":…}}` | yes | see §6.5 |
| `parallel_tool_calls` | boolean | yes | default true |
| `reasoning_effort` | `"none"` \| `"low"` \| `"high"` \| `"max"` | yes | rendered into the model settings (§6.4); a model with a chat format of its own has its own words. `"none"` is no effort that NemoChonk-Nano knows: it may reason all the same, unless the server runs with `--effort-none hold` |
| `chat_template_kwargs` | object | extension | the switches of a chat format of the model's own (§6.4) |
| `continue_final_message` | boolean | extension | true: the last message, which has to be the assistant's, is a prefix that the answer continues (§6.4) |
| `logprobs`, `top_logprobs` (≤ 20) | boolean, integer | yes | host sampler, full head: slower |
| `logit_bias` | object | yes | keys are token ids in digits; what the keys of one token (`"5"`, `"05"`) add up to is in [-100, 100]. Host sampler |
| `presence_penalty`, `frequency_penalty` | number | yes | host sampler |
| `repetition_penalty` | number | extension | host sampler |
| `n` | integer 1–128 | yes | that many answers to one evaluation of the prompt. The first is the one `n: 1` gives; the seeds of the others follow from its seed. A request has no more answers generated at a time than `--max-concurrency` |
| `prediction` | `{"type":"content","content":…}` | yes | a text the answer will probably repeat, such as the file it edits: a string, or an array of text parts. The host drafts from it, from the first token on, where the server runs with `--drafter hybrid`; otherwise it has no effect. No answer changes. `usage` says how much of it the answer had (§6.2) |
| `response_format` | `{"type":"text"}` \| `{"type":"json_object"}` \| `{"type":"json_schema","json_schema":{name, schema, strict}}` | yes | the content is JSON that conforms, or the request is refused (§6.5) |
| `user`, `metadata`, `store` | | accepted, ignored | |
| `x_mtp_k` | 0 \| 1 \| 2 | extension | per-request K; without it the server's `mtp_k` (§6.6). A request with drafts reuses nothing that only requests at 0 have computed |
| `x_cache` | `"use_and_store"` \| `"use_only"` \| `"bypass"` | extension | prefix-cache policy. Only `"use_and_store"` can participate in optional grammar reuse (§6.5) |
| `prompt_cache_key` | string | yes | names the requests that belong together, such as the turns of one conversation. It asks for nothing by itself; it bounds what one key can keep (below). It does not decide what a prompt finds in the cache: that is a matter of its tokens |
| `prompt_cache_retention` | `"in_memory"` \| `"24h"` \| `"30m"` \| `"90s"` … | yes | how long after its end the state of the request is kept in preference to that of others; `"in_memory"` is five minutes. Cut to `--cache-retention-max` |
| `x_cache_ttl_s` | integer ≥ 0 | extension | the same in seconds; it wins over `prompt_cache_retention`. 0 asks for nothing, whatever the priority |
| `x_cache_priority` | `"low"` \| `"normal"` \| `"high"` | extension | `low` is given up before anything else, `high` after everything else, agents at work included. Without a time it holds for five minutes |

**OpenAI effort aliases.** With `serve --openai-effort-aliases`, NemoChonk accepts `minimal` as `low`,
`medium` as `high`, and `xhigh` as `max`. This applies to Chat, chat requests to `/tokenize`, and
`reasoning.effort` in Responses. Responses echoes the requested word. These are approximations that can
affect the answer and how long it takes. In particular `medium` uses the ordinary high setting even on a
server configured with a different default. Use the effective value when rendering prompts locally.

The option is off by default. It leaves native values, omitted efforts, the CLI's choice of defaults and the
Messages API unchanged.

**Keeping the state of a conversation that waits.** While an agent waits for a tool, the sub-agents it started use
the slots more recently than it did, so it would be the first to lose its own. A request that names a time or a
priority changes that order: idle state is given up `low` first, then what no request asked to keep, then `normal`
with a time that has not run out, then `high`; what runs out first goes first, and otherwise the least recently used.
This holds for slots, their GDP checkpoints, `--ram-tier` and the conversations of `--kv-pool`; what is on `--ssd-cache` goes by its last use. The time
begins when the request ends, and the next request that uses the slot replaces what the last one said. It is a
preference and no reservation: a request gets its slot also when everything idle is kept.

What is kept costs the agents that run as little as possible. Of the GDP checkpoints, which share `--checkpoint-budget`,
every conversation, kept or not, holds on longest to those that its next turn goes on from, at the end of its last prompt
and of its answer. Its others, one every `--anchor-interval` tokens, go first, whoever asked for what. An earlier point of
it, where a message was edited, may then have to be read again from a point further back. And a conversation at work loses its slot to one that
waits once at most: if it comes back and its state is gone, it goes after `normal` from then on, until it has been silent
for a minute. So with more conversations at work than there are slots, those that wait give way, as they do without
these fields. Give `--slots` for every conversation that is open at a time, the sub-agents counted, or `--kv-pool`, where a
conversation outlives its slot, and all are kept. `high` does not give way to agents at work.

**The native window** is available with `serve --max-context 1048576 --kv-pool 2097152`. This pool can hold two
full conversations. A pool of `1048576` positions suffices for one. The artifact must declare the length in
`max_position_embeddings`. Without it the limit stays at 524,288. Check `max_model_len` in `/v1/models` for the
effective window. Leave room for at least one answer token, including the chat template in the prompt count.
Setting only the pool size leaves the default window at 131,072.

**Coding agents with sub-agents** have more conversations open at a time than the server has slots. For them I recommend
`serve --kv-pool 1048576`. It takes no more memory than the eight slots of the defaults, and a conversation stays when its
slot goes to another one, as long as all of them together have at most 1,048,576 tokens. On a DGX Spark with the experts
at 4 bits, recorded sessions of six agents with two sub-agents each finished 230 and 229 calls in two runs of 15 minutes, and
nothing was read again that had been read before; 48.8 GiB of the machine's memory stayed free. With `--slots 14`, which
takes 5 GiB more, a run finished 213 calls and read 268,000 tokens again (`tools/agent_replay.py --workload forks`)
`[MEASURED]`.

All requests of one
`prompt_cache_key` keep half of the slots, half of the pages of `--kv-pool` (one that several conversations have
counts once) and half of the RAM tier at most, and so do all requests without a key
together; of more, the lowest priority loses its preference, and of one priority what was used longest ago. What is
`low` is not counted. The bound is per key, not per client: the server does not know which keys belong to one client.
A request with none of these fields is treated as if they did not exist.

Requests whose sampling parameters the in-graph sampler supports (temperature 0, or 0 < temperature ≤ 1
with `min_p ≥ 0.005`; no logprobs, bias or penalties) take the fast path: Q2 screen, fused step graph.
All others are correct but slower; the response does not say which path ran, `/metrics` does. A
`response_format` or a `strict` tool takes no request off the fast path: only a step in which the model
says what is not allowed goes on from the full head.

Validation happens before queueing: a prompt that renders to more than `max-context − 1` tokens is
rejected with 400 `context_length_exceeded`; `max_tokens` is clamped to the remaining context.
A message with `tool_calls` needs a `tool` message for each of them, also if the conversation ends there: otherwise 400
`invalid_value`, `param` `messages` (Mistral's format only; §6.11 and §6.14 say it in the words of their APIs). `/tokenize`
answers nothing and does not ask for them.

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
    "completion_tokens_details": {"reasoning_tokens": 120, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}
  }
}
```

- `reasoning` is present only if the model produced reasoning; `tool_calls` only if it called tools;
  `content` is `null` when there are tool calls and no content.
- `finish_reason`: `stop` (EOS or a stop string), `length` (`max_tokens` or context exhausted, or the pool of `--kv-pool` full),
  `tool_calls` (§6.5).
- `completion_tokens` counts every emitted token, including reasoning and special tokens.
- `accepted_prediction_tokens` are the tokens of the request's `prediction` that the answer has, and
  `rejected_prediction_tokens` the others; the latter are not in `completion_tokens`. Both are 0 without a
  prediction, on a server without `--drafter hybrid`, and where the server ends the answer itself, at a string
  of `stop` or a tool call too many.
- `system_fingerprint` is `spk-` followed by the first 8 hex digits of the artifact UUID.
- With `n > 1`, `choices` has an entry for each answer, by `index`. `usage` counts the prompt once and the
  tokens of all answers.
- An answer ends at every end token of the model, not only at the first of its `eos_token_ids`.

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

- The first chunk (role) is sent when the request is admitted and its first decode step has produced the first token.
- With `n > 1` the chunks of the answers come as they are generated, told apart by `index`. Each answer
  begins with its role and ends with its `finish_reason`.
  With `serve --ordered-choice-roles`, the server introduces choices in index order. The empty role chunk
  of a slower choice may arrive before generation begins for it. Text, tool calls and finish reasons still
  arrive as generated. This option is off by default.
- With `--stream-granularity step` (default) one chunk carries all text of one step (1 to 1 + K tokens);
  a step whose tokens span reasoning and content yields two chunks.
- Text is flushed only at complete UTF-8 sequences; a stop-string match holds back at most
  `longest stop − 1` characters.
- With `logprobs`, a chunk carries the entries of every token since the last one that had any, those
  without text of their own (markers, `</s>`) included. After 64 tokens without text they come in a
  chunk with an empty `delta`.
- The usage chunk is sent only with `stream_options.include_usage`.
- While a request is queued or prefilling, a comment line `: keep-alive` is sent every 15 s.
- An error after streaming has begun is sent as `data: {"error":{…}}`. The stream ends there, without
  `[DONE]`, and the connection stays open.
- Client disconnect cancels the request, streamed or not; its slot stays valid at the last committed step.
- A client that stops reading gives up its request too: when it has taken nothing for
  `--client-timeout` seconds with something there to take, or is 8 MiB behind, the request is cancelled
  and the connection reset. A client that reads slowly gets the whole stream. Neither holds up the
  engine or another stream. What comes last does not count: a stream that is over is sent to its end.
- Every accepted socket has `TCP_NODELAY` set (default; `--no-tcp-nodelay` to disable), so a one-step
  chunk is never held back by Nagle's algorithm waiting for the previous segment's ACK. The server records
  the gap between consecutive SSE events in `sparkplug_sse_event_gap_seconds`; `bench` measures the same gap
  client-side.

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
- What the server answered is accepted back as history, whatever the client kept of it, where
  `mistral_common` would refuse it: an assistant message with neither content nor tool calls (an answer
  cut while reasoning, sent back without its `reasoning`) is an empty turn, `</s>` alone; the function of
  a call may have any name that is not blank; arguments nested deeper than 256 levels are rendered like
  arguments that are not JSON, as one JSON string.
- The name of a tool may have 128 characters, as at Anthropic and in OpenAI's Responses API; `mistral_common` refuses more
  than 64.

**Instruction changes.** By default a system or developer message cannot follow an assistant or tool message.
With `serve --instruction-updates`, Chat, Responses and chat requests to `/tokenize` accept a run of such messages
after a finished assistant reply before the next user message. They also accept it after the last result of a
tool group, even when the assistant is to continue at once. All calls still need their own results. Each update
keeps its own `[SYSTEM_PROMPT]` block where it arrived. Earlier turns keep their tokens when the tools and
settings are unchanged. This placement extends the reference template. Use `MISTRAL.render(...,
instruction_updates=True)` for the same layout in the Python client.

**Arbiter.** The rules above are a transcription; the binding definition is a golden corpus of
(request → token ids) pairs produced offline with `mistral_common` 2.0.0rc1 on the CPU, covering every
role, tools, tool results, reasoning, settings present and absent, prefix messages and Unicode edge
cases: `tests/golden/ttok`, 485 chat requests, of which 85 are refused, and 34 with pictures (§6.16), of which 2 are. `MistralV15` of
`sparkplug_server::template`, which lays out the prompts of `serve`, `run` and `bench`, must reproduce every
pair exactly (test T-TOK, [SPEC.md](SPEC.md) §9). Where the server does otherwise on purpose is in
[M3_SERVER_NOTES.md](M3_SERVER_NOTES.md) §3.3. Two points are decided by that corpus rather than by this text: the
exact key order and defaulting of the serialised tool list, and whether `[MODEL_SETTINGS]` is emitted when the
request does not set `reasoning_effort`. It is, with the default `"high"` that the tokenizer's
`model_settings_builder` declares; `--default-reasoning-effort` sets another one for the server.

**What the corpus also shows.** `[MODEL_SETTINGS]` is always emitted when the conversation has a user message.
The tokenizer accepts `low`, `high` and `max` only, so it refuses `"none"`; the server takes it, and leaves the
block out. The corpus also fixes what the rules above leave out. Consecutive user messages, and consecutive
assistant messages, are merged with `"\n\n"`. A system message right after an assistant message is refused. A
prefix that carries reasoning keeps its trailing spaces ([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §7). The renderer of
M2, `ChatDialect::render` (`sparkplug_core::chat`), knows no tools. It is held to the 47 cases of the first part of
the corpus (`crates/sparkplug-format/tests/data/tok_golden_v15.json`, generated by `tools/tok_golden.py`), and no
command calls it.

**No reasoning.** NemoChonk-Nano has no setting for it: its model card lists the efforts low, high and max, and
[vLLM's recipe](https://recipes.vllm.ai/mistralai/NemoChonk-Nano-95B-A7B-Preview) for it refuses every other value and says
that thinking cannot be turned off. Leaving the block out, which is all that `"none"` does by default, does not keep the
model from it: to 32 of 32 varied prompts of that kind its first token was `[THINK]`, with a probability of 0.985 or more
`[MEASURED]` (4-bit experts). A small `max_tokens` can then end in the reasoning, with no content at all.

With `serve --effort-none hold` an answer to `"none"` has no reasoning:

- **The prompt ends in an empty section**, `[THINK][/THINK]`, in front of a call that `tool_choice` forces as well. Behind it
  the model answers as it does when it has thought. Each earlier answer of the conversation that has no reasoning gets one
  too, so the next turn begins with the whole of this one and finds it in the prefix cache. No document of the model
  describes such a section. Prompts with another effort stay as they are.
- **The answer cannot open another one:** `[THINK]` and `[/THINK]` are no tokens of it. That is a rule like those of structured
  output (§6.5) and goes with them: with a JSON `response_format`, `strict` tools, every `tool_choice`, streams, `n`,
  `logprobs` and drafts at every K. It also goes with `ignore_eos`. The rule alone would not do: the model has nothing
  sensible to say in the place of the `[THINK]` that it is sure of.
- **Reasoning that the client has begun goes on:** a `prefix` message that ends in an open `[THINK]` section is not held.
- **Expect weaker answers.** The model reasons at every effort it has, and here it does not. How much that costs has not
  been measured. Where the answer has to be right, `"low"` is the least effort the model knows.
- **What was seen** with the 4-bit experts `[MEASURED]`: 0 of 64 answers had a reasoning section and none was empty, and all 34
  calls in the answers to 32 requests with tools had a known name and complete arguments. One of the 64, drawn at temperature 1,
  thought aloud in its content. Nothing keeps the model from that: it is text like any other.

#### Muse-Glimmer and Qwen4

The two models of [ADR-014](ADRs/ADR-014-muse-qwen4.md) have chat formats of their own, which
`sparkplug_format::chat` renders: `ChatFormat::of` says which one an artifact's model speaks,
`Request::from_json` reads the fields of §6.1 that a prompt is made of. `sparkplug serve` lays its chats out with
it, whether they come in as messages or as the items of `/v1/responses`. **`sparkplug run` does not call it yet:** such a
model gets the bare text, behind the token that starts one in its tokenizer (`<|begin_of_text|>`, `<|endoftext|>`).

```
Muse-Glimmer  <|begin_of_text|><|start|>system<|message|>S<|eot|>
              <|start|>user<|message|>…<|eot|>
              <|start|>assistant to=self<|message|>reasoning<|eom|><|start|>assistant to=user<|message|>answer<|eot|>
              <|start|>assistant to=NAME<|message|><atem:function_calls>…<|eot|><|start|>tool NAME<|message|>…<|eot|>
              <|start|>assistant                                                    ← generation starts here
Qwen4         <|im_start|>system\nReasoning effort is set to high.<|im_end|>\n      ← tools go into this message
              <|im_start|>user\n…<|im_end|>\n
              <|im_start|>assistant\n<think>reasoning</think>answer<tool_call>\n…</tool_call><|im_end|>\n
              <|im_start|>assistant\n<think>                                        ← generation starts here
```

| | Muse-Glimmer | Qwen4 |
|---|---|---|
| Arbiter | `chat_template.jinja` (`4bc2b405`), run by transformers 5.27.1 | `encoding_qwen4.py` (`c93e56b8`), the model's own encoder; its jinja template tokenises some texts otherwise |
| `S`, or the first system message | the model's own preamble, the date if one is given, the client's instructions, the tools, a JSON schema for the answer, the reasoning strength, the valid recipients | the effort, then the tools; the client's instructions are a message of their own |
| `reasoning_effort` | `low` 8, `medium` 32, `high` 256, `xhigh` 512 (default); left out if the instructions name a strength | `off`, `low`, `high` (default), `xhigh`; `enable_thinking: false` is `off` |
| What a text is tokenised with | everything up to the next control token | nothing: what the client wrote is tokenised apart from the format's words |
| A generation ends on | `<\|eot\|>`, `<\|end_of_text\|>`; `<\|eom\|>` only ends a message | `<\|im_end\|>`, `<\|endoftext\|>` |

`tests/chat.rs` of `sparkplug-format` holds both to their arbiters on 57 requests, 81 prompts and 13 refusals: the
same segments, the same ids with the released tokenizers, and a refusal where the arbiter refuses `[TEST]`. Whatever a
client spells, its text makes no control token; Muse-Glimmer's template also breaks `<|` in it into `< |`, and so does
this one, since that is the prompt the model knows. **Refused by name:** images, audio and video (the artifacts hold
the text models), unknown roles, and Muse-Glimmer's tool namespaces, deferred tools and message timestamps. The
server reads the models' answers with a parser for each (§6.5), and ends an answer on either token of the last row.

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
| `ToolName` | the name of tool call *i* | `[ARGS]` → `ToolArgs`; `[CALL_ID]` → `ToolCallId`; `[TOOL_CALLS]` → `ToolName` for call *i+1*; `</s>` → `End` |
| `ToolCallId` | discarded | `[ARGS]` → `ToolArgs`; `[TOOL_CALLS]` → `ToolName` for call *i+1*; `</s>` → `End` |
| `ToolArgs` | `delta.tool_calls[i].function.arguments` | `[TOOL_CALLS]` → `ToolName` for call *i+1*; `</s>` → `End` |

- Special tokens are never returned as text.
- A function's name is returned without the whitespace around it. A call whose name is blank is no call,
  and its arguments are dropped. A call that ends without `[ARGS]` has the arguments `{}`.
- A tool call's first delta (index, `id`, `type`, `function.name`, empty `arguments`) is sent when
  `[ARGS]` arrives; argument text follows as it is generated.
- Tool-call ids are 9 random alphanumeric characters, the format the baseline's Mistral parser produces
  `[WT: vllm tool parser]`.
- By default `finish_reason` is `tool_calls` if at least one tool call was parsed, also where the budget cut it. Only an
  answer that is held to a format or to strict tools has `length` then.
- Arguments are returned verbatim. If they are not valid JSON at the end of generation the response is
  still returned and `sparkplug_tool_call_invalid_json_total` is incremented. For a tool that is `strict` that
  takes a budget that ran out.
- This mirrors the baseline's `--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice`
  configuration `[STUDY, deploy-vllm-sanitized.json]`.

On `/v1/chat/completions`, send the header `x-sparkplug-require-complete-batch: true` to get `finish_reason: "length"`
when the budget or context runs out after the model has begun several calls with `tool_choice: "auto"`. This applies per
choice, in the whole reply or its final stream chunk, even if all the arguments parse as JSON. Call IDs, arguments and
usage stay intact. In Mistral's format a second `[TOOL_CALLS]` starts another call. If the limit falls there or in the
name or call ID before `[ARGS]`, the first call is still the only one returned, with `length` for the choice.
For Qwen4, a second `<tool_call>` opens another call. For Muse-Glimmer, the recipient must be known to be
a tool at `<|message|>`. Within one group of calls, a new `<function=` or `<atem:invoke` also counts if
the limit cuts the name. A partial name is never sent as a call.
Single calls, forced calls, EOS, stop strings and the limit from `parallel_tool_calls: false` keep
their usual finish. Only a single header with the value `true` enables this.

`tool_choice`:

| Value | Behaviour |
|---|---|
| `"auto"` (default with tools) | tools rendered; the model decides |
| `"none"` (default without tools) | tools are not rendered; if the model begins a call all the same, the answer ends there: `finish_reason` `stop`, no `tool_calls` |
| `"required"` | tools rendered; `[TOOL_CALLS]` is appended to the prompt, so the output starts in `ToolName`, and the name is held to those of the tools |
| named function | tools rendered; `[TOOL_CALLS] T(name) [ARGS]` appended, so the output starts in `ToolArgs` of that function |

With `"required"` or a named function every call of the answer has the name of a tool of the request, `strict` or not:
the model cannot write another one, in the first call or in those behind it. The arguments conform to `parameters` if the
tool is `strict`; else not even their JSON is certain. With `"auto"` nothing is held unless a tool is `strict` or there
is a `response_format`, and the model may make up a name. With `parallel_tool_calls: false`, generation stops when a
second `[TOOL_CALLS]` is emitted.

With `x_named_tool_only: true` beside a named function, on chats, Responses and Messages, the calls behind the first
are of that function too: any number of them, and no other tool. By default only the first one is, and the others are of
any tool of the request. The option can change the answer.

**Models with a chat format of their own.** The answers of Qwen4 and Muse-Glimmer are read by parsers of
their own, over token ids as well, into the same reasoning, content and calls. Both write a call in tags and
its values bare; the arguments are made a JSON object as they are generated, and the schema of the tool says
what a value is, so `75001` is a string where one is declared. Muse-Glimmer names the function before it begins
the call, so with `tool_choice: "required"` and several tools it may still think before it names one of them, and a
budget that runs out there leaves no call. What was decided where the references differ is in
[M3_SERVER_NOTES.md](M3_SERVER_NOTES.md) §3.4.

**Structured output.** With `response_format` the content of an answer is JSON: an object with `json_object`, a
value that conforms to the schema with `json_schema`. With `strict: true` in a tool, so are the arguments of its
calls. The model chooses the text, and whatever does not conform is never emitted
([V2_GRAMMAR_CONSTRAINED.md](V2_GRAMMAR_CONSTRAINED.md)). It works for every model, in streams, with `n` and beside
other requests.

- **What is asked for is kept or refused.** The server knows most of JSON Schema Draft 7, and `prefixItems`. A schema
  with anything it cannot enforce (`pattern`, `multipleOf`, a `not` that is not empty, `propertyNames` that are no
  list of names, a `oneOf` it cannot decide, …) is a 400 that names the keyword and its place, whether or not it is
  `strict`: ``the schema of `response_format` cannot be enforced: `pattern` is not supported in a constrained
  output (at #/properties/zip)``. Words without force, like `format`, are refused only under `strict: true`. What
  would do nothing where it stands is a 400 as well: a `schema` beside the type `json_object`, `strict` beside the
  `function` of a tool, a JSON `response_format` in `/v1/completions`, or a field that other servers have for it,
  such as vLLM's `guided_json`.
- With `x_exact_schema_numbers: true` on chats, Responses or Messages, the grammar uses the decimal and
  exponent literals sent in response schemas and strict tool parameters. This can change the answer.
  By default the grammar sees the rounded numbers printed in the prompt. The option leaves the prompt
  unchanged and cannot recover digits already rounded by a client.
- **Reasoning is free**, and so are the arguments of tools that are not `strict`. With `tools` beside a format the
  model may call one in place of the JSON.
- **An answer that ended is complete.** With `finish_reason: "length"` the budget cut it, and the JSON, or the last
  call, is not.
- Members come in the order of `properties`. An object without them that has a list of names in `propertyNames`
  takes its members in any order. Those that the schema does not name are left out, unless `additionalProperties`
  asks for them.
- **Say in a message what is wanted.** Mistral's and Muse-Glimmer's prompts show the model the schema; Qwen4's has no
  place for it.
- The answer to `ignore_eos` is 400 `invalid_value`, also for a call that is held to the names of the tools: with
  `tool_choice: "required"`, and with a named function unless `parallel_tool_calls` is `false`. So is that to `stop` with a
  JSON format.

Enable `serve --cache-grammars` only for trusted traffic. It is off by default. All groups on one
server compete for the same 32 entries. Each entry is charged up to 64 KiB, including its schema
text and compiled tables. Valid larger entries compile each time. The least recently used entry
goes first. Each request binds its own tool names, call limits and parser state.

A hit requires the same normalized schema text, grammar kind, compiler options and cache group.
The group uses the hashed request key, cache priority and requested lifetime before prefix limits.
On Messages, `metadata.user_id` and `cache_control` supply missing key and lifetime hints (§6.14).
Requests with no key share the same unkeyed group when the other hints match. Clients can supply
matching or colliding keys, so this grouping provides no authenticated tenant isolation.

Only `x_cache: "use_and_store"` (the default) with a lifetime other than zero can read or write this
cache. Both `"use_only"` and `"bypass"` skip grammar reuse. The server may retain actual schema text
until eviction or shutdown. Positive lifetimes govern prefix retention without expiring grammar
entries. Setting `--cache-retention-max 0` alone leaves grammar reuse available.

### 6.6 `GET /v1/models`

```json
{"object": "list", "data": [{
  "id": "nemochonk-nano", "object": "model", "created": 1797724800, "owned_by": "sparkplug",
  "max_model_len": 131072,
  "x_sparkplug": {"arch": "nemochonk_nano", "recipe": "mxfp4",
                  "artifact_uuid": "3f9a1c2e-…", "mtp_k": "auto", "residency": "device",
                  "max_concurrency": 8,
                  "runtime_profile": "moe", "runtime_profile_requested": "auto"}
}]}
```

`GET /v1/models/{id}` returns the entry of one name, or 404 `model_not_found`.

One entry per served model name; all entries describe the same artifact. `mtp_k` is the K of a request that
names none: a number, or `"auto"` where the engine picks it for every step (`--k-policy`). `runtime_profile` is the
profile the engine runs, `runtime_profile_requested` what `--profile` asked for
([ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md)).

`prod-bench` and `sparkplug bench --url` judge the speed gates at K = 2, or at the engine's choice where
`mtp_k` is `"auto"`.

### 6.7 `GET /healthz`

| Engine state | Status | Body |
|---|---:|---|
| `Starting` | 503 | `{"status":"starting"}` |
| `Ready`, `Busy` | 200 | `{"status":"ready","state":"Ready","queue_depth":0,"active":0,"max_concurrency":8,"uptime_s":12.3}` |
| `Draining`, `Stopped` | 503 | `{"status":"draining"}` |
| `Failed` | 503 | `{"status":"failed","error":"…"}`, for the moment until the server exits with code 9. An engine that hangs or gives wrong answers counts as one that has failed |

`active` and `queue_depth` are read at one moment: together they are at most min(`--max-concurrency`,
`--slots`) + `--queue-capacity`. The first 200 defines the end of a **cold start**.

### 6.8 `GET /metrics`

Prometheus text format 0.0.4. All series are prefixed `sparkplug_`.

| Series | Type | Labels | Meaning |
|---|---|---|---|
| `build_info` | gauge (1) | `version`, `git_sha`, `arch`, `recipe`, `artifact_uuid` | |
| `engine_state` | gauge (0/1) | `state` | one series per state |
| `cold_start_seconds` | gauge | `stage` (`total`, `verify`, `context`, `map`, `register`, `state`, `tokenizer`, `graph`, `warmup`) | |
| `weights_bytes` | gauge | `residency` | |
| `weights_pmd_mapped_bytes` | gauge | | bytes of the artifact mapping that the host maps in 2 MiB entries (`FilePmdMapped`), read once after ready |
| `state_bytes` | gauge | `kind` (`kv_used`, `kv_reserved`, `gdp_ring`, `checkpoints`) | |
| `slots_leased` | gauge | | slots held by active requests |
| `unified_memory_bytes` | gauge | `kind` (`total`, `available`, `page_cache`, `dirty`, `anonymous`, `committed`, `swap_used`) | of the machine, from `/proc/meminfo` |
| `process_memory_bytes` | gauge | `kind` (`committed`, `anonymous`, `file`, `swap`) | of the server without the device's memory, from `/proc/self/status`: what it has allocated, and which pages it holds |
| `memory_plan_bytes` | gauge | `part` (`weights`, `slots`, `checkpoints`, `ram_tier`, `ssd_cache`, `scratch`, and `vision` with `--vision`) | what the start takes for all requests to come. Gate G-S1 holds the growth of the others against it |
| `memory_plan_on_demand_bytes` | gauge | | of `memory_plan_bytes{part="slots"}`: the KV rows and indexer keys that `--on-demand-kv` reserves at the start and gives memory when requests reach them; 0 without it. The plan less this is what the start takes |
| `kv_on_demand_reserved_bytes`, `kv_on_demand_mapped_bytes` | gauge | | with `--on-demand-kv`: the address space reserved for the KV rows and indexer keys of the slots, which costs no memory, and the device memory that is mapped behind it now, in whole chunks. Both follow the requests while they run: the second grows as they reach new positions and falls when a slot gives back what it does not keep. 0 without the flag, and where the device has no such memory |
| `step_graphs`, `step_graph_host_bytes` | gauge | | the step programs that were captured as CUDA graphs, at most one for each shape of a step that ran, and the host memory they take. The bytes are an estimate, because CUDA gives no figure: what the process's anonymous memory grew by while each was captured. They are a part of `process_memory_bytes{kind="anonymous"}`. A graph is kept until the server ends, and how many there can be is bounded ([ARCHITECTURE.md](ARCHITECTURE.md) §9.3). With `--precapture none` both are 0, and on the reference backend the bytes are 0 |
| `kv_pool_pages`, `kv_pool_pages_free`, `kv_pool_pages_used` | gauge | | with `--kv-pool`: the pages of 256 tokens in the pool; those that hold nothing; those that hold rows of one conversation or of several. Free and used add up to all. 0 without the flag, as are the others below |
| `kv_pool_pages_used_peak`, `kv_pool_pages_reserved`, `kv_pool_pages_shared`, `kv_pool_pages_idle` | gauge | | the most that were in use at a time; free pages promised to running requests; pages in use that several conversations have in common; pages in use that no running request has, which others can still get |
| `kv_pool_published` | gauge | | conversations kept without a slot |
| `kv_pool_evictions_total`, `kv_pool_page_copies_total` | counter | | conversations given up for their pages; pages copied because a request went on in the middle of one that is shared |
| `kv_pool_waits_total`, `kv_pool_ended_total` | counter | | requests that waited because the pool had no room for them; answers that ended with `length` because it was full |
| `memory_reserve_bytes`, `memory_promised_bytes` | gauge | | `--memory-reserve`, where requests are held to it, and 0 elsewhere; what the running requests may still take |
| `memory_refused_total` | counter | | requests that got 429 `memory_full` for the machine's memory (`--memory-reserve`); those that the device had none for (`--on-demand-kv`) are in `kv_out_of_memory_total` |
| `self_checks_total` | counter | `result` (`passed`, `wrong`) | self-checks that came to a result; a wrong one ends the server |
| `self_check_prompts` | gauge | | prompts with known answers; 0 if the server has none |
| `self_check_last_pass_timestamp_seconds` | gauge | | when one last passed, in seconds since 1970; 0 if none has |
| `self_check_seconds` | gauge | | what the last one that passed took |
| `checkpoints` | gauge | `kind` (`tail`, `turn`, `anchor`) | |
| `requests_total` | counter | `outcome` (`stop`, `length`, `tool_calls`, `cancelled`, `rejected`, `failed`) | `cancelled`: the client went away, or a shutdown ended the request. `rejected`: the server refused it, before it began (`queue_full`, `queue_timeout`, `memory_full`, or it came during a shutdown) or after (no memory, or no token for what it is held to) |
| `streams_stalled_total` | counter | | streams broken off because the client did not read them (§6.3) |
| `queue_depth` | gauge | | requests not admitted yet, those on their way into a free slot included, and with `--kv-pool` those that wait for room in the pool |
| `active_requests` | gauge | | requests between admission and finish, but for those that wait for room in the pool |
| `max_concurrency` | gauge | | configured `--max-concurrency` |
| `batch_size` | histogram | | decoding slots per engine tick; buckets 1, 2, 4, 8, 16 |
| `queue_wait_seconds` | histogram | | from submit to admission; with `--kv-pool` the wait for room in the pool is part of it |
| `restore_seconds` | histogram | | prefix-cache lookup and restore |
| `prefill_chunk_seconds`, `prefill_seconds` | histogram | | one prefill pass; all passes of a request |
| `requests_by_mode_total` | counter | `mode` (`lossless_k0`, `speculative`, `lossy`) | |
| `runtime_profile` | gauge (0/1) | `runtime_profile` (`moe`, `dense`), `requested` (`auto`, `moe`, `dense`) | one series per profile, 1 on the one the engine runs ([ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md)); reported with telemetry off too |
| `telemetry_enabled` | gauge (0/1) | | |
| `telemetry_spans_total` | counter | | spans written to the ring |
| `telemetry_records_dropped_total` | counter | | finished requests that the flight recorder or the trace exporter did not take in time |
| `trace_export_spans_total` | counter | `result` (`accepted`, `rejected`, `dropped`) | spans of `--otlp-endpoint`: taken by the collector, refused by it, never delivered |
| `trace_export_failures_total` | counter | | attempts to reach the collector that failed |
| `http_connections_total`, `http_connections_nodelay_total` | counter | | accepted sockets; those with `TCP_NODELAY` |
| `prompt_tokens_total` | counter | | |
| `prompt_tokens_cached_total` | counter | | |
| `generation_tokens_total` | counter | | emitted tokens of finished requests |
| `decode_tokens_total`, `prefill_rows_total` | counter | | emitted tokens and rows of the prefill passes, counted step by step: they move while a request runs. `generation_tokens_total` moves when it ends, the two of the prompt when it gets its slot |
| `pictures_encoded_total`, `picture_turns_total` | counter | | only with `--vision`: pictures that the image encoder has read, and the turns between decode steps that this took. A picture that the prefix cache has, or whose rows were kept, is not read again |
| `picture_cache_hits_total`, `picture_cache_misses_total` | counter | | only with `--vision`: pictures that a prompt waited for and whose rows were kept (`--vision-cache-budget`), and those that had to be encoded. A picture that the prefix cache has is neither, nor is one of a request with `x_cache: "bypass"` |
| `picture_cache_bytes` | gauge | | only with `--vision`: the rows that are kept now |
| `picture_request_bytes` | gauge | | only with `--vision`: what requests that wait or are being read hold for their pictures now |
| `picture_cache_budget_bytes`, `picture_request_budget_bytes`, `picture_max_new`, `picture_max_pixels` | gauge | | only with `--vision`: `--vision-cache-budget`, `--vision-request-budget`, `--vision-max-new-pictures` and `--vision-max-pixels` |
| `ttft_seconds` | histogram | `cache` (`miss`, `repeat`, `continuation`) | repeat vs continuation TTFT |
| `itl_seconds` | histogram | | engine-side ITL |
| `stream_pauses_total` | counter | `cause` (`prompt`, `slot`, `restore_ram`, `restore_ssd`, `graph`, `slow_step`, `other_steps`, `client`, `unknown`) | long pauses between two tokens of a stream, by what took the most of each (below) |
| `stream_pause_lost_seconds_total` | counter | `cause` | the time lost in them, every part under its own cause, summed over the streams |
| `stream_pause_spans_missed_total` | counter | | spans that were overwritten before a scrape read them; pauses among them are in neither figure |
| `stream_gap_seconds` | histogram | `streams` (`1`, `2`, `4`, `8`, `16`) | time between two pieces of text of a stream, by how many streams decoded with it, at most (below) |
| `stream_piece_tokens_total` | counter | `streams` | tokens of the pieces that ended these gaps: ÷ `stream_gap_seconds_count` it is the tokens per piece |
| `stream_gap_max_seconds` | gauge | `streams` | the longest of these gaps in the last five minutes |
| `stream_fairness_ratio` | histogram | `streams` | tokens of the slowest stream ÷ those of the median one, once for every ten seconds that two streams or more wrote together (below) |
| `tpot_seconds` | histogram | | per-request mean time per output token after the first |
| `sse_event_gap_seconds` | histogram | | server-side gap between SSE events |
| `request_seconds` | histogram | | admission to finish |
| `decode_step_seconds`, `batch_step_seconds` | histogram | | one slot's decode step; the decode steps of one tick over all decoding slots, without the tick's prefill pass |
| `decode_tokens_per_second` | gauge | | last finished request, decode only |
| `prefill_tokens_per_second` | gauge | | last finished request |
| `decode_step_by_shape_seconds` | histogram | `streams`, `k`, `source` (`none`, `mtp`, `lookup`, `prediction`, `forced`) | `decode_step_seconds` by the decoding slots of the tick, the drafts in the window and who proposed them; shapes that ran |
| `draft_tokens_total`, `draft_tokens_accepted_total` | counter | `streams`, `k`, `source`, `position` (`0` … `6`) | drafts verified, and those accepted, from any source |
| `mtp_drafted_total` | counter | `position` (`0` … `6`) | drafts of the MTP drafter verified |
| `mtp_accepted_total` | counter | `position` (`0` … `6`) | those accepted |
| `mean_accepted_tokens` | gauge | | `mean_a` counts tokens emitted per decode step after the first-token step. A matched stop token counts once and ends the window without a bonus token. |
| `router_routes_total`, `router_rows_total` | counter | | of the trunk's routers in decode steps; rows are rows of the steps × MoE blocks. Mean active k = routes ÷ rows |
| `head_steps_total` | counter | `mode` (`screen`, `full`) | |
| `head_rescore_candidates_total` | counter | | candidates sent to the exact rescore |
| `head_screen_fallback_total` | counter | `reason` (`overflow`, `audit`) | screened steps finished from the full head |
| `head_audits_total` | counter | | screened steps checked against the full head (`--head-audit`) |
| `head_audit_disagreements_total` | counter | | audited steps whose tokens the full head does not sample |
| `sampler_steps_total` | counter | `site` (`graph`, `host`) | |
| `constraint_redrawn_total` | counter | | tokens drawn again because a constraint did not allow the first one ([ADR-015](ADRs/ADR-015-sampling-under-a-grammar.md)) |
| `constraint_masks_total`, `constraint_mask_seconds_total` | counter | | masks made for answers that are held to something, one for each row of a step's window, and the time that took, added up over the threads that did |
| `prefix_cache_lookups_total` | counter | `result` (`miss`, `repeat`, `continuation`) | |
| `prefix_cache_read_tokens_total` | counter | `reason` (`no_checkpoint`, `evicted_slot`, `evicted_ram`, `evicted_ssd`, `differs`, `unknown`, `never_seen`) | prompt tokens that finished requests read and did not restore, by why (below) |
| `prefix_cache_losses_total` | counter | `reason` (all but `never_seen`) | finished requests that read tokens the prefix cache has or had, each under the reason that cost it the most tokens |
| `prefix_cache_hit_ratio`, `prefix_cache_token_hit_ratio` | gauge | | lookups that restored ÷ lookups; cached ÷ prompt tokens |
| `prefix_cache_restored_tokens_total` | counter | | |
| `prefix_cache_recomputed_tokens_total` | counter | | tail recompute |
| `ram_tier_budget_bytes`, `ram_tier_used_bytes`, `ram_tier_strips`, `ram_tier_restore_points` | gauge | | with `--ram-tier`: its budget, and what it holds |
| `ram_tier_restores_total`, `ram_tier_restored_tokens_total` | counter | | requests that resumed from the RAM tier; the tokens it saved them beyond what a slot would have |
| `ram_tier_saved_total`, `ram_tier_evicted_total`, `ram_tier_refused_total` | counter | | restore points it took over from slots, gave up, and did not take over |
| `ssd_prefix_cache_*` | both | | with `--ssd-cache`: what is on the drive, what was read and written, and what went wrong; every series is in [ADR-008](ADRs/ADR-008-ssd-prefix-cache.md), "Telemetry" |
| `tool_call_invalid_json_total` | counter | | |
| `device_errors_total` | counter | | requests ended by a device or numeric fault. One that is refused after it has begun, with 400 or 429, is not among them |
| `numeric_faults_total` | counter | | of these, the ones that got 500 `numeric_fault` |
| `kv_out_of_memory_total` | counter | | requests that got 429 `memory_full` because the device had no memory for their KV rows (`--on-demand-kv`). The engine and the other requests go on |
| `panics_total` | counter | `where` (`engine`, `http`, `background`) | bugs of the server: 0 as long as there are none. A picture whose decoder panics is a damaged file, refused with 400 (§6.16), and not among them |

Histogram buckets. **Step-class** (`itl`, `tpot`, `decode_step`, `decode_step_by_shape`, `batch_step`,
`sse_event_gap`): 0.00005 s, then 100 µs apart to 0.001 s, 500 µs to 0.015 s, 1 ms to 0.04 s, 2 ms to 0.1 s,
10 ms to 0.15 s and coarser up to 1 s. From 5 to 150 ms no bucket is wider than a tenth of its lower bound: a
step takes ≈ 18 ms with one stream and ≈ 44 ms with eight, and one 10 % slower must be counted in another bucket.
**Latency-class** (`ttft`, `queue_wait`, `restore`, `prefill_chunk`, `prefill`, `request`): 100 µs to 60 s, with 0.234 and 0.369 s as
explicit bounds (the Spark A Track 1 repeat-TTFT figures). Exact bounds are in
`sparkplug-core::telemetry::hist`; the quantiles that `bench` and `run` report are exact
nearest-rank quantiles of the recorded samples, not bucket interpolations.

**Smoothness.** A step gives a stream one *piece* of text: one token, or up to eight where drafts were accepted. The
client sees pieces, so what is measured is the time between two pieces and the tokens in one, never a time per token
that nobody waited for. The gap runs from the end of one step to the end of the next in which the stream took part. It
stands under the number of streams that decoded in the round that ended it: 1, 2, 3 or 4, 5 to 8, 9 to 16. The time
to the first token is not a gap. What the server holds back afterwards (an incomplete character, the beginning of a tool
call) is only in `sse_event_gap_seconds`.

`stream_fairness_ratio` compares streams that ran together. For every ten seconds of the engine's clock it takes the
streams that had begun before, had not ended, got at least one token and never had to wait for their client. If they are
two or more, it is the tokens of the slowest ÷ those of the median one, which for an even number is the mean of the two in
the middle: 1 if all wrote alike, 0.5 if the slowest got half. Streams whose drafts are accepted more often write more
tokens in as many steps, so with drafts the figure is below 1 also where the engine treats all alike.

These series have five classes whatever the load, 226 lines of the page altogether, and are worked out from the spans like the
pauses below, with the same limit: spans that nobody read in time are missing.

**Pauses.** A *gap* is the time from the end of the step that made a stream's last token to the end of the step that
makes its next one; a step that emits several tokens ends one gap. What a stream's own step usually takes (the median
of the last 15 programs with as many entries and rows) is no loss; the rest of the gap is *lost*. A **long pause** is
a gap of 0.1 s or more of which at least half is lost. The wait after a stream's last token is none, however the request
ended: also if it was refused while it ran (`rejected`). Lost time is divided by what the engine did in it:

| `cause` | The engine |
|---|---|
| `prompt` | read prompts of other requests, or had the image encoder at their pictures |
| `slot` | gave a request a slot: the look-up, a copy within the slots, saving what the slot held |
| `restore_ram`, `restore_ssd` | the same, and brought the prefix back from the RAM tier or the SSD |
| `graph` | captured a step program as a graph, which happens once for each |
| `slow_step` | needed longer for a step than its shape usually takes |
| `other_steps` | ran the usual steps of streams in other programs |
| `client` | left the stream out because its client had not read what was there; then the whole loss counts here |
| `unknown` | did something that no span covers: the end of another request, memory for a slot, the machine's own scheduling |

Two streams that wait for the same prompt lose its time twice. The figures are worked out from the span ring when the
page is asked for, not on the engine's thread. The ring holds 16,384 spans: about 70 s of eight streams at 25 steps a
second. A server that is scraped less often than that, or for the first time after a while, misses pauses and says how
many spans it missed. A scrape every 15 s, as in deploy/observability, misses none.

**Why a prompt was read.** `prefix_cache_lookups_total` says whether a request resumed from cached state. Of the tokens
that it read all the same, the prefix cache tells apart, in this order from the front of the prompt:

| `reason` | The tokens |
|---|---|
| `no_checkpoint` | are cached, and come after the last point where the request can resume: up to 63 tokens at every turn of a hybrid model. Also state that a request with drafts cannot use because it lacks the drafter's rows, and state on the SSD that is not worth the read or could not be read |
| `evicted_ssd`, `evicted_ram`, `evicted_slot` | were cached, and that place gave them up last. A slot gives up what it holds for another conversation, and the end of a conversation when a request goes back to an earlier point of it. Which text goes first is a matter of its last use and of the hints of §6.1; the reason is the place, whatever the hints said |
| `differs` | come after position *N*, where the prompt leaves the closest cached text, which goes on with something else |
| `never_seen` | come after everything that was ever cached for such a beginning since the server started. This is new text and no loss |
| `unknown` | may have been cached once. Of what is evicted, only fingerprints stay, so it is not known what else began like it; and a fingerprint may have made room for a later one |

The sum is the prompt without its restored part and without its last token, which is always computed. A request with the
cache off is not counted, and neither is one that was refused, before it began or while it ran: its `cache_loss` is
`null`, and what it read is cached for the same prompt sent again. What is or was cached and shares less than 64 tokens
after the last multiple of 64 with the prompt does not show, unless it ended there; what is only on the SSD shows in
whole strips of 64 tokens, so that *N* may be up to 63 too small. A conversation with a changed beginning and a new one
behind the same system prompt look alike: both are `differs`, at the *N* that says where. If *N* is below 64, the few
tokens in common are the chat template's, and the prompt counts as new text; unless the cached text has the same tokens
from 64 to 127, as after a change that keeps the length. So a date of another length in the first 64 tokens passes for
new text.

The record of a request (`--trace-out`) has it as `cache_loss`, `null` if nothing but the last token was read:
`{"reason": "differs", "at": 500, "tokens": {"no_checkpoint": 52, "differs": 569}}`. `reason` is the one with the most tokens,
`never_seen` only if there is no other, and `at` is *N*, the first position that no cached text had. The `restore` span has
`loss`, `loss_at` and `loss_tokens` for a request that lost something, and the page of the request shows them. No text and no
token is kept for this: a fingerprint is 28 bits of a hash that begins with a random number of the process, in a table of
4 MB (another 4 MB with an SSD prefix cache) that is not written anywhere.

**Over the hours.** Whether the server still writes as it did at first is only to be seen at the same shape: so many streams,
and windows with room for so many drafts (*K*). From these series, hold an hour of `decode_step_by_shape_seconds` and of
`stream_gap_seconds` against an earlier one (`offset 1d`), as far back as Prometheus keeps its data. The live figures of
`--dashboard` (§6.15) need no Prometheus. They divide the time since the server started into periods of ten minutes. For each shape
whose steps took ten seconds of a period or more, a period has the tokens of all streams ÷ the time in these steps, and
p50 and p99 of the gap between two pieces, right within 1 %. Steps that captured a graph are left out. `latency.stability` of a
frame then has for each shape, from its second period on, each figure in its first period (`first`) and its latest (`now`),
`change` (`now ÷ first − 1`) and `spread` ((highest − lowest) ÷ median) of the periods of the last 24 hours. So it looks back to
the start of the server for the comparison, 24 hours for the spread, and never past a restart. It has the eight shapes
with the most periods.

The acceptance rate (`mtp_accepted_total ÷ mtp_drafted_total`), the mean active k and the cached-token
ratio are the three numbers the study had to dig out of the baseline's counters to explain its
throughput `[STUDY §1.7, §3.2, §3.6, §4.2]`; here they are first-class. A Grafana dashboard and alert rules
for these series are in [deploy/observability](../deploy/observability/README.md).

### 6.9 Errors

```json
{"error": {"message": "prompt is 140213 tokens; the context limit is 131072", "type": "invalid_request_error",
           "param": "messages", "code": "context_length_exceeded"}}
```

| HTTP | `type` | `code` | When |
|---:|---|---|---|
| 400 | `invalid_request_error` | `invalid_json` | body is not JSON, or breaks off before its end |
| 400 | `invalid_request_error` | `invalid_value` | a field has the wrong type or range (`param` names it). Without a `param`: the model has no token for what the answer is held to, which can show in the middle of a stream |
| 400 | `invalid_request_error` | `unsupported_parameter` | a field, or a value of one, that the server does not implement, such as a schema with a keyword it cannot enforce; unknown field with `--strict-requests` |
| 400 | `invalid_request_error` | `unsupported_content` | audio or file content part, or a picture that the server does not take: any without `--vision`, and with it one behind a URL, in another file format or in another place (§6.16) |
| 400 | `invalid_request_error` | `context_length_exceeded` | rendered prompt does not fit; one whose length alone says so is not tokenised, and the message then gives the fewest tokens it can be (`prompt is at least … tokens`) |
| 401 | `authentication_error` | `invalid_api_key` | missing or wrong bearer token |
| 404 | `invalid_request_error` | `model_not_found` | `model` is not a served name |
| 404 | `invalid_request_error` | `not_found` | unknown path |
| 404 | `invalid_request_error` | `no_self_check` | `POST /selfcheck` of a server without known answers |
| 405 | `invalid_request_error` | `method_not_supported` | the path is known, the method is not one it has; `Allow` names those |
| 408 | `invalid_request_error` | `request_timeout` | the client stopped in the middle of its request for `--client-timeout` seconds; the connection is closed. Also a body that goes on although there is no room for more of it (`--max-body-bytes`), and needs longer than that for its rest, or than 30 s where `--client-timeout` is 0 |
| 413 | `invalid_request_error` | `request_too_large` | body exceeds `--max-body-bytes`; it is not read, and the connection is closed |
| 429 | `rate_limit_error` | `queue_full` | FIFO queue full; `Retry-After: 1` |
| 429 | `rate_limit_error` | `memory_full` | the machine has no memory for the request's KV rows, state ring and checkpoints (`--memory-reserve`, reference backend only), or the device has none for its KV rows (`--on-demand-kv`; the request may have begun, and ends alone), or the pictures of other requests take all the room there is for them (§6.16); `Retry-After: 5` |
| 500 | `server_error` | `internal_error` | bug |
| 500 | `server_error` | `numeric_fault` | the logits of this request were not numbers. It ends alone: the server goes on, and checks its known answers at once (`--self-check`). The fourth within 5 minutes ends the server like a `device_fault` |
| 500 | `server_error` | `device_fault` | CUDA fault, or an engine that hangs, fails or gives wrong answers; the server then exits with code 9 |
| 500 | `server_error` | `self_check_failed` | `POST /selfcheck` found a wrong answer; the server then exits with code 9 |
| 503 | `server_error` | `not_ready` / `shutting_down` | engine `Starting` / `Draining`; `Retry-After: 5` |
| 503 | `server_error` | `queue_timeout` | the request waited longer for a slot than `--queue-timeout` allows; `Retry-After: 5` |

On `/v1/chat/completions`, `/v1/responses` and `/v1/messages`, the optional request header
`x-sparkplug-size-errors: compact` adds `Input too large. ` at the start of the error message when the body exceeds
`--max-body-bytes`. Send the header once. Other values and repeated headers have no effect. The server still refuses
the whole request with 413 and closes the connection. The byte limit, error type and any error code stay the same.
Only the client can shorten the conversation and retry. Counting tokens and all other errors are unaffected.

### 6.10 `POST /v1/completions`

A text goes on. Sampling, `stop`, `ignore_eos`, `seed`, `stream`, `stream_options`, `logit_bias`, the penalties,
`x_mtp_k`, `x_cache` and the fields about keeping its state are those of §6.1; there is no reasoning and there are no tool calls, and
control tokens are left out of the text. The rest:

| Field | Type | Notes |
|---|---|---|
| `prompt` | string, array of token ids, or an array of either | required, not empty. Each prompt gets `n` answers, in the order of the prompts |
| `max_tokens` | integer | default 16, as at OpenAI. 0 with `echo` and `logprobs` only: how likely the prompt is, and no answer |
| `n`, `best_of` | integer 1–128 | `best_of` answers are generated per prompt and the `n` likeliest per token returned; not more than `n` with `stream`. A request can have 2,048 answers |
| `logprobs` | integer 0–20 | the columns `tokens`, `token_logprobs`, `top_logprobs`, `text_offset`. The sampled token is always among the alternatives, and one that is no text by itself is `bytes:\xc3` |
| `echo` | boolean | the answers begin with the prompt. With `logprobs` its tokens are listed as well, before those of the answer; the first one's `token_logprobs` and `top_logprobs` are `null`. `ignore_eos` is about the answer behind it |
| `add_special_tokens` | boolean | extension, default true: a text gets the token in front that every text of the model begins with |
| `x_require_prompt_scores` | boolean | extension, default false: with `echo` and `logprobs`, a prompt that cannot be listed to its end fails the request |
| `suffix` | string | refused unless empty |
| `response_format` | object | refused unless `{"type":"text"}`: chats and responses can be held to a format (§6.5) |

The answer is a `text_completion` with `choices[].{index, text, logprobs, finish_reason}` and `usage`; a
stream is chunks of the same shape and ends with `data: [DONE]`.

The log-probabilities of a prompt take about as long as an answer of its length with every draft right: the
engine reads the first token and is made to say the others, in windows of its largest K, for each of the
`n` answers anew. Nothing of such a prompt comes from the cache, and the penalties count its tokens as said.
Set `x_output_penalties_only: true` to count only the continuation for presence and frequency penalties.
Repetition still applies to both prompt and continuation. This option is off by default and can change the answer.
A prompt with a token inside that ends a text is refused.

With `max_tokens: 0`, the host can use the supplied token IDs directly in a full window. It computes the
same model log-probabilities and alternatives. Those windows add no masks or redraws to the constraint counters.

With `--kv-pool` other requests can have the pages that the rest of such a prompt needs. Its list then ends early
with `finish_reason: "length"`: `logprobs.tokens` has fewer entries than the prompt has tokens, and `best_of` can
choose that answer. With `x_require_prompt_scores: true` the whole request fails instead, with 429 `memory_full`
and `Retry-After: 5`, or with that as the last event of a stream: send its prompts one by one, or later.

A control token spelled in a prompt is ordinary text to a Mistral model, as in `mistral_common`: send
token ids. The tokenizers of Qwen4 and Muse-Glimmer take the names for the tokens, and so does the
server for them.

### 6.11 `POST /v1/responses`

A conversation as items instead of messages. The request becomes a chat, so its prompt, checks,
sampling, cache and usage are those of §6.1 and §6.4.

| Field | Notes |
|---|---|
| `input` | required: a string, which is a user message, or an array of items |
| `instructions` | the first system message |
| `max_output_tokens` | the budget, reasoning included |
| `tools`, `tool_choice` | functions, in this endpoint's flat form: `{"type":"function","name":…,"parameters":…,"strict":…}`. Without `strict` a tool is not held to its parameters, unlike at OpenAI. A `{"type":"namespace","name":…,"description":…,"tools":[…]}` holds functions too, see below |
| `text.format` | as `response_format` in §6.1, in this endpoint's flat form: `{"type":"json_schema","name":…,"schema":…,"strict":…}` |
| `parallel_tool_calls` | as in §6.1 |
| `reasoning.effort` | as `reasoning_effort` in §6.1. `reasoning.summary` is accepted; there are no summaries |
| `include`, `top_logprobs` | log-probabilities of the tokens of the texts with `"message.output_text.logprobs"`; the other values of OpenAI's list are accepted and have no effect |
| sampling, `stream`, `metadata`, `user`, `stop`, `ignore_eos`, `seed`, `x_mtp_k`, `x_cache`, … | as in §6.1 |
| `prompt_cache_key`, `prompt_cache_retention` | as in §6.1; the response repeats the key |
| `x_resume_items` | extension, default false: the items of an answer that was cut go on exactly where it was, see below |
| `store`, `service_tier`, `text.verbosity`, `safety_identifier`, `max_tool_calls` | accepted without effect; `store` is always `false` in the answer |

**Items in**: `message` (roles `user`, `system`, `developer`, `assistant`), `reasoning`,
`function_call`, `function_call_output`. Reasoning, a message and calls that follow each other are one
message of the assistant.
**Items out**: `reasoning` with its text in the open (`reasoning_text`), `message`, `function_call`, in
the order they were generated. What a client gets it can send back as it is.

**Namespaces.** The model knows a function `f` of the namespace `ns` as `ns__f`, always, whatever the other tools are
called. The description of the namespace comes before that of its first function. A call has `"name": "f"` and
`"namespace": "ns"`, in the answer and in `input`. `tool_choice` names the function `ns__f`. So a request with this
function and another one that would be `ns__f` too, a plain function or `b__c` in `a` beside `c` in `a__b`, is refused with
400 `invalid_value`, which names both and their places.

**An output without a call.** A `function_call_output` without `call_id` has a `name` (and a `namespace`): the client ran
the function by itself. The model reads it as the result of a call without arguments.

**Refused by name** (400 `unsupported_parameter`): `previous_response_id`, `conversation`, `prompt`,
`background: true` and items of type `item_reference`, since the server keeps nothing between requests;
tools other than functions and namespaces of them, which it would have to run itself (`web_search`, …); `truncation: "auto"`.

`status` is `completed`, or `incomplete` with `incomplete_details.reason` `max_output_tokens` when the
budget or the context ended the answer; its last item is then `incomplete` too. A text or reasoning of the
assistant at the end of `input` is continued (Mistral's format only), whatever its `status`: a client whose stream broke
off sends back the items it has whole and asks for the rest.

With `x_resume_items: true` nothing is lost where an answer is cut more than once, or right behind its reasoning
(Mistral's format only). A thought that the model has closed is `completed`, though the response is `incomplete`: sent
back, it is not opened again, and what follows is the answer. In `input`, a text or a reasoning directly behind an item
of its kind that is `incomplete` or `in_progress` is the rest of that item, with nothing between the two. Without the
option they are two messages with a blank line between them, which a string of a JSON answer cannot have in it. The
option can change the answer; send it with the first request and with those that go on.

Every `function_call` needs its `function_call_output` before the assistant goes on, also at the end of `input` (Mistral's
format only). Without it the answer is 400, in OpenAI's words: `No tool output found for function call c1.`

A stream is events with a name and a `sequence_number`, and no `[DONE]`:

```
response.created, response.in_progress
response.output_item.added                      for each item, in order
  response.content_part.added                   reasoning and messages
  response.reasoning_text.delta …, .done    or  response.output_text.delta …, .done
  response.content_part.done
  response.function_call_arguments.delta …, .done                       calls
response.output_item.done
response.completed | response.incomplete | response.failed              the whole response
```

The stream has begun with 200, so `response.error.code` of `response.failed` says what went wrong: `memory_full` (§6.9)
if there was no memory for the request, which can be sent again after a while; `invalid_value` if the model has no token
for what the answer is held to; `server_error` for everything else.

### 6.12 `POST /tokenize`, `POST /detokenize`

In the shapes of vLLM's endpoints. `/tokenize` takes `{"prompt": "…"}` (with `add_special_tokens`,
default true), or the body of a chat request as it is, and returns `{"count", "max_model_len", "tokens",
"token_strs"}`; `return_token_strs: true` fills the last. A conversation is laid out by the code of the
chat endpoint, and what that refuses in it is refused here. A prompt may be longer than the context.
`/detokenize` takes `{"tokens": […]}` and returns `{"prompt": "…"}`, control tokens by name. Neither
waits for the engine.

---

### 6.13 `POST /selfcheck`

Asks the engine for the known answers of `--self-check`, one after the other and beside the other requests, and
waits for them. The body is ignored. The API key is needed as for `/v1/*`.

```json
{"status": "passed", "prompts": 6, "tokens": 288, "seconds": 5.1}
```

404 `no_self_check`: the server has no known answers. 500 `self_check_failed`: an answer is wrong; the message names
the prompt and the first token that differs, the open requests get 500 `device_fault`, and the server exits with
code 9. 503 `shutting_down`: the server drains. With `--ssd-cache` it checks itself once more before it ends, when it
has saved the conversations (§1.3). One check runs at a time: whoever asks while one runs waits for a turn.

### 6.14 `POST /v1/messages`, `POST /v1/messages/count_tokens`

Anthropic's Messages API, so that Claude Code and the Anthropic SDKs can use the server as it is. The request becomes a
chat: its prompt, checks, sampling, parser and cache are those of §6.1, §6.4 and §6.5. The server runs no tools and keeps
no conversation.

**Headers.** `anthropic-version` is required: `2023-06-01` or `2026-10-21`, answered in the same way. With `--api-key`
the key comes as `x-api-key: KEY` or as `Authorization: Bearer KEY`, on these two paths only. On `/v1/messages`, include
`thinking-token-count-2026-05-13` in `anthropic-beta` to request `usage.output_tokens_details.thinking_tokens`.
The server reads comma-separated names and repeated headers. It ignores other beta names. The count is part of
`output_tokens` and includes the thinking delimiters the model generated. It appears only on the whole answer or
the final `message_delta` of a stream, including when the count is zero.
The optional headers below select per-turn effort or enable Pi tool changes.

| Field | Notes |
|---|---|
| `model` | required, a served name (§6.6); Claude Code has to be told one, see below |
| `max_tokens` | required, ≥ 1; the budget, thinking included. `count_tokens` does not need it |
| `messages` | required, not empty; `role` is `user` or `assistant`, `content` a string or blocks. A last message of the assistant is gone on with (Mistral's format only). A `system` message (text or, with the option below, tool changes) may stand anywhere but first, as Claude Code sends them; in Mistral's format it becomes a text of the user's side between `<system-reminder>` marks, and so it cannot stand between a `tool_use` and its `tool_result` there |
| `system` | a string, or `text` blocks |
| blocks of the user | `text`; `image` with `serve --vision` (§6.16): `"source": {"type": "base64", "media_type": …, "data": …}`; `tool_result` (`tool_use_id`, `content` as a string or `text` and `tool_reference` blocks, with `serve --vision` also `image`; `is_error`), which come before the texts of their message and answer calls of the message before, all of them (Mistral's format only). An error result reaches the model as text that begins with `Error` |
| blocks of the assistant | `text`; `tool_use` (`id`, `name`, `input` as an object); `thinking` (`thinking`; the `signature` is not checked, and an empty block is left out) |
| `tools` | tools of the client: `name`, `input_schema`, `description`, `strict` (§6.1), `defer_loading` (see below), with or without `"type": "custom"`. Two of one name are refused with 400 `invalid_value`, as at Anthropic |
| `tool_choice` | `auto`, `any` (the chat's `required`), `tool` with a `name`, `none`; `disable_parallel_tool_use: true` is `parallel_tool_calls: false` |
| `thinking` | an effort, since the model has no budget of tokens to think with. Absent or `disabled`: `reasoning_effort` `none`, whatever `--default-reasoning-effort` says; Muse-Glimmer always thinks, so there it is `low`. In Mistral's format `none` only leaves the effort out of the prompt: NemoChonk-Nano may think all the same, and then the answer has the `thinking` block. With `serve --effort-none hold` it does not think (§6.4). `adaptive`: the default. `enabled` with `budget_tokens` (≥ 1024 and below `max_tokens`): `low` below 4,096 tokens, `high` below 32,768, else `max`. `output_config.effort` decides instead where thinking is on. An effort that the model's format does not have becomes the nearest: `medium` is `low` except with Muse-Glimmer; `xhigh` is `max` in Mistral's format, `max` is `xhigh` in the other two. `display` is ignored: the thinking is always there in full |
| `output_config.format` | `{"type": "json_schema", "schema": …}`: `response_format` of §6.1 with `strict: true` |
| `stop_sequences` | at most 1,024 strings, none empty |
| `temperature`, `top_p`, `top_k`, `stream` | as in §6.1, on both versions |
| `metadata` | `user_id` must be a string: the group whose requests share one allowance in the cache, as `prompt_cache_key` in §6.1 |
| `cache_control` | at the top, on a `system` block, a tool, or a block of a message: `{"type": "ephemeral"}` with a `ttl` of `"5m"` or `"1h"`; anything else is refused. See below |
| `seed`, `min_p`, `x_cache`, `x_cache_ttl_s`, `x_cache_priority`, `prompt_cache_key`, `x_mtp_k`, `ignore_eos`, `logit_bias`, the penalties | Sparkplug's own, as in §6.1. A lifetime or key said here wins over `cache_control` and `metadata.user_id`; `x_cache_ttl_s: 0` takes a mark back |

**Per-turn effort for NemoChonk-Nano.** This can change the answer and is off by default. On both paths, send a single
`x-sparkplug-turn-effort: true` and include `mid-conversation-output-config-2026-07-01` in `anthropic-beta`
with `"thinking": {"type": "adaptive"}`. Only then does a message like this change the effort.

```json
{"role": "system", "content": [], "output_config": {"effort": "high"}}
```

Use the same levels as at the top of the request. The marker must come after the first message and have an empty
content array and only `effort` in `output_config`. A change directly after fresh user input applies to the reply
to that input. Otherwise it waits for the next fresh user input. A user message containing only tool results continues
the previous turn. Until a change takes effect the top-level setting applies. The last active change wins.
The server writes the selected effort once at the front of the prompt. Changing it can reduce prefix cache reuse.
Thinking signatures and `block_binding` are not checked.

**Refused with 400, by type and place** (`` `messages[0].content[1]` is of type "image": … ``), never left out: `image`
without `--vision`, in `system` and in a `tool_result`,
`document`, `container_upload`, `search_result`, `redacted_thinking`, `server_tool_use`, every `…_tool_result` of a server
tool, the MCP blocks, a `text` with `citations`, and block types the server does not know. Tools with another `type` than
`custom` (`web_search_…`, `bash_…`, `text_editor_…`, `code_execution_…`, `computer_…`): the server has none of Anthropic's.
`mcp_servers`, `container`, `thread`, OpenAI's `stop`, and `output_format`, which is `output_config.format` now. Other fields it does not know (`context_management`,
`service_tier`) are ignored; at the top of a request `--strict-requests` refuses them, and with
them Claude Code.

**Tools that are found.** A tool with `defer_loading: true` is not in the prompt until a `tool_result` has a block
`{"type": "tool_reference", "tool_name": …}`: the model reads the definition of the tool there, and all of the prompt before
it stays as the cache has it. One tool at least is without `defer_loading`, and a reference is to a tool in `tools`; both are
a 400 otherwise, as at Anthropic. That is for a client with a search of its own, such as Claude Code: Anthropic's
`tool_search_tool_…` runs on its servers, and is refused like the others. In other chat formats than Mistral's all tools are
at the top of the prompt, and those that a reference names are there twice.

**Changing tools during a conversation.** On NemoChonk-Nano, send a single `x-sparkplug-tool-changes: true`
header on both generation and counting requests. By default the server refuses these blocks. The option changes
the prompt and can change the answer. Keep the initial `tools` list and replay each change where it happened
in `messages`. Start with at least one real active tool. A list containing only Pi's placeholder or only deferred
tools cannot start the conversation. For example, after a read, add this message to make a client function available.

```json
{"role": "system", "content": [
  {"type": "tool_addition", "tool": {"type": "tool_definition",
   "definition": {"name": "edit", "input_schema": {"type": "object"}}}}
]}
```

Later, withdraw it by name.

```json
{"role": "system", "content": [
  {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "edit"}}
]}
```

The server renders these blocks in order with any `text` in the same `<system-reminder>`. Earlier definitions
stay in place, so the prefix through the read can still match. Each call ID must be unique and have exactly one result.
Results can arrive in a different order within a batch. Finish every pending result before a change.
Add only client functions by value without `defer_loading: true`. A name must be free, and only an active tool
can be removed. Use null or omit the wrapper's `name` on an addition and `definition` on a removal.
Pi's deferred `__pi_deferred_placeholder__` is never available. The changes cannot be combined
with `tool_choice` of type `none`, which would hide the initial declarations.

Forced calls and constrained tool names use the active set. A forced call to a removed tool fails.
With unconstrained `auto` the model can still write any name (§6.5). Report an unavailable call with `is_error: true`
and a plain result. A successful result must belong to a tool that was active when called. Only a successful result
from such a call may load a deferred tool via `tool_reference`. Counting applies the same history rules.

**The answer.**

```json
{"id": "msg_…", "type": "message", "role": "assistant", "model": "nemochonk-nano",
 "content": [{"type": "thinking", "thinking": "…", "signature": "sparkplug-unsigned"},
             {"type": "text", "text": "…"},
             {"type": "tool_use", "id": "a1B2c3D4e", "name": "get_weather", "input": {"city": "Paris"}}],
 "stop_reason": "tool_use", "stop_sequence": null,
 "usage": {"input_tokens": 0, "cache_creation_input_tokens": 212, "cache_read_input_tokens": 9480, "output_tokens": 57}}
```

Blocks come in the order the model wrote them. Nothing is signed: `signature` is always the same word. The `id` of a
`tool_use` is that of a call in §6.5, nine characters without a `toolu_` prefix. Arguments that are no JSON object come as
`{"_invalid_json": "<what the model wrote>"}`. `stop_reason` is `stop_sequence` (with the one that matched),
`max_tokens`, `model_context_window_exceeded`, `tool_use`, or `end_turn`. A matched stop sequence comes first. If a
limit cuts the answer short, the reason takes precedence over `tool_use` because the last call may be incomplete.
Spending the budget gives `max_tokens`, including when the context ends at the same time. Reaching the context limit
earlier gives `model_context_window_exceeded`. This includes running out of shared pages (`--kv-pool`) while other
requests hold them, even if the requested budget fit at the start. The same rules apply to the final `message_delta`
in a stream. Asking for more tokens than fit is allowed.

With `"stream": true` the answer is the API's named events, and no `data: [DONE]`: `message_start` once the prompt is
read (with the usage of the prompt), then per block `content_block_start`, `content_block_delta` (`thinking_delta` and a
last `signature_delta`, `text_delta`, `input_json_delta`) and `content_block_stop`, then `message_delta` with
`stop_reason`, `stop_sequence` and `usage.output_tokens`, then `message_stop`. While the request waits for its first
token, `event: ping` takes the place of the comment of §6.3. An error in the middle is a last
`event: error`, at once: the block that is open gets no `content_block_stop`, and there is no `message_delta` or
`message_stop`. Anthropic's documentation does not say whether an open block is closed first; its SDKs raise the error
where it stands and read no further.

**The cache.** The prefix cache works without `cache_control`: every request leaves its prompt in its slot (unless
`x_cache` says otherwise) and the next one goes on from the longest prefix of which a slot has a checkpoint: the end of a
turn, or a multiple of `--anchor-interval`. `cache_read_input_tokens` is what
came from it. The rest of the prompt is `cache_creation_input_tokens` if the request has a `cache_control` anywhere and
stores its prompt, else `input_tokens`; the three add up to the tokens of the prompt. Where a `cache_control` stands changes nothing: the server keeps whole prompts.

**What `cache_control` keeps.** For its `ttl` after the request has ended, five minutes or an hour, the state of the
request is given up after that of requests that ask for nothing (§6.1, "Keeping the state of a conversation that
waits", with priority `normal`). The longest `ttl` in the request counts, `--cache-retention-max` cuts it, and all
requests of one `metadata.user_id` keep half of the slots at most. A request without `cache_control` asks for nothing.

Claude Code marks every request alike, those of its sub-agents too, with one `user_id` for all. If all marks counted,
the conversation that waits for its sub-agents would still be the first to go. So the marks of a request with the
header `x-claude-code-agent-id` keep nothing; its state goes by its last use. Claude Code sends that header by itself,
and [its gateway guide](https://code.claude.com/docs/en/llm-gateway-protocol) says that only the requests of
sub-agents have it. What follows from that:

- The main conversation keeps its slot while its sub-agents run, as long as its next request comes within the `ttl` and
  there is another idle slot to take. The default is five minutes; for longer waits set `ENABLE_PROMPT_CACHING_1H=1` for Claude Code.
- That is so for a sub-agent with a prompt of its own. One that begins with the whole main conversation goes on in that
  conversation's slot: the hint ends there, and so do the checkpoints behind the point where the two part. With
  `--fork-sub-agents` it takes another idle slot instead, as long as the hint holds, if the checkpoint and the pages (`--kv-pool`)
  it needs there are free or belong to conversations that are given up before the main one. With `--on-demand-kv` the memory
  has to be free. Use it with `--kv-pool`: without, the conversation that waits holds a slot that its sub-agents would have
  had, and they may read more again than it saves.
- Its sub-agents are not protected, neither from one another nor from other clients.
- Requests of Claude Code that are not a sub-agent's and are marked count as the main conversation's.
- A proxy in between has to pass the header on. Without it, and with other clients that mark sub-agents and main
  conversation alike, the order among them is that of last use. Such a client can say `x_cache_priority` or
  `x_cache_ttl_s`.

**`count_tokens`** takes the same body and answers `{"input_tokens": N}`: the prompt laid out and tokenised as
`/v1/messages` does it, however long, with nothing generated.

**Errors** have the API's envelope on both paths, with the messages of §6.9. Four are in Anthropic's words, which Claude Code
reads. After `prompt is too long: 140213 tokens > 131072 maximum` it sums its conversation up. For a `tool_use` without its
`tool_result`, a `tool_result` without its `tool_use`, and an `id` that is there twice it says what is wrong with the
conversation.

```json
{"type": "error", "error": {"type": "invalid_request_error", "message": "`max_tokens` is required"}}
```

| HTTP | `error.type` | §6.9 |
|---:|---|---|
| 400, 405, 408 | `invalid_request_error` | the same statuses; also a missing or unknown `anthropic-version` |
| 401 | `authentication_error` | `invalid_api_key` |
| 404 | `not_found_error` | `model_not_found` |
| 413 | `request_too_large` | `request_too_large` |
| 429 | `rate_limit_error` | `queue_full`, `memory_full`, with their `Retry-After` |
| 500 | `api_error` | every 500 |
| 529 | `overloaded_error` | the 503s: `not_ready`, `shutting_down`, `queue_timeout`, with their `Retry-After` |

A path below `/v1/messages` that the server does not have (`/v1/messages/batches`) is a 404 of §6.9.

### 6.15 The live page: `serve --dashboard`

Off by default: without the flag every path here is a 404 `not_found`, and the server has no thread and no series for it. All
routes are `GET`, and none changes anything. No answer has a prompt, an output or a token id in it; a request is a number, its
counts and its times.

| Path | Answer |
|---|---|
| `/dashboard` | the page, with `/dashboard/app.js`, `/dashboard/charts.js` and `/dashboard/app.css`. It needs nothing from elsewhere, and asks for the key if the server has one |
| `/v1/telemetry/snapshot` | everything there is to know now, as JSON: load, speed, latency, pauses, requests, memory, warnings, and the series of `/metrics` |
| `/v1/telemetry/stream` | the same as server-sent events: `hello` (a snapshot), then `frame` up to four times a second (`?hz=1` to `4`), `series`, `anomaly`, `done` for a request that has ended, and `bye` when the server ends |
| `/v1/telemetry/history` | the last ten minutes by the second (`?res=1s`), or the last day by the minute (`?res=1m`) |
| `/v1/telemetry/bottlenecks` | what keeps the server from being faster, worked out from its snapshot |
| `/v1/telemetry/experts` | 404: nothing counts the experts yet |
| `/debug/requests`, `/debug/requests/{id}` | the open requests and the last 256; one of them with what the engine did for it |
| `/debug/memory`, `/debug/anomalies` | what the memory is for; the rules for the warnings, with their limits and values of now |
| `/debug/config` | the settings in force, as the engine and the server have them, and under `flags` every flag of `serve` by its key in a configuration file (§1.1), with what it was given or its default. `null` is a flag that was not given and whose default is worked out at the start, or that has none. Of what may be a key, a path, an address or a name it says `"set"`, and nothing else |
| `/debug/bundle` | a diagnostic bundle for `doctor --bundle` (§2.1): the snapshot, the last ten minutes, the settings, `/metrics`, the last spans and what the kernel says of the machine. The report of `doctor` is not in it |
| `/readyz` | 200 or 503, and why this server should get no requests |

**Who may see it.** `/readyz` answers everybody, as `/healthz` does. The rest:

| HTTP | `code` | Refused is |
|---:|---|---|
| 403 | `other_machine` | a connection that does not come from a loopback address, and a request with `Forwarded`, `Via`, `X-Forwarded-For`, `X-Forwarded-Host` or `X-Real-IP`, which came through a proxy; unless `--dashboard-allow-other-machines` is given |
| 403 | `cross_site_request` | what another website had the browser send: `Sec-Fetch-Site: cross-site`, or an `Origin` that is not the address in `Host` |
| 403 | `host_not_allowed` | without `--api-key`: a `Host` that is a name other than `localhost`. A website can have its own name point at this machine (DNS rebinding), and would then read the figures through the browser of whoever visits it |
| 401 | `invalid_api_key` | with `--api-key`: a request for figures without it. The four files of the page have none in them, and load without |

**What viewers can cost.** At most eight streams are open at a time, and 32 other answers on their way; one more is 503
`too_many_viewers` or `too_many_answers`, with `Retry-After`. One bundle is made at a time, the next is 429 `bundle_in_progress`. The
figures are put together on a thread of their own, one answer at a time, not on those that serve the API. A viewer that reads too
slowly misses frames, and `sparkplug_dashboard_frames_skipped_total` counts them; `sparkplug_dashboard_viewers` is how many streams are
open. One that reads nothing is closed after `--client-timeout`. A server that stops says goodbye and closes what is left a quarter of a
second later.

`/metrics` has more series with the page: `sparkplug_memory_bytes`, `sparkplug_weights_component_bytes`, `sparkplug_anomaly_active`,
`sparkplug_anomalies_total`, what the GPU reports (`sparkplug_gpu_…`), and the `process_…` series that Prometheus defines.

With `--kv-pool` the page counts the pool once and not a share for each slot. It says how much of the pool is in use, how much of that
several conversations have in common and how much is kept for next turns, and since the start how many conversations were given up, how
many requests waited and how many answers ended for want of room. A queue that waits for the pool is named as one.

The limits of the warnings are estimates, and none has been held against a GPU under load. The rules for a text that repeats itself
(`output_…`) never fire: nothing gives them the tokens.

**Claude Code**: [CODING_AGENTS.md](CODING_AGENTS.md) has its variables, and what of it has been tried.

### 6.16 Pictures

With `serve --vision`, for NemoChonk-Nano and an artifact that has its image encoder (§5). A picture comes with the
request. **The server never fetches one**: a URL that is not a `data:` URL is refused with 400 `unsupported_content`, and
nothing is read from the network or a file.

| Endpoint | A picture in a message of the user, and in the result of a tool |
|---|---|
| `/v1/chat/completions`, `/tokenize` | `{"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}}`; `image_url` may be the string itself, and `detail` has no effect. Or Mistral's `{"type": "image", "image": "…"}` with the base64 alone |
| `/v1/messages`, `/v1/messages/count_tokens` | `{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "…"}}`, also in the `content` of a `tool_result` |
| `/v1/responses` | `{"type": "input_image", "image_url": "data:image/png;base64,…"}`, also in the `output` of a `function_call_output`; `detail` has no effect. One with a `file_id` is refused: the server keeps no files |

Messages of the system and of the assistant, and `/v1/completions`, have texts only. What the file is decides how it is
read, not the media type that is given: PNG and JPEG files, other kinds are refused with `unsupported_content`.
A PNG file with an alpha channel is laid on white. The orientation that a camera writes into a JPEG file is not applied.

**Limits**, each checked before the work that it limits:

| | at most | otherwise |
|---|---|---|
| pictures in a request | as many as the context has room for: 93 of the default size in 131,072 tokens | 400 `context_length_exceeded` |
| distinct image files the server has yet to see, or distinct pictures missing after engine prefix restore | `--vision-max-new-pictures`, 100 | 400 `invalid_value` |
| the files of a request together | half of `--vision-request-budget`, 256 MiB | 400 `invalid_value` |
| bytes of a file | 10 MiB, and the request within `--max-body-bytes` | 400 `invalid_value`, 413 |
| pixels of a file | 16,777,216 (4,096 x 4,096); the file says its size before its pixels | 400 `invalid_value` |
| pictures of all requests that wait or are being read | `--vision-request-budget`, 512 MiB | 429 `memory_full` |

A file that is damaged or cut off is refused with 400 `invalid_value`. The message of a refusal says which limit it was
and names the option that sets it. That of the context does not, since clients go by its words: `--max-context` does.

**Long conversations.** A client sends the whole conversation with every turn, and all of its pictures. Most of them cost
next to nothing:

- *The encoder* does not read a picture again that is in the part of the prompt that the prefix cache has, whatever
  `--vision-cache-budget` is. A conversation that goes on has one new picture a turn, or as many as the turn brings.
- *The file* is known by a digest of its base64. The size and the digest of the pixels are kept for the last 16,384
  files, so a file that comes again is not decoded: 0.7 ms instead of 32.5 ms for one of 1,036 x 1,036 pixels
  `[MEASURED-CPU]`. If the encoder needs its pixels after all, it is decoded then.
- *Memory:* a request holds the pixels of a new picture, 12 bytes each, as long as half of `--vision-request-budget` is
  enough for those of all requests. Of every other picture it holds the file. So a request within the limits always
  finds room on a server that has no other.

Before decoding any image files, the HTTP server checks the number of distinct files absent from its file cache
against `--vision-max-new-pictures`. After prefix restore, the engine counts each distinct remaining picture whose rows
the request cannot use from the row cache. With `x_cache: "bypass"`, every distinct remaining picture counts. If this
count exceeds `--vision-max-new-pictures`, the request is refused before the encoder reads a picture for it. A stream
that has begun ends with the error. The engine counts once at admission. A cached picture evicted later may need
encoding, and the encoder can read the same picture again if its rows could not be kept.

By default, an unread repeat of the picture being cached lets that picture displace any cached row. With
`--vision-cache-next-use`, a prompt that reads A, B, C, A protects B and C while storing the first A. If A repeats
immediately, that prompt has no intervening pictures to protect. Unread pictures from other active cache readers stay
protected with this option. If the remaining entries cannot free enough space, the request gets the new rows without
caching them.

**Size and tokens.** The picture is scaled as the published preprocessing does it: down until no side is longer than
1,540 pixels, and to whole tokens of 28 by 28 pixels. If it is still larger than `--vision-max-pixels`, it is scaled down
further, by the same rule with a shorter longest side. A picture of `w` by `h` tokens takes `(w + 1) · h` tokens of the
prompt: 1,406 for one of 1,036 x 1,036 pixels. They count against the context before the encoder has run, and `usage`
has them in `prompt_tokens_details.image_tokens`, a field that is there only for a prompt with a picture. Parts keep their
order, with the one exception of the reference tokenizer: a picture behind nothing but texts comes first in its message.

**Repetition penalty.** `--vision-repetition-penalty` counts marked placeholders as the single `[IMG]`
vocabulary ID in the current request's prompt, including any restored part. Multiple pictures still apply
one repetition penalty to that ID. Presence and frequency penalties count emitted tokens as before.
Picture cache eviction is controlled separately by `--vision-cache-next-use`.

**In the result of a tool.** An agent's tool for looking at a file gives the picture back as its result: Claude Code
does so when it reads a picture file, and Codex with `view_image`. The reference tokenizer lays such a result out as
it does a message of the user, texts and pictures between `[TOOL_RESULTS]` and `[/TOOL_RESULTS]`, with the same
exception for a picture behind nothing but texts. A result that says `is_error` has `Error` as a text in front of its
first part.

**With other requests.** The encoder works between the decode steps of other requests, in turns that are no longer than
the prefill pass whose place they take. Requests take turns at the encoder, a picture each, so that one with a single
picture does not wait for all of a request that has many. The prefix cache tells pictures apart by a digest of their pixels: the
next turn of a conversation finds its pictures in the cache and does not encode them again.

**Another question about the same picture.** What the encoder makes of a picture is kept in host memory, 6,144 bytes
for each image token, up to `--vision-cache-budget`. It is known by a digest of the pixels after scaling, their size
and the weights of the encoder, so the name of the file, its format and the request it came with do not matter. A
prompt that needs a picture that was kept has it copied instead of encoded, with the same tokens and
log-probabilities, and does not wait for the encoder if that is at another picture. If several requests bring the same
new picture at once, they can share the encoding when the rows are kept. A request with `x_cache: "bypass"` has its
pictures encoded and leaves nothing behind, and one with `"use_only"` takes what is there and leaves nothing.

---

## 7. Compatibility with the baseline deployment

| Aspect | Baseline (`f3884eb`) `[STUDY, deploy-vllm-sanitized.json]` | sparkplug |
|---|---|---|
| Served names | `spark`, `nemochonk-nano` | `--served-model-name spark nemochonk-nano` |
| Port | 18001 | `--port 18001` |
| Context | `MAX_MODEL_LEN=524288` | `--max-context 524288` (default 131,072) |
| Concurrency | `MAX_NUM_SEQS=16` | up to 8 active (`--max-concurrency`, max 16) + FIFO of 8 |
| K | 2 | up to 2 (`--mtp-k`); the engine picks it for every step (`--k-policy auto`) |
| Reasoning field | `reasoning` | `reasoning` (`--reasoning-field`) |
| Tool calls | Mistral parser, auto tool choice | §6.5 |
| Endpoints | chat completions, completions, responses, Anthropic messages, tokenise, … | chat completions, completions, responses, Anthropic messages, tokenise, models, healthz, metrics, openapi, selfcheck |
| `validate.py` (13 checks) | 13 / 13 | the 6 checks that use `/v1/models` and `/v1/chat/completions` (`models`, `chat`, `chat_stream`, `tools`, `tools_roundtrip`, `tools_stream`); the other 7 exercise `/v1/messages` (§6.14) and `/v1/responses`, which came later: they have not been run against them `[UNVERIFIED]` |

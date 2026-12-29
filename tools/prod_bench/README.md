# prod-bench

An apples-to-apples benchmark and quality-gate harness for any OpenAI-compatible HTTP server:
`sparkplug serve`, vLLM, or anything else that speaks `/v1/chat/completions`.
Every server is measured with the same requests, the same prompts and the same arithmetic, and the
results carry the gates of [SPEC §10](../../docs/SPEC.md) and [those it doesn't have yet](#gates).

For an external comparison, see [SparkModelBench Protocol 5](PROTOCOL5.md).
It has its own opt-in client, evidence checks and fresh trial. It leaves the internal
K=0/1/2 exactness, performance, c16 and simulator gates in place.

- **Decode**: c1/c4/c8 on the cached 5,633-token bench prompt, 256 tokens with `ignore_eos`,
  decode-only tok/s = 255 · c ÷ (t_last − t_first), tok/s including TTFT, TTFT, ITL p50/p95/p99
  (gates G-D1 and G-D2).
- **Batches**: c4/c8/c16 with a prompt of its own for each stream: aggregate tok/s against the
  baseline's, and each stream's text against what its prompt gets alone (gates G-B4, G-B8, G-B16
  and G-I1).
- **K**: any of these at several numbers of drafts a step, and at the engine's own choice.
- **Kinds of text**: a whole-file edit, JSON, a quoted answer, new prose and new code, at c1.
- **Matrix**: c1 to c16 at every K in one command, held against a result kept in this repository.
- **GSM8K-300**: the baseline harness's prompt and answer extraction, per-item rows in its schema,
  exact McNemar test against the baseline's per-item results (gate G-Q1).
- **Needle at 32K**: three depths, exact-match answers (gate G-A2).
- **Long contexts** cover Needle, prefill and decode in 131,072, 524,288 or 1,048,576 tokens
  (G-L128, G-L512 and G-L1024).
- **Load**: requests that arrive at random, so many a second, whether the server keeps up or not:
  TTFT, time between tokens, refusals, and the highest rate that keeps two limits.
- **spark-real-bench**: its own harness, run against the server and paired by task with three runs
  of the baseline (gate G-Q2).
- **Report and compare**: JSON and Markdown, and the study's win/parity/regression verdicts.
- **Diff**: what got worse between two results of the same server, before and after a change.

It is standalone: it doesn't depend on any sparkplug crate and never touches a GPU. It builds in
seconds anywhere Rust does, and its tests run against a mock server on 127.0.0.1. Deploying and
benchmarking on a DGX Spark is covered in [docs/OPS_DEPLOY.md](../../docs/OPS_DEPLOY.md).

## Build

```sh
cargo build --release -p prod-bench        # target/release/prod-bench
cargo test -p prod-bench                   # CPU only: unit tests plus the CLI against the mock server
```

Run the client on the same host as the server (loopback), as the study did. Client-side timing
includes the network path.

## Quick start

A dry run against the built-in mock, which needs no model and no GPU:

```sh
prod-bench mock-serve --port 18999 &       # prints http://127.0.0.1:18999
prod-bench suite --url http://127.0.0.1:18999 --label dry-run --out-dir /tmp/dry-run
kill %1
```

A real run of every gate against a server on port 8000. A sparkplug server needs
`--max-concurrency 16` for G-B16, and for the gates of speed, G-Q1 and G-Q2 an artifact of recipe
`w25-int4-mxfp8` (`sparkplug convert --w25 FILE`):

```sh
prod-bench suite --url http://127.0.0.1:8000 --label sparkplug \
  --gsm8k-dataset /path/to/gsm8k/test.jsonl \
  --gsm8k-baseline /path/to/vllm-f3884eb/gsm.jsonl \
  --temperatures 0,0.6 \
  --out-dir results/sparkplug --gate
```

Then compare it with a control measured the same way:

```sh
prod-bench compare --baseline results/vllm-f3884eb --candidate results/sparkplug \
  --out-md results/compare.md --out-json results/compare.json
```

After a change to the server, ask what it made slower. The [matrix](#the-matrix) holds c1 to c16 at
every K against the result kept in this repository:

```sh
prod-bench matrix --url http://127.0.0.1:8000
```

`diff` does the same for any two results, and for more than speed:

```sh
prod-bench diff --before results/sparkplug-old --after results/sparkplug --gate
```

## Commands

| command | does |
|---|---|
| `decode` | the decode sweep; `--out FILE.json`, `--out-md FILE.md`. With `--prompts suite`, the [batch sweep](#batches); with `--prompts kinds`, [five kinds of text](#kinds-of-text). `--k 0,1,2,auto` runs every setting at [each K](#k) |
| `matrix` | [c1, c2, c4, c8 and c16 at every K](#the-matrix) against a reference; `--reference FILE`, `--write-reference FILE` |
| `gsm8k` | GSM8K; `--dataset`, `--gsm8k-baseline`, `--out-jsonl` (per-item rows as they finish) |
| `needle` | Needle at 32K |
| `long` | [Needle and decode in a long context](#long-contexts): `--context 524288` (the default), `131072` or `1048576`, `--decode-passes` |
| `load` | [requests that arrive at random](#load): `--rate 0.5,1,2`; with `--limit-ttft-ms` and `--limit-itl-ms`, the highest rate that keeps both |
| `real-bench` | [spark-real-bench](#spark-real-bench): `--harness DIR`, `--runs`, `--baseline PATHS…`, `--out-dir` |
| `suite` | decode, the batch sweep, Needle, then GSM8K (if `--gsm8k-dataset`). Writes `decode.json`, `batch.json`, `needle.json`, `gsm8k.json`, `gsm8k.jsonl` and `report.md` to `--out-dir`; `--skip-decode`, `--skip-batch`, `--skip-needle`, `--skip-gsm8k`. With `--gate`, GSM8K is left out only by its flag. `--batch-concurrency 4,8` leaves out c16. `long`, `load` and `real-bench` aren't part of it: one needs a server with a larger context, one your limits, the last half an hour a run |
| `report PATHS…` | renders saved results (files or directories) as Markdown and judges their gates |
| `compare --baseline PATHS… --candidate PATHS…` | candidate against control: decode verdicts, paired GSM8K, Needle, the candidate's gates |
| `diff --before PATHS… --after PATHS…` | [what got worse](#what-got-worse) between two results of a server; `--out-md`, `--out-json`, `--gate` |
| `prompt` | prints the bench prompt (`--suite N`, `--needle N`, `--kind NAME`; `--info` for size and BLAKE3) |
| `mock-serve` | the CPU-only mock server (`--flavor sparkplug\|vllm`, `--mtp-k`, timing flags, the limits it announces). It answers all requests at once, unless `--slots` and `--queue` give it a queue |

Options shared by every runner:

- `--url`: the base URL, plain HTTP; a trailing `/v1` is dropped. An IPv6 address goes in brackets. Reports
  show the URL, so one with a password in it is refused, and so is one with a query. Env: `PROD_BENCH_URL`.
- `--model`: by default the first entry of `/v1/models`.
- `--api-key`: a bearer token. Env: `PROD_BENCH_API_KEY`. It's never written to a result or a log.
- `--label`: this side's name in reports. Default: `<server>-<model>`.
- `--request-timeout`: seconds a request may stay silent. Default: 900.
- `--extra-body JSON`: fields merged into every request body, e.g. `'{"min_p":0.005}'`.

Progress goes to stderr and the Markdown to stdout. Where a result file cannot go is said before the first
request. If one cannot be written after the run, say because the disk is full, the exit code is 1, and the
other files, the report on stdout and the verdicts are there all the same.

Exit codes:

| code | meaning |
|---|---|
| 0 | success |
| 1 | a run failed: server unreachable, a request failed, an output file could not be written |
| 2 | usage: bad flags, a URL or a key no request can go out with, unreadable inputs, a baseline from a different test set, or a K or a concurrency the server doesn't run |
| 4 | with `--gate`: a gate could not be judged and none failed, or no gate applies. `diff`: nothing got worse, but not everything could be compared |
| 8 | with `--gate`: a judged gate failed. `diff`: something got worse. `load`, without a flag: no rate it tried keeps the limits |

`matrix` returns 4 and 8 as `diff --gate` does, without a flag.

## Decode protocol

**Bench prompt.** This is suite prompt 2 of the generator of the baseline study, the vLLM fork at commit f3884eb (`prompt(2)` in
`run_bench_config.py`): a French synthesis task over 102 JSON rows. It is 14,133 bytes and 13,892
characters, and measured 5,633 prompt tokens on the study's server. The harness rebuilds it byte
for byte. The tests pin the study's eight suite prompts and three Needle prompts against the output
of its own generator. `prod-bench prompt --info` prints its size and fingerprint.

**Settings.** Concurrency 1, 4 and 8 at temperature 0 by default. `--temperatures 0,0.6` adds the
settings of gate G-D2.

**Passes.** Each setting runs one discarded warm-up pass, then 5 warm passes with seeds 42–46: one
seed per pass, shared by its c streams. The warm-up pass also fills the prefix cache, so every warm
stream finds the prompt cached. The report shows this as *cached (min)* where the server reports
`prompt_tokens_details.cached_tokens`.

The order is interleaved: every warm-up pass first, then pass p of every setting before pass
p + 1. Slow drift then spreads over all settings instead of landing on the last one.

**Requests.** Streaming chat completions with `max_tokens 256`, `ignore_eos true`, `temperature`,
`seed` and `stream_options.include_usage`. A barrier releases the c streams of a pass together once
their connections are open. Nothing else is sent: top-p, top-k and the rest are the server's
defaults. Use `--extra-body` to pin them on both sides.

**Numbers.** Per pass, over its c streams. nᵢ is stream i's `usage.completion_tokens`, or its
counted chunks when the server reports no usage (a lower bound).

| metric | definition |
|---|---|
| decode tok/s | Σ(nᵢ − 1) ÷ (t_last − t_first). t_first is the earliest first text chunk of any stream, t_last the latest last one. At nᵢ = 256 this is 255 · c ÷ (t_last − t_first). Prefill and TTFT are excluded. A pass has none if the tokens of a stream came in one piece, as through a proxy that holds an answer back until it is whole: nothing says then when they were made. A stream whose `usage` counts tokens of which no text came at all fails its pass: its tokens would be in tok/s incl. TTFT, and it has no TTFT to be in the percentiles. With MTP the first chunk can carry up to 1 + K tokens, all of them made before t_first; nᵢ − 1 counts all but one of them, so the rate is high by at most K ÷ (nᵢ − 1 − K) (0.8 % at K = 2 and 256 tokens), and exact for a server that sends a token a chunk. |
| tok/s incl. TTFT | Σnᵢ ÷ (last stream end − first request sent). This is the metric of SPEC G-D1 and of the study. |
| TTFT | Request written → first chunk carrying text: content, reasoning or a tool call. The role-only chunk doesn't count. |
| ITL | Gap between consecutive text chunks. With MTP one chunk can carry several tokens (see *tokens/chunk*), so ITL is per chunk. |
| TPOT | (t_last − t_first) ÷ (nᵢ − 1) per stream: per token. |
| MTP acceptance | Accepted ÷ drafted tokens, from `/metrics` deltas around each pass. vLLM: `vllm:spec_decode_num_accepted_tokens_total` ÷ `vllm:spec_decode_num_draft_tokens_total`. sparkplug: `sparkplug_mtp_accepted_total` ÷ `sparkplug_mtp_drafted_total`. sparkplug's decode mode comes from `sparkplug_requests_by_mode_total`. |
| drafts/step | The K that ran, as the server counted it: drafted tokens ÷ decode steps over the warm passes. 2 at K = 2, or a little less, since a stream's last steps have no use for two drafts; about 1 from four streams on, where sparkplug [makes one draft a stream](#k); 0 at K = 0. vLLM: ÷ `vllm:spec_decode_num_drafts_total`. sparkplug: ÷ `sparkplug_decode_step_seconds_count`. |

A setting reports the mean ± sample SD of its warm passes. TTFT, ITL and TPOT pool every stream of
every warm pass. Percentiles interpolate linearly, as numpy's default does.

**Conformance.** A setting is *ok* only if every warm stream emitted exactly `max_tokens` tokens
and reported its prompt's own number of tokens: 5,633 for the bench prompt. Otherwise the report marks it **not
comparable** and no gate is judged on it. `--expect-prompt-tokens N` changes the expected count,
and 0 turns the check off. `--prompt-file` replaces the bench prompt, and its tokens aren't checked.

### Batches

Streams that share the bench prompt share its tokens, and the experts these route to. They say
little about a server with c users. `decode --prompts suite` measures those: stream i sends suite
prompt i, at c4, c8 and c16 by default. Everything else is the decode protocol above.

- **Prompts.** 0 to 7 are the study's, so c4 and c8 repeat its sweep. The study stopped at eight
  streams. Prompts 8 to 15 are the same tasks over as many rows, with other shipments in them.
  There are no more than these 16: at c17 and above the first prompts are sent again. Such a batch is
  still measured, but the run says so, the report marks the setting **shared prompts**, no gate is
  judged on it and it is never kept as a reference. Its rate is not that of c different texts.
- **Alone first.** At temperature 0 every prompt first runs alone: one discarded pass, then a
  reference pass whose text is kept (`results.solo`). Each stream of each batch is then held against
  its prompt's reference. The report counts the streams that differ and says where the first one
  leaves its reference; the JSON keeps the text of each. At K = 0 they run with `"x_cache": "bypass"`,
  so their TTFT is that of a cold prompt, and the prefix cache has nothing of them.
- **Why it matters.** A server that hands one conversation the state of another is fast and wrong.
  No throughput number shows it, and on eight copies of one prompt no text shows it either.

These settings are named `c4_t0_suite`, so `compare` never confuses them with `c4_t0`.

### K

K is the most MTP drafts a step verifies. No K is the best everywhere. A second draft pays off for one
stream; with many streams in flight, its rows cost more than the steps they save. So for more than three
streams sparkplug makes one draft each, even where a request asks for two
([ADR-003](../../docs/ADRs/ADR-003-strict-c1-v1-fifo.md)). `sparkplug serve --mtp-full-batch 8` turns that
rule off, for measuring what the second draft would do there.

`--k 0,1,2` runs every setting at each K, in one interleaved sweep. The requests ask for it
(`x_mtp_k`), and the settings are named after it: `c4_t0_suite_k1`. Without `--k` they name none, and
the server's own K applies.

`--k auto` is the engine's choice, where the engine makes one. A request can't ask for that. It gets it
by naming no K, so `auto` is refused on a server that doesn't say `"mtp_k": "auto"` on `/v1/models`:
a column called `auto` that ran at K = 2 would mislead.

- **Asked and ran.** The report shows both: the K of the setting, and the drafts/step the server
  counted. A batch may have run at fewer drafts than it asked for. More than that, none at all, or
  fewer for a stream alone, means the server didn't do what it was asked: then no gate is judged and
  `diff` compares nothing.
- **Same text.** Speculation changes no token at temperature 0. So the prompts of a batch run alone at
  the first K only, and the streams of every K are held against that text. Put 0 first: it is the K
  that can't be wrong.
- **Same start.** A request at K = 0 writes no KV rows of the drafter. A server that resumes one with drafts
  from its prefix has the drafter attend to rows that are not there: no text shows it, only the acceptance,
  in every pass that goes on from there. The sweep ends with exit code 1 if the server reports that a setting
  with drafts had most of a prompt cached that only K = 0 had computed.
- **sparkplug only.** Other servers have no such field. In `compare`, a control with one K stands
  against each K of the candidate.

### Kinds of text

How much a draft is worth depends on the text. `decode --prompts kinds` measures one stream on five
prompts, each pinned by fingerprint and token count:

| setting | asks for | what there is to copy |
|---|---|---|
| `c1_t0_edit` | a file of 112 lines, whole, with a class and a method renamed | nearly all of it |
| `c1_t0_json` | JSON records from a list of notes | the values, and the keys after the first record |
| `c1_t0_quote` | an answer that quotes the document it was given | the quotations |
| `c1_t0_prose` | the opening of a novel | nothing |
| `c1_t0_code` | a job scheduler in Python | nothing |

- **The answer is begun.** Left to itself the model reasons first, and 256 tokens of reasoning are
  prose, whatever the question. Each prompt therefore comes with the first characters of its answer as
  an assistant message to continue (`continue_final_message`). For vLLM the harness adds
  `add_generation_prompt: false`, which it needs with it.
- **What was written.** The result keeps the text. The report says how much of it is a run of the
  prompt, how much repeats what the answer had said before, and whether every K wrote the same. A
  model that goes round in circles is fast and proves nothing.
- **No gate.** On the edit the report shows how far the rate is from the 200 tok/s the project aims
  for. That is an aim. No specification makes it a gate yet.

## The matrix

`prod-bench matrix` measures c1, c2, c4, c8 and c16 at K = 0, 1 and 2, and at `auto` where the engine
chooses. It holds each of them against the same setting of a reference: `matrix.json` in this
directory, built into the binary. It is meant for every change to the engine, before it lands.

The sweep is `decode --prompts suite` by the protocol of the gates. The server needs
`--max-concurrency 16`. At three K it is 16 prompts alone, twice, then 15 settings of 6 passes: an
estimated quarter of an hour. `--concurrency` and `--k` measure some of the settings, and hold those
against theirs.

- **What it says.** First a grid, streams × K, of tok/s including TTFT. Each cell has its change
  against the reference, the fastest K of a row is bold, and `auto` is put against the best fixed K.
  Below it stands how many drafts a step made where K doesn't say: at `auto`, and at K = 2 from four
  streams on. Then how large a loss this run could have found, what got worse, by the
  [rules of `diff`](#what-got-worse), and the full table.
- **Slower twice.** Some twenty rates are compared, each at two standard errors. On a server whose
  passes vary by 1 %, noise alone puts one of them beyond that in 46 runs of 100. So what came out
  slower is measured once more, and only what is slower both times counts. That leaves 11 runs of 100,
  or 1 of 1,000 where passes vary by 0.5 %, and still finds a loss of 3 % in 99 of 100. (Simulated, for
  an unchanged server and five passes a side.) A repeat must measure the same setting, prompts and passes
  and report conforming usage. An invalid repeat leaves the timing unjudged. A wrong text still counts
  as a regression when the timing cannot be compared.
- **A quiet machine.** Other work on the CPUs shows in the passes. With compilers running beside the
  server, the passes of a DGX Spark varied by 1.6 to 2.0 % (e9a437f; §10 of
  `git show 6562d82:docs/M2_NOTES.md`). On a quiet one they varied by 0.1 to 0.3 %, at one, four and
  eight streams (6562d82, [M2_NOTES §10](../../docs/M2_NOTES.md)). At 2 %, 17 runs of 100 blame an
  unchanged server, and a loss of 3 % is found in only half of them. At 0.15 %, a loss of 1.2 % is found
  nine times in ten.
  This holds for the reference as well: one recorded on a busy machine hides losses from every later
  run.
- **Exit code.** 8 if anything got worse. 4 if something could not be compared, or has no reference.

**Check a reference before measuring.** Use `prod-bench matrix-coverage` for JSON coverage of the bundled
reference, or supply `--reference FILE`. It accepts the matrix's pass and axis flags, including
`--concurrency` and `--k`. An explicit axis limits which reference keys and repeats are inspected, as
in the live matrix. Each planned setting is covered, missing, or unknown. Unknown includes duplicate
keys, incompatible request settings or prompts, missing reference model identity, invalid rates, and
missing required Sparkplug solo-parity evidence. Covered describes reference-side evidence only; it
is not a live compatibility or performance verdict. Without `--k` the
report shows both possible column sets, fixed K alone and fixed K plus auto. Target capability is
unknown in either case. Request counts are for the planned first sweep, including solo passes,
excluding retries, discovery, and metrics.

The check exits successfully when it prints the advisory report, even when it finds gaps. To
measure, compare, or record a first reference, use `matrix` as before.

**The reference.** There is none yet: `matrix.json` is empty until the matrix has run on the machine it
stands for. To record it, or to renew it after a gain:

```sh
prod-bench matrix --url http://127.0.0.1:8000 --label "<machine, driver>" \
  --write-reference tools/prod_bench/matrix.json
```

Keep a separate file for each machine and recipe. Both `mxfp4` and `w25-int4-mxfp8` can have a reference.
Use `--reference FILE` for subsequent runs of that recipe. The historical speed floors still apply only
to `w25-int4-mxfp8`.

The file is written only if every setting and repeat followed the protocol. When prompts were run
alone, every stream must have matched its solo text, including the warm-up. A sweep with only one
stream has no solo pass. An invalid run leaves the previous file intact. A comparison that finds
a regression still exits 8 when you explicitly refresh a valid reference.

An unsupported model, fewer passes or more streams than the 16 that have a prompt each end the command
before the first request (exit code 2). The file has one line for each
setting, and it doesn't say at which URL it was measured. It holds for one machine. On another, record a
reference there and name it with `--reference`. The report says how old it is: a machine drifts by more
than 1 % over days, so after a surprise measure the old revision again next to the new one.

### How the historical numbers differ

The headline throughput of the vLLM fork at commit f3884eb is 92.94 / 180.69 / 237.96 tok/s at c1/c4/c8, T = 0. 92.94 is the
G-D1 baseline. The study's `measure()` produced these numbers in a different way:

- c concurrent non-streaming requests, with stream i sending suite prompt i. At c1 that is prompt 0,
  not the bench prompt.
- No `ignore_eos` and `max_tokens 256`, so a stream could end early on EOS.
- tok/s = Σ completion tokens ÷ wall time including TTFT.
- The warm mean of passes 2–3 of a three-pass sweep with seeds 42–44, after a single warm-up
  request.

`--prompts suite --concurrency 1,4,8` reproduces the prompt choice, but the other differences remain. The study's own
rule applies here: historical numbers are not an acceptable control. Measure the control and the
candidate with prod-bench in the same session (docs/OPS_DEPLOY.md, *Benchmarking against the
baseline*), and use the historical table only as context.

### Server notes

- **sparkplug serve** honours `ignore_eos` (`crates/sparkplug-server/src/schema.rs`), except when
  combined with a grammar constraint (`response_format`, a strict tool or a required tool call),
  where it rejects the combination with HTTP 400. Pass `--no-ignore-eos` for any server that
  rejects unknown fields; a stream that meets EOS before 256 tokens is flagged and its setting is
  reported as not comparable, so the harness never silently averages short streams.
- **vLLM** honours `ignore_eos`. It streams reasoning as `reasoning_content` or `reasoning`, and
  both count as text. When it shuts down or is paused, it ends the requests it still has like any other: HTTP 200,
  the text so far, `[DONE]`. Only the `finish_reason` tells: `abort`. The server gave the request up, so every
  command counts it as failed and not as answered. The same goes for `finish_reason` `error`, and for an HTTP 200
  with an `error` in it or without a message.

## Load

Every command above keeps a fixed number of requests open, and sends the next one when one is answered.
A server that falls behind is then asked less, and the wait for a free slot never shows. Users don't
wait for each other. `prod-bench load` sends requests by a clock: so many a second on average, whatever
the server makes of them.

```sh
prod-bench load --url http://127.0.0.1:8000 --rate 0.5,1,2
prod-bench load --url http://127.0.0.1:8000 --limit-ttft-ms 2000 --limit-itl-ms 60
```

The first command measures three rates. The second looks for the highest rate at which 95 % of the
requests have their first token within 2 s, and 95 % of the later ones come within 60 ms.

- **Arrivals.** A Poisson process, as independent users make it: requests bunch and pause, and only their
  average is fixed. Of n requests at a rate r, each arrives at a moment drawn evenly from n ÷ r seconds.
- **Prompts.** `--prompt-tokens 256:4,1024:3,4096:2,8192:1` (the default) are lengths and their weights: of
  100 requests, 40 have 256 tokens. `--max-tokens` takes such a mix for the answers. The text is the
  suite's: a task over so many delivery rows. Its tokens are about right, and the result has the server's
  own count.
- **Shared prefixes.** `--shared 50` puts one of four shared texts (`--prefixes`) of 2,048 tokens
  (`--prefix-tokens`) before half of the requests, as an application puts its instructions before a
  question. A prefix cache can find those. All other text is new to it, at every rate.
- **Seed.** The same `--seed` sends the same requests at the same moments, to this server or another. Two
  rates have the same requests too, with other texts and closer together. A server that has seen a seed
  before may have its prompts in its cache: the report says so, and another seed helps.
- **What counts.** `--requests 100` count at each rate. Ten more arrive before them and ten after them
  (`--edge-requests`), so that the server is as busy for the first and the last as for the others.

| metric | definition |
|---|---|
| served/s, tok/s | requests answered and tokens received a second, while the requests that count arrived. Below the rate asked for, the server doesn't keep up |
| open | requests sent and not yet answered at the same time, waiting or running |
| TTFT | from the moment the request was due to its first token, with the wait for a slot. Where the client itself is late, that is in it, and the report says how much |
| between tokens | the gaps between two chunks of a stream, all requests together, as ITL above |
| refused | answered with HTTP 429 or 503, over all requests sent. sparkplug refuses what its queue has no room for (`--queue-capacity`) |
| failed | anything else that went wrong: a connection that broke off, an answer without text, one that the server [gave up](#server-notes). None of its times count |

**The highest rate.** A rate keeps the limits if the percentile of `--limit-at` (95) does for both times, and
no request was refused or failed. The search starts from the given rates. It doubles the highest that kept
the limits, or halves the lowest that didn't, then tries rates between the two until they are within 10 %.
A rate that kept the limits above one that didn't was lucky, and doesn't count. If a rate breaks them
although its requests hardly ever met another one, no lower rate would help, and the search ends. Without a
rate that keeps them the command exits 8. `--no-search` measures the given rates only.

**A server that dies.** The search goes up until something breaks, and that may be the server. A rate at which
every request fails ends the run with exit code 1. What was measured before it is written and reported all the same,
with the rate where the run was cut short (`results.cut_short`), and `compare` warns of it. If it is the first rate,
there is no result.

**How many requests.** One rate takes (100 + 20) ÷ rate seconds: two minutes at one a second. The p95 of 100
requests is the fifth-slowest, and their p99 the slowest but one: for a p99 to rely on, take
`--requests 1000`. At a rate the server can't hold, the queue grows as long as requests come. The times
measured there say how long the run was, not how fast the server is, and the report marks them.

`compare` puts two such results side by side, at the rates both have. There is no gate on them, and `diff`
gives no verdict: a rate is measured once, so nothing says how much of a difference is chance.

## GSM8K

- **Requests.** The baseline harness's instruction (`eval_gsm8k_ab.py`) followed by the question.
  Temperature 0, `max_tokens 1024`, no seed, non-streaming. The first `--gsm8k-limit` (300) items
  in file order. A dataset with fewer rows is refused rather than run short.
- **Dataset.** JSONL with `question` plus either `gold` or the upstream `answer` (the number after
  its last `####`). `idx` defaults to the row's position. An `idx` that stands for two rows, or is no whole
  number, is refused: by it an item is paired.
- **Extraction.** From the content only, not the reasoning. The patterns are `#### N`, then
  `\boxed{N}`, then the last number in the text. The last match of the first pattern that matches
  wins, normalized the way Python's `Decimal(…).normalize()` prints it. One divergence: digits are
  ASCII `[0-9]`, while Python's `\d` also matches other Unicode digits.
- **Rows.** Written as they finish, in the harness's schema and key order: `idx`, `gold`, `pred`,
  `correct`, `method`, `finish_reason`, `truncated`, `prompt_tokens`, `completion_tokens`,
  `latency_s`, `content`, `reasoning_len`, plus `error` on a failed request. After a row that could not be
  written none is, and the exit code is 1: a file with a gap would pass for a whole one.
- **Pairing.** By `idx` against a baseline's per-item rows: the harness's own `gsm.jsonl`, or a
  prod-bench result. A directory can supply the baseline if it contains exactly one GSM8K result.
  Multiple GSM8K results are refused before the first request. Gold must agree on every shared
  item. A baseline from another test set is refused before the first request. The exact two-sided
  McNemar test over the b and c discordant items gives p = min(1, 2 · Σ_{k ≤ min(b,c)} C(b+c, k) ÷ 2^(b+c)).
- **Failed requests.** A failure never counts in the candidate's favour. An item whose request failed
  on the baseline isn't a wrong answer: it is left out of the pairing, listed, and keeps G-Q1 from
  being judged. An item the candidate failed is a wrong answer. The rows of the baseline harness have no `error`:
  there a request failed if its `finish_reason` is `abort` or `error`.
- **Concurrency.** `--gsm8k-concurrency` defaults to 1, a sequential run, which G-Q1 is judged on. A run with 8 is
  held to the same limits as `G-Q1@c8`. The run on the vLLM fork at commit f3884eb used 16.
  Greedy outputs can still change with batch composition, so pair runs made at the same
  concurrency.

## Needle at 32K

The study's construction, rebuilt byte for byte:

- **Rows.** All 888 rows of suite prompts 0–7, doubled and cut to round(32000 ÷ 55) = 582 rows.
- **Needle.** "The archival identifier for project Willow is `<code>`." goes in at row
  round(582 · depth), using Python's round-half-to-even. Depths 0.1, 0.5 and 0.9 give rows 58, 291
  and 524.
- **Message.** "Read these delivery archives." then the rows, then "Return only the archival
  identifier for project Willow."
- **Requests.** Temperature 0, seed 42, `max_tokens 256`.
- **Pass.** The stripped content equals the code, and the reply ended by itself (`finish_reason` `stop`). One that
  `max_tokens` or the context cut off right after the code fails: nobody knows how it would have gone on.

The study measured 31,729 to 31,730 prompt tokens per case and passed 3 / 3.

## Long contexts

`prod-bench long` fills a context of 524,288 tokens but for 1,024, against a server that takes one
(`sparkplug serve --max-context 524288`); `--context 131072` does the same at sparkplug's default.

For the native window, start the server with `--max-context 1048576 --kv-pool 2097152` and run
`prod-bench long --url "$PROD_BENCH_URL" --context 1048576 --request-timeout 1800 --decode-passes 1 --gate`.
Set `PROD_BENCH_URL` to the server's base URL. Allow a longer timeout because the first prefill
can keep the stream quiet. G-L1024 stops at the first wrong identifier and also requires a
complete 256-token decode on the pinned archive.

- **Archives.** 9,610 delivery rows (2,387 for 131,072 tokens, 19,075 for 1,048,576) with
  the identifiers of projects Willow, Aspen and Linden after 10 %, 50 % and 90 % of them.
- **Questions.** "Return only the archival identifier for project …", once for each project:
  streamed, temperature 0, `max_tokens 1024`. The stripped content must equal the code, and
  the reply must end with `stop`.
- **Decode.** Then 3 passes of 256 tokens on the same archives, with the bench prompt's task as the
  last line. Decode tok/s, acceptance and TTFT are measured as in the decode protocol.
- **Prefix reuse.** All questions use the same archives. The report gives the first question's TTFT
  separately. It reports cold TTFT only when the server reports zero cached tokens on that question.
  The native archive gives 1,047,512 tokens for Willow and Aspen, 1,047,511 for Linden and 1,047,525
  for decode with the NemoChonk tokenizer and chat template [MEASURED-CPU].

The prompts are pinned by fingerprint and by token count (523,208 for the first question). The counts
come from the checkpoint's own tokenizer and template, which also reproduce every count the study
measured. A server that takes a shorter context is refused before the first request. The first request
that fails ends the run and fails the gate.

## spark-real-bench

30 infrastructure, AI and security tasks with deterministic verifiers. `prod-bench real-bench` doesn't
reimplement them: it runs the benchmark's own harness (`python3 -m spark_real_bench run`, standard
library only) from the checkout given with `--harness` (env: `PROD_BENCH_REAL_BENCH`), then wraps and
judges the run file it writes.

The baseline first, three times, then sparkplug once against those three:

```sh
export PROD_BENCH_REAL_BENCH=/path/to/spark-real-bench
prod-bench real-bench --url http://127.0.0.1:8001 --label vllm-f3884eb --runs 3 --out-dir results/vllm-f3884eb
prod-bench real-bench --url http://127.0.0.1:8000 --label sparkplug --out-dir results/sparkplug \
  --baseline results/vllm-f3884eb --gate
```

- **Protocol.** SPEC §9.2's: every task once, temperature 0, `max_tokens 4096`, one request at a time.
  The harness's documentation advises a larger budget for a reasoning model, so the report counts the
  answers that were cut off. A run with another `--max-tokens` is reported and not judged.
- **Files.** `real-bench-N.json` is the result and `real-bench-N.run.json` the harness's own file, with
  every answer in full. N counts on from what the directory holds: a run never overwrites another.
- **Pairing.** The baseline passes a task when at least two of its three runs do. The exact McNemar test
  pairs the candidate with that, task by task. The report also gives p against each single run.
- **Older runs.** A run file the harness wrote by itself can be part of the baseline. It doesn't say
  which server answered, so it cannot be the candidate.

## Gates

| gate | criterion | judged only when |
|---|---|---|
| G-D1 | c1, T = 0: tok/s incl. TTFT, mean of 5 warm passes of 256 tokens ≥ 110 | the run followed the decode protocol to the letter (below) on the bench prompt, BLAKE3 `06ea69f672cd1121`, counted as 5,633 tokens |
| G-D2 | the same at T = 0.6, ≥ 79.74 | as G-D1, with `--temperatures` including 0.6 |
| G-B4, G-B8 | c4 and c8 on suite prompts, T = 0: aggregate tok/s incl. TTFT, mean of 5 warm passes ≥ 180.69 and ≥ 237.96, the baseline's historical rates | the run followed the decode protocol on suite prompts 0 to c − 1, by fingerprint, each counted as its own number of tokens, and a sparkplug server runs at least c sequences at once |
| G-B16 | the same at c16, ≥ 237.96. Provisional: the baseline was never measured at c16, so its c8 rate stands in | as G-B4 |
| G-I1 | isolation. c4, c8 and c16, T = 0, at every K that ran: every stream, warm-up included, emits the text its prompt gets alone | all three batches followed the protocol of their own gate, at any K. Only sparkplug servers: the baseline rounds differently in a batch and claims nothing |
| G-Q1 | GSM8K-300: ≥ 285 correct and exact McNemar p ≥ 0.05 against the baseline's per-item rows | 300 items at concurrency 1, `max_tokens 1024`, paired with a baseline over the same items of which no request failed, and which isn't itself a sparkplug server. A request the candidate fails fails the gate, and so does a count below 285 without any pairing. |
| G-Q1@c8 | the same | the same at concurrency 8: the path of batched steps, where G-Q1 runs on that of one stream |
| G-Q2 | spark-real-bench: passes ≥ the median of the baseline's three runs − 2, and exact McNemar p ≥ 0.05 against the tasks most of them pass | the 30 tasks at temperature 0, concurrency 1 and `max_tokens 4096`, paired with three different runs of the same task set by a server that isn't sparkplug, none with a failed request. A request the candidate fails fails the gate. |
| G-A2 | Needle at 32K: 3 / 3 | the study's three prompts, by fingerprint, each counted as 31,000 tokens or more; `max_tokens 256`, T = 0. A failed request fails the gate. |
| G-L128, G-L512, G-L1024 | a context of 131,072, 524,288 or 1,048,576 tokens: the three identifiers, 3 / 3, and no failed request. G-L1024 also requires a complete decode pass. Provisional: the baseline was never asked at these lengths. TTFT and decode tok/s are reported, not gated (SPEC §4.6) | the pinned prompts, each counted as its own number of tokens |

G-D1, G-D2, G-Q1, G-Q2 and G-A2 are SPEC §10's. The others are this harness's own: the specification has no
gate yet above one stream or above 32K tokens. Older results call G-I1 G-X2, which is the name of a gate
on exactness in ADR-012.

A gate that cannot be judged says why. With `--gate` the command exits 4 if any gate wasn't
judged (or none applies) and 8 if one failed.

A gate never passes on something else than what it is defined on. A decode gate is judged only if:

- there was a warm-up pass, then 5 warm passes with seeds 42–46, and `max_tokens` was 256;
- every warm stream emitted exactly 256 tokens by the server's own `usage`;
- the run is known to have used K = 2, or the K the engine chose. The K asked for (`--k` or `x_mtp_k`,
  else the server's `mtp_k`) and the drafts/step of its counters [agree](#k) where both exist, and at least
  one of them does. For the engine's choice the counters must say what it was. A gate promises a rate,
  not a K: where the engine chooses, that is what its users get. Of a sweep over K the gate takes
  `auto`, else K = 2, and never 0 or 1;
- a sparkplug server ran `nemochonk_nano` / `w25-int4-mxfp8`, and tagged its requests `speculative`
  and nothing else (`lossless_k0` as well where the engine chooses). So `lossy` runs are not judged, and
  neither is a run with `--no-metrics`;
- `--extra-body` left the requests alone. It may carry `x_mtp_k`, `min_tokens`,
  `reasoning_effort "high"`, `top_p 1.0` and `min_p 0.005`, and at T = 0 any `top_p`, `min_p` or
  `top_k`. A field of the protocol itself (`temperature`, `max_tokens`, …) is refused outright.

The quality gates ask the same of the server's model and of `--extra-body` (where `min_tokens` counts
as a change). G-I1, G-A2, G-L128, G-L512 and G-L1024 hold no speed and no answers of the baseline against the server, so they
are judged on `mxfp4` too, the recipe that `sparkplug convert` makes by default. The mock server says it runs the model `mock`, so a dry run is never judged.

## Comparing two servers

`compare` matches decode settings by key (`c1_t0`, `c4_t0.6`, …). It warns when the two sides
differ in prompt, `max_tokens`, `ignore_eos`, prompt set or pass count, or when either side failed
conformance.

Each setting gets the study's G4 verdict on decode tok/s and on tok/s including TTFT, with
SE = √(sd²ₐ ÷ nₐ + sd²ᵦ ÷ nᵦ):

- **win**: the candidate's mean is above the control's by more than 2 % and by more than 2 SE;
- **regression**: it is below by more than 1 % and by more than 2 SE;
- **parity**: anything else.

GSM8K is paired by `idx`, Needle compared per depth, and the candidate's gates listed. With one GSM8K
control result, G-Q1 and G-Q1@c8 use the new pairing. With zero, the candidate's saved pairing stands.
With multiple GSM8K control results, the pairing is unavailable and the report asks for one result
file. Candidate request failures and scores below 285 still fail their gates on runs that followed
the protocol. The control's `real-bench` runs become G-Q2's baseline. The batch gates ask for the
control's own mean as well as the historical rate, whichever is higher. A sparkplug control isn't
a baseline and changes nothing there.

The study's numbers give a sense of scale: the c4 SD is 2.15–3.62 tok/s, so a 5-against-5 difference has an SE
of about 0.8–1.3 %. Gains under 2 % need more passes (`--warm-passes 10 --seeds 42,…,51`).

## What got worse

`compare` asks whether a candidate beats a control. `diff` asks what a change did to one server. It
matches everything the two sides measured: decode settings by key, GSM8K items and `spark-real-bench`
tasks by id, Needle and long-context questions by prompt, gates by name. Each is worse, better, the same
or not compared.

| what | worse | better |
|---|---|---|
| decode tok/s, tok/s incl. TTFT | below by more than 1 % and 2 SE | above by more than 2 % and 2 SE |
| TTFT p50, ITL p50 and p99, one value a warm pass | above by more than 5 % and 2 SE | below by more than 5 % and 2 SE |
| cold prefill of a long context, measured once | above by more than 10 % | below by more than 10 % |
| GSM8K | more items lost than gained, exact McNemar p < 0.05; or from 285 or more down to fewer | more gained than lost, p < 0.05 |
| `spark-real-bench` | the same test on what most runs of each side pass; or a median more than 2 tasks lower | the reverse |
| Needle and long-context answers | one that was right is wrong | the reverse |
| streams that leave the text of their prompt alone (sparkplug) | a larger share | a smaller share |
| failed requests | more | fewer |
| a gate | passed, now fails | failed or wasn't judged, now passes |

- **Not compared.** Two results that differ in the client's protocol: `max_tokens`, `ignore_eos`,
  prompts, warm-up, concurrency, data set, `--extra-body`, or passes that failed conformance. Also what
  only the earlier side measured, and a gate that is no longer judged. The numbers are shown and the
  reason is named. With `--gate` this exits 4: a setting that vanished could hide a regression.
- **What changed besides.** The server's revision, artifact, K and concurrency are what a diff is
  about, so they are listed and withhold no verdict. So are the mode, the drafts/step, the acceptance
  and, at temperature 0, whether the streams emit another text than before.
- **One session.** The report says how far apart the two were measured, and whether they were given in
  the wrong order. A machine drifts by more than 1 % over days: after a surprise, measure the old
  revision again next to the new one.

## Result files

Every result is a JSON envelope with these fields:

- `tool`, `version`, `git_sha`: prod-bench's own revision;
- `kind`: `decode`, `gsm8k`, `needle`, `long`, `load` or `real-bench`;
- `label`, `started_unix`, `elapsed_s`;
- `host_load`: the load averages (1, 5 and 15 minutes) of the client's machine `before` and `after`. With
  the client on the server's host, as it should be, they tell a quiet run from a busy one;
- `target`: URL, model, server kind, `max_model_len`, `mtp_k`, sparkplug's `x_sparkplug` and
  `sparkplug_build_info`. Never the key.
- `config`: every protocol parameter, the prompt's BLAKE3 and the dataset's BLAKE3;
- `results`. A `matrix` result is a `decode` result. What it measured once more is in `results.again`;
- `gates`.

Decode results keep every pass and every stream, down to each text chunk's arrival offset
(`chunk_offsets_ms`), so any statistic can be recomputed later. `report` and `compare` accept
files and directories. A `.jsonl` file is read as GSM8K per-item rows and a `spark-real-bench` run file
as a `real-bench` result, so the baseline harness's own files can be the control side of a
comparison.

## Keeping a number

[docs/PERF_LEDGER.md](../../docs/PERF_LEDGER.md) has one row for each measurement: date, commit, host load, method,
numbers. `ledger.py`, beside this file, makes the row from a result file, or from a report of `sparkplug bench`
(`--report`). It needs Python 3 and git.

```sh
python3 -IB tools/prod_bench/ledger.py show run.json     # prints the row and writes nothing
python3 -IB tools/prod_bench/ledger.py add run.json      # writes it below the last one
python3 -IB tools/prod_bench/ledger.py check             # holds every row to the rules
```

Add the row right after the run. `--note` says what the result does not know, such as a flag of its server. A result
is refused, and then nothing is written, if

- its server does not say which commit it was built from (`sparkplug_build_info` in `/metrics`), or this repository
  does not have that commit;
- it has no `host_load`, as results of older builds of prod-bench, or its server ran on another machine, whose load
  nobody wrote down;
- its server is not sparkplug, or it is a comparison or a diff.

`check` looks every commit up. In a shallow clone it cannot, and only wants each row to name one. CI's job
`tools`, which runs `check`, fetches the whole history.
`test_ledger.py` tests the script and holds the ledger to its own rules.

## Limits

- Plain HTTP only. Reach a TLS endpoint through an SSH tunnel or a local proxy.
- Token counts are the server's own (`usage`), so they come from each server's tokenizer.
- The mock server exists for tests and dry runs. Its timings say nothing about any real server.

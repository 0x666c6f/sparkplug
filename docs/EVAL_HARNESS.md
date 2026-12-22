# The evaluation harness

`tools/sparkplug-eval` checks a running server from the outside: its API against OpenAI's, its answers against
the baseline's, and what several simultaneous users get. It is four Python scripts that need only the standard
library of Python 3.10 or later. They speak HTTP to the server and use no GPU of their own.

| Script | Question | Criteria it judges |
|---|---|---|
| `openai_parity.py` | Does the server keep OpenAI's API contract? 62 checks | `parity` |
| `batched_gsm8k.py` | Are the answers as good as the baseline's with eight questions at a time? | `G-Q1@c8` |
| `needle_suite.py` | Does the model find one sentence in 32K, 64K and 128K tokens? | `needle-32k`, `needle-64k`, `needle-128k` |
| `concurrency_probe.py` | What do 1, 4, 8 and 16 simultaneous users get, and what if some of them hang up? | `streams@cN`, `aborts@cN` |

The gates of [SPEC §10](SPEC.md) stay with [prod-bench](../tools/prod_bench/README.md): G-Q1, G-A2 and the
throughput gates are defined on its protocol. [§8](#8-what-this-harness-does-not-decide) says where the two differ.

## 1. A full run on the GPU

One server, alone on the GPU. The last two flags are for the probe's sixteen streams (§6):

```sh
sparkplug serve artifacts/nemochonk-nano.splug --port 8000 --max-concurrency 16 --queue-capacity 16
```

Then, from the root of the repository:

```sh
E=tools/sparkplug-eval
R=/tmp/eval-$(git rev-parse --short HEAD)
URL=http://127.0.0.1:8000

python3 $E/openai_parity.py     --url $URL --out-dir $R --gate
python3 $E/batched_gsm8k.py     --url $URL --out-dir $R --gate \
    --dataset /path/to/gsm8k/test.jsonl --baseline /path/to/w25-v3/gsm.jsonl
python3 $E/needle_suite.py      --url $URL --out-dir $R --gate
python3 $E/concurrency_probe.py --url $URL --out-dir $R --gate
```

Each script prints a Markdown report. All of them can write to one directory, and none overwrites an earlier run
unless told to.

How long the stock model should take `[ESTIMATE]`, from the figures in [M2_NOTES.md](M2_NOTES.md) at f24d4d4:

| Script | Time | From |
|---|---|---|
| `openai_parity.py` | under a minute | at most 5,765 tokens, at the 105 tok/s of one stream. Longer if the model reasons although it is asked not to |
| `batched_gsm8k.py` | 5 to 6 minutes; one question at a time took 14.5 | 91,525 tokens in the run of §10, at the 290.5 tok/s of eight different prompts |
| `needle_suite.py` | 5 to 7 minutes | 1.11 million prompt tokens, at the 3,585 tok/s of a cold 8,139-token prompt. Nobody has timed a longer one |
| `concurrency_probe.py` | about 2 minutes | six passes a level, at the rates of §10 and §12 |

## 2. What the scripts have in common

| Option | Meaning |
|---|---|
| `--url URL` (or `--base-url`) | the server, with or without `/v1`; default `http://127.0.0.1:8000` |
| `--model ID` | a model that `/v1/models` lists; default: the first |
| `--api-key KEY` | bearer token, or `$SPARKPLUG_API_KEY`. It is never written to a report |
| `--extra-body JSON` | fields added to every request, for example `'{"x_mtp_k": 0}'` |
| `--out-dir DIR` | where to save the reports; without it they are only printed |
| `--overwrite` | replace an earlier run's files in that directory |
| `--gate` | exit 4 if a criterion could not be judged |
| `--label TEXT` | this side's name in the report; default `<server>-<model>` |
| `--request-timeout S` | how long a request may stay silent; default 900 s |

**Files.** `<kind>.json` and `<kind>.md`, where the kind is `parity`, `gsm8k`, `needle` or `probe`, and
`gsm8k.jsonl` with one row per question. The JSON has the server's own description, its build, the
configuration, every single result, the criteria with their verdicts, the harness's commit and the host's load
before and after. Stdout is the Markdown report alone; progress goes to stderr.

**Exit codes** are prod-bench's, except that a failed criterion gives 8 without `--gate` too:

| Code | Meaning |
|---:|---|
| 0 | nothing failed |
| 1 | the run failed: no server, or one that does not answer as an API does |
| 2 | the command line or a file is wrong |
| 4 | with `--gate`: a criterion could not be judged |
| 8 | a criterion failed |

## 3. `openai_parity.py`

```sh
python3 tools/sparkplug-eval/openai_parity.py --list                      # every check and what must hold
python3 tools/sparkplug-eval/openai_parity.py --only 'chat.*,errors.*'    # some of them
python3 tools/sparkplug-eval/openai_parity.py --wire-only                 # for a test model with random weights
```

It covers `/v1/models` and `/v1/models/{id}`, `/v1/chat/completions` (whole and streamed, tool calls,
`response_format`, `n`, `prediction`), `/v1/completions`, `/v1/responses`, `/tokenize`, `/detokenize` and the
error objects of all of them. A streamed reply is put together as OpenAI's SDKs do it, so a chunk that would
confuse an SDK is a failure even if a human could read it.

| Outcome | Meaning |
|---|---|
| pass, fail | the reply keeps the contract, or breaks it |
| unsupported | the server itself says that it lacks the feature: an unknown path, or an error that names the parameter. The core (models, plain and streamed chat, errors) may not be refused that way |
| not judged | the model's answer left nothing to judge, such as no second tool call where it could have made one |
| not applicable | the key checks, on a server without a key |

The criterion `parity` passes if every check that applies passes. One unsupported feature makes it "not judged".

**On sparkplug more is promised than OpenAI's reference says**, and a broken promise is a failure: the exact error
`code` and `param` of [API_AND_CLI.md](API_AND_CLI.md) §6, and the same tokens for the same request, streamed or
not (invariant I8). On any other server these are notes.

**Eight checks need a model that follows instructions**, such as "the model calls the function the question needs".
`--wire-only` leaves them out, and does not judge what is said in the others.

## 4. `batched_gsm8k.py`

This answers item 2 of [M2_NOTES.md](M2_NOTES.md) §11: GSM8K-300 again, eight questions at a time through the
server. Everything else is the run that gave the baseline its 289 of 300: the first 300 questions in file order,
the same instruction, temperature 0, `max_tokens` 1,024, no seed, no streaming.

- **The answer** is read from the content, never from the reasoning. It is the last match of the first pattern that
  matches at all: `#### N`, else `\boxed{N}`, else any number. It is compared as a number: `1,000` is `1000.0`.
- **Pairing.** `--baseline` takes per-item rows: the baseline's own `gsm.jsonl`, prod-bench's JSONL or JSON, or an
  earlier run of this script. Items pair by `idx`. A file with other answers is refused before the first request.
- **McNemar.** The exact two-sided test on the items that only one side got right:
  p = min(1, 2 · Σ<sub>k ≤ min(b, c)</sub> C(b + c, k) ÷ 2<sup>b + c</sup>).
- **Failed requests.** One that failed here counts as wrong and fails the criterion, in a short trial run too. One
  that failed in the baseline says nothing about the baseline, so the pairing cannot be judged. A 429 is no failure:
  the question is asked again after the time `Retry-After` names, up to 120 times.

**`G-Q1@c8` is not G-Q1.** It has the same two criteria, at least 285 correct and p ≥ 0.05, but SPEC words G-Q1
for one question at a time. Whether a run at c8 may stand for it is a decision for the SPEC. With `--concurrency 1`
the script reports `G-Q1` itself. The test is two-sided, so a run that is *better* than the baseline by more than
chance fails too, and the report says which side was better.

If no request failed, a run is "not judged" when it is not GSM8K-300 as the gate has it (`--limit`, `--max-tokens`,
or a field in `--extra-body` that can change an answer), when it has no baseline, and when the baseline file is itself
a sparkplug run.

`--candidate FILE` scores saved rows without a server. The JSON report says how it was measured, so it can be judged;
the JSONL alone does not, so it is only paired.

```sh
python3 tools/sparkplug-eval/batched_gsm8k.py --candidate /tmp/eval/gsm8k.json --baseline /path/to/w25-v3/gsm.jsonl
```

## 5. `needle_suite.py`

Fifteen prompts by default: 32K, 64K and 128K tokens (`k` is 1,000), the sentence at 0, 25, 50, 75 and 100 % of the
rows. The haystack is the study's delivery export, continued so that no row occurs twice. The sentence and the
question are the study's too.

- **Exact recall**: the reply, stripped of surrounding whitespace, is the identifier and nothing else. The report
  also counts replies that have it among other words. Those are misses.
- **Cold prompts.** Every prompt starts with a number of its own, so none finds the beginning of another in the prefix
  cache. If the server reports cached tokens all the same, the report says so. A second run on the same server
  needs another `--seed`.
- **Prefill tok/s** is the prompt's uncached tokens ÷ TTFT. The TTFT has the first decode steps in it, so this is a
  lower bound.
- **What does not fit is not judged**, and never shortened. 128K with 1,024 tokens for the answer fits the default
  context of 131,072.

With the stock tokenizer the prompts have 31,736–31,738, 63,420–63,424 and 126,731–126,734 tokens
`[MEASURED-CPU]`. For another tokenizer, set `--tokens-per-row` (default 55).

## 6. `concurrency_probe.py`

At each level (`--levels 1,4,8,16`) all streams start at one barrier, each with a prompt of about 500 tokens that no
stream sent before. The first pass is a warm-up, then `--passes` (3) are measured. Of the warm-up only a failure
counts: `streams@cN` passes if every stream of every pass finishes, and with no break of the chunk protocol.

| Figure | Definition, as in prod-bench |
|---|---|
| TTFT | from the request being written to the first chunk with text. The role chunk has none |
| ITL | between two chunks with text. A chunk holds every token of its step, so see "Tokens / chunk" |
| Decode tok/s | Σ(nᵢ − 1) ÷ (last chunk − first chunk) over all streams of a pass; mean ± sample SD over the passes |
| tok/s incl. TTFT | Σnᵢ ÷ (last end − first request) |
| Per stream tok/s | the median of (n − 1) ÷ (last chunk − first chunk) |
| TPOT | 1 ÷ that |
| p50, p95, p99 | pooled over all streams of all measured passes, interpolated as numpy does |

Mean batch and draft acceptance come from the server's `/metrics`. The JSON has the arrival of every chunk, so any
other statistic can be computed later. An asterisk marks a level whose streams did not all do the same work.

**Hanging up.** Then the last pass runs again, and every other stream hangs up: half of those after four chunks, the
other half 10 ms after asking, while the prompt is still queued or being prefilled. `aborts@cN` passes if the others
finish with the text they had before, if nobody gets an error, if `/healthz` shows no active and no queued request
within 15 s, and if a fresh round of N streams goes through. Only sparkplug promises the same text, so on another
server a change is reported and does not fail.

**Sixteen at once need `--max-concurrency 16 --queue-capacity 16`.** The first flag because the default is 8 slots. The
second because of `main`: its queue also holds the requests that a free slot is there for, until the engine picks them
up between two steps. With the default queue of 8, every burst of sixteen had seven refused with 429, with 16 slots as
with 8. With `--queue-capacity 16` none was `[MEASURED-CPU: 419038a, reference backend, a tiny test model]`. Since
5d1af9c, which is on `feat/w6-openai-parity` and not on `main`, free slots count first, and the default server takes
sixteen. A level with a 429 is "not judged".

## 7. Dry runs and tests

The tests have a mock server of the whole API. It also runs on its own, to try the scripts without a model:

```sh
python3 tools/sparkplug-eval/tests/mock_openai.py --port 18999 --step-ms 8 &
python3 tools/sparkplug-eval/concurrency_probe.py --url http://127.0.0.1:18999 --passes 1
kill %1

python3 -m unittest discover -s tools/sparkplug-eval/tests -v      # about 10 s
```

The mock can misbehave in 87 ways (`--faults`), each of which breaks one promise of the API. Every one of the 62 checks
is tested to fail on at least one of them.

**How the harness was checked** `[MEASURED-CPU]`, on 2026-12-22:

- **GSM8K.** The baseline's 300 recorded replies, served by the mock and scored through HTTP at c8, gave its own
  result back: 289 correct, no row different, p = 1.0.
- **Against prod-bench.** On the same server both wrote the same rows but for the latency: 300 on the mock, 12 on a CPU
  build of `main`. Each pairs with the other's JSONL; `prod-bench report` does not read this harness's JSON. On a mock
  with 10 ms steps, decode tok/s agreed within 0.6 % up to c8 and within 1.3 % at c16, and the median ITL within 0.1 ms.
- **The clock.** A chunk is stamped 0.1–0.3 ms after the server wrote it (median) and 2.4 ms at most, with up to 16
  streams. A step of eight streams takes about 40 ms.
- **The tests.** 53 deliberate breaks of the scripts, one at a time: the tests notice every one. They missed 10 of the
  first 48, so tests were added for those.

## 8. What this harness does not decide

- **G-Q1** is specified at concurrency 1 (§4).
- **G-A2** is prod-bench's `needle`: 32K, depths 10, 50 and 90 %, 256 tokens, the study's own three prompts.
- **The throughput gates** are `prod-bench decode` and `bench --gate`, on pinned prompts. The probe's rates are for
  comparing two builds on the same day with the same options.
- **G-Q2** (`spark-real-bench`) and **G-S1** (the soak) are other tools.
- **The stock model has not been run** with these scripts yet. All of the above is from the CPU: the mock, and both
  servers below with a tiny model of random weights. That shows that the wire protocol holds, and nothing about
  answers or speed.

## 9. What the servers say today

On 2026-12-22, `--wire-only`, CPU builds `[MEASURED-CPU]`:

| Server | Result | Exit code |
|---|---|---:|
| `feat/w6-openai-parity` (3b4059e) | 53 pass; the key checks pass too if the server has a key | 0 |
| `main` (419038a) | 26 pass, 26 unsupported, 1 fail | 8 |

- **`main` has no** `/v1/models/{id}`, `/v1/completions`, `/v1/responses`, `/tokenize`, `/detokenize` or `n` above 1,
  and it ignores `prediction`. All of that is on `feat/w6-openai-parity`.
- **The one failure on `main`** is `errors.method`: a GET on `/v1/chat/completions` is a 405 with an empty body, where
  OpenAI's clients expect an error object.
- **JSON output** (`json_object`, `json_schema`) is refused by the server on every branch. Until that changes, a
  full run is "not judged" at best, and exits 4 with `--gate`. `--wire-only` leaves those checks out.
- **Two differences from OpenAI are reported as notes.** A tool call cut off by `max_tokens` ends with `tool_calls`, not
  `length`, which is on purpose ([M3_SERVER_NOTES.md](M3_SERVER_NOTES.md), item 10). And `usage` does not say how much
  of a prediction was accepted (`accepted_prediction_tokens`).
- **One is not looked at**: `created` in `/v1/models` is the time of the request, so it changes from call to call.

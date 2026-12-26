# SPEED-Bench runner

`speed_bench.py` runs NVIDIA's SPEED-Bench, a benchmark for speculative decoding, against a running Sparkplug
server and reports, for each task category and for the whole run:

- the **acceptance rate of each draft position**, conditional and joint,
- the **acceptance length** (tokens per verification step),
- **decode tok/s**, of all streams together and of each stream.

It needs Python 3.10 or later and nothing beside the standard library.

```sh
sparkplug serve model.splug --mtp-k 2 --k-policy fixed &            # the server under test: nobody else may use it
python3 tools/speed_bench/speed_bench.py --base-url http://127.0.0.1:8000 \
    --max-per-category 8 --concurrency 8 --temperature 0 --max-tokens 256 --seed 1 \
    --json-out k2.json --save-outputs k2.answers.jsonl
python3 tools/speed_bench/compare_outputs.py k0.answers.jsonl k2.answers.jsonl      # the same answers at every K?
```

## The benchmark

| | |
|---|---|
| Dataset | <https://huggingface.co/datasets/nvidia/SPEED-Bench>, pinned to revision `9a5e0b3efca111030a2c0fbaa05180d33f06d0d4` (v1.1) |
| Paper | Abramovich et al., ICML 2026, <https://arxiv.org/abs/2604.09557> |
| Blog | <https://huggingface.co/blog/nvidia/speed-bench>; cited in <https://developer.nvidia.com/blog/co-designing-ai-models-using-speculative-decoding-for-faster-llm-inference/> |
| Official measurement framework | AIPerf, <https://github.com/ai-dynamo/aiperf>; tutorial <https://docs.nvidia.com/aiperf/tutorials/datasets-inputs/profile-with-speed-bench-dataset>; its script that prepares the dataset: <https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/dataset/loader/vendor/speed_bench_prepare.py> |
| Earlier framework (deprecated) | <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/specdec_bench> |
| Licence of the data | NVIDIA Evaluation Dataset License Agreement (`nvidia-evaluation-dataset-license`, `License.pdf` in the dataset repository), and the licences of the sources it was built from (MIT, Apache-2.0, CC BY 4.0 and others) |

Splits (`--split`):

| Split | Rows | Categories |
|---|---:|---|
| `qualitative` (default) | 880, 80 a category | coding, humanities, math, multilingual, qa, rag, reasoning, roleplay, stem, summarization, writing |
| `throughput_1k`, `_2k`, `_8k`, `_16k`, `_32k` | 1,536 each | low_entropy, mixed, high_entropy |
| `throughput_100k` | 384 | low_entropy, mixed, high_entropy |

A row has `question_id`, `category`, `sub_category`, `turns` (a list of user turns), `source`, `src_id`,
`difficulty` and `multiturn`.

### No data in this repository

The licence of the dataset does not allow its rows in a repository under Apache-2.0, so **none of them is
here, and none may be committed**: not as a fixture, not in a test, not in a report. The runner downloads the
Parquet file of a split from the Hub when it needs it, into `--cache-dir` (default `/tmp/speed-bench-cache`,
or `$SPEED_BENCH_CACHE`), under the revision and the path the Hub has it at. A file is checked against the size
and SHA-256 that the Hub lists for the revision; for the `qualitative` split of the pinned revision both are
constants of `dataset.py` (363,713 bytes), and a cached copy needs no network at all. The JSON output holds no
text of a prompt or of an answer. `--save-outputs` writes the model's answers, which are not dataset rows, but
keep those files out of the repository too. The tests use rows that were made up for them (`fixture_rows.py`).

### Masked rows

Many rows are masked on the Hub: their turns hold the sentence
`FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH`, sometimes followed by a template
such as `Summarize:\n\n{article}`, and the text has to be fetched from the source dataset the row names. A row
is masked if any of its turns holds that sentence. **Masked rows are counted and left out** (`--masked skip`, the
default); `--masked fail` refuses to run while there are any. Both the terminal and the JSON say, for each category,
how many rows there are, how many are masked, how many were resolved, how many can be sent and how many were
sent:

```
category       total  masked  resolved  unmasked  skipped  selected
coding            80      10         0        70       10         8
…
```

In the `qualitative` split of the pinned revision 494 of the 880 rows are masked. Unmasked are: coding 70,
humanities 8, math 18, multilingual 47, qa 80, rag 63, reasoning 4, roleplay 10, stem 6, summarization 0,
writing 80 (counted by this runner on the pinned file).

**The hook for the full benchmark** is `--resolved-file FILE.jsonl`: a line a row, each with `question_id` and
either `turns` (a list of strings) or `messages` (of which the `user` ones are the turns). That is what the
official script writes:

```sh
python -m aiperf.dataset.loader.vendor.speed_bench_prepare --config qualitative --dataset-revision v1.1 \
    --format raw --output-dir ./speed-bench-data
python3 tools/speed_bench/speed_bench.py --resolved-file ./speed-bench-data/qualitative.jsonl …
```

The turns of a masked row come from that file then (`resolved` in the counts); a row that was never masked keeps
the text of the Hub. The script downloads the source datasets under their own licences, and one of them is gated.

## Flags

Server:

| Flag | Default | |
|---|---|---|
| `--base-url URL` | `http://127.0.0.1:8000` | The server, without `/v1`. |
| `--model NAME` | first name of `GET /v1/models` | The `model` of every request. |
| `--api-key KEY` | `$SPARKPLUG_API_KEY` | Bearer token. |
| `--timeout S` | 600 | Seconds a request may wait for its next bytes. |
| `--no-metrics` | | Do not scrape `/metrics`: rates only, `acceptance` is `null`. For a server without Sparkplug's series. |

Dataset:

| Flag | Default | |
|---|---|---|
| `--split NAME` | `qualitative` | One of the seven splits above. |
| `--categories A,B,…` | `all` | The categories to run. They run in alphabetical order. |
| `--max-per-category N` | all | Send the first N unmasked rows of each category, in the order of the file. |
| `--turns all\|first` | `all` | `all`: every turn of a row in order, each request with the turns and the model's own answers before it. `first`: the first turn only. |
| `--continue-after-truncation` | off | With `--turns all`: go on after an answer that `--max-tokens` cut short. By default the conversation ends there, as in the official tooling, since the next turn would follow half an answer. |
| `--cache-dir DIR` | `$SPEED_BENCH_CACHE` or `/tmp/speed-bench-cache` | Where the dataset files are kept. |
| `--revision REV` | the pinned revision | Another revision of the dataset; its files are listed by the Hub then. |
| `--hf-endpoint URL` | `$HF_ENDPOINT` or `https://huggingface.co` | The Hub, or a mirror. `$HF_TOKEN` is sent if it is set. |
| `--dataset-file FILE` | | Rows from a Parquet or JSONL file instead of the Hub (may be repeated): your own prompts in the schema above; `question_id`, `category` and `turns` are required. |
| `--resolved-file JSONL` | | Turns for masked rows, see above. |
| `--masked skip\|fail` | `skip` | What to do about rows that are masked and not resolved. |

Generation:

| Flag | Default | |
|---|---|---|
| `--concurrency N` | 1 | Conversations in flight at once. A category with fewer rows than N has fewer streams. |
| `--temperature T` | 0 | 0 is greedy. The benchmark reports 0 and 1. |
| `--max-tokens N` | 4096 | Output budget of each answer; 4096 is the cap the benchmark recommends. |
| `--seed N` | none | The `seed` of every request, the same for all. |
| `--no-stream` | | One JSON answer instead of SSE: no TTFT and no decode rate, only `output_tps`. |
| `--extra-body JSON` | `{}` | Fields added to every request, e.g. `'{"x_cache": "bypass"}'` so that a prompt that comes again is computed again. Only the integer `1` is allowed for `n`. The runner owns `model`, `messages`, `max_tokens`, `max_completion_tokens`, `temperature`, `seed`, `stream` and `stream_options`. |
| `--warmup N` | 1 | Rounds of `--concurrency` short requests before the first category. They are sent before the first scrape and are in no figure. |

Output:

| Flag | |
|---|---|
| `--json-out FILE` | The results, see "Output". |
| `--save-outputs FILE` | Every answer as a line of JSON, for `compare_outputs.py`. |
| `--label TEXT` | A name for the run, copied into the JSON. |
| `--quiet` | No progress on stderr. |

Exit status: 0; 1 if a request or a scrape failed (the JSON is written all the same, with the failures in it); 2 for
a usage error, a dataset that cannot be had or a server that does not answer.

## How a run goes

1. The rows are loaded and selected; the table of counts is printed.
2. The warm-up requests are sent.
3. For each category, in alphabetical order: scrape `/metrics`, send the category's conversations with
   `--concurrency` of them in flight, wait for all, scrape again. The differences of the counters are the
   category's.
4. The figures of the whole run (`overall`, row `all`) are computed from the sums of the categories' counts,
   tokens and seconds, never as a mean of the categories' ratios.

The counters are those of the whole server, so **the server must serve nothing else during a run**. To see
whether that held, compare `acceptance.server_decode_tokens` with `completion_tokens`: the tokens the server
counted in decode steps and the tokens the client was told of.

Requests are `POST /v1/chat/completions` with `stream: true` and `stream_options.include_usage`, the token counts
are those of the server's `usage`. Draft length and drafter are properties of the server, not of a request: start
it with `--mtp-k K --k-policy fixed` for a fixed draft length, `--k-policy auto` for the engine's own choice,
`--drafter hybrid` for the host drafter, and give each run a `--label`.

Each request needs a single choice (index zero if present) ending in `stop` or `length`. An empty answer or
one containing only reasoning is valid. A stream also needs `[DONE]` and can carry a final usage event with
empty `choices`. An error or incomplete reply ends that conversation and contributes no tokens to the client
rates. A failed warm-up stops the run before measurement.

## What is computed

### Acceptance (arXiv:2604.09557, Eq. 1)

From the differences of these series between the two scrapes of a category:

| Series | |
|---|---|
| `sparkplug_decode_step_by_shape_seconds_count{streams,k,source}` | decode steps, by the drafts `k` in their window and who drafted |
| `sparkplug_decode_step_by_shape_seconds_sum{streams,k,source}` | the seconds those steps took |
| `sparkplug_draft_tokens_total{streams,k,source,position}` | drafts verified at a position (from 0) |
| `sparkplug_draft_tokens_accepted_total{streams,k,source,position}` | drafts accepted at a position |
| `sparkplug_mtp_drafted_total{position}`, `sparkplug_mtp_accepted_total{position}` | the same for the MTP drafter alone, without `k`: the fallback (`"source": "mtp_totals"`) |

A step of one stream verifies a window of `k` drafts and accepts the first `n` of them, those that are the tokens the
model would have produced itself. A matched stop token counts as the last accepted draft. Positions count from
1 here. For position i, `drafted_i` counts windows that held a draft there and `accepted_i` counts those that
accepted it.

1. **Conditional acceptance rate** `AR_i = P(accept x_i | x_<i accepted) = accepted_i ÷ reached_i`, where
   `reached_i` are the windows with a draft at position i whose drafts before it were all accepted:
   `reached_1 = drafted_1`, and `reached_i` is the sum of `accepted_{i-1}` over the windows that are at least i
   deep. With one draft length for all steps that is `accepted_{i-1}`.
2. **Joint acceptance rate** `P(accept x_1..x_i) = accepted_i ÷ drafted_i`. With one draft length it equals
   `AR_1 · … · AR_i` (`eq1_product`); where the engine picks the length step by step (`--k-policy auto`) the two
   differ, because a deeper window is not a random one.
3. **Acceptance length** `AL = 1 + accepted draft tokens ÷ verification steps` assumes a bonus token on every
   step. A matched stop ends the window without that bonus, so AL can exceed the server's `mean_a`, which
   counts the tokens actually emitted. Every decode step counts, also one that verified no draft, so at
   K = 0 it is 1. With γ drafts in every step this is Eq. 1, `AL = 1 + Σ_{i=1..γ} Π_{j=1..i} AR_j`. Two more
   are given: `acceptance_length_drafted_steps` over the steps with at least one draft, and
   `acceptance_length_eq1`, Eq. 1 with the measured `AR_i`: what a drafter makes that proposes γ drafts in every
   step.
4. `acceptance_rate` is accepted ÷ proposed draft tokens over all positions, AIPerf's `accept_rate`.

`exact` is `false` if the windows that reached a position cannot be told from the counters, which happens only
with the fallback series when steps had different draft lengths; `AR_i` for i ≥ 2 is then a lower bound.
`by_source` has all of this for each drafter (`mtp`, `lookup`, …) alone.

### Rates

All times are the client's, on one monotonic clock; a chunk is a server-sent event with text.

| Figure | |
|---|---|
| `ttft_s` | request sent → first chunk |
| a stream's decode tok/s (`requests[].decode_tps`, `stream_decode_tps`) | `completion_tokens · (chunks − 1) ÷ chunks ÷ (last chunk − first chunk)` |
| `decode_output_tps` | the same tokens of all streams ÷ the time in which at least one stream was between its first and last chunk (`decode_s`): the output tokens per second of the active streams (Output TPS) |
| `mean_active_streams` | the sum of the streams' decode times ÷ `decode_s` |
| `output_tps` | all completion tokens ÷ `wall_s`, the time from the first request of a category to its last answer, prefill and queueing included |

A step commits several tokens and the server sends them in one chunk, so the tokens of the first chunk arrive at
the moment the decode time starts and must not be counted in it. How many they are is not in the stream; a stream's
rate takes the first chunk to hold as many as the others on average. For a server that sends a token a chunk
that is the usual `(tokens − 1) ÷ time`. Without this a longer draft would look faster by its first chunk alone.

## Output

`--json-out` writes one object, `"schema": "sparkplug.speed_bench/1"`:

```
schema, label, started_at, finished_at
dataset      repo, revision, split, origin ("hub" | "file"), files [{path, bytes, sha256}], resolved_file, mask_placeholder
server       base_url, model, models_entry (the entry of GET /v1/models, with x_sparkplug: arch, recipe, artifact_uuid, mtp_k, …)
settings     concurrency, temperature, max_tokens, seed, turns, continue_after_truncation, stream, extra_body, warmup,
             max_per_category, categories, masked, scrape
rows         categories {<category>: {total, masked, resolved, unmasked, skipped_masked, selected}}, all {…}
categories   {<category>: RESULT}
overall      RESULT
requests     [{category, question_id, turn, ok, error, status, finish_reason, prompt_tokens, cached_tokens, completion_tokens,
               tokens_estimated, chunks, sent_s, first_s, last_s, done_s, ttft_s, decode_tps}]     times from the start of the run
scrape_errors [{category, error}]
```

`RESULT`:

```
conversations, requests, errors, truncated (answers that ended at --max-tokens)
prompt_tokens, cached_prompt_tokens, completion_tokens
wall_s, output_tps, decode_s, decode_output_tps, mean_active_streams
stream_decode_tps, ttft_s        {n, mean, median, min, max, p25, p75} over the requests
acceptance                       null with --no-metrics or after a failed scrape, else:
  source                         "by_shape" | "mtp_totals" | null (the server has none of the series)
  gamma                          the deepest position that was drafted
  verify_steps, drafted_steps    decode steps; those with at least one draft
  steps_by_k                     {"0": n, "1": n, …} steps by the drafts in their window (null with the fallback)
  step_ms_by_k                   {"0": ms, …} mean time of such a step, as one stream sees it: a step over eight streams
                                 counts eight times, each time in full
  proposed_draft_tokens, accepted_draft_tokens, acceptance_rate
  acceptance_length, acceptance_length_drafted_steps, acceptance_length_eq1
  exact
  positions                      [{position, drafted, accepted, reached, conditional, joint, eq1_product}]
  by_source                      {<source>: the same without the server_* fields}
  server_decode_tokens           tokens the server committed in decode steps
  server_mean_accepted_tokens, server_decode_tokens_per_second     the server's own gauges after the category: the first
                                 over the whole life of the process, the second of the last request that finished
```

A figure that cannot be computed is `null`. New fields may be added under the same schema name; a field that
changes its meaning changes the name.

## The same answers at every draft length

Speculative decoding must not change the answers. `--save-outputs` writes one line per request with
`category`, `question_id`, `turn`, `ok`, `finish_reason`, `completion_tokens`, `tokens_estimated`, `content` and `reasoning`, and

```sh
python3 tools/speed_bench/compare_outputs.py reference.jsonl other.jsonl [more.jsonl …] [--json-out FILE]
```

holds every other file against the first: an answer is identical if its text, its reasoning text, its finish
reason and its reported number of tokens are. If either count is estimated (or its provenance is absent
from an older file), count equality is unknown: otherwise equal answers are counted under `unknown_counts`
and do not qualify for an exact-success exit. An unverified count alone does not establish a divergence.
A turn after one that differs had another history and is counted as `after_divergence`, not as a difference of its own. It prints the counts and the first differences and exits 0
only if every file agrees with the first on every answer. Use `--temperature 0`; with sampling, answers are only
comparable between servers that draw the same numbers for the same `--seed`.

Both files must contain records with nonempty string IDs and categories, a nonnegative integer turn and
a boolean `ok`. A successful record needs string `content` and `reasoning`, a finish reason of `stop` or
`length` and a nonnegative integer `completion_tokens`. If present, `tokens_estimated` must be a boolean; only an explicit
false means the count was reported. Comparison JSON uses schema `sparkplug.speed_bench_compare/2`. Failed records
can have null results and never count as agreements. Differences, unverified counts and failed requests give exit status 1.
Empty files, malformed records and duplicate keys give exit status 2. Compare the selected prompt inventory separately if both files could
have been cut short at the same point.

## Files

| | |
|---|---|
| `speed_bench.py` | the runner |
| `compare_outputs.py` | answers of several runs against each other |
| `dataset.py` | download, check, masked rows, selection |
| `parquet_lite.py` | a reader for the dataset's Parquet files (Snappy or GZIP, PLAIN and dictionary pages, lists of strings); for a file it cannot read, `dataset.py` uses pyarrow if that is installed |
| `metrics.py` | scrapes and everything computed from them |
| `fake_sparkplug.py`, `fixture_rows.py` | a stand-in server and made-up rows for the tests |
| `test_*.py` | `tools/ci/ci.sh tools` runs them; no GPU, no network beyond 127.0.0.1 |

# The evaluation harness

After a change to the engine, one command says whether the answers got worse, and how small a loss it could have seen:

```sh
E=tools/sparkplug-eval
python3 $E/paired_eval.py --compare none --out-dir results/before                          # before the change
python3 $E/paired_eval.py --compare none --out-dir results/after --before results/before   # and after it
```

The answer is at the top of the second report. For example:

> **The answers did not get worse.** Of 720 questions, 4 were right before and are wrong now, and 3 the other way
> round (p = 1.0000). A loss of 1.8 points would have shown in 80 % of runs.

`tools/sparkplug-eval` needs only the standard library of Python 3.10 or later. It speaks HTTP to a running server
and uses no GPU of its own.

## 1. Which question, which tool, which command

[prod-bench](../tools/prod_bench/README.md) is the other tool. Where both could do a thing, prod-bench does it: it
alone judges the gates of [SPEC §10](SPEC.md), and all that is about speed. `$E` is `tools/sparkplug-eval`, `$U` the
server's address, `$B` a directory with results of the baseline.

| Question | Tool | Command | Judges |
|---|---|---|---|
| Did a change to the engine make the answers worse? | sparkplug-eval | `$E/paired_eval.py --url $U --out-dir NEW --before OLD --gate` | `answers@before` |
| Do drafts, simultaneous requests, the prefix cache or a constraint cost answers? | sparkplug-eval | the same command; `--compare k,streams,cache,constraint` is its default | `answers@…`, `same-text@…`, `conforms@constraint` |
| Do they cost GSM8K answers? | sparkplug-eval, which has prod-bench ask | the same, with `--gsm8k test.jsonl` | the same |
| Is GSM8K as good as the baseline's? | prod-bench | `prod-bench gsm8k --url $U --dataset test.jsonl --gsm8k-baseline $B/gsm.jsonl --gate` | G-Q1 |
| Are practical tasks solved as well as by the baseline? | prod-bench | `prod-bench real-bench --url $U --harness DIR --baseline $B --out-dir NEW --gate` | G-Q2 |
| Is another quantization of Qwen4 as good as its released form? | prod-bench | the last two, with the released form as the baseline ([§4.2](#42-g-qw4-int4-fp8-against-the-released-form)) | the p of G-QW4 |
| Does the model find a sentence in 32K tokens? | prod-bench | `prod-bench needle --url $U --gate` | G-A2 |
| In 64K, at five depths? | sparkplug-eval | `$E/needle_suite.py --url $U --gate` | `needle-64k` |
| In 131,072 or 524,288? | prod-bench | `prod-bench long --url $U --context 131072 --gate` | G-L128, G-L512 |
| Does the server keep OpenAI's API contract? | sparkplug-eval | `$E/openai_parity.py --url $U --gate` | `parity` |
| What do the others notice when some clients hang up? | sparkplug-eval | `$E/concurrency_probe.py --url $U --gate` | `streams@cN`, `aborts@cN` |
| How fast is it for one user? | prod-bench | `prod-bench decode --url $U --temperatures 0,0.6 --gate` | G-D1, G-D2 |
| How fast for several, and does a stream's text depend on the others? | prod-bench | `prod-bench decode --url $U --prompts suite --gate` | G-B4, G-B8, G-B16, G-I1 |
| How fast for 1 to 16 users at every K, against the last result? | prod-bench | `prod-bench matrix --url $U` | worse, better, the same |
| Are the tokens the same at every K, on the engine itself? | sparkplug | `sparkplug bench ARTIFACT --suite exactness --gate` | G-X1 |
| What got slower between two results? | prod-bench | `prod-bench diff --before OLD --after NEW --gate` | worse, better, the same |

GSM8K at eight questions a time had a script here that judged it by the rules of G-Q1. Two judges of one gate can
disagree, so it is gone (`git show 5d4feb6:tools/sparkplug-eval/batched_gsm8k.py`). `prod-bench gsm8k
--gsm8k-concurrency 8` measures the same, pairs it with the baseline and holds it to the same limits as `G-Q1@c8`; G-Q1
itself is judged at one at a time.

## 2. Did the answers get worse?

`paired_eval.py` asks the 720 questions of [§3](#3-the-questions) as users ask: eight at once, with as many drafts as
the engine likes, and with prompts that the prefix cache knows. Then it changes one thing at a time and compares the
verdicts question by question.

| Axis | The way that is tried | against | The same text? |
|---|---|---|---|
| `before` | the server as it is now | the `served` arm of an earlier report (`--before`) | not asked |
| `k` | drafts as the engine chooses | none: `x_mtp_k: 0` | promised |
| `streams` | eight questions at a time (`--streams`) | one at a time | promised |
| `cache` | prompts from the prefix cache | cold ones: `x_cache: "bypass"` | promised |
| `constraint` | replies held to their schema: `response_format`, and tools with `strict: true` | free ones | no |

**K** is the engine's own choice for every step unless the server was started with `--k-policy fixed`. The report names
the server's K, `auto` or a number.

`before` alone takes one pass over the questions, the *arm* `served`. That is the quick form above,
`--compare none`. Each other axis takes one more arm.

**The text is judged too, on sparkplug.** It promises that a token depends on the prompt, the sampling and the seed
alone, not on K, on the neighbours or on where the prompt came from ([ARCHITECTURE.md](ARCHITECTURE.md) §7.2, I8, which
names the tolerance that is left: rows that a decode step computed and a later prompt takes from the cache). So
`same-text@…` fails on the first text that differs, long before enough answers are lost to notice. No other server
promises that, and there it is not judged.

### 2.1 What a loss is

An answer is *lost* if it is right in the way it is compared with and wrong in the way that is tried, and *gained* in
the reverse case. If the change does nothing, a question that changes sides is as likely to go one way as the other.
The exact McNemar test says how unlikely the split is:
p = min(1, 2 · Σ<sub>k ≤ min(lost, gained)</sub> C(lost + gained, k) ÷ 2<sup>lost + gained</sup>).

`answers@…` fails if more are lost than gained, with p < 0.05 over all questions or p < 0.05 ÷ 3 within one of three
suites. So a loss in one suite is not made up for by a gain in another, and an axis without any loss fails in at most
5 % of runs.

**"No difference" comes with the loss that would have shown**, the minimum detectable effect (MDE) at 80 % power. That
is the smallest true loss that this many questions, with as much changing sides at random as there was in this run,
turn up in 80 % of runs. In points, for the share of questions that change sides at random *each way*:

| Questions | none | 0.5 % | 1 % | 3 % |
|---|---:|---:|---:|---:|
| 240, one suite (tested at 0.05 ÷ 3) | 3.8 | 5.0 | 5.9 | 7.9 |
| 300, GSM8K as G-Q1 has it | 2.6 | 3.5 | 4.1 | 5.7 |
| 720, the three suites | 1.1 | 1.8 | 2.2 | 3.3 |
| 1,020, with GSM8K | 0.8 | 1.4 | 1.8 | 2.7 |

With nothing changing sides, six questions have to be lost before p is below 0.05, whatever their number. G-Q1 for
comparison: sparkplug lost 3 and gained 4 of the baseline's 300 answers ([M2_NOTES.md](M2_NOTES.md) §10). That is
1.2 % each way, so a loss of 4.2 points would have shown in 80 % of runs.

A run that could have missed a loss of 5 points passes nothing (`--must-see`): it is "not judged", and `--items` has
to go up.

### 2.2 What is not judged

A comparison says nothing if the two arms did not differ in the thing it is named after. So the server's own counters
are read, and these are "not judged", with the reason:

| Axis | when |
|---|---|
| `k` | the server drafted nothing on its own, or drafted although it was asked not to |
| `streams` | fewer than half as many requests ran at once as were sent, or the arm of one had company |
| `cache` | the served arm has incomplete cache usage or less than 90 % of its prompt tokens came from the cache, or the cold arm lacks proof of bypass |
| `constraint` | the server refuses `response_format`, or takes it and does not hold the reply to it. Two requests find that out first: "Say hello" with a schema that wants a number, and a call for blue where only red and green are allowed |
| any | too few questions, or fewer right answers to begin with than the loss that would show; or a reply that may have been cut off, unless the others show a loss |

A gate that has nothing to look at is not judged either: `same-text@…` if no question was answered both ways,
`conforms@constraint` if no held reply came whole, and `requests` if nothing was asked. `whole-replies` is there only if
a reply that looks right may have been cut off, and is never judged.

With `--gate` one of these gives exit code 4.

Cache usage is checked on every successful suite reply, including resumed replies. Each must report a positive prompt
token count and a cached token count between zero and that count. The served arm must meet the coverage and 90 %
requirements before the cold arm is asked. Every successful cold reply must report zero cached tokens to establish
bypass. The report shows observed cache hits, missing counts and invalid counts; positive cached counts on incomplete
or invalid pairs are marked as unverified, not as proof. Usage does not change how an answer is scored.

A loss is a loss, even on an axis where the arms were not clean. It is reported as one.

### 2.3 How the questions are asked

- **Greedy, with little reasoning.** Temperature 0 and `reasoning_effort: "low"`, whole replies, 1,024 tokens at most.
  `--sampling stock` samples as the model's makers advise ([§4](#4-the-models)), each question with a seed of its own
  that is the same in every arm. `--effort` asks for more reasoning.
- **Each prompt is sent twice**, first with `max_tokens: 1`. The engine keeps a state at the prompt's end, so the
  second time only its last token is computed ([ARCHITECTURE.md](ARCHITECTURE.md) §8.2). Without that, a question
  would mostly be cold and the arms would hardly differ. Only `cold` sends it once.
- **A failed request** fails `requests`, and the exit code is 8. The answer counts as wrong in the way that is tried;
  in the other one it says nothing, and the question is left out. A 429 is no failure: it is waited out as long as
  `Retry-After` says.
- **A reply that is no chat completion**, such as one without a message, is a failed request although its status is 200.
  It costs its own question. The report counts such replies by themselves.
- **A server that dies** ends the run after 16 failures in a row; replies that are no chat completion do not count
  towards them. What was compared by then is still reported.
- **`--resume` goes on with a run that was cut off**, in the same `--out-dir`. It asks what has no answer there, and
  sends again what had failed. If the server (its build too), the questions, the sampling or the comparisons are not the
  same, it says what differs and touches no file (exit code 2). The address, `--must-see`, `--gate` and `--label` may be
  others. A second run is kept out of a directory that one is writing to.
- **`--before` refuses a run that was not like this one:** other questions, sampling, effort, budgets or number of
  streams. A longer run will do, since a shorter one asks its first questions. If both reports name the same build,
  the report says so.

### 2.4 GSM8K with it

`--gsm8k test.jsonl` has `prod-bench gsm8k` ask GSM8K-300 in the arms `served`, `k0` and `alone`, and pairs the rows it
writes (`--prod-bench` names the binary). prod-bench scores them. It sends each prompt once, so they say nothing about
the cache, and they have no schema to be held to. For `answers@before` the earlier run needs GSM8K too: without it, that
comparison is about the suites alone, and the report says so.

## 3. The questions

Three suites of 240 questions, made from a seed (`suites.py`). Every answer is checked by code, never by a model.
`python3 $E/suites.py tools --items 4` prints some with their answers.

| Suite | A question | Right is |
|---|---|---|
| `tools` | One of six toolboxes of four or five functions, and a request. A quarter each: one call; two or three calls in one reply; nested, listed or computed arguments; a request that none of the functions fits | exactly the calls the request needs, in any order, with exactly its values. For the last quarter: no call, and an answer in words |
| `json` | A note of one of eight kinds (invoice, job, outage, product, booking, water sample, flat, book) and a JSON schema. The notes have decoys, such as a cancelled invoice number or last year's price | one JSON object that conforms to the schema and has every value of the note. A code fence around it is let pass |
| `quote` | A report of about 5,000 tokens in which some thirty stations say the same things in the same words with other figures, and a question about one of them | the one sentence that has the answer, to the letter, and the answer |

- **Values are compared, not strings:** 5.0 is 5, a null is the same as a missing optional argument, and the order
  counts only where the question fixes it. A text has to be equal to the letter.
- **No question is asked twice** in a suite. `--seed` asks others, `--items` more or fewer, and the first ones stay the
  same.
- **`quote` goes round four documents at a time**, twelve questions each, one for each twelfth of the document. With
  the cache a document is read once up to its last checkpoint.
- **A wrong answer has a reason**, one of 19 names such as "wrong arguments", "breaks the schema", "misquoted", "cut
  off" or "control token". The report counts them for each arm, and the JSON Lines file has every reply in full.
- **A reply that was cut off is not right**, also if what there is of it would be: the rest could have been a second
  call or another answer. Its detail says whether `max_tokens` ended it, or the server earlier than that. GSM8K keeps the
  rule of the baseline's harness, which reads the answer from what there is and counts the cut ones beside it.
- **A reply with calls may have been cut off without a word**: sparkplug says `tool_calls` then too
  ([M3_SERVER_NOTES.md](M3_SERVER_NOTES.md), item 10), unless the reply is held to its tools. One that would be right is
  "not judged" if it has as many tokens as `max_tokens`, if prompt and reply fill the context, or if the server does not
  say how many they have. A whole reply can be that long as well, since its end token counts. With tokens to spare it
  is taken for whole, if no full `--kv-pool` can have ended it.
- **A full pool ends replies with tokens to spare.** So `/metrics` is read before and after each question of `tools`
  that is not held to them. If `kv_pool_ended_total` stayed as it was, or the server has no pool, the pool did not end
  the reply. If it grew, one of the replies made meanwhile was cut off, and nothing says which: a whole one is "not
  judged" then too. Nor is one whose counters are missing or started anew, or that an earlier version wrote down without
  them, for `--resume` and `--before` alike. `/v1/responses` tells of each reply: the `status` of a cut one is
  `incomplete`.

**None of these questions has met a model yet.** Nobody knows how many NemoChonk gets right. If hardly any are, there is
nothing to lose, and the run says so and is not judged.

## 4. The models

What the harness has to know about a model is in a file of `tools/sparkplug-eval/models/`. The server names its
architecture, and so the file is found. `--profile` names another, or the path of one of your own. A file with an
unknown or a missing setting is refused.

| | NemoChonk-Nano | Muse-Glimmer-1.5-30B | Qwen4-35B-A3B |
|---|---|---|---|
| File | `nemochonk-nano.json` | `muse-glimmer.json` | `qwen4.json` |
| Judged recipe | `mxfp4`, `w25-int4-mxfp8` | `packed-int4` | `fp8`, `nvfp4` |
| For reference only | none | `int4` | `int4-fp8` |
| Makers' sampling | temperature 1.0, top_p 1.0, min_p 0.005 | temperature 1.0, top_p 0.95, top_k 64 | temperature 1.0, top_p 0.95, top_k 20 |
| `reasoning_effort` | low, high, max; default high | low, medium, high, xhigh; default xhigh | off, low, high, xhigh; default high |
| In the suites | low | low | low |
| Reasoning comes in | `reasoning` (or `reasoning_content`) | the same | the same |
| End tokens | `</s>` (2) | `<\|end_of_text\|>` (200001), `<\|eot\|>` (200008) | `<\|im_end\|>` (248046), `<\|endoftext\|>` (248044) |
| Suites | `tools`, `json`, `quote`, GSM8K | the same | the same |
| Tokens for an answer | 1,024 | 2,048; GSM8K 1,024 | 2,048; GSM8K 1,024 |
| Axes | all | all | `streams`, `cache`, `constraint` |
| Why not the others | – | – | `k`: the release has a draft layer, but sparkplug opens the model without it |

The sources of each figure are in the files. An answer that has one of the model's control tokens in it is wrong.

### 4.1 Which recipes are judged

Those in the table's row "Judged recipe": the two that `convert` makes of NemoChonk, the released forms of the others. Every
recipe in the row is a quantized one. In the files the row is the key `recipes.stock`, which keeps its name for the
files there are and does not say that the weights are the original ones. Any other is refused: exit code 2, before
the first question.
`--reference-only` runs it all the same. Then the report has every figure and **every criterion is "not judged"**.

- **Qwen4 `int4-fp8`** is sparkplug's own re-quantization, so it is not judged. It is there for gate G-QW4 and for
  nothing else.
- **Muse-Glimmer `int4`** is one too: sparkplug's converter made it from the BF16 release, and refuses to now. The one
  that is judged is `packed-int4`, the INT4 release of its makers with every number unchanged ([MUSE_W7](MUSE_W7.md) §1).
  `k` needs their drafter in the artifact (`convert --drafter`); without it the server says K = 0, and `k` is not judged.
- **NemoChonk has two**, `mxfp4`, the default ([ADR-018](ADRs/ADR-018-mxfp4-experts-by-default.md)), and
  `w25-int4-mxfp8`. This harness compares answers of one artifact with one another, so either is judged. With an
  earlier report (`--before`) of the other recipe it compares the two recipes, and not the engine then and now; the
  report names both. prod-bench's G-Q1 and G-Q2 are judged in `w25-int4-mxfp8` only: the baseline they are paired with
  has those weights.

### 4.2 G-QW4: `int4-fp8` against the released form

[ADR-014](ADRs/ADR-014-muse-qwen4.md) asks for the harnesses of G-Q1 and G-Q2 with the released form in the baseline's
place, and p ≥ 0.05 on both. prod-bench has both. Its `--gate` would judge G-Q1 and G-Q2, which are about NemoChonk, so
it is left out here, and the p in the report counts. One server at a time:

```sh
# sparkplug serve qwen4-fp8.splug
prod-bench gsm8k --url $U --label qwen4-fp8 --dataset test.jsonl --out-jsonl results/qwen4-fp8/gsm8k.jsonl
prod-bench real-bench --url $U --label qwen4-fp8 --harness DIR --runs 3 --out-dir results/qwen4-fp8
python3 $E/paired_eval.py --url $U --compare none --out-dir results/paired-fp8

# sparkplug serve qwen4-int4-fp8.splug
prod-bench gsm8k --url $U --label qwen4-int4-fp8 --dataset test.jsonl --gsm8k-baseline results/qwen4-fp8/gsm8k.jsonl
prod-bench real-bench --url $U --label qwen4-int4-fp8 --harness DIR --baseline results/qwen4-fp8 \
    --out-dir results/qwen4-int4-fp8
python3 $E/paired_eval.py --url $U --compare none --reference-only --before results/paired-fp8 \
    --out-dir results/paired-int4-fp8
```

The last line of each block is not part of the gate: it adds the loss that would have shown. None of this can run
today. There are no device kernels for the model (G-QW3), and sparkplug converts `int4-fp8` but does not run it.

**G-QW9** ([ADR-016](ADRs/ADR-016-qwen4-release.md) §6) asks the same of `nvfp4`, NVIDIA's release. The commands are those above
with that artifact, without `--reference-only`: it is a released form.

## 5. On the GPU: commands and token budgets

One server at a time, alone on the GPU. The last flag is for the probe, whose last level has sixteen streams:

```sh
sparkplug serve artifacts/nemochonk-nano.splug --port 8000 --max-concurrency 16
```

From the root of the repository, with `U=http://127.0.0.1:8000`, `E=tools/sparkplug-eval` and a directory `R` of your
own:

```sh
# The engine before the change.
python3 $E/paired_eval.py       --url $U --out-dir $R/before --compare none
# Stop it, and start the engine after the change in the same way.
python3 $E/paired_eval.py       --url $U --out-dir $R/after --before $R/before --compare k,streams,cache --gate
python3 $E/needle_suite.py      --url $U --out-dir $R/after --gate
python3 $E/concurrency_probe.py --url $U --out-dir $R/after --gate
python3 $E/openai_parity.py     --url $U --out-dir $R/after
prod-bench gsm8k  --url $U --dataset test.jsonl --gsm8k-baseline $B/gsm.jsonl --gate
prod-bench needle --url $U --gate
```

Nothing overwrites an earlier run unless told to (`--overwrite`), and `paired_eval.py --resume` goes on with one that
was cut off. What each takes, for NemoChonk-Nano:

| Command | Requests | Prompt tokens to compute | Answer tokens, expected | at most | Time |
|---|---:|---:|---:|---:|---|
| `paired_eval.py --compare none` | 1,440 | 621,000 | 41,000–220,000 | 737,280 | 5–14 min |
| … `--compare k,streams,cache` | 5,040 | 3,386,000 | 163,000–878,000 | 2,949,120 | 28–82 min |
| … with `constraint` too | 6,000 | 3,673,000 | 196,000–1,025,000 | 3,440,640 | 31–91 min |
| … each `--gsm8k` arm on top | 300 | 300 short questions | 91,525 | 307,200 | 5 min; `alone` 15 |
| `needle_suite.py` | 5 | 317,110 | a few hundred | 5,120 | about 2 min |
| `concurrency_probe.py` | 87 | 31,000 | 9,200 | 11,136 | under a minute |
| `openai_parity.py` | about 110 | a few thousand | under 5,765 | 5,765 | under a minute |
| `prod-bench gsm8k` (G-Q1) | 300 | 300 short questions | 91,525 | 307,200 | 14.5 min |
| `prod-bench needle` (G-A2) | 3 | 95,000 | under 768 | 768 | under a minute |
| `prod-bench long --context 131072` | 6 | 130,000 | 768 and three answers | 3,840 | about a minute |
| `prod-bench real-bench`, a run | 30 | not known | not known | 122,880 | half an hour |

Where the figures come from:

- **Measured:** 91,525 tokens and 869.3 s for GSM8K-300 `[MEASURED: M2_NOTES.md §10]`; the prompts of
  `needle_suite.py` `[MEASURED-CPU: the stock tokenizer]`. Those of `prod-bench needle` and the half hour are from
  [its README](../tools/prod_bench/README.md).
- **Prompt tokens of the paired runs** `[ESTIMATE: suites.about_tokens]`, which counts 6 to 7 % more than the stock
  tokenizer in prompts of known length. What the cache has is not in them.
- **Expected answers** `[ESTIMATE]`: from the right answers alone, without any reasoning, to 305 tokens each, which is
  what a GSM8K answer took at a higher effort. The most is the budget of every answer; no run can pass it.
- **Times** `[ESTIMATE: tokens ÷ rate]`, with the rates that [M2_NOTES.md](M2_NOTES.md) has on `main` at 9563432:
  345.65 tok/s for eight streams with prompts of their own (§10), 105.3 for one (§10, GSM8K-300 on an older engine), and
  3,642 for a prompt that nobody has read yet (§1, G-P2). A busy host costs 5 to 13 % of the rate (§10). Nobody has
  timed prompts and answers of these lengths side by side.

`paired_eval.py --plan` prints the first rows for any other choice of options, without a server:

```sh
python3 $E/paired_eval.py --plan --items 480 --compare k --profile nemochonk-nano
```

## 6. Options, files and exit codes

| Option of every script | Meaning |
|---|---|
| `--url URL` (or `--base-url`) | the server, with or without `/v1`; default `http://127.0.0.1:8000` |
| `--model ID` | a model that `/v1/models` lists; default: the first |
| `--api-key KEY` | bearer token, or `$SPARKPLUG_API_KEY`. It is never written to a report |
| `--extra-body JSON` | fields added to every request |
| `--out-dir DIR` | where to save the reports; without it they are only printed |
| `--overwrite` | replace an earlier run's files in that directory |
| `--gate` | exit 4 if a criterion could not be judged |
| `--label TEXT` | this side's name in the report; default `<server>-<model>` |
| `--request-timeout S` | how long a request may stay silent; default 900 s. A keep-alive comment does not end a silence, an event does |

**Files.** `<kind>.json` and `<kind>.md`, where the kind is `paired`, `parity`, `needle` or `probe`. `paired.jsonl` has
every reply, one a line, written as it comes in. `paired.run.json` says how the questions were asked and what the server
counted. `--resume` needs it: a directory that has answers and not this file cannot be gone on with, but still serves
for `--before`. With `--gsm8k` there is `gsm8k-<arm>.jsonl`, the rows of prod-bench, for each arm that asks it. The
JSON has the server's own description, its build, the configuration, every single result, the criteria with their
verdicts, the harness's commit and the host's load before and after. Stdout is the Markdown report alone; progress goes
to stderr.

**Exit codes** are prod-bench's, except that a failed criterion gives 8 without `--gate` too:

| Code | Meaning |
|---:|---|
| 0 | nothing failed |
| 1 | the run failed or stopped on the way: no server, one that does not answer as an API does or that died, a report that cannot be written |
| 2 | the command line or a file is wrong |
| 4 | with `--gate`: a criterion could not be judged |
| 8 | a criterion failed |
| 130 | interrupted with Ctrl-C |

## 7. The API: `openai_parity.py`

```sh
python3 $E/openai_parity.py --list                      # every check and what must hold
python3 $E/openai_parity.py --only 'chat.*,errors.*'    # some of them
python3 $E/openai_parity.py --wire-only                 # for a test model with random weights
```

62 checks cover `/v1/models` and `/v1/models/{id}`, `/v1/chat/completions` (whole and streamed, tool calls,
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

**What `sparkplug serve` says today** `[MEASURED-CPU]`: on 2026-12-22, `feat/w6-1-integration` at 5a9727b passed
`--wire-only` with exit code 0, with a tiny model of random weights in NemoChonk's chat format and with one in Qwen4's.
53 checks pass, and 54 on a server with an API key. In Muse's format 49 pass and four are not judged, because that model
never says a word. Beyond that:

- **Two differences from OpenAI were reported as notes.** A tool call cut off by `max_tokens` ends with `tool_calls`, not
  `length`, which is on purpose ([M3_SERVER_NOTES.md](M3_SERVER_NOTES.md), item 10). And `usage` did not say how much
  of a prediction was accepted (`accepted_prediction_tokens`); since then it does.
- **One is not looked at**: `created` in `/v1/models` is the time of the request, so it changes from call to call.

## 8. The needle: `needle_suite.py`

Five prompts of 64K tokens (`k` is 1,000), the sentence at 0, 25, 50, 75 and 100 % of the rows. prod-bench asks the
shorter and the longer ones ([§1](#1-which-question-which-tool-which-command)); `--contexts` takes any length all the
same. The haystack is the study's delivery export, continued so that no row occurs twice. The sentence and the
question are the study's too.

- **Exact recall**: the reply, stripped of surrounding whitespace, is the identifier and nothing else. The report
  also counts replies that have it among other words. Those are misses.
- **Cold prompts.** Every prompt starts with a number of its own, so none finds the beginning of another in the prefix
  cache. If the server reports cached tokens all the same, the report says so. A second run on the same server
  needs another `--seed`.
- **Prefill tok/s** is the prompt's uncached tokens ÷ TTFT. The TTFT has the first decode steps in it, so this is a
  lower bound.
- **What does not fit is not judged**, and never shortened. That goes for the answer too: a server gives it what the
  context has left and says `length`, after fewer tokens than `--max-tokens`. An answer that ended by itself is whole,
  however little room there was. One that `--max-tokens` cut off is a miss, also if it is the identifier so far.

With the stock tokenizer the prompts have 63,420–63,424 tokens `[MEASURED-CPU]`. For another tokenizer, set
`--tokens-per-row` (default 55).

## 9. Clients that hang up: `concurrency_probe.py`

At each level (`--levels 1,4,8,16`) c streams start at one barrier, each with a prompt of about 500 tokens that no
stream sent before. `streams@cN` passes if every one of them finishes, with no break of the chunk protocol.

Then the same prompts are sent again, and every other client hangs up: half of those after four chunks, the other half
10 ms after asking, while the prompt is still queued or being prefilled. `aborts@cN` passes if the others finish with
the text they had before, if nobody gets an error, if `/healthz` shows no active and no queued request within 15 s, and
if a fresh round of N streams goes through. Only sparkplug promises the same text, so on another server a change is
reported and does not fail.

A level with a 429 is "not judged". The server has eight slots by default, so of sixteen requests eight wait in its
queue. That passes too, and the report says so. With `--max-concurrency 16` each has a slot.

This script used to measure speed too. `prod-bench decode` and `matrix` do that on pinned prompts, with gates.

## 10. Dry runs, tests, and how the harness was checked

The tests have a mock server of the whole API. With `--suites` it also knows the answers of [§3](#3-the-questions), and
gets as many of them wrong as it is told to:

```sh
python3 $E/tests/mock_openai.py --port 18999 --step-ms 1 --suites --wrong 10 &
python3 $E/paired_eval.py --url http://127.0.0.1:18999 --out-dir results/dry-run
kill %1

python3 -m unittest discover -s tools/sparkplug-eval/tests -v      # about a minute
```

A run against the mock is marked as a dry run and never judged, so none of its reports can pass for a result.

The mock can misbehave in 98 ways (`--faults`). 83 of them break a promise of the API, and every one of the 62 checks is
tested to fail on at least one. Five are for the needle and for clients that hang up. Ten are for the paired runs:
answers that are wrong or worded otherwise only with drafts, only beside other requests, only from the cache or only
under a constraint, and switches that the server takes and ignores. Each shows on its own axis and on no other.

**How the harness was checked** `[MEASURED-CPU]`, on 2026-12-22:

- **On the real server**: `sparkplug serve` at 5a9727b with tiny models of random weights, on the reference backend.
  48 questions went through four arms, and 20 made-up ones of GSM8K's kind through prod-bench. By the server's own
  counters each switch did what its name says: no drafts with `x_mtp_k: 0`; nothing from the cache with `bypass`, and at
  least 97 % of the prompt tokens otherwise; 5.0 to 6.9 requests at once on average, and exactly one. Every text was the
  same on every axis.
- **The settings of Muse-Glimmer and Qwen4** on the same server, with a tiny model of each kind: it takes every effort
  that the files list, and the makers' sampling. All other efforts it refuses by name, but for `none`, which is Qwen4's
  `off`.
- **At full size on the mock**, set up to pass for NemoChonk-Nano: a run with `--before` and every axis sent 6,002
  requests and passed. An engine that loses 11 of 643 right answers is called worse (p = 0.0010). One that loses 2 is
  not, and the report says that a loss of 1.3 points would have shown.
- **The tests**: 86 deliberate breaks of the scripts, the settings and this document, one at a time. The tests missed
  eight of them at first. There is a case for each of those now, and none goes unnoticed.

## 11. What this does not decide, and what has not been run

- **No real model has been asked any of this yet.** All results here are from the CPU: the mock, and `sparkplug serve`
  with tiny models of random weights. They show that the protocol holds, that every switch switches what it is named
  after, and that the text is the same either way. They say nothing about how many questions a model gets right, or
  about speed.
- **The constraint axis has only met the mock.** `sparkplug serve` holds replies to a schema since adef490; no run of
  this axis against it is recorded.
- **G-Q1, G-Q2, G-A2 and the speed gates** are prod-bench's and `sparkplug bench`'s
  ([§1](#1-which-question-which-tool-which-command)).
- **Whether the model is good.** The paired runs ask whether two ways of running it differ. How many answers are right
  is in the report, and nothing is held against it.
- **Long answers and conversations.** Every question has one turn and a short answer. GSM8K has the longest reasoning.
- **The first prompt after a start, the RAM tier and the SSD cache** are not axes. A server that has them on can be
  compared with one that has not by `--before`.

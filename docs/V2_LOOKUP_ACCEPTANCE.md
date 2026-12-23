# sparkplug — Lookup acceptance on real text

How often the drafts of the lookup drafter ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3) would be accepted on real text,
and what the hybrid drafter ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.4) would make of them beside the model's MTP
drafter. There are two sources of text:

- **this repository** at one revision: its sources and documents, the edits of its history, and code, JSON and
  answers over documents built from them, in 17 scenarios;
- **what the model itself wrote** in benches and quality runs: 452 texts, in 7 scenarios.

Examples of `crates/sparkplug-spec` replay both on the CPU, through the drafters themselves (§9). No model and no
device are involved. Two tags keep what was counted apart from what was modelled:

- **`[MEASURED-CPU-REPLAY]`**: what the text accepts of lookup drafts, counted token by token (§2.1).
- **`[ESTIMATE]`**: every rate in tok/s, and **everything that depends on the MTP drafter**, tokens per step included.
  A step costs what a line through the steps that main has timed has for it, and in §7 what the engine's own table has.
  The MTP drafter is a random one that is right as often as the real one, because only the model can run that (§2.2).

## 1. Summary

One stream, with the checkpoint's own vocabulary. Each cell is the lowest and the highest of its scenarios. K counts
the drafts of a window of lookup drafts. K ≤ 7 is the most the control block holds and the device's kernels take, and
has five more GDP states in the ring of a slot than version 1, 142 MB. K ≤ 3 has one more, 28 MB. "Every match" drafts
whenever the text repeats two tokens or more. Tokens per step count the accepted drafts and the token the trunk adds.
The gain is that of the hybrid drafter over the MTP drafter alone, which makes 106 to 148 tok/s on these texts.

| Text | Kind | Scenarios | Every match, K ≤ 3: tokens per step `[MEASURED-CPU-REPLAY]` | K ≤ 7 | Hybrid, K ≤ 3: tok/s `[ESTIMATE]` | K ≤ 7 | Gain, K ≤ 3 `[ESTIMATE]` | K ≤ 7 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Repository | Code | 7 | 1.43 to 3.74 | 1.50 to 6.86 | 113.5 to 190.4 | 114.5 to 268.2 | −0.3 % to +29.1 % | +0.6 % to +81.8 % |
|  | JSON | 3 | 1.98 to 2.63 | 2.31 to 3.64 | 134.6 to 152.2 | 144.2 to 182.9 | +7.2 % to +15.0 % | +14.8 % to +38.2 % |
|  | RAG | 3 | 1.18 to 1.55 | 1.20 to 1.69 | 108.0 to 125.8 | 107.9 to 133.7 | −0.5 % to +5.2 % | −0.6 % to +11.8 % |
|  | Prose | 2 | 1.07 to 1.22 | 1.08 to 1.24 | 107.7 to 109.3 | 107.7 to 109.6 | −0.1 % to +0.1 % | +0.1 % to +0.1 % |
|  | Prose, edited | 2 | 2.15 to 3.48 | 2.62 to 5.88 | 147.6 to 185.8 | 169.9 to 256.2 | +12.9 % to +27.5 % | +30.0 % to +75.8 % |
|  | Geometric mean | 17 |  |  | 138.4 | 156.3 | +10.5 % | +24.8 % |
| Model's own | Code | 1 | 1.32 | 1.36 | 111.4 | 112.0 | −0.2 % | +0.4 % |
|  | Prose | 3 | 1.22 to 1.35 | 1.26 to 1.40 | 110.0 to 114.2 | 111.1 to 116.3 | −0.4 % to +2.3 % | +0.6 % to +4.2 % |
|  | JSON | 1 | 2.18 | 2.63 | 140.0 | 154.0 | +10.3 % | +21.4 % |
|  | Math | 2 | 1.07 to 1.41 | 1.08 to 1.47 | 105.9 to 112.4 | 105.9 to 113.1 | −0.5 % to −0.4 % | −0.4 % to +0.2 % |
|  | Geometric mean | 7 |  |  | 114.8 | 117.1 | +1.6 % | +3.7 % |

**The best K** by kind of text and number of streams, and what the engine gains with the hybrid drafter, which finds the
depth from step to step, over the MTP drafter alone at its best fixed K (§7.5) `[ESTIMATE]`. The columns for 4 and 8 streams
are of programs with 8 streams and 24 rows at most, the device's until c533a09. It takes 16 and 32 since, and they have not
been made again (§7.1):

| Kind of text | 1 stream | 4 streams | 8 streams |
|---|---:|---:|---:|
| Edits, renames and quotes | 7: +63 % | 5 to 7: +27 % | 2 or more: +8 % |
| JSON | 7: +27 % to +30 % | 5 to 7: +12 % to +13 % | 2 or more: +4 % to +5 % |
| Other code | 2 to 4: +2 % to +7 % | 1 or 2: 0 % to +2 % | 1: 0 % |
| Prose | 2 or 3: 0 % to +4 % | 1 or 2: 0 % to +1 % | 1: 0 % |
| Math | 3: +5 % | 2: 0 % | 1: 0 % |

- **Copies pay, new text does not.** Whole-file edits, renames and revised answers accept 0.79 to 0.95 of the lookup
  drafts: 3.3 to 3.7 tokens per step with K ≤ 3 and 5.2 to 6.9 with K ≤ 7 `[MEASURED-CPU-REPLAY]`. They gain 25 % to
  29 % and 65 % to 82 %. Search-and-replace blocks, the arguments of an edit tool, JSON made from the prompt and
  templated tests accept 0.36 to 0.54, and gain 7 % to 15 % and 15 % to 38 %. New code, documents, commit messages and
  the model's thinking move by −0.6 % to +1.1 % `[ESTIMATE]`.
- **The MTP drafter is good at copies too** (§4.5). In two logged runs of the baseline its first and second drafts were
  right at 92 % and 90 % of the tokens that the text copies, and at 64 % and 53 % of the others. That leaves lookup less
  to add than beside a drafter that is as good on every text: 10.5 % instead of 26.3 % with K ≤ 3, and 24.8 % instead
  of 42.8 % with K ≤ 7 `[ESTIMATE]`.
- **E-M2 of [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md) says GO for one stream, with windows of 4 rows or
  more** (§4.6). Grounded work gains 17.0 % on this repository and 10.3 % on the model's own JSON answers, and 42.8 % and
  21.4 % with windows of 8 rows, which `--drafter hybrid` opens. With windows of 3 rows it is 4.2 % and 1.8 %, which is no
  GO `[ESTIMATE]`. It takes 0.9 µs of CPU per step, the engine's plan included, where E-M2 allows 50.
- **In a batch a row has to bring in more** (§7). The engine picks the windows for all streams together. With the hybrid
  drafter that gains 8 % at four streams, 3 % at eight and 6 % at sixteen on this repository's texts, and 0.3 % to 0.6 %
  on the model's own. With a fixed K the same drafts lose up to 12 %. New text loses 0.5 % at most among its like; in mixed
  traffic a stream of prose is up to 8 % slower for the copies beside it. All of it is of programs with 24 rows at most, as
  they were until c533a09 `[ESTIMATE]`.
- **A request's prediction of its answer pays where the prompt does not have the text** (§7.6): a file, a task or a
  question that is answered again gains 58 % to 153 % at one stream and 24 % to 47 % at eight, these in programs of 24 rows
  at most. Where the prompt has the text, a prediction changes nothing `[ESTIMATE]`.
- **Trees against chains: NO-GO** (§6). Trees gain 0.2 % with K ≤ 3 and 0.4 % with K ≤ 7, and chains that can start with
  the MTP drafts gain as much `[ESTIMATE]`. What could change that is a count of the MTP drafter's second candidates,
  which nobody has made. §6 has the bars it would have to clear.
- **Not known:** what a step with lookup drafts takes on the device, and what grounded transcripts of served requests
  accept behind their own prompts (§8).

## 2. Method

### 2.1 Teacher forcing

Under the equality rule, a draft is accepted exactly when it is the token the trunk emits at its position
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §5.1). Sampling is keyed by position, so this holds at any temperature: the
engine's host windows emit the K = 0 sequence, seeded sampling included
(`crates/sparkplug-models/tests/lookup.rs`, H-5; `hybrid_drafter.rs`, HD-1 and HD-4).

The replay walks each sequence step by step, and the text after the prompt stands for what the model emits. That gives
the acceptance of a model that emits this text. For the model's own texts that is what happened; for the repository's it
cannot say whether a model would emit them (§8).

### 2.2 The drafters

Each drafter runs over a scenario's sequences in turn, as one engine slot serves its requests. The index has the
default `LookupConfig`: 65,536 tokens, n-gram orders 1, 2 and 4, 2,621,440 B; the marks of its tokens (§5.4)
take another 65,536 B. It starts afresh with each prompt. What was learned of acceptance carries over, as it does in
the engine.

| In the tables | What drafts |
|---|---|
| Every match | `LookupDrafter`: the whole chain of the longest match, as deep as the window, whenever the suffix has a match of two tokens or more. |
| Hybrid without MTP | `HybridDrafter` in a request that does not speculate with MTP: windows as deep as they pay against plain steps (68.2 tok/s). |
| Hybrid | `HybridDrafter` beside the simulated MTP drafter: lookup windows where they beat the MTP drafter's, windows of one or two MTP drafts elsewhere, and MTP drafts on demand behind a copy. |
| Gate | What the engine had before: `LookupDrafter::economic_over` the MTP drafter's rate, without MTP drafts on demand. The step after a lookup window has no drafts at hand: it emits one token in 14.66 ms. |
| MTP alone | Two MTP drafts in every step, as the engine runs without a host drafter at a fixed K (`--k-policy fixed`). |

**The simulated MTP drafter** is right at random. There are two of them:

| Stand-in | First draft right | Second draft right, behind a right first | What it is for |
|---|---|---|---|
| **Fitted** (`StandIn::FITTED`) | 92.4 % at tokens that the text copies, 63.6 % elsewhere | 90.2 % and 52.8 % | The gain to go by. Fitted to the logs of the baseline (§4.5). |
| **Simple** (`StandIn::LIVE`) | 65.0 % everywhere | 62.1 % | The most that lookup can gain ("at most"): the real drafter is better at copies than this. The published acceptance ([SPEC.md](SPEC.md) §4.3, live: 65.01 % and 40.40 %, the second counted over every step). |

A token counts as copied where the longest match before it, of four tokens or more, was followed by it. What stands
without a word about it is beside the fitted one.

A draw belongs to a position, so "Hybrid" and "MTP alone" meet the same draws, and the gain is not the luck of one of
them. Ten other sets of draws move the gain of a repository scenario by 0.6 points (1σ) or less, and by 0.1 or less on
new code and prose. Five others move `long-prompt` and `answer-json`, the shortest scenarios of the model's own, by up to
1.4 points, and the rest by 0.2.

**Who picks the windows.** In §3 to §6 it is the drafter by itself, at prices of its own (`HybridConfig::costs`):
`replay_hybrid`, for one stream. In the engine it is the engine, for all streams together and by its own table of step
costs. That loop is `replay_engine` (§7), and HD-11 holds it to the steps, drafts and acceptances that the engine reports on
the reference backend for the same tokens and MTP drafts (`hybrid_drafter.rs`). For one stream they come to nearly the same:
a gain of 24.8 % and 3.7 % by the drafter itself (§4.2, §4.6), and of 24.5 % and 4.0 % by the engine (§7.2).

**Time** is a line through the steps main has timed, 12.75 ms and 1.913 ms per row, with what the MTP block does in a
step included ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §2.6): 14.66 ms without drafts, 18.49 ms with 2, 20.40 ms with 3 and
28.05 ms with 7. Main has timed a lone stream's windows of 3 to 8 rows with MTP drafts, and none with lookup drafts. For
those the line is the dearest of three price lists (§4.6). MTP drafts made on demand add 0.85 ms each and 0.1 ms once
`[ASSUMPTION]`. The gate and "every match" take the MTP drafter at its mean, 2.054 tokens per step. §7 goes by the
engine's table instead (§7.1).

### 2.3 Tokenizers

| Name | What | Bytes per token here |
|---|---|---:|
| `tekken` | The checkpoint's own `tekken.json`: 262,144 tokens. Every table but those of §7 uses it unless it says otherwise. | 2.73 to 3.61 |
| `tekken_240911` | The public Tekken vocabulary of `mistral_common`, 131,072 tokens, for the tables of §7 (§7.1). | 2.43 to 3.39 |
| `pieces` | The Tekken split pattern (`sparkplug_format::tekken::TEKKEN_PATTERN`), each distinct piece interned as one token. The coarsest tokenization a Tekken vocabulary could give, since no token crosses a piece. | 2.94 to 3.95 |
| `tiny` | The 512-token BPE of the tiny fixture (`sparkplug_format::fixture`), over the same pattern. Close to bytes. | 1.16 to 1.44 |

`pieces` and `tiny` need no file and run by default. Text is encoded as text: `[INST]` is not the control token
here.

### 2.4 Corpus and scenarios

**This repository**, revision `b4a27b13ec49`, read with `git ls-tree`, `git show` and `git log`: 303 `.rs` files under
`crates/` (4,909,686 B), 35 `.md` files under `docs/` (1,098,949 B), and 362 modifications of such files by its 96
non-merge commits. The edit, chat and JSON scenarios wrap their prompts in `[INST] … [/INST]`. Those with 64
sequences are drawn with fixed `SplitMix64` seeds; the others take everything the corpus has.

| Kind | Scenario | Prompt | Output |
|---|---|---|---|
| Code | `file-rs` | the first quarter of a `.rs` file of at least 64 tokens | the rest of the file |
| | `file-rs-dir` | the other `.rs` files of its directory (at most 48 KiB), then the first quarter | the rest of the file |
| | `edit-rs` | a `.rs` file before a commit, its path and the commit's subject | the file after the commit, whole |
| | `blocks-rs` | the same | each hunk of the commit's diff (3 lines of context) as a search block of the lines before it and a replace block of the lines after |
| | `chat-rename` | 20 to 119 consecutive lines of a `.rs` file and an instruction to rename an identifier that occurs at least 3 times | the lines with the identifier renamed, in a sentence of framing |
| | `chat-follow-up` | a first turn that shows such lines, then an instruction to make the functions public with doc comments | the lines with each `fn` made `pub fn` behind a one-line doc comment |
| | `code-tests` | such lines and an instruction to test each function | a test module from a template, one test per function |
| JSON | `json-table` | a table of the documents, 3 columns and 4 rows or more | its rows as an array of objects |
| | `json-records` | eight commits as `git log --numstat` prints them | the same as records: commit, subject, files with their counts |
| | `json-edits` | a `.rs` or `.md` file before a commit, its path and the commit's subject | the arguments of an edit tool: each hunk as a pair of escaped strings |
| RAG: answers over documents | `chat-quote` | six paragraphs from up to three documents | four sentences from other documents, each followed by a quote of 120 to 500 bytes from the prompt's paragraphs |
| | `doc-summary` | a document without its summary | the summary its authors gave it |
| | `commit-message` | the diff of a commit (at most 48 KiB) | its message, where that has 400 bytes or more |
| Prose | `prose-md` | the first quarter of a document's running text: its paragraphs, without headings, tables, lists, quotes and code | the rest |
| | `file-md` | the first quarter of a `.md` file, whole | the rest of the file |
| Prose, edited | `edit-md`, `blocks-md` | as `edit-rs` and `blocks-rs`, for `.md` files | the same |

**What the model itself wrote.** The released checkpoint, in files that benches and quality runs left on Spark A
(their names are in §9; they are not part of this repository): two runs of 30 tasks on the baseline at T = 0,
a bench of the baseline at T = 0 and 0.6, answers
to 300 questions of GSM8K, and one pass of eight greedy streams of sparkplug.

| Kind | Scenario | Texts | What is known to come before | Output |
|---|---|---:|---|---|
| Code | `think-code` | 17 | nothing | thinking and answer of a task that is checked by running code |
| Prose | `think-prose` | 34 | nothing | the thinking of the tasks that are neither code nor numbers |
| | `long-prompt` | 8 | the prompt, 6,100 tokens on average | the first 256 tokens behind it |
| | `answer-prose` | 77 | nothing | an answer |
| JSON | `answer-json` | 16 | the thinking, 8,300 tokens on average | the answer to a task that is neither code nor numbers |
| Math | `think-math` | 8 | nothing | thinking and answer of a task that asks for numbers |
| | `answer-math` | 292 | nothing | an answer |

- **Where nobody kept the prompt**, the replay starts at the first token and finds less than it would behind a question.
  What it counts there is a lower bound.
- **Left out:** 5 texts that end in a loop, since lookup would be right about all of it, and 35 that start as another one
  does, since a greedy model answers a prompt it had before in the same way.
- **None of them is an edit, a quote or a tool call behind its own prompt.** The JSON answers come closest: they take
  their text from the thinking before them.

## 3. Acceptance `[MEASURED-CPU-REPLAY]`

### 3.1 At every match

- **Next token:** how often the suffix has a match at a position, be it of one token, and how often the first
  draft of that match is the next token. Position by position, whatever K is.
- **p10 / p50 / p90:** quantiles of the tokens per step, sequence by sequence.
- **Coverage:** the share of steps that ran lookup drafts.
- The last three columns are with K ≤ 7.

| Scenario | Sequences | Bytes per token | Prompt tokens | Emitted | Next token: matched | Right when matched | Tokens per step, K ≤ 3 | Tokens per step, K ≤ 7 | p10 / p50 / p90 | Coverage | Accepted ÷ drafted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `file-rs` | 303 | 3.43 | 357,806 | 1,073,842 | 88.8 % | 47.4 % | 1.430 | 1.502 | 1.23 / 1.43 / 1.67 | 41.3 % | 0.174 |
| `file-rs-dir` | 303 | 3.41 | 3,907,113 | 1,076,862 | 94.4 % | 48.0 % | 1.511 | 1.602 | 1.34 / 1.57 / 1.82 | 52.3 % | 0.165 |
| `edit-rs` | 293 | 3.50 | 1,243,628 | 1,383,016 | 98.7 % | 93.8 % | 3.269 | 5.202 | 2.99 / 6.29 / 7.77 | 75.7 % | 0.793 |
| `blocks-rs` | 293 | 3.50 | 1,243,628 | 399,170 | 94.8 % | 76.2 % | 2.168 | 2.640 | 1.94 / 3.13 / 4.75 | 53.2 % | 0.441 |
| `chat-rename` | 64 | 3.46 | 59,126 | 57,965 | 99.0 % | 97.7 % | 3.661 | 6.555 | 5.56 / 6.42 / 7.06 | 87.5 % | 0.908 |
| `chat-follow-up` | 64 | 3.41 | 62,170 | 60,610 | 99.4 % | 98.4 % | 3.743 | 6.857 | 5.75 / 6.89 / 7.75 | 88.6 % | 0.947 |
| `code-tests` | 64 | 3.54 | 58,149 | 14,058 | 90.1 % | 81.3 % | 2.103 | 2.587 | 1.77 / 2.45 / 3.29 | 45.0 % | 0.512 |
| `json-table` | 205 | 2.73 | 87,499 | 137,474 | 96.7 % | 80.9 % | 2.439 | 3.087 | 2.38 / 2.95 / 3.66 | 64.5 % | 0.465 |
| `json-records` | 12 | 2.84 | 13,947 | 25,731 | 98.9 % | 81.9 % | 2.627 | 3.639 | 3.46 / 3.61 / 3.84 | 69.5 % | 0.543 |
| `json-edits` | 362 | 3.42 | 1,972,336 | 579,765 | 94.4 % | 70.3 % | 1.977 | 2.307 | 1.70 / 2.40 / 3.31 | 52.0 % | 0.360 |
| `chat-quote` | 64 | 3.19 | 85,434 | 52,528 | 81.6 % | 60.8 % | 1.548 | 1.687 | 1.44 / 1.74 / 2.20 | 28.8 % | 0.342 |
| `doc-summary` | 17 | 3.25 | 129,703 | 9,021 | 91.1 % | 30.1 % | 1.247 | 1.270 | 1.07 / 1.19 / 1.35 | 43.3 % | 0.089 |
| `commit-message` | 85 | 3.17 | 964,927 | 30,496 | 87.2 % | 27.3 % | 1.184 | 1.201 | 1.09 / 1.20 / 1.35 | 34.3 % | 0.085 |
| `prose-md` | 35 | 3.61 | 12,911 | 38,783 | 68.6 % | 17.9 % | 1.071 | 1.076 | 1.00 / 1.07 / 1.10 | 18.4 % | 0.059 |
| `file-md` | 35 | 3.29 | 83,398 | 250,254 | 86.9 % | 30.3 % | 1.221 | 1.242 | 1.06 / 1.20 / 1.31 | 37.6 % | 0.092 |
| `edit-md` | 69 | 3.36 | 728,708 | 766,819 | 99.2 % | 95.8 % | 3.475 | 5.880 | 3.26 / 6.61 / 7.80 | 81.0 % | 0.861 |
| `blocks-md` | 69 | 3.35 | 728,708 | 141,817 | 95.4 % | 75.5 % | 2.148 | 2.616 | 1.69 / 2.79 / 4.82 | 51.5 % | 0.449 |

### 3.2 By depth and by match length

- **Depth d:** the share of the drafts at depth d that were accepted, along with every draft before them.
- **Match length:** conditional acceptance (accepted ÷ tested) by the length in tokens of the match the chain
  came from, with the number of drafts tested. No match drafted from is shorter than 2 tokens. What else tells
  one draft from another is in §5.4.

| Scenario | d 1 | d 2 | d 3 | d 4 | d 5 | d 6 | d 7 | Match 2 | 3–4 | 5–8 | 9–16 | 17–32 | 33+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `file-rs` | 0.44 | 0.26 | 0.17 | 0.12 | 0.09 | 0.07 | 0.06 | 0.40 (207,312) | 0.54 (202,159) | 0.69 (141,160) | 0.79 (61,058) | 0.86 (20,843) | 0.92 (4,765) |
| `file-rs-dir` | 0.43 | 0.24 | 0.16 | 0.12 | 0.09 | 0.07 | 0.05 | 0.38 (228,182) | 0.51 (236,821) | 0.67 (169,082) | 0.78 (72,141) | 0.86 (24,422) | 0.93 (6,582) |
| `edit-rs` | 0.86 | 0.82 | 0.79 | 0.78 | 0.77 | 0.77 | 0.76 | 0.40 (33,492) | 0.56 (35,357) | 0.76 (31,547) | 0.89 (24,291) | 0.97 (26,401) | 1.00 (1,014,106) |
| `blocks-rs` | 0.63 | 0.51 | 0.45 | 0.41 | 0.38 | 0.36 | 0.35 | 0.43 (37,273) | 0.61 (41,100) | 0.81 (41,579) | 0.92 (38,865) | 0.95 (43,000) | 0.98 (98,618) |
| `chat-rename` | 0.94 | 0.93 | 0.91 | 0.90 | 0.90 | 0.89 | 0.89 | 0.54 (537) | 0.76 (836) | 0.94 (1,519) | 0.97 (2,454) | 0.99 (3,989) | 0.99 (40,693) |
| `chat-follow-up` | 0.97 | 0.96 | 0.95 | 0.94 | 0.94 | 0.94 | 0.94 | 0.69 (397) | 0.66 (655) | 0.93 (709) | 0.99 (1,154) | 1.00 (2,199) | 1.00 (47,153) |
| `code-tests` | 0.78 | 0.57 | 0.54 | 0.52 | 0.42 | 0.38 | 0.36 | 0.72 (1,385) | 0.78 (1,903) | 0.95 (2,703) | 0.87 (2,932) | 0.80 (1,165) | 0.96 (105) |
| `json-table` | 0.81 | 0.59 | 0.48 | 0.41 | 0.37 | 0.32 | 0.28 | 0.78 (11,455) | 0.71 (23,002) | 0.85 (34,828) | 0.82 (26,003) | 0.89 (12,131) | 0.95 (6,394) |
| `json-records` | 0.87 | 0.75 | 0.67 | 0.55 | 0.38 | 0.32 | 0.27 | 0.91 (1,706) | 0.93 (3,445) | 0.79 (6,302) | 0.86 (7,697) | 0.76 (3,006) | 0.88 (96) |
| `json-edits` | 0.59 | 0.45 | 0.37 | 0.32 | 0.29 | 0.26 | 0.24 | 0.42 (66,983) | 0.62 (79,767) | 0.81 (85,608) | 0.90 (70,904) | 0.94 (63,325) | 0.96 (61,039) |
| `chat-quote` | 0.53 | 0.40 | 0.34 | 0.31 | 0.29 | 0.27 | 0.25 | 0.35 (5,750) | 0.62 (4,622) | 0.78 (3,802) | 0.92 (2,429) | 0.99 (3,182) | 0.98 (8,333) |
| `doc-summary` | 0.30 | 0.15 | 0.08 | 0.04 | 0.02 | 0.02 | 0.01 | 0.29 (2,397) | 0.43 (1,691) | 0.55 (704) | 0.76 (134) | 0.67 (27) | – |
| `commit-message` | 0.28 | 0.14 | 0.07 | 0.04 | 0.03 | 0.02 | 0.01 | 0.26 (7,250) | 0.46 (4,346) | 0.57 (1,863) | 0.65 (240) | 0.75 (16) | – |
| `prose-md` | 0.22 | 0.09 | 0.05 | 0.02 | 0.02 | 0.01 | 0.01 | 0.21 (6,109) | 0.40 (2,319) | 0.54 (703) | 0.79 (184) | 0.69 (32) | – |
| `file-md` | 0.31 | 0.15 | 0.08 | 0.05 | 0.03 | 0.02 | 0.01 | 0.27 (59,430) | 0.44 (40,758) | 0.58 (17,241) | 0.75 (4,471) | 0.84 (1,198) | 0.90 (319) |
| `edit-md` | 0.89 | 0.87 | 0.86 | 0.85 | 0.85 | 0.85 | 0.85 | 0.27 (12,829) | 0.47 (8,627) | 0.75 (5,466) | 0.94 (4,612) | 0.98 (6,114) | 1.00 (614,827) |
| `blocks-md` | 0.58 | 0.49 | 0.45 | 0.42 | 0.41 | 0.40 | 0.39 | 0.30 (13,730) | 0.54 (10,020) | 0.82 (7,779) | 0.95 (8,174) | 0.97 (10,846) | 0.99 (54,002) |

### 3.3 In the hybrid drafter's windows, without MTP

Which windows it opens, and how deep, follows what a step costs. What they accept is the text's.

| Scenario | K ≤ 3: tokens per step | Steps with drafts | Drafts per window | Accepted ÷ drafted | K ≤ 7: tokens per step | Steps with drafts | Drafts per window | Accepted ÷ drafted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `file-rs` | 1.541 | 75.7 % | 1.98 | 0.361 | 1.599 | 74.8 % | 2.49 | 0.322 |
| `file-rs-dir` | 1.609 | 82.6 % | 2.01 | 0.367 | 1.679 | 81.8 % | 2.54 | 0.326 |
| `edit-rs` | 3.336 | 93.2 % | 2.82 | 0.888 | 5.342 | 89.2 % | 5.66 | 0.860 |
| `blocks-rs` | 2.291 | 82.3 % | 2.49 | 0.631 | 2.799 | 78.4 % | 4.14 | 0.554 |
| `chat-rename` | 3.734 | 95.5 % | 2.99 | 0.958 | 6.842 | 91.8 % | 6.89 | 0.923 |
| `chat-follow-up` | 3.799 | 97.3 % | 2.98 | 0.965 | 7.064 | 95.0 % | 6.78 | 0.942 |
| `code-tests` | 2.388 | 72.8 % | 2.76 | 0.692 | 3.024 | 65.6 % | 5.34 | 0.578 |
| `json-table` | 2.825 | 90.2 % | 2.92 | 0.692 | 3.780 | 86.9 % | 5.94 | 0.538 |
| `json-records` | 2.899 | 95.5 % | 2.90 | 0.686 | 4.367 | 94.7 % | 6.01 | 0.592 |
| `json-edits` | 2.157 | 79.3 % | 2.52 | 0.578 | 2.536 | 75.6 % | 4.27 | 0.476 |
| `chat-quote` | 1.634 | 54.4 % | 2.16 | 0.539 | 1.778 | 50.3 % | 3.17 | 0.488 |
| `doc-summary` | 1.277 | 47.6 % | 1.74 | 0.335 | 1.289 | 47.1 % | 1.93 | 0.318 |
| `commit-message` | 1.233 | 47.9 % | 1.69 | 0.287 | 1.239 | 47.7 % | 1.85 | 0.271 |
| `prose-md` | 1.090 | 31.1 % | 1.27 | 0.229 | 1.092 | 30.9 % | 1.31 | 0.227 |
| `file-md` | 1.269 | 51.5 % | 1.61 | 0.326 | 1.282 | 51.0 % | 1.78 | 0.311 |
| `edit-md` | 3.501 | 91.4 % | 2.88 | 0.949 | 5.938 | 85.4 % | 6.14 | 0.943 |
| `blocks-md` | 2.217 | 69.5 % | 2.44 | 0.717 | 2.704 | 62.8 % | 4.10 | 0.661 |

In every scenario it emits more tokens per step than drafting at every match does, because it also drafts behind
single tokens and takes up a copy again behind a change. And it cuts its windows where they stop paying: on
`file-rs` with K ≤ 7 it makes 1.599 tokens per step against 1.502, and 0.322 of its drafts are accepted instead
of 0.174.

### 3.4 What the model itself wrote

At every match, as in §3.1:

| Scenario | Sequences | Bytes per token | Prompt tokens | Emitted | Next token: matched | Right when matched | Tokens per step, K ≤ 3 | Tokens per step, K ≤ 7 | p10 / p50 / p90 | Coverage | Accepted ÷ drafted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `think-code` | 17 | 4.13 | 17 | 250,399 | 91.1 % | 36.1 % | 1.316 | 1.356 | 1.28 / 1.38 / 1.43 | 44.5 % | 0.114 |
| `think-prose` | 34 | 4.13 | 34 | 340,219 | 89.5 % | 40.2 % | 1.354 | 1.402 | 1.25 / 1.37 / 1.54 | 43.1 % | 0.133 |
| `long-prompt` | 8 | 2.60 | 48,819 | 2,040 | 64.1 % | 46.6 % | 1.230 | 1.261 | 1.10 / 1.27 / 1.43 | 19.1 % | 0.197 |
| `answer-prose` | 77 | 5.37 | 77 | 17,873 | 55.3 % | 49.7 % | 1.220 | 1.256 | 1.03 / 1.11 / 2.41 | 12.9 % | 0.289 |
| `answer-json` | 16 | 4.01 | 132,939 | 4,635 | 95.7 % | 76.1 % | 2.179 | 2.626 | 1.69 / 2.56 / 7.44 | 57.1 % | 0.412 |
| `think-math` | 8 | 2.89 | 8 | 109,755 | 91.7 % | 42.2 % | 1.413 | 1.474 | 1.41 / 1.50 / 1.55 | 50.8 % | 0.133 |
| `answer-math` | 292 | 2.66 | 292 | 18,766 | 48.0 % | 39.4 % | 1.073 | 1.077 | 1.00 / 1.05 / 1.16 | 14.7 % | 0.079 |

In the hybrid drafter's windows, without MTP, as in §3.3:

| Scenario | K ≤ 3: tokens per step | Steps with drafts | Drafts per window | Accepted ÷ drafted | K ≤ 7: tokens per step | Steps with drafts | Drafts per window | Accepted ÷ drafted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `think-code` | 1.358 | 61.5 % | 1.74 | 0.335 | 1.383 | 60.8 % | 2.00 | 0.315 |
| `think-prose` | 1.418 | 61.3 % | 1.87 | 0.365 | 1.449 | 60.4 % | 2.19 | 0.339 |
| `long-prompt` | 1.324 | 40.3 % | 2.17 | 0.370 | 1.356 | 38.8 % | 2.90 | 0.317 |
| `answer-prose` | 1.292 | 35.3 % | 1.92 | 0.432 | 1.332 | 33.4 % | 2.44 | 0.406 |
| `answer-json` | 2.499 | 84.4 % | 2.69 | 0.662 | 3.125 | 80.5 % | 4.61 | 0.573 |
| `think-math` | 1.476 | 75.2 % | 1.87 | 0.339 | 1.513 | 74.6 % | 2.17 | 0.317 |
| `answer-math` | 1.188 | 38.5 % | 1.54 | 0.317 | 1.189 | 38.5 % | 1.58 | 0.310 |

- **A model that thinks repeats itself about as much as new code does.** Nine positions in ten of its thinking have a
  match, whose first draft is right 36 % to 42 % of the time. It makes 1.32 to 1.41 tokens per step with K ≤ 3, where the
  new code of this repository makes 1.43 to 1.51 and its prose 1.07 to 1.22.
- **Its JSON answers copy the thinking before them.** They make 2.18 tokens per step with K ≤ 3 and 2.63 with K ≤ 7, as
  JSON made from this repository does. One in ten makes 7.4 out of 8: it is a copy from end to end.

## 4. Tokens per second `[ESTIMATE]`

### 4.1 The hybrid drafter beside the MTP drafter

Beside the fitted stand-in, over the whole scenario, steps of either drafter. The gain is against "MTP alone" over the
same draws. "At most" is the same gain beside the simple stand-in.

| Scenario | MTP alone, tok/s | K ≤ 3: lookup steps | tok/s | Gain | At most | K ≤ 7: lookup steps | tok/s | Gain | At most |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `file-rs` | 113.8 | 20.4 % | 113.5 | −0.2 % | +4.1 % | 18.2 % | 114.5 | +0.6 % | +5.1 % |
| `file-rs-dir` | 115.1 | 22.4 % | 114.8 | −0.3 % | +4.7 % | 20.1 % | 115.9 | +0.7 % | +5.8 % |
| `edit-rs` | 143.5 | 84.0 % | 178.8 | +24.6 % | +61.4 % | 73.6 % | 237.1 | +65.2 % | +114.5 % |
| `blocks-rs` | 129.3 | 54.6 % | 142.9 | +10.5 % | +30.2 % | 43.4 % | 160.0 | +23.7 % | +46.3 % |
| `chat-rename` | 146.3 | 95.3 % | 187.7 | +28.3 % | +69.1 % | 91.6 % | 260.5 | +78.0 % | +134.7 % |
| `chat-follow-up` | 147.5 | 95.6 % | 190.4 | +29.1 % | +71.5 % | 92.0 % | 268.2 | +81.8 % | +141.8 % |
| `code-tests` | 127.6 | 65.7 % | 144.6 | +13.3 % | +31.7 % | 59.2 % | 161.3 | +26.4 % | +47.2 % |
| `json-table` | 129.6 | 81.9 % | 148.6 | +14.6 % | +33.7 % | 78.5 % | 163.3 | +26.0 % | +47.4 % |
| `json-records` | 132.4 | 76.4 % | 152.2 | +15.0 % | +35.8 % | 84.5 % | 182.9 | +38.2 % | +63.5 % |
| `json-edits` | 125.6 | 53.5 % | 134.6 | +7.2 % | +22.9 % | 44.9 % | 144.2 | +14.8 % | +31.9 % |
| `chat-quote` | 119.6 | 29.9 % | 125.8 | +5.2 % | +16.3 % | 22.0 % | 133.7 | +11.8 % | +24.0 % |
| `doc-summary` | 108.8 | 9.0 % | 109.1 | +0.3 % | +0.9 % | 8.7 % | 109.1 | +0.3 % | +1.0 % |
| `commit-message` | 108.6 | 6.7 % | 108.0 | −0.5 % | +0.2 % | 6.6 % | 107.9 | −0.6 % | +0.1 % |
| `prose-md` | 107.6 | 1.8 % | 107.7 | +0.1 % | +0.3 % | 1.7 % | 107.7 | +0.1 % | +0.4 % |
| `file-md` | 109.5 | 9.1 % | 109.3 | −0.1 % | +1.2 % | 8.7 % | 109.6 | +0.1 % | +1.5 % |
| `edit-md` | 145.7 | 88.8 % | 185.8 | +27.5 % | +67.5 % | 80.1 % | 256.2 | +75.8 % | +131.3 % |
| `blocks-md` | 130.7 | 52.6 % | 147.6 | +12.9 % | +34.9 % | 39.0 % | 169.9 | +30.0 % | +55.9 % |
| Geometric mean | 125.2 | | 138.4 | +10.5 % | +26.3 % | | 156.3 | +24.8 % | +42.8 % |

- **Where little is copied it can cost up to 0.6 %.** The hybrid drafter weighs a copy against the MTP drafter's mean
  acceptance. The fitted one is better than its mean at just the tokens that lookup drafts. Beside the simple one the
  hybrid drafter is never slower here, with ten more sets of draws either.
- **The gain is smaller than this document had it at first**, +30.4 % and +52.8 %. Those figures were beside the simple
  stand-in alone, and on a step model that has 24.05 ms for 8 rows where the line has 28.05.

What it replaced, and what drafting without a price would do, beside the simple stand-in:

| Scenario | MTP alone, tok/s | K ≤ 3: tokens per step | tok/s | Gate, tok/s | K ≤ 7: tokens per step | tok/s | Gate, tok/s | Every match, tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `file-rs` | 111.2 | 2.198 | 115.7 | 111.4 | 2.283 | 116.8 | 111.8 | 83.4 |
| `file-rs-dir` | 111.1 | 2.214 | 116.3 | 110.7 | 2.310 | 117.5 | 111.2 | 79.6 |
| `edit-rs` | 111.2 | 3.614 | 179.5 | 178.2 | 6.060 | 238.4 | 236.0 | 217.6 |
| `blocks-rs` | 111.1 | 2.846 | 144.7 | 140.2 | 3.626 | 162.6 | 150.0 | 131.6 |
| `chat-rename` | 111.2 | 3.821 | 188.0 | 186.2 | 7.104 | 260.9 | 256.3 | 252.9 |
| `chat-follow-up` | 111.2 | 3.874 | 190.6 | 189.5 | 7.319 | 268.8 | 263.9 | 263.3 |
| `code-tests` | 111.1 | 2.878 | 146.3 | 131.1 | 3.717 | 163.6 | 140.0 | 138.9 |
| `json-table` | 111.2 | 2.982 | 148.8 | 129.5 | 3.936 | 164.0 | 136.8 | 137.5 |
| `json-records` | 111.5 | 3.045 | 151.5 | 129.1 | 4.415 | 182.4 | 132.4 | 157.1 |
| `json-edits` | 110.9 | 2.679 | 136.3 | 130.4 | 3.238 | 146.3 | 133.8 | 115.9 |
| `chat-quote` | 111.2 | 2.474 | 129.3 | 127.1 | 2.796 | 137.8 | 133.9 | 110.2 |
| `doc-summary` | 110.6 | 2.082 | 111.5 | 110.9 | 2.099 | 111.6 | 110.8 | 69.0 |
| `commit-message` | 110.7 | 2.067 | 110.9 | 110.8 | 2.072 | 110.8 | 110.8 | 72.1 |
| `prose-md` | 111.4 | 2.070 | 111.8 | 111.0 | 2.075 | 111.9 | 111.0 | 81.0 |
| `file-md` | 111.0 | 2.097 | 112.4 | 111.3 | 2.117 | 112.6 | 111.3 | 71.8 |
| `edit-md` | 111.2 | 3.765 | 186.3 | 185.9 | 6.730 | 257.3 | 256.3 | 237.1 |
| `blocks-md` | 111.1 | 2.936 | 149.9 | 147.5 | 3.830 | 173.2 | 169.8 | 132.6 |
| Geometric mean | 111.1 | | 140.3 | 135.0 | | 158.7 | 149.1 | |

- **Against the gate** it gains 3.9 % with K ≤ 3 and 6.4 % with K ≤ 7, and is behind it in no scenario.
- **Drafting at every match** is slower than the MTP drafter alone in seven scenarios, by up to 38 %.

### 4.2 What a longer window is worth

By the most lookup drafts a window may hold, with the gain over the MTP drafter alone. K ≤ 2 is the default architecture,
with version 1's windows and its four ring entries. K ≤ 3 is `WindowLimits::for_k(3)`: one more GDP state per slot,
28.4 MB. K ≤ 7 is `for_k(7)`: five more, 142 MB. Neither needs a new kernel: since 3a718e6 the device's compute all 8
rows of a window exactly ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1).

| Kind of text | MTP alone, tok/s | K ≤ 2: tok/s | K ≤ 3: tok/s | K ≤ 7: tok/s |
|---|---:|---:|---:|---:|
| Code | 113.8 to 147.5 | 112.2 to 159.3 (−1.5 % to +8.0 %) | 113.5 to 190.4 (−0.3 % to +29.1 %) | 114.5 to 268.2 (+0.6 % to +81.8 %) |
| JSON | 125.6 to 132.4 | 126.2 to 138.3 (+0.5 % to +5.5 %) | 134.6 to 152.2 (+7.2 % to +15.0 %) | 144.2 to 182.9 (+14.8 % to +38.2 %) |
| RAG | 108.6 to 119.6 | 107.9 to 120.5 (−0.6 % to +0.8 %) | 108.0 to 125.8 (−0.5 % to +5.2 %) | 107.9 to 133.7 (−0.6 % to +11.8 %) |
| Prose | 107.6 to 109.5 | 107.6 to 109.0 (−0.5 % to 0.0 %) | 107.7 to 109.3 (−0.1 % to +0.1 %) | 107.7 to 109.6 (+0.1 % to +0.1 %) |
| Prose, edited | 130.7 to 145.7 | 134.8 to 156.9 (+3.1 % to +7.7 %) | 147.6 to 185.8 (+12.9 % to +27.5 %) | 169.9 to 256.2 (+30.0 % to +75.8 %) |
| Geometric mean | 125.2 | 128.6 (+2.7 %) | 138.4 (+10.5 %) | 156.3 (+24.8 %) |
| The same beside the simple stand-in | 111.1 | 130.2 (+17.1 %) | 140.3 (+26.3 %) | 158.7 (+42.8 %) |

**The fourth row is the one that makes lookup pay.** With two drafts to a window a copy has nothing over the MTP drafter
but how often it is right, and there the MTP drafter comes close: +2.7 %, and a loss of up to 1.5 % on new code. From the
third draft on a copy goes where the MTP drafter does not.

### 4.3 At the acceptance of M2's bench prompt

There the MTP drafter held 52.1 % of its first drafts and 43.4 % of the second ones behind a right first
([M2_NOTES.md](M2_NOTES.md) §3): 94.5 tok/s alone. The weaker the MTP drafter, the more steps lookup drafts win. How much
better it was at copies nobody has logged, so this is beside a simple stand-in, and the gains are the most there can be:

| Kind of text | K ≤ 3: tokens per step | tok/s | Gain over MTP alone | K ≤ 7: tokens per step | tok/s | Gain over MTP alone |
|---|---:|---:|---:|---:|---:|---:|
| Code | 1.95 to 3.85 | 102.3 to 189.5 | +8.2 % to +100.5 % | 2.03 to 7.23 | 103.1 to 266.1 | +9.0 % to +181.4 % |
| JSON | 2.51 to 2.96 | 127.4 to 147.0 | +35.1 % to +55.0 % | 3.01 to 4.40 | 135.5 to 179.3 | +43.6 % to +89.1 % |
| RAG | 1.78 to 2.21 | 95.3 to 115.3 | +1.2 % to +22.2 % | 1.79 to 2.47 | 95.2 to 121.9 | +1.1 % to +29.1 % |
| Prose | 1.76 to 1.82 | 95.0 to 97.4 | +0.6 % to +3.0 % | 1.76 to 1.84 | 95.0 to 97.6 | +0.7 % to +3.2 % |
| Prose, edited | 2.73 to 3.70 | 139.4 to 183.2 | +47.4 % to +93.7 % | 3.49 to 6.52 | 158.9 to 251.2 | +68.0 % to +165.5 % |
| Geometric mean |  | 129.8 | +37.5 % |  | 146.2 | +54.8 % |

The gate comes to 124.6 and 137.9 tok/s in the geometric mean.

### 4.4 With other tokenizers

Tokens per step at every match with K ≤ 7 `[MEASURED-CPU-REPLAY]`, and the geometric mean of the hybrid
drafter's tok/s `[ESTIMATE]`:

| Tokenizer | Code | JSON | RAG | Prose | Prose, edited | tok/s, K ≤ 3 | K ≤ 7 | Beside the simple stand-in, K ≤ 3 | K ≤ 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pieces` | 1.46 to 6.80 | 2.22 to 3.33 | 1.16 to 1.66 | 1.06 to 1.21 | 2.55 to 5.81 | 137.3 | 154.7 | 139.3 | 157.1 |
| `tekken` | 1.50 to 6.86 | 2.31 to 3.64 | 1.20 to 1.69 | 1.08 to 1.24 | 2.62 to 5.88 | 138.4 | 156.3 | 140.3 | 158.7 |
| `tiny` | 2.67 to 7.37 | 3.68 to 5.17 | 1.81 to 2.12 | 1.40 to 1.79 | 3.61 to 6.59 | 149.4 | 174.0 | 149.5 | 174.3 |

`pieces` comes within 1.0 % of the real vocabulary, so it will do where the checkpoint's file is not at hand.
`tiny` splits the same text into 2.4 to 3.6 times as many tokens, so its copies are longer. Its figures are
an upper bracket, not a throughput.

### 4.5 How good the MTP drafter is at copies

What lookup adds hangs on how good the MTP drafter is where the text copies itself. Two quality runs of the baseline tell:
vLLM (f3884eb) with the same checkpoint and the same MTP drafter, two drafts to a window, four streams at T = 0. Its log
says for every 10 seconds how many windows ran and how many of their first and second drafts were right. The texts it
wrote meanwhile say how many of the tokens were copied (§2.2). Some intervals are full of copies and some have hardly any,
and the rates that explain all of them best are, first draft and second behind a right one:

| Run | Windows `[MEASURED]` | Right, all of them `[MEASURED]` | Elsewhere `[ESTIMATE]` | At copies `[ESTIMATE]` | Tokens copied |
|---|---:|---:|---:|---:|---:|
| 1 | 173,631 | 0.678, 0.602 | 0.639 ± 0.006, 0.529 ± 0.006 | 0.897 ± 0.028, 0.906 ± 0.023 | 18.7 % |
| 2 | 176,046 | 0.675, 0.590 | 0.624 ± 0.009, 0.528 ± 0.008 | 1.000 ± 0.059, 0.885 ± 0.035 | 16.0 % |
| both | 349,677 | 0.676, 0.596 | 0.636 ± 0.005, 0.528 ± 0.004 | 0.924 ± 0.026, 0.902 ± 0.019 | 17.3 % |

- **The errors are those of the fit.** It goes by intervals, not by tokens. If a text that copies much is an easy one in
  other ways as well, that counts for the copies, and lookup gains more than §4.1 says.
- **Copies from the prompt are not among them**, since nobody kept the prompts. They count as "elsewhere".
- **One request shows it directly**: its answer is one sentence over and over. In five runs of the baseline 75 of its 84
  first drafts were right, and all 75 second ones `[MEASURED]`.
- **sparkplug's own MTP drafter is about as good.** In main's sweep at e9a437f ([M2_NOTES.md](M2_NOTES.md) §10, T = 0) 65.8
  to 68.1 % of the first drafts were right at four and eight streams. With two drafts at one stream, its two prompts made
  2.05 and 2.13 tokens per step `[MEASURED]`, where 0.676 and 0.596 make 2.08.

### 4.6 What the model itself wrote, and E-M2

As in §4.1, over the model's own texts:

| Scenario | MTP alone, tok/s | K ≤ 3: lookup steps | tok/s | Gain | At most | K ≤ 7: lookup steps | tok/s | Gain | At most |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `think-code` | 111.5 | 11.7 % | 111.4 | −0.2 % | +2.2 % | 10.4 % | 112.0 | +0.4 % | +2.8 % |
| `think-prose` | 112.2 | 15.2 % | 112.6 | +0.4 % | +3.3 % | 13.7 % | 113.4 | +1.1 % | +4.1 % |
| `long-prompt` | 110.4 | 14.4 % | 110.0 | −0.4 % | +3.2 % | 11.6 % | 111.1 | +0.6 % | +3.5 % |
| `answer-prose` | 111.6 | 13.9 % | 114.2 | +2.3 % | +6.6 % | 10.7 % | 116.3 | +4.2 % | +8.9 % |
| `answer-json` | 126.9 | 65.9 % | 140.0 | +10.3 % | +26.2 % | 60.9 % | 154.0 | +21.4 % | +40.2 % |
| `think-math` | 112.9 | 14.5 % | 112.4 | −0.5 % | +2.3 % | 13.5 % | 113.1 | +0.2 % | +3.0 % |
| `answer-math` | 106.3 | 2.5 % | 105.9 | −0.4 % | −0.2 % | 2.5 % | 105.9 | −0.4 % | −0.3 % |
| Geometric mean | 113.0 | | 114.8 | +1.6 % | +6.0 % | | 117.1 | +3.7 % | +8.2 % |

Thinking is new text, and so are answers to short questions: lookup changes their rate by −0.5 % to +4.2 %. The JSON answers
gain, because their text stands in the thinking before them.

**E-M2** of [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md) asks for +10 % or more on grounded work (code edits,
quoting, tool calls) before lookup drafts go into the engine's windows, and says NO-GO below +3 %. The geometric mean over
the grounded scenarios, `edit-rs`, `blocks-rs`, `chat-rename`, `chat-follow-up`, `json-edits` and `chat-quote`, and over
the model's `answer-json`:

| Windows of | This repository, grounded: gain | At most | The model's JSON answers: gain | At most | Verdict |
|---|---:|---:|---:|---:|---|
| 3 rows (K ≤ 2) | +4.2 % | +27.5 % | +1.8 % | +17.4 % | **no GO** |
| 4 rows (K ≤ 3) | +17.0 % | +43.4 % | +10.3 % | +26.2 % | **GO** |
| 8 rows (K ≤ 7) | +42.8 % | +75.4 % | +21.4 % | +40.2 % | **GO** |

Other draws move the first column by 0.2 points. They move the model's answers, which are 4,635 tokens in all, between
+1.8 % and +4.1 % with 3 rows, +9.4 % and +12.3 % with 4, and +21.1 % and +24.9 % with 8. So 4 rows are right at the bar
there. What is still missing for a final word is in §8.

**The verdict is the same at every price a row may have.** §4 goes by the line, the dearest of the three price lists there
are for a window of lookup drafts ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §2.6). The same replays at the two others
(`--costs`), the gains with windows of 3, 4 and 8 rows beside the fitted stand-in `[ESTIMATE]`:

| Price list | 8 rows, ms | This repository, 17 scenarios | The model's own texts | E-M2: grounded, this repository | E-M2: the model's JSON answers |
|---|---:|---|---|---|---|
| The line | 28.05 | +2.7 %, +10.5 %, +24.8 % | −0.3 %, +1.6 %, +3.7 % | +4.2 %, +17.0 %, +42.8 % | +1.8 %, +10.3 %, +21.4 % |
| The batch fit | 26.31 | +5.1 %, +13.3 %, +28.3 % | +0.5 %, +2.4 %, +4.5 % | +7.7 %, +21.2 %, +48.5 % | +5.5 %, +13.7 %, +26.1 % |
| The step model | 24.90 | +5.0 %, +14.0 %, +33.4 % | +0.4 %, +2.7 %, +5.7 % | +7.6 %, +22.4 %, +57.6 % | +5.5 %, +14.8 %, +32.4 % |

So the gains of §4 are the least of the three. The steps of a lone stream speak for the cheaper lists: the line has the time
of the MTP drafter in its rows, and a lookup row needs none of it.

**The drafter does best by the line at every price.** It weighs its rows by one of the lists (`HybridConfig::costs`), and the
device may go by another. Here the steps take the times of one list while the drafter goes by each of them (`--go-by`).
The gains are those with K ≤ 3 and K ≤ 7 `[ESTIMATE]`:

| The steps take | This repository: it goes by the line | The batch fit | The step model | The model's own texts: the line | The batch fit | The step model |
|---|---|---|---|---|---|---|
| The line | +10.5 %, +24.8 % | +10.3 %, +24.4 % | +10.2 %, +23.5 % | +1.6 %, +3.7 % | +1.2 %, +3.2 % | +1.3 %, +2.9 % |
| The batch fit | +13.4 %, +28.6 % | +13.3 %, +28.3 % | +13.2 %, +27.5 % | +2.6 %, +4.9 % | +2.4 %, +4.5 % | +2.4 %, +4.3 % |
| The step model | +14.2 %, +33.9 % | +14.0 %, +33.7 % | +14.0 %, +33.4 % | +2.8 %, +6.0 % | +2.6 %, +5.8 % | +2.7 %, +5.7 % |

Where one of the cheaper lists holds, going by the line is 0.1 % to 0.4 % ahead of going by the list that holds. Where the
line holds, going by another is 0.2 % to 1.0 % behind. Three other sets of draws say the same. So the line stays the
drafter's default, even if steps with lookup drafts turn out cheaper. The engine does not ask for the drafter's prices: it has
a table of its own (§7.1).

**E-S2**, the run on the device that follows, also allows no more than 1 % of loss on the bench prompt. `long-prompt` is
text behind the prompts that main times its batches with, and it is short, so the draws decide. Over six sets of them
lookup changes its rate by −1.7 % to +0.9 % with windows of 3 rows, by −1.2 % to +2.6 % with 4 and by −0.7 % to +2.7 %
with 8: −0.4 %, +0.8 % and +1.3 % on average.

## 5. Tuning the lookup drafter

Every figure of this section is a geometric mean over the 17 scenarios of this repository, from `tune_lookup`. Tokens per
step "at every match" say what a setting finds. Tokens per second say what that is worth to the hybrid drafter beside the
simple stand-in, where lookup drafts run most and a setting shows most.

### 5.1 The hash index or a suffix automaton

A suffix automaton holds every substring of the text, so it knows the longest match of any length after every
token ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3.5). The hash index looks up the last tokens in tables of n-grams
and examines a few of the places they lead to. It could miss the longest match. Drafting at every match of two
tokens or more `[MEASURED-CPU-REPLAY]`:

| What is copied | Tokens per step, K ≤ 3 | K ≤ 7 |
|---|---:|---:|
| Index: the most recent of the longest matches | 1.994 | 2.485 |
| Index: what most of the longest matches were followed by | 1.995 | 2.486 |
| Automaton: the most recent of the longest matches | 1.994 | 2.486 |
| Automaton: the first of the longest matches | 1.978 | 2.464 |

- **The automaton gains nothing.** The index's match is as long as the automaton's, up to the 64 tokens the
  index measures, at 99.57 % of the 6,098,211 positions of the emitted text, and at 99.50 % of the 743,687 that the model
  itself wrote. With 32 occurrences examined per order instead of 8 it is 99.93 % and 99.92 %.
- **Among equally long matches the most recent is the one to copy from.** The first is 0.8 % to 0.9 % worse. What
  most of them were followed by is no better than the most recent.
- **The automaton costs more.** It takes 108 B per token against 40. It cannot forget its oldest tokens. A push
  has no bound: tens to hundreds of µs in the worst cases of [V2_SPEC_TREE.md](V2_SPEC_TREE.md) §9, where the
  index takes under 0.1. And it knows one occurrence, not how many agree on what comes next, which is part of
  what a draft is weighed by (§5.4).

So the index stays, and the automaton serves to check it (`src/automaton.rs`).

### 5.2 n-gram orders, and the shortest match

| Orders | Bytes | Every match, K ≤ 3: tokens per step `[MEASURED-CPU-REPLAY]` | K ≤ 7 | Hybrid, K ≤ 3: tok/s `[ESTIMATE]` | K ≤ 7 |
|---|---:|---:|---:|---:|---:|
| 1, 2, 4, 8 | 3,407,872 | 2.135 | 2.712 | 140.3 | 158.6 |
| **1, 2, 4** | 2,621,440 | 2.135 | 2.712 | 140.3 | 158.7 |
| 1, 3, 8 | 2,621,440 | 2.130 | 2.704 | 140.4 | 158.7 |
| 2, 4, 8 | 2,621,440 | 1.994 | 2.485 | 139.7 | 157.8 |
| 2, 4, 8, 16 | 3,407,872 | 1.994 | 2.485 | 139.7 | 157.8 |
| 2 | 1,048,576 | 1.994 | 2.484 | 139.7 | 157.8 |
| 3, 5, 8 | 2,621,440 | 1.869 | 2.279 | 139.1 | 156.7 |
| 4, 8 | 1,835,008 | 1.780 | 2.141 | 138.7 | 156.2 |
| 8 | 1,048,576 | 1.587 | 1.846 | 136.3 | 152.2 |

- **Single tokens are worth matching** to a drafter that weighs its drafts: 0.4 % and 0.6 % against starting at
  two tokens. The three sets that start at 1 are within 0.1 tok/s of each other.
- **A fourth order finds nothing.** A search compares every occurrence it examines token by token, so a longer
  order only decides which ones it looks at first. Orders 1, 2 and 4 do what 1, 2, 4 and 8 do in 2.6 MB instead
  of 3.4 MB. They are the default.
- **Starting at 4 or 8 tokens loses** 1.1 % and 2.9 % with K ≤ 3, 1.6 % and 4.1 % with K ≤ 7.

A drafter that does not weigh its drafts needs a threshold instead. `LookupDrafter` with the fixed policy, every
window as deep as it may be, beside the MTP drafter at its mean:

| Shortest match | K ≤ 3: tokens per step `[MEASURED-CPU-REPLAY]` | tok/s `[ESTIMATE]` | K ≤ 7: tokens per step | tok/s |
|---:|---:|---:|---:|---:|
| 1 | 2.135 | 110.1 | 2.712 | 105.7 |
| 2 | 1.994 | 121.4 | 2.485 | 125.0 |
| 3 | 1.867 | 130.4 | 2.277 | 139.8 |
| 4 | 1.780 | 133.7 | 2.141 | 146.5 |
| 6 | 1.658 | 134.2 | 1.956 | 148.7 |
| 8 | 1.587 | 133.8 | 1.846 | 148.2 |
| 12 | 1.494 | 131.8 | 1.706 | 144.9 |

Six tokens are best, on the model's own texts eight. It comes close to the gate, which weighs drafts by the length of the
match (135.0 and 149.1). `LookupDrafter` keeps its threshold of 2 (`with_min_match` sets another): the engine's tests hold
it to its drafts, and the hybrid drafter is ahead of it at any threshold.

### 5.3 How far a search goes

| Occurrences per order | Examined per search `[MEASURED-CPU-REPLAY]` | Hybrid, K ≤ 3: tok/s `[ESTIMATE]` | K ≤ 7 |
|---:|---:|---:|---:|
| 1 | 0.72 | 139.6 | 157.3 |
| 2 | 1.23 | 140.1 | 158.4 |
| 4 | 2.00 | 140.3 | 158.6 |
| 8 | 3.11 | 140.3 | 158.7 |
| 16 | 4.62 | 140.3 | 158.6 |
| 32 | 6.52 | 140.3 | 158.6 |
| 1,024 | 14.57 | 140.3 | 158.6 |

Four occurrences per order find what there is to find; the default of 8 leaves a margin. The bound matters for
the worst case, not for the mean: of a token that occurred ten thousand times it examines eight occurrences per
order. How long a match is measured (16 to 255 tokens, 64 by default) makes a difference of 0.1 tok/s at most.

### 5.4 What a draft is weighed by, and where its rate starts

The hybrid drafter expects of every draft the acceptance that drafts of its kind had so far
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3.3). Length and agreement alone, and what two more observations add:

| Drafts are weighed by | Hybrid, K ≤ 3: tok/s `[ESTIMATE]` | K ≤ 7 |
|---|---:|---:|
| Length and agreement | 139.8 | 156.4 |
| and the marks | 140.2 | 158.3 |
| and copies that broke | 139.9 | 156.6 |
| and both | 140.3 | 158.7 |

- **The marks** say what became of the token a draft is copied from, when it was emitted: *copied* from an earlier
  one, *changed* where the text left its copy, or *new*, without a match. A place that was changed is changed
  again: behind a match of 3 or 4 tokens, with one occurrence, 0.31 of such drafts are accepted, and 0.78 of
  those from a token that was itself copied `[MEASURED-CPU-REPLAY]`.
- **Copies that broke** go on behind the change more often than not once a token of theirs has come back: 0.54
  and 0.58 of the drafts from new and copied tokens are accepted. The index finds that place only where it is
  the longest match as well.

The rates are learned from the text as it goes, from a prior worth 8 drafts. Which prior matters only to a
drafter that starts over with every request, as the drafters of a batch do (§7):

| Priors | Carried over, K ≤ 3: tok/s `[ESTIMATE]` | K ≤ 7 | Every request afresh, K ≤ 3 | K ≤ 7 |
|---|---:|---:|---:|---:|
| By the length of the match alone | 140.3 | 158.9 | 138.4 | 155.7 |
| The rates of this corpus, as built | 140.3 | 158.7 | 139.9 | 157.8 |
| Its rates on the other kinds of text | 140.3 | 158.6 | 139.8 | 157.7 |

Fitted without the kind of text they are used on, the priors do as well, so they are not fitted to this corpus in
particular. As built they were counted with 32 occurrences examined per order. Counted with today's 8 they
moved no scenario by more than 0.2 tok/s on the step model, so they were left as they are.

Acceptance by kind of draft, every scenario with the same weight, by the tokens of the match (for a copy taken up
again, by one more than those that have come back) `[MEASURED-CPU-REPLAY]`:

| Earlier occurrences | Copied from a token | 1 | 2 | 3–4 | 5–8 | 9–16 | 17–32 | 33+ | Drafts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One occurrence, or a later draft | new | 0.34 | 0.47 | 0.65 | 0.79 | 0.88 | 0.92 | 0.98 | 1,702,782 |
| One occurrence, or a later draft | copied | – | 0.67 | 0.78 | 0.87 | 0.94 | 0.96 | 0.98 | 1,331,613 |
| One occurrence, or a later draft | changed | – | 0.22 | 0.31 | 0.46 | 0.64 | 0.75 | 0.92 | 893,518 |
| Unanimous | new | 0.78 | – | 0.82 | 0.88 | 0.93 | 0.98 | 0.99 | 66,301 |
| Unanimous | copied | 0.57 | 0.69 | 0.81 | 0.93 | 0.97 | 0.99 | 1.00 | 246,686 |
| Unanimous | changed | 0.74 | 0.56 | 0.75 | 0.71 | 0.80 | 0.85 | 1.00 | 1,281 |
| Majority | new | 0.30 | – | 0.37 | 0.62 | 0.84 | 0.94 | 0.97 | 116,459 |
| Majority | copied | 0.29 | 0.35 | 0.53 | 0.75 | 0.88 | 0.94 | 0.98 | 165,559 |
| Majority | changed | 0.22 | 0.18 | 0.31 | 0.50 | 0.68 | 0.79 | 0.96 | 100,247 |
| Minority | new | 0.12 | – | 0.30 | 0.47 | 0.75 | 0.93 | 0.99 | 287,473 |
| Minority | copied | 0.11 | 0.17 | 0.32 | 0.55 | 0.78 | 0.87 | 0.97 | 155,633 |
| Minority | changed | 0.07 | 0.11 | 0.18 | 0.37 | 0.62 | 0.76 | 0.93 | 398,050 |
| Right behind the token that broke a copy | new | 0.18 |  |  |  |  |  |  | 137,810 |
| Right behind the token that broke a copy | copied | 0.23 |  |  |  |  |  |  | 110,468 |
| Right behind the token that broke a copy | changed | 0.22 |  |  |  |  |  |  | 81,725 |
| Copy taken up again | new | – | 0.54 | 0.57 | 0.59 | 0.85 | 0.40 | – | 23,928 |
| Copy taken up again | copied | – | 0.58 | 0.67 | 0.83 | 0.93 | 0.93 | – | 22,124 |
| Copy taken up again | changed | – | 0.28 | 0.39 | 0.38 | 0.51 | 0.59 | – | 15,285 |

## 6. Shapes of a window, and when to build trees

A sequence can offer several chains at once: behind its longest match, in a copy that broke, behind another
occurrence of the same suffix, and from the MTP drafter. §4 runs the best of them. Two other shapes
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §4.5) make more of the rest:

- **Joined**: one chain of all that the drafts at hand agree on. It can start with the MTP drafts and go on with
  lookup drafts, and takes the word of the surer one where they say the same. It runs on any backend, but the
  drafter has to be shown the MTP drafts, which the engine does not do ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §4.5).
- **Trees**: branches too, where another chain goes on differently, each priced with the row and the jump it
  costs. They need tree kernels ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.2).

A branch pays only where the first guess is wrong and the second is right. How often that is, by the tokens that
speak for the second guess `[MEASURED-CPU-REPLAY]`:

| Second guess | At large | 1 | 2 | 3–4 | 5–8 | 9–16 | 17–32 | All lengths | Seen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| The longest match | 0.13 | 0.18 | 0.21 | 0.29 | 0.43 | 0.55 | 0.59 | 0.22 | 75,734 |
| A copy that broke | 0.12 | 0.21 | 0.38 | 0.49 | 0.45 | 0.57 | 0.43 | 0.25 | 140,392 |
| Another occurrence of the suffix | 0.06 | 0.11 | 0.15 | 0.20 | 0.28 | 0.28 | 0.32 | 0.13 | 972,535 |

It is right in 13 % to 25 % of the cases: where a copy breaks, the text tends to be new. The next table has what
the shapes are worth beside the simulated MTP drafter `[ESTIMATE]`, whose wrong drafts are never the ones the
lookup drafter makes. That favours a second guess.

| Kind of text | K ≤ 3: chains | Joined | Trees | Branch, saved by it | K ≤ 7: chains | Joined | Trees | Branch, saved by it |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code | 150.2 | 150.5 (+0.2 %) | 150.5 (+0.2 %) | 1 %, 32 % | 178.0 | 178.7 (+0.4 %) | 178.8 (+0.4 %) | 3 %, 46 % |
| JSON | 144.9 | 145.5 (+0.4 %) | 145.6 (+0.5 %) | 1 %, 29 % | 162.7 | 163.8 (+0.7 %) | 163.9 (+0.7 %) | 7 %, 29 % |
| RAG | 114.0 | 114.1 (+0.1 %) | 114.2 (+0.1 %) | 3 %, 35 % | 116.3 | 116.5 (+0.2 %) | 116.6 (+0.2 %) | 7 %, 43 % |
| Prose | 108.5 | 108.6 (+0.1 %) | 108.6 (+0.1 %) | 3 %, 25 % | 108.6 | 108.8 (+0.2 %) | 108.9 (+0.2 %) | 5 %, 37 % |
| Prose, edited | 165.6 | 165.7 (+0.1 %) | 165.8 (+0.1 %) | 0 %, 40 % | 208.6 | 209.0 (+0.2 %) | 209.2 (+0.3 %) | 1 %, 44 % |
| **All** | 138.4 | 138.7 (+0.2 %) | 138.7 (+0.2 %) | 1 %, 32 % | 156.3 | 156.8 (+0.4 %) | 156.9 (+0.4 %) | 4 %, 41 % |
| All, beside the simple stand-in | 140.3 | 140.5 (+0.2 %) | 140.6 (+0.2 %) | 2 %, 25 % | 158.7 | 159.2 (+0.3 %) | 159.2 (+0.3 %) | 5 %, 33 % |
| The model's own texts | 114.8 | 115.0 (+0.2 %) | 115.0 (+0.2 %) | 3 %, 24 % | 117.1 | 117.7 (+0.5 %) | 117.8 (+0.5 %) | 6 %, 35 % |

"Branch, saved by it" is the share of the windows of host drafts that branch, and of those the share in which the
branch held and the first chain did not.

- **What there is to gain needs no branch.** Joined chains gain as much as trees, 0.2 % and 0.4 %. Five other sets of draws
  move that by 0.1 points.
- **Without the MTP drafter there is nothing to gain**: joined chains make what chains do, and trees 0.1 % less
  with K ≤ 3 and 0.3 % less with K ≤ 7. The branches that looked worth their rows were not.
- **Windows seldom branch**, 1 % of them with K ≤ 3 and 4 % with K ≤ 7, because a row costs more than such a second guess
  brings in.

**The rule for trees against chains** (ADR-012's E-S4). What is left to try is the MTP drafter's own second candidate as a
sibling of its first. [V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.8 has the reasoning, and the example `census` applies the rule
to whatever a run has logged:

| Streams | The second candidate is right, of all windows | Of a sibling's experts, read anyway | Verdict |
|---|---|---|---|
| 4 or more | any | any | **NO-GO**. It gains less than 3 %, were the candidate right wherever the first is wrong and all of its experts read anyway. |
| 3, 2, 1 | below 0.25, 0.17, 0.09 | any | **NO-GO** |
| 1 | 0.25 or more | half or more | **GO**: 3 % more tok/s, by the cheapest price of a row and by the dearest |
| 1 | 0.21 or more | four fifths or more | **GO** |
| up to 3 | in between | | **NO-GO for now**: time what an expert costs in a window of 4 rows first, since the prices differ on that |

**Today the verdict is NO-GO**: the first candidate is right in 67.6 % of the windows `[MEASURED]`, and nobody has counted
how often the second one is in the rest, nor what experts siblings share.

## 7. Batches

### 7.1 What is replayed

Concurrent streams, each with a request of its own and all of them in every step (`replay_batch`). **The engine's own code
picks the windows and the programs** (`replay_engine`, [V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.6). Only the model is not
there: its tokens are the recorded ones. For one stream HD-11 holds what it counts to the steps that the engine runs. A
stream whose request ends takes the next one at once, with the drafter of the one that has ended, which still knows how
often each kind of copy was right. Steps are counted while every stream is busy; prefill is left out. The requests are one of
every scenario in turn (§2.4), cut at 384 emitted tokens: 408 of this repository's and 406 of the model's own, or 160 to 162
of one kind of text.

| In the tables | What runs |
|---|---|
| MTP drafts, fixed K | The MTP drafter alone, with two drafts in programs of up to three streams and one in larger ones. That was the engine's rule at d97241c, and gates still go by it (`KPolicy::Fixed`). |
| MTP drafts | The MTP drafter alone, up to two drafts, under the engine's plan: `--drafter mtp`, the default. **Every gain is over this one**, unless it says otherwise. |
| Hybrid, fixed K | Every draft that the hybrid drafter has, up to seven, in programs of up to three streams, and one in larger ones. |
| Hybrid | The hybrid drafter under the engine's plan: `--drafter hybrid`. It opens windows of up to 7 drafts; fewer are `--host-drafts`. |

**A step takes what the engine's own table has for it** `[ESTIMATE]`: nine steps in it were timed on the device, and the others
come from a model of its kernels ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md#what-a-row-is-worth)). For a stream alone it has
24.7 ms for a window of 7 lookup drafts, where the line of §2.2 has 28.05. ADR-003 also has the comparison of all kinds of text
at the step times of newer kernels, with other draws, and beside the simple stand-in.

**A program had 8 streams and 24 rows at most** when the tables of this section were made. Since c533a09 it has 16 and 32,
on the device and in the replays. So with four streams or more, windows can be deeper today than they are here, and 16
streams fit into one pass over the weights. The tables have not been made again since. The replays have no scores of the
model's draft head either, by which the engine goes too since ba361fc where it picks K
([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md#what-a-row-is-worth)).

**The vocabulary is another one than in the sections above**: the public Tekken vocabulary of `mistral_common`
(`tekken_240911.json`), which cuts these texts into 5 % to 16 % more tokens than the checkpoint's own. That changes little:
with it the geometric means over one stream (K ≤ 3 and K ≤ 7) are 138.8 and 156.4 tok/s for this repository, where §4.2 has
138.4 and 156.3, and 116.9 and 119.4 for the model's own texts, where §4.6 has 114.8 and 117.1.

### 7.2 All kinds of text

Tokens per second of all streams together `[ESTIMATE]`:

| Text | Streams | MTP drafts, fixed K | MTP drafts | Hybrid, fixed K | Hybrid, up to 2 drafts | Up to 3 | Up to 5 | Up to 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Repository | 1 | 126.8 (+0.2 %) | 126.5 | 148.9 (+17.7 %) | 133.7 (+5.7 %) | 142.0 (+12.3 %) | 150.3 (+18.8 %) | 157.4 (+24.5 %) |
|  | 2 | 194.9 (0.0 %) | 194.9 | 199.5 (+2.4 %) | 202.4 (+3.8 %) | 212.3 (+8.9 %) | 216.9 (+11.3 %) | 223.8 (+14.8 %) |
|  | 4 | 258.0 (−5.1 %) | 271.8 | 263.1 (−3.2 %) | 277.6 (+2.1 %) | 285.3 (+4.9 %) | 293.8 (+8.1 %) | 293.9 (+8.1 %) |
|  | 8 | 363.3 (−1.7 %) | 369.5 | 371.2 (+0.5 %) | 378.5 (+2.5 %) | 378.8 (+2.5 %) | 378.9 (+2.6 %) | 379.6 (+2.8 %) |
|  | 16 | 363.5 (−3.1 %) | 375.1 | 371.5 (−1.0 %) | 399.0 (+6.4 %) | 398.2 (+6.2 %) | 398.3 (+6.2 %) | 397.6 (+6.0 %) |
| Model's own | 1 | 113.1 (+0.5 %) | 112.6 | 111.2 (−1.2 %) | 113.6 (+0.9 %) | 115.1 (+2.3 %) | 116.4 (+3.4 %) | 117.1 (+4.0 %) |
|  | 2 | 173.9 (0.0 %) | 173.9 | 153.5 (−11.7 %) | 174.0 (+0.1 %) | 175.3 (+0.8 %) | 175.5 (+0.9 %) | 175.7 (+1.1 %) |
|  | 4 | 243.6 (−0.3 %) | 244.4 | 244.7 (+0.1 %) | 245.2 (+0.3 %) | 245.4 (+0.4 %) | 245.3 (+0.4 %) | 245.7 (+0.5 %) |
|  | 8 | 342.6 (−0.7 %) | 344.9 | 344.8 (0.0 %) | 346.0 (+0.3 %) | 346.1 (+0.4 %) | 346.0 (+0.3 %) | 346.0 (+0.3 %) |
|  | 16 | 342.8 (−0.5 %) | 344.6 | 344.7 (0.0 %) | 347.0 (+0.7 %) | 347.0 (+0.7 %) | 346.9 (+0.7 %) | 346.7 (+0.6 %) |

What the engine's steps run with the hybrid drafter and windows of up to 7 drafts, and beside it what they run with the MTP
drafter alone `[ESTIMATE]`:

| Text | Streams | Step, ms | With MTP alone | Tokens per stream | With MTP alone | Programs | Mean K | Windows of copies | Accepted | Windows of MTP drafts | Accepted | MTP drafts on demand |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Repository | 1 | 20.0 | 18.1 | 3.15 | 2.29 | 1.00 | 3.38 | 39 % | 72 % | 60 % | 47 % | 0.13 |
|  | 2 | 27.1 | 23.6 | 3.03 | 2.30 | 1.00 | 3.47 | 41 % | 75 % | 59 % | 47 % | 0.12 |
|  | 4 | 34.2 | 33.2 | 2.51 | 2.26 | 1.00 | 2.53 | 48 % | 74 % | 51 % | 55 % | 0.07 |
|  | 8 | 43.3 | 47.0 | 2.05 | 2.17 | 1.05 | 1.56 | 55 % | 90 % | 45 % | 57 % | 0.02 |
|  | 16 | 88.4 | 88.9 | 2.20 | 2.08 | 2.08 | 1.71 | 56 % | 83 % | 43 % | 59 % | 0.23 |
| Model's own | 1 | 18.5 | 18.0 | 2.17 | 2.03 | 1.00 | 2.30 | 18 % | 58 % | 82 % | 47 % | 0.10 |
|  | 2 | 24.1 | 23.6 | 2.11 | 2.05 | 1.00 | 2.18 | 19 % | 71 % | 80 % | 47 % | 0.03 |
|  | 4 | 28.6 | 29.3 | 1.75 | 1.79 | 1.00 | 1.20 | 25 % | 83 % | 75 % | 57 % | 0.00 |
|  | 8 | 39.0 | 38.9 | 1.69 | 1.68 | 1.00 | 1.02 | 27 % | 91 % | 73 % | 59 % | 0.00 |
|  | 16 | 79.0 | 78.7 | 1.71 | 1.70 | 2.00 | 1.07 | 26 % | 85 % | 74 % | 59 % | 0.04 |

- **The hybrid drafter is ahead for every number of streams, on both kinds of text.** Alone, a stream gains most, 24.5 % and
  4.0 %: its drafts share a pass over the weights that a batch shares already. That is what the drafter gains by its own
  prices and with every scenario weighed alike, too: 24.8 % (§4.2) and 3.7 % (§4.6).
- **It takes the engine's plan for that.** With a fixed K a copy makes rows for all streams of its program, however unsure it
  is: that loses 11.7 % at two streams of the model's own texts, and 3.2 % at four of this repository's.
- **The plan is worth something without lookup.** Where the MTP drafter is good at a text, two of its drafts pay in larger
  programs as well. On this repository's texts that makes 5.3 %, 1.7 % and 3.2 % at 4, 8 and 16 streams. A stream alone has
  two drafts under either rule, and the plan is 0.2 % to 0.5 % behind there, since it gives them up now and then.
- **From eight streams on 3 rows to a window are enough**, because a program of 24 rows has three for each of its entries.
  Four streams use 6, and a stream alone uses all 8. In a program of 32 rows eight streams have four each, and four have 8.
- **Streams beyond a program take another one**: 16 streams need two passes over the weights here and make hardly more than
  8. Since c533a09 one is enough for them (§7.1).
- **Draws.** Two other sets move a gain by 0.4 points or less.

### 7.3 By kind of text

All streams write the same kind of text, with up to 7 drafts to a window. Tokens per second of all streams together, and the
gain over MTP drafts under the same plan `[ESTIMATE]`:

| Text | Kind | 1 stream | 2 streams | 4 streams | 8 streams | 16 streams |
|---|---|---:|---:|---:|---:|---:|
| Repository | Code | 182.3 (+37.9 %) | 253.1 (+24.3 %) | 318.8 (+12.5 %) | 399.4 (+4.1 %) | 429.2 (+10.7 %) |
|  | JSON | 163.8 (+26.9 %) | 231.5 (+16.4 %) | 310.1 (+11.9 %) | 391.7 (+4.5 %) | 404.0 (+8.3 %) |
|  | RAG | 119.9 (+4.8 %) | 179.2 (+1.4 %) | 248.7 (+0.8 %) | 348.5 (+0.3 %) | 349.7 (+0.9 %) |
|  | Prose | 111.1 (+0.9 %) | 169.8 (+0.2 %) | 240.9 (+0.2 %) | 341.1 (+0.1 %) | 341.0 (+0.1 %) |
|  | Prose, edited | 236.1 (+66.8 %) | 311.4 (+43.0 %) | 395.2 (+30.2 %) | 446.0 (+8.6 %) | 486.1 (+18.6 %) |
| Model's own | Code | 108.4 (0.0 %) | 166.9 (−0.3 %) | 237.9 (−0.1 %) | 337.2 (−0.1 %) | 337.2 (−0.1 %) |
|  | Prose | 114.5 (+2.6 %) | 173.1 (+0.6 %) | 243.2 (+0.3 %) | 342.9 (+0.2 %) | 343.0 (+0.2 %) |
|  | JSON | 168.9 (+30.9 %) | 240.7 (+21.2 %) | 318.3 (+15.0 %) | 394.9 (+5.4 %) | 412.0 (+9.3 %) |
|  | Math | 110.0 (+0.3 %) | 168.6 (−0.5 %) | 239.9 (0.0 %) | 339.3 (−0.1 %) | 339.4 (0.0 %) |

**One stream in mixed traffic**: here the streams write all kinds of text, one request of every scenario in turn. The tokens
per second of one stream, from the first token of its requests to their last, and what it gains or loses if all streams have
the hybrid drafter `[ESTIMATE]`:

| Text | Kind | 1 stream | 2 streams | 4 streams | 8 streams | 16 streams |
|---|---|---:|---:|---:|---:|---:|
| Repository | Code | 181.7 (+37.9 %) | 126.5 (+24.7 %) | 80.3 (+13.6 %) | 50.4 (+5.1 %) | 27.4 (+10.4 %) |
|  | JSON | 160.8 (+25.3 %) | 112.7 (+14.0 %) | 75.4 (+9.3 %) | 46.9 (+1.1 %) | 25.6 (+6.1 %) |
|  | RAG | 119.0 (+3.1 %) | 90.3 (+1.3 %) | 61.8 (−0.5 %) | 43.4 (+1.5 %) | 20.5 (−0.2 %) |
|  | Prose | 109.3 (−0.3 %) | 77.6 (−8.2 %) | 55.2 (−7.0 %) | 40.5 (−1.2 %) | 19.0 (−0.4 %) |
|  | Prose, edited | 247.8 (+73.3 %) | 170.2 (+54.6 %) | 96.4 (+26.2 %) | 53.4 (+4.5 %) | 31.9 (+12.3 %) |
| Model's own | Code | 107.8 (−0.8 %) | 83.1 (−0.9 %) | 59.3 (−0.1 %) | 42.2 (−0.2 %) | 20.9 (−0.5 %) |
|  | Prose | 113.4 (+2.4 %) | 85.3 (−0.4 %) | 60.9 (+0.8 %) | 42.8 (+0.2 %) | 21.4 (+0.5 %) |
|  | JSON | 168.7 (+31.1 %) | 115.8 (+16.8 %) | 69.3 (+1.8 %) | 47.2 (+2.2 %) | 24.4 (+3.9 %) |
|  | Math | 109.4 (−0.8 %) | 83.3 (−2.2 %) | 59.8 (−0.1 %) | 42.5 (−0.1 %) | 21.2 (−0.1 %) |

- **Among their like, copies gain and new text loses next to nothing**: new code, prose and math move by −0.5 % to +2.6 %.
- **In mixed traffic the new text pays for the copies beside it.** The plan is the best one for all streams together, and not
  for each. A stream of prose is 8.2 % slower beside one other stream of this repository's texts, 7.0 % among four and
  1.2 % or less among eight and sixteen, because the others' copies make the windows deeper. Among the model's own texts,
  which copy less, nobody loses more than 2.2 %. No option of the engine bounds that yet
  ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md#consequences)).

### 7.4 What the backend's bounds are worth

**The rows of a window**: the last four columns of the first table of §7.2. The MTP drafter has two drafts at most in all of
them. Longer windows take a longer state ring ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1): one more GDP state for windows of 4
rows than for those of 3, and five more for those of 8. At one stream windows of 4 rows have half of what there is to gain.

**The bounds of a program.** What follows was replayed before the search moved into the engine, on the two fits to the steps of
d97241c ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §2.6). The code for it is gone since; it is in the history up to 62ffaa6 `[ESTIMATE]`:

- **Windows as deep as each stream asks for**, without the padding to the deepest of the program, would add 10 % to 12 % at four
  streams and 7 % to 9 % at eight. The kernels would have to look up the entry of a row in a table.
- **More than 24 rows** are worth nothing, since they take another pass over the weights. (So it was: one pass takes 32 since
  c533a09.)
- **16 entries** would add 8 % to 14 % at 16 streams. The device has them since c533a09, and 32 rows in one pass.

### 7.5 The best K by kind of text

How deep windows should be depends on what the text copies, and on how many streams share a step. Here all streams write
the same kind of text (`replay_rows`). A bound K lets every window hold as many drafts as there are for it, up to K and
whatever they cost: a copy's where the text copies, the MTP drafter's elsewhere, of which there are two at most. **The engine**
has no such bound but its plan.

- **Edits and copies** are `edit-rs`, `edit-md`, `blocks-rs`, `blocks-md`, `chat-rename`, `chat-follow-up` and
  `chat-quote`. **Code** is `file-rs`, `file-rs-dir` and `code-tests`. **JSON** is the three `json` scenarios. **Prose** is
  `prose-md`, `file-md`, `doc-summary` and `commit-message`. The model's own texts are grouped as in §2.4, and taken whole.
- **Best K** is the bound that makes the most tok/s, with the others that come within 0.2 % of it.
- **Mean K** is how deep the engine's windows are on average, and **tok/s** what it makes, all streams together, with the gain
  over the MTP drafter alone at its best fixed K.

| Kind of text | Text | 1 stream: best K | Mean K | tok/s | 4 streams: best K | Mean K | tok/s | 8 streams: best K | Mean K | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Code | repository | 3 or 4 | 2.8 | 125.6 (+7.3 %) | 2 | 1.6 | 255.1 (+1.7 %) | 1 | 1.1 | 353.2 (+0.4 %) |
| Edits and copies | repository | 7 | 4.9 | 229.2 (+62.6 %) | 5 to 7 | 4.4 | 384.0 (+27.1 %) | 2 to 7 | 3.1 | 440.6 (+7.7 %) |
| JSON | repository | 7 | 4.4 | 163.8 (+26.7 %) | 5 to 7 | 3.4 | 310.1 (+11.9 %) | 2 to 7 | 1.7 | 391.7 (+4.3 %) |
| Prose | repository | 2 or 3 | 2.1 | 111.6 (+0.4 %) | 1 | 1.1 | 241.0 (−0.3 %) | 1 | 1.0 | 340.9 (−0.3 %) |
| Code | model's own | 2 or 3 | 2.3 | 116.4 (+2.2 %) | 1 | 1.2 | 246.3 (+0.5 %) | 1 | 1.0 | 346.9 (−0.1 %) |
| Prose | model's own | 2 or 3 | 2.4 | 119.1 (+3.5 %) | 1 or 2 | 1.3 | 249.2 (+1.0 %) | 1 | 1.0 | 350.1 (+0.5 %) |
| JSON | model's own | 7 | 4.2 | 169.7 (+30.0 %) | 5 to 7 | 3.2 | 314.9 (+13.0 %) | 2 to 5 | 1.7 | 397.4 (+5.0 %) |
| Math | model's own | 3 | 2.9 | 126.7 (+5.0 %) | 2 | 1.8 | 259.2 (+0.1 %) | 1 | 1.1 | 357.7 (+0.2 %) |

What every bound makes, the best in bold `[ESTIMATE]`:

| Kind of text | Text | Streams | No drafts | MTP alone | K ≤ 1 | K ≤ 2 | K ≤ 3 | K ≤ 4 | K ≤ 5 | K ≤ 6 | K ≤ 7 | The engine |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Code | repository | 1 | 69.4 | 117.1 (K = 2) | 107.8 | 119.1 | 120.8 | **120.9** | 116.9 | 116.5 | 116.1 | 125.6 |
| Code | repository | 4 | 191.0 | 250.8 (K = 2) | 249.6 | **251.6** | 241.6 | 225.8 | 218.7 | 218.1 | 217.7 | 255.1 |
| Code | repository | 8 | 290.1 | 351.9 (K = 1) | **353.3** | 340.7 | 340.7 | 340.7 | 340.7 | 340.7 | 340.7 | 353.2 |
| Edits and copies | repository | 1 | 69.4 | 141.0 (K = 2) | 123.6 | 157.9 | 177.7 | 194.5 | 199.2 | 211.5 | **222.4** | 229.2 |
| Edits and copies | repository | 4 | 191.0 | 302.2 (K = 2) | 283.6 | 326.7 | 355.4 | 365.9 | **384.8** | 384.5 | 384.4 | 384.0 |
| Edits and copies | repository | 8 | 290.1 | 409.1 (K = 2) | 397.3 | 434.8 | **435.2** | 435.0 | 435.0 | 435.1 | 435.2 | 440.6 |
| JSON | repository | 1 | 69.4 | 129.3 (K = 2) | 115.6 | 139.0 | 147.9 | 155.2 | 153.1 | 155.9 | **157.5** | 163.8 |
| JSON | repository | 4 | 191.0 | 277.3 (K = 2) | 264.7 | 287.9 | 296.4 | 293.4 | 297.1 | 297.1 | **297.1** | 310.1 |
| JSON | repository | 8 | 290.1 | 375.4 (K = 2) | 374.2 | 388.2 | **388.9** | 388.9 | 388.4 | 388.4 | 388.5 | 391.7 |
| Prose | repository | 1 | 69.4 | 111.1 (K = 2) | 103.7 | **111.0** | 111.0 | 110.2 | 108.0 | 107.4 | 106.8 | 111.6 |
| Prose | repository | 4 | 191.0 | 241.6 (K = 1) | **241.7** | 237.6 | 227.6 | 215.5 | 208.2 | 207.3 | 206.7 | 241.0 |
| Prose | repository | 8 | 290.1 | 342.1 (K = 1) | **342.0** | 321.1 | 321.1 | 321.1 | 321.1 | 321.1 | 321.1 | 340.9 |
| Code | model's own | 1 | 69.4 | 113.9 (K = 2) | 105.5 | **114.3** | 114.1 | 113.2 | 110.1 | 109.2 | 108.3 | 116.4 |
| Code | model's own | 4 | 191.0 | 245.2 (K = 1) | **245.6** | 244.0 | 231.2 | 215.5 | 207.5 | 206.6 | 206.1 | 246.3 |
| Code | model's own | 8 | 290.1 | 347.1 (K = 1) | **347.8** | 330.4 | 330.4 | 330.4 | 330.4 | 330.4 | 330.4 | 346.9 |
| Prose | model's own | 1 | 69.4 | 115.0 (K = 2) | 106.6 | 116.1 | **116.2** | 115.1 | 111.4 | 110.4 | 109.5 | 119.1 |
| Prose | model's own | 4 | 191.0 | 246.7 (K = 2) | **247.9** | 247.5 | 234.4 | 217.5 | 209.1 | 208.4 | 208.0 | 249.2 |
| Prose | model's own | 8 | 290.1 | 348.5 (K = 1) | **350.9** | 335.0 | 335.0 | 335.0 | 335.0 | 335.0 | 335.0 | 350.1 |
| JSON | model's own | 1 | 69.4 | 130.5 (K = 2) | 117.0 | 138.9 | 151.4 | 159.7 | 155.4 | 159.6 | **161.4** | 169.7 |
| JSON | model's own | 4 | 191.0 | 278.8 (K = 2) | 267.3 | 286.6 | 300.9 | 297.8 | 302.7 | **302.9** | 302.5 | 314.9 |
| JSON | model's own | 8 | 290.1 | 378.3 (K = 2) | 377.2 | 390.1 | 390.1 | 390.1 | **390.6** | 389.7 | 389.7 | 397.4 |
| Math | model's own | 1 | 69.4 | 120.6 (K = 2) | 108.9 | 121.5 | **122.5** | 121.8 | 116.9 | 115.8 | 114.9 | 126.7 |
| Math | model's own | 4 | 191.0 | 258.8 (K = 2) | 252.7 | **258.4** | 246.5 | 229.2 | 221.3 | 220.7 | 220.2 | 259.2 |
| Math | model's own | 8 | 290.1 | 356.9 (K = 1) | **357.7** | 349.5 | 349.5 | 349.5 | 349.5 | 349.5 | 349.5 | 357.7 |

- **A lone stream should go as deep as its copy.** Edits and JSON are best at 7 drafts, the most a window holds. Text that
  copies little is best at 2 to 4, and 4 % to 6 % slower at 7.
- **For copies, four streams want 5 drafts and eight want 2**, which is what 24 rows hold for so many windows; 32 rows hold 7
  and 3. All other text is best at 1 or 2 with four streams, and at 1 with eight.
- **The engine needs no table like this one.** In three sets of draws it is ahead of the best fixed bound by up to 6 %
  and never more than 0.4 % behind it, because it changes the depth from step to step and knows which copies are sure.
- **Beside the simple stand-in** the best K is the same or one more, the engine is 0.9 % behind it at worst, and the gains are
  the most there can be: 106 %, 59 % and 30 % on this repository's edits, 46 %, 28 % and 15 % on its JSON.
- **Draws.** Two other sets move a rate by 1.3 % at most and a gain by 1.1 points, most of all on the model's own JSON, of
  which there is least. The best K stays the same, but for bounds that come within 0.2 % of it.

### 7.6 Predictions

A client that asks for an edit, or asks the same thing again, often knows most of the answer already and can send it
along: OpenAI's Predicted Outputs. The lookup drafter then drafts from that text from the first token on
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3.6). Eight kinds of request (`replay_prediction`), those of the repository cut at 1,024
emitted tokens `[MEASURED-CPU-REPLAY]`:

| Request | What the client predicts | In the prompt too | Requests | Tokens emitted | Copied from the prediction | From another request's | Tokens predicted | Accepted |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `edit-rs` | the `.rs` file before the edit | yes | 293 | 285,422 | 91.1 % | 3.7 % | 1,292,416 | 20.1 % |
| `edit-md` | the `.md` file before the edit | yes | 69 | 70,443 | 92.8 % | 15.0 % | 789,848 | 8.3 % |
| `chat-rename` | the lines before the renaming | yes | 64 | 52,502 | 95.4 % | 1.6 % | 59,589 | 84.0 % |
| `chat-follow-up` | the lines of the first turn | yes | 64 | 52,019 | 96.4 % | 1.5 % | 62,588 | 80.1 % |
| `again-rs` | the last version of a `.rs` file that is generated again | no | 293 | 285,422 | 91.1 % | 3.7 % | 1,292,416 | 20.1 % |
| `again-md` | the same of a `.md` file | no | 69 | 70,443 | 92.8 % | 15.0 % | 789,848 | 8.3 % |
| `again-task` | what an earlier run answered to the task | no | 48 | 14,442 | 86.9 % | 3.7 % | 14,119 | 88.9 % |
| `again-math` | what an earlier run answered to the question | no | 290 | 21,755 | 81.7 % | 5.5 % | 22,092 | 80.5 % |

What it is worth under the engine's plan: tokens per second of all streams together, with the difference from the hybrid
drafter without a prediction `[ESTIMATE]`:

| Request | Streams | MTP alone | No prediction | The prediction | Another request's | The answer itself | Drafts per window |
|---|---:|---:|---:|---:|---:|---:|---:|
| `edit-rs` | 1 | 146.3 | 269.9 | 271.3 (+0.5 %) | −0.8 % | +19.8 % | 5.76 |
| `edit-rs` | 4 | 313.9 | 457.6 | 459.1 (+0.3 %) | −0.4 % | +22.9 % | 4.78 |
| `edit-rs` | 8 | 424.9 | 486.5 | 487.7 (+0.2 %) | −0.3 % | +15.6 % | 4.13 |
| `edit-md` | 1 | 146.9 | 276.2 | 277.3 (+0.4 %) | +0.2 % | +17.1 % | 5.84 |
| `edit-md` | 4 | 315.0 | 462.4 | 462.0 (−0.1 %) | +0.3 % | +21.8 % | 4.86 |
| `edit-md` | 8 | 427.6 | 496.0 | 497.7 (+0.3 %) | +0.2 % | +13.6 % | 4.32 |
| `chat-rename` | 1 | 148.5 | 294.6 | 294.3 (−0.1 %) | 0.0 % | +9.7 % | 6.55 |
| `chat-rename` | 4 | 318.7 | 512.3 | 512.0 (−0.1 %) | 0.0 % | +9.7 % | 4.98 |
| `chat-rename` | 8 | 431.4 | 519.4 | 519.4 (0.0 %) | 0.0 % | +8.2 % | 4.67 |
| `chat-follow-up` | 1 | 149.4 | 301.1 | 301.1 (0.0 %) | −0.1 % | +7.3 % | 6.50 |
| `chat-follow-up` | 4 | 320.7 | 521.5 | 519.9 (−0.3 %) | 0.0 % | +7.8 % | 4.98 |
| `chat-follow-up` | 8 | 433.8 | 526.6 | 523.9 (−0.5 %) | −0.3 % | +6.7 % | 4.72 |
| `again-rs` | 1 | 111.4 | 113.2 | 271.3 (+139.7 %) | +0.4 % | +185.6 % | 5.78 |
| `again-rs` | 4 | 242.0 | 243.1 | 459.9 (+89.2 %) | 0.0 % | +131.3 % | 4.75 |
| `again-rs` | 8 | 342.3 | 343.2 | 487.1 (+41.9 %) | +0.1 % | +63.9 % | 4.16 |
| `again-md` | 1 | 110.0 | 110.0 | 278.0 (+152.7 %) | +6.7 % | +194.1 % | 5.81 |
| `again-md` | 4 | 240.1 | 240.0 | 462.1 (+92.6 %) | +2.9 % | +134.6 % | 4.91 |
| `again-md` | 8 | 339.8 | 339.6 | 497.9 (+46.6 %) | +2.0 % | +66.0 % | 4.31 |
| `again-task` | 1 | 126.7 | 162.0 | 255.8 (+57.9 %) | −1.4 % | +98.4 % | 5.91 |
| `again-task` | 4 | 272.9 | 307.2 | 460.0 (+49.7 %) | +0.7 % | +82.2 % | 4.95 |
| `again-task` | 8 | 370.3 | 389.6 | 484.7 (+24.4 %) | −0.2 % | +43.6 % | 3.48 |
| `again-math` | 1 | 107.7 | 107.0 | 209.7 (+96.0 %) | −0.1 % | +195.1 % | 5.07 |
| `again-math` | 4 | 236.0 | 235.6 | 372.4 (+58.1 %) | 0.0 % | +131.6 % | 4.27 |
| `again-math` | 8 | 335.8 | 335.0 | 428.9 (+28.0 %) | 0.0 % | +62.4 % | 2.24 |

- **Where the prompt has the text, a prediction changes nothing**: −0.5 % to +0.5 %. Lookup finds the text there.
- **Where only the client has it, it is worth more than anything else in this document**: 140 % and 153 % for a file that is
  generated again, 58 % for a task and 96 % for a question of GSM8K at one stream; 50 % to 93 % at four, 24 % to 47 % at
  eight. A stream alone then makes 210 to 278 tok/s.
- **A prediction that is wrong costs little.** That of another request changes the rate by −1.4 % to +6.7 %. The gain comes
  from documents that share text with one another.
- **The answer itself is the most there can be**: a stream alone makes 316 to 323 tok/s with it, a full window of 8 rows in
  every step.
- **The share accepted** is what a client is told ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3.6 has how it is counted). Of a
  whole-file edit that is cut at 1,024 tokens most of the prediction is never reached.
- **It is taken as what comes next, not as text that came before.** In front of the prompt, like any other text, it would
  make 179.2 tok/s on the questions of GSM8K instead of 186.8, 231.4 instead of 236.6 on the tasks, and within 1 % of the same
  on the others (one stream, at the drafter's own prices).
- **The tasks and the questions are the model's own.** 14 tasks and 290 questions were answered in two runs. The second
  answer is replayed, and the first one is its prediction, alike or not.

## 8. What this says, and what it does not

**What it says to the experiments of [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md):**

| Experiment | GO, and NO-GO | What there is | Verdict |
|---|---|---|---|
| E-M2, lookup drafts on grounded work | ≥ +10 % at ≤ 50 µs of CPU per step; < +3 % | §4.6: +4.2 % and +1.8 % with windows of 3 rows, +17.0 % and +10.3 % with 4, +42.8 % and +21.4 % with 8; 0.9 µs per step | **GO for one stream with windows of 4 rows or more**, as `--drafter hybrid` has them; not with 3 |
| E-S2, lookup drafts on the device | ≥ +10 % on grounded work and ≥ −1 % on the bench prompt | §4.6: −0.4 %, +0.8 % and +1.3 % on text behind that prompt with windows of 3, 4 and 8 rows, over six sets of draws | to be run, with windows of 4 rows or more |
| E-S1, more MTP drafts | K = 3 where it is faster; otherwise K = 2 stays | main has run it with a stream alone: 114.8 tok/s with three drafts and 111.8 with four, against 116.6 with two `[MEASURED]` (3a718e6) | **K = 2 stays** |
| E-M3 (a), the experts that M rows read | at most 10 % more than the model has at M = 5 and 8; more than 25 % withdraws K > 2 | 3 rows read 11.6 % fewer at T = 0 and 15.5 % fewer at T = 0.6 `[MEASURED]` | no objection as far as 3 rows go; 5 and 8 are open |
| E-M3 (b), the experts that siblings share | ≥ 50 %; less closes trees | nothing | open |
| E-M4, drafts by position | the third right ≥ 0.55 of the time; < 0.45 | 0.583 behind 0.615 and 0.554 `[MEASURED]` | passes its bar, and a third draft does not pay all the same (E-S1) |
| E-S4, trees | was: 0.08 of all windows at 80 % shared experts, 0.19 at 50 % | no count of second candidates | **NO-GO**; the bars are now 0.21 and 0.25, and below 0.09 it is closed (§6) |

The figures of E-M3 and E-M4 are the baseline's, and [V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.8 has where they come from.

**What it says about drafting:**

- **Lookup drafts need a price.** Drafted at every match, they cost new code 25 % to 28 % and prose 27 % to 35 %
  against the MTP drafter alone, because a lookup window takes the step away from the MTP drafter `[ESTIMATE]`.
  The hybrid drafter gives those steps back: it runs lookup drafts in 1.7 % to 8.7 % of the steps of prose and
  in 18 % to 20 % of those of new code (K ≤ 7).
- **Match length is the first signal.** Conditional acceptance is 0.21 to 0.91 behind a match of 2 tokens and
  0.88 to 1.00 beyond 32, where there is one. It falls again with the length where text comes from a template:
  from 0.95 at 5–8 tokens to 0.80 at 17–32 in `code-tests`, where a repeat of the template reaches the next
  function's name. On new text a draft at depth 7 is accepted 0.05 to 0.06 (code) and 0.01 (prose) of the time.
- **What became of the source is the second.** A token at which a copy was left before is the worse source at
  every length: 0.22 against 0.67 for one that was copied behind 2 tokens, 0.64 against 0.94 behind 9 to 16
  (§5.4).
- **Files of the same directory barely help.** They raise the tokens per step on new code by 0.10 (1.502 to
  1.602, K ≤ 7). More positions have a match (94.4 % against 88.8 %), but the matches are hardly better
  (48.0 % right against 47.4 %).
- **The output format matters.** The commits written as whole files run at 237.1 tok/s, as search-and-replace
  blocks at 160.0 (K ≤ 7). The blocks still finish first: they take 0.29 of the tokens.
- **In a batch, rows are what streams compete for.** The same drafts are worth less beside others, and who gets
  the rows has to be decided for all of them at once (§7).

**What it does not say:**

- **No grounded transcript has been replayed.** This repository's edits and quotes were written by people and agents, and
  for them a correct answer has to reproduce the unchanged text, so the copied part is what any correct model emits
  `[ASSUMPTION]`. The model's own texts have no edits and no tool calls, and mostly no prompts. What E-M2 asks for is a
  quality run that keeps its prompts, on code edits, quoting and tool calls. `replay_corpus --text` reads it as it is.
- **No step with lookup drafts has been timed.** The windows of up to 8 rows that main has timed hold MTP drafts. For 8 rows
  of lookup drafts the step model has 24.90 ms, the batch fit 26.31 and the line 28.05. The gains of §3 to §6 go by the
  dearest of them, and §4.6 has them at the others. §7 goes by the engine's table, which has 24.7. The MTP block's KV rows in
  such a step and MTP drafts on demand have not run on a device either.
- **The fitted stand-in is a fit** (§4.5), to two runs of one set of tasks. Beside a drafter that is less good at copies
  lookup gains more, up to what stands under "at most". Only a run on the device can tell: E-S2 of
  [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md).
- **One repository.** 95 of its 96 non-merge commits are co-authored by a coding model, over two days, in one
  style. Another code base may repeat less.
- **The chat turns are templated.** Their framing sentences and the edits they ask for are fixed forms, which
  flatters lookup on the template text. They show the shape of each kind of turn, not how often it occurs in a
  workload. The geometric means weigh every scenario alike for the same reason: they compare drafters, they do
  not predict a server. The batches of §7 mix the scenarios evenly, which no server's traffic does.
- **The tables of §7 have another vocabulary** than the checkpoint's (§7.1). It cuts copies and new text alike into more
  tokens, and moves the means over one stream by 0.1 % to 2 %.
- **One Spark.** TP = 2 changes every step time.

## 9. Reproduce

```text
run() { cargo run --release -p sparkplug-spec --features engine --example "$@"; }
TEK="--tekken path/to/tekken.json"; REPO="--rev b4a27b1 $TEK"
TEXTS="$TEK --text $RUN1 --text $RUN2 --text $PASS --prompts $PROMPTS --text math=$GSM8K --text $BENCH"

run replay_corpus -- $REPO                       # §3.1 to §3.3, §4.1, and K ≤ 3 and K ≤ 7 of §4.2 and §4.6
run replay_corpus -- $REPO --k 2                 # K ≤ 2 of §4.2 and §4.6
run replay_corpus -- $REPO --mtp 0.5205,0.4342   # §4.3
run replay_corpus -- $REPO --costs fit           # the price lists of §4.6: also `model`, with $TEXTS, and with --k 2
run replay_corpus -- $REPO --costs fit --go-by line   # §4.6, by which list the drafter does best: every pair, and $TEXTS
run replay_corpus -- --rev b4a27b1               # pieces and tiny of §4.4
run replay_corpus -- $TEXTS                      # §3.4 and §4.6; with --k 2 its first line
run census -- --utc-offset 1 --run $LOG1 $RUN1 --run $LOG2 $RUN2 $TEK   # §4.5
run tune_lookup -- $REPO                         # §5; with $TEXTS what it says of the model's own
run replay_shapes -- $REPO                       # §6; with $TEXTS its last row
run census                                       # the rule of §6, and what a census has to show
run replay_batch -- $REPO                        # §7.2 and §7.3, with $TEXTS the model's own; --live is the simple stand-in
run replay_rows -- $REPO                         # §7.5, with both stand-ins; with $TEXTS the model's own
run replay_prediction -- $REPO                   # §7.6
run replay_prediction -- $TEK --text $RUN1 --text $RUN2 --text math=$MATH1 --text math=$MATH2   # §7.6, the model's own
```

The model's own texts are output files of earlier runs on Spark A. They are not part of this repository:

| Name | File |
|---|---|
| `$RUN1`, `$RUN2` | `srb_control.json`, `real.json` |
| `$LOG1`, `$LOG2` | `control.log`, `server.log` |
| `$PASS`, `$PROMPTS` | `k2-c8.json`, the folder `prompts` |
| `$GSM8K` | `gsm8k.jsonl` |
| `$MATH1`, `$MATH2` | `gsm1024.jsonl`, `gsm2048.jsonl` |
| `$BENCH` | `bench.json` |

What the examples take:

- `--rev REV` (default `HEAD`) for this repository, or `--text [KIND=]PATH`, once per file, for what a model wrote. `KIND` is
  `code`, `prose`, `JSON` or `math` for answers whose file does not say. `--prompts DIR` has the prompts of a pass;
- `--tekken PATH`: a `tekken.json`, in place of `pieces` and `tiny`. For §7 that is `tekken_240911.json` of `mistral_common`,
  with a list of its 1,000 special tokens added, which the reader asks for, and for the other sections the checkpoint's own;
- `--threads N` (default 8);
- `--seed N` draws the simulated MTP drafter anew (all but `tune_lookup` and `census`).

`replay_batch`, `replay_rows` and `replay_prediction` run the engine's own planner, and need the feature `engine` for it. They
go by its table of step costs. Instead they take `--step-costs FILE`, a table that `tools/step_sim --json` wrote, or `--line`,
the line of ADR-003. Their programs are those of today, with 16 streams and 32 rows, so from four streams on they print other
figures than §7 has (§7.1).

`replay_corpus` also takes:

- `--k 1..7` (default 7): the longer of the two window limits; the other is 3, or `--k` where that is less;
- `--mtp A1,A2`: the acceptance of the simple stand-in's first draft, and of its second where the first is right;
- `--costs line|fit|model` (default `line`): what a step takes, and `--go-by line|fit|model`: what the hybrid drafter takes
  it to take, where that is something else;
- `--only SCENARIO`;
- `--conversations N`: sequences of each scenario that is drawn (default 64).

A run prints its tables as Markdown and the same ones every time. It reads the corpus with `git` from the current
repository. The tables here are from before this history was written once more for its publication. Since then 13 files
of the corpus have placeholders where a local path stood (4,909,450 B and 1,098,648 B instead of the sizes in §2.4), and
`json-records` quotes other commit names. With `pieces` and `tiny` no percentage moves by more than 0.4 points for it,
or 1.3 in `json-records` `[MEASURED-CPU-REPLAY]`.

On a machine that was doing other work `replay_corpus` took 8 s with `--tekken` and 20 s without,
`tune_lookup` 23 s, `replay_shapes` 14 s, and the three of §7 15 to 20 s with 6 threads. On the model's own texts they took
1 to 15 s `[MEASURED-CPU]`.

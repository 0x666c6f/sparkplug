# sparkplug — Lookup acceptance on real text

How often the drafts of the lookup drafter ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3) would be accepted on real text,
and what the hybrid drafter ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.4) would make of them beside the stock MTP
drafter. There are two sources of text:

- **this repository** at one revision: its sources and documents, the edits of its history, and code, JSON and
  answers over documents built from them, in 17 scenarios;
- **what the model itself wrote** in benches and quality runs: 452 texts, in 7 scenarios.

Examples of `crates/sparkplug-spec` replay both on the CPU, through the drafters themselves (§9). No model and no
device are involved. Two tags keep what was counted apart from what was modelled:

- **`[MEASURED-CPU-REPLAY]`**: what the text accepts of lookup drafts, counted token by token (§2.1).
- **`[ESTIMATE]`**: every rate in tok/s, and **everything that depends on the MTP drafter**, tokens per step included.
  A step costs what a line through the steps that main has timed has for it. The MTP drafter is a random one that is
  right as often as the real one, because only the model can run that (§2.2).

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

**The best K** by kind of text and number of streams, and what a drafter that finds the depth by itself gains over the
MTP drafter alone (§7.5) `[ESTIMATE]`:

| Kind of text | 1 stream | 4 streams | 8 streams |
|---|---:|---:|---:|
| Edits, renames and quotes | 7: +58 % | 3 or 4: +11 % | 2: +5 % |
| JSON | 5 or 6: +28 % to +30 % | 2: +5 % to +6 % | 1: +3 % to +4 % |
| Other code | 2 or 3: +1 % to +6 % | 1: 0 % | 1: 0 % |
| Prose | 2 or 3: −1 % to +2 % | 1: 0 % | 1: 0 % |
| Math | 2: +1 % | 1: 0 % | 1: 0 % |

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
  21.4 % with windows of 8 rows, which main's kernels take since f24d4d4. With its default of 3 rows it is 4.2 % and
  1.8 %, which is no GO `[ESTIMATE]`. It takes 0.2 µs of CPU per step, where E-M2 allows 50.
- **In a batch a row has to bring in more** (§7). With step programs as main builds them, windows picked for all streams
  together gain 3 % to 5 % at four streams and 2 % at eight, and at eight 3 rows are all they can use. If programs need
  not pad their windows to one depth it is 14 % to 18 % and 9 % to 11 %. Drafters that each act as if they were alone
  lose 36 % at eight `[ESTIMATE]`.
- **A request's prediction of its answer pays where the prompt does not have the text** (§7.6): a file, a task or a
  question that is answered again gains 56 % to 145 % at one stream and 17 % to 33 % at eight. Where the prompt has the
  text, a prediction changes nothing `[ESTIMATE]`.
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
take another 65,536 B. It starts afresh with each prompt. What was learned of acceptance carries over, but for
§7, where a drafter that changes streams forgets it.

| In the tables | What drafts |
|---|---|
| Every match | `LookupDrafter`: the whole chain of the longest match, as deep as the window, whenever the suffix has a match of two tokens or more. |
| Hybrid without MTP | `HybridDrafter` in a request that does not speculate with MTP: windows as deep as they pay against plain steps (68.2 tok/s). |
| Hybrid | `HybridDrafter` beside the simulated MTP drafter: lookup windows where they beat the MTP drafter's, windows of one or two MTP drafts elsewhere, and MTP drafts on demand behind a copy. |
| Gate | What the engine had before: `LookupDrafter::economic_over` the MTP drafter's rate, without MTP drafts on demand. The step after a lookup window has no drafts at hand: it emits one token in 14.66 ms. |
| MTP alone | Two MTP drafts in every step, as the engine runs without a host drafter. |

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

**The steps are the engine's.** On the same tokens with the same MTP drafts, `replay_hybrid` and `replay_mtp`
count the steps, drafts and acceptances that the engine reports on the reference backend (`hybrid_drafter.rs`,
HD-11).

**Time** is a line through the steps main has timed, 12.75 ms and 1.913 ms per row, with what the MTP block does in a
step included ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §2.6): 14.66 ms without drafts, 18.49 ms with 2, 20.40 ms with 3 and
28.05 ms with 7. Main has timed a lone stream's windows of 3 to 8 rows with MTP drafts, and none with lookup drafts. For
those the line is the dearest of three price lists (§4.6). MTP drafts made on demand add 0.85 ms each and 0.1 ms once
`[ASSUMPTION]`. The gate and "every match" take the MTP drafter at its mean, 2.054 tokens per step. The time of a batch
is in §7.1.

### 2.3 Tokenizers

| Name | What | Bytes per token here |
|---|---|---:|
| `tekken` | The checkpoint's own `tekken.json`: 262,144 tokens. Every table uses it unless it says otherwise. | 2.73 to 3.61 |
| `pieces` | The Tekken split pattern (`sparkplug_format::tekken::TEKKEN_PATTERN`), each distinct piece interned as one token. The coarsest tokenization a Tekken vocabulary could give, since no token crosses a piece. | 2.94 to 3.95 |
| `tiny` | The 512-token BPE of the tiny fixture (`sparkplug_format::fixture`), over the same pattern. Close to bytes. | 1.16 to 1.44 |

`pieces` and `tiny` need no file and run by default. Text is encoded as text: `[INST]` is not the control token
here.

### 2.4 Corpus and scenarios

**This repository**, revision `d2bea75009d2`, read with `git ls-tree`, `git show` and `git log`: 303 `.rs` files under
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

**What the model itself wrote.** The stock checkpoint, in files that benches and quality runs left in `/tmp` of Spark A
(their names are in §9): two runs of 30 tasks on the baseline at T = 0, a bench of the baseline at T = 0 and 0.6, answers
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
28.4 MB. K ≤ 7 is `for_k(7)`: five more, 142 MB. Neither needs a new kernel: since f24d4d4 the device's compute all 8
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
- **sparkplug's own MTP drafter is about as good.** In main's sweep at 617613d ([M2_NOTES.md](M2_NOTES.md) §10, T = 0) 65.8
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
| 3 rows (K ≤ 2, main's default) | +4.2 % | +27.5 % | +1.8 % | +17.4 % | **no GO** |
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
drafter's default, even if steps with lookup drafts turn out cheaper.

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
  lookup drafts, and takes the word of the surer one where they say the same. It runs on any backend: the
  engine's seam tells the drafter the MTP drafts.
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

Concurrent streams, each with a request of its own and all of them in every step (`replay_batch`). A stream whose
request ends takes the next one at once. Steps are counted while every stream is busy; prefill is left out. The
requests are those of this repository (§2.4), one of every scenario in turn, cut at 384 emitted tokens: 408 of them, or
160 to 162 of one kind of text. A drafter starts over with every request, as the pool gives it out
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.6).

| In the tables | Who picks the windows |
|---|---|
| MTP, K = 2 and K = 1 | Every stream verifies the MTP drafts at hand, two or one, and as many are made for the next step. Main's loop makes two for up to three streams and one for more (`4546809`). |
| Uncoordinated | Every stream's hybrid drafter fills its window as it does when it is alone, up to 7 drafts. A program pads its windows to the deepest, and makes two MTP drafts for each of its streams. |
| Row rule | Programs take the streams in turn, and each is as deep as its rows pay for ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.7). One number per program, and no search. |
| Uniform | The coordinator's search, which also picks who shares a program. Windows of a program are all as deep, as main builds them. |
| Ragged | The same search, with programs that hold the rows their windows ask for and no padding. No kernel does this today. |

Programs hold up to 8 entries and 24 rows, and windows up to 8 rows: the bounds of the device's kernels, where the
engine's default is windows of 3 rows (§7.4). A step's time is that of one of two fits to the steps main has timed
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §2.6) `[ESTIMATE]`:

- **The batch fit** has every part of a step apart: 11.4 ms for a pass over the weights, 1.74 ms for a row, 2.1 ms for a
  program of more than one stream, 0.14 ms for an entry, and 0.85 to 1.62 ms for each MTP draft. It is within 3.4 % of
  every step with drafts that main has timed, for 1 to 8 streams. This is the one to go by.
- **The line** of §2.2 has them all in 12.75 ms and 1.913 ms per row. It is within 3 % at 1, 4 and 8 streams, and up to 9 %
  low at 2, 3, 5 and 6. It shows what hangs on the choice.

### 7.2 All kinds of text

Tokens per second of all streams together, with the difference from the better of the two MTP columns. On the batch
fit `[ESTIMATE]`:

| Streams | MTP, K = 2 | MTP, K = 1 | Uncoordinated | Row rule | Uniform | Ragged |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 124.6 | 111.4 | 151.9 | 153.8 (+23.4 %) | 154.2 (+23.7 %) | 154.2 (+23.7 %) |
| 2 | 175.3 | 162.7 | 188.0 | 194.5 (+10.9 %) | 195.2 (+11.3 %) | 209.5 (+19.5 %) |
| 4 | 245.5 | 242.0 | 201.9 | 253.3 (+3.2 %) | 257.9 (+5.0 %) | 289.4 (+17.9 %) |
| 8 | 308.4 | 321.0 | 205.5 | 325.3 (+1.4 %) | 327.0 (+1.9 %) | 356.0 (+10.9 %) |
| 16 | 308.7 | 321.1 | 204.4 | 326.3 (+1.6 %) | 338.2 (+5.3 %) | 355.7 (+10.8 %) |

On the line `[ESTIMATE]`:

| Streams | MTP, K = 2 | MTP, K = 1 | Uncoordinated | Row rule | Uniform | Ragged |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 124.4 | 106.7 | 150.1 | 151.1 (+21.5 %) | 151.2 (+21.5 %) | 151.2 (+21.5 %) |
| 2 | 189.7 | 173.3 | 195.6 | 204.5 (+7.8 %) | 206.5 (+8.8 %) | 218.6 (+15.2 %) |
| 4 | 257.3 | 252.1 | 202.4 | 258.7 (+0.5 %) | 265.1 (+3.0 %) | 292.3 (+13.6 %) |
| 8 | 313.3 | 326.2 | 208.9 | 329.6 (+1.0 %) | 331.2 (+1.5 %) | 354.0 (+8.5 %) |
| 16 | 313.7 | 326.3 | 206.5 | 330.3 (+1.2 %) | 339.3 (+4.0 %) | 353.4 (+8.3 %) |

What the coordinator's steps run, on the batch fit `[ESTIMATE]`:

| Streams | Packing | Step, ms | With MTP alone | Tokens per stream | With MTP alone | Programs | Rows per stream | Windows of lookup drafts | Accepted | MTP drafts accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | uniform | 20.1 | 18.4 | 3.11 | 2.30 | 1.00 | 4.15 | 39 % | 78 % | 47 % |
| 1 | ragged | 20.1 | 18.4 | 3.11 | 2.30 | 1.00 | 4.15 | 39 % | 78 % | 47 % |
| 2 | uniform | 28.0 | 26.2 | 2.74 | 2.30 | 1.07 | 3.55 | 44 % | 78 % | 52 % |
| 2 | ragged | 27.7 | 26.2 | 2.90 | 2.30 | 1.00 | 3.63 | 40 % | 82 % | 52 % |
| 4 | uniform | 33.3 | 37.4 | 2.14 | 2.30 | 1.00 | 2.58 | 54 % | 84 % | 59 % |
| 4 | ragged | 37.0 | 37.4 | 2.68 | 2.30 | 1.00 | 3.12 | 42 % | 87 % | 59 % |
| 8 | uniform | 45.8 | 44.1 | 1.87 | 1.77 | 1.00 | 2.12 | 58 % | 91 % | 59 % |
| 8 | ragged | 53.8 | 44.1 | 2.39 | 1.77 | 1.00 | 2.70 | 42 % | 91 % | 58 % |
| 16 | uniform | 99.6 | 88.1 | 2.10 | 1.77 | 2.00 | 2.41 | 55 % | 88 % | 59 % |
| 16 | ragged | 106.5 | 88.1 | 2.37 | 1.77 | 2.00 | 2.66 | 42 % | 92 % | 58 % |

- **Alone, a stream gains most**, 22 % to 24 %: its drafts share a pass over the weights that a batch shares already.
- **Uncoordinated drafters lose to MTP drafts from four streams on**, by 18 % to 21 % at four and by 36 % at eight. A
  program pads its windows to the deepest, so a stream with 7 drafts leaves its program room for two others.
- **The row rule does without a search.** At one and two streams it has nearly all of the gain. At four and eight it has 3.2
  of 5.0 points and 1.4 of 1.9 on the batch fit, and 0.5 of 3.0 and 1.0 of 1.5 on the line. At 16, where there are two
  programs, it matters who shares one, and the search is 2.8 to 3.7 points ahead.
- **Eight streams can have 9 % to 11 % if padding goes**, and four 14 % to 18 %. That takes kernels that look up the entry
  of a row in a table ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.6).
- **Streams beyond a program take another one**: 16 streams need two passes over the weights and make hardly more than 8.
- **Where text is copied, two MTP drafts hold out longer.** At four streams they are 1.4 % ahead of one on this mix, where
  main's rule goes over to one. At eight, one is 4.1 % ahead.

Beside the simple stand-in the uniform programs gain 42 %, 26 %, 15 %, 9 % and 13 % at 1, 2, 4, 8 and 16 streams on the
batch fit, and 39 %, 24 %, 13 %, 9 % and 12 % on the line. Its MTP columns are close to what main measured: 219 and 226
tok/s at 4 streams with two drafts and one, 275 and 299 at 8, against 219 and 227, 272 and 300 (`4546809`, on other
prompts). Other draws move a difference by 0.2 points (1σ) or less over all text, and by 0.3 or less for any kind of it.

### 7.3 By kind of text

Eight streams, all of one kind, against the better of the two MTP columns `[ESTIMATE]`:

| Kind of text | Batch fit: MTP | Row rule | Uniform | Ragged | Line: MTP | Row rule | Uniform | Ragged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code | 328.2 | 334.3 (+1.9 %) | 337.8 (+2.9 %) | 377.8 (+15.1 %) | 333.5 | 337.0 (+1.0 %) | 340.8 (+2.2 %) | 374.5 (+12.3 %) |
| JSON | 324.3 | 333.7 (+2.9 %) | 334.1 (+3.0 %) | 353.3 (+9.0 %) | 329.5 | 336.0 (+2.0 %) | 336.1 (+2.0 %) | 349.7 (+6.1 %) |
| RAG | 305.9 | 305.7 (−0.1 %) | 305.7 (−0.1 %) | 313.3 (+2.4 %) | 310.9 | 310.6 (−0.1 %) | 310.7 (−0.1 %) | 315.4 (+1.5 %) |
| Prose | 298.8 | 298.7 (0.0 %) | 298.7 (0.0 %) | 299.5 (+0.2 %) | 303.6 | 303.5 (0.0 %) | 303.6 (0.0 %) | 303.4 (−0.1 %) |
| Prose, edited | 345.0 | 364.2 (+5.6 %) | 366.7 (+6.3 %) | 403.4 (+16.9 %) | 350.5 | 362.2 (+3.4 %) | 365.5 (+4.3 %) | 398.8 (+13.8 %) |

### 7.4 What the backend's bounds are worth

**The rows of a window**, in uniform programs: tokens per second, with the difference from the better of the two
MTP columns of §7.2 `[ESTIMATE]`. The engine's default is 3 rows. Longer windows take a longer state ring, and the MTP
drafter keeps a bound of its own there ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1).

| Streams | Batch fit: windows of 3 rows | 4 rows | 8 rows | Line: windows of 3 rows | 4 rows | 8 rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 130.3 (+4.6 %) | 139.6 (+12.0 %) | 154.2 (+23.7 %) | 127.8 (+2.7 %) | 137.0 (+10.1 %) | 151.2 (+21.5 %) |
| 2 | 180.2 (+2.8 %) | 187.1 (+6.7 %) | 195.2 (+11.3 %) | 193.3 (+1.9 %) | 198.9 (+4.8 %) | 206.5 (+8.8 %) |
| 4 | 254.0 (+3.5 %) | 257.0 (+4.7 %) | 257.9 (+5.0 %) | 262.2 (+1.9 %) | 264.0 (+2.6 %) | 265.1 (+3.0 %) |
| 8 | 326.9 (+1.8 %) | 326.8 (+1.8 %) | 327.0 (+1.9 %) | 331.1 (+1.5 %) | 331.1 (+1.5 %) | 331.2 (+1.5 %) |
| 16 | 339.3 (+5.7 %) | 338.8 (+5.5 %) | 338.2 (+5.3 %) | 340.3 (+4.3 %) | 339.9 (+4.2 %) | 339.3 (+4.0 %) |

- **From eight streams on, 3 rows are enough**: a program has three for each of its entries anyway. So all of the
  gain is there with main's default state ring.
- **At four streams** windows of 3 rows lose 1.1 % to 1.5 % against windows of 8, and windows of 4 rows 0.3 % to 0.4 %.
- **Alone, a stream uses the room.** With windows of 3 rows it loses 15.5 %, with windows of 4 rows 9.4 % to 9.5 %.

**The bounds of a program**, with windows of up to 8 rows `[ESTIMATE]`. Main has 8 entries and 24 rows.

| Streams | Packing | Batch fit: as above | Any number of rows | 16 entries | Line: as above | Any number of rows | 16 entries |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | uniform | 257.9 | 258.2 | 257.9 | 265.1 | 265.1 | 265.1 |
| 4 | ragged | 289.4 | 289.4 | 289.4 | 292.3 | 292.3 | 292.3 |
| 8 | uniform | 327.0 | 327.0 | 327.0 | 331.2 | 331.2 | 331.2 |
| 8 | ragged | 356.0 | 356.2 | 356.0 | 354.0 | 354.0 | 354.0 |
| 16 | uniform | 338.2 | 338.2 | 365.1 | 339.3 | 339.3 | 373.2 |
| 16 | ragged | 355.7 | 356.0 | 397.2 | 353.4 | 353.4 | 403.3 |

- **More than 24 rows are worth nothing**, since they take another pass over the weights.
- **Ragged programs** would add 12 % and 10 % to uniform ones at four streams (batch fit, line), and 9 % and 7 % at eight.
  With windows of 4 rows it would be 7 % to 8 % at four, and 5 % to 7 % at eight.
- **16 entries** would add 8 % to 14 % at 16 streams.

### 7.5 The best K by kind of text

How deep windows should be depends on what the text copies, and on how many streams share a step. Here all streams write
the same kind of text (`replay_rows`). A bound K lets every window hold as many drafts as there are for it, up to K: a
copy's where the text copies, the MTP drafter's elsewhere. The **row rule** sets no bound. It gives every program the
depth its rows pay for: a row runs only if its draft, on average over the streams of the program, is accepted more often
than the row costs ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.7).

- **Edits and copies** are `edit-rs`, `edit-md`, `blocks-rs`, `blocks-md`, `chat-rename`, `chat-follow-up` and
  `chat-quote`. **Code** is `file-rs`, `file-rs-dir` and `code-tests`. **JSON** is the three `json` scenarios. **Prose** is
  `prose-md`, `file-md`, `doc-summary` and `commit-message`. The model's own texts are grouped as in §2.4.
- **Best K** is the bound that makes the most tok/s, on the batch fit and, behind a stroke where it differs, on the line.
- **Mean K** is what the row rule runs on average, and **tok/s** what it makes, all streams together, with the gain over
  the MTP drafter alone at its best depth. Both are on the batch fit.

| Kind of text | Text | 1 stream: best K | Mean K | tok/s | 4 streams: best K | Mean K | tok/s | 8 streams: best K | Mean K | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Code | repository | 3 | 2.7 | 121.9 (+6.3 %) | 1 | 1.3 | 232.2 (+0.1 %) | 1 | 1.0 | 307.3 (−0.2 %) |
| Edits and copies | repository | 7 | 4.7 | 218.6 (+57.8 %) | 4 / 3 | 4.1 | 302.3 (+10.7 %) | 2 | 1.9 | 360.5 (+5.2 %) |
| JSON | repository | 6 / 5 | 4.2 | 162.7 (+27.7 %) | 2 | 2.6 | 266.1 (+6.0 %) | 1 | 1.5 | 333.7 (+2.9 %) |
| Prose | repository | 2 | 2.2 | 107.7 (−1.0 %) | 1 | 1.0 | 224.8 (−0.3 %) | 1 | 1.0 | 298.1 (−0.3 %) |
| Code | model's own | 3 / 2 | 2.3 | 112.9 (+1.3 %) | 1 | 1.0 | 228.8 (−0.1 %) | 1 | 1.0 | 303.4 (−0.1 %) |
| JSON | model's own | 5 | 4.0 | 165.9 (+29.8 %) | 2 | 2.7 | 263.9 (+5.4 %) | 1 | 1.5 | 334.9 (+3.7 %) |
| Prose | model's own | 3 / 2 | 2.3 | 114.7 (+2.1 %) | 1 | 1.1 | 230.3 (+0.2 %) | 1 | 1.0 | 305.5 (+0.2 %) |
| Math | model's own | 2 | 2.4 | 114.3 (+1.2 %) | 1 | 1.1 | 230.0 (−0.2 %) | 1 | 1.0 | 305.1 (−0.2 %) |

What every bound makes, the best in bold. "Search" is the coordinator, which also picks who shares a program:

| Kind of text | Text | Streams | No drafts | MTP alone | K ≤ 1 | K ≤ 2 | K ≤ 3 | K ≤ 4 | K ≤ 5 | K ≤ 6 | K ≤ 7 | Row rule | Search |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Code | repository | 1 | 75.3 | 114.7 (K = 2) | 106.7 | 114.9 | **117.4** | 116.9 | 116.0 | 113.3 | 111.2 | 121.9 | 122.4 |
| Code | repository | 4 | 190.4 | 232.0 (K = 1) | **231.7** | 226.3 | 206.7 | 187.3 | 171.1 | 141.7 | 134.0 | 232.2 | 233.2 |
| Code | repository | 8 | 280.4 | 307.8 (K = 1) | **307.4** | 284.3 | 207.2 | 187.9 | 172.2 | 147.8 | 138.7 | 307.3 | 307.4 |
| Edits and copies | repository | 1 | 75.3 | 138.6 (K = 2) | 120.3 | 146.9 | 168.5 | 183.7 | 194.7 | 203.0 | **209.3** | 218.6 | 218.7 |
| Edits and copies | repository | 4 | 190.4 | 273.0 (K = 2) | 261.3 | 289.5 | 299.6 | **299.6** | 295.1 | 248.3 | 247.6 | 302.3 | 312.5 |
| Edits and copies | repository | 8 | 280.4 | 342.8 (K = 2) | 346.5 | **363.5** | 300.4 | 299.8 | 296.0 | 264.1 | 261.4 | 360.5 | 362.9 |
| JSON | repository | 1 | 75.3 | 127.4 (K = 2) | 114.2 | 132.2 | 143.8 | 151.6 | 155.2 | **155.5** | 154.4 | 162.7 | 164.5 |
| JSON | repository | 4 | 190.4 | 250.9 (K = 2) | 247.9 | **260.4** | 254.9 | 246.7 | 235.0 | 194.1 | 187.1 | 266.1 | 268.8 |
| JSON | repository | 8 | 280.4 | 324.3 (K = 1) | **328.8** | 327.0 | 257.2 | 247.3 | 235.3 | 204.4 | 195.7 | 333.7 | 334.1 |
| Prose | repository | 1 | 75.3 | 108.8 (K = 2) | 103.5 | **107.7** | 106.9 | 105.2 | 103.1 | 101.3 | 99.3 | 107.7 | 107.8 |
| Prose | repository | 4 | 190.4 | 225.5 (K = 1) | **224.8** | 212.2 | 195.1 | 177.3 | 161.2 | 142.3 | 133.9 | 224.8 | 224.8 |
| Prose | repository | 8 | 280.4 | 299.0 (K = 1) | **298.1** | 266.4 | 201.8 | 183.2 | 166.5 | 149.0 | 138.8 | 298.1 | 298.1 |
| Code | model's own | 1 | 75.3 | 111.5 (K = 2) | 105.3 | 110.9 | **110.9** | 109.6 | 107.8 | 105.8 | 103.7 | 112.9 | 112.8 |
| Code | model's own | 4 | 190.4 | 229.0 (K = 1) | **228.8** | 218.7 | 198.8 | 180.2 | 164.0 | 140.0 | 132.5 | 228.8 | 228.9 |
| Code | model's own | 8 | 280.4 | 303.6 (K = 1) | **303.4** | 274.5 | 202.4 | 183.8 | 166.8 | 147.8 | 138.6 | 303.4 | 303.4 |
| JSON | model's own | 1 | 75.3 | 127.8 (K = 2) | 114.8 | 132.1 | 144.6 | 151.2 | **155.6** | 155.3 | 153.3 | 165.9 | 167.7 |
| JSON | model's own | 4 | 190.4 | 250.3 (K = 2) | 248.8 | **258.6** | 254.2 | 244.3 | 234.0 | 191.1 | 182.0 | 263.9 | 270.7 |
| JSON | model's own | 8 | 280.4 | 323.0 (K = 1) | **329.9** | 325.4 | 257.0 | 244.9 | 235.7 | 201.1 | 190.8 | 334.9 | 334.9 |
| Prose | model's own | 1 | 75.3 | 112.3 (K = 2) | 106.1 | 112.1 | **112.3** | 110.9 | 108.9 | 106.6 | 104.3 | 114.7 | 114.8 |
| Prose | model's own | 4 | 190.4 | 229.9 (K = 1) | **230.4** | 221.1 | 199.8 | 180.0 | 163.2 | 137.8 | 130.0 | 230.3 | 230.6 |
| Prose | model's own | 8 | 280.4 | 304.8 (K = 1) | **305.5** | 277.7 | 201.7 | 182.1 | 164.6 | 144.5 | 135.1 | 305.5 | 305.5 |
| Math | model's own | 1 | 75.3 | 113.0 (K = 2) | 105.9 | **112.1** | 111.8 | 110.0 | 107.4 | 104.7 | 101.9 | 114.3 | 114.2 |
| Math | model's own | 4 | 190.4 | 230.4 (K = 1) | **230.1** | 221.2 | 198.2 | 177.2 | 159.5 | 132.5 | 124.3 | 230.0 | 230.3 |
| Math | model's own | 8 | 280.4 | 305.6 (K = 1) | **305.1** | 277.7 | 199.5 | 178.1 | 160.2 | 138.7 | 129.0 | 305.1 | 305.1 |

- **A lone stream should go as deep as its copy.** Edits are best at 7 drafts, the most a window holds, and JSON at 5 or 6.
  Text that copies little is best at 2 or 3, and 5 % to 9 % slower at 7.
- **Four streams want half of that, eight a quarter**: edits 3 or 4 and 2, JSON 2 and 1, all else 1.
- **Past the rows of a program it falls off.** 24 rows hold 8 windows of 3 or 4 of 6. One draft more takes a second pass over
  the weights: from 363.5 to 300.4 tok/s for eight streams of edits.
- **The row rule needs no table like this one.** It is ahead of the best fixed bound by up to 7 % and never more than 0.8 %
  behind it, because it changes the depth from step to step. The search beats it by 3.4 % on edits and 2.6 % on the model's
  JSON at four streams, and by 1.1 % or less elsewhere.
- **This repository's prose loses 1 % at one stream**, for the reason in §4.1, and because a drafter here starts over with
  every request and has to learn first that the text does not copy.
- **Beside the simple stand-in** the best K is the same or one more, and the gains are the most there can be: 99 %, 35 % and
  21 % on this repository's edits, 47 %, 18 % and 11 % on its JSON.
- **Draws.** Over three sets a rate moves by 0.8 % at most on this repository and 1.7 % on the model's texts, and the best K
  only between neighbours that are as good.

### 7.6 Predictions

A client that asks for an edit, or asks the same thing again, often knows most of the answer already and can send it
along: OpenAI's Predicted Outputs. The lookup drafter then drafts from that text from the first token on
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3.6). Eight kinds of request (`replay_prediction`), those of the repository cut at 1,024
emitted tokens `[MEASURED-CPU-REPLAY]`:

| Request | What the client predicts | In the prompt too | Requests | Tokens emitted | Copied from the prediction | From another request's | Tokens predicted | Accepted |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `edit-rs` | the `.rs` file before the edit | yes | 293 | 284,246 | 91.0 % | 3.4 % | 1,232,215 | 21.0 % |
| `edit-md` | the `.md` file before the edit | yes | 69 | 70,402 | 93.0 % | 13.9 % | 726,250 | 9.0 % |
| `chat-rename` | the lines before the renaming | yes | 64 | 50,971 | 95.1 % | 1.4 % | 56,492 | 85.8 % |
| `chat-follow-up` | the lines of the first turn | yes | 64 | 50,538 | 96.3 % | 1.3 % | 59,085 | 82.4 % |
| `again-rs` | the last version of a `.rs` file that is generated again | no | 293 | 284,246 | 91.0 % | 3.4 % | 1,232,215 | 21.0 % |
| `again-md` | the same of a `.md` file | no | 69 | 70,402 | 93.0 % | 13.9 % | 726,250 | 9.0 % |
| `again-task` | what an earlier run answered to the task | no | 48 | 13,299 | 86.8 % | 3.6 % | 12,962 | 89.1 % |
| `again-math` | what an earlier run answered to the question | no | 290 | 18,451 | 80.3 % | 4.3 % | 18,745 | 79.1 % |

What it is worth: tokens per second of all streams together, on the batch fit, with the difference from the hybrid drafter
without a prediction `[ESTIMATE]`:

| Request | Streams | MTP alone | No prediction | The prediction | Another request's | The answer itself | Drafts per window |
|---|---:|---:|---:|---:|---:|---:|---:|
| `edit-rs` | 1 | 144.1 | 255.5 | 256.5 (+0.4 %) | −0.7 % | +18.9 % | 5.67 |
| `edit-rs` | 4 | 284.2 | 356.4 | 356.6 (0.0 %) | −0.4 % | +17.7 % | 3.98 |
| `edit-rs` | 8 | 357.0 | 387.8 | 388.3 (+0.1 %) | −0.1 % | +8.4 % | 2.84 |
| `edit-md` | 1 | 144.7 | 261.5 | 262.2 (+0.3 %) | +0.2 % | +16.2 % | 5.77 |
| `edit-md` | 4 | 285.4 | 362.1 | 361.1 (−0.3 %) | +0.2 % | +16.1 % | 4.03 |
| `edit-md` | 8 | 359.7 | 393.1 | 393.6 (+0.1 %) | +0.3 % | +6.9 % | 3.08 |
| `chat-rename` | 1 | 146.3 | 275.2 | 274.7 (−0.2 %) | 0.0 % | +10.3 % | 6.34 |
| `chat-rename` | 4 | 288.6 | 385.5 | 384.6 (−0.2 %) | −0.1 % | +8.8 % | 4.70 |
| `chat-rename` | 8 | 362.4 | 400.6 | 400.3 (−0.1 %) | 0.0 % | +4.8 % | 2.46 |
| `chat-follow-up` | 1 | 147.6 | 282.9 | 282.5 (−0.1 %) | 0.0 % | +7.3 % | 6.40 |
| `chat-follow-up` | 4 | 291.1 | 392.2 | 391.3 (−0.2 %) | +0.1 % | +6.9 % | 4.66 |
| `chat-follow-up` | 8 | 365.3 | 404.9 | 404.4 (−0.1 %) | +0.1 % | +3.7 % | 3.08 |
| `again-rs` | 1 | 109.8 | 111.2 | 256.9 (+131.1 %) | −0.3 % | +173.3 % | 5.67 |
| `again-rs` | 4 | 227.0 | 227.2 | 357.2 (+57.2 %) | −0.2 % | +84.6 % | 3.98 |
| `again-rs` | 8 | 301.1 | 301.3 | 389.2 (+29.1 %) | −0.2 % | +39.5 % | 2.81 |
| `again-md` | 1 | 108.0 | 107.6 | 263.3 (+144.7 %) | +5.9 % | +182.4 % | 5.78 |
| `again-md` | 4 | 225.1 | 224.6 | 363.6 (+61.9 %) | +1.8 % | +87.1 % | 4.01 |
| `again-md` | 8 | 298.6 | 297.8 | 394.6 (+32.5 %) | +1.8 % | +41.2 % | 3.12 |
| `again-task` | 1 | 123.4 | 156.8 | 244.2 (+55.7 %) | −0.5 % | +92.8 % | 5.54 |
| `again-task` | 4 | 243.7 | 262.9 | 352.2 (+34.0 %) | 0.0 % | +58.5 % | 4.22 |
| `again-task` | 8 | 320.8 | 328.8 | 384.9 (+17.1 %) | +0.3 % | +26.9 % | 2.13 |
| `again-math` | 1 | 107.0 | 105.2 | 192.9 (+83.4 %) | −1.9 % | +181.7 % | 4.28 |
| `again-math` | 4 | 223.2 | 222.4 | 294.8 (+32.6 %) | +0.1 % | +82.3 % | 2.66 |
| `again-math` | 8 | 295.9 | 294.9 | 350.8 (+18.9 %) | +0.1 % | +38.4 % | 1.60 |

- **Where the prompt has the text, a prediction changes nothing**: −0.3 % to +0.4 %. Lookup finds the text there.
- **Where only the client has it, it is worth more than anything else in this document**: 131 % and 145 % for a file that is
  generated again, 56 % for a task and 83 % for a question of GSM8K at one stream; 33 % to 62 % at four, 17 % to 33 % at
  eight. On the line it is 53 % to 132 %, 27 % to 52 % and 14 % to 29 %.
- **A prediction that is wrong costs little.** That of another request changes the rate by −1.9 % to +5.9 %. The gain comes
  from documents that share text with one another.
- **The share accepted** is what a client would be told ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3.6 has how it is counted). Of a
  whole-file edit that is cut at 1,024 tokens most of the prediction is never reached.
- **It is taken as what comes next, not as text that came before.** In front of the prompt, like any other text, it would
  make 173.3 tok/s on the questions of GSM8K instead of 181.5, and within 1 % of the same on the others (one stream, on the
  line).
- **The tasks and the questions are the model's own.** 14 tasks and 290 questions were answered in two runs. The second
  answer is replayed, and the first one is its prediction, alike or not.

## 8. What this says, and what it does not

**What it says to the experiments of [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md):**

| Experiment | GO, and NO-GO | What there is | Verdict |
|---|---|---|---|
| E-M2, lookup drafts on grounded work | ≥ +10 % at ≤ 50 µs of CPU per step; < +3 % | §4.6: +4.2 % and +1.8 % with windows of 3 rows, +17.0 % and +10.3 % with 4, +42.8 % and +21.4 % with 8; 0.2 µs per step | **GO for one stream with windows of 4 rows or more**, not with main's default of 3 |
| E-S2, lookup drafts on the device | ≥ +10 % on grounded work and ≥ −1 % on the bench prompt | §4.6: −0.4 %, +0.8 % and +1.3 % on text behind that prompt with windows of 3, 4 and 8 rows, over six sets of draws | to be run, with windows of 4 rows or more |
| E-S1, more MTP drafts | K = 3 where it is faster; otherwise K = 2 stays | main has run it with a stream alone: 114.8 tok/s with three drafts and 111.8 with four, against 116.6 with two `[MEASURED]` (f24d4d4) | **K = 2 stays** |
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
  of lookup drafts the step model has 24.90 ms, the batch fit 26.31 and the line 28.05. The gains here go by the dearest of
  them, and §4.6 has them at the others. The MTP block's KV rows in such a step and MTP drafts on demand have not run on
  a device either.
- **The fitted stand-in is a fit** (§4.5), to two runs of one set of tasks. Beside a drafter that is less good at copies
  lookup gains more, up to what stands under "at most". Only a run on the device can tell: E-S2 of
  [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md).
- **One repository.** 95 of its 96 non-merge commits are co-authored by a coding model, over two days, in one
  style. Another code base may repeat less.
- **The chat turns are templated.** Their framing sentences and the edits they ask for are fixed forms, which
  flatters lookup on the template text. They show the shape of each kind of turn, not how often it occurs in a
  workload. The geometric means weigh every scenario alike for the same reason: they compare drafters, they do
  not predict a server. The batches of §7 mix the scenarios evenly, which no server's traffic does.
- **One Spark.** TP = 2 changes every step time.

## 9. Reproduce

```text
run() { cargo run --release -p sparkplug-spec --example "$@"; }
TEK="--tekken path/to/tekken.json"; REPO="--rev d2bea75 $TEK"
TEXTS="$TEK --text $RUN1 --text $RUN2 --text $PASS --prompts $PROMPTS --text math=$GSM8K --text $BENCH"

run replay_corpus -- $REPO                       # §3.1 to §3.3, §4.1, and K ≤ 3 and K ≤ 7 of §4.2 and §4.6
run replay_corpus -- $REPO --k 2                 # K ≤ 2 of §4.2 and §4.6
run replay_corpus -- $REPO --mtp 0.5205,0.4342   # §4.3
run replay_corpus -- $REPO --costs fit           # the price lists of §4.6: also `model`, with $TEXTS, and with --k 2
run replay_corpus -- $REPO --costs fit --go-by line   # §4.6, by which list the drafter does best: every pair, and $TEXTS
run replay_corpus -- --rev d2bea75               # pieces and tiny of §4.4
run replay_corpus -- $TEXTS                      # §3.4 and §4.6; with --k 2 its first line
run census -- --utc-offset 1 --run $LOG1 $RUN1 --run $LOG2 $RUN2 $TEK   # §4.5
run tune_lookup -- $REPO                         # §5; with $TEXTS what it says of the model's own
run replay_shapes -- $REPO                       # §6; with $TEXTS its last row
run census                                       # the rule of §6, and what a census has to show
run replay_batch -- $REPO --fitted               # §7.2 to §7.4; without --fitted the simple stand-in
run replay_rows -- $REPO                         # §7.5; with $TEXTS the model's own
run replay_prediction -- $REPO                   # §7.6
run replay_prediction -- $TEK --text $RUN1 --text $RUN2 --text math=$MATH1 --text math=$MATH2   # §7.6, the model's own
```

The model's own texts are files in `/tmp` of Spark A, not in this repository, and may be gone:

| Name | File |
|---|---|
| `$RUN1`, `$RUN2` | `/tmp/w25-stack-r4-r2a-r1/quality/srb_control.json`, `/tmp/fable-trio-bench/r0/quality/real.json` |
| `$LOG1`, `$LOG2` | `/tmp/w25-stack-r4-r2a-r1/logs/control.log`, `/tmp/fable-trio-bench/r0/server.log` |
| `$PASS`, `$PROMPTS` | `/tmp/sp-gpu2/ab/k2-c8.json`, `/tmp/sp-gpu2/prompts` |
| `$GSM8K` | `/tmp/sp-gpu/quality/gsm8k.jsonl` |
| `$MATH1`, `$MATH2` | `/tmp/fable-trio-bench/r0/quality/gsm1024.jsonl`, `/tmp/fable-trio-bench/r0/quality/gsm2048.jsonl` |
| `$BENCH` | `/tmp/mtp-sample-tpos/results/control/bench.json` |

What the examples take:

- `--rev REV` (default `HEAD`) for this repository, or `--text [KIND=]PATH`, once per file, for what a model wrote. `KIND` is
  `code`, `prose`, `JSON` or `math` for answers whose file does not say. `--prompts DIR` has the prompts of a pass;
- `--tekken PATH`: a `tekken.json`, in place of `pieces` and `tiny`;
- `--threads N` (default 8);
- `--seed N` draws the simulated MTP drafter anew (all but `tune_lookup` and `census`).

`replay_corpus` also takes:

- `--k 1..7` (default 7): the longer of the two window limits; the other is 3, or `--k` where that is less;
- `--mtp A1,A2`: the acceptance of the simple stand-in's first draft, and of its second where the first is right;
- `--costs line|fit|model` (default `line`): what a step takes, and `--go-by line|fit|model`: what the hybrid drafter takes
  it to take, where that is something else;
- `--only SCENARIO`;
- `--conversations N`: sequences of each scenario that is drawn (default 64).

A run prints its tables as Markdown and the same ones every time. It reads the corpus with `git` from the current
repository. On a machine that was doing other work `replay_corpus` took 8 s with `--tekken` and 20 s without,
`tune_lookup` 23 s, `replay_shapes` 14 s and the other three 8 to 11 s. On the model's own texts they took 1 to 10 s
`[MEASURED-CPU]`.

# sparkplug — Lookup acceptance on this repository's text

How often the drafts of the lookup drafter ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3) would be accepted on real
text, and what the hybrid drafter ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.4) would make of them beside the stock
MTP drafter. The text is this repository's: its sources and documents, the edits of its history, and code, JSON
and answers over documents built from them. `crates/sparkplug-spec/examples/replay_corpus.rs` replays it on the
CPU through the drafters the engine runs. No model and no device are involved.

Two tags keep what was counted apart from what was modelled:

- **`[MEASURED-CPU-REPLAY]`**: what the text accepts of lookup drafts, counted at revision `d2bea75009d2`,
  teacher-forced (§2.1).
- **`[ESTIMATE]`**: every time and every rate in tok/s, which come from the step model of
  [V2_SPEC_TREE.md](V2_SPEC_TREE.md) §2, and **everything that depends on the MTP drafter**, tokens per step
  included. Only the model can run that drafter: a random one with its published acceptance stands in for it
  (§2.2).

## 1. Summary

The checkpoint's own vocabulary, 17 scenarios, five kinds of text; each cell is the lowest and the highest of
its scenarios. "Every match" drafts whenever the text repeats itself. "Hybrid" is the hybrid drafter beside the
simulated MTP drafter, which alone makes 2.054 tokens per step and 106.4 tok/s. K counts the drafts of a window
of lookup drafts. Tokens per step count the accepted drafts and the token the trunk adds. K ≤ 3 is what the
device's kernels compute exactly today and what a batch of two leaves a slot; K ≤ 7 is what the control block
holds.

| Kind of text | Scenarios | Every match, K ≤ 3: tokens per step `[MEASURED-CPU-REPLAY]` | K ≤ 7 | Hybrid, K ≤ 3: tokens per step `[ESTIMATE]` | K ≤ 7 | Hybrid, K ≤ 3: tok/s `[ESTIMATE]` | K ≤ 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 7 | 1.43 to 3.74 | 1.50 to 6.86 | 2.19 to 3.88 | 2.28 to 7.32 | 111.8 to 194.5 | 113.3 to 299.4 |
| JSON | 3 | 1.98 to 2.63 | 2.31 to 3.64 | 2.65 to 2.99 | 3.20 to 4.08 | 133.7 to 148.6 | 147.9 to 172.4 |
| RAG | 3 | 1.18 to 1.55 | 1.20 to 1.69 | 2.06 to 2.47 | 2.07 to 2.79 | 106.4 to 126.0 | 106.4 to 135.9 |
| Prose | 2 | 1.07 to 1.22 | 1.08 to 1.24 | 2.07 to 2.09 | 2.07 to 2.11 | 107.0 to 107.6 | 107.1 to 107.9 |
| Prose, edited | 2 | 2.15 to 3.48 | 2.62 to 5.88 | 2.93 to 3.76 | 3.82 to 6.73 | 148.3 to 189.1 | 177.3 to 282.5 |
| Geometric mean | 17 | | | | | 137.3 (+29.0 %) | 159.4 (+49.8 %) |

- **Output that copies its prompt.** Whole-file edits, renames and revisions of an earlier answer accept 0.79 to
  0.95 of the lookup drafts, 5.2 to 6.9 tokens per step with windows of up to 7 drafts and 3.3 to 3.7 with up to
  3 `[MEASURED-CPU-REPLAY]`.
- **Partial copies.** Search-and-replace blocks, the arguments of an edit tool, JSON made from the prompt and
  templated tests: 0.36 to 0.54, 2.3 to 3.6 tokens per step and 2.0 to 2.6 `[MEASURED-CPU-REPLAY]`.
- **RAG answers** gain where they quote: +18.3 % with K ≤ 3, +27.6 % with K ≤ 7. Summaries and commit messages
  are written in new words: +0.4 % to +1.4 % `[ESTIMATE]`.
- **New text.** New code gains 5.1 % to 7.2 %, prose 0.4 % to 1.6 % `[ESTIMATE]`: there the hybrid drafter
  leaves at least 78 % and 93 % of the steps to the MTP drafter.
- **The hybrid drafter is never slower than the MTP drafter alone** in these 17 scenarios `[ESTIMATE]`: not at
  the published MTP acceptance, with ten more sets of draws, and not at the lower one of §4.3, with five.
  Drafting at every match is slower in six of them, by up to 31 %.
- **Against the gate it replaces** (`LookupDrafter::economic_over`): +3.5 % with K ≤ 3 and +4.4 % with K ≤ 7 in
  the geometric mean `[ESTIMATE]`.
- **The 4-row bound of the kernels costs copies the most.** Windows of up to 7 drafts would give 16 % more than
  windows of up to 3 in the geometric mean, 43 % more on whole-file code edits, and nothing on prose
  `[ESTIMATE]` (§4.2).
- **For [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md) E-M2**, which asks lookup drafts for +10 % on
  code edits, quoting and tool calls: this text gives +18.3 % to +82.8 % with K ≤ 3 `[ESTIMATE]`, for 0.12 to
  0.33 µs of CPU per step ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §9) where E-M2 allows 50. But E-M2 is defined on
  transcripts the model emitted, and this text is not one: it is evidence for the GO, not the decision (§5).

## 2. Method

### 2.1 Teacher forcing

Under the equality rule, a draft is accepted exactly when it is the token the trunk emits at its position
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §5.1). Sampling is keyed by position, so this holds at any temperature: the
engine's host windows emit the K = 0 sequence, seeded sampling included
(`crates/sparkplug-models/tests/lookup.rs`, H-5; `hybrid_drafter.rs`, HD-1 and HD-4).

The replay walks each sequence step by step. The text after the prompt stands in for what the model emits. This
gives the acceptance of a model that emits that text. It cannot say whether a model would emit it (§5).

### 2.2 The drafters

Each drafter runs over a scenario's sequences in turn, as one engine slot serves its requests. The index has the
default `LookupConfig`: 65,536 tokens, n-gram orders 2, 4 and 8, 2,621,440 B. It starts afresh with each prompt;
what was learned of acceptance carries over.

| In the tables | What drafts |
|---|---|
| Every match | `LookupDrafter`: the whole chain of the longest match, as deep as the window, whenever the suffix has a match. |
| Hybrid without MTP | `HybridDrafter` in a request that does not speculate with MTP: windows as deep as they pay against plain steps (70.5 tok/s). |
| Hybrid | `HybridDrafter` beside the simulated MTP drafter: lookup windows where they beat the MTP drafter's, windows of one or two MTP drafts elsewhere, and MTP drafts on demand behind a copy. |
| Gate | What the engine had before: `LookupDrafter::economic_over` the MTP drafter's rate, without MTP drafts on demand. The step after a lookup window has no drafts at hand: it emits one token in 15.89 ms. |
| MTP alone | Two MTP drafts in every step, as the engine runs without a host drafter. |

**The simulated MTP drafter** (`SimulatedMtp`) is right with a fixed probability whatever the text is: 65.0 %
for the first draft, and 62.1 % for the second where the first is right ([SPEC.md](SPEC.md) §4.3, live: 65.01 %
and 40.40 %, the second counted over every step). A draw belongs to a position, so "Hybrid" and "MTP alone" meet
the same draws, and Δ is not the luck of one of them. Over ten other sets of draws Δ moved by 0.1 points (1σ) or
less on prose, and by less than 1 point anywhere.

**The steps are the engine's.** On the same tokens with the same MTP drafts, `replay_hybrid` and `replay_mtp`
count the steps, drafts and acceptances that the engine reports on the reference backend (`hybrid_drafter.rs`,
HD-11).

**Time** is the step model's at c1 on one Spark: 14.19 ms without drafts, 17.61 ms with 2 lookup drafts, 19.12
ms with 3 and 24.05 ms with 7. An MTP draft adds 0.85 ms. So does a lookup step beside the MTP drafter, for the
MTP block's KV rows: the bound of [V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1. MTP drafts on demand add 0.1 ms more
`[ASSUMPTION]`. The gate and "every match" take the MTP drafter at its mean, 2.054 tokens per 19.31 ms.

### 2.3 Tokenizers

| Name | What | Bytes per token here |
|---|---|---:|
| `tekken` | The checkpoint's own `tekken.json`: 262,144 tokens. Every table uses it unless it says otherwise. | 2.73 to 3.61 |
| `pieces` | The Tekken split pattern (`sparkplug_format::tekken::TEKKEN_PATTERN`), each distinct piece interned as one token. The coarsest tokenization a Tekken vocabulary could give, since no token crosses a piece. | 2.94 to 3.95 |
| `tiny` | The 512-token BPE of the tiny fixture (`sparkplug_format::fixture`), over the same pattern. Close to bytes. | 1.16 to 1.44 |

`pieces` and `tiny` need no file and run by default. Text is encoded as text: `[INST]` is not the control token
here.

### 2.4 Corpus and scenarios

Revision `d2bea75009d2`, read with `git ls-tree`, `git show` and `git log`: 303 `.rs` files under `crates/`
(4,909,686 B), 35 `.md` files under `docs/` (1,098,949 B), and 362 modifications of such files by its 96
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

## 3. Acceptance `[MEASURED-CPU-REPLAY]`

### 3.1 At every match

- **Next token:** how often the suffix has a match at a position, and how often the first draft of that match is
  the next token. Position by position, whatever K is.
- **p10 / p50 / p90:** quantiles of the tokens per step, sequence by sequence.
- **Coverage:** the share of steps that ran lookup drafts.
- The last three columns are with K ≤ 7.

| Scenario | Sequences | Bytes per token | Prompt tokens | Emitted | Next token: matched | Right when matched | Tokens per step, K ≤ 3 | Tokens per step, K ≤ 7 | p10 / p50 / p90 | Coverage | Accepted ÷ drafted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `file-rs` | 303 | 3.43 | 357,806 | 1,073,842 | 61.0 % | 56.9 % | 1.430 | 1.502 | 1.23 / 1.43 / 1.67 | 41.3 % | 0.174 |
| `file-rs-dir` | 303 | 3.41 | 3,907,113 | 1,076,862 | 70.3 % | 55.5 % | 1.511 | 1.601 | 1.34 / 1.56 / 1.81 | 52.3 % | 0.164 |
| `edit-rs` | 293 | 3.50 | 1,243,628 | 1,383,016 | 95.3 % | 96.3 % | 3.270 | 5.203 | 2.99 / 6.29 / 7.77 | 75.7 % | 0.793 |
| `blocks-rs` | 293 | 3.50 | 1,243,628 | 399,170 | 82.3 % | 83.6 % | 2.168 | 2.640 | 1.94 / 3.13 / 4.75 | 53.2 % | 0.442 |
| `chat-rename` | 64 | 3.46 | 59,126 | 57,965 | 98.1 % | 98.3 % | 3.661 | 6.555 | 5.56 / 6.42 / 7.06 | 87.5 % | 0.908 |
| `chat-follow-up` | 64 | 3.41 | 62,170 | 60,610 | 98.3 % | 99.1 % | 3.743 | 6.858 | 5.75 / 6.89 / 7.75 | 88.6 % | 0.948 |
| `code-tests` | 64 | 3.54 | 58,149 | 14,058 | 78.8 % | 85.5 % | 2.103 | 2.587 | 1.77 / 2.45 / 3.29 | 45.0 % | 0.512 |
| `json-table` | 205 | 2.73 | 87,499 | 137,474 | 88.5 % | 82.1 % | 2.439 | 3.087 | 2.38 / 2.95 / 3.67 | 64.5 % | 0.465 |
| `json-records` | 12 | 2.84 | 13,947 | 25,731 | 91.6 % | 84.3 % | 2.627 | 3.638 | 3.46 / 3.61 / 3.84 | 69.5 % | 0.543 |
| `json-edits` | 362 | 3.42 | 1,972,336 | 579,765 | 79.2 % | 77.9 % | 1.978 | 2.309 | 1.70 / 2.40 / 3.31 | 51.9 % | 0.361 |
| `chat-quote` | 64 | 3.19 | 85,434 | 52,528 | 57.8 % | 77.4 % | 1.548 | 1.687 | 1.44 / 1.74 / 2.20 | 28.8 % | 0.342 |
| `doc-summary` | 17 | 3.25 | 129,703 | 9,021 | 55.4 % | 39.0 % | 1.248 | 1.271 | 1.07 / 1.19 / 1.35 | 43.3 % | 0.090 |
| `commit-message` | 85 | 3.17 | 964,927 | 30,496 | 45.4 % | 37.4 % | 1.184 | 1.202 | 1.09 / 1.20 / 1.35 | 34.2 % | 0.085 |
| `prose-md` | 35 | 3.61 | 12,911 | 38,783 | 24.2 % | 29.7 % | 1.071 | 1.076 | 1.00 / 1.07 / 1.10 | 18.4 % | 0.059 |
| `file-md` | 35 | 3.29 | 83,398 | 250,254 | 49.8 % | 39.8 % | 1.221 | 1.242 | 1.06 / 1.19 / 1.31 | 37.6 % | 0.092 |
| `edit-md` | 69 | 3.36 | 728,708 | 766,819 | 96.8 % | 97.8 % | 3.475 | 5.881 | 3.26 / 6.62 / 7.80 | 81.0 % | 0.861 |
| `blocks-md` | 69 | 3.35 | 728,708 | 141,817 | 81.5 % | 85.2 % | 2.148 | 2.616 | 1.69 / 2.79 / 4.81 | 51.5 % | 0.449 |

### 3.2 By depth and by match length

- **Depth d:** the share of the drafts at depth d that were accepted, along with every draft before them.
- **Match length:** conditional acceptance (accepted ÷ tested) by the length in tokens of the match the chain
  came from, with the number of drafts tested. This is what the drafter learns. No match is shorter than the
  smallest order, 2.

| Scenario | d 1 | d 2 | d 3 | d 4 | d 5 | d 6 | d 7 | Match 2 | 3–4 | 5–8 | 9–16 | 17–32 | 33+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `file-rs` | 0.44 | 0.26 | 0.17 | 0.12 | 0.09 | 0.07 | 0.06 | 0.40 (204,434) | 0.53 (204,729) | 0.69 (141,299) | 0.79 (61,202) | 0.86 (20,883) | 0.92 (4,764) |
| `file-rs-dir` | 0.42 | 0.24 | 0.16 | 0.12 | 0.09 | 0.07 | 0.05 | 0.38 (221,145) | 0.51 (242,919) | 0.67 (169,688) | 0.78 (72,517) | 0.86 (24,487) | 0.93 (6,583) |
| `edit-rs` | 0.86 | 0.82 | 0.79 | 0.78 | 0.77 | 0.77 | 0.76 | 0.40 (32,822) | 0.56 (35,933) | 0.76 (31,571) | 0.89 (24,352) | 0.97 (26,411) | 1.00 (1,014,106) |
| `blocks-rs` | 0.63 | 0.51 | 0.45 | 0.41 | 0.38 | 0.36 | 0.35 | 0.43 (36,517) | 0.60 (41,739) | 0.81 (41,630) | 0.92 (38,913) | 0.95 (43,028) | 0.98 (98,616) |
| `chat-rename` | 0.94 | 0.93 | 0.91 | 0.90 | 0.90 | 0.89 | 0.89 | 0.54 (536) | 0.76 (837) | 0.94 (1,519) | 0.97 (2,454) | 0.99 (3,989) | 0.99 (40,693) |
| `chat-follow-up` | 0.97 | 0.96 | 0.95 | 0.94 | 0.94 | 0.94 | 0.94 | 0.69 (395) | 0.66 (657) | 0.93 (709) | 0.99 (1,154) | 1.00 (2,199) | 1.00 (47,153) |
| `code-tests` | 0.78 | 0.57 | 0.54 | 0.52 | 0.42 | 0.38 | 0.36 | 0.72 (1,384) | 0.78 (1,904) | 0.95 (2,703) | 0.87 (2,932) | 0.80 (1,165) | 0.96 (105) |
| `json-table` | 0.81 | 0.59 | 0.48 | 0.41 | 0.37 | 0.32 | 0.28 | 0.78 (11,409) | 0.71 (23,024) | 0.85 (34,828) | 0.82 (26,002) | 0.89 (12,151) | 0.95 (6,396) |
| `json-records` | 0.86 | 0.75 | 0.67 | 0.55 | 0.38 | 0.32 | 0.27 | 0.91 (1,694) | 0.93 (3,445) | 0.79 (6,271) | 0.86 (7,669) | 0.76 (3,074) | 0.88 (96) |
| `json-edits` | 0.59 | 0.45 | 0.37 | 0.32 | 0.29 | 0.27 | 0.24 | 0.43 (65,810) | 0.62 (80,823) | 0.81 (85,636) | 0.90 (70,970) | 0.94 (63,347) | 0.96 (61,036) |
| `chat-quote` | 0.53 | 0.40 | 0.34 | 0.31 | 0.29 | 0.27 | 0.25 | 0.35 (5,737) | 0.61 (4,635) | 0.78 (3,799) | 0.92 (2,432) | 0.99 (3,182) | 0.98 (8,333) |
| `doc-summary` | 0.30 | 0.15 | 0.08 | 0.04 | 0.02 | 0.02 | 0.01 | 0.29 (2,357) | 0.43 (1,729) | 0.54 (707) | 0.77 (133) | 0.67 (27) | – |
| `commit-message` | 0.28 | 0.14 | 0.07 | 0.04 | 0.03 | 0.02 | 0.01 | 0.26 (7,192) | 0.45 (4,398) | 0.57 (1,870) | 0.65 (240) | 0.75 (16) | – |
| `prose-md` | 0.22 | 0.09 | 0.05 | 0.02 | 0.02 | 0.01 | 0.01 | 0.21 (6,105) | 0.40 (2,323) | 0.54 (703) | 0.79 (184) | 0.69 (32) | – |
| `file-md` | 0.31 | 0.15 | 0.08 | 0.05 | 0.03 | 0.02 | 0.01 | 0.27 (58,640) | 0.44 (41,508) | 0.58 (17,271) | 0.75 (4,478) | 0.84 (1,202) | 0.90 (320) |
| `edit-md` | 0.89 | 0.87 | 0.86 | 0.85 | 0.85 | 0.85 | 0.85 | 0.27 (12,625) | 0.47 (8,823) | 0.75 (5,472) | 0.94 (4,611) | 0.98 (6,112) | 1.00 (614,824) |
| `blocks-md` | 0.58 | 0.49 | 0.45 | 0.42 | 0.41 | 0.40 | 0.39 | 0.30 (13,540) | 0.53 (10,201) | 0.82 (7,787) | 0.95 (8,176) | 0.97 (10,846) | 0.99 (54,003) |

### 3.3 In the hybrid drafter's windows, without MTP

Which windows it opens, and how deep, follows the step model's prices. What they accept is the text's.

| Scenario | K ≤ 3: tokens per step | Steps with drafts | Drafts per window | Accepted ÷ drafted | K ≤ 7: tokens per step | Steps with drafts | Drafts per window | Accepted ÷ drafted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `file-rs` | 1.418 | 44.5 % | 2.52 | 0.372 | 1.465 | 42.7 % | 3.56 | 0.305 |
| `file-rs-dir` | 1.494 | 55.4 % | 2.46 | 0.362 | 1.550 | 53.8 % | 3.40 | 0.301 |
| `edit-rs` | 3.265 | 84.7 % | 2.94 | 0.909 | 5.164 | 75.9 % | 6.30 | 0.871 |
| `blocks-rs` | 2.162 | 61.6 % | 2.84 | 0.664 | 2.609 | 53.7 % | 5.50 | 0.545 |
| `chat-rename` | 3.670 | 92.9 % | 2.99 | 0.961 | 6.589 | 87.2 % | 6.92 | 0.926 |
| `chat-follow-up` | 3.753 | 93.7 % | 2.99 | 0.982 | 6.897 | 88.5 % | 6.92 | 0.963 |
| `code-tests` | 2.113 | 54.8 % | 2.97 | 0.684 | 2.604 | 44.4 % | 6.81 | 0.531 |
| `json-table` | 2.441 | 71.0 % | 2.95 | 0.687 | 3.085 | 63.3 % | 6.56 | 0.502 |
| `json-records` | 2.628 | 77.9 % | 3.00 | 0.697 | 3.639 | 69.5 % | 6.92 | 0.549 |
| `json-edits` | 1.972 | 58.4 % | 2.82 | 0.590 | 2.282 | 51.9 % | 5.42 | 0.456 |
| `chat-quote` | 1.542 | 34.5 % | 2.71 | 0.581 | 1.664 | 29.3 % | 4.61 | 0.493 |
| `doc-summary` | 1.226 | 38.4 % | 2.02 | 0.292 | 1.234 | 38.0 % | 2.24 | 0.275 |
| `commit-message` | 1.169 | 29.7 % | 2.03 | 0.280 | 1.172 | 29.5 % | 2.20 | 0.265 |
| `prose-md` | 1.061 | 16.3 % | 1.45 | 0.257 | 1.062 | 16.2 % | 1.52 | 0.250 |
| `file-md` | 1.200 | 35.7 % | 1.86 | 0.301 | 1.208 | 35.3 % | 2.11 | 0.280 |
| `edit-md` | 3.467 | 88.0 % | 2.93 | 0.957 | 5.840 | 79.8 % | 6.39 | 0.949 |
| `blocks-md` | 2.132 | 58.5 % | 2.67 | 0.725 | 2.577 | 49.9 % | 4.86 | 0.650 |

It keeps nearly all the tokens per step of drafting at every match, with fewer and better drafts: on `file-rs`
with K ≤ 7, 1.465 against 1.502, with 0.305 of the drafts accepted instead of 0.174.

## 4. Tokens per second `[ESTIMATE]`

### 4.1 The hybrid drafter beside the MTP drafter

Tokens per step and tok/s are over the whole scenario, steps of either drafter. Δ is against "MTP alone", which
is 106.4 tok/s but for the luck of its draws. "Gate" and "every match" are in tok/s.

| Scenario | MTP alone | K ≤ 3: lookup steps | Tokens per step | tok/s | Δ | Gate | K ≤ 7: lookup steps | Tokens per step | tok/s | Δ | Gate | Every match, K ≤ 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `file-rs` | 106.4 | 19.6 % | 2.193 | 111.8 | +5.1 % | 107.6 | 16.9 % | 2.281 | 113.3 | +6.4 % | 108.7 | 87.8 |
| `file-rs-dir` | 106.3 | 22.0 % | 2.208 | 112.4 | +5.7 % | 107.2 | 19.1 % | 2.305 | 114.0 | +7.2 % | 108.2 | 85.0 |
| `edit-rs` | 106.4 | 83.9 % | 3.613 | 181.5 | +70.6 % | 180.0 | 73.5 % | 6.065 | 258.7 | +143.1 % | 251.0 | 239.9 |
| `blocks-rs` | 106.4 | 54.1 % | 2.837 | 143.0 | +34.4 % | 138.3 | 42.6 % | 3.616 | 165.9 | +55.9 % | 153.0 | 141.0 |
| `chat-rename` | 106.4 | 94.5 % | 3.803 | 190.6 | +79.1 % | 189.4 | 90.4 % | 7.015 | 287.5 | +170.1 % | 284.4 | 281.9 |
| `chat-follow-up` | 106.4 | 95.6 % | 3.880 | 194.5 | +82.8 % | 192.8 | 91.9 % | 7.322 | 299.4 | +181.3 % | 295.4 | 293.8 |
| `code-tests` | 106.4 | 58.1 % | 2.768 | 139.0 | +30.7 % | 129.6 | 48.0 % | 3.524 | 158.6 | +49.1 % | 143.5 | 146.8 |
| `json-table` | 106.5 | 68.4 % | 2.830 | 141.2 | +32.5 % | 130.0 | 59.9 % | 3.656 | 160.0 | +50.2 % | 143.7 | 148.7 |
| `json-records` | 106.8 | 74.9 % | 2.988 | 148.6 | +39.2 % | 128.0 | 73.7 % | 4.083 | 172.4 | +61.5 % | 156.8 | 171.2 |
| `json-edits` | 106.2 | 48.6 % | 2.652 | 133.7 | +25.8 % | 127.8 | 39.2 % | 3.199 | 147.9 | +39.2 % | 135.4 | 124.0 |
| `chat-quote` | 106.5 | 28.9 % | 2.471 | 126.0 | +18.3 % | 120.7 | 20.5 % | 2.788 | 135.9 | +27.6 % | 129.3 | 113.9 |
| `doc-summary` | 105.9 | 7.0 % | 2.081 | 107.2 | +1.2 % | 105.9 | 6.6 % | 2.091 | 107.3 | +1.4 % | 105.9 | 72.8 |
| `commit-message` | 106.0 | 4.6 % | 2.063 | 106.4 | +0.5 % | 106.1 | 4.5 % | 2.066 | 106.4 | +0.4 % | 106.0 | 75.0 |
| `prose-md` | 106.7 | 1.3 % | 2.069 | 107.0 | +0.4 % | 106.2 | 1.2 % | 2.072 | 107.1 | +0.4 % | 106.2 | 81.9 |
| `file-md` | 106.2 | 7.0 % | 2.091 | 107.6 | +1.3 % | 105.8 | 6.4 % | 2.107 | 107.9 | +1.6 % | 105.9 | 75.2 |
| `edit-md` | 106.5 | 89.0 % | 3.765 | 189.1 | +77.6 % | 188.6 | 80.5 % | 6.732 | 282.5 | +165.3 % | 281.4 | 262.9 |
| `blocks-md` | 106.4 | 52.3 % | 2.930 | 148.3 | +39.4 % | 145.7 | 38.5 % | 3.821 | 177.3 | +66.7 % | 173.8 | 141.8 |

### 4.2 What a longer window is worth

Tokens per step and tok/s of the hybrid drafter by the most lookup drafts a window may hold. K ≤ 2 is the
default architecture, with version 1's windows and its four ring entries. K ≤ 3 is `WindowLimits::for_k(3)`: one
more GDP state per slot, 28.4 MB, and no new kernel. K ≤ 7 waits for K03, K06, K12 and K13 to compute 8 rows
exactly ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1).

| Kind of text | K ≤ 2: tokens per step | tok/s | K ≤ 3: tokens per step | tok/s | K ≤ 7: tokens per step | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Code | 2.12 to 2.95 | 109.9 to 159.6 | 2.19 to 3.88 | 111.8 to 194.5 | 2.28 to 7.32 | 113.3 to 299.4 |
| JSON | 2.37 to 2.51 | 124.2 to 132.6 | 2.65 to 2.99 | 133.7 to 148.6 | 3.20 to 4.08 | 147.9 to 172.4 |
| RAG | 2.05 to 2.29 | 106.2 to 119.8 | 2.06 to 2.47 | 106.4 to 126.0 | 2.07 to 2.79 | 106.4 to 135.9 |
| Prose | 2.07 to 2.07 | 106.9 to 107.3 | 2.07 to 2.09 | 107.0 to 107.6 | 2.07 to 2.11 | 107.1 to 107.9 |
| Prose, edited | 2.53 to 2.91 | 134.1 to 156.9 | 2.93 to 3.76 | 148.3 to 189.1 | 3.82 to 6.73 | 177.3 to 282.5 |
| Geometric mean | | 126.4 | | 137.3 | | 159.4 |

### 4.3 At the acceptance of M2's bench prompt

There the MTP drafter held 52.1 % of its first drafts and 43.4 % of the second ones behind a right first
([M2_NOTES.md](M2_NOTES.md) §3): 90.4 tok/s alone. The weaker the MTP drafter, the more steps lookup drafts win.

| Kind of text | K ≤ 3: tokens per step | tok/s | Δ against MTP alone | K ≤ 7: tokens per step | tok/s | Δ against MTP alone |
|---|---:|---:|---:|---:|---:|---:|
| Code | 1.93 to 3.85 | 99.1 to 193.1 | +9.5 % to +113.3 % | 2.00 to 7.23 | 100.1 to 296.2 | +10.6 % to +227.2 % |
| JSON | 2.44 to 2.86 | 123.8 to 143.7 | +37.1 % to +58.2 % | 2.91 to 3.97 | 135.5 to 168.6 | +50.0 % to +85.6 % |
| RAG | 1.75 to 2.18 | 91.7 to 112.5 | +1.7 % to +24.4 % | 1.76 to 2.44 | 91.7 to 120.2 | +1.7 % to +33.0 % |
| Prose | 1.74 to 1.79 | 91.0 to 93.2 | +0.7 % to +3.0 % | 1.74 to 1.80 | 91.0 to 93.4 | +0.7 % to +3.2 % |
| Prose, edited | 2.70 to 3.69 | 137.6 to 185.8 | +52.1 % to +105.2 % | 3.44 to 6.50 | 161.8 to 275.0 | +78.8 % to +203.7 % |
| Geometric mean | | 126.7 | +40.2 % | | 146.4 | +61.9 % |

The gate comes to 122.8 and 141.3 tok/s in the geometric mean. In one scenario it is ahead of the hybrid
drafter: `json-records` with K ≤ 7, 169.4 against 168.6.

### 4.4 With other tokenizers

Tokens per step at every match with K ≤ 7 `[MEASURED-CPU-REPLAY]`, and the geometric mean of the hybrid
drafter's tok/s `[ESTIMATE]`:

| Tokenizer | Code | JSON | RAG | Prose | Prose, edited | tok/s, K ≤ 3 | tok/s, K ≤ 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pieces` | 1.46 to 6.80 | 2.22 to 3.33 | 1.16 to 1.66 | 1.06 to 1.21 | 2.55 to 5.81 | 136.1 | 157.3 |
| `tekken` | 1.50 to 6.86 | 2.31 to 3.64 | 1.20 to 1.69 | 1.08 to 1.24 | 2.62 to 5.88 | 137.3 | 159.4 |
| `tiny` | 2.71 to 7.38 | 3.71 to 5.19 | 1.82 to 2.12 | 1.40 to 1.79 | 3.61 to 6.60 | 148.6 | 181.1 |

`pieces` comes within 1.3 % of the real vocabulary, so it will do where the checkpoint's file is not at hand.
`tiny` splits the same text into 2.4 to 3.6 times as many tokens, so its copies are longer. Its figures are
an upper bracket, not a throughput.

## 5. What this says, and what it does not

**What it says:**

- **Lookup drafts need a price.** Drafted at every match, they cost new code 17 % to 20 % and prose 23 % to 29 %
  against the MTP drafter alone, because a lookup window takes the step away from the MTP drafter `[ESTIMATE]`.
  The hybrid drafter gives those steps back: it runs lookup drafts in 1.2 % to 6.4 % of the steps of prose and
  in 17 % to 19 % of those of new code (K ≤ 7).
- **Match length is the signal.** Conditional acceptance is 0.21 to 0.91 behind a match of 2 tokens and 0.88 to
  1.00 beyond 32, where there is one. It falls again with the length where text comes from a template: from 0.95
  at 5–8 tokens to 0.80 at 17–32 in `code-tests`, where a repeat of the template reaches the next function's
  name. On new text a draft at depth 7 is accepted 0.05 to 0.06 (code) and 0.01 (prose) of the time.
- **Files of the same directory barely help.** They raise the tokens per step on new code by 0.10 (1.502 to
  1.601, K ≤ 7). More positions have a match (70.3 % against 61.0 %), but the matches are no better (55.5 %
  right against 56.9 %).
- **The output format matters.** The commits written as whole files run at 258.7 tok/s, as search-and-replace
  blocks at 165.9 (K ≤ 7). The blocks still finish first: they take 0.29 of the tokens.

**What it does not say:**

- **Teacher-forced is not served.** A continuation written by a person or an agent stands in for the model's.
  For edits, renames and revisions, a correct answer has to reproduce the unchanged text, so the copied part is
  what any correct model emits `[ASSUMPTION]`. For new code and prose, a model's continuation may repeat its
  context more or less than the file does. Token ids of served requests are still owed
  ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §10.3, item 1).
- **The MTP drafter here does not read the text.** The real one is likely better where the text is predictable,
  which is where lookup drafts hold too, and worse on what is left `[ASSUMPTION]`. Then lookup gains less than
  these tables say. Only a run on the device can tell: E-S2 of
  [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md).
- **No step was timed.** M1 as built runs exact decode at 60.9 tok/s where the same step model gives 66.1
  ([M1_NOTES.md](M1_NOTES.md)), and windows of 4 rows and the MTP block's KV rows in a step of lookup drafts
  have never run on a device.
- **One repository.** 95 of its 96 non-merge commits are co-authored by a coding model, over two days, in one
  style. Another code base may repeat less.
- **The chat turns are templated.** Their framing sentences and the edits they ask for are fixed forms, which
  flatters lookup on the template text. They show the shape of each kind of turn, not how often it occurs in a
  workload. The geometric means weigh every scenario alike for the same reason: they compare drafters, they do
  not predict a server.
- **c1, one Spark.** Two requests in a batch leave each K ≤ 3; TP = 2 changes every step time.

## 6. Reproduce

```text
# §3 and §4.1, and K ≤ 3 and K ≤ 7 of §4.2
cargo run --release -p sparkplug-spec --example replay_corpus -- --rev d2bea75 --tekken path/to/tekken.json
# §4.3
cargo run --release -p sparkplug-spec --example replay_corpus -- --rev d2bea75 --tekken path/to/tekken.json --mtp 0.5205,0.4342
# K ≤ 2 of §4.2
cargo run --release -p sparkplug-spec --example replay_corpus -- --rev d2bea75 --tekken path/to/tekken.json --k 2
# pieces and tiny of §4.4
cargo run --release -p sparkplug-spec --example replay_corpus -- --rev d2bea75
```

Options:

- `--rev REV` (default `HEAD`);
- `--tekken PATH`: a `tekken.json`, in place of `pieces` and `tiny`;
- `--k 1..7` (default 7): the longer of the two window limits; the other is 3, or `--k` where that is less;
- `--mtp A1,A2`: the simulated acceptance of the first MTP draft, and of the second where the first is right;
- `--seed N`: other draws of it;
- `--only SCENARIO`;
- `--conversations N`: sequences of each scenario that is drawn (default 64).

A run prints its tables as Markdown. It reads the corpus with `git` from the current repository and uses one
thread: 8 to 10 s with `--tekken`, on a machine that was doing other work `[MEASURED: time]`.

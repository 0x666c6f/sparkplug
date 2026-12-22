# sparkplug — Lookup acceptance on this repository's text

How often the drafts of the lookup drafter ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3) would be accepted on real
text, and what the hybrid drafter ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.4) would make of them beside the stock
MTP drafter: as it is (§4), with other settings (§5), with windows of other shapes (§6), and in a batch (§7).
The text is this repository's: its sources and documents, the edits of its history, and code, JSON and answers
over documents built from them. Four examples of `crates/sparkplug-spec` replay it on the CPU through the
drafters themselves (§9). No model and no device are involved.

Two tags keep what was counted apart from what was modelled:

- **`[MEASURED-CPU-REPLAY]`**: what the text accepts of lookup drafts, counted at revision `d2bea75009d2`,
  teacher-forced (§2.1).
- **`[ESTIMATE]`**: every time and every rate in tok/s, which come from the step model of
  [V2_SPEC_TREE.md](V2_SPEC_TREE.md) §2 and in §7 also from a line through what main measured on the device, and
  **everything that depends on the MTP drafter**, tokens per step included. Only the model can run that drafter:
  a random one with its published acceptance stands in for it (§2.2).

## 1. Summary

The checkpoint's own vocabulary, 17 scenarios, five kinds of text; each cell is the lowest and the highest of
its scenarios. "Every match" drafts whenever the text repeats two tokens or more. "Hybrid" is the hybrid drafter
beside the simulated MTP drafter, which alone makes 2.054 tokens per step and 106.4 tok/s. K counts the drafts of
a window of lookup drafts. Tokens per step count the accepted drafts and the token the trunk adds. K ≤ 3 is what
the device's kernels compute exactly today; K ≤ 7 is what the control block holds.

| Kind of text | Scenarios | Every match, K ≤ 3: tokens per step `[MEASURED-CPU-REPLAY]` | K ≤ 7 | Hybrid, K ≤ 3: tokens per step `[ESTIMATE]` | K ≤ 7 | Hybrid, K ≤ 3: tok/s `[ESTIMATE]` | K ≤ 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 7 | 1.43 to 3.74 | 1.50 to 6.86 | 2.20 to 3.88 | 2.31 to 7.32 | 112.1 to 194.4 | 113.9 to 299.3 |
| JSON | 3 | 1.98 to 2.63 | 2.31 to 3.64 | 2.68 to 3.04 | 3.28 to 4.49 | 135.2 to 151.9 | 149.8 to 193.5 |
| RAG | 3 | 1.18 to 1.55 | 1.20 to 1.69 | 2.06 to 2.48 | 2.08 to 2.81 | 106.3 to 126.3 | 106.3 to 136.6 |
| Prose | 2 | 1.07 to 1.22 | 1.08 to 1.24 | 2.07 to 2.10 | 2.08 to 2.12 | 107.0 to 108.0 | 107.2 to 108.4 |
| Prose, edited | 2 | 2.15 to 3.48 | 2.62 to 5.88 | 2.93 to 3.77 | 3.84 to 6.74 | 148.4 to 189.1 | 177.4 to 282.4 |
| Geometric mean | 17 | | | | | 138.7 (+30.4 %) | 162.6 (+52.8 %) |

- **Output that copies its prompt.** Whole-file edits, renames and revisions of an earlier answer accept 0.79 to
  0.95 of the lookup drafts, 5.2 to 6.9 tokens per step with windows of up to 7 drafts and 3.3 to 3.7 with up to
  3 `[MEASURED-CPU-REPLAY]`.
- **Partial copies.** Search-and-replace blocks, the arguments of an edit tool, JSON made from the prompt and
  templated tests: 0.36 to 0.54, 2.3 to 3.6 tokens per step and 2.0 to 2.6 `[MEASURED-CPU-REPLAY]`.
- **RAG answers** gain where they quote: +18.6 % with K ≤ 3, +28.3 % with K ≤ 7. Summaries and commit messages
  are written in new words: +0.3 % to +2.0 % `[ESTIMATE]`.
- **New text.** New code gains 5.4 % to 8.0 %, prose 0.4 % to 2.0 % `[ESTIMATE]`: there the hybrid drafter
  leaves at least 73 % and 89 % of the steps to the MTP drafter.
- **The hybrid drafter is never slower than the MTP drafter alone** in these 17 scenarios `[ESTIMATE]`: not at
  the published MTP acceptance, with ten more sets of draws, and not at the lower one of §4.3, with five.
  Drafting at every match is slower in six of them, by up to 31 %.
- **Against the gate it replaces** (`LookupDrafter::economic_over`): +4.6 % with K ≤ 3 and +6.5 % with K ≤ 7 in
  the geometric mean `[ESTIMATE]`.
- **What the tuning brought (§5).** Matches of a single token, what became of the token a draft is copied from,
  and copies taken up again behind a change: from 137.3 to 138.7 tok/s with K ≤ 3 and from 159.4 to 162.6 with
  K ≤ 7 in the geometric mean `[ESTIMATE]`. A suffix automaton makes no more tokens per step than the hash
  index, which does it in 2.6 MB and a bounded time.
- **Trees are not worth their kernels (§6).** They gain 0.4 % with K ≤ 3 and 0.8 % with K ≤ 7 on chains of lookup
  drafts, and most of that is had without a branch, by chains that can start with the MTP drafts: 0.3 % and 0.5 %
  `[ESTIMATE]`.
- **In a batch the windows have to be picked together (§7).** Eight streams with one coordinator make 9 % more
  than the better fixed number of MTP drafts on a line through main's measurements and 15 % more on the step
  model, with step programs and windows of 3 rows, as main runs them today. Where a program need not pad its
  windows to one depth, and they hold up to 8 rows, it is 19 % and 29 %. Drafters that each act as if they were
  alone make 32 % to 35 % less `[ESTIMATE]`.
- **The 4-row bound of the kernels costs one stream's copies the most.** Windows of up to 7 drafts would give
  17 % more than windows of up to 3 in the geometric mean, 42 % more on whole-file code edits, and nothing on
  prose (§4.2). A batch of eight loses less than 0.1 % to it with today's programs (§7.4) `[ESTIMATE]`.
- **For [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md) E-M2**, which asks lookup drafts for +10 % on
  code edits, quoting and tool calls: this text gives +18.6 % to +82.6 % with K ≤ 3 `[ESTIMATE]`, for
  0.15 to 0.21 µs of CPU per step ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §9) where E-M2 allows 50. But E-M2 is
  defined on transcripts the model emitted, and this text is not one: it is evidence for the GO, not the
  decision (§8).

## 2. Method

### 2.1 Teacher forcing

Under the equality rule, a draft is accepted exactly when it is the token the trunk emits at its position
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §5.1). Sampling is keyed by position, so this holds at any temperature: the
engine's host windows emit the K = 0 sequence, seeded sampling included
(`crates/sparkplug-models/tests/lookup.rs`, H-5; `hybrid_drafter.rs`, HD-1 and HD-4).

The replay walks each sequence step by step. The text after the prompt stands in for what the model emits. This
gives the acceptance of a model that emits that text. It cannot say whether a model would emit it (§8).

### 2.2 The drafters

Each drafter runs over a scenario's sequences in turn, as one engine slot serves its requests. The index has the
default `LookupConfig`: 65,536 tokens, n-gram orders 1, 2 and 4, 2,621,440 B; the marks of its tokens (§5.4)
take another 65,536 B. It starts afresh with each prompt; what was learned of acceptance carries over, but for
§7, where a drafter that changes streams forgets it.

| In the tables | What drafts |
|---|---|
| Every match | `LookupDrafter`: the whole chain of the longest match, as deep as the window, whenever the suffix has a match of two tokens or more. |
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
`[ASSUMPTION]`. The gate and "every match" take the MTP drafter at its mean, 2.054 tokens per 19.31 ms. The time
of a batch is in §7.1.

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

Which windows it opens, and how deep, follows the step model's prices. What they accept is the text's.

| Scenario | K ≤ 3: tokens per step | Steps with drafts | Drafts per window | Accepted ÷ drafted | K ≤ 7: tokens per step | Steps with drafts | Drafts per window | Accepted ÷ drafted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `file-rs` | 1.551 | 76.7 % | 2.09 | 0.343 | 1.618 | 75.7 % | 2.85 | 0.287 |
| `file-rs-dir` | 1.620 | 83.7 % | 2.12 | 0.350 | 1.702 | 82.8 % | 2.90 | 0.292 |
| `edit-rs` | 3.341 | 93.6 % | 2.84 | 0.881 | 5.372 | 89.7 % | 5.83 | 0.836 |
| `blocks-rs` | 2.299 | 83.2 % | 2.54 | 0.614 | 2.826 | 79.3 % | 4.49 | 0.513 |
| `chat-rename` | 3.734 | 95.5 % | 2.99 | 0.957 | 6.845 | 91.8 % | 6.92 | 0.920 |
| `chat-follow-up` | 3.801 | 97.3 % | 2.99 | 0.963 | 7.077 | 95.1 % | 6.86 | 0.931 |
| `code-tests` | 2.394 | 73.0 % | 2.82 | 0.678 | 3.051 | 65.6 % | 5.74 | 0.545 |
| `json-table` | 2.826 | 90.3 % | 2.94 | 0.687 | 3.820 | 86.9 % | 6.38 | 0.509 |
| `json-records` | 2.902 | 95.9 % | 2.95 | 0.673 | 4.406 | 94.8 % | 6.57 | 0.547 |
| `json-edits` | 2.164 | 80.1 % | 2.58 | 0.563 | 2.565 | 76.4 % | 4.70 | 0.436 |
| `chat-quote` | 1.640 | 55.1 % | 2.26 | 0.515 | 1.790 | 51.0 % | 3.53 | 0.439 |
| `doc-summary` | 1.281 | 47.8 % | 1.84 | 0.319 | 1.296 | 47.2 % | 2.14 | 0.293 |
| `commit-message` | 1.238 | 49.0 % | 1.78 | 0.273 | 1.247 | 48.7 % | 2.07 | 0.245 |
| `prose-md` | 1.093 | 32.0 % | 1.35 | 0.216 | 1.095 | 31.9 % | 1.42 | 0.210 |
| `file-md` | 1.274 | 52.5 % | 1.69 | 0.309 | 1.289 | 52.0 % | 1.95 | 0.285 |
| `edit-md` | 3.504 | 91.6 % | 2.90 | 0.944 | 5.953 | 85.7 % | 6.20 | 0.931 |
| `blocks-md` | 2.223 | 70.4 % | 2.48 | 0.699 | 2.718 | 63.8 % | 4.32 | 0.623 |

In every scenario it emits more tokens per step than drafting at every match does, because it also drafts behind
single tokens and takes up a copy again behind a change. And it cuts its windows where they stop paying: on
`file-rs` with K ≤ 7 it makes 1.618 tokens per step against 1.502, and 0.287 of its drafts are accepted instead
of 0.174.

## 4. Tokens per second `[ESTIMATE]`

### 4.1 The hybrid drafter beside the MTP drafter

Tokens per step and tok/s are over the whole scenario, steps of either drafter. Δ is against "MTP alone", which
is 106.4 tok/s but for the luck of its draws. "Gate" and "every match" are in tok/s.

| Scenario | MTP alone | K ≤ 3: lookup steps | Tokens per step | tok/s | Δ | Gate | K ≤ 7: lookup steps | Tokens per step | tok/s | Δ | Gate | Every match, K ≤ 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `file-rs` | 106.4 | 23.5 % | 2.201 | 112.1 | +5.4 % | 107.6 | 21.3 % | 2.306 | 113.9 | +7.0 % | 108.7 | 87.8 |
| `file-rs-dir` | 106.3 | 26.2 % | 2.220 | 112.9 | +6.2 % | 107.2 | 23.8 % | 2.336 | 114.9 | +8.0 % | 108.3 | 85.0 |
| `edit-rs` | 106.4 | 85.1 % | 3.615 | 181.5 | +70.5 % | 180.0 | 75.6 % | 6.084 | 258.4 | +142.8 % | 250.9 | 239.9 |
| `blocks-rs` | 106.4 | 56.8 % | 2.846 | 143.5 | +34.9 % | 138.3 | 46.4 % | 3.650 | 166.8 | +56.8 % | 153.4 | 141.0 |
| `chat-rename` | 106.4 | 95.5 % | 3.822 | 191.6 | +80.0 % | 189.4 | 92.7 % | 7.133 | 291.2 | +173.7 % | 284.4 | 281.9 |
| `chat-follow-up` | 106.4 | 95.8 % | 3.877 | 194.4 | +82.6 % | 192.8 | 92.4 % | 7.324 | 299.3 | +181.3 % | 295.4 | 293.8 |
| `code-tests` | 106.4 | 67.4 % | 2.890 | 146.2 | +37.5 % | 129.6 | 60.0 % | 3.810 | 171.1 | +60.8 % | 143.6 | 146.8 |
| `json-table` | 106.5 | 84.1 % | 2.995 | 150.3 | +41.1 % | 130.0 | 80.3 % | 4.063 | 174.6 | +64.0 % | 143.7 | 148.6 |
| `json-records` | 106.8 | 79.9 % | 3.041 | 151.9 | +42.2 % | 128.0 | 88.8 % | 4.489 | 193.5 | +81.2 % | 156.6 | 171.3 |
| `json-edits` | 106.2 | 56.2 % | 2.684 | 135.2 | +27.3 % | 127.8 | 48.1 % | 3.282 | 149.8 | +41.0 % | 135.6 | 123.9 |
| `chat-quote` | 106.5 | 31.3 % | 2.477 | 126.3 | +18.6 % | 120.7 | 23.5 % | 2.808 | 136.6 | +28.3 % | 129.3 | 113.9 |
| `doc-summary` | 105.9 | 11.2 % | 2.091 | 107.7 | +1.7 % | 105.9 | 10.7 % | 2.111 | 107.9 | +2.0 % | 105.9 | 72.7 |
| `commit-message` | 106.0 | 8.5 % | 2.063 | 106.3 | +0.3 % | 106.1 | 8.2 % | 2.076 | 106.3 | +0.3 % | 106.0 | 74.9 |
| `prose-md` | 106.7 | 2.0 % | 2.069 | 107.0 | +0.4 % | 106.2 | 1.9 % | 2.075 | 107.2 | +0.5 % | 106.2 | 81.9 |
| `file-md` | 106.2 | 10.5 % | 2.095 | 108.0 | +1.6 % | 105.7 | 9.9 % | 2.120 | 108.4 | +2.0 % | 105.8 | 75.2 |
| `edit-md` | 106.5 | 89.3 % | 3.765 | 189.1 | +77.6 % | 188.6 | 81.1 % | 6.737 | 282.4 | +165.2 % | 281.4 | 262.8 |
| `blocks-md` | 106.4 | 54.3 % | 2.933 | 148.4 | +39.6 % | 145.7 | 41.4 % | 3.837 | 177.4 | +66.8 % | 173.8 | 141.8 |

### 4.2 What a longer window is worth

Tokens per step and tok/s of the hybrid drafter by the most lookup drafts a window may hold. K ≤ 2 is the
default architecture, with version 1's windows and its four ring entries. K ≤ 3 is `WindowLimits::for_k(3)`: one
more GDP state per slot, 28.4 MB, and no new kernel. K ≤ 7 waits for kernels that compute 8 rows of one window
exactly; on main K12 is the one that is left ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1).

| Kind of text | K ≤ 2: tokens per step | tok/s | K ≤ 3: tokens per step | tok/s | K ≤ 7: tokens per step | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Code | 2.13 to 2.95 | 110.2 to 159.5 | 2.20 to 3.88 | 112.1 to 194.4 | 2.31 to 7.32 | 113.9 to 299.3 |
| JSON | 2.38 to 2.55 | 125.4 to 136.9 | 2.68 to 3.04 | 135.2 to 151.9 | 3.28 to 4.49 | 149.8 to 193.5 |
| RAG | 2.05 to 2.30 | 106.0 to 120.1 | 2.06 to 2.48 | 106.3 to 126.3 | 2.08 to 2.81 | 106.3 to 136.6 |
| Prose | 2.07 to 2.07 | 107.0 to 107.4 | 2.07 to 2.10 | 107.0 to 108.0 | 2.08 to 2.12 | 107.2 to 108.4 |
| Prose, edited | 2.53 to 2.91 | 134.2 to 156.9 | 2.93 to 3.77 | 148.4 to 189.1 | 3.84 to 6.74 | 177.4 to 282.4 |
| Geometric mean | | 127.5 | | 138.7 | | 162.6 |

### 4.3 At the acceptance of M2's bench prompt

There the MTP drafter held 52.1 % of its first drafts and 43.4 % of the second ones behind a right first
([M2_NOTES.md](M2_NOTES.md) §3): 90.4 tok/s alone. The weaker the MTP drafter, the more steps lookup drafts win.

| Kind of text | K ≤ 3: tokens per step | tok/s | Δ against MTP alone | K ≤ 7: tokens per step | tok/s | Δ against MTP alone |
|---|---:|---:|---:|---:|---:|---:|
| Code | 1.94 to 3.85 | 99.7 to 193.1 | +10.2 % to +113.3 % | 2.03 to 7.24 | 101.0 to 295.9 | +11.7 % to +226.9 % |
| JSON | 2.50 to 2.96 | 126.7 to 148.7 | +40.4 % to +63.7 % | 3.03 to 4.46 | 139.1 to 190.7 | +54.0 % to +109.9 % |
| RAG | 1.76 to 2.18 | 92.0 to 112.7 | +2.1 % to +24.6 % | 1.77 to 2.45 | 92.0 to 120.5 | +2.0 % to +33.3 % |
| Prose | 1.74 to 1.80 | 91.1 to 93.9 | +0.8 % to +3.7 % | 1.74 to 1.82 | 91.2 to 94.3 | +0.9 % to +4.2 % |
| Prose, edited | 2.71 to 3.69 | 138.2 to 185.7 | +52.7 % to +105.1 % | 3.47 to 6.51 | 162.6 to 274.9 | +79.7 % to +203.6 % |
| Geometric mean | | 128.7 | +42.4 % | | 150.1 | +66.0 % |

The gate comes to 122.9 and 141.4 tok/s in the geometric mean, and is behind the hybrid drafter in every
scenario.

### 4.4 With other tokenizers

Tokens per step at every match with K ≤ 7 `[MEASURED-CPU-REPLAY]`, and the geometric mean of the hybrid
drafter's tok/s `[ESTIMATE]`:

| Tokenizer | Code | JSON | RAG | Prose | Prose, edited | tok/s, K ≤ 3 | tok/s, K ≤ 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pieces` | 1.46 to 6.80 | 2.22 to 3.33 | 1.16 to 1.66 | 1.06 to 1.21 | 2.55 to 5.81 | 137.5 | 160.5 |
| `tekken` | 1.50 to 6.86 | 2.31 to 3.64 | 1.20 to 1.69 | 1.08 to 1.24 | 2.62 to 5.88 | 138.7 | 162.6 |
| `tiny` | 2.67 to 7.37 | 3.68 to 5.17 | 1.81 to 2.12 | 1.40 to 1.79 | 3.61 to 6.59 | 149.2 | 182.3 |

`pieces` comes within 1.3 % of the real vocabulary, so it will do where the checkpoint's file is not at hand.
`tiny` splits the same text into 2.4 to 3.6 times as many tokens, so its copies are longer. Its figures are
an upper bracket, not a throughput.

## 5. Tuning the lookup drafter

Every figure of this section is a geometric mean over the 17 scenarios, from `tune_lookup`. Tokens per step "at
every match" say what a setting finds, tokens per second of the hybrid drafter what that is worth beside the
simulated MTP drafter.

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
  index measures, at 99.57 % of the 6,098,211 positions of the emitted text. With 32 occurrences examined per
  order instead of 8 it is 99.93 %.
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
| 1, 2, 4, 8 | 3,407,872 | 2.135 | 2.712 | 138.7 | 162.6 |
| **1, 2, 4** | 2,621,440 | 2.135 | 2.712 | 138.7 | 162.6 |
| 1, 3, 8 | 2,621,440 | 2.130 | 2.704 | 138.8 | 162.7 |
| 2, 4, 8 | 2,621,440 | 1.994 | 2.485 | 138.0 | 161.5 |
| 2, 4, 8, 16 | 3,407,872 | 1.994 | 2.485 | 138.0 | 161.5 |
| 2 | 1,048,576 | 1.994 | 2.484 | 138.0 | 161.6 |
| 3, 5, 8 | 2,621,440 | 1.869 | 2.279 | 137.3 | 160.0 |
| 4, 8 | 1,835,008 | 1.780 | 2.141 | 136.7 | 158.8 |
| 8 | 1,048,576 | 1.587 | 1.846 | 133.8 | 153.8 |

- **Single tokens are worth matching** to a drafter that weighs its drafts: 0.5 % and 0.7 % against starting at
  two tokens. The three sets that start at 1 are within 0.1 tok/s of each other.
- **A fourth order finds nothing.** A search compares every occurrence it examines token by token, so a longer
  order only decides which ones it looks at first. Orders 1, 2 and 4 do what 1, 2, 4 and 8 do in 2.6 MB instead
  of 3.4 MB. They are the default; before it was 2, 4 and 8.
- **Starting at 4 or 8 tokens loses** 1.4 % and 3.5 % with K ≤ 3, 2.3 % and 5.4 % with K ≤ 7.

A drafter that does not weigh its drafts needs a threshold instead. `LookupDrafter` with the fixed policy, every
window as deep as it may be, beside the MTP drafter at its mean:

| Shortest match | K ≤ 3: tokens per step `[MEASURED-CPU-REPLAY]` | tok/s `[ESTIMATE]` | K ≤ 7: tokens per step | tok/s |
|---:|---:|---:|---:|---:|
| 1 | 2.135 | 111.5 | 2.712 | 117.0 |
| 2 | 1.994 | 121.1 | 2.485 | 133.6 |
| 3 | 1.867 | 129.0 | 2.277 | 146.0 |
| 4 | 1.780 | 131.8 | 2.141 | 150.9 |
| 6 | 1.658 | 131.7 | 1.956 | 151.1 |
| 8 | 1.587 | 131.0 | 1.846 | 149.4 |
| 12 | 1.494 | 128.6 | 1.706 | 145.0 |

Four to six tokens are best, and come close to the gate, which weighs drafts by the length of the match (132.6
and 152.7). `LookupDrafter` keeps its threshold of 2 (`with_min_match` sets another): the engine's tests hold it
to its drafts, and the hybrid drafter is ahead of it at any threshold.

### 5.3 How far a search goes

| Occurrences per order | Examined per search `[MEASURED-CPU-REPLAY]` | Hybrid, K ≤ 3: tok/s `[ESTIMATE]` | K ≤ 7 |
|---:|---:|---:|---:|
| 1 | 0.72 | 138.0 | 161.0 |
| 2 | 1.23 | 138.5 | 162.3 |
| 4 | 2.00 | 138.7 | 162.6 |
| 8 | 3.11 | 138.7 | 162.6 |
| 16 | 4.62 | 138.7 | 162.6 |
| 32 | 6.52 | 138.7 | 162.5 |
| 1,024 | 14.57 | 138.7 | 162.5 |

Four occurrences per order find what there is to find; the default of 8 leaves a margin. The bound matters for
the worst case, not for the mean: of a token that occurred ten thousand times it examines eight occurrences per
order. How long a match is measured (16 to 255 tokens, 64 by default) makes no difference of 0.1 tok/s.

### 5.4 What a draft is weighed by, and where its rate starts

The hybrid drafter expects of every draft the acceptance that drafts of its kind had so far
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3.3). Length and agreement alone, and what two more observations add:

| Drafts are weighed by | Hybrid, K ≤ 3: tok/s `[ESTIMATE]` | K ≤ 7 |
|---|---:|---:|
| Length and agreement | 138.4 | 160.9 |
| and the marks | 138.6 | 162.0 |
| and copies that broke | 138.4 | 161.2 |
| and both | 138.7 | 162.6 |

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
| By the length of the match alone | 138.7 | 162.8 | 136.9 | 159.5 |
| The rates of this corpus, as built | 138.7 | 162.6 | 138.3 | 161.8 |
| Its rates on the other kinds of text | 138.7 | 162.6 | 138.2 | 161.6 |

Fitted without the kind of text they are used on, the priors do as well, so they are not fitted to this corpus in
particular. As built they were counted with 32 occurrences examined per order. Counted with today's 8 they would
move no scenario by more than 0.2 tok/s, so they were left as they are.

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
| Right behind the token that broke a copy | new | 0.18 | | | | | | | 137,810 |
| Right behind the token that broke a copy | copied | 0.23 | | | | | | | 110,468 |
| Right behind the token that broke a copy | changed | 0.22 | | | | | | | 81,725 |
| Copy taken up again | new | – | 0.54 | 0.57 | 0.59 | 0.85 | 0.40 | – | 23,928 |
| Copy taken up again | copied | – | 0.58 | 0.67 | 0.83 | 0.93 | 0.93 | – | 22,124 |
| Copy taken up again | changed | – | 0.28 | 0.39 | 0.38 | 0.51 | 0.59 | – | 15,285 |

## 6. Shapes of a window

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
| Code | 151.1 | 151.6 (+0.3 %) | 151.7 (+0.4 %) | 2 %, 27 % | 188.4 | 189.4 (+0.6 %) | 190.0 (+0.9 %) | 10 %, 37 % |
| JSON | 145.6 | 146.1 (+0.4 %) | 146.2 (+0.4 %) | 2 %, 29 % | 171.7 | 172.8 (+0.7 %) | 173.2 (+0.9 %) | 14 %, 28 % |
| RAG | 113.0 | 113.4 (+0.3 %) | 113.6 (+0.5 %) | 10 %, 26 % | 116.1 | 116.7 (+0.5 %) | 117.3 (+1.0 %) | 23 %, 34 % |
| Prose | 107.5 | 107.7 (+0.2 %) | 107.8 (+0.3 %) | 10 %, 26 % | 107.8 | 108.2 (+0.3 %) | 108.3 (+0.5 %) | 23 %, 31 % |
| Prose, edited | 167.5 | 167.8 (+0.2 %) | 167.9 (+0.2 %) | 1 %, 37 % | 223.8 | 224.6 (+0.4 %) | 225.1 (+0.6 %) | 4 %, 44 % |
| **All** | 138.7 | 139.1 (+0.3 %) | 139.2 (+0.4 %) | 4 %, 28 % | 162.6 | 163.4 (+0.5 %) | 163.9 (+0.8 %) | 14 %, 35 % |

"Branch, saved by it" is the share of the windows of host drafts that branch, and of those the share in which the
branch held and the first chain did not.

- **Most of the gain needs no branch.** Joined chains have 0.3 % and 0.5 % of the 0.4 % and 0.8 % of trees. The
  figures are the same over six sets of draws, to 0.1 points.
- **Without the MTP drafter there is nothing to gain**: joined chains make what chains do, and trees 0.1 % less
  with K ≤ 3 and 0.3 % less with K ≤ 7. The branches that looked worth their rows were not.
- **Free jumps change nothing**: at 0 instead of 0.11 ms per row that does not follow its parent, the gains are
  the same to 0.1 points. It is acceptance that is missing, not speed.

This is no case for tree kernels. For [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md) E-S4 it is the
estimate to beat: a real MTP drafter's errors have to fall where the lookup drafter is right more often than
these do.

## 7. Batches

### 7.1 What is replayed

Concurrent streams, each with a request of its own and all of them in every step (`replay_batch`). A stream whose
request ends takes the next one at once. Steps are counted while every stream is busy; prefill is left out. The
requests are those of §2.4, one of every scenario in turn, cut at 384 emitted tokens: 408 of them, or 160 to 162
of one kind of text. A drafter starts over with every request, as the pool gives it out
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.6).

| In the tables | Who picks the windows |
|---|---|
| MTP, K = 2 and K = 1 | Every stream verifies the MTP drafts at hand, two or one, and as many are made for the next step. Main's loop makes two for up to three streams and one for more (`4546809`). |
| Uncoordinated | Every stream's hybrid drafter fills its window as it does when it is alone, up to 7 drafts. A program pads its windows to the deepest, and makes two MTP drafts for each of its streams. |
| Uniform | The coordinator, with programs whose windows are all as deep, as main builds them. |
| Ragged | The coordinator, with programs that hold the rows their windows ask for and no padding. No kernel does this today. |

Programs hold up to 8 entries and 24 rows, main's bounds, and windows of up to 8 rows, where main has 3 (§7.4). A
step's time is that of one of two models `[ESTIMATE]`:

- **The step model** of §2.2, with rows of other streams for those of one window. A program reads the trunk's
  weights once.
- **The device's line**: 11.4 ms for a pass over the weights, 1.74 ms for every row and 2.1 ms for a program of
  more than one stream, MTP drafts and the state of an entry as in the step model. It is fitted to the steps main
  has timed: 18.45 ms at c1 (`b809f2a`), and those of 2 to 8 streams with none, one or two MTP drafts each
  (`4546809`), none of which it misses by more than 4 %. A row costs more than in the step model, so drafts have to
  be better to pay.

Where the two part, the line is the one to go by: for eight streams with two MTP drafts each the step model has
38.2 ms, and main measured 59.1.

### 7.2 All kinds of text

Tokens per second of all streams together, with the difference from the better of the two MTP columns. On the step
model `[ESTIMATE]`:

| Streams | MTP, K = 2 | MTP, K = 1 | Uncoordinated | Uniform | Ragged |
|---|---:|---:|---:|---:|---:|
| 1 | 106.3 | 98.0 | 152.8 | 155.4 (+46.2 %) | 155.4 (+46.2 %) |
| 2 | 171.4 | 162.8 | 231.5 | 235.9 (+37.6 %) | 245.6 (+43.2 %) |
| 4 | 268.2 | 256.5 | 261.7 | 343.4 (+28.0 %) | 380.5 (+41.9 %) |
| 8 | 429.1 | 400.5 | 280.5 | 493.6 (+15.0 %) | 553.9 (+29.1 %) |
| 16 | 429.2 | 400.5 | 280.8 | 506.1 (+17.9 %) | 549.8 (+28.1 %) |

On the device's line `[ESTIMATE]`:

| Streams | MTP, K = 2 | MTP, K = 1 | Uncoordinated | Uniform | Ragged |
|---|---:|---:|---:|---:|---:|
| 1 | 111.2 | 103.9 | 154.4 | 157.5 (+41.7 %) | 157.5 (+41.7 %) |
| 2 | 156.4 | 151.7 | 189.1 | 197.7 (+26.4 %) | 212.2 (+35.7 %) |
| 4 | 219.1 | 225.7 | 200.2 | 258.9 (+14.7 %) | 290.3 (+28.6 %) |
| 8 | 275.2 | 299.4 | 203.9 | 327.5 (+9.4 %) | 356.9 (+19.2 %) |
| 16 | 275.2 | 299.4 | 204.6 | 339.1 (+13.3 %) | 356.3 (+19.0 %) |

What the coordinator's steps run, on the device's line `[ESTIMATE]`:

| Streams | Packing | Step, ms | With MTP alone | Tokens per stream | With MTP alone | Programs | Rows per stream | Windows of lookup drafts | Accepted | MTP drafts accepted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | uniform | 20.3 | 18.4 | 3.20 | 2.05 | 1.00 | 4.22 | 38 % | 78 % | 50 % |
| 1 | ragged | 20.3 | 18.4 | 3.20 | 2.05 | 1.00 | 4.22 | 38 % | 78 % | 50 % |
| 2 | uniform | 28.8 | 26.2 | 2.85 | 2.05 | 1.07 | 3.72 | 44 % | 78 % | 53 % |
| 2 | ragged | 28.4 | 26.2 | 3.01 | 2.05 | 1.00 | 3.79 | 40 % | 82 % | 52 % |
| 4 | uniform | 33.2 | 29.2 | 2.15 | 1.65 | 1.00 | 2.57 | 53 % | 84 % | 60 % |
| 4 | ragged | 37.0 | 29.2 | 2.69 | 1.65 | 1.00 | 3.12 | 41 % | 87 % | 60 % |
| 8 | uniform | 45.8 | 44.1 | 1.88 | 1.65 | 1.01 | 2.12 | 58 % | 92 % | 60 % |
| 8 | ragged | 53.8 | 44.1 | 2.40 | 1.65 | 1.00 | 2.70 | 42 % | 91 % | 59 % |
| 16 | uniform | 99.6 | 88.1 | 2.11 | 1.65 | 2.00 | 2.41 | 55 % | 88 % | 60 % |
| 16 | ragged | 106.6 | 88.1 | 2.37 | 1.65 | 2.00 | 2.66 | 42 % | 92 % | 59 % |

- **Alone, a stream gains most** (42 % to 46 %): its drafts share a pass over the weights that a batch shares
  already.
- **Uncoordinated drafters lose to MTP drafts from four streams on**, by 2 % and 11 % at 4 and by 35 % and 32 %
  at 8 (step model, device's line). A program pads its windows to the deepest, so a stream with 7 drafts leaves
  its program room for two others.
- **Steps get longer, by less than they bring.** At 8 streams one takes 45.8 ms with uniform windows and 53.8 ms
  with ragged ones, against 44.1 ms with one MTP draft for everyone. It gives a stream 1.88 and 2.40 tokens,
  against 1.65.
- **Streams beyond a program take another one**: 16 streams need two passes over the weights and make hardly
  more than 8.
- **One MTP draft beats two from four streams on.** On the device's line it makes 3 % more at 4 and 9 % more at 8.
  Main measured 3 % and 10 %, and drafts that way since (`4546809`). The step model has it the other way round, 4 %
  and 7 % less.
- **The MTP columns are close to what main measured**, on the device's line: 219 and 226 tok/s at 4 streams with
  two drafts and one, 275 and 299 at 8, against 219 and 227, 272 and 300 (`4546809`, on other prompts). At 2
  streams with two drafts it is 156 against 166. Since the line is fitted to main's steps, this speaks for the
  simulated MTP drafter: it makes 2.05 and 1.65 tokens per step, the real one made 2.06 and 1.69.

Over six sets of draws (`--seed`) the differences move by 0.3 points (1σ) or less over all text, and by less than
0.5 for any kind of it.

### 7.3 By kind of text

Eight streams, all of one kind, against the better of the two MTP columns `[ESTIMATE]`:

| Kind of text | Step model: MTP | Uniform | Ragged | Device's line: MTP | Uniform | Ragged |
|---|---:|---:|---:|---:|---:|---:|
| Code | 430.5 | 516.5 (+20.0 %) | 593.5 (+37.9 %) | 299.8 | 338.6 (+13.0 %) | 378.1 (+26.1 %) |
| JSON | 430.5 | 517.0 (+20.1 %) | 554.4 (+28.8 %) | 300.1 | 333.2 (+11.0 %) | 353.9 (+17.9 %) |
| RAG | 427.3 | 445.5 (+4.3 %) | 457.9 (+7.2 %) | 299.6 | 307.0 (+2.5 %) | 314.6 (+5.0 %) |
| Prose | 430.8 | 432.7 (+0.4 %) | 432.8 (+0.5 %) | 299.4 | 300.6 (+0.4 %) | 301.6 (+0.7 %) |
| Prose, edited | 429.3 | 575.6 (+34.1 %) | 627.7 (+46.2 %) | 299.2 | 367.0 (+22.7 %) | 402.9 (+34.7 %) |

### 7.4 What the backend's bounds are worth

**The rows of a window**, in uniform programs: tokens per second, with the difference from the better of the two
MTP columns of §7.2 `[ESTIMATE]`. Main runs windows of 3 rows today. Windows of 4 take a longer state ring and
device tests, windows of 8 a kernel as well ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1).

| Streams | Step model: windows of 3 rows | 4 rows | 8 rows | Device's line: windows of 3 rows | 4 rows | 8 rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 126.5 (+19.0 %) | 136.9 (+28.8 %) | 155.4 (+46.2 %) | 132.4 (+19.1 %) | 142.2 (+27.9 %) | 157.5 (+41.7 %) |
| 2 | 200.5 (+16.9 %) | 212.1 (+23.7 %) | 235.9 (+37.6 %) | 182.2 (+16.5 %) | 189.5 (+21.1 %) | 197.7 (+26.4 %) |
| 4 | 308.0 (+14.8 %) | 322.9 (+20.4 %) | 343.4 (+28.0 %) | 254.8 (+12.9 %) | 257.5 (+14.1 %) | 258.9 (+14.7 %) |
| 8 | 493.6 (+15.0 %) | 493.6 (+15.0 %) | 493.6 (+15.0 %) | 327.6 (+9.4 %) | 327.6 (+9.4 %) | 327.5 (+9.4 %) |
| 16 | 504.5 (+17.5 %) | 506.1 (+17.9 %) | 506.1 (+17.9 %) | 340.0 (+13.6 %) | 339.5 (+13.4 %) | 339.1 (+13.3 %) |

- **From eight streams on, 3 rows are enough**: a program has three for each of its entries anyway. So all of the
  gain is there with the kernels and the state ring main has.
- **At four streams** windows of 3 rows lose 10 % and 1.6 % (step model, device's line) against windows of 8, and
  windows of 4 rows 6 % and 0.5 %.
- **Alone, a stream uses the room.** With windows of 3 rows it loses 19 % and 16 %, with windows of 4 rows 12 %
  and 10 %.

**The bounds of a program**, with windows of up to 8 rows `[ESTIMATE]`. Main has 8 entries and 24 rows.

| Streams | Packing | Step model: as above | Any number of rows | 16 entries | Device's line: as above | Any number of rows | 16 entries |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | uniform | 343.4 | 343.1 | 343.4 | 258.9 | 258.9 | 258.9 |
| 4 | ragged | 380.5 | 380.3 | 380.5 | 290.3 | 290.3 | 290.3 |
| 8 | uniform | 493.6 | 493.9 | 493.6 | 327.5 | 327.5 | 327.5 |
| 8 | ragged | 553.9 | 553.5 | 553.9 | 356.9 | 357.1 | 356.9 |
| 16 | uniform | 506.1 | 506.0 | 554.1 | 339.1 | 339.2 | 365.0 |
| 16 | ragged | 549.8 | 550.1 | 593.9 | 356.3 | 356.5 | 397.3 |

- **More than 24 rows are worth nothing**, since they take another pass over the weights.
- **Ragged programs** would add 11 % and 12 % to uniform ones at 4 streams, and 12 % and 9 % at 8. With windows of
  4 rows it would be 5 % and 8 % at 4 streams, and 8 % and 7 % at 8.
- **16 entries** would add 8 % to 12 % at 16 streams.

## 8. What this says, and what it does not

**What it says:**

- **Lookup drafts need a price.** Drafted at every match, they cost new code 17 % to 20 % and prose 23 % to 29 %
  against the MTP drafter alone, because a lookup window takes the step away from the MTP drafter `[ESTIMATE]`.
  The hybrid drafter gives those steps back: it runs lookup drafts in 1.9 % to 9.9 % of the steps of prose and
  in 21 % to 24 % of those of new code (K ≤ 7).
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
- **The output format matters.** The commits written as whole files run at 258.4 tok/s, as search-and-replace
  blocks at 166.8 (K ≤ 7). The blocks still finish first: they take 0.29 of the tokens.
- **In a batch, rows are what streams compete for.** The same drafts are worth less beside others, and who gets
  the rows has to be decided for all of them at once (§7).

**What it does not say:**

- **Teacher-forced is not served.** A continuation written by a person or an agent stands in for the model's.
  For edits, renames and revisions, a correct answer has to reproduce the unchanged text, so the copied part is
  what any correct model emits `[ASSUMPTION]`. For new code and prose, a model's continuation may repeat its
  context more or less than the file does. Token ids of served requests are still owed
  ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §10.3, item 1).
- **The MTP drafter here does not read the text.** The real one is likely better where the text is predictable,
  which is where lookup drafts hold too, and worse on what is left `[ASSUMPTION]`. Then lookup gains less than
  these tables say, and branches and joined chains too. Only a run on the device can tell: E-S2 of
  [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md).
- **No step with lookup drafts has been timed.** The times of one stream (§4 to §6) are the step model's, which has
  19.31 ms for the step with two MTP drafts where main takes 18.45 (`b809f2a`). The device's line of §7 is fitted
  to fourteen steps of main's, none with more than 3 rows a stream, and drawn out from there. Windows of 4 rows,
  the MTP block's KV rows in a step of lookup drafts and MTP drafts on demand have not run on a device.
- **One repository.** 95 of its 96 non-merge commits are co-authored by a coding model, over two days, in one
  style. Another code base may repeat less.
- **The chat turns are templated.** Their framing sentences and the edits they ask for are fixed forms, which
  flatters lookup on the template text. They show the shape of each kind of turn, not how often it occurs in a
  workload. The geometric means weigh every scenario alike for the same reason: they compare drafters, they do
  not predict a server. The batches of §7 mix the scenarios evenly, which no server's traffic does.
- **One Spark.** TP = 2 changes every step time.

## 9. Reproduce

```text
# §3 and §4.1, and K ≤ 3 and K ≤ 7 of §4.2
cargo run --release -p sparkplug-spec --example replay_corpus -- --rev d2bea75 --tekken path/to/tekken.json
# §4.3
cargo run --release -p sparkplug-spec --example replay_corpus -- --rev d2bea75 --tekken path/to/tekken.json --mtp 0.5205,0.4342
# K ≤ 2 of §4.2
cargo run --release -p sparkplug-spec --example replay_corpus -- --rev d2bea75 --tekken path/to/tekken.json --k 2
# pieces and tiny of §4.4
cargo run --release -p sparkplug-spec --example replay_corpus -- --rev d2bea75
# §5
cargo run --release -p sparkplug-spec --example tune_lookup -- --rev d2bea75 --tekken path/to/tekken.json
# §6
cargo run --release -p sparkplug-spec --example replay_shapes -- --rev d2bea75 --tekken path/to/tekken.json
# §7
cargo run --release -p sparkplug-spec --example replay_batch -- --rev d2bea75 --tekken path/to/tekken.json
```

All four take:

- `--rev REV` (default `HEAD`);
- `--tekken PATH`: a `tekken.json`, in place of `pieces` and `tiny`.

`--seed N` draws the simulated MTP drafter anew in all but `tune_lookup`. `replay_corpus` also takes:

- `--k 1..7` (default 7): the longer of the two window limits; the other is 3, or `--k` where that is less;
- `--mtp A1,A2`: the simulated acceptance of the first MTP draft, and of the second where the first is right;
- `--only SCENARIO`;
- `--conversations N`: sequences of each scenario that is drawn (default 64).

The other three take `--threads N` (default 8). A run prints its tables as Markdown and the same ones every time.
It reads the corpus with `git` from the current repository. `replay_corpus` uses one thread and takes 8 to 12 s
with `--tekken`, `tune_lookup` about 20 s and the other two about 10 s, on a machine that was doing other work
`[MEASURED: time]`.

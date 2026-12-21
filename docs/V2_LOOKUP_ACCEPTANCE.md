# sparkplug — Lookup acceptance on this repository's text

How often the lookup drafter's drafts ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §3) would be accepted on
real text: the sources and documents of this repository, the edits of its history, and chat and code
turns built from them. `crates/sparkplug-spec/examples/replay_corpus.rs` measures it on the CPU,
through the `LookupDrafter` that the engine runs as its host drafter
([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1): the same queries in the same order, the same drafts and
the same feedback. No model and no device are involved.

Tags are as in [SPEC.md](SPEC.md). Every acceptance figure is
`[MEASURED: replay_corpus, revision 48d6638d2fa5, teacher-forced]`, with the tokenizer named in its
table. Every tokens-per-second figure is `[ESTIMATE]`: the step model of
[V2_SPEC_TREE.md](V2_SPEC_TREE.md) §2 applied to the measured acceptance. The text is teacher-forced
(§2.1), so these are the acceptance rates of a model that emits exactly this text.

## 1. Summary

Pieces tokenizer (§2.3), at most 7 drafts per step:

- **Output that copies its prompt.** Edits that rewrite a whole file, renames, and revisions of an
  earlier answer: drafts are accepted 0.77 to 0.95 of the time, with 4.93 to 6.68 tokens per step
  (mean_a).
- **Partial copies.** Edits written as search-and-replace blocks, and templated unit tests: 0.42 to
  0.50, with mean_a 2.46 to 2.53.
- **Quoting answers.** Answers that quote the documents in their prompt: 0.317, with mean_a 1.61.
- **New code and prose.** Writing a file from its first quarter: 0.164 and 1.45 for Rust, 0.073 and
  1.18 for Markdown. With the other files of its directory in the prompt, code reaches mean_a 1.55.
- **Lookup must not displace a better MTP step.** In the engine, a lookup proposal takes the step
  away from the MTP drafter (106.4 tok/s alone `[ESTIMATE]`). Drafting at every match then costs
  throughput on new text `[ESTIMATE]`: 12.0 % on new code (93.6 tok/s) and 24.8 % on prose (80.0).
  With `LookupDrafter::economic_over`, a chain is drafted only when it beats an MTP step. No scenario
  then falls below the MTP drafter alone `[ESTIMATE]`: +0.3 % on prose, +4.9 % on new code, +24.0 %
  on quoting answers, +47.0 % on templated tests, +47.5 % to +59.7 % on search-and-replace edits, and
  +134.9 % to +176.1 % where the output copies its prompt.
- **The MTP drafter on demand is still owed** ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1). As built, a
  lookup window drafts nothing with MTP. The step after a run of lookup windows therefore has no MTP
  drafts at hand, and emits one token while it drafts for the next step. That trims the gains
  `[ESTIMATE]`: +1.7 % on new code, +21.4 % on quoting answers, +36.4 % on templated tests, +40.0 % to
  +53.9 % on search-and-replace edits, +130.2 % to +173.5 % on copies. Prose loses 0.4 %.
- **A batch of two (K ≤ 3)** keeps most of the gain where acceptance is moderate. Where copies are
  long it costs a third or more: whole-file edits fall from mean_a 4.93 to 3.18, and renames from 6.28
  to 3.58.

## 2. Method

### 2.1 Teacher forcing

Under the equality rule, a draft is accepted exactly when it is the token the trunk emits at its
position ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §5.1). Sampling is keyed by position, so this holds at
any temperature: the engine's host windows emit the K = 0 sequence, seeded sampling included
(`crates/sparkplug-models/tests/lookup.rs`, H-5).

The replay walks each sequence step by step. The text after the prompt stands in for what the model
emits. This gives the acceptance of a model that emits that text. It cannot say whether a model would
emit it (§5).

### 2.2 The drafter and its policies

Each policy runs one `LookupDrafter` over a scenario's sequences in turn, as one engine slot serves its
requests:

- **Index:** the default `LookupConfig`, 65,536 tokens with n-gram orders 2, 4 and 8 (2,621,440 B).
  `begin(prompt)` starts it afresh for each sequence.
- **Calibration:** carries over from one sequence to the next.
- **Each step:** `propose` into the room of the step (at most K, and one less than the tokens left),
  verify against the recorded tokens, `observe`, then `extend` with the accepted drafts and the bonus
  token.

| Policy | Drafts |
|---|---|
| Fixed, K ≤ 7 | the whole chain of the longest match, up to 7, whenever the suffix has a match |
| Fixed, K ≤ 3 | the same, up to 3: what `host_k_for_batch` leaves a slot in a batch of two |
| Economic | the prefix of the chain that maximises tokens per second under the step model, against a plain step (70.5 tok/s) |
| Economic over MTP | the same against an MTP step: 2.054 tokens per 19.31 ms, 106.4 tok/s ([SPEC.md](SPEC.md) §4.3, live acceptance). Each lookup step is also charged the 0.85 ms the MTP block spends keeping its KV rows ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1). This is `LookupDrafter::economic_over`. |

### 2.3 Tokenizers

| Name | What | Bytes per token here |
|---|---|---:|
| `pieces` | The Tekken split pattern (`sparkplug_format::tekken::TEKKEN_PATTERN`), with each distinct piece interned as one token. Tekken encodes each piece on its own, so no Tekken token crosses a piece. This is the coarsest tokenization the real vocabulary could produce. | 3.55 to 3.86 |
| `tiny` | The 512-token BPE of the tiny fixture (`sparkplug_format::fixture`), over the same pattern. Close to bytes. | 1.16 to 1.36 |
| `tekken` | `--tekken PATH`: a `tekken.json`. Not run: the checkpoint's file is outside this worktree. | – |

The checkpoint's vocabulary has 262,144 tokens ([SPEC.md](SPEC.md) §3). It splits some pieces into
several tokens, so its figures lie between those of `pieces` and `tiny`, expected nearer `pieces`
`[UNVERIFIED]`. `pieces` is the figure this document quotes. The tokens per second in each table count
that table's own tokens. Only `pieces` approximates the model's tokens.

### 2.4 Corpus and scenarios

Revision `48d6638d2fa5` (`git ls-tree`, `git show`, `git log`; reproducible with `--rev`):

- 218 `.rs` files under `crates/` (3,107,139 B);
- 24 `.md` files under `docs/` (683,227 B);
- 265 modifications of such files by the revision's 66 non-merge commits.

The edit and chat scenarios wrap their prompts in `[INST] … [/INST]`. The synthetic scenarios (the
last four) use 64 sequences each, drawn with fixed `SplitMix64` seeds.

| Scenario | Prompt | Output |
|---|---|---|
| `file-rs` | the first quarter of a `.rs` file (at least 64 tokens) | the rest of the file |
| `file-rs-dir` | the other `.rs` files of its directory (up to 48 KiB), then the first quarter | the rest of the file |
| `file-md` | the first quarter of a `.md` file | the rest of the file |
| `edit-rs`, `edit-md` | the file before a commit, its path and the commit's subject | the file after the commit, whole |
| `blocks-rs`, `blocks-md` | the same | each hunk of the commit's diff (3 lines of context) as a search block of the lines before it and a replace block of the lines after |
| `chat-quote` | six paragraphs from up to three documents | four sentences from other documents, each followed by a quote of 120 to 500 bytes from the prompt's paragraphs |
| `chat-rename` | 20 to 119 consecutive lines of a `.rs` file and an instruction to rename an identifier that occurs at least 3 times | the lines with the identifier renamed, in a sentence of framing |
| `chat-follow-up` | a first turn that shows such lines, then an instruction to make the functions public with doc comments | the lines with each `fn` made `pub fn` behind a one-line doc comment |
| `code-tests` | such lines and an instruction to test each function | a test module from a template, one test per function |

## 3. Acceptance `[MEASURED]`

**Columns:**

- **Next token:** how often the suffix has a match at a position, and how often the first draft of
  that match is the next token. Position by position, whatever K is.
- **Coverage:** the share of steps that ran lookup drafts.
- **Acceptance:** accepted ÷ drafted.
- **mean_a:** tokens per step, the bonus token included, over the whole scenario.
- **p10, p50, p90:** quantiles of mean_a sequence by sequence.

Every column except the last is Fixed, K ≤ 7.

### 3.1 Tokenizer `pieces`

| Scenario | Sequences | Prompt tokens | Emitted | Next token: matched | Right when matched | Coverage | Acceptance | mean_a | p10 / p50 / p90 | mean_a at K ≤ 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `file-rs` | 218 | 208,141 | 624,751 | 58.5 % | 55.3 % | 39.6 % | 0.164 | 1.454 | 1.18 / 1.38 / 1.61 | 1.391 |
| `file-rs-dir` | 218 | 2,541,234 | 626,179 | 68.3 % | 53.9 % | 50.8 % | 0.155 | 1.552 | 1.29 / 1.51 / 1.75 | 1.472 |
| `file-md` | 24 | 46,217 | 138,683 | 44.1 % | 34.4 % | 34.2 % | 0.073 | 1.176 | 1.04 / 1.12 / 1.23 | 1.163 |
| `edit-rs` | 216 | 834,226 | 936,986 | 94.6 % | 95.7 % | 73.1 % | 0.767 | 4.926 | 2.77 / 6.52 / 7.78 | 3.175 |
| `edit-md` | 49 | 433,670 | 461,769 | 95.7 % | 97.2 % | 76.8 % | 0.828 | 5.447 | 3.12 / 5.95 / 7.69 | 3.343 |
| `blocks-rs` | 216 | 834,226 | 289,258 | 81.1 % | 82.5 % | 52.2 % | 0.419 | 2.528 | 1.90 / 3.15 / 4.89 | 2.102 |
| `blocks-md` | 49 | 433,670 | 103,676 | 80.1 % | 84.5 % | 49.9 % | 0.436 | 2.521 | 1.67 / 2.58 / 4.85 | 2.092 |
| `chat-quote` | 64 | 83,312 | 48,194 | 54.8 % | 75.7 % | 27.4 % | 0.317 | 1.607 | 1.35 / 1.60 / 1.98 | 1.489 |
| `chat-rename` | 64 | 47,299 | 46,518 | 97.5 % | 98.0 % | 84.6 % | 0.893 | 6.283 | 5.05 / 6.16 / 6.93 | 3.584 |
| `chat-follow-up` | 64 | 47,678 | 46,520 | 97.9 % | 99.1 % | 86.0 % | 0.947 | 6.676 | 5.76 / 6.66 / 7.71 | 3.697 |
| `code-tests` | 64 | 54,104 | 12,788 | 76.7 % | 84.7 % | 42.8 % | 0.495 | 2.456 | 1.82 / 2.33 / 3.09 | 2.015 |

**By depth and by match length.**

- **Depth d:** the share of the drafts at depth d that were accepted, along with every draft before
  them.
- **Match length:** conditional acceptance (accepted ÷ tested) by the length of the match the chain
  came from. The number of drafts tested is in parentheses. This is what the calibration learns and
  the economic policies cut by. No match is shorter than the smallest order, 2.

| Scenario | d 1 | d 2 | d 3 | d 4 | d 5 | d 6 | d 7 | match 2 | 3–4 | 5–8 | 9–16 | 17–32 | 33+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `file-rs` | 0.42 | 0.24 | 0.16 | 0.12 | 0.09 | 0.07 | 0.05 | 0.38 (119,489) | 0.52 (115,197) | 0.68 (76,507) | 0.79 (32,290) | 0.86 (10,676) | 0.92 (2,349) |
| `file-rs-dir` | 0.41 | 0.23 | 0.15 | 0.11 | 0.08 | 0.06 | 0.05 | 0.36 (129,606) | 0.50 (139,384) | 0.66 (94,097) | 0.78 (39,087) | 0.85 (12,509) | 0.93 (3,117) |
| `file-md` | 0.27 | 0.11 | 0.06 | 0.03 | 0.02 | 0.01 | 0.01 | 0.24 (32,559) | 0.40 (19,594) | 0.56 (7,033) | 0.70 (1,379) | 0.72 (182) | – |
| `edit-rs` | 0.84 | 0.79 | 0.77 | 0.75 | 0.75 | 0.74 | 0.73 | 0.38 (25,452) | 0.54 (26,972) | 0.75 (22,743) | 0.90 (17,347) | 0.97 (19,384) | 1.00 (671,898) |
| `edit-md` | 0.87 | 0.84 | 0.83 | 0.82 | 0.82 | 0.82 | 0.81 | 0.25 (9,565) | 0.44 (6,369) | 0.77 (3,871) | 0.94 (3,473) | 0.98 (4,673) | 1.00 (361,205) |
| `blocks-rs` | 0.61 | 0.48 | 0.43 | 0.39 | 0.36 | 0.34 | 0.33 | 0.41 (27,847) | 0.59 (31,086) | 0.80 (29,973) | 0.90 (27,098) | 0.96 (29,201) | 0.98 (69,904) |
| `blocks-md` | 0.57 | 0.47 | 0.43 | 0.41 | 0.40 | 0.39 | 0.38 | 0.28 (10,162) | 0.52 (7,321) | 0.84 (5,650) | 0.94 (5,755) | 0.98 (8,126) | 0.99 (38,217) |
| `chat-quote` | 0.50 | 0.38 | 0.32 | 0.29 | 0.27 | 0.24 | 0.23 | 0.33 (5,349) | 0.61 (4,167) | 0.75 (3,184) | 0.93 (2,078) | 0.98 (2,968) | 0.98 (6,789) |
| `chat-rename` | 0.93 | 0.91 | 0.90 | 0.89 | 0.88 | 0.87 | 0.86 | 0.56 (495) | 0.77 (846) | 0.93 (1,532) | 0.97 (2,329) | 0.98 (3,714) | 0.99 (31,068) |
| `chat-follow-up` | 0.97 | 0.96 | 0.95 | 0.94 | 0.94 | 0.93 | 0.93 | 0.69 (364) | 0.78 (595) | 0.93 (790) | 0.98 (1,231) | 1.00 (2,314) | 1.00 (34,663) |
| `code-tests` | 0.70 | 0.57 | 0.54 | 0.52 | 0.42 | 0.37 | 0.35 | 0.73 (1,315) | 0.77 (1,817) | 0.94 (2,483) | 0.84 (2,214) | 0.81 (955) | 0.98 (259) |

### 3.2 Tokenizer `tiny`

The same text in about three times as many tokens. A piece that occurred before is copied token by
token, so matches are longer and the next token more often right:

| Scenario | Sequences | Prompt tokens | Emitted | Next token: matched | Right when matched | Coverage | Acceptance | mean_a | p10 / p50 / p90 | mean_a at K ≤ 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `file-rs` | 218 | 650,883 | 1,952,979 | 91.9 % | 73.2 % | 78.2 % | 0.309 | 2.691 | 1.93 / 2.50 / 3.01 | 2.214 |
| `file-rs-dir` | 218 | 7,841,965 | 1,958,705 | 96.8 % | 73.5 % | 90.4 % | 0.313 | 2.980 | 2.35 / 2.91 / 3.32 | 2.381 |
| `file-md` | 24 | 125,752 | 377,300 | 88.6 % | 50.6 % | 79.8 % | 0.138 | 1.770 | 1.37 / 1.66 / 1.95 | 1.647 |
| `edit-rs` | 216 | 2,688,618 | 3,007,490 | 99.0 % | 96.5 % | 93.7 % | 0.808 | 6.300 | 4.10 / 7.26 / 7.90 | 3.604 |
| `edit-md` | 49 | 1,221,533 | 1,296,907 | 99.3 % | 96.6 % | 95.3 % | 0.800 | 6.337 | 4.12 / 6.79 / 7.83 | 3.616 |
| `blocks-rs` | 216 | 2,688,618 | 945,994 | 96.5 % | 87.7 % | 85.2 % | 0.533 | 4.179 | 3.12 / 4.62 / 6.13 | 2.915 |
| `blocks-md` | 49 | 1,221,533 | 281,521 | 96.4 % | 83.1 % | 87.1 % | 0.419 | 3.555 | 2.41 / 3.72 / 5.64 | 2.653 |
| `chat-quote` | 64 | 224,362 | 126,639 | 83.3 % | 68.1 % | 65.3 % | 0.235 | 2.072 | 1.76 / 2.10 / 2.62 | 1.829 |
| `chat-rename` | 64 | 145,417 | 143,286 | 98.9 % | 98.7 % | 92.1 % | 0.929 | 6.983 | 6.04 / 6.86 / 7.40 | 3.773 |
| `chat-follow-up` | 64 | 148,060 | 144,651 | 99.4 % | 99.0 % | 95.5 % | 0.943 | 7.298 | 6.45 / 7.38 / 7.85 | 3.848 |
| `code-tests` | 64 | 166,049 | 49,926 | 94.0 % | 90.0 % | 75.2 % | 0.598 | 4.129 | 3.03 / 3.86 / 5.03 | 2.840 |

## 4. Tokens per second `[ESTIMATE]`

These figures come from the step model at c1 on one Spark:

- **Plain step:** 14.19 ms with no drafts, 70.5 tok/s. A step with 7 drafts takes 24.05 ms.
- **MTP drafter alone:** 106.4 tok/s, the figure every Δ is against.
- **Lookup steps beside MTP:** each also pays 0.85 ms for the MTP block's KV rows, the bound of
  [V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1.
- **Steps without lookup drafts** are charged as MTP steps of 2.054 tokens in 19.31 ms, as
  `ReplayReport::blended_tok_s` does. This is the engine with the MTP drafter on demand
  ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.1).
- **As built:** the first step without lookup drafts after a step with them (a resume) has no MTP
  drafts at hand. It emits one token in 15.89 ms: a plain step and the two draft steps for the next
  one (`ReplayReport::blended_tok_s_as_built`).

This assumes the MTP drafter does as well on the tokens lookup leaves as it does on average. Only a
run on the device can check that. Measured acceptance, estimated time.

Pieces. The first three columns are tok/s. The next four are "economic over MTP + MTP" with the MTP
drafter on demand, and the last three are the same policy as built:

| Scenario | Lookup alone, fixed | Lookup alone, economic | Fixed lookup + MTP | Coverage | Tokens per lookup step | tok/s | Δ against MTP alone | Resumes per lookup step | tok/s as built | Δ as built |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `file-rs` | 80.4 | 86.7 | 93.6 | 7.7 % | 3.18 | 111.6 | +4.9 % | 0.67 | 108.1 | +1.7 % |
| `file-rs-dir` | 80.9 | 89.0 | 89.9 | 10.4 % | 2.94 | 111.8 | +5.1 % | 0.62 | 107.6 | +1.2 % |
| `file-md` | 66.9 | 75.4 | 80.0 | 1.2 % | 2.47 | 106.6 | +0.3 % | 0.74 | 106.0 | −0.4 % |
| `edit-rs` | 230.2 | 236.5 | 237.5 | 59.3 % | 7.09 | 249.8 | +134.9 % | 0.10 | 244.8 | +130.2 % |
| `edit-md` | 250.3 | 258.6 | 255.7 | 62.4 % | 7.74 | 272.8 | +156.5 % | 0.04 | 270.7 | +154.5 % |
| `blocks-rs` | 130.7 | 135.5 | 144.6 | 34.2 % | 4.81 | 156.9 | +47.5 % | 0.35 | 148.9 | +40.0 % |
| `blocks-md` | 131.9 | 141.3 | 147.1 | 28.0 % | 5.76 | 169.9 | +59.7 % | 0.29 | 163.7 | +53.9 % |
| `chat-quote` | 95.1 | 99.3 | 117.7 | 9.2 % | 5.60 | 131.9 | +24.0 % | 0.39 | 129.2 | +21.4 % |
| `chat-rename` | 278.9 | 278.8 | 279.2 | 78.5 % | 7.45 | 281.4 | +164.5 % | 0.06 | 277.2 | +160.6 % |
| `chat-follow-up` | 294.9 | 295.0 | 294.1 | 81.2 % | 7.71 | 293.7 | +176.1 % | 0.04 | 290.9 | +173.5 % |
| `code-tests` | 133.9 | 133.9 | 153.8 | 27.5 % | 5.12 | 156.4 | +47.0 % | 0.59 | 145.1 | +36.4 % |

`tiny`, with the MTP drafter on demand, gives +3.9 % (`file-md`) to +184.4 % (`chat-follow-up`), and
+31.3 % on `file-rs`. As built it gives −1.4 % to +182.4 %, and +23.4 % on `file-rs`. These count
tiny's tokens as if they were the model's, so they are an upper bracket, not a throughput.

## 5. What this says, and what it does not

**What it says:**

- **The gate is part of the seam.** The engine drafts whatever the host drafter proposes, and a
  proposal takes the step away from the MTP drafter (`HostDrafter::propose`). Requests that also
  speculate with MTP therefore need a drafter whose policy is `economic_over` the MTP rate. A fixed
  policy runs 12 to 25 % below the MTP drafter alone on new code and prose `[ESTIMATE]`. The gate also
  costs a little where copies are near-certain: 293.7 against 294.9 tok/s for the fixed policy alone
  on `chat-follow-up`.
- **The gate does not count resumes.** As built, a resume costs 6.5 ms more than the MTP token it
  replaces (15.89 ms, against 19.31 ÷ 2.054 = 9.40 ms). On prose the gate fires on 1.2 % of steps, and
  0.74 of those steps are followed by a resume, which turns +0.3 % into −0.4 %. The MTP drafter on
  demand removes the resume. A floor that charges resumes is neither built nor measured.
- **Match length is the signal.** Conditional acceptance is 0.24 to 0.73 at a match of 2 tokens and
  0.92 to 1.00 beyond 32 tokens (no `file-md` match is that long). It rises with the length in every
  scenario but `code-tests`, which dips from 0.94 at 5–8 tokens to 0.81 at 17–32, likely where a
  repeat of its template reaches the next function's name. That is what the calibration learns and
  the economic policies use. On new text, depth 7 is accepted 0.05 (code) and 0.01 (prose) of the
  time.
- **Files of the same directory barely help.** They raise mean_a on new code by 0.10 (1.454 to 1.552,
  pieces). More positions have a match (68.3 % against 58.5 %), but the matches are no better
  (53.9 % right against 55.3 %).
- **The output format matters.** One set of commits, written as whole files, gives
  mean_a 4.93. Written as search-and-replace blocks, it gives 2.53. In blocks, the search lines and
  the context lines are copies of the prompt; the replacement lines are not.

**What it does not say:**

- **Teacher-forced is not served.** The human- or agent-written continuation stands in for the
  model's. For edits, renames and revisions, a correct answer has to reproduce the unchanged text, so
  the copied part is what any correct model emits `[ASSUMPTION]`. For new code and prose, a model's
  continuation may repeat its context more or less than the file does. Token ids of served requests
  remain owed ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §10.3).
- **One repository.** 65 of its 66 non-merge commits are co-authored by a coding model, over two
  days, in one style. Another code base may repeat less.
- **The chat turns are templated.** Their framing sentences and the edits they ask for are fixed
  forms, which flatters lookup on the template text. They show the shape of each kind of turn, not its
  frequency in a workload.
- **Not the real vocabulary** (§2.3). `--tekken` with the checkpoint's `tekken.json` would measure it.
- **c1, one Spark.** A batch of two leaves K ≤ 3 (the "mean_a at K ≤ 3" column). At TP = 2, and with
  the MTP block's real cost in a step without draft steps, the tok/s change. Those costs are
  `[UNVERIFIED]` ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §10.3, item 2).

## 6. Reproduce

```text
cargo run --release -p sparkplug-spec --example replay_corpus -- --rev 48d6638
cargo run --release -p sparkplug-spec --example replay_corpus -- --rev 48d6638 --tekken path/to/tekken.json
```

Options:

- `--rev REV` (default `HEAD`);
- `--tekken PATH`;
- `--k 1..7` (default 7);
- `--only SCENARIO`;
- `--conversations N`: sequences per synthetic scenario (default 64).

The run prints the tables of §3 and §4 as Markdown. It reads the corpus with `git` from the current
repository and takes about 9 s in a release build, on one thread `[MEASURED: time]`.

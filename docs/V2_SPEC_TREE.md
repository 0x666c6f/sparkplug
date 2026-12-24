# sparkplug — Draft trees, the lookup drafter and co-routing

What a decode step could draft beyond the two MTP drafts of version 1, what every extra row costs on a
GB10, how such a window is verified, rolled back and routed, and how the windows of several streams share a
step. `crates/sparkplug-spec` is the CPU reference of all of it: a pure-Rust library without dependencies
and without `unsafe`, which allocates nothing after construction. This document is its specification and the
seam to the device (§7).

**What is built**, on the CPU reference backend:

- the engine's windows of lookup drafts (§7.1);
- the hybrid drafter, which says for every window what the text offers beside the drafts of the model's MTP drafter, and how
  likely each draft of it is right (§7.4);
- drafts from what a request says its answer will be, from the first token on (§3.6);
- the plan of a step: which streams share a program, how deep its windows are, and whose drafts are in them (§7.6);
- the step of a draft tree, as the reference and the tests a CUDA lowering is held to (§7.5). The engine
  runs no trees.

**What is built in the crate alone**, tested there and called by no engine yet:

- windows that join the chains of both drafters, or branch between them (§4.5);
- a reader of what runs log about drafts and routes, which says when trees are worth building (§7.8).

None of it has run on a device. `--drafter hybrid` opens it for `sparkplug serve`, `run` and `bench`; until the device has
timed it (§10.3) the default is `mtp`, the MTP drafter alone.
The engine does not depend on the crate: the crate's `engine` feature implements the engine's
`HostDrafter`. The work is sized against a target of **200 tok/s at c1**, which no gate states: M2 asks
for ≥ 110 tok/s ([ROADMAP.md](ROADMAP.md) §5), and the version 2 tracks are in
[ROADMAP.md](ROADMAP.md) §11 and [V2_IDEAS.md](V2_IDEAS.md).

Tags as in [SPEC.md](SPEC.md), plus `[PUBLISHED: source]` as in [V2_IDEAS.md](V2_IDEAS.md). Vocabulary:
[GLOSSARY.md](GLOSSARY.md) and the table below. How to read the numbers:

- **Every figure is `[ESTIMATE]` of the step model** (`step = streamed MB ÷ 225 GB/s + launches × 2.5 µs`,
  [SPEC.md](SPEC.md) §4, with the window as a parameter: §2) unless it carries another tag or its section says that it goes
  by the steps main has timed on the device: §2.6 has those, §4.5, §7.4 and §7.8 count with the lines through them, and §7.6
  and §7.7 with the engine's table ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md#what-a-row-is-worth)). M1 as built runs
  exact decode at 60.9 tok/s where the step model gives 66.1 ([M1_NOTES.md](M1_NOTES.md)).
- **Every figure is pinned**, but for the second table of §7.7. `crates/sparkplug-spec/tests/figures.rs` computes each table
  as printed, and a unit test of the module `hybrid` those of §7.4; the tests are named after the sections.
  `[MEASURED-CPU]` figures are host timings (§9), `[MEASURED-CPU-REPLAY]` ones are counted in a replay, and
  `[MEASURED]` ones come from a device. Figures from elsewhere say so: those of
  [V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md), whose commands print them, and what main or the baseline
  measured, with the commit.
- **Mode tag `speculative`** throughout: every rule of §5 emits the trunk's distribution. The one
  `lossy` option is marked (§6.3).

## Vocabulary this document adds

| Term | Meaning |
|---|---|
| **Lookup drafter** | A drafter that proposes the tokens that followed an earlier occurrence of the current suffix of the token sequence (prompt, then emitted tokens). It streams no weight and launches no kernel. |
| **Hybrid drafter** | The lookup drafter beside the model's MTP drafter: for every window it says what the text offers and how likely each draft is right. Which of the two fills the window, and how deep, the engine decides (§7.6), or the drafter itself where it is asked for a window (§7.4). |
| **MTP drafts on demand** | Drafts the MTP drafter makes behind a step of lookup drafts, in a program of their own, because that step made none. |
| **Mark** | What the longest match had said of a token before the token came: nothing, that token, or another one (§3.3). |
| **Broken copy** | A copy of at least four tokens that the text has left. The rest of it is offered as drafts again (§3.3). |
| **Prediction** | The text a request sends along because it expects its answer to be that, or nearly (§3.6). |
| **Draft** (widened) | A token proposed for a future position by any drafter, not only the MTP drafter. |
| **Draft tree** | The drafts of one window when they are not a single chain: every draft follows row 0 or another draft. |
| **Parent row** | The row whose token a draft follows. Row 0 has none. |
| **Depth** (of a row) | Its distance from row 0: the row stands at position `position + depth`. Never K. |
| **Attention set** | The window rows a row may read: its ancestors and itself. |
| **Jump** | A row whose parent row is not the row before it: a GDP mixer reloads a state there. |
| **Spine**, **branch** | The chain a window is built on, and another chain from the first token on at which it differs (§4.5). |
| **Live row**, **dead row** | A row whose output may be used; a row a budget dropped, and every row below one. |
| **Accepted path** | The rows from row 0 down to the last accepted draft. |
| **Bonus token** | The token sampled at the last row of the accepted path: the last token a step emits and row 0 of the next step. |
| **Confidence** | A drafter's estimate of the probability that a draft is accepted given that its parent row was. |
| **Conditional acceptance** | What confidence estimates, measured: accepted ÷ verified among the drafts whose parent row was accepted. Not the acceptance rate, which is accepted ÷ drafted. |
| **Path probability** | The product of the confidences from row 0 down to a row: the estimated probability that the row is accepted. |
| **Economic K** | The K that maximises tok/s under the step model for given path probabilities. |
| **Co-routing** | Planning the routed-expert reads of all rows of a window in one latent MoE together. |
| **Expert union** | The distinct routed experts the live rows of a window route to in one latent MoE. |
| **Admission order** | The rows by decreasing path probability: the order in which a budget admits them. |
| **Stream** | A request that decodes in the same steps as others. |
| **Entry** | A stream's part of a step program: its window. |
| **Padding** | The rows of an entry behind its own drafts. It has them because all windows of a program are as deep as the deepest (§7.6). |

Four glossary terms are used more widely than the glossary states them. **K** runs to 63 (a window has
at most 64 rows, so that one `u64` holds an attention set). A **window** is row 0 and the rows of a
draft tree. A **rollback** may move KV rows besides truncating the KV arena (§5.4). The **state ring**
lets any accepted path, not only a prefix of the window, become the committed state.

## 1. Summary

- **A row is paid for in routed experts.** The dense trunk and the head are streamed once per step
  whatever the window holds. The fourth row of a window adds 338.9 MB, 303.9 MB of it routed experts,
  and 1.51 ms: it pays for itself only above a path probability of **0.17** at the published operating
  point. Without routed experts the same row would cost 35.0 MB and pay above 0.017 (§2.2). On
  NemoChonk-Nano windows therefore stay short and draft trees narrow.
- **On the device a row costs more than that**: 1.74 or 1.91 ms, by the two fits to the steps main has timed (§2.6). And what
  a draft has to bring in hangs on who shares its program. By the engine's table an MTP draft pays, among streams alike, where
  it is accepted more often than **0.10** of the time for a stream alone, 0.30 for four and **0.39** for eight; a second one
  that is right as often from 0.45, 0.62 and 0.71 on `[ESTIMATE]`. The engine picks K by that, anew for every step (§7.6). On
  edits and JSON the best windows have 7 drafts at 1 stream, 5 at 4, and 2 at 8; on all other text 2 to 4, 1 or 2, and 1
  (§7.7). Those of 4 and 8 streams were replayed with programs of 8 streams and 24 rows, the device's until c533a09.
- **The lookup drafter is the cheapest long draft.** It adds no weight bytes and no launch: a step with
  K lookup drafts is the K = 0 step plus K rows (§2.1). It drafts only what the sequence already holds:
  quoted text, records, tool calls, code.
- **It also drafts what a request says its answer will be** (§3.6), from the first token on. Where the prompt does not have
  the text, that is worth 58 % to 153 % at one stream and 24 % to 47 % at eight `[ESTIMATE]`.
- **Both drafters serve one request** (§7.4). The hybrid drafter says what the text offers and how likely it is right. A
  step goes to lookup drafts only where they beat the MTP drafter's window, each of the two drafts as deep as it pays, and MTP
  drafts are made on demand when a copy ends. The gain is over the MTP drafter alone, one stream, beside a stand-in for it
  that is as good at copies as the baseline's logs have it `[ESTIMATE]` ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §4):

  | Text | MTP alone, tok/s | Up to 3 lookup drafts to a window | Up to 7 |
  |---|---:|---:|---:|
  | This repository's, 17 scenarios | 107.6 to 147.5 | 107.7 to 190.4: +10.5 % in the mean | 107.7 to 268.2: +24.8 % |
  | What the model itself wrote, 7 scenarios | 106.3 to 126.9 | 105.9 to 140.0: +1.6 % | 105.9 to 154.0: +3.7 % |
  | of that, its JSON answers | 126.9 | 140.0: +10.3 % | 154.0: +21.4 % |

  That is the drafter by itself, at the prices of the line (§2.6). Under the engine's plan and by the engine's table a stream
  alone gains 24.5 % and 4.0 %. So E-M2 of ADR-012 says GO for one stream with windows of 4 rows or more, which the device's
  kernels take since 3a718e6. With 3 rows the grounded scenarios gain 4.2 % and the JSON answers 1.8 %, which is no GO. It
  says the same at every price a row may have. `--drafter hybrid` opens the engine with the drafter and windows of 8 rows.
- **The depth and the shape of a window are picked anew every step** (§4.5): by what is known of each draft
  before it is verified, and by what its row costs. Chains that join the drafts of both drafters gain 0.2 %
  with windows of up to 3 drafts and 0.4 % with up to 7, and trees no more than that `[ESTIMATE]`
  ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §6). By default a window stays one chain.
- **Trees against chains: NO-GO** (§7.8). With four streams or more no census can change that. With one, the MTP drafter's
  second candidate has to be right in 0.21 to 0.25 of all windows for a GO, and in 0.09 for trees to stay open. Nobody has
  counted how often it is.
- **In a batch the windows have to be picked together** (§7.6), because every row is time that all streams wait for. The
  engine plans a round for all of them: who shares a program, how deep its windows are, and whose drafts are in them. With the
  hybrid drafter that makes 8 %, 3 % and 6 % more than MTP drafts alone at 4, 8 and 16 streams on this repository's texts, and
  0.3 % to 0.6 % on the model's own. Without a plan the same drafts lose up to 12 % `[ESTIMATE]`
  ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §7). These replays had programs of 8 streams and 24 rows as well; the
  device takes 16 and 32 since c533a09.
- **200 tok/s at c1** is reached by a chain of 6 or 7 lookup drafts on one Spark where the conditional
  acceptance is at least **0.85** on the step model, **0.86** by the engine's table and **0.90** by the line (§2.6), and under
  TP = 2 by 3 to 5 drafts where it is at least **0.66** (§2.1, §2.5). In the replays a stream alone passes it on whole-file
  edits and renames, at 270 to 301 tok/s, and where a prediction holds, at 210 to 278 `[ESTIMATE]`
  ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §7.6). Text that does not repeat is not moved: there the MTP drafter
  stays, at 106.4 tok/s on one Spark and 168.6 on two, on the step model.
- **Verification is exact for any tree** (§5). The rule of K14, walked down a tree, emits the K = 0
  sequence token for token whatever was drafted, in whatever shape, with whatever rows dropped
  (invariant I8). Two more rules are implemented for drafters that sample: Gumbel-coupled drafts under
  the same rule, and rejection sampling, which keeps the distribution but not the sequence.
- **Rollback is two integers and, off the greedy path, a few KV moves** (§5.4). The layout puts the
  greedy path, the best child at every row, on rows 0, 1, 2, …, where a commit moves nothing.
- **The co-routing planner emits the `Groups` record of K05 byte for byte** (§6), counts the bytes a
  window streams, and holds the expert union under a budget without touching any distribution, by
  dropping whole rows.
- **A chain of up to 7 lookup drafts needs no new kernel and no new ABI record** (§7.1): a step part without
  draft steps, a host turn between steps and a longer state ring. The CUDA kernels compute all 8 rows of such a
  window as they compute a row alone, since 3a718e6 (`Backend::max_window_rows`). A request that keeps the MTP
  drafter as well owes the MTP block its KV rows in every step, at most 0.85 ms.
- **Trees need a tree form of K09, of K11's selection and of K14, and a small copy behind K14** (§7.2). The
  reference backend has all four, with tests that hold a row of a tree to the bits of a chain (§7.5). A
  budget changes K05 as well.
- **The host's turn is about a microsecond of CPU per step** `[MEASURED-CPU]`: 0.92 µs for one stream with the hybrid
  drafter, and 7.5 µs for eight, the engine's plan included. A drafter that picks its windows itself takes 0.17 to 0.22 µs,
  or 0.42 µs through the tree builder and the window record, and 3.64 µs if the host also verifies (§9). Then comes one
  write of the control block, about 4 µs as built.
- **Not known:** what any of this does on a device. No step with lookup drafts has been timed: the windows of up to 8 rows
  that main has timed hold MTP drafts. And nobody has replayed served requests, edits and tool calls, behind their own
  prompts: this repository's text and what the model wrote in benches and quality runs stand in for them, teacher-forced
  ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md)). The sequences of §8 are synthetic.

## 2. What a row costs

`projection::StepModel` is the step model of [SPEC.md](SPEC.md) §4 with the streamed bytes written as a
function of the window. A **pass** is one run of the decode kernels: they take windows of at most 8 rows
([CUDA_KERNELS.md](CUDA_KERNELS.md) §2, and §7.1 below), so a window of more rows is `ceil(rows ÷ 8)` passes
(`rows_per_launch`), each streaming the dense trunk again. The batch kernels serve 32 rows in a pass, for
the entries of several streams (234f9ff, cc72df5; 24 until c533a09). A window still has 8 at most, the rows of the step
control block, so this section holds for it as it stands; the programs of a batch are in §7.6.

| Part | Streamed | MB | Source |
|---|---|---:|---|
| Dense trunk: K03 2,086.6, router gates 88.1, GDP weights 23.2, indexer weights 6.5 | once per pass | 2,204.4 | [CUDA_KERNELS.md](CUDA_KERNELS.md) §4.2 |
| Head: Q2 screen, or full INT4 head | once per pass | 251.7, or 465.6 | same |
| Routed experts, `W25Q2` | per distinct routed expert, per latent MoE (28) | 1.769 each; 92·(1 − e^(−8.46·M/92)) distinct over M rows | `[STUDY §2.3]` |
| GDP state of all 32 mixers | one read, one write per row, one read per jump | 25.2 each | K09 |
| KV gathers | per row, per DSA mixer (8) | 1.08 each | K12 |
| Indexer scan | per pass, per DSA mixer | 0.74 each at 5,633 tokens | K11 |
| Rescore | per row | 1.14 | 40 candidate tiles `[ASSUMPTION]`, K13 |
| MTP draft step | per draft step | 176.45 weights, 2 gathers, 1 scan | [CUDA_KERNELS.md](CUDA_KERNELS.md) §4.2 |
| Launches | per pass 480 + 2 (screen) or + 1 (full head); 22 per draft step | | [CUDA_KERNELS.md](CUDA_KERNELS.md) §4.1 |

It reproduces the published step part by part: 3 rows and two MTP draft steps are 4,049.7 MB, 526
launches and 19.31 ms (`the_published_step_is_reproduced_part_by_part`). The sizes it uses are the
engine's (`tests/seam.rs`).

### 2.1 The step of a lookup chain

Row 0 and K lookup drafts, Q2 screen, no drafter kernel: 482 launches at every K. The last four columns
ask what 200 tok/s takes: the tokens a step must commit (`0.2 × ms`), and the conditional acceptance at
which a chain of K drafts commits that many when every draft shares it (`1 + a + a² + … + a^K`); "–"
where even a chain accepted whole falls short.

| K | Distinct routed experts per latent MoE | MB | ms | ms at TP = 2 | Tokens per step for 200 tok/s | Conditional acceptance | Tokens per step at TP = 2 | Conditional acceptance at TP = 2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8.08 | 2,922.6 | 14.19 | 9.21 | 2.84 | – | 1.84 | – |
| 1 | 15.46 | 3,322.9 | 15.97 | 10.20 | 3.19 | – | 2.04 | – |
| 2 | 22.18 | 3,691.0 | 17.61 | 11.11 | 3.52 | – | 2.22 | 0.71 |
| 3 | 28.31 | 4,029.9 | 19.12 | 11.97 | 3.82 | 0.97 | 2.39 | 0.66 |
| 4 | 33.91 | 4,342.0 | 20.50 | 12.76 | 4.10 | 0.90 | 2.55 | 0.66 |
| 5 | 39.01 | 4,629.8 | 21.78 | 13.50 | 4.36 | 0.87 | 2.70 | 0.66 |
| 6 | 43.67 | 4,895.4 | 22.96 | 14.19 | 4.59 | 0.85 | 2.84 | 0.67 |
| 7 | 47.91 | 5,140.8 | 24.05 | 14.83 | 4.81 | 0.85 | 2.97 | 0.68 |

- A step without a draft is the K = 0 row: 70.5 tok/s with the screened head.
- **The ninth row opens a second pass** of the kernels as designed: 8,353.1 MB, 964 launches, 39.53 ms. No
  acceptance pays for that. K = 7 is the ceiling until a kernel set takes 16 rows of a window per launch and
  the control block names as many (§2.3).
- TP = 2 as [ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md) first counted it (`StepModel::tp2_step_ms`): a
  rank streams half of what is split and all of what is duplicated, and every row adds 971,264 B to the
  exchanges of a step. Every TP = 2 figure of this document is counted that way. ADR-009 as revised counts a
  rank's bytes in whole 128-byte lines and its waits on one time axis: with the launch order of TP = 1 it has
  12.31 ms for the step of three rows that has 12.18 ms here `[ESTIMATE]`.

### 2.2 What a row costs

Row n of a lookup chain, against the window of n − 1 rows:

| Row | Routed experts it adds per latent MoE | MB | ms |
|---:|---:|---:|---:|
| 2 | 7.37 | 400.2 | 1.78 |
| 3 | 6.72 | 368.1 | 1.64 |
| 4 | 6.13 | 338.9 | 1.51 |
| 5 | 5.60 | 312.2 | 1.39 |
| 6 | 5.10 | 287.8 | 1.28 |
| 7 | 4.66 | 265.6 | 1.18 |
| 8 | 4.25 | 245.3 | 1.09 |

- **By part, the fourth row:** routed experts 303.9 MB, one write of the GDP state 25.2 MB, KV gathers
  8.7 MB, rescore 1.1 MB. Trunk, head and launches do not move.
- **The bar.** A row is worth adding while `path probability > its ms ÷ the ms a committed token costs`.
  At the published operating point a token costs 9.01 ms (19.31 ÷ 2.143), so the fourth row pays above
  a path probability of **0.17**. In experts: a committed token is worth 40.9 new routed experts per
  latent MoE (`StepModel::experts_per_token`), the unit of the budget of §6.3.
- **A jump** adds one read of the GDP state: 25.2 MB, 0.11 ms. The conv windows reloaded with it
  (3.2 MB for the 32 mixers) are left out of the step model.
- **Without routed experts** (NemoChonk-Nano with its latent MoEs taken out, as a stand-in for a model
  with dense feed-forward sublayers) the fourth row is 35.0 MB and 0.16 ms, and pays above **0.017**.

That factor of ten is why trees that are wide on dense models are narrow here: a sibling with a path
probability of 0.1 is a good row there and a loss here.

### 2.3 The economic K

A chain in which every draft has the same conditional acceptance, cut where tok/s is largest
(`StepModel::best_prefix`), K at most 7:

| Conditional acceptance | K | Tokens per step | ms | tok/s | K at TP = 2 | tok/s at TP = 2 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 2 | 1.75 | 17.61 | 99.4 | 2 | 157.4 |
| 0.60 | 3 | 2.18 | 19.12 | 113.8 | 3 | 181.8 |
| 0.70 | 4 | 2.77 | 20.50 | 135.3 | 5 | 217.9 |
| 0.80 | 7 | 4.16 | 24.05 | 173.0 | 7 | 280.6 |
| 0.90 | 7 | 5.70 | 24.05 | 236.8 | 7 | 384.1 |
| 0.95 | 7 | 6.73 | 24.05 | 279.9 | 7 | 453.9 |

With kernels that take 16 rows per launch the economic K stays 2, 3, 4 and 7 at 0.5 to 0.8 and becomes
15 at 0.9 (268.4 tok/s). Without routed experts and with 16 rows per launch it is 5, 6, 9 and 13 at 0.5
to 0.8. The ranges this work was asked to cover, K = 4…8 with routed experts and 6…12 without, are
where the conditional acceptance is 0.7 to 0.8 in the first case and 0.6 to 0.8 in the second.

### 2.4 Windows that keep the MTP drafter

The two draft steps of version 1 in the step (526 launches), window of 3 rows and longer:

| Rows | MB | ms | ms at TP = 2 |
|---:|---:|---:|---:|
| 3 | 4,049.7 | 19.31 | 12.18 |
| 4 | 4,388.6 | 20.82 | 13.03 |
| 6 | 4,988.5 | 23.49 | 14.56 |
| 8 | 5,499.5 | 25.76 | 15.90 |

The drafter itself is 1.70 ms of a 3-row step (19.31 against 17.61), 0.85 ms per draft step. A step
whose drafts come from the lookup drafter needs no draft from it, but may still owe it state: the MTP
block keeps KV rows of its own, which the first draft step writes for the rows of the window
([ARCHITECTURE.md](ARCHITECTURE.md) §9.1). A request that will use the MTP drafter again owes those
rows in every step (§7.1).

### 2.5 What reaches 200 tok/s at c1

| Where | What it takes | Evidence |
|---|---|---|
| One Spark, a chain of lookup drafts | conditional acceptance ≥ 0.85 at K = 6 or 7; ≥ 0.90 at the measured cost of a row | §2.1, §2.6; the synthetic quoted text of §8 replays at 243.4 tok/s, and at 140.2 once one token in ten is changed |
| TP = 2, a chain of lookup drafts | conditional acceptance ≥ 0.66 at K = 3 to 5 | §2.1; §8: quoted text 388.8, with changes 221.4, records 216.0, code 164.0 |
| No lookup match | nothing in this document | the MTP drafter at K = 2: 106.4 tok/s live, 168.6 at TP = 2; the levers of [V2_IDEAS.md](V2_IDEAS.md) §3.6 reach 197.8 at TP = 2, `lossy` |
| A tree over the MTP drafter's candidates | nothing at the published acceptance; +4.9 to +8.8 tok/s where its first candidate is weak | §4.3 |

Speculation multiplies the tokens of a step and the levers shorten the step, so the two compose; no
figure for the product is given here because none is pinned.

### 2.6 The step as measured, and the two lines through it

The tables above are the step model's. Main has since timed its steps on the device, for 1 to 8 streams at K = 0, 1
and 2, and for a stream alone up to K = 7. The engine plans by a table of such times
([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md#what-a-row-is-worth)). Two lines were fitted to them as well, and they are what
this crate counts with:

- **The line** (`StepCosts::measured`), the hybrid drafter's own price list (§7.4): **12.75 ms and 1.913 ms per
  row**, where a step has streams × (1 + K) rows. It was fitted to the steps of 1, 4 and 8 streams at K = 2, and it
  is a line through **whole steps**: what the MTP block, an entry and a batch cost is in its two numbers.
- **The batch fit** (`census::BatchCosts::device`), the price list of the verdict on trees (§7.8): **11.4 ms** for a pass
  over the weights and **1.74 ms per row**, and apart from those 2.1 ms for a program of more than one stream, 0.14 ms for
  an entry, and 0.85 ms (1 stream) to 1.62 ms (8 streams) for every draft the MTP drafter makes. It was fitted to the
  steps of 2 to 8 streams at d97241c.

ITL p50 `[MEASURED]`, from main's ADR-003 (d97241c), but for one stream (K = 0: e9a437f, the runs `solo-T0.6-*`;
K = 2: 411c82a; K = 3 to 7: 3a718e6, [M2_NOTES.md](M2_NOTES.md) §12 there) and for 2 streams at K = 0 (one pass,
`i1a-c2-k0.json`; these raw files are not part of this repository). A step
makes as many MTP drafts as it verifies. The other columns are `[ESTIMATE]`:

| Streams | K | Rows | Measured, ms | Step model | Line | Batch fit |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 1 | 14.91 | 14.19 | 14.66 (−1.7 %) | 13.28 (−10.9 %) |
| 1 | 2 | 3 | 18.45 | 19.31 | 18.49 (+0.2 %) | 18.46 (+0.1 %) |
| 1 | 3 | 4 | 20.89 | 21.67 | 20.40 (−2.3 %) | 21.05 (+0.8 %) |
| 1 | 4 | 5 | 23.21 | 23.91 | 22.32 (−3.9 %) | 23.65 (+1.9 %) |
| 1 | 5 | 6 | 26.66 | 26.04 | 24.23 (−9.1 %) | 26.24 (−1.6 %) |
| 1 | 7 | 8 | 29.87 | 30.02 | 28.05 (−6.1 %) | 31.42 (+5.2 %) |
| 2 | 0 | 2 | 16.17 | 16.11 | 16.58 (+2.5 %) | 17.26 (+6.7 %) |
| 2 | 1 | 4 | 22.4 | 20.25 | 20.40 (−8.9 %) | 21.73 (−3.0 %) |
| 2 | 2 | 6 | 25.5 | 23.92 | 24.23 (−5.0 %) | 26.21 (+2.8 %) |
| 3 | 1 | 6 | 26.2 | 23.19 | 24.23 (−7.5 %) | 25.48 (−2.7 %) |
| 3 | 2 | 9 | 30.8 | 27.59 | 29.97 (−2.7 %) | 31.83 (+3.3 %) |
| 4 | 1 | 8 | 28.9 | 25.71 | 28.05 (−2.9 %) | 29.22 (+1.1 %) |
| 4 | 2 | 12 | 36.2 | 30.57 | 35.71 (−1.4 %) | 37.43 (+3.4 %) |
| 5 | 1 | 10 | 33.3 | 27.90 | 31.88 (−4.3 %) | 32.94 (−1.1 %) |
| 5 | 2 | 15 | 44.5 | 33.01 | 41.45 (−6.9 %) | 43.00 (−3.4 %) |
| 6 | 1 | 12 | 37.4 | 29.80 | 35.71 (−4.5 %) | 36.66 (−2.0 %) |
| 6 | 2 | 18 | 49.7 | 35.03 | 47.18 (−5.1 %) | 48.55 (−2.3 %) |
| 8 | 0 | 8 | 28.0 to 28.5 | 25.02 | 28.05 (−0.7 %) | 28.53 (+1.0 %) |
| 8 | 1 | 16 | 44.2 | 32.94 | 43.36 (−1.9 %) | 44.06 (−0.3 %) |
| 8 | 2 | 24 | 59.1 | 38.22 | 58.66 (−0.7 %) | 59.60 (+0.8 %) |

- **1.913 and 1.74 are one measurement, split in two ways.** From the 3 rows of one stream to the 24 of eight, at K = 2,
  the batch fit climbs by 1.96 ms per row: 1.74 for the row, and 0.22 for its share of the MTP block, the entry and the
  batch. The line has all of that in the row.
- **So the MTP drafter must not be added to the line.** A stream alone takes 18.45 ms with its two drafts, and the line
  has 18.49. With the step model's 0.85 ms per draft on top it would be 20.19, and the MTP drafter would look 8 % slower
  than it is, to the profit of every lookup window. `StepCosts::measured` has `draft_ms` and `track_ms` at 0. Only drafts
  made behind a step, in a program of their own, still cost 0.85 ms each: no timed step holds one.
- **Which to use.** The line is within 3 % at 1, 4 and 8 streams with up to two drafts each, and up to 9 % low elsewhere.
  The batch fit is within 3.4 %, but for the two smallest steps without drafts, 11 % low at one stream and 7 % high at two,
  and for the 8 rows of a stream alone, 5 % high. The step model is within 5 % for a stream alone, whatever its K, and 35 %
  too fast for 24 rows: it has the bytes of a step, and next to nothing for what the kernels compute for every row. Of a
  step of 16 rows main's profile charges 12.7 ms to the kernels of the experts, where the model has 15.6, and 29.8 to all
  the others `[MEASURED]` (919bb23, [M2_NOTES.md](M2_NOTES.md) §10), where it has 17.3. It is still what there is for the
  shape of trees, for TP = 2 and for kernels that do not exist.
- **Main's sweep through its server bears both out** `[MEASURED]`: e9a437f, with a prompt of its own for every stream and a
  host load of 15 to 23. ITL p50 was 19.18 ms for one stream with two drafts, 29.25 for four streams with one draft and
  45.55 for eight. The batch fit is 3.7, 0.1 and 3.3 % below that, and the line 3.6, 4.1 and 4.8 %. So the two price lists
  stay as they are.
- **A window of lookup drafts is probably cheaper than the line has it** `[ESTIMATE]`, because it needs no MTP drafts, whose
  time the line has in its rows. In main's run of longer windows the step climbed from 18.15 ms at 3 rows to 29.87 at 8, by
  2.34 ms for a row **with its MTP draft**. If each draft takes the step model's 0.85 ms, the step of 8 rows takes 23.9 ms
  without its seven, or 24.8 with the MTP block's KV rows. Another run says the same: eight prompts alone on one build
  (e9a437f, T = 0.6) took 14.91 ms without drafts and 19.06 with two, which makes 1.22 ms for a row by itself, and 23.5 or
  24.3 for 8 of them. The step model has 24.05 and 24.90 for that window, the batch fit 25.46 and 26.31, the line 28.05. No
  step with lookup drafts has been timed (§10.3).
- **The hybrid drafter's own prices are the line's all the same**, the dearest of the three. In the replays of one stream it
  does best by them whatever a step takes: where the batch fit or the step model holds, going by the line is even 0.1 % to
  0.4 % ahead of going by the one that holds, and where the line holds, going by one of the others is 0.2 % to 1.0 % behind
  `[ESTIMATE]`
  ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §4.6). What lookup gains at each of the three is there as well. E-M2
  reads the same at all of them.
- **A row pays** where its draft is accepted more often than 0.22 of the time at one stream, 0.44 at four and 0.54 at eight:
  1.913 ms at the 114.8, 229.3 and 283.5 tok/s that main made with two MTP drafts `[MEASURED]`. By the engine's table,
  which has newer kernels and a price of its own for every row, the first draft pays from 0.10, 0.30 and 0.39 on, and a
  second one, if it is right as often as the first, from 0.45, 0.62 and 0.71.
- **200 tok/s at c1** then takes a conditional acceptance of 0.90 at K = 6 or 7, where the step model has 0.85 and the
  engine's table 0.86.

## 3. The lookup drafter

Module `lookup`. Code, JSON, tool calls and answers that quote retrieved text repeat what the prompt or
the emitted tokens already hold. The index finds the longest earlier occurrence of the current suffix
and proposes what followed it `[PUBLISHED: A. Saxena, prompt lookup decoding, 2023; Yang et al., arXiv
2304.04487]`.

### 3.1 Structure

A hash-chained n-gram index over a ring, not a suffix automaton, which grows with the sequence, cannot
forget its oldest tokens and finds no more (§3.5). Here:

- **A ring** of the last `capacity` tokens (a power of two; 65,536 by default).
- **Per indexed order** (1, 2 and 4 by default): a table of chain heads, `heads_per_token` per ring
  entry, and one link per ring entry. The n-gram that ends at a position links to the previous position
  whose n-gram fell in the same bucket.
- **A push** writes one token and, per order, one hash, one link and one head. Nothing is moved or
  freed: `memory_bytes()` is fixed at construction, 4 B per token plus 4 B per head and per link per
  order. The default is 40 B per token of capacity, **2,621,440 B**.
- **Positions wrap.** They are stored modulo 2³², and every candidate is compared token by token before
  it is used: a stale or aliased link can cost a match, never produce a wrong one
  (`positions_wrap_at_two_to_the_32`).

### 3.2 Matching and drafting

- `longest_match()` walks the chain of the largest indexed order first and extends every occurrence
  backwards token by token up to `max_match` (64). Every occurrence that matches at least that many
  tokens is on that chain, so the longest on it is the longest there is; a smaller order is walked only
  when the larger ones hold no match. It returns the longest, the most recent among equals. With an
  unbounded walk that is exact (checked against a brute-force search at 15,000 positions,
  `the_longest_match_is_the_longest_there_is`); with the default `max_chain = 8` it is the longest among the
  8 most recent occurrences on the chain, which is as long as the longest there is at 99.57 % of the positions
  of the replay corpus `[MEASURED-CPU-REPLAY]`. Lengths stop at `max_match`: among matches that have reached
  it, a running match keeps its occurrence and need not be the most recent.
- **A running match costs nothing.** While the pushed token is the one the match predicted, the match is
  extended in place and the next query runs no search (`a_running_match_costs_no_search`: 146 tokens
  copied without one). A search runs only after a miss.
- `continuation()` and `draft()` read the tokens that followed the occurrence. A copy that reaches the
  end of the sequence continues from its own start, with the period of the match: a run of one repeated
  token or a repeated record is drafted to any length.
- `candidates()` returns the distinct tokens that followed earlier occurrences of the suffix, best
  first: longest match, then most occurrences, then most recent. Every continuation is collected before
  the best are chosen, so neither the order nor the confidences depend on how many the caller has room
  for (`the_best_continuations_do_not_depend_on_the_room_for_them`); past 64 distinct continuations the
  weakest gives way. `propose()` hands the builder of §4 one chain, or with `branches > 1` one chain
  per candidate.
- `followed_by(token, len)` says how far the earlier occurrences of the suffix agree: how many of the
  `max_chain` most recent were followed by `token`. It goes by the last two tokens, and behind a match of one
  token (`len`) by the last one. The hybrid drafter rates the first draft of a chain by it (§3.3).
- `other_match(not)` is the longest earlier occurrence that went on with none of the tokens `not`: the next
  guess where those are wrong (§4.5).
- `match_within(sources)` is the longest one that goes on inside a stretch of the text: where the sequence is in its
  prediction (§3.6).
- `truncate(len)` takes back the most recent pushes (an answer asked for again, an edited turn);
  `clear()` starts a new request and keeps the calibration.

### 3.3 Confidence

**By length alone**: `propose()`, `candidates()` and `LookupDrafter`. A draft that follows a match of length
`len` gets the acceptance observed for matches of that length: seven buckets (1, 2, 3–4, 5–8, 9–16, 17–32, 33
and more), a prior per bucket (0.15 … 0.92, weight 8 `[ASSUMPTION]`) and the counts `observe_chain()` feeds
back after every verification. Draft `k` of a chain is rated as a match of length `len + k`, since it is
verified only if the `k` before it were accepted. Candidates share the rate by the escape scheme of PPM
`[PUBLISHED: Cleary and Witten, 1984]`: those of the longest match share its rate in proportion to their
counts, shorter matches share what the longer ones leave.

**By kind**: the hybrid drafter (modules `acceptance`, `trace` and `offer`). Two more things are known of a
lookup draft before it is verified:

- **How far the earlier occurrences agree** on it (`Agreement`): one occurrence, all of several, at least
  half of them, or fewer. This is asked for the first draft of a chain. The others count with one occurrence.
- **What became of the token it is copied from** (`Mark`). `CopyTrace` keeps, for every token of the ring, what
  the longest match of two tokens or more had said of it before it came: nothing (*new*), that token
  (*copied*), or another one (*changed*). A token at which the text left its copy stands where texts differ,
  for instance behind a key or in a name. Copied again behind a match of 3 or 4 tokens it is right in 0.31 of
  the cases, against 0.78 for one that was itself copied `[MEASURED-CPU-REPLAY]`.

Agreement, mark and length bucket together are a `Kind`, with a Beta posterior of its own. Its prior is what the
replay corpus showed (`Priors::CORPUS`) and weighs as much as 8 observations. Every observation fades the earlier
ones of its kind by 0.98.

**Broken copies.** A copy that breaks at one token usually goes on right behind it, before two tokens of it have
come back and the index can find it again. `CopyTrace` follows every copy of at least four tokens that broke. It
looks for each token that comes among the next four of the copy's text, and gives the copy up at the fifth that is
not there. The rest of the copy is on offer right after it broke, as if the new token stood for one of the text,
and again as soon as a token of the text has come back. How many have come back is part of the kind of these
drafts.

`Copies::offer()` returns what a sequence has on offer: the chain behind its longest match and that of a broken
copy, each up to 7 drafts deep and each draft with the probability that it holds if the ones before it do. **Every
chain on offer is compared with the tokens that were emitted, whether or not a step ran it.** So a kind of match
that stopped paying is taken up again when it would have paid.

The confidences only decide where a chain is cut, which chain a window takes and which rows a budget drops. They
never enter verification, so a wrong calibration costs speed and nothing else. What each part of them is worth:
[V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §5.

### 3.4 Bounds

| | Bound | Measured (§9) |
|---|---|---|
| Push | one token, three hashes, three links | 10.2 ns |
| Push and a 7-draft query, quoted text | no search while the match runs | 26.1 ns; 0.20 occurrences examined per query |
| Push and a 7-draft query, code | at most `max_chain` occurrences per order, each compared up to `max_match` tokens | 41.1 ns; 2.28 occurrences examined per query |
| Push with its mark, a prompt of 5,633 tokens | the push, and one search where no match runs | 14 to 22 ns |
| A prediction (§3.6) | a push for every token the ring takes of it, and for up to 16 more | 7 ns per token |
| Memory | fixed at construction | 2,621,440 B, and 65,536 B of marks; unchanged after 300,016 pushes into a ring of 65,536 |

### 3.5 A suffix automaton, for comparison

Module `automaton`. After every push `SuffixAutomaton` knows the longest earlier occurrence of the suffix, of any
length: the suffix link of the state that holds the whole sequence leads to it. It checks the index in the tests
and over the replay corpus. No drafter uses it.

| | Hash index (§3.1) | Suffix automaton |
|---|---|---|
| What it finds | the longest match among the 8 most recent occurrences per order | the longest match |
| Tokens per step, a window of up to 7 drafts at every match of two tokens or more `[MEASURED-CPU-REPLAY]` | 2.485 | 2.486 |
| Memory | 40 B per token | 108 B per token: two states, and four slots for its transitions |
| The oldest tokens | make room for new ones | stay: a full automaton has to be built anew |
| A push | three hashes and three links | unbounded: splitting a state copies its transitions, and keeping the most recent occurrence walks the suffix links |
| Push and a 7-draft query, quoted text and code | 26.1 and 41.1 ns | 50.5 and 89.3 ns |
| Push behind a run of 8,192 equal tokens | 32 ns | 19 µs |
| Push of a token that 10,000 others followed | 32 ns | 69 µs |
| How far the occurrences agree | `followed_by` | not known |

Both copy from the most recent of equally long matches: the first of them gives 0.9 % fewer tokens per step
([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §5.1).

### 3.6 Predictions

A client that asks for an edit, or asks again, often has most of the answer already and can send it along: OpenAI's
Predicted Outputs. To the lookup drafter it is one more text to copy from, with one difference: it is known where to start.
`predict(prediction)`, right behind `begin(prompt)`, puts it into the index so that the very first draft is its first token.

**What the index holds** is a sequence that never was, for the sake of one match:

```text
the prompt ………………… w x y z | the prediction ……………………………………………… | w x y z | what is emitted from here on
                      ▲      └ its first token is the first draft   ▲
                      └───── these are the same, so they match ─────┘
```

- **The last tokens of the prompt, 16 at most, stand behind the prediction once more.** The sequence ends as it did before.
  The match is set to its end in front of the prediction, whatever else would match (`a_prediction_is_what_comes_next`).
- **From there on it is a text like any other.** While the answer goes as predicted, the match runs on without a search.
  Where it leaves the prediction, copies that broke, the marks and the rates of §3.3 do what they always do, and a match of
  the prompt that is longer wins. The index is the one that these tokens give, in this order
  (`behind_a_prediction_the_index_is_one_of_these_tokens`).
- **Any time between two steps will do.** A model that thinks first is told the prediction once its thinking has ended.
  Another prediction takes the place of the last one.

**Bounds:**

| | Bound |
|---|---|
| Length | The ring takes as many tokens of it as half its capacity, 32,768 by default; a longer one is cut there. So the end of the prompt keeps its place in the other half. And a copy in step with the prediction, half a ring and 16 tokens behind at most, finds it in the ring however long it runs. |
| Memory | None beyond the index and the marks. Nothing is allocated (`tests/no_alloc.rs`). |
| Time | One push for every token, 7 ns `[MEASURED-CPU]` (§9). |
| Without a prompt | There is nothing to match before the first token of a sequence, so a prediction is left out there. An empty one changes nothing. |

**No token depends on it.** A prediction makes drafts, and verification emits the K = 0 sequence whatever was drafted
(§5.1). `whatever_is_predicted_the_k0_sequence_is_emitted` runs the answer itself, a disturbed one, random tokens and none
through windows of every shape, with the MTP drafter and without, greedy and sampled. With the answer itself 300 tokens
take 38 windows: every one but the last emits 8. With one that is mostly right they take less than three quarters of the
windows they take without, and with a random one at most 5 % more. HD-15 is the same in the engine (§7.4).

**What came of it.** `CopyTrace::predicted` counts the tokens of the prediction that the answer said and those it did not:
what `accepted_prediction_tokens` and `rejected_prediction_tokens` in OpenAI's usage ask for.

- A token is accepted while the answer follows the prediction from its first token on, and again behind two tokens in a row
  that stand in it. So one changed token costs 3 of them: itself, and the two it takes to find the place again. Tokens put
  in cost 2, however many they are, and ten left out cost 12.
- Each token counts once, however often the answer says it. The two counts add up to the length of what was sent, with the
  part that the ring did not take among the rejected.
- It depends on the two texts alone, not on the windows they were emitted in, nor on where a draft was copied from
  (`what_came_of_a_prediction_is_what_was_said_of_it`).

**What it is worth** `[ESTIMATE]` ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §7.6): nothing where the prompt has
the text, since lookup finds it there. Where only the client has it, as with a file, a task or a question that is answered
again, 58 % to 153 % more tokens per second at one stream, 50 % to 93 % at four and 24 % to 47 % at eight, the last two in
programs of 24 rows, the device's until c533a09. One that is wrong costs up to 1.4 %.

**What calls it.** The engine, right behind `begin`: `HostDrafter::predict`, with `GenerateRequest::prediction`, which the
server fills from the body's `prediction` (§7.4). The step that emits the first token already verifies a window of it. A
drafter that has no use for it inherits a call that does nothing, and without a host drafter, the default of `sparkplug
serve`, a prediction is read and left. The two counts come back with the end of the request (`Usage`), 0 and 0 where nobody
drafted for it. Not wired up is the later place for a model that thinks first: its thinking stands between the prompt and the
prediction's first token, so its prediction is found once two tokens of the answer match it.

## 4. The draft tree

Module `tree`.

### 4.1 Rows, parent rows and attention sets

Row 0 is the last emitted token, at position `position`. Every other row is a draft. `DraftTree` is a
plain value of 1,736 B; `validate()` checks what the kernels and the verifier rely on:

1. A window has 1 to 64 rows. Row 0 has no parent row, depth 0 and the attention set {0}.
2. A parent row comes before its children: `parent(r) < r`.
3. `depth(r) = depth(parent(r)) + 1`, and row `r` stands at position `position + depth(r)`.
4. `attend(r) = attend(parent(r)) ∪ {r}`: one row per depth from 0 to `depth(r)`.
5. The children of a row carry distinct tokens and are listed in rank order.
6. Confidences are probabilities, so path probabilities never grow going down.

```
        0            row  parent  depth  attention set (bit j is row j)
      /   \           0     –       0     000001
     1     4          1     0       1     000011
    / \    |          2     1       2     000111
   2   3   5          3     1       2     001011      jump
                      4     0       1     010001      jump
                      5     4       2     110001
```

A row reads the committed context, the KV rows and indexer keys of the window rows in its attention
set, and the GDP state its parent row wrote. It never reads a sibling or a row of another branch. The
attention sets are available as one `u64` per row (`masks()`), as `M × M` bytes (`write_mask_bytes`)
and as an additive mask of 0 and −∞ (`write_mask_additive`). A chain is the tree in which row `r` has
parent `r − 1`: its masks are the causal triangle and `DraftTree::chain` is the window of version 1.

### 4.2 The builder

`TreeBuilder` collects what the drafters propose for one step and lays out a window. Its memory is
fixed at construction (12,716 B for 256 candidates).

| Step | Entry points | What happens |
|---|---|---|
| Propose | `begin`, `add_child`, `add_chain`, `add_lattice` | A token proposed twice under one parent is one draft: the sources are united and the confidences combined, the larger of the two by default (`Merge::Max`), or `1 − (1 − a)(1 − b)` (`Merge::NoisyOr`). |
| Expand | `best_leaves` | The most probable drafts without a child yet: where an autoregressive drafter should expand next. |
| Rank | `rank(max_drafts, min_path_prob)` | Best first by path probability. A draft never outranks its parent, so any prefix of the ranking is a tree, and the first `k` are the `k` drafts with the largest sum of path probabilities: the accepted drafts a step expects. |
| Lay out | `build(k)`, `build_dynamic`, `build_chain`, `build_static` | Depth first, children in rank order: by confidence, or in the order the drafter proposed them (`build_static` with `RankBy::Proposal`). The greedy path, the first child at every row, is then rows 0, 1, 2, …: its KV rows are already where a commit wants them, and a GDP mixer reloads a state only at a jump. It is the likeliest path one row at a time, not always the likeliest path to a given depth. |

How each kind of drafter feeds it:

| Drafter | What it proposes | Calls | Confidence |
|---|---|---|---|
| Lookup drafter | a chain after the suffix, or one per continuation | `LookupIndex::propose` | calibrated by match length (§3.3) |
| MTP drafter of version 1 | a chain of K greedy drafts; from the draft head's logits, also the next-best tokens of each draft step | `add_chain`, `add_child` | the draft head's probabilities; their calibration is `[UNVERIFIED]` |
| An autoregressive draft head expanded by confidence `[PUBLISHED: Li et al., EAGLE-2, 2024; EAGLE-3, arXiv 2503.01840]` | several candidates under the most probable leaves, round after round | `best_leaves`, `add_child` | the draft head's probabilities |
| A block drafter `[PUBLISHED: Chen et al., DFlash, arXiv 2602.06036]` | one candidate list per future position, independent of the tokens before | `add_lattice`: the most probable combinations, best first | the product along the combination |

NemoChonk-Nano ships the MTP drafter only. The last two rows are the shapes the builder accepts. Two drafters came later:
a 3-tap EAGLE-3 drafter ([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §2) and Muse-Glimmer's DFlash-2
([MUSE_W7.md](MUSE_W7.md) §4). Each makes one chain, in the step program, and neither feeds the builder.

**Fixed shapes.** `TreeShape` is a tree fixed in advance, filled per step by `build_static`: `chain`,
`full` (a branching factor per depth), `comb` (a chain with the next-best children as leaves),
`from_parents`, and `optimal(drafts, rank_accept)`: the shape that expects the most accepted drafts
when the child of rank `j` of an accepted row is accepted with probability `rank_accept[j]`
`[PUBLISHED: Chen et al., Sequoia, arXiv 2402.12374]`. Shapes allocate and are built at start-up.

### 4.3 Three ways to spend rows

The MTP drafter with two draft steps, and the three best tokens of each draft step as candidates. A
profile is the acceptance of the first, second and third candidate. In the first, 0.68 is the
conditional acceptance that gives the published 2.143 tokens at K = 2; every other entry is
`[ASSUMPTION]`.

| Profile | Chain, K = 2: rows / jumps / tokens / ms / tok/s | Comb of depth 2, width 2 | Economic prefix of the ranking |
|---|---|---|---|
| 0.68, 0.12, 0.05 | 3 / 0 / 2.14 / 19.31 / 110.9 | 5 / 2 / 2.34 / 22.43 / 104.5 | 3 / 0 / 2.14 / 19.31 / 110.9 |
| 0.50, 0.25, 0.10 | 3 / 0 / 1.75 / 19.31 / 90.6 | 5 / 2 / 2.12 / 22.43 / 94.7 | 4 / 1 / 2.00 / 20.93 / 95.5 |
| 0.40, 0.30, 0.15 | 3 / 0 / 1.56 / 19.31 / 80.8 | 5 / 2 / 1.98 / 22.43 / 88.3 | 5 / 2 / 2.01 / 22.43 / 89.6 |

- **At the published acceptance a tree buys nothing.** The economic prefix is the chain, and a fixed
  comb loses 6.4 tok/s: its two siblings cost more routed experts than they return.
- **A tree pays where the first candidate is weak and the second plausible**: +4.9 and +8.8 tok/s in
  the other two profiles.
- **Cut by economics, not by shape.** `StepModel::best_ranked_prefix` costs every prefix of the ranking
  as the window it would be, rows and jumps, and keeps the one with the most tok/s. In these three
  profiles it is never below the chain or the comb. That is not a guarantee: a prefix of the ranking
  need not be a chain, so the best chain is not always among the windows it compares.

What the shapes expect to accept, whatever a row costs (accepted drafts, chain / comb / optimal):

| Profile | K = 4 | K = 8 |
|---|---|---|
| 0.68, 0.12, 0.05 | 1.67 / 1.34 / 1.67 | 2.03 / 1.97 / 2.12 |
| 0.50, 0.25, 0.10 | 0.94 / 1.12 / 1.12 | 1.00 / 1.41 / 1.54 |
| 0.40, 0.30, 0.15 | 0.65 / 0.98 / 1.01 | 0.67 / 1.14 / 1.40 |

### 4.4 The window record

`SpkTreeWindow` is the tree-shaped counterpart of `rows` and `window_ids` in the step control block
([ARCHITECTURE.md](ARCHITECTURE.md) §5.3): what the launches of a tree's step read. The reference backend
runs them (§7.5); no CUDA kernel reads the record yet. 1,152 B, nine lines of 128 B, little-endian
(`fill_window`, `write_le`). `sparkplug_core::tree::SpkTreeWindow` is the same record on the engine's
side, byte for byte (§7.3).

| Offset | Field | Type | Meaning |
|---:|---|---|---|
| 0 | `rows` | `u32` | M = 1 + K |
| 4 | `max_depth` | `u32` | the deepest row |
| 8 | `live` | `u64` | rows whose state may be committed, closed over ancestors; bit 0 is always set |
| 16 | `window_ids` | `u32[64]` | token of each row; entry 0 is the last emitted token |
| 272 | `parent` | `u8[64]` | parent row; `0xFF` for row 0 |
| 336 | `depth` | `u8[64]` | row `r` stands at `position + depth[r]` |
| 400 | `first_child` | `u8[64]` | `0xFF` for none |
| 464 | `next_sibling` | `u8[64]` | `0xFF` for none |
| 528 | `attend` | `u64[64]` | bit `j`: row `r` reads the KV row and indexer key of window row `j` |
| 1040 | `admit` | `u8[64]` | the admission order |
| 1104 | `reserved` | `u8[48]` | zero |

### 4.5 Adaptive depth and shape

Module `shape`. The fixed shapes of §4.2 are the same in every step. Asked for a window, the hybrid drafter (§7.4) makes
it anew each time, out of what is on offer: the chain behind the longest match, that of a broken copy (§3.3), the MTP
drafts, and for a tree the chain behind another occurrence of the suffix (`other_match`). `HybridConfig::shape`
says what a window may make of them:

| `Shape` | A window holds | What it takes beyond §7.4 |
|---|---|---|
| `Chain`, the default | the drafts of one source: the chain that is worth most, cut where it is worth most | nothing |
| `Joined` | one chain of all that the sources agree on. Where two say the same it goes by the surer one, and where one ends another goes on, so a window can start with the MTP drafts and go on with lookup drafts. | a seam that shows the drafter the MTP drafts, as `propose_chain` takes them. The engine's does not (§7.4): it runs one of the chains, and only where they say the same it goes by the surer one. |
| `Tree` | the same, and branches where another chain goes on differently | the tree kernels of §7.2, and a call of the seam that takes a tree (§7.5) |

How a joined chain or a tree is made:

1. **The spine** is the chain that would be worth most as a window of its own. It goes into the builder of §4.2
   first. The others follow, and what they share with the drafts already there is one draft.
2. **A branch** starts at the first token at which a chain differs. It counts only for the case that the drafts
   beside it are wrong, so its first draft does not get the rate of its kind but that of a *rescue*: how often such
   a draft was right when those beside it were not (`Rescues`). There is a rate for every pair of sources and
   length bucket, with priors from the replay corpus and a memory of 50 observations. All branches on offer are
   observed in every step, whether they ran or not.
3. **The window** is the prefix of the ranking (§4.2) that is worth most by the formula of §7.4, with the time of a
   jump for every row that has one. It takes the step if it is worth more than the best single chain, and more than
   the step without host drafts.

So depth and shape follow the text. Behind a copy that holds, the window is a chain as deep as the room for it.
Behind a match that says little it is a short spine, and in a tree other first tokens beside it.

**What it is worth** `[ESTIMATE]`, over the replay corpus beside the simulated MTP drafter, at what main has timed
([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §6):

| Shape | K ≤ 3: tok/s | K ≤ 7: tok/s |
|---|---:|---:|
| `Chain` | 138.4 | 156.3 |
| `Joined` | 138.7 (+0.2 %) | 156.8 (+0.4 %) |
| `Tree` | 138.7 (+0.2 %) | 156.9 (+0.4 %) |

A second guess is right in 13 % to 25 % of the cases in which the first is wrong `[MEASURED-CPU-REPLAY]`. That is
too seldom for what a row costs (§2.6), so few windows branch: 1 % of them with K ≤ 3 and 4 % with K ≤ 7.

## 5. Verification

Module `verify`. Row `r` of the window yields logits, or the candidates of the Q2 screen (`Row::Dense`,
`Row::Sparse`). The sampler is that of K14: temperature, `min_p`, `top_k`, `top_p`, and one variate per
position from Philox4x32-10 keyed by the request seed. A candidate's weight is
`exp64(logit ÷ T − best ÷ T)`, the fixed sequence of double operations the host, the reference backend
and the device's K14 all run (`rng::exp64`, the bits of `sparkplug_core::numerics::exp64`). `min_p`
keeps the candidates of weight at least `min_p`, `top_k` the first k of them by logit, and `top_p` the
shortest prefix whose share of the weight still kept reaches `top_p`; after `min_p`, nothing depends on
the candidates it dropped. A candidate without a weight, masked or too far behind the best one, is never kept.

### 5.1 The equality rule on a tree

```
row ← 0 ; depth ← 0
loop
    y ← sample(logits of row, variate of position p + depth + 1)        # sample_rows of K14
    emit y
    stop if y is a stop token, or the request's budget is reached
    c ← the child of row that carries y
    stop if there is none, or c is not live
    row ← c ; depth ← depth + 1
```

`Rule::Equality` is `verify_commit` of K14 with "the next row" replaced by "the child that carries the
sampled token". It is exact for any tree, for a short reason: the token emitted after a row is a
function of that row's logits and of the variate of its position, and the row's logits are the trunk's
for the emitted prefix, because the tokens on the row's path are exactly the tokens emitted so far.
Nothing else enters. So the emitted sequence is the K = 0 sequence token for token (I8), whatever the
drafter proposed, in whatever shape, with whatever rows dead. A draft tree decides only how many of
those tokens one step emits. On a device this holds up to the kernel tolerances that already separate a
K = 0 step from a K = 2 step ([CUDA_KERNELS.md](CUDA_KERNELS.md) §6); the rule adds none.

- `Verifier::verify` samples along the accepted path only: `n_emit` rows, not M.
- `Verifier::sample_rows` then `Verifier::commit` is the split a device uses: one launch samples every
  live row, the walk reads the samples.
- With `Draw::InverseCdf` a row is sampled as the reference backend samples it, bit for bit, and a chain
  is committed as `sampler::verify_commit` commits it (`tests/seam.rs`).
- With the Q2 screen the distribution is that of the exact logits restricted to the candidates, as in
  version 1 ([ARCHITECTURE.md](ARCHITECTURE.md) §9.3). A tree changes nothing there.

### 5.2 Coupled drafts

At temperature 0 a draft is accepted when it is the trunk's most probable token. At a temperature
above 0 a greedy draft `d` is accepted with probability `p(d)`, however good the drafter is.
`Draw::GumbelMax` removes that loss for a drafter that can add noise to its own logits:

- The sampler takes the kept candidate with the largest `logit ÷ T + g(seed, position, token)`, where
  `g` is Gumbel noise from the same counter-based generator, one variate per token. It is the same
  distribution as the inverse-CDF draw, drawn differently.
- The drafter does the same with its own logits. Where its distribution equals the trunk's its first
  candidate is the trunk's sample, and its first `n` candidates are a draw without replacement
  `[PUBLISHED: Kool et al., arXiv 1903.06059]`.
- **The drafter must truncate as the sampler does.** `gumbel_top_k` ranks its whole row; a sampler with
  `min_p`, `top_k` or `top_p` draws among the candidates it keeps, and a draft outside them is never
  accepted. `Verifier::coupled_drafts` ranks what the same parameters keep of the drafter's row: given
  the trunk's row its first draft is the trunk's sample under every truncation
  (`coupled_drafts_follow_the_truncation_of_the_sampler`). Like the sampler it refuses a row that is broken, at every
  temperature: one with a logit that is no number or +∞, or with every token masked. `gumbel_top_k` leaves such logits out.
- The rule stays equality, so §5.1 applies unchanged: any tree, and the sequence does not depend on the
  drafter `[PUBLISHED: Daliri, Musco and Suresh, arXiv 2408.07978]`.

The sequence for a given seed is not the one the inverse-CDF draw gives: on a device this is a new
value of `sampler_mode`, not a change of the existing one. With that sampler, coupled drafts keep I8:
the token of a position is the same at every K and whatever was drafted. The engine does not have
them: the Gumbel draw has no kernel.

### 5.3 The rejection rule, and what each rule accepts

`Rule::Residual` is rejection sampling against a declared draft distribution, over the children of a
row in rank order, without replacement `[PUBLISHED: Leviathan et al., arXiv 2211.17192; Miao et al.,
SpecInfer, arXiv 2305.09781; Jeon et al., arXiv 2402.14160]`. With `R` the trunk's kept distribution at
the row and `D` the drafter's:

| Child | Accepted with probability | After a rejection |
|---|---|---|
| Deterministic (a lookup draft, the drafter's most probable token) | `R(t)` | `R(t) ← 0`, `R` renormalised; `t` leaves `D` |
| Drawn from `D` | `min(1, R(t) ÷ D(t))` | `R ← max(R − D, 0)` renormalised; `t` leaves `D` |
| None left | | the bonus token is drawn from `R` |

Why it is exact: suppose the rest of the rule emits the renormalised residual exactly. A deterministic
child `t` is then emitted with probability `R(t)` and any other token `x` with
`(1 − R(t)) · R(x) ÷ (1 − R(t)) = R(x)`. A drawn child gives every token `x` the probability
`min(D(x), R(x))` by acceptance and `max(R(x) − D(x), 0)` through the residual: `R(x)` again. By
induction over the children, the token emitted after a row follows the trunk's distribution, and so
does the sequence. The drafter's side of the
contract is `DraftDists`: the first `deterministic(row)` children involved no randomness, every later
child was drawn from `dist(row)` restricted to the tokens that are not yet a child (`sample_children`
does exactly that), and whether a row gets another child never depends on the token that would be
drawn. A token that `dist(row)` lists more than once has the sum of its weights. `tests/exactness.rs` shows
that the tests see a drafter that breaks the contract. Such a drafter changes the
distribution, but whatever it declares, no rule emits a token that the trunk rules out: one that is masked, or that a
truncation dropped (230f219).

One draft from a drafter at total-variation distance `TV` from the trunk is accepted with probability:

| Rule and draft | Probability | On the toy model of `tests/exactness.rs` (`TV` = 0.050) |
|---|---|---:|
| Equality, a draft drawn independently | `Σ p·q` | 0.424 |
| Equality, a coupled draft | `Σ_i 1 ÷ Σ_j max(p_j ÷ p_i, q_j ÷ q_i)`, at least `(1 − TV) ÷ (1 + TV)` | 0.931 |
| Rejection, a drawn draft | `1 − TV`, the most any rule accepts | 0.950 |
| Either rule, a deterministic draft `d` | `p(d)` | |

Measured over 100,000 steps each, the three are within 0.0064 of these values
(`acceptance_is_what_theory_says_for_each_rule`).

**What to use.** Equality for every drafter that proposes without randomness: the lookup drafter and
the greedy MTP drafter, where rejection accepts exactly as often. Coupling for a drafter that samples:
it gives up 0.019 of acceptance on the toy model against rejection, and keeps I8, the K = 0 sequence
and every test that relies on them. The rejection rule preserves the distribution but not the
sequence, and it needs the drafter's distribution at verification. The verifier's is the reference;
the engine has it for chains of MTP drafts, as an option:

**In the engine: `--draft-rule residual`.** The default is `greedy`: the draft head's most likely
token, verified by equality, with I8. With `residual`, a request at a temperature `T` above 0 is drafted
and verified by the rejection rule, one drawn child a row:

- *The draft and its distribution.* For every draft the draft head has the exact logits of its
  screen's candidates, 512 at most. `D` is their softmax at the temperature `T · s`
  (`--draft-temp-scale`, 0.8), cut by `min_p` like the trunk's (0.005 at least, by weight against the
  best), renormalised. The draft is drawn from `D`, and `D` is stored beside it: the tokens and their
  single-precision weights, 4,104 bytes a draft (`sampled_drafts::Records`).
- *The test.* The next step's K14 samples the row behind the draft against the same `D`, read from
  the record: it keeps the draft `d` with probability `min(1, R(d) ÷ D(d))` and otherwise draws from
  `max(R − D, 0)`, renormalised. A token that `D` does not list has `D = 0` and can only come from
  the residual; a draft that the trunk's truncation dropped has `R(d) = 0` and is never kept. The
  commit is K14's as before: a draft is accepted where the row's token equals it.
- *Why it is exact.* The proof above asks one thing of `D`: that the draft was drawn from it. Which
  tokens the screen found, the truncation and the rounding of the weights make `D` a worse or better
  guess of `R`; they cannot make the output anything but `R`, because the test and the residual use
  the bytes the draw used. Whether a row has a draft is decided before anything is drawn for it (the
  K of the step), and the variates are apart: the draft, the test and the residual draw of a position
  have a stream of the counter-based generator each, and none is the stream of the plain draw.
- *What it brings.* On the GB10, in alternated pairs against `greedy`: about +6 % tok/s at c1 and
  temperature 1.0 (13 pairs, 6 % more tokens a step, the step as long as before), +4 % at c1 and 0.6, +4 %
  at c8 and 1.0, and no difference that the pairs could resolve at c8 and 0.6 `[MEASURED]`. An earlier
  pair at c1 and 1.0 (+0.7 %) is not among the 13; with it the gain is +5.6 % `[MEASURED]`. More than 90 %
  of the texts at c1 was reasoning; answers have less to gain.
- *What it gives up: I8.* The distribution of the text is the trunk's, the one of K = 0 and of
  `greedy`. Its tokens are not: at the same seed a row behind a draft emits another token than the
  plain draw would, so the text of a seed depends on which positions had a draft: on K, and so on the
  requests that were decoded beside it (a step program of more slots makes fewer drafts for each, and
  `--k-policy auto` picks K by them). A test that compares tokens with K = 0
  at a temperature above 0 cannot hold under `residual`; one that compares distributions does
  (`tests/sampled_drafts.rs` of sparkplug-models).
- *Where it does not apply.* At temperature 0 every rule is the argmax and the tokens are those of
  today, bit for bit. A request falls back to `greedy` as a whole, decided at admission, if it has a
  constraint (a response format, a grammar, strict tools), if the host samples it (logprobs, a logit
  bias, penalties, a temperature above 1, `min_p` under 0.005), or if the engine has no draft records:
  with a host drafter (`--drafter hybrid`), without the head screen or the draft screen, or on an
  architecture without them. A row whose draft has no record (a draft that a stop cut off, a draft
  distribution that the rounding emptied) is drawn plainly.
- *One definition, three sites.* K14 on the device, the reference backend and the host (for a step
  the head audit or an overflow hands back) compute the row with the same operations in the same
  order: `sampled_drafts::coupled_draw`. `tests/seam.rs` holds it against `Rule::Residual` of the
  verifier on chains, variate for variate.

The first draft is drawn like any other, so it is no longer the drafter's most probable token.
Sampling it is what the rejection rule needs to keep it with `min(1, R ÷ D)` and not with `R(d)`.

### 5.4 Rollback: the indices a step returns

Conventions, with `p` the position of row 0, `b` the ring base and `E` the entries of the state ring:

- Row `r` writes its KV row and indexer key at **arena index `p + r`**: by row, not by depth, so that
  two rows of the same depth do not collide.
- Row `r` writes its GDP state at **ring entry `(b + 1 + r) mod E`** and reads the entry of its parent
  row; row 0 reads entry `b`. The ring needs **`E ≥ rows + 1`**.

`Outcome` and its `Rollback`, for an accepted path `a_0 = 0, a_1, …, a_c`:

| Output | Value |
|---|---|
| `n_emit()`, `emitted()` | `c + 1` tokens: the accepted drafts and the bonus token |
| `path()` | `a_0 … a_c`: the row committed at each depth |
| `commit_row` | `a_c` |
| `position`, `context_len` | `p + n_emit` |
| `ring_base` | `(b + 1 + a_c) mod E` |
| `moves()` | for each `i ≥ 1` with `a_i ≠ i`, in increasing `i`: the KV row and indexer key at arena index `p + a_i` go to `p + i` |
| `checkpoints()` | the GDP checkpoints the step crossed: for each multiple `P` of the checkpoint grid in `(p, p + n_emit]`, the GDP state of row `a_(P − 1 − p)`, at its ring entry |
| `prev_position`, `prev_ring_base` | `p`, `b`: what undoes the step |

- **Moves are safe in the order given.** `a_i ≥ i` and the path is increasing, so a destination is never
  a source still to be read, and every destination is at or beyond the `context_len` the step started
  from (I6).
- **The greedy path moves nothing.** The layout of §4.2 puts it on rows 0, 1, 2, …; a chain never
  moves anything, and rollback is then the two integers of version 1.
- **A move is small.** 5,940 B per moved token: 660 B in each of the 8 DSA mixers and the MTP block.
- **Rejected and dead rows leave nothing behind.** Their KV rows are overwritten by a move or lie beyond
  `context_len`, and their ring entries are never the base (I3).

### 5.5 Dead rows, stop tokens, the budget

- `VerifyInput::live` names the rows whose logits are usable; it is closed over ancestors first, and row
  0 is always live. When the walk reaches a draft that was right but whose row is dead, the token is
  still emitted, since it was sampled at a live row, and the step ends there (`live_cut`). The draft
  was simply not verified.
- A stop token ends the emission with itself (`stop_hit`); `max_emit` ends it at the request's budget.
- A ring with fewer than `rows + 1` entries, a ring base outside the ring, a `max_emit` of 0 and
  sampling parameters out of range are refused before anything is sampled.
- A row of `SparseRows` whose count is over the stride, or that the lists end before, has no candidates. Nothing is
  sampled from it: the step is refused.

## 6. Co-routing

Module `coroute`. In a latent MoE every row routes to its own routed experts and K06 reads each
distinct one once for all the rows that chose it. The bytes a longer or wider window adds are the
routed experts its rows do not share.

### 6.1 Routes, the expert union and the `Groups` record

- `route()` is the selection of K05: `key = σ(logit) + bias`, the 10 largest keys, `w = σ(logit)`,
  adaptive pruning (`min_k = 6`, `cum_mass = 0.90`), weights renormalised to `routed_scale = 3.16`.
  Given the same logits the ids and the weights are those of the reference backend, bit for bit.
  A row whose experts all weigh 0 is refused, because K05 divides by their sum.
  `set_routes()` takes the `ids` and `w` K05 wrote instead.
- `plan()` builds the **expert union**: each distinct routed expert once, in increasing id, with the
  `(row, slot, weight)` entries it serves in (row, slot) order (`union()`, `entries()`), and for every
  route its index in the union (`gather()`, `u16::MAX` for a route that is pruned, trimmed or on a
  dropped row).
- `write_groups()` writes the plan as the `Groups` record K06 consumes: 201,708 B at 8 rows, 208,708 B
  at 64. Under `CoRoutePolicy::Exact` it is the record of the reference backend byte for byte, for
  windows of 1 to 64 rows (`routes_and_groups_are_those_of_k05`).

### 6.2 Byte accounting

`ByteReport` counts what one latent MoE streams for the planned window:

| Field | Value |
|---|---|
| `routes`, `union_experts` | `(row, expert)` routes executed; distinct routed experts among them |
| `record_bytes` | `W25Q2` 1,769,472 B; MXFP4 3,342,336 B; a trellis recipe `exl3-2.0` … `exl3-4.0` 393,216·h + 58,880 B at `h` = 4 … 8 half-bits per weight ([ADR-010](ADRs/ADR-010-exl3-trellis-quantization.md)); or any size |
| `expert_bytes` | `Σ over the union of ceil(rows served ÷ rows_per_pass) × record_bytes`; `rows_per_pass` is 16 for K06 |
| `per_row_bytes`, `saved_bytes` | the same routes if every row streamed its own routed experts, and the difference |
| `dropped_rows`, `trimmed_routes` | what a budget removed |
| `stream_ms(225.0)` | `expert_bytes` at the practical bandwidth |

The router gate of a latent MoE is 3,145,728 B per launch whatever the rows (`ROUTER_GATE_BYTES`; 28 of
them are the 88.1 MB of §2). Example (`a_routed_expert_two_rows_choose_is_read_once`): three rows with
two routes each, two of the routes going where another row's go, are 4 records instead of 6: 7.08 MB,
31 µs at 225 GB/s.

The step model of §2 does not plan: it expects `92·(1 − e^(−8.46·M/92))` distinct routed experts, the
occupancy model of `[STUDY §2.3]`. How much the rows of a tree share is `[UNVERIFIED]`. Siblings have
the same context up to their last token, so they may share more than the rows of a chain;
`Window::with_experts` puts a measured union in place of the model.

### 6.3 Budgets

`plan(tree, live_in, policy, protect, format)` admits rows in the admission order of the tree and
returns the rows that run routed experts (`live_out()`): the `live_in` of the next latent MoE and,
after the last one, of the verifier. Row 0 always runs. `protect` names rows a policy may not touch,
with the rows above them.

| Policy | A row is admitted when | Mode |
|---|---|---|
| `Exact` | always | `speculative` |
| `DropRows { max_experts }` | the expert union stays within `max_experts`, or the row adds nothing to it | `speculative` |
| `DropByValue { experts_per_token }` | it adds at most `path probability × experts_per_token` routed experts to the union, or none; 40.9 at the published operating point (§2.2) | `speculative` |
| `TrimRoutes { max_experts, min_keep }` | at least `min_keep` of its routes fit, or all of them when it has fewer; routes to routed experts beyond the budget are removed and the rest rescaled to the same total | **`lossy`** |

- **Dropping a row changes no distribution.** A dropped row runs no routed expert, and it and every row
  below it are dead. No live row reads a dead row's KV rows (attention sets) or GDP state (parent
  rows), and the verifier never uses a dead row's logits (§5.5). The step emits the tokens it would
  have emitted, possibly fewer of them.
- **Trimming does.** A trimmed row no longer computes the model. Such rows are reported in `altered()`, however little
  the lost route weighed: a `speculative` step must clear them from the live set, and a step that keeps them is `lossy` and
  waits for G-Q1 and G-Q2 like every lever that changes outputs.
- **The planner is the reference of a device kernel, not a host stage.** Router logits exist in the
  middle of a step; reading them on the host would cost a synchronisation per latent MoE. On the device
  a budget sits between the selection and the grouping of `router_select` and walks `admit` (§7.2).

## 7. The seam to the device

### 7.1 Chains of lookup drafts: no new kernel

A window of row 0 and up to 7 lookup drafts fits the records of version 1: `window_ids[8]`,
`emit_ids[8]` and `cand_count[8]` of the step control block, K09's rows in order with one ring entry per
row, and a `verify_commit` that counts leading matches whatever K is. The verifier of §5 agrees with
the reference backend's `verify_commit` for K = 0…7 (`tests/seam.rs`). No kernel entry point and no
record of the ABI changes.

**The kernels take all 8 rows of a window** since 3a718e6: a row has the bits that it has alone, which the
device tests hold every kernel to. With 7 MTP drafts to a window, 32 of 32 prompts gave the tokens of K = 0
over 256 tokens each `[MEASURED]` ([M2_NOTES.md](M2_NOTES.md) §12). Before that they took 4. A longer window
failed on the device or was computed in another arithmetic than K = 0, which breaks the parity this document
rests on (finding P1-6 of the version 1 review):

| Kernel | Bound of a window's kernel | What a window of 5 to 8 rows met before | What takes it now |
|---|---|---|---|
| K13 screen, and the draft head's screen | `SPK_M2_SCREEN_ROWS` | a refusal: the engine went to `Failed` | the batch screen: up to 32 rows (`SPK_STEP_ROWS`), 8 to a window |
| K03 `linear_decode`, INT4 | `kU4MaxRows` | the FP16 path, which rounds differently | `k03_batch.cu`: 5 to 32 rows, each bit for bit as alone |
| K06 `w25_decode` | `kLineRows` | a kernel that sums in another order | `k06_batch.cu`: 5 to 32 rows (`kStepRows`), each bit for bit as alone |
| K09 `gdp_decode` | `kMaxRows`, `kMaxChain` | shared memory for 4 rows | a layout by the number of rows, up to 8 |
| K12 `smqa_attend` | `kSmqaDecodeRows` | a row's sum split over fewer blocks | the rows of a whole window split as one is |

`Backend::max_window_rows` states the bound: 8 for the CUDA backend and for the reference backend, which
computes every row on its own, and 4 (`EXACT_WINDOW_ROWS`) for a backend that does not say. The engine
clamps the K of its MTP and host windows to it and sizes the scratch of the step program with it, so a
longer window is refused before a launch (`sparkplug-models/tests/window_rows.rs`, W-1, W-2, W-4…W-6). The last test
of that file holds the bounds that the kernels' sources name against what the engine asks of them.

**Two bounds on K.** `ArchSpec::max_window_k` is the architecture's window, for whoever drafts, and
`ArchSpec::max_k` what the MTP drafter may fill of it: all of it. How many drafts it makes is the request's K. For
a request that names none it is `EngineConfig::default_k` (`--mtp-k`) at most, and as many as pay
([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)). Two stay the fastest at c1, 116.6 tok/s against 114.8, 111.8, 98.7
and 89.5 at K = 3, 4, 5 and 7 `[MEASURED]` (§7.8), so an engine with windows of 8 rows keeps a default of 2 and
leaves the rest to lookup drafts.

**The rows of a program are a second bound.** A program runs up to 16 slots, whose windows are entries × (1 + K)
rows, and the kernels take 32 at most (`Backend::max_program_rows`; 8 slots and 24 rows until c533a09).
`drafts_for_rows` leaves each of B slots 32 ÷ B − 1 drafts, whoever made them. The plan of a round (§7.6) goes no deeper
than that, and gives slots to which more depth is worth another pass over the weights a program with fewer others.

What the engine needs:

| Need | Detail |
|---|---|
| A step part without draft steps | trunk, screened head and K14 over 1 to 8 rows, and no drafter kernel. Version 1 defines no such part ([ARCHITECTURE.md](ARCHITECTURE.md) §9.1, §9.3): a `Whole` step of K drafts runs the drafter K times after K14, and `TargetOnly` stops at the head, before K14. One more `StepPart` and one graph per row count; version 1 captures the draft lengths 0, 1, 2, and capture time for eight is `[UNVERIFIED]`. |
| A host turn between steps | push the emitted tokens, query, write `rows`, `k_drafts` and `window_ids[1…K]`: 0.42 µs of CPU `[MEASURED-CPU]` (§9) and one write of the control block, about 4 µs as built ([ARCHITECTURE.md](ARCHITECTURE.md) §5.2). `verify_commit` already writes `window_ids[0]`. |
| The KV rows of the MTP block | The MTP block is a KV layer of its own, the ninth, and the first draft step writes its rows for the window. A request that never runs the MTP drafter can leave them unwritten. A request that will run it again owes them in every step: the first six launches of a draft step (K01, the norms, `eagle`, `qkv`, `dsa_append`) over the rows of the window. That is less than one draft step, so at most 0.85 ms; its own size is `[UNVERIFIED]`. |
| The MTP drafter on demand | the `DraftOnly` part of host-sampler steps, launched after a step whose bonus token the lookup drafter has no match for: the 1.70 ms a version 1 step spends on its two draft steps. |
| A longer state ring | `rows + 1` entries of 28,409,856 B (`ring_entries = max_k + 2`, as in version 1): 9 entries, 255.7 MB per slot at 8 rows, against 4 entries and 113.6 MB at 3 rows. For eight slots that is 1.14 GB more. |
| One drafter per slot | 2.7 MB by default (§9), rebuilt from the slot's token history after a prefix-cache restore at 14 to 22 ns per token `[MEASURED-CPU]`. |
| Nothing else | no weight, no artifact section, no kernel arithmetic, no ABI field. |

Scope: one stream. For several in one step: §7.6. As built, `emit_step` runs windows of 1 + K rows, M2's
step ([ROADMAP.md](ROADMAP.md) §5; K = 0 only when this section was written, before main's 408e7b2), and
this section adds to M2's step, not to M1's.

**As built**, on the CPU reference backend. The tests are `crates/sparkplug-models/tests/lookup.rs`
(H-1…H-3, H-5…H-13, H-15…H-17) and `tests/lookup_alloc.rs` (H-14). Measured acceptance on real text:
[V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md).

| Need | As built |
|---|---|
| A step part without draft steps | M2's step shapes already carry it, with no new `StepPart`. A `Whole` step of `1 + K` rows whose drafter program is `Off` runs the trunk, the head and K14's sampling and verification, and no drafter kernel. `Track` adds the MTP block's KV rows for the window. One graph per step shape, as in M2. |
| A host turn between steps | `sparkplug_core::engine::HostDrafter`: `begin` with the prompt, `predict` with what the request expects as its answer (§3.6; H-16, H-17), `proposals` before a step, `observe` behind one that ran a proposal, `extend` with every emitted token (§7.4). `Engine::open_with_drafter` takes a factory, and `sparkplug_spec::engine::factory` builds one from a `LookupDrafter` or a `HybridDrafter`. If a proposal is to run (§7.6), the engine writes its first drafts into the control block as the window. Once the engine is warm a step allocates nothing on the host outside the backend's launches, whoever drafts (H-14, HD-10), but for two things that come now and then: three allocations of the state pool for a checkpoint on the 64-token grid, and one of the channel to the client for every 32 events. |
| The KV rows of the MTP block | `Track` for a request that speculates with MTP. Its MTP KV rows equal those of a prefill of the same tokens (HD-1 and HD-12, §7.4). Their cost on the device is still `[UNVERIFIED]`. |
| The MTP drafter on demand | Behind a program whose windows were all copies, for the slots that turn out to have nothing better to go on with, if it pays: the engine decides, whoever the host drafter is (§7.4). |
| A longer state ring | `WindowLimits { max_k, ring_entries }`: up to 8 rows, at least one ring entry more than rows. `sparkplug_models::arch_with_window` builds such an architecture. `ArchSpec::max_window_k` bounds every window, and `ArchSpec::max_k` the MTP drafter's. H-1 tests host windows of 1 and 2 drafts over the 4 entries of version 1, and Y-1 and Y-5 (`tests/long_windows.rs`) MTP windows of 3 to 7 over K + 2 entries and the refusal of a shorter ring. |
| One index per slot | One drafter per request the engine can hold active, built at start and lent at admission (H-11). Host K is the smallest of `EngineConfig::host_drafts.max_k` (default 7), `max_window_k`, the backend's exact rows less one (`max_window_rows`), the request's K, the rows of a program over its slots (`drafts_for_rows`: with the 32 of a device 7 drafts for each of up to four slots, 3 for eight and 1 for sixteen), the tokens left and the capacity. |
| Parity with K = 0 | With host windows a request emits the tokens, finish reason and logprobs of K = 0, and leaves the slot the same history and state (H-1…H-3, H-5…H-13). This covers right, wrong and mixed drafts, the real lookup drafter, rollback and checkpoints, MTP beside it (HD-1), seeded sampling and logprobs, stop tokens, budget and capacity, the Q2 screen, eight slots, the prefix cache, the request's K, and the version 1 window. |

Still open:

- **Host windows on CUDA.** Not run: this work is CPU-only. The windows of up to 8 rows that have run and been timed
  there hold MTP drafts (above, §2.6). Steps of `Off` or `Track` with drafts of the host and the capture time of the
  added shapes are `[UNVERIFIED]`.
- **On by default.** `sparkplug serve`, `run` and `bench` open the engine with the hybrid drafter where
  `--drafter hybrid` asks for it, and without a host drafter otherwise, until E-S2 has timed it (§10.3).
- **Telemetry of one request.** The step records and the step series name who drafted a window
  (`telemetry::DraftSource`: `lookup` for a host drafter, `prediction` where it copied from what the
  request expects to be the answer, `forced` for a constraint that was certain of a token in it;
  HD-1, C-5), and the MTP drafter's acceptance counts its own drafts only. `EngineStats` has the
  totals (`host_draft_steps`, `host_drafted`, `host_accepted`, of these `predicted_drafted` and
  `predicted_accepted`, and `mtp_on_demand` for the programs behind them), and the `Usage` of a
  request what came of its prediction. Other per-request counts in `RequestRecord` are not built.
- **Host windows on a dense artifact.** Without a drafter in the artifact `DenseArch` (ADR-011's `dense` profile) has
  `max_window_k = 0`, so the engine lends a dense request no host drafter; the dense program's own
  windows are `BoundDense::emit_window`'s, which the engine does not drive yet. With Muse-Glimmer's DFlash-2 drafter
  ([MUSE_W7.md](MUSE_W7.md) §4) `max_window_k` is that drafter's K, 7 at most, for drafts of the host as well (3003815).
  No test has host drafts there.

The host turn gives up one thing: launching step n + 1 before reading step n ([ARCHITECTURE.md](ARCHITECTURE.md)
§9.3), an optimisation version 1 leaves open and M2 does not need. With its write of the control block the turn is
about 4.4 µs, 0.05% of the shortest step of §2.1 (9.21 ms, K = 0 at TP = 2); with the verification on the host as
well it is about 7.6 µs, 0.08%.

```rust
// A sketch of the loop of ARCHITECTURE.md §9.3 with the host turn; not engine code.
loop {
    backend.run_graph(graph_for(tree.rows()))?;     // trunk, screened head, K14; no draft step
    backend.sync()?;
    let out = ctl.read_out();                       // commit, GDP checkpoints, events: as in version 1
    lookup.extend(out.emitted());
    if let Some(m) = matched {                      // the match the verified window came from
        let refused = out.n_acc < tree.drafts() && out.flags & STOP_HIT == 0;
        lookup.observe_chain(m.len, out.n_acc, refused);
    }
    builder.begin(*out.emitted().last().expect("a step emits a token"));   // the bonus token
    matched = lookup.propose(&mut builder, 7, 1);   // one chain; without a match the window is row 0
    builder.rank(7, 0.0);
    let (k, _) = model.best_ranked_prefix(&builder, Drafter::None, Head::Screen);   // the economic K
    builder.build(k, &mut tree);                    // a chain, since one chain was proposed
    ctl.write_window(&tree);                        // rows, k_drafts, window_ids[1…K]
}
```

### 7.2 Trees: what each kernel family needs

The bound of §7.1 holds for trees as for chains: the window kernels are exact up to 8 rows.

| Kernel family | Version 1 | For a draft tree | Reads from `SpkTreeWindow` |
|---|---|---|---|
| K01, K02, K03 | per row | unchanged | `window_ids` |
| K05 `router_select` | selection per row, `Groups` across the window | unchanged without a budget. With one: between selection and grouping, walk `admit`, drop the rows that do not fit, give dead rows id −1, clear them from `live`. | `admit`, `live`, `parent` |
| K06 `w25_decode` | consumes `Groups` | unchanged up to 8 rows. In a kernel set of 16 rows per launch (§2.3) the m16 path still reads a routed expert once for the rows that chose it; how it splits a group beyond 16 rows is `[UNVERIFIED]`, and the planner counts one read per 16 rows served. As built for batches, `k06_batch.cu` takes 5 to 32 rows and reads an expert once for up to eight of the routes that chose it. | – |
| K09 `gdp_decode` | rows in order, state in registers, one ring entry per row | continue in registers while `parent[r] = r − 1`; at a jump, reload the recurrent state from the ring entry of `parent[r]`. The conv window of a row holds the inputs of its ancestors. | `parent`, `depth` |
| K11 `dsa_append` | KV row and indexer key at `p + r` | unchanged: by row, not by depth | – |
| K11 `dsa_index_topk` | positions `≤ p_t` | every committed position `< p`, and window row `j` when bit `j` of `attend[r]` is set. Ancestors keep their order by arena index, so ties resolve as in a chain and `sel` lists the same tokens in the same order. | `attend` |
| K12 `smqa_attend` | reads `sel`; no positional term | unchanged | – |
| K13 `head_screen` | per row, screen up to 8 rows | unchanged | – |
| K14 `sample_rows` | variate of position `p + r + 1` at row `r` | variate of position `p + depth[r] + 1` | `depth`, `live` |
| K14 `verify_commit` | leading matches | the walk of §5.1 over `first_child` and `next_sibling`; writes the path, `commit_row`, `ring_base`, `context_len` | `first_child`, `next_sibling`, `live` |
| after the commit | – | the KV moves of §5.4, when the path is not rows 0 … c: a small launch of its own | `parent` |

- **One graph per (rows, draft steps, head).** The tree is data behind a fixed pointer, like everything
  else that changes between steps ([CUDA_KERNELS.md](CUDA_KERNELS.md) §1.2). No graph per shape.
- **Four entry points change**: `gdp_decode`, `dsa_index_topk`, `sample_rows` and `verify_commit`; a
  budget adds `router_select`. The linear, routed-expert, attention and head kernels do not. What
  changes in the sources as they are: §7.5.
- **Coupled drafts** (§5.2) are a third change to K14 and one to the draft head: the same noise added to
  the kept candidates and to the shortlist logits.
- **Lever L3** (factors instead of full states for the rows after row 0) composes in principle, since
  the factors of the accepted path can be replayed in path order; with jumps it is not designed.
- **TP = 2.** The router, the indexer and the sampler are duplicated on both ranks
  ([ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md)), so both ranks need the window record; rows are
  not split. Every row adds 971,264 B to the exchanges of a step, which `tp2_step_ms` counts.

### 7.3 Parity with the engine

`tests/seam.rs` runs against `sparkplug-core`, a dev-dependency only:

| What | Against | Size |
|---|---|---|
| The variate of a position | `numerics::uniform_at` | 100,000 keys, bit for bit |
| The weight of a logit | `numerics::exp64`, `sampler::weight` | two tests: 400,000 arguments and the edges with 100,000 weights; 200,000 arguments over a wider range, NaN, and 50,000 weights; bit for bit |
| Sampling a row, dense and candidates, with ties and −∞ | `sampler::sample_logits`, `sample_candidates` | 20,000 rows, the same token |
| Committing a chain | `sampler::verify_commit` on a `SpkStepCtl` | 20,000 steps, K = 0…7: `n_emit`, emitted ids, `n_acc`, commit row, position, `context_len`, ring base, the previous position and ring base, the next `window_ids[0]`, the stop flag |
| The window record of a tree | `sparkplug_core::tree::SpkTreeWindow`: `new`, `check`, `children`, `path` | 4,000 random trees: the same 1,152 bytes up to 16 rows; up to 64 rows, with any set of dead rows, a record that `check` accepts and that names the same children and paths |
| Committing a tree | `sparkplug_core::tree::verify_commit_tree` on a `SpkStepCtl` | 40,000 steps of up to 8 rows, with stop tokens and dead rows: the fields of a chain's commit, the path and the KV moves |
| Routes and `Groups` | `ReferenceBackend`, `KernelCall::RouterTopk` | 120 windows of 1 to 64 rows: ids, weight bits, record bytes |
| What the census reads of a server | `telemetry::Telemetry::render_prometheus` | 100 windows between two readings: the drafts of both positions, and how many of them were right |
| Sizes of the step model | `geometry`, `GroupsLayout`, the step control block | 528 B, 132 B, the recurrent bytes of 32 mixers, 1,224,708 B of `Groups` at 8,192 rows |

A device implementation of §7.2 is held to the same oracle: `Verifier` for the walk, `CoRouter` for the
routes and the budget, `DraftTree` for the masks, and `stats::fit` for the distribution. The step as a whole
is held to the tests of §7.5.

### 7.4 The hybrid drafter: lookup drafts and the model's MTP drafter in one request

Module `hybrid`. Every window of a request holds the drafts of one of the two drafters: lookup drafts where the
text repeats itself, the MTP drafter's where it does not, each as deep as its acceptance pays for. That needs nothing
beyond §7.1: no weight, no kernel, no field of the ABI.

| The step verifies | Its drafter program | MTP drafts at hand for the next step |
|---|---|---|
| lookup drafts: up to 7 (§7.1) | `Track`: the MTP block writes its KV rows and drafts nothing | none, unless they are made on demand |
| the MTP drafts at hand: 0 to 2 | `Draft(n)`, n = 1 or 2 | n |

**In the engine the drafter proposes, and the engine decides.** `HybridDrafter` knows the text: which chains it offers for
the next window (§3.3), and how likely each draft in them is right. It does not know what a row costs, because that hangs on
the streams that share the program. So it hands over all there is, with the probabilities, and the plan of the step picks
the window (§7.6).

**Asked for a window** (`propose`, `propose_chain`, `propose_tree`), by a replay of one stream (§8) or by whoever has no such
plan, it decides itself, as if the stream were alone. The rest of this part, up to what it learns, is about that.

**What a window is worth.** Time is priced at the MTP drafter's own rate `r`: the tokens per ms of its best
cycle, a step that verifies n drafts and makes n, at the acceptance seen so far. At the published
acceptance n is 2 and `r` is 111.1 tok/s, on the measured line (§2.6). A window of n lookup drafts with path
probabilities `P₁ … Pₙ` is then worth

```text
1 + P₁ + … + Pₙ − r × (window_ms[n] + track_ms + (1 − Pₙ) × the time of MTP drafts on demand)
```

tokens more than the same time spent on MTP steps. The last term is what a copy that breaks costs: the
step after it needs MTP drafts, and this one made none. Every chain on offer (§3.3) is cut where it is worth
most, and the best of them takes the step if it is worth more than what the step would do without it. For a
chain whose every draft holds with the same probability, at the published MTP acceptance:

| Probability | Best window with room for 3 drafts, and its worth in tokens | With room for 7 |
|---:|---|---|
| 0.50 | 1 draft, −0.44 | 1 draft, −0.44 |
| 0.60 | 2 drafts, −0.22 | 2 drafts, −0.22 |
| 0.70 | 3 drafts, +0.13 | 4 drafts, +0.14 |
| 0.80 | 3 drafts, +0.59 | 6 drafts, +0.90 |
| 0.90 | 3 drafts, +1.12 | 7 drafts, +2.47 |
| 0.95 | 3 drafts, +1.41 | 7 drafts, +3.55 |

| What the window has to beat | Worth in tokens | Probability from which it does |
|---|---:|---:|
| the window of two MTP drafts at hand | 0.00 | 0.67 |
| behind a step of lookup drafts: two MTP drafts made on demand | −0.20 | 0.61 |
| no MTP draft at hand: a step of one token that makes two | −0.63 | 0.34 |
| a request without the MTP drafter: a step of one token, 68.2 tok/s | 0.00 | 0.13 |

**How deep the MTP drafter drafts** is the n of its best cycle, 1 or 2. The second draft pays while, behind a
right first one, it holds more than 0.293 of the time where the first holds 0.650 (published: 0.621), and
more than 0.337 where the first holds 0.52. On M2's bench prompt 228 of 438 first drafts held, and behind
those 99 second ones ([M2_NOTES.md](M2_NOTES.md) §3): 0.521 and 0.434, where a stream alone does better with two.
n is never 0, because a drafter that does not run cannot show that it has recovered.

**What it learns:**

- A lookup draft is rated by its kind (§3.3): the length of the match it continues, how far the earlier
  occurrences agree on it if it is the first of its chain, and what became of the token it is copied from; in a
  broken copy, by how many of its tokens have come back.
- An MTP draft is rated by its depth. Its prior is the published acceptance. (The engine keeps its own count of them for
  every request, and starts from what main's decode suite had: `k::Acceptance`. Where it picks K it goes by the draft head's
  score of each draft too, which this drafter is not shown.)
- A prior weighs as much as 8 observations. Each observation fades the earlier ones of its kind, by 0.98 for
  lookup drafts and 0.97 for MTP drafts.
- **Every chain on offer is compared with the tokens that were emitted, whether or not the step ran it.** The
  gate of `LookupDrafter::economic_over` learns only from the chains it lets through, so once shut it can stay
  shut.

**Why no token can change.** A drafter decides what a window holds; verification decides what is emitted.
K14 keeps a draft only where it is the token sampled for its row with the variate of its position (§5.1), so
a request emits the tokens of K = 0, at temperature 0 and above it (I8). Above 0 that gives nothing away
against rejection sampling: both kinds of draft are functions of the context, not draws, and such a draft is
accepted with the trunk's own probability of its token under either rule (§5.3).
`crates/sparkplug-spec/tests/hybrid.rs` runs both rules over the drafter's own windows.

**On demand.** A program whose windows are all lookup drafts makes no MTP drafts, and leaves in its buffers what a draft
step reads: the trunk's readout of every row and the token sampled at it. Once its tokens are known, so is which copies go
on and who has nothing better for the next step. If MTP drafts pay for them, the engine writes the control blocks the
program started from and runs its `DraftOnly` half with `Draft(n)`. That half writes the MTP block's KV rows again with the
same values, verifies the windows again, and drafts behind the token that each slot emitted last. Its verification has to
end where the first one did, whose tokens are committed; otherwise the request fails and the engine stops, as after any
device error. The cost is the draft steps, 0.85 ms each, and one more submission and read of the control block, 0.1 ms
`[ASSUMPTION]`. Nothing is drafted behind the last step of a request.

**The seam.** What the engine asks of a host drafter, and tells it (`HostDrafter`):

| Call | When | Without it |
|---|---|---|
| `begin(prompt)` | a request gets the drafter | – |
| `predict(prediction)` | right behind that, if the request says what it expects to answer (§3.6) | the prediction is left out |
| `proposals(most, out)` | once for every step that has room for a draft: all the chains there are, two at most, of up to `most` drafts each. Of every draft how likely it is right behind the ones before it, and of every chain whether it is copied from the prediction. | the one chain of `propose`, from a drafter that cannot tell how likely it is right |
| `observe(drafted, accepted, refused)` | behind a step that ran one of them, or the first drafts of one | – |
| `extend(emitted)` | behind every step, that of the first token included | – |
| `predicted()` | at the end of the request: the two counts of §3.6 | 0 and 0 |

The drafter is not shown the MTP drafts, and is not asked about them. So a chain that begins with some of them and goes on
with a copy (`Shape::Joined`, §4.5) does not come up, which is worth 0.4 % at most.

**To run it** on a device, with windows of up to 8 rows over a ring of 9 entries, five GDP states (142 MB) per
slot more than version 1. The default architecture has version 1's windows and holds lookup drafts to 2. On the
command line this is `--drafter hybrid`, of `serve`, `run` and `bench`, and `--host-drafts N` for shorter windows:

```rust
let arch = arch_with_window(store.as_ref(), &router, WindowLimits::for_k(7)?)?;
let drafter = HybridDrafter::new(HybridConfig::default())?;
let engine = Engine::open_with_drafter(cfg, parts, Some(sparkplug_spec::engine::factory(drafter)))?;
```

The engine plans by its own step times (`EngineConfig::k_policy`, `--step-costs`). `HybridConfig::costs` (`StepCosts`) holds
those that the drafter weighs tokens against where it is asked for a window: the measured line of §2.6 by default, and
`StepCosts::of` has the step model's. What the drafter is worth: [V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §4 for
one stream, §7 for several.

**In the engine's step loop.** Up to `step_batch` slots decode in one program, and the first token is a step like
any other ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)). The host's turn sits in that loop (`engine/step.rs`; what
one request has at hand is in `engine/window.rs`), as follows:

| Part of the turn | Where |
|---|---|
| What a window can hold | `Drafting::look_with_confidence`, from `step_entry`, once for every slot and step, before the plan (`look` is the same without the draft head's scores, for the replays). It asks the drafter for its proposals. For every depth from 0 to 7 the window then begins the chain that is expected to emit the most tokens: a proposal, or the MTP drafts that the last program left. The request's constraint cuts each where it breaks the rules, and carries it on where the text is certain. |
| How likely the drafts are right | The hybrid drafter says so. For the MTP drafts, the certain text and a drafter that cannot tell, the engine goes by how often such drafts for the request were right so far (`k::Acceptance`), whether a row verified them or not. Of an MTP draft the screened draft head has a score as well (`SpkStepCtl::draft_confidence`, since ba361fc). Where the engine picks K, the score stands in place of the count for the drafts at hand, and is averaged with it for those to be made next ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md#what-a-row-is-worth)). |
| Which slots share a program, and how deep it is | `plan_steps`, for all slots of the round together (§7.6). |
| The window | `Drafting::write` puts the drafts into the entry's control block, unless they are the MTP drafts that are there already. `place` writes the blocks before every program with a window that the host wrote, also where rows and K are those of the step before. |
| MTP drafts for the step after | `KRule::make`, for each program of the plan: as many for all of its slots as pay for them together. A slot that copies counts as likely as its copy breaks. None where all windows are copies. |
| A prediction (§3.6) | Right behind `begin`, where a request is admitted (`lend`). `Proposal::predicted` says that a chain is copied from there, for the counters. Not wired up: the place for one that thinks first, which is `commit_step`, behind the token that ends the thinking. |
| `observe`, `extend` | In `decode_step`, behind the program and before its commit (`Drafting::observe`). |
| Drafts on demand | `draft_on_demand`, behind that and before another program overwrites its readouts. The `DraftOnly` half runs once over all entries, from the control blocks they started the program with. An entry with no use for them gets drafts too, which changes no token (HD-13). The clients get the tokens of the step behind it. |
| The first token | Its step has a window only where the request has a prediction, whose first tokens are then in it. Otherwise it is the last token of the prompt, and nobody is asked for drafts: HD-3, HD-11 and the replay count on that. |
| Rows | `Limits::max_step_rows` is one entry's window: the wider of the MTP drafter's and the host's, within `max_window_rows`. A program has `Backend::max_program_rows` rows at most (`Limits::max_program_rows`): 32 on the device (`SPK_STEP_ROWS`), 128 on the reference backend. |

**Tests**, in `crates/sparkplug-models/tests/hybrid_drafter.rs` (HD-10 in `lookup_alloc.rs`), on the tiny
fixture and the reference backend:

| Test | Establishes |
|---|---|
| HD-1 | Windows of both drafters in every order and with every outcome emit the tokens of K = 0 and leave its slot: both recipes, the full head and the screen, a fixed K and the engine's, whatever the drafter says of its drafts. |
| HD-2 | Drafts made on demand are those the step's own program would have made. |
| HD-3 | The calls of the seam, one by one, in order. |
| HD-4 | With a seed, tokens and logprobs are those of K = 0. |
| HD-5 | A stop token, the token budget and the slot's capacity end a request as at K = 0; nothing is asked for behind the end. |
| HD-6 | Two slots side by side, and the prefix cache. |
| HD-7 | The shipped drafter on answers that quote their prompt, with windows of up to 8 rows and of 4: deep lookup windows inside a quote, drafts on demand behind it, the tokens of K = 0. |
| HD-8 | The MTP drafter's depth follows its acceptance, down and up again. |
| HD-9 | A second verification that ends elsewhere than the first fails the request, emits nothing more and stops the engine. |
| HD-10 | A warm step of 1, 4, 8 and 16 slots allocates nothing with the drafters that ship, nor does a program that makes drafts behind it (§7.1). |
| HD-11 | `replay_engine` (§8) counts the steps the engine runs, whose windows they are, what was accepted and the programs behind them: with both drafters and with either alone, at a fixed K and at the engine's. |
| HD-12 | Slots with windows of the host's, of the MTP drafter's and of one row share a program. Each emits what it emits alone at K = 0, and its slot holds the MTP rows of its conversation. |
| HD-13 | Behind a program of copies the MTP drafts are made for all of its slots at once, if they pay there. |
| HD-14 | MTP drafts that a program makes for one slot are at hand for all of its slots in the next step. |
| HD-15 | A request's prediction, beside the MTP drafter: the answer itself, one with a token in thirty changed, and another text change no token, at temperature 0 and with a seed. With the first every window emits 8. |
| HD-16 | What came of a prediction, in the request's usage and in the engine's counters: all of it, all but the tokens that changed, or nothing; the same with windows of 2 rows; and 0 and 0 where there was none, or no drafter for it. |

`crates/sparkplug-models/tests/isolation.rs` runs up to 16 requests side by side with either drafter, with requests that come,
leave and resume from the prefix cache, and compares each with itself alone (ISO-11 for the drafters).

### 7.5 The step of a draft tree: the reference, and how to lower it

`sparkplug_core::tree` is §7.2 in code: one pass over the trunk verifies several continuations, for instance
the MTP drafter's chain beside one the lookup drafter found. The reference backend runs it
(`reference/tree.rs`). It is there to be lowered against: the engine runs no trees, and
[ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md) builds no tree kernel for the device before its E-S4
says GO.

**The contract.** A row of a tree computes, bit for bit, what the last row of a chain over its root path
computes. K14's rule then emits the tokens of K = 0 whatever the tree holds (I8).

**The launches.** `TreeSink` wraps a backend and turns the step program of a chain into a tree's:

```rust
// `record` is the device address of the window record (§4.4); `shape.k` counts the drafts of the tree.
bound.emit_step(shape, &mut TreeSink::new(backend, record, slot, &geometry))?;
```

Launches pass through as they are, except these, up to K14's verification:

| In a chain's program | Goes to `Backend::launch_tree` as | What differs |
|---|---|---|
| K09 | `TreeCall::GdpDecode` | Row `r` continues the recurrent state and the conv window of row `parent[r]`. |
| K11 with a top-k | `TreeCall::DsaIndex` | Row `r` selects among the committed positions and the window rows in `attend[r]`. The append is a chain's, at arena index `p + r`. |
| K14 | `TreeCall::SampleVerify` | The variate of position `p + depth[r] + 1`; the walk of §5.1. |
| nothing, behind the verification | `TreeCall::KvCommit` | The moves of §5.4 in every KV layer, the MTP block's included. |

What follows is a chain's again: the MTP drafter's passes over one row at the new position.

- **No ABI change.** A `TreeCall` is no `KernelCall`, so the 14 kernel families, the C header and every
  backend that matches on them stay as they are. A backend without these launches answers `Unsupported`, and
  its `has_tree_kernels` is false.
- **One graph per row count.** The record is data behind a fixed address, like the control block: a captured
  step serves every tree of as many rows (TV-6).
- **A chain is a tree.** On a chain's record every launch gives the chain kernel's result bit for bit (TV-8).
  That is the first thing to hold a lowering to, before it sees a tree.
- **The host answers for the record.** The reference checks it (`SpkTreeWindow::check`), its tokens against
  the control block's, and the rows of the launch against its own (TV-9). A kernel takes them on trust.

**Lowering it to CUDA.** Read from the kernel sources of this branch and of main c4dafdd, which has rewritten
K11 with the same semantics. Nothing here was compiled or run. Main has changed K05, K09, K11 and K12 again since
(411c82a, cc72df5, 3a718e6): read them anew before starting. K09 at decode is one kernel since 411c82a, `k_gdp_step`
(`k09_decode.cu`); the `k_gdp_prep` and `k_gdp_scan` that are left are the prefill's (`k10_prefill.cu`).

| Kernel | What assumes a chain | For a tree |
|---|---|---|
| K09 `k_gdp_prep` | `conv_silu` reads the taps `r`, `r + 1`, `r + 2` of one sequence: the 3 inputs of the start state's conv window, then the rows of `u` (`gdp_tap`) | Taps `depth[r]` to `depth[r] + 2`. A tap `t ≥ 3` is the row of `u` of the ancestor at depth `t − 3`, at most three steps up `parent`. |
| K09 `k_gdp_scan<false>`, the state | the rows run in order on the state `S` in registers | Before the decay of a row `r > 0` with `parent[r] ≠ r − 1`, load `S` from ring entry `ring_base + 1 + parent[r]`, at the offsets of `gdp_store`. The same thread stored it there earlier in the launch, so this needs no barrier. (Threads past the last state row, of which NemoChonk-Nano's sizes leave none, load a value nobody uses.) The ring has `rows + 1` entries, so none that is still needed is overwritten. |
| K09 `k_gdp_scan<false>`, the conv windows | `gdp_put_window` stores the inputs `r + 1` to `r + 3` of that sequence | Inputs `depth[r] + 1` to `depth[r] + 3`, found as in `k_gdp_prep`. |
| K11 `k_dsa_select` | row `r` sees `p + r + 1` positions | It sees `p + popcount(attend[r])`, the number to compare with `topk`. Up to `topk`, `sel` lists 0 to `p − 1` and then `p + j` for the rows `j` of `attend[r]`. Beyond, the window positions whose bit is clear stay out of the histogram and out of the compaction. The loops and the bounds against the stride and the capacity stay at `p + r + 1`. |
| K11 `k_dsa_append`, `k_dsa_scan` | – | Unchanged. The scan scores every position up to `p + r`, and the selection leaves out those the row does not see. |
| K14 `k_sample_verify` | the variate of `position + r + 1`; a loop over the leading matches | `position + depth[r] + 1`; the walk. `emit_ids`, `n_emit`, `commit_row`, `ring_base` and `window_ids[0]` follow from the rows of the path, as in `verify_commit_tree`. |
| A new one behind K14 | – | The KV moves: 660 B per move and layer, 9 layers. A row can be the source of one move and the destination of the next: read every source before the first write, or move in the order given. |
| K01, K02, K03, K05, K06, K12, K13 | – | Unchanged, up to the rows they compute exactly (§7.1). |

- **L3 stays off.** It stores most rows after row 0 as the factors of a chain, so `TreeSink` clears its flag
  (`SPK_GDP_FACTOR_COMMIT`).
- **The dual stream.** `Backend` has `fork`, `lane` and `join`, whose defaults run the calls in issue order.
  `TreeSink` forwards them, so a tree's step keeps the overlap.
- **Several slots in one program.** Since c3aec67 the calls that `TreeSink` rewrites have an `entry_rows`. A
  tree's step is a program of one entry, and the sink refuses any other.

**The tests a lowering has to pass** are in `crates/sparkplug-models/tests/tree_window.rs`: nine shapes of up
to 8 rows, four of them within 4, both recipes, contexts on both sides of `topk`. The oracle is the same
program without a tree on the same backend, so a device is held to its own bits. The driver, `Seam`, uses
`ReferenceBackend` through the `Backend` trait alone: a device run puts the CUDA backend in its place, with a
`sync` before each read. The kernels one by one compare with the reference backend, as the chain kernels do
in `sparkplug-cuda/tests` (`gdp.rs`, `dsa.rs`, `sample.rs`).

| Test | Compares | With |
|---|---|---|
| TV-1 | every row's logits, KV rows, indexer keys, GDP state and sampled token | the last row of a chain over its root path |
| TV-2 | the slot after a step that accepts the path to any row, and the MTP drafts behind it | K = 0 after as many tokens |
| TV-3 | generations with a tree in every step, greedy and seeded, both heads, every drafter program | the tokens and the slot of K = 0 |
| TV-4 | MTP drafts on demand behind a tree's step | the drafts and the slot of K = 0 |
| TV-5 | steps whose tokens the host samples | the tokens and the slot of K = 0 |
| TV-6 | one captured graph per row count, run for every tree of that size | the tokens and the slot of K = 0 |
| TV-7 | a stop token, or a row whose state may not be committed, on the accepted path | K = 0 after as many tokens |
| TV-8 | the program on a chain's record, all it wrote | the program of a chain |
| TV-9 | records and launches that do not fit the window | refused, and a backend without tree launches says so |
| TV-10 | the trees `sparkplug-spec` makes of the two drafters' chains, end to end | the tokens and the slot of K = 0 |

**What the engine still needs** to run trees; none of it is built:

- a call of `HostDrafter` that takes a tree. `HybridDrafter::propose_tree` makes one (§4.5), and
  `DraftTree::fill_window` its record. (TV-10 makes its trees with `TreeBuilder` and
  `StepModel::best_ranked_prefix`.) With it the address of a record, and a graph key that tells a tree's step
  from a chain's;
- the committed tokens and GDP checkpoints of a step by the rows of its path (`SpkTreeWindow::path`):
  `window_ids[path[i]]`, and ring entry `ring_base + 1 + path[i]` from the base the step started at;
- for steps whose tokens the host samples, each row's own position, and the `DraftOnly` half through the sink
  even without a drafter, for the KV moves (TV-5);
- `TreeSink::committing_only` for MTP drafts on demand behind a tree, or the trunk's rows move twice (TV-4);
- `SpeculationConfig`, which refuses trees under the `moe` profile until E-S4.

**What trees are worth.** Their branches can come from two places:

- **The lookup drafter's chains beside the MTP drafter's** (§4.5). Over the replay corpus such trees make 0.2 % more tokens
  per second than windows of one chain with up to 4 rows, and 0.4 % more with up to 8 `[ESTIMATE]`
  ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §6). Chains that join both drafters gain as much, without a tree
  kernel. This does not justify the kernels, and `HybridConfig::shape` is `Chain` unless it is set.
- **The draft head's second choice.** What it would have to bring in, what is known of it, and the rule that decides: §7.8.

### 7.6 Several streams in one step: the plan

**Why drafters cannot decide alone.** A program reads the trunk's weights once for all of its rows, whoever they
belong to. A lone stream pays 14 ms before its first draft, so a few more rows are cheap beside that. In a batch
the others share those 14 ms, and every row is time that all of them wait. And all windows of a step program
have one depth: beside seven streams with one draft each, a stream with 7 would turn 16 rows into 64, 42 of
them padding, and one program into two. What programs take, by the table that the engine goes by without a
file (`StepCosts`, [ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md#what-a-row-is-worth)): three of them were timed `[MEASURED]`, the
others are `[ESTIMATE]`:

| Program | Rows | ms |
|---|---:|---:|
| 1 stream with two MTP drafts, and two more made | 3 | 18.2, timed |
| 1 stream with 7 lookup drafts, `Track` | 8 | 24.7 |
| 3 such streams | 24 | 42.0 |
| 4 streams with two MTP drafts each, and two more made | 12 | 33.9 |
| 4 streams with 3 lookup drafts each, `Track` | 16 | 35.4 |
| 8 streams without drafts and drafter | 8 | 27.6 |
| 8 streams with one MTP draft each, and one more made | 16 | 38.7, timed |
| 8 streams with two MTP drafts each, and two more made | 24 | 50.1, timed |

**So the work is shared out.** What a stream's text offers only its drafter can tell. What a row is worth only the engine
can, which knows who shares the program:

| Question | Who answers it | What by |
|---|---|---|
| What could a stream's next window hold, at each depth from 0 to 7, and how many tokens would it emit? | `Drafting::look_with_confidence`, from the proposals of the stream's drafter, the MTP drafts at hand and its constraint | the text (§3.2, §3.3), how often such drafts were right for this request, and the draft head's score of each MTP draft (§7.4) |
| Who shares a program, and how deep are its windows? | `plan_steps`, for all streams of the round at once | those tokens, and the table |
| How many MTP drafts are made for the step after? | `KRule::make`, for each program | how often they were right, how likely each slot has use for them, and the table |
| Which tokens come? | verification, and nobody else (§5.1) | the trunk |

[ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md#what-a-row-is-worth) has the rule: what a token of a stream is worth, how the plan
with the most of it per ms is found, and what was tried and left out. What matters here:

- **Bounds**: 16 entries and 32 rows to a program (8 and 24 until c533a09) and 8 rows to a window on the device
  (`EngineConfig::step_batch`, `Backend::max_program_rows` and `max_window_rows`), and as many drafts to a window as the
  state ring has room for. Every stream is in one program of the round and has one row at least. All windows of a program
  are as deep as its `k`; one with fewer drafts of its own is padded.
- **Who can share a program**: streams that agree in all four fields of `StepClass`: whether the host samples, whether
  the screen serves the step, whether the MTP drafter runs, and whether there is room behind the slot for the padding.
  Those that agree in the last two can share one that the host samples, if that is faster than a program for each kind.
- **No stream sees another one's drafts.** An active request has a drafter to itself, and what that one offers is a
  function of the request's own tokens, of where its steps ended, and of how often each kind of copy held so far
  (ISO-11 in `isolation.rs`).
- **A drafter is kept when its request ends.** `begin` forgets the text of the last request and keeps what was learned
  of each kind of copy (§3.3), which the next one starts from. A drafter that is new for every request makes about the
  same: within 0.9 % on this repository's texts, and 0.1 % on the model's own `[ESTIMATE]`.
- **The plan is a function** of what the streams' windows can hold, of the table and of how many programs have run. So under
  TP = 2 both ranks can make the same one for themselves.
- **It takes the host** 7.5 µs for eight streams on an X925 core, with the drafters' own work and everything the engine asks
  of them in a step `[MEASURED-CPU]` (§9), and allocates nothing (§7.1).

**What it is worth** `[ESTIMATE]`: tokens per second of all streams together, over the replay corpus beside a stand-in for the
MTP drafter that is as good at copies as the baseline's logs have it, and the gain over the MTP drafter alone under the same
plan ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §7.2):

| Text | Streams | MTP drafts alone | Hybrid, as deep as there are drafts | Hybrid under the plan, up to 3 drafts | Up to 7 |
|---|---:|---:|---:|---:|---:|
| This repository's | 1 | 126.5 | 148.9 (+17.7 %) | 142.0 (+12.3 %) | 157.4 (+24.5 %) |
|  | 2 | 194.9 | 199.5 (+2.4 %) | 212.3 (+8.9 %) | 223.8 (+14.8 %) |
|  | 4 | 271.8 | 263.1 (−3.2 %) | 285.3 (+4.9 %) | 293.9 (+8.1 %) |
|  | 8 | 369.5 | 371.2 (+0.5 %) | 378.8 (+2.5 %) | 379.6 (+2.8 %) |
|  | 16 | 375.1 | 371.5 (−1.0 %) | 398.2 (+6.2 %) | 397.6 (+6.0 %) |
| What the model itself wrote | 1 | 112.6 | 111.2 (−1.2 %) | 115.1 (+2.3 %) | 117.1 (+4.0 %) |
|  | 2 | 173.9 | 153.5 (−11.7 %) | 175.3 (+0.8 %) | 175.7 (+1.1 %) |
|  | 4 | 244.4 | 244.7 (+0.1 %) | 245.4 (+0.4 %) | 245.7 (+0.5 %) |
|  | 8 | 344.9 | 344.8 (0.0 %) | 346.1 (+0.4 %) | 346.0 (+0.3 %) |
|  | 16 | 344.6 | 344.7 (0.0 %) | 347.0 (+0.7 %) | 346.7 (+0.6 %) |

The fourth column is the fixed K: every draft there is in programs of up to three streams, and one draft in larger ones.
The programs of these replays have 8 streams and 24 rows at most, as the device's had until c533a09.

**What it leaves:**

- **The plans are as good as the times are.** Neither a step with `Track` has been timed nor one of several streams with
  more than 3 rows each (§10.3).
- **New text pays for the copies beside it.** The plan is the best one for all streams together, and not for each: a stream
  of prose is 8 % slower beside one other stream of this repository's texts, 7 % among four, and 1 % or less among eight and
  sixteen `[ESTIMATE]`. No option bounds that yet.
- **Ragged programs.** If a program held the rows its windows ask for, and no padding, it would be worth another 10 % to 12 %
  at four streams and 7 % to 9 % at eight. The kernels find the entry of a row as `row ÷ entry_rows`; they would have to look
  it up in a table. `[ESTIMATE]`: replayed at the step times of d97241c with the coordinator, a planner of this crate that no
  engine called and whose search is now the engine's (its last version: 62ffaa6).
- **More step graphs.** Programs of up to 8 entries and 24 rows come in 44 combinations of entries and depth, or 30 with
  windows of up to 4 rows, where K ≤ 2 has 24. Those of up to 16 entries and 32 rows (c533a09) come in 69, 50 and 42. Each
  of them comes with `Track`, `Draft(1)` and `Draft(2)`. A shape is captured the first time it runs, for 2.2 to 2.5 ms at
  c1 (9f6d1cd). For batches this is `[UNVERIFIED]`.

### 7.7 How deep windows go

The tables of this section are for programs of 8 streams and 24 rows at most, the device's until c533a09, but for the
second one: it has the copies in programs of 16 streams and 32 rows.

**Copies.** What the plan makes of a round in which every stream copies, by the engine's table: how many drafts a window has,
where a draft behind right ones is right as often as the first column says, and in brackets how many streams share a program
if it takes more than one `[ESTIMATE]`:

| A copy goes on | 1 stream | 2 | 4 | 6 | 8 | 16 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 1 | 1 | 1 | 1 | 0 | 0 (8 + 8) |
| 0.5 | 2 | 2 | 1 | 1 | 1 | 1 (8 + 8) |
| 0.6 | 2 | 3 | 2 | 1 | 1 | 1 (8 + 8) |
| 0.7 | 4 | 3 | 3 | 3 | 2 | 2 (8 + 8) |
| 0.8 and 0.9 | 7 | 7 | 5 | 3 | 2 | 2 (8 + 8) |
| always | 7 | 7 | 5 | 7 (3 + 3) | 5 (4 + 4) | 7 and 5 (3 + 3 + 3 + 3 + 4) |

The same with 16 streams and 32 rows to a program, as `plan_steps` has it now `[ESTIMATE]`. The engine's table has no times
of its own for more than eight streams. It carries on the last two in a straight line, by which a second row costs 0.81 ms a
stream at sixteen and 1.13 at eight. So the last column says less than the others. By the table of `tools/step_sim`
(`step_costs.json`, kernels of 6562d82), which has such programs, it is 0 at 0.3 and the same from 0.5 on. No test holds this
table. It comes from a copy of the plan in Python that gives every cell of the first one:

| A copy goes on | 1 stream | 2 | 4 | 6 | 8 | 16 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 1 | 1 | 1 | 1 | 0 | 1 |
| 0.5 | 2 | 2 | 1 | 1 | 1 | 1 |
| 0.6 | 2 | 3 | 2 | 1 | 1 | 1 |
| 0.7 | 4 | 3 | 3 | 4 | 2 | 1 |
| 0.8 | 7 | 7 | 6 | 4 | 3 | 1 |
| 0.9 | 7 | 7 | 7 | 4 | 3 | 1 |
| always | 7 | 7 | 7 | 4 | 7 (4 + 4) | 7 (4 + 4 + 4 + 4) |

- **From four streams on it is the rows of a program that bound them.** 24 rows are 6 for each of four windows, 4 for each
  of six and 3 for each of eight. 32 are 8, 5, 4, and 2 for each of sixteen.
- **Another pass over the weights for deeper windows pays only for copies that are nearly certain**, as those of a prediction
  that has held for a while.

**Real text**, all streams writing the same kind of it: the best bound on the drafts of a window, and what the engine gains
over the MTP drafter alone at its best fixed K `[ESTIMATE]` ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §7.5 has every K
from 0 to 7):

| Kind of text | 1 stream | 4 streams | 8 streams |
|---|---:|---:|---:|
| Edits, renames and quotes | 7: +63 % | 5 to 7: +27 % | 2 or more: +8 % |
| JSON | 7: +27 % to +30 % | 5 to 7: +12 % to +13 % | 2 or more: +4 % to +5 % |
| Other code | 2 to 4: +2 % to +7 % | 1 or 2: 0 % to +2 % | 1: 0 % |
| Prose | 2 or 3: 0 % to +4 % | 1 or 2: 0 % to +1 % | 1: 0 % |
| Math | 3: +5 % | 2: 0 % | 1: 0 % |

- **Nobody has to say what kind of text a request will write.** The engine changes the depth from step to step. That puts it
  up to 6 % ahead of the best fixed bound, and never more than 0.4 % behind it, in three sets of draws.
- **Against the fixed K** that the gates go by, `--k-policy fixed`: two MTP drafts up to three streams and one for more
  (d97241c). With the MTP drafter alone the plan makes up to 5 % more at four streams on this repository's texts, where two of
  its drafts pay in larger programs as well, and up to 0.5 % less for a stream alone.

### 7.8 The census, and when trees are built

Module `census`, and the example of that name. They read what a run wrote down about its drafts and its routes, which
is what E-M3 and E-M4 of [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md) ask for, and say what follows:

| What it reads | What it takes from it |
|---|---|
| Windows of the MTP drafter, one JSON object per line: `{"ranks": [1, 1, 3]}`. Of every position up to the first draft that was wrong, which candidate of the draft head the token was: 1 is the draft itself, 0 none of the first 8. | How often drafts hold by position, and how often the second candidate is right where the first is wrong. |
| Routes, one JSON object for a window in one block: `{"chain": [[3, 17], [3, 40]], "siblings": [[3, 9]]}`. The experts of its rows, and those of rows that hold another candidate for the position of one of them. | How many experts M rows read together, and how many of a sibling's the chain reads anyway. |
| Two readings of the `/metrics` of a server, sparkplug's or a vLLM | How often drafts hold by position. Of a vLLM with one stream, also the experts that 3 rows read together. |
| The log of a vLLM server, and the texts it wrote meanwhile | How often the MTP drafter is right at tokens that the text copies ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §4.5). |

The engine writes neither of the first two yet: that takes a log on the device (§10.3). The replay of `sparkplug-eagle3`
(`--ranks`, [ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §2.7) writes the first for a text exported from the
trunk, but none has been exported yet. A server's `/metrics` has the drafts of all seven positions of a window. So how often
those hold can be read off one that runs today:
`census -- --counters before.txt after.txt`.

**What a sibling costs** `[ESTIMATE]`. A sibling is a row that holds another candidate than the first for its position. It
is a row of main's fits (§2.6; `census::BatchCosts`, not the engine's table) with two things put right. Such a row has the
6.72 experts in it that the third row of a window is expected to add, and a sibling adds only those that no other row reads.
And it starts from another GDP state than the row before it left, which is 0.11 ms.

**What an expert costs**, one more in each of the 28 blocks, is known less well. The two fits take the two ends:

- **0.20 ms by its kernel** goes with the batch fit. K06 reads an expert in two launches. For 24 routes over 24 experts they
  take 99.1 and 98.3 µs, and for 24 over 12 they take 52.7 and 59.0 `[MEASURED]` (main at e9a437f).
- **0.13 ms by whole steps** goes with the line. In the sweep of §2.6 main also gave all streams one and the same prompt. By
  the times of their chunks (`f1-std.json`) the streams then were at two places of one text, a step
  apart. So a step had 4 different rows, not 8 or 16, and in every block some 19.6 or 42.6 experts fewer. It was 3.77 ms
  shorter at four streams (25.48 ms) and 5.53 at eight (40.02) `[MEASURED]`: 0.19 and 0.13 ms for an expert.
- **There may be less to save than that.** In five passes of that sweep, at T = 0 and 0.6, all streams were at one place,
  which halves the different rows once more. Those steps were no shorter: 25.3 ms against 25.6 at four streams, 40.2
  against 40.1 at eight `[MEASURED]`. The experts' kernels run beside the mixers', and once they are done first, fewer
  experts save nothing. Where that point is for a stream alone nobody has timed (§10.3).

**What it has to bring in.** The first draft of the baseline's MTP drafter was right in 67.6 % of the windows and the
second behind it in 59.6 % `[MEASURED]`. So at the first position a sibling can be right in 32.4 % of the windows at most.
Below, the share of those that it has to make up for. The first number of each pair goes by the batch fit and 0.20 ms for an
expert, the second by the line and 0.13. A dash means more than all of them:

| Streams | Of its experts, others read | Its row, ms | Pays at a path probability of | To break even, % | For 3 % more tok/s, % |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 % | 2.20 / 2.25 | 0.25 / 0.25 | 76 / 78 | 96 / 98 |
| 1 | 50 % | 1.35 / 1.70 | 0.15 / 0.19 | 47 / 59 | 63 / 76 |
| 1 | 80 % | 0.85 / 1.37 | 0.10 / 0.15 | 29 / 48 | 43 / 64 |
| 1 | 100 % | 0.51 / 1.15 | 0.06 / 0.13 | 18 / 40 | 30 / 55 |
| 2 | 80 % | 1.12 / 1.55 | 0.18 / 0.27 | 55 / 82 | 72 / – |
| 2 | 100 % | 0.78 / 1.33 | 0.12 / 0.23 | 38 / 70 | 53 / 89 |
| 3 | 100 % | 1.00 / 1.47 | 0.20 / 0.31 | 61 / 95 | 78 / – |
| 4 | 100 % | 1.17 / 1.58 | 0.27 / 0.38 | 83 / – | – / – |
| 8 | 100 % | 1.58 / 1.85 | 0.48 / 0.57 | – / – | – / – |

**The rule** for trees against chains, in the order in which it is cheapest to apply:

1. **Four streams or more: NO-GO, whatever a census shows.** Say a sibling costs no expert of its own, and the second
   candidate is right wherever the first is wrong. That is still less than 3 % more tokens per second.
2. **Up to three streams: count the ranks first (E-M4).** With one stream it is NO-GO if the second candidate is right in
   less than 28 % of the windows whose first draft is wrong, which is 0.09 of all windows. With two the bar is 53 % and with
   three 78 %, or 0.17 and 0.25 of all windows. No route census can turn that around, so none is needed.
3. **Then the routes (E-M3 b), for a stream alone.** GO if it is right in 76 % of them and half of a sibling's experts are
   read anyway, or in 64 % and four fifths are: 0.25 and 0.21 of all windows. That is 3 % more tokens per second at both
   ends of what is known.
4. **In between: NO-GO for now.** `census` gives the gain at the measured share at both ends. If it is 3 % at one of them
   alone, the timings that they differ on come first (§10.3, the second item).

The bar of 0.09 goes by the cheapest row a lone stream's steps speak for, 1.22 ms (§2.6), and by 0.13 ms for an expert. The
batch fit has 0.10. The longer windows make a row 1.49 ms, and the bar 0.13. The GO of the third rule would then take 0.16
and 0.12 at the first of these prices, and 0.20 and 0.16 at the last, so the timings may well decide.

`Verdict::go` is that rule for any acceptance, any share and any number of streams. It takes the place of the two bars
that ADR-012 has for E-S4, 0.08 of all windows at 80 % and 0.19 at 50 %. Those go by the step model, where such a row
costs 0.4 to 0.95 ms, and ask it to break even and no more.

**What is known already** `[MEASURED]`, from the baseline (vLLM with the same checkpoint and the same MTP drafter, at T = 0
unless it says otherwise):

- **Ranks: nobody has counted them.** Until somebody does, trees are closed, for the MTP drafter's candidates as for the
  chains of two drafters (§7.5).
- **Three rows share more than planned.** With one stream and two drafts, a block's 3 rows read 19.92 experts together
  where the occupancy model has 22.53 for as many routes (−11.6 %), and 18.76 for 22.20 at T = 0.6 (−15.5 %). So chains
  cost no more than planned, as far as 3 rows go. E-M3 (a) asks about 5 and 8, which have not been seen.
- **A third draft holds and does not pay.** With three MTP drafts to a window the third was right in 58.3 ± 1.2 % of the
  1,578 windows that got there, behind 61.5 % and 55.4 %. ADR-012 asks for 55 % before it tries K = 3 (E-S1). But at what
  a row costs, a third draft makes a lone stream 3.4 % (batch fit) or 0.2 % (line) slower; behind the 67.6 % and 59.6 %
  above it is 2.4 % slower or 0.9 % faster `[ESTIMATE]`.
- **Main has tried it since, and K = 2 stays.** A lone stream made 116.6 tok/s with two drafts, and 1.5 %, 4.1 %, 15.4 %
  and 23.2 % less with 3, 4, 5 and 7 `[MEASURED]` (3a718e6, the c1 prompt at T = 0, three warm passes each). That answers
  E-S1.

## 8. Replay: what the lookup drafter would have drafted

Module `replay`. Under the equality rule a draft is accepted exactly when it is the token the trunk
emits, so a transcript of emitted tokens is all it takes to know which lookup drafts a run would have
accepted: no model, no device. The replay walks a token sequence step by step as the engine would and
adds up the step times: those of §2 for the synthetic sequences here, and those main has timed (§2.6) for the real text of
[V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md).

```text
cargo run --release -p sparkplug-spec --example replay -- transcript.txt --prompt 5633
cargo run --release -p sparkplug-spec --example replay -- --synthetic records --economic --tp2
```

The file holds the token ids of one sequence, prompt first, separated by white space or commas; `-`
reads standard input. Options: `--prompt N`, `--k 1..63`, `--economic`, `--full-head`, `--tp2`,
`--capacity TOKENS`. The report gives steps, mean_a, the acceptance rate, acceptance by depth and by
match length, and tok/s `[ESTIMATE]` with the lookup drafter alone and, as a range, with the MTP
drafter of version 1 on the tokens no lookup draft covered.

**Synthetic sequences** (`replay::synth`), K at most 7. "Fixed" drafts 7 tokens whenever the suffix has
a match; "Economic" cuts the chain where the calibrated confidences stop paying for rows. "With MTP"
runs steps of the MTP drafter (2.054 tokens in 19.31 ms, or 12.18 ms at TP = 2 as ADR-009 first counted
it, §2.1) on the tokens no lookup draft covered, assuming it does as well there as on average. It is a
range: the lower figure charges every step with lookup drafts one draft step (0.85 ms, or 0.53 ms at
TP = 2) for the KV rows of the MTP block, the bound of §7.1; the upper figure charges nothing.

| Sequence | Policy | Steps | mean_a | Acceptance rate | Steps with a lookup draft | Rows per step | tok/s, lookup alone | tok/s, with MTP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Quoted text: 40 spans of 48 tokens from a 2,000-token document | Fixed | 422 | 4.86 | 0.940 | 0.588 | 5.11 | 243.4 | 262.8 to 270.1 |
| The same, one token in ten changed | Fixed | 826 | 2.49 | 0.590 | 0.361 | 3.52 | 140.2 | 166.0 to 169.4 |
| Records of one schema | Fixed | 1,733 | 2.48 | 0.498 | 0.426 | 3.98 | 135.0 | 155.2 to 158.8 |
| Records of one schema | Economic | 1,739 | 2.47 | 0.535 | 0.428 | 3.76 | 136.4 | 156.9 to 160.7 |
| Code-like statements | Fixed | 2,208 | 2.01 | 0.170 | 0.851 | 6.95 | 89.2 | 89.1 to 92.1 |
| Code-like statements | Economic | 2,382 | 1.87 | 0.393 | 0.862 | 3.20 | 104.5 | 104.1 to 108.6 |
| No repetition | Fixed | 4,000 | 1.00 | 0.000 | 0.000 | 1.00 | 70.5 | 106.4 |

At TP = 2, where the economic policy cuts against the step times of two Sparks:

| Sequence | Policy | Steps | mean_a | Rows per step | tok/s, lookup alone | tok/s, with MTP |
|---|---|---:|---:|---:|---:|---:|
| Quoted text | Fixed | 422 | 4.86 | 5.11 | 388.8 | 424.0 to 435.9 |
| The same, one token in ten changed | Fixed | 826 | 2.49 | 3.52 | 221.4 | 266.6 to 272.3 |
| Records of one schema | Economic | 1,738 | 2.48 | 3.77 | 216.0 | 252.3 to 258.3 |
| Code-like statements | Economic | 2,371 | 1.87 | 3.41 | 164.0 | 163.9 to 170.8 |
| No repetition | Fixed | 4,000 | 1.00 | 1.00 | 108.6 | 168.6 |

Position by position, whatever K: the suffix has a match, of one token or more, at 0.937 of the positions of
the quoted text and its first draft is the next token 0.970 of the time; records 0.843 and 0.777; code 0.998
and 0.526. `LookupDrafter` drafts behind matches of two tokens or more (`with_min_match`).

- **Long drafts on weak matches lose.** On the code-like sequence, seven drafts per match are accepted
  0.170 of the time and run at 89.2 tok/s, below the MTP drafter alone (106.4). Cut by economics they
  reach 104.5, and 104.1 to 108.6 with the MTP drafter on the rest: between 2.3 tok/s lost and 2.2
  gained against the MTP drafter alone, depending on what its KV rows cost.
- **The lookup drafter pays where copies are long**: +156.4 to +163.7 tok/s on quoted text, +59.6 to
  +63.1 with one token in ten changed, +50.6 to +54.3 on records, against the MTP drafter alone.
- **These sequences are synthetic.** They exercise the index and the replay and say nothing about what
  a served workload repeats. [V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) replays this repository's own text and
  what the model itself wrote. Served requests with their prompts are still owed (§10.3).

**Drafters by themselves** are replayed over one stream. `replay_hybrid` runs the windows that the hybrid drafter picks at its
own prices (§7.4), `replay_mtp` the MTP drafter alone at a fixed K, and `replay_trees` windows of any shape (§4.5): it counts
those that branch, their jumps, and those a branch saved.

**The engine's loop** is `replay_engine`, for 1 to 16 streams, with the feature `engine`. What a window can hold, the plan of
the round and the MTP drafts behind it come from the engine's own code (§7.6). Only the model is not there: its tokens are the
recorded ones. HD-11 holds the counts to the steps that the engine runs. With one stream and the MTP drafter alone at a fixed K
they are those of `replay_mtp`. A `Request` can bring a prediction (§3.6).

**The MTP drafter is simulated**, because what it would have drafted takes the model. A `StandIn` is right at random, with
one pair of probabilities at tokens that the text copies and another elsewhere. There are two of them:

| | First draft, second behind a right first | What it is for |
|---|---|---|
| `StandIn::LIVE` | 0.650 and 0.621 on every token | the published acceptance. The real drafter is better at copies than elsewhere, so this shows the most that lookup drafts can gain. |
| `StandIn::FITTED` | 0.924 and 0.902 at copies, 0.636 and 0.528 elsewhere | the gain to go by: fitted to two logged runs of the baseline ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §4.5) |

The draws belong to positions, so whatever is compared meets the same ones. All that depends on them is `[ESTIMATE]`, tokens
per step included.

| Example | What it prints |
|---|---|
| `replay_corpus` | acceptance, and the hybrid drafter beside both stand-ins; the verdict on E-M2 |
| `tune_lookup` | orders, matches, search depth and priors of the lookup drafter |
| `replay_shapes` | chains, joined chains and trees |
| `replay_batch` (feature `engine`) | 1 to 16 streams on the engine's loop, with either drafter, at the engine's K and at a fixed one; all kinds of text, each by itself, and one stream in mixed traffic |
| `replay_rows` (feature `engine`) | the best K by kind of text at 1, 4 and 8 streams, and what the engine makes of it |
| `replay_prediction` (feature `engine`) | requests with a prediction, somebody else's, and none |
| `census` | the rule of §7.8, for whatever a run has logged |

They read this repository at a revision (`--rev`) or what a model wrote (`--text`). §9 of
[V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) has the commands.

## 9. Host cost and memory

`[MEASURED-CPU: cargo bench -p sparkplug-spec, Spark A, 2026-12-22]`. Median of seven timings, nanoseconds per call, on
a Cortex-X925 core (7) and on a Cortex-A725 core (2) of the GB10, both pinned with `taskset` and running at once. A
CPU benchmark: no device is involved. The inputs are synthetic. Other work ran on the machine, load average 16 on its 20
cores; every figure is of one run, the quietest of eight on both cores.

| Entry point | X925 | A725 |
|---|---:|---:|
| Lookup: push (orders 1, 2, 4) | 10.2 | 19.5 |
| Lookup: push and a 7-draft query, quoted text | 26.1 | 64.6 |
| Lookup: push and a 7-draft query, code | 41.1 | 96.2 |
| Automaton: push and a 7-draft query, quoted text | 50.5 | 121.2 |
| Automaton: push and a 7-draft query, code | 89.3 | 146.4 |
| Push behind a run of 8,192 equal tokens: index / automaton | 32.0 / 19,120 | 48.0 / 17,952 |
| Push of a token that 10,000 others followed: index / automaton | 32.0 / 69,248 | 48.0 / 127,088 |
| Hybrid: begin a prompt of 5,633 tokens: records / code / a document | 103,378 / 121,307 / 78,450 | 213,930 / 278,798 / 162,711 |
| Hybrid: take a prediction of 1,024 tokens | 7,274 | 14,379 |
| Hybrid: a step's turn, quoted text: `Chain` / `Joined` / `Tree` (79 % of the steps of `Chain` ran lookup drafts, 4.99 tokens per step) | 169.6 / 314.9 / 383.1 | 367.1 / 643.2 / 814.3 |
| Hybrid: a step's turn, records: `Chain` / `Joined` / `Tree` (55 % of the steps of `Chain` ran lookup drafts, 3.71 tokens per step) | 188.7 / 391.8 / 541.5 | 416.4 / 778.9 / 1,092 |
| Hybrid: a step's turn, code: `Chain` / `Joined` / `Tree` (76 % of the steps of `Chain` ran lookup drafts, 2.61 tokens per step) | 223.8 / 440.5 / 741.0 | 464.9 / 880.3 / 1,423 |
| Hybrid: a step's turn, code, behind a prediction that is wrong | 572.6 | 1,080 |
| Batch of 1 / 4 / 8 / 16 streams: a step's turn with the hybrid drafter | 921 / 3,360 / 7,547 / 20,012 | 1,656 / 5,655 / 13,175 / 35,308 |
| Batch of 1 / 4 / 8 / 16 streams: a step's turn with the MTP drafter alone | 537 / 1,590 / 3,193 / 6,801 | 1,017 / 3,048 / 6,390 / 13,964 |
| Tree: propose, merge, rank and lay out a 12-row window with 2 jumps | 327.8 | 475.2 |
| Tree: fill the window record | 25.8 | 55.4 |
| Verify an 8-row chain, 40 candidates per row, greedy | 502.6 | 826.7 |
| Verify an 8-row chain, 40 candidates per row, T = 0.8 | 3,219 | 8,591 |
| Verify an 8-row chain, 512 candidates per row, greedy | 6,077 | 9,650 |
| Verify an 8-row chain, 512 candidates per row, T = 0.8 | 52,836 | 157,090 |
| Draw 3 children and reject (§5.3), 40 candidates | 2,268 | 4,958 |
| Co-routing, 8 rows: select the routes (K05) | 10,414 | 29,313 |
| Co-routing, 8 rows: plan every route | 571.9 | 1,424 |
| Co-routing, 8 rows: plan under a budget of 24 routed experts | 430.6 | 1,060 |
| Co-routing, 8 rows: write `Groups` | 21.9 | 46.4 |
| Co-routing, 16 rows: select, plan, plan under a budget of 36, write | 21,242 / 919.6 / 673.8 / 42.3 | 60,578 / 2,272 / 1,643 / 78.2 |

- **The host's turn** (§7.1): 2.5 pushes with their queries, the builder and the window record: **0.42 µs** on an
  X925 core. With the verification of an 8-row chain at 40 candidates and T = 0.8, as a host-sampler step does it:
  **3.64 µs**, 9.28 µs on an A725 core. The hybrid drafter builds no tree and no record. Where it picks the window
  itself (§7.4), its turn is `extend`, how the MTP drafter is to draft, and `propose`: **0.17 to 0.22 µs**, 0.37 to
  0.46 µs on an A725 core. The engine asks it for all there is instead, and plans: **0.92 µs** for a stream alone, plan
  included (below). CPU work only: the write of the control block that ends the turn, about 4 µs as built, is not in
  these figures.
- **A prediction** (§3.6) costs 7 ns per token on an X925 core and 14 on an A725 core, once. While the answer goes
  elsewhere, every token is looked for in the prediction again, to know what came of it: a step's turn on code is 0.57 µs
  then, against 0.22 without a prediction.
- **A batch's turn** (§7.6) is everything the engine's host does about drafts in one step of all streams:
  `Drafting::look` with the drafters' proposals, the plan, `write`, `observe`, and what the drafters take in of the tokens
  emitted. `replay_engine` does it, with a request for every stream: records, quoted text, code and text that does not
  repeat, a quarter of them each. With the hybrid drafter that is 0.8 to 1.3 µs per stream on an X925 core. These two rows
  need the feature (`--features engine`), and are of later runs on a busier machine, at load averages of 44 to 77: of each
  figure the least median of sixteen. They are from before c533a09: a program had 8 streams at most, so sixteen took two or
  more.
- **A busy memory costs more than a busy core.** In the other runs, at load averages of 14 to 27, the rows that read large
  tables took up to 1.5 times as long as here. Three rows in four stayed within 6 %.
- **The co-routing planner** over the 28 latent MoEs of a step is 308 µs at 8 rows and 622 µs at 16 on an X925
  core: a reference, not a host stage (§6.3).
- **Verification has become faster since this table was made** (92fdafe). Old and new taking turns on one machine
  `[MEASURED-CPU]`, a greedy step of 8 rows takes 0.3 µs instead of 0.5 with 40 candidates each, and 2.9 instead of 5.9 with
  512. A row of 512 candidates of which a grammar leaves 50 is sampled in 0.9 µs instead of 4.5. The rejection rule takes
  14 µs instead of 48 with 512 tokens declared and 512 kept. The benchmark has a line for a masked row and one for a long
  declared list, which the table has not.

Memory, fixed at construction (`a_structure_holds_the_bytes_it_reports`):

| Structure | Bytes |
|---|---:|
| `LookupIndex`, default configuration | 2,621,440 |
| `HybridDrafter`, default configuration: the index and a mark for each of its tokens | 2,686,976 |
| `SuffixAutomaton` for 65,536 tokens (§3.5) | 7,077,888 |
| `TreeBuilder::new(256)` | 12,716 |
| `CoRouter::new(512, 10, 64, 16)` | 22,532 |
| `Verifier::new(512)` | 18,432 |
| `DraftTree` / `SpkTreeWindow` / `Outcome` (values) | 1,736 / 1,152 / 504 |

**No allocation after construction.** `tests/no_alloc.rs` installs a counting allocator and runs 2,000 decode steps
of the whole pipeline (propose, merge, build by four methods, window record and masks, routes and plans under four
policies, `Groups`, verification, sampling and commit, feedback, step cost), then the rejection rule with its
drafter, both host drafters asked for windows, windows of every shape (§4.5), and every other entry point
including the error paths: zero allocations in each stage. Errors carry a static description (`SpecError`). What a whole
step of the engine allocates: §7.1.

## 10. Interface, tests and what is owed

### 10.1 Modules

| Module | Types | Entry points |
|---|---|---|
| `lookup` | `LookupConfig`, `LookupIndex`, `LookupMatch`, `LookupCandidate`, `LookupStats`, `Calibrator` | `new`, `push`, `extend`, `truncate`, `clear`, `predict`, `longest_match`, `other_match`, `match_within`, `followed_by`, `continuation`, `draft`, `candidates`, `propose`, `observe_chain`, `memory_bytes`, `stats` |
| `automaton` | `SuffixAutomaton`, `Occurrence` | `new`, `push`, `clear`, `longest_match`, `continuation`, `memory_bytes` |
| `acceptance` | `Agreement`, `Kind`, `Priors`, `Acceptance` | `Kind::{matched, replaced, resumed, all}`, `Acceptance::{rate, observe, reset}` |
| `trace` | `CopyTrace`, `Mark`, `Resumption`, `Predicted` | `push`, `mark`, `resumption`, `predict`, `predicted`, `predicts`, `clear` |
| `offer` | `Copies`, `Chain`, `Source`, `Evidence` | `offer`, `offered`, `other`, `extend`, `predict`, `clear`, `reset`; `Chain::{holds, expected_tokens}` |
| `tree` | `DraftTree`, `Sources`, `SpkTreeWindow`, `TreeShape`, `TreeBuilder`, `NodeId`, `Merge`, `RankBy` | `DraftTree::{new, chain, from_parents, push, attend, masks, write_mask_bytes, write_mask_additive, path, jumps, close_live, admission_order, fill_window, validate}`; `TreeBuilder::{begin, add_child, add_chain, add_lattice, best_leaves, rank, ranked_path_prob, ranked_jump, build, build_dynamic, build_chain, build_static}`; `TreeShape::{chain, full, comb, from_parents, optimal}` |
| `verify` | `SamplingParams`, `Draw`, `Row`, `TargetRows`, `DenseRows`, `SparseRows`, `Rule`, `DraftDists`, `StepState`, `VerifyInput`, `Outcome`, `Rollback`, `KvMove`, `Checkpoint`, `Verifier` | `Verifier::{new, verify, sample_row, sample_rows, commit, kept_distribution, coupled_drafts}`; `gumbel_top_k`, `sample_children` |
| `coroute` | `RouterConfig`, `ExpertFormat`, `CoRoutePolicy`, `ByteReport`, `CoRouter` | `route`, `set_routes`, `plan`, `live_out`, `altered`, `union`, `entries`, `gather`, `planned_routes`, `groups_bytes`, `write_groups`, `report` |
| `projection` | `ModelShape`, `StepModel`, `Window`, `Drafter`, `Head`, `StepCost`, `Link` | `cost`, `step_mb`, `step_ms`, `tok_s`, `tp2_step_ms`, `experts_per_token`, `best_prefix`, `best_ranked_prefix`, `chain_tokens_per_step` |
| `drafter` | `LookupDrafter`, `DraftPolicy` | `new`, `economic`, `economic_over`, `with_min_match`, `begin`, `predict`, `extend`, `propose`, `observe`, `index` |
| `shape` | `Shape`, `Rescues` | through `HybridDrafter::{propose_chain, propose_tree, rescues}` |
| `hybrid` | `HybridDrafter`, `HybridConfig`, `StepCosts`, `MtpBeside`, `MtpDrafts` | `new`, `begin`, `predict`, `extend`, `offer`, `propose`, `propose_chain`, `propose_tree`, `mtp_drafts`, `mtp_on_demand`, `observe_mtp`, `mtp_acceptance`, `copies`, `reset`, `memory_bytes`; `StepCosts::{measured, line, of}` |
| `census` | `Census`, `Mean`, `Given`, `Verdict`, `Best`, `AtCopies`, `Output`, `Interval`, `BatchCosts` | `Census::{record, counted, routed, expected_distinct, given}`, `Verdict::{of, chain, gain, go, least_caught}`, `sibling_ms`, `Interval::logged`, `AtCopies::fit`, `BatchCosts::{of, line, device, measured, alone, program_ms}` |
| `json` | `Json`, `JsonError` | `Json::{parse, get, str, number, array}`: what `census` and the examples read logs with |
| `engine` (feature `engine`) | `impl HostDrafter` for `LookupDrafter` and `HybridDrafter` | `factory`, `step_costs` |
| `replay` | `ReplayConfig`, `ReplayReport`, `HybridReport`, `TreeReport`, `BatchReport`, `Request`, `Served`, `StandIn`, `SimulatedMtp`, `SimulatedDrafts` (and `DraftPolicy`, re-exported), and with the feature `engine` `Steps` | `replay`, `replay_with`, `replay_hybrid`, `replay_mtp`, `replay_trees`, `replay_engine` (feature `engine`), `next_token_hits`, `copied_tokens`, `StandIn::{seeded, of_request, over}`, `ReplayConfig::{drafter, step_ms, draft_step_ms}`, `ReplayReport::{tok_s, blended_tok_s, blended_tok_s_without_on_demand}`, `HybridReport::{tokens_per_step, tok_s}`, `BatchReport::{emitted, tok_s, mean_k, step_ms}`, `synth::{quoting, records, code, prose}` |
| `rng` | `SplitMix64` | `philox4x32_10`, `uniform_at`, `uniform53`, `gumbel`, `exp64`, `weight`; the variate streams of the generator: `STREAM_SAMPLE` (K14's own), `STREAM_ACCEPT`, `STREAM_RESIDUAL`, `STREAM_DRAFT`, `STREAM_GUMBEL` |
| `stats` | `Fit` | `chi_square`, `chi_square_p`, `total_variation`, `fit`, `gamma_q`, `ln_gamma` |

On the engine's side: `sparkplug_core::engine::HostDrafter` (§7.1, §7.4) and `sparkplug_core::tree` (§7.5).

A step, end to end:

```rust
let mut lookup = LookupIndex::new(LookupConfig::default())?;      // once per slot
let mut builder = TreeBuilder::new(256);                          // once per engine thread
let mut verifier = Verifier::new(512);
let (mut tree, mut window) = (DraftTree::new(0), SpkTreeWindow::zeroed());
lookup.extend(&prompt);

builder.begin(last_emitted);                                      // every step
let matched = lookup.propose(&mut builder, 7, 1);
builder.build_dynamic(7, 0.17, &mut tree);
tree.fill_window(tree.all_rows(), &mut window);                   // → the device runs the window
let state = StepState { position, ring_base, ring_entries: 9, checkpoint_grid: 64 };
let input = VerifyInput { params, rule: Rule::Equality, stop_ids: &stops, max_emit, live, state };
let out = verifier.verify(&tree, &rows, &input)?;                 // rows: DenseRows or SparseRows
lookup.extend(out.emitted());                                     // out.rollback: what to commit
```

### 10.2 Tests and what they establish

`cargo test -p sparkplug-spec`: 152 unit tests and 47 integration tests, CPU only, and with the feature `engine`
6 more for the seam of §7.4 and the replay of the engine's loop. The engine's host windows, the hybrid drafter in the
engine and the step of a draft tree are tested in `sparkplug-models` (§7.1, §7.4, §7.5).

| File | Establishes | Size |
|---|---|---|
| `tests/exactness.rs` | Equality emits the K = 0 sequence for any tree, any dead rows and both draws. Rejection preserves the joint distribution of the first three emitted tokens for drawn, deterministic and mixed children. Greedy is exact under both rules. Acceptance matches theory. The rejection rule is the one written out over lists, in whatever order the drafter's tokens stand and however often one is listed. Two wrong rules fail the same tests. | 1,500 sequences × 5 draft styles, over 20,000 accepting steps; 150,000 trials per histogram: χ² p > 10⁻⁴, total variation < 0.02; the wrong rules at p < 10⁻¹² |
| `tests/rollback.rs` | I3, I6, I7 and I8 through the whole pipeline on a toy model that reads only the window record: lookup drafter and a second drafter merged, rows dropped under a budget, verification, rollback, GDP checkpoints. The rejection rule leaves the state of what it emitted. | 36,000 tokens at mean_a above 2.0; over 15,000 jumps, 8,000 dropped rows, 800 live cuts, 400 KV moves |
| `tests/hybrid.rs` | The hybrid drafter's windows, filled from both drafters over a toy trunk: under equality the K = 0 sequence, at temperature 0 and above it; under rejection the joint distribution of the first tokens, each draft accepted as often as under equality. A rule that accepts likely drafts outright fails the same test. Whatever a request predicts (§3.6), it emits the K = 0 sequence, and the right prediction fills every window. | 240 settings of two 400-token requests, over 10,000 accepted drafts; 192 requests of 300 tokens with four kinds of prediction; 120,000 trials per histogram: χ² p > 10⁻⁴, total variation < 0.02; the wrong rule at p < 10⁻⁹ |
| `tests/seam.rs` | Parity with the engine's reference backend (§7.3). | see §7.3 |
| `tests/no_alloc.rs` | No allocation after construction, predictions included, nor for what a step meets rarely: a masked row, a long declared list, a full builder, refused input; the bytes every structure reports. | 2,000 steps per loop, 200 of the rare ones |
| `tests/figures.rs` | Every figure of this document that was not measured on a machine, those of §7.4 (`hybrid`) and the second table of §7.7 excepted. | 11 tests, one per section with figures |
| `lookup` unit tests | The longest match is the longest there is; a running match runs no search; overlapping copies; `truncate`; fixed memory and forgetting; wrap at 2³²; candidate ranking and confidences, whatever the room for them and past 64 continuations; the calibrator. A prediction is what comes next, whatever else would match, in rings of 16 to 4,096 tokens; behind it the index is that of the same tokens pushed. | 15,000 positions against brute force |
| `automaton` unit tests | The suffix link leads to the longest match there is, and the hash index finds the same one; runs and periods; a cleared automaton is as new. | |
| `acceptance`, `trace`, `offer`, `shape` unit tests | A rate starts at its prior and follows the text; tokens are marked with what their copy said of them; a copy that broke goes on behind the change, and three tokens are no copy; what was on offer is learned from whether it ran or not; what came of a prediction is what a search over the two texts says; the shape follows the confidence, a prefix of the ranking is priced as the window it is, and a branch learns from the steps that break the spine. | |
| `hybrid` unit tests | The figures of §7.4; new text is left to the MTP drafter; a copy is drafted at full depth and the MTP drafter takes over behind it; a gate that shut opens again; occurrences that disagree; the depth of the MTP drafter; an answer that was predicted is drafted from its first token, and a wrong prediction costs one window; refused settings. | |
| `replay` tests with the feature `engine` | The engine's own planning over recorded requests (§7.6): with the MTP drafter alone one stream takes the steps of `replay_mtp`; copies make a batch faster at every size from 1 to 16 streams, in programs of 32 rows at most; an answer that was predicted takes the deepest windows there are, and what came of it is counted. | 24 synthetic requests |
| `census`, `json` unit tests | Records add up to what they say; the counters of a server are read as what they grew by; the best window is the best of all there are; a tree needs a second candidate that is often right. The rates at copies come back from a log made with them, and what cannot be told apart is not. What is no JSON is refused where it goes wrong. | |
| `tree` unit tests | Chains are the window of version 1; attention sets hold ancestors only; broken trees are refused; the layout of the window record; merging; ranking; fixed and optimal shapes; the lattice of a block drafter. | |
| `verify`, `coroute`, `projection`, `replay`, `rng`, `stats` unit tests | Commits, stops, budgets and GDP checkpoints on small trees; coupled drafts under every truncation; a routed expert two rows choose is read once, budgets, trimming, plans as permutations of the routes; the published step part by part; the economic prefix of a ranking against every prefix built and costed (200 rankings); replay accounts; Philox known answers; χ² tables. | |

### 10.3 Measurements owed and open questions

1. **Requests with their prompts.** Code edits, tool calls and answers over retrieved text as a quality run or a server had
   them, prompt and answer, through `replay_corpus --text` ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §9). Needs no
   device, and is the last word on E-M2. Replayed so far: this repository's text, and 452 texts that the model wrote,
   nearly all of them without the prompts.
2. **A window of 3 lookup drafts and one of 7, timed for a stream alone** with `Track`, whatever is accepted of them. Main
   has timed windows of as many MTP drafts (§2.6). How much of that time the MTP drafter took is an estimate so far, the
   step model's 0.85 ms for each draft, and it leaves 24 to 25 ms for 8 lookup rows `[ESTIMATE]`. For trees where §7.8
   says "NO-GO for now", also what an expert costs in a step that small. That takes no new code: two streams with one
   prompt and one draft each are at one place of the text in some passes and at two in others, which is 2 or 4 different
   rows of 4. The times of their chunks tell which.
3. **The hybrid drafter on the device**: E-S2 of [ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md), GO at ≥ +10% on
   the grounded set and ≥ −1% on the bench prompt. With windows of 3 rows E-M2 has no GO, so it takes `--drafter hybrid`
   with windows of 4 rows or more (`--host-drafts 3` to `7`), and the measured time of each step shape in the engine's table
   (`--step-costs`, a file as `tools/step_sim --json` writes it): windows of 1 to 8 rows with `Track`, a draft step, and MTP
   drafts on demand. The first of these also answers what the KV rows of the MTP block cost in a step without draft steps,
   bounded here by one draft step (§7.1). [V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §4 has what windows of 8 rows
   are worth beside windows of 4.
4. **Steps of several streams with copies, timed**: programs of 2 to 8 streams with `Track`, and with more than 3 rows to a
   window, for the engine's table. The plans of §7.6 and the figures of §7.7 are as good as these times are.
5. **What copies may cost the others** (§7.6). A bound on that, say on how much longer a step may take than without copies,
   needs traffic to be tuned on.
6. **The two censuses of §7.8** (E-M3, E-M4), which are a log on the device: for every window which candidate of the draft
   head each token was, and the experts of its rows and of their siblings. `census` reads both. The ranks alone can close
   trees. The probabilities of the draft head beside the ranks would calibrate them as confidences (§4.2).
7. **`DropByValue` on the device** needs, per row, the routed experts it may add
   (`floor(path probability × experts_per_token)`); the window record carries only the admission order.
8. **Lever L3 with jumps**, and **K06 beyond 16 rows**, which only a kernel set of 16 rows per launch
   would meet (§7.2).
9. **A sampling drafter.** Coupled drafts need noise in the draft head; whether the MTP drafter's
   acceptance at temperatures above 0 justifies it is `[UNVERIFIED]`.
10. **`predict` behind the thinking** of a model that thinks first (§7.4). Until then its prediction is found once two tokens
    of the answer match.

Limits of the crate as it stands: at most 64 rows per window, 32 routes per row, 65,000 candidates per builder; 7
host drafts per window; one sequence per drafter, tree, verifier and router; no penalties, logit bias or logprobs in
the sampler, as in K14.

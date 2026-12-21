# sparkplug — Draft trees, the lookup drafter and co-routing

What a decode step could draft beyond the two MTP drafts of version 1, what every extra row costs on a
GB10, and how such a window is verified, rolled back and routed. `crates/sparkplug-spec` is the CPU
reference of all of it: a pure-Rust library without dependencies and without `unsafe`, which allocates
nothing after construction. This document is its specification and the seam to the device (§7).

Nothing here is scheduled. The engine's seam for chains of lookup drafts (§7.1) is built on the CPU
reference backend. Nothing in the engine depends on the crate: its `engine` feature implements the
engine's `HostDrafter`. It is sized against a target of **200 tok/s at c1**, which no gate states: M2 asks for
≥ 110 tok/s ([ROADMAP.md](ROADMAP.md) §5), and the version 2 tracks are in [ROADMAP.md](ROADMAP.md) §11
and [V2_IDEAS.md](V2_IDEAS.md).

Tags as in [SPEC.md](SPEC.md), plus `[PUBLISHED: source]` as in [V2_IDEAS.md](V2_IDEAS.md). Vocabulary:
[GLOSSARY.md](GLOSSARY.md) and the table below. How to read the numbers:

- **Every figure is `[ESTIMATE]` of the step model**
  (`step = streamed MB ÷ 225 GB/s + launches × 2.5 µs`, [SPEC.md](SPEC.md) §4, with the window as a
  parameter: §2) unless it carries another tag. No figure here was read on a device, and M1 as built
  runs exact decode at 60.9 tok/s where the same model gives 66.1 ([M1_NOTES.md](M1_NOTES.md)).
- **Every figure is pinned.** `crates/sparkplug-spec/tests/figures.rs` computes each table as printed;
  its tests are named after the sections. `[MEASURED]` figures are host timings (§9).
- **Mode tag `speculative`** throughout: every rule of §5 emits the trunk's distribution. The one
  `lossy` option is marked (§6.3).

## Vocabulary this document adds

| Term | Meaning |
|---|---|
| **Lookup drafter** | A drafter that proposes the tokens that followed an earlier occurrence of the current suffix of the token sequence (prompt, then emitted tokens). It streams no weight and launches no kernel. |
| **Draft** (widened) | A token proposed for a future position by any drafter, not only the MTP drafter. |
| **Draft tree** | The drafts of one window when they are not a single chain: every draft follows row 0 or another draft. |
| **Parent row** | The row whose token a draft follows. Row 0 has none. |
| **Depth** (of a row) | Its distance from row 0: the row stands at position `position + depth`. Never K. |
| **Attention set** | The window rows a row may read: its ancestors and itself. |
| **Jump** | A row whose parent row is not the row before it: a GDP mixer reloads a state there. |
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
- **The lookup drafter is the cheapest long draft.** It adds no weight bytes and no launch: a step with
  K lookup drafts is the K = 0 step plus K rows (§2.1). It drafts only what the sequence already holds:
  quoted text, records, tool calls, code.
- **200 tok/s at c1** is reached by a chain of 6 or 7 lookup drafts on one Spark where the conditional
  acceptance is at least **0.85**, and under TP = 2 by 3 to 5 drafts where it is at least **0.66**
  (§2.1, §2.5). Text that does not repeat is not moved: there the MTP drafter stays, at 106.4 tok/s on
  one Spark and 168.6 on two.
- **Verification is exact for any tree** (§5). The rule of K14, walked down a tree, emits the K = 0
  sequence token for token whatever was drafted, in whatever shape, with whatever rows dropped
  (invariant I8). Two more rules are implemented for drafters that sample: Gumbel-coupled drafts under
  the same rule, and rejection sampling, which keeps the distribution but not the sequence.
- **Rollback is two integers and, off the greedy path, a few KV moves** (§5.4). The layout puts the
  greedy path, the best child at every row, on rows 0, 1, 2, …, where a commit moves nothing.
- **The co-routing planner emits the `Groups` record of K05 byte for byte** (§6), counts the bytes a
  window streams, and holds the expert union under a budget without touching any distribution, by
  dropping whole rows.
- **A chain of up to 3 lookup drafts needs no new kernel, and one of up to 7 no new ABI record**
  (§7.1): a step part without draft steps, a host turn between steps and a longer state ring. The CUDA
  window kernels compute 4 rows exactly, so the engine holds windows to 4 rows on them
  (`Backend::max_window_rows`); 5 to 8 rows need K03, K06, K12 and K13 widened. A request that keeps the MTP
  drafter as well owes the MTP block its KV rows in every step, at most 0.85 ms. Trees need a variant
  of four entry points, and a budget a fifth (§7.2).
- **The host's turn is 0.42 µs of CPU per step** `[MEASURED]`, 3.62 µs if the host also verifies (§9),
  and one write of the control block, about 4 µs as built.
- **Not known:** the acceptance of lookup drafts on real transcripts. The replay of §8 measures it from
  a file of token ids; the sequences replayed so far are synthetic.

## 2. What a row costs

`projection::StepModel` is the step model of [SPEC.md](SPEC.md) §4 with the streamed bytes written as a
function of the window. A **pass** is one run of the decode kernels: they are written for at most 8
rows per launch ([CUDA_KERNELS.md](CUDA_KERNELS.md) §2), so a window of more rows is `ceil(rows ÷ 8)`
passes (`rows_per_launch`), each streaming the dense trunk again.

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
- **The ninth row opens a second pass** of the kernels as built: 8,353.1 MB, 964 launches, 39.53 ms. No
  acceptance pays for that. K = 7 is the ceiling until a kernel set takes 16 rows per launch (§2.3).
- TP = 2 as [ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md) counts it (`StepModel::tp2_step_ms`): a
  rank streams half of what is split and all of what is duplicated, and every row adds 971,264 B to the
  exchanges of a step.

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
| One Spark, a chain of lookup drafts | conditional acceptance ≥ 0.85 at K = 6 or 7 | §2.1; the synthetic quoted text of §8 replays at 243.4 tok/s, and at 140.2 once one token in ten is changed |
| TP = 2, a chain of lookup drafts | conditional acceptance ≥ 0.66 at K = 3 to 5 | §2.1; §8: quoted text 388.8, with changes 221.4, records 216.0, code 164.0 |
| No lookup match | nothing in this document | the MTP drafter at K = 2: 106.4 tok/s live, 168.6 at TP = 2; the levers of [V2_IDEAS.md](V2_IDEAS.md) §3.6 reach 197.8 at TP = 2, `lossy` |
| A tree over the MTP drafter's candidates | nothing at the published acceptance; +4.9 to +8.8 tok/s where its first candidate is weak | §4.3 |

Speculation multiplies the tokens of a step and the levers shorten the step, so the two compose; no
figure for the product is given here because none is pinned.

## 3. The lookup drafter

Module `lookup`. Code, JSON, tool calls and answers that quote retrieved text repeat what the prompt or
the emitted tokens already hold. The index finds the longest earlier occurrence of the current suffix
and proposes what followed it `[PUBLISHED: A. Saxena, prompt lookup decoding, 2023; Yang et al., arXiv
2304.04487]`.

### 3.1 Structure

A hash-chained n-gram index over a ring, not a suffix tree: a suffix automaton has amortised O(1)
updates but grows with the sequence and cannot forget its oldest tokens. Here:

- **A ring** of the last `capacity` tokens (a power of two; 65,536 by default).
- **Per indexed order** (2, 4 and 8 by default): a table of chain heads, `heads_per_token` per ring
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
  unbounded walk that is exact (checked against a brute-force search at 12,000 positions,
  `the_longest_match_is_the_longest_there_is`); with the default `max_chain = 32` it is the longest
  among the 32 most recent occurrences on the chain. Lengths stop at `max_match`: among matches that
  have reached it, a running match keeps its occurrence and need not be the most recent.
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
- `truncate(len)` takes back the most recent pushes (an answer asked for again, an edited turn);
  `clear()` starts a new request and keeps the calibration.

### 3.3 Confidence

A draft that follows a match of length `len` gets the acceptance observed for matches of that length:
seven buckets (1, 2, 3–4, 5–8, 9–16, 17–32, 33 and more), a prior per bucket (0.15 … 0.92, weight 8
`[ASSUMPTION]`) and the counts `observe_chain()` feeds back after every verification. Draft `k` of a
chain is rated as a match of length `len + k`, since it is verified only if the `k` before it were
accepted. Candidates share the rate by the escape scheme of PPM `[PUBLISHED: Cleary and Witten, 1984]`:
those of the longest match share its rate in proportion to their counts, shorter matches share what
the longer ones leave.

The confidences only decide where a chain is cut and which rows a budget drops. They never enter
verification, so a wrong calibration costs speed and nothing else.

### 3.4 Bounds

| | Bound | Measured (§9) |
|---|---|---|
| Push | one token, three hashes, three links | 12.6 ns |
| Push and a 7-draft query, quoted text | no search while the match runs | 27.0 ns; 0.18 occurrences examined per query |
| Push and a 7-draft query, code | at most `max_chain` occurrences per order, each compared up to `max_match` tokens | 70.3 ns; 6.11 occurrences examined per query |
| Memory | fixed at construction | 2,621,440 B; unchanged after 300,016 pushes into a ring of 65,536 |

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

NemoChonk-Nano ships the MTP drafter only. The last two rows are the shapes the builder accepts, not
drafters this project has.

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
([ARCHITECTURE.md](ARCHITECTURE.md) §5.3): what the kernels of §7.2 would read. A proposal; no kernel
reads it. 1,152 B, nine lines of 128 B, little-endian (`fill_window`, `write_le`).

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

## 5. Verification

Module `verify`. Row `r` of the window yields logits, or the candidates of the Q2 screen (`Row::Dense`,
`Row::Sparse`). The sampler is that of K14: temperature, `min_p`, `top_k`, `top_p`, and one variate per
position from Philox4x32-10 keyed by the request seed. A candidate's weight is
`exp64(logit ÷ T − best ÷ T)`, the fixed sequence of double operations the host, the reference backend
and the device's K14 all run (`rng::exp64`, the bits of `sparkplug_core::numerics::exp64`). `min_p`
keeps the candidates of weight at least `min_p`, `top_k` the first k of them by logit, and `top_p` the
shortest prefix whose share of the weight still kept reaches `top_p`; after `min_p`, nothing depends on
the candidates it dropped.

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
  (`coupled_drafts_follow_the_truncation_of_the_sampler`).
- The rule stays equality, so §5.1 applies unchanged: any tree, and the sequence does not depend on the
  drafter `[PUBLISHED: Daliri, Musco and Suresh, arXiv 2408.07978]`.

The sequence for a given seed is not the one the inverse-CDF draw gives: on a device this is a new
value of `sampler_mode`, not a change of the existing one.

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
drawn. `tests/exactness.rs` shows that the tests see a drafter that breaks the contract.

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
sequence, and it needs the drafter's distribution at verification; it is implemented as the reference
for a mode that would accept that.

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

## 6. Co-routing

Module `coroute`. In a latent MoE every row routes to its own routed experts and K06 reads each
distinct one once for all the rows that chose it. The bytes a longer or wider window adds are the
routed experts its rows do not share.

### 6.1 Routes, the expert union and the `Groups` record

- `route()` is the selection of K05: `key = σ(logit) + bias`, the 10 largest keys, `w = σ(logit)`,
  adaptive pruning (`min_k = 6`, `cum_mass = 0.90`), weights renormalised to `routed_scale = 3.16`.
  Given the same logits the ids and the weights are those of the reference backend, bit for bit.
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
| `DropByValue { experts_per_token }` | it adds at most `path probability × experts_per_token` routed experts to the union; 40.9 at the published operating point (§2.2) | `speculative` |
| `TrimRoutes { max_experts, min_keep }` | at least `min_keep` of its routes fit, or all of them when it has fewer; routes to routed experts beyond the budget are removed and the rest rescaled to the same total | **`lossy`** |

- **Dropping a row changes no distribution.** A dropped row runs no routed expert, and it and every row
  below it are dead. No live row reads a dead row's KV rows (attention sets) or GDP state (parent
  rows), and the verifier never uses a dead row's logits (§5.5). The step emits the tokens it would
  have emitted, possibly fewer of them.
- **Trimming does.** A trimmed row no longer computes the model. Such rows are reported in `altered()`:
  a `speculative` step must clear them from the live set, and a step that keeps them is `lossy` and
  waits for G-Q1 and G-Q2 like every lever that changes outputs.
- **The planner is the reference of a device kernel, not a host stage.** Router logits exist in the
  middle of a step; reading them on the host would cost a synchronisation per latent MoE. On the device
  a budget sits between the selection and the grouping of `router_select` and walks `admit` (§7.2).

## 7. The seam to the device

### 7.1 Chains of lookup drafts: no new kernel up to 4 rows

A window of row 0 and up to 7 lookup drafts fits the records of version 1: `window_ids[8]`,
`emit_ids[8]` and `cand_count[8]` of the step control block, K09's rows in order with one ring entry per
row, and a `verify_commit` that counts leading matches whatever K is. The verifier of §5 agrees with
the reference backend's `verify_commit` for K = 0…7 (`tests/seam.rs`). No kernel entry point and no
record of the ABI changes.

**The kernels as written take 4 rows.** An earlier version of this section said 8. Beyond 4 rows a
window either fails on the device or is computed in another arithmetic than K = 0, which breaks the
parity this document rests on (finding P1-6 of the version 1 review, read from the sources):

| Kernel | Bound | A window of 5 to 8 rows |
|---|---|---|
| K13 screen, and the draft head's screen | `SPK_M2_SCREEN_ROWS` | refused: the engine goes to `Failed` |
| K03 `linear_decode`, INT4 | `kU4MaxRows` | leaves the exact window kernel for the FP16 path, which rounds differently |
| K06 `w25_decode` | `kLineRows` | leaves the line kernel for one that sums in another order |
| K12 `smqa_attend` | `kSmqaDecodeRows` | splits a row's sum over fewer blocks |

`Backend::max_window_rows` states the bound. Its default is 4 (`EXACT_WINDOW_ROWS`), which is what the
CUDA backend reports; the reference backend, which computes every row on its own, reports 8. The engine
clamps the K of its MTP and host windows to it and sizes the scratch of the step program with it, so a
longer window is refused before a launch (`sparkplug-models/tests/window_rows.rs`, W-1…W-5). **On the
device a lookup window therefore holds at most 3 drafts**, whatever `host_drafts.max_k` says. Once the
four kernels compute 8 rows exactly, the backend overrides `max_window_rows` and nothing else changes.

What the engine needs:

| Need | Detail |
|---|---|
| A step part without draft steps | trunk, screened head and K14 over 1 to 8 rows, and no drafter kernel. Version 1 defines no such part ([ARCHITECTURE.md](ARCHITECTURE.md) §9.1, §9.3): a `Whole` step of K drafts runs the drafter K times after K14, and `TargetOnly` stops at the head, before K14. One more `StepPart` and one graph per row count; version 1 captures the draft lengths 0, 1, 2, and capture time for eight is `[UNVERIFIED]`. |
| A host turn between steps | push the emitted tokens, query, write `rows`, `k_drafts` and `window_ids[1…K]`: 0.42 µs of CPU `[MEASURED]` (§9) and one write of the control block, about 4 µs as built ([ARCHITECTURE.md](ARCHITECTURE.md) §5.2). `verify_commit` already writes `window_ids[0]`. |
| The KV rows of the MTP block | The MTP block is a KV layer of its own, the ninth, and the first draft step writes its rows for the window. A request that never runs the MTP drafter can leave them unwritten. A request that will run it again owes them in every step: the first six launches of a draft step (K01, the norms, `eagle`, `qkv`, `dsa_append`) over the rows of the window. That is less than one draft step, so at most 0.85 ms; its own size is `[UNVERIFIED]`. |
| The MTP drafter on demand | the `DraftOnly` part of host-sampler steps, launched after a step whose bonus token the lookup drafter has no match for: the 1.70 ms a version 1 step spends on its two draft steps. |
| A longer state ring | `rows + 1` entries of 28,409,856 B (`ring_entries = max_k + 2`, as in version 1): 9 entries, 255.7 MB per slot at 8 rows, against 4 entries and 113.6 MB at 3 rows. |
| One index per slot | 2.6 MB by default (§3.1), rebuilt from the slot's token history after a prefix-cache restore at 12.6 ns per token `[MEASURED]`. |
| Nothing else | no weight, no artifact section, no kernel arithmetic, no ABI field. |

Scope: the B = 1 fast path. In a batch the rows of all slots share the 8 rows of a launch, so B = 2
leaves K ≤ 3. As built, `emit_step` runs windows of 1 + K rows, M2's step ([ROADMAP.md](ROADMAP.md)
§5; K = 0 only when this section was written, before main's 2c31827), and this section adds to M2's
step, not to M1's.

**As built**, on the CPU reference backend. The tests are `crates/sparkplug-models/tests/lookup.rs`
(H-1…H-13) and `tests/lookup_alloc.rs` (H-14). Measured acceptance on real text:
[V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md).

| Need | As built |
|---|---|
| A step part without draft steps | M2's step shapes already carry it, with no new `StepPart`. A `Whole` step of `1 + K` rows whose drafter program is `Off` runs the trunk, the head and K14's sampling and verification, and no drafter kernel. `Track` adds the MTP block's KV rows for the window. One graph per step shape, as in M2. |
| A host turn between steps | `sparkplug_core::engine::HostDrafter`: `begin` with the prompt, `extend` with every emitted token, `propose` before a step, `observe` after one. `Engine::open_with_drafter` takes a factory, and `sparkplug_spec::engine::factory` builds `LookupDrafter`s. A non-empty proposal becomes the window, and the engine writes the control block for it. Outside the backend's launches the turn allocates nothing (H-14), and neither does a K = 0 step any more: the reference backend reads the control block into a buffer (`reference::mem::Mem::read_into`). |
| The KV rows of the MTP block | `Track` for a request that speculates with MTP. Its MTP KV rows equal those of a prefill of the same tokens (H-4). Their cost on the device is still `[UNVERIFIED]`. |
| The MTP drafter on demand | **Not built.** A step without a proposal right after a host window has no MTP drafts at hand, so it runs K = 0 with the MTP draft steps. That costs 0.7 to 10.6 percentage points of the gains against the MTP drafter alone in [V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §4 `[ESTIMATE]`. |
| A longer state ring | `WindowLimits { max_k, ring_entries }`: up to 8 rows, at least one ring entry more than rows. `sparkplug_models::arch_with_window` builds such an architecture. `ArchSpec::max_window_k` bounds every window, and `ArchSpec::max_k` stays the MTP drafter's (2). H-1 tests windows of 1 to 7 drafts over rings of 4 to 16 entries. |
| One index per slot | One drafter per request the engine can hold active, built at start and lent at admission (H-11). Host K is the smallest of `EngineConfig::host_drafts.max_k` (default 7), `max_window_k`, the request's K, the batch bound (`host_k_for_batch`: 7 at B = 1, 3 at B = 2, none above `SPK_MTP_MAX_BATCH`), the tokens left and the capacity. |
| Parity with K = 0 | With host windows a request emits the tokens, finish reason and logprobs of K = 0, and leaves the slot the same history and state (H-1…H-13). This covers right, wrong and mixed drafts, the real lookup drafter, rollback and checkpoints, MTP beside it, seeded sampling and logprobs, stop tokens, budget and capacity, the Q2 screen, two slots, the prefix cache, the request's K, and the version 1 window. |

Still open, besides the MTP drafter on demand:

- **Host windows on CUDA.** Not run: this work is CPU-only. Steps of `Off` or `Track` with drafts,
  windows of more than 3 rows and the capture time of 8 shapes are `[UNVERIFIED]`.
- **Telemetry.** Host drafts appear only in `EngineStats` (`host_draft_steps`, `host_drafted`,
  `host_accepted`); per-request counts in `RequestRecord` are not built.
- **A gate that charges resumes** ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) §5).
- **Host windows on a dense artifact.** `DenseArch` (ADR-011's `dense` profile) has
  `max_window_k = 0`, so the engine lends a dense request no host drafter; the dense program's own
  windows are `BoundDense::emit_window`'s, which the engine does not drive yet.

The host turn gives up one thing: launching step n + 1 before reading step n
([ARCHITECTURE.md](ARCHITECTURE.md) §9.3), an optimisation version 1 leaves open and M2 does not need.
With its write of the control block the turn is about 4.4 µs, 0.05% of the shortest step of §2.1
(9.21 ms, K = 0 at TP = 2); with the verification on the host as well it is about 7.6 µs, 0.08%.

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

| Kernel family | Version 1 | For a draft tree | Reads from `SpkTreeWindow` |
|---|---|---|---|
| K01, K02, K03 | per row | unchanged | `window_ids` |
| K05 `router_select` | selection per row, `Groups` across the window | unchanged without a budget. With one: between selection and grouping, walk `admit`, drop the rows that do not fit, give dead rows id −1, clear them from `live`. | `admit`, `live`, `parent` |
| K06 `w25_decode` | consumes `Groups` | unchanged up to 8 rows. In a kernel set of 16 rows per launch (§2.3) the m16 path still reads a routed expert once for the rows that chose it; how it splits a group beyond 16 rows is `[UNVERIFIED]`, and the planner counts one read per 16 rows served. | – |
| K09 `gdp_decode` | rows in order, state in registers, one ring entry per row | continue in registers while `parent[r] = r − 1`; at a jump, reload the ring entry of `parent[r]`: recurrent state and conv window | `parent` |
| K11 `dsa_append` | KV row and indexer key at `p + r` | unchanged: by row, not by depth | – |
| K11 `dsa_index_topk` | positions `≤ p_t` | every committed position `< p`, and window row `j` when bit `j` of `attend[r]` is set. Ancestors keep their order by arena index, so ties resolve as in a chain and `sel` lists the same tokens in the same order. | `attend` |
| K12 `smqa_attend` | reads `sel`; no positional term | unchanged | – |
| K13 `head_screen` | per row, screen up to 8 rows | unchanged | – |
| K14 `sample_rows` | variate of position `p + r + 1` at row `r` | variate of position `p + depth[r] + 1` | `depth`, `live` |
| K14 `verify_commit` | leading matches | the walk of §5.1 over `first_child` and `next_sibling`; writes the path, `commit_row`, `ring_base`, `context_len` | `first_child`, `next_sibling`, `live` |
| after the commit | – | the KV moves of §5.4, when the path is not rows 0 … c | – |

- **One graph per (rows, draft steps, head).** The tree is data behind a fixed pointer, like everything
  else that changes between steps ([CUDA_KERNELS.md](CUDA_KERNELS.md) §1.2). No graph per shape.
- **Four entry points change**: `gdp_decode`, `dsa_index_topk`, `sample_rows` and `verify_commit`; a
  budget adds `router_select`. The linear, routed-expert, attention and head kernels do not.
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
| Routes and `Groups` | `ReferenceBackend`, `KernelCall::RouterTopk` | 120 windows of 1 to 64 rows: ids, weight bits, record bytes |
| Sizes of the step model | `geometry`, `GroupsLayout`, the step control block | 528 B, 132 B, the recurrent bytes of 32 mixers, 1,224,708 B of `Groups` at 8,192 rows |

A device implementation of §7.2 is held to the same oracle: `Verifier` for the walk, `CoRouter` for the
routes and the budget, `DraftTree` for the masks, and `stats::fit` for the distribution.

## 8. Replay: what the lookup drafter would have drafted

Module `replay`. Under the equality rule a draft is accepted exactly when it is the token the trunk
emits, so a transcript of emitted tokens is all it takes to know which lookup drafts a run would have
accepted: no model, no device. The replay walks a token sequence step by step as the engine would and
adds up the step times of §2.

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
runs steps of the MTP drafter (2.054 tokens in 19.31 ms, or 12.18 ms at TP = 2) on the tokens no
lookup draft covered, assuming it does as well there as on average. It is a range: the lower figure
charges every step with lookup drafts one draft step (0.85 ms, or 0.53 ms at TP = 2) for the KV rows
of the MTP block, the bound of §7.1; the upper figure charges nothing.

| Sequence | Policy | Steps | mean_a | Acceptance rate | Steps with a lookup draft | Rows per step | tok/s, lookup alone | tok/s, with MTP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Quoted text: 40 spans of 48 tokens from a 2,000-token document | Fixed | 422 | 4.86 | 0.940 | 0.588 | 5.11 | 243.4 | 262.8 to 270.1 |
| The same, one token in ten changed | Fixed | 826 | 2.49 | 0.590 | 0.361 | 3.52 | 140.2 | 166.0 to 169.4 |
| Records of one schema | Fixed | 1,733 | 2.48 | 0.498 | 0.426 | 3.98 | 135.0 | 155.2 to 158.8 |
| Records of one schema | Economic | 1,739 | 2.47 | 0.535 | 0.428 | 3.76 | 136.4 | 156.9 to 160.7 |
| Code-like statements | Fixed | 2,210 | 2.01 | 0.170 | 0.851 | 6.95 | 89.1 | 89.0 to 92.0 |
| Code-like statements | Economic | 2,382 | 1.87 | 0.394 | 0.862 | 3.20 | 104.6 | 104.2 to 108.6 |
| No repetition | Fixed | 4,000 | 1.00 | 0.000 | 0.000 | 1.00 | 70.5 | 106.4 |

At TP = 2, where the economic policy cuts against the step times of two Sparks:

| Sequence | Policy | Steps | mean_a | Rows per step | tok/s, lookup alone | tok/s, with MTP |
|---|---|---:|---:|---:|---:|---:|
| Quoted text | Fixed | 422 | 4.86 | 5.11 | 388.8 | 424.0 to 435.9 |
| The same, one token in ten changed | Fixed | 826 | 2.49 | 3.52 | 221.4 | 266.6 to 272.3 |
| Records of one schema | Economic | 1,738 | 2.48 | 3.77 | 216.0 | 252.3 to 258.3 |
| Code-like statements | Economic | 2,370 | 1.88 | 3.41 | 164.0 | 164.0 to 170.8 |
| No repetition | Fixed | 4,000 | 1.00 | 1.00 | 108.6 | 168.6 |

Position by position, whatever K: the suffix has a match at 0.915 of the positions of the quoted text
and its first draft is the next token 0.972 of the time; records 0.769 and 0.797; code 0.926 and 0.549.

- **Long drafts on weak matches lose.** On the code-like sequence, seven drafts per match are accepted
  0.170 of the time and run at 89.1 tok/s, below the MTP drafter alone (106.4). Cut by economics they
  reach 104.6, and 104.2 to 108.6 with the MTP drafter on the rest: between 2.2 tok/s lost and 2.3
  gained against the MTP drafter alone, depending on what its KV rows cost.
- **The lookup drafter pays where copies are long**: +156.4 to +163.7 tok/s on quoted text, +59.6 to
  +63.1 with one token in ten changed, +50.6 to +54.3 on records, against the MTP drafter alone.
- **These sequences are synthetic.** They exercise the index and the replay and say nothing about what
  a served workload repeats. [V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) replays this
  repository's own text (`examples/replay_corpus.rs`); transcripts of served requests are still owed
  (§10.3).

## 9. Host cost and memory

`[MEASURED: cargo bench -p sparkplug-spec, Spark A, one core pinned with taskset, 2026-12-21]`. Median
of seven timings, nanoseconds per call, on a Cortex-X925 core and on a Cortex-A725 core of the GB10. A
CPU benchmark: no device is involved. The inputs are synthetic; the load average of the machine was
under 1 during the runs.

| Entry point | X925 | A725 |
|---|---:|---:|
| Lookup: push (orders 2, 4, 8) | 12.6 | 28.2 |
| Lookup: push and a 7-draft query, quoted text | 27.0 | 71.9 |
| Lookup: push and a 7-draft query, code | 70.3 | 190.7 |
| Tree: propose, merge, rank and lay out a 12-row window with 2 jumps | 323.1 | 486.5 |
| Tree: fill the window record | 25.8 | 57.9 |
| Verify an 8-row chain, 40 candidates per row, greedy | 503.3 | 826.0 |
| Verify an 8-row chain, 40 candidates per row, T = 0.8 ¹ | 3,202.3 | 8,681.2 |
| Verify an 8-row chain, 512 candidates per row, greedy | 6,041 | 9,567 |
| Verify an 8-row chain, 512 candidates per row, T = 0.8 ¹ | 53,265 | 168,465 |
| Draw 3 children and reject (§5.3), 40 candidates ¹ | 2,241 | 4,966 |
| Co-routing, 8 rows: select the routes (K05) | 10,291 | 31,243 |
| Co-routing, 8 rows: plan every route | 572 | 1,229 |
| Co-routing, 8 rows: plan under a budget of 24 routed experts | 427 | 939 |
| Co-routing, 8 rows: write `Groups` | 23.0 | 46.4 |
| Co-routing, 16 rows: select, plan, plan under a budget of 36, write | 20,991 / 921 / 666 / 42.9 | 64,082 / 1,924 / 1,435 / 75.6 |

- **The host's turn** (§7.1): 2.5 pushes with their queries, the builder and the window record:
  **0.42 µs** on an X925 core. With the verification of an 8-row chain at 40 candidates and T = 0.8, as
  a host-sampler step does it: **3.62 µs**, 9.39 µs on an A725 core ¹. CPU work only: the write of the
  control block that ends the turn, about 4 µs as built, is not in these figures.
- ¹ **Re-measured at the integration with main**, when the sampler took the arithmetic K14 has had
  since main's 9a036e7: weights through `exp64`, and `top_p` against the weight still kept (§5). Same
  harness and day, cores 7 (X925) and 2 (A725), load average 1.1 to 2.0; each figure is the median of
  three runs of the median of seven. Run alongside, the code before that change reproduced this
  table's earlier figures within 1% (2,284.5, 39,492 and 2,047 ns, and 2.70 µs for the turn, on the
  X925 core). The change costs 39%, 34% and 9% on those rows and 33% on the turn there; 67%, 48%,
  19% and 59% on the A725 core. The greedy rows do not run it.
- **The planner** over the 28 latent MoEs of a step is 305 µs at 8 rows and 615 µs at 16 on an X925
  core: a reference, not a host stage (§6.3).

Memory, fixed at construction (`a_structure_holds_the_bytes_it_reports`):

| Structure | Bytes |
|---|---:|
| `LookupIndex`, default configuration | 2,621,440 |
| `TreeBuilder::new(256)` | 12,716 |
| `CoRouter::new(512, 10, 64, 16)` | 22,532 |
| `Verifier::new(512)` | 18,432 |
| `DraftTree` / `SpkTreeWindow` / `Outcome` (values) | 1,736 / 1,152 / 504 |

**No allocation after construction.** `tests/no_alloc.rs` installs a counting allocator and runs 2,000
decode steps of the whole pipeline (propose, merge, build by four methods, window record and masks,
routes and plans under four policies, `Groups`, verification, sampling and commit, feedback, step
cost), then the rejection rule with its drafter, then every other entry point including the error
paths: zero allocations in each stage. Errors carry a static description (`SpecError`).

## 10. Interface, tests and what is owed

### 10.1 Modules

| Module | Types | Entry points |
|---|---|---|
| `lookup` | `LookupConfig`, `LookupIndex`, `LookupMatch`, `LookupCandidate`, `LookupStats`, `Calibrator` | `new`, `push`, `extend`, `truncate`, `clear`, `longest_match`, `continuation`, `draft`, `candidates`, `propose`, `observe_chain`, `memory_bytes`, `stats` |
| `tree` | `DraftTree`, `Sources`, `SpkTreeWindow`, `TreeShape`, `TreeBuilder`, `NodeId`, `Merge`, `RankBy` | `DraftTree::{new, chain, from_parents, push, attend, masks, write_mask_bytes, write_mask_additive, path, jumps, close_live, admission_order, fill_window, validate}`; `TreeBuilder::{begin, add_child, add_chain, add_lattice, best_leaves, rank, ranked_path_prob, ranked_jump, build, build_dynamic, build_chain, build_static}`; `TreeShape::{chain, full, comb, from_parents, optimal}` |
| `verify` | `SamplingParams`, `Draw`, `Row`, `TargetRows`, `DenseRows`, `SparseRows`, `Rule`, `DraftDists`, `StepState`, `VerifyInput`, `Outcome`, `Rollback`, `KvMove`, `Checkpoint`, `Verifier` | `Verifier::{new, verify, sample_row, sample_rows, commit, kept_distribution, coupled_drafts}`; `gumbel_top_k`, `sample_children` |
| `coroute` | `RouterConfig`, `ExpertFormat`, `CoRoutePolicy`, `ByteReport`, `CoRouter` | `route`, `set_routes`, `plan`, `live_out`, `altered`, `union`, `entries`, `gather`, `planned_routes`, `groups_bytes`, `write_groups`, `report` |
| `projection` | `ModelShape`, `StepModel`, `Window`, `Drafter`, `Head`, `StepCost`, `Link` | `cost`, `step_mb`, `step_ms`, `tok_s`, `tp2_step_ms`, `experts_per_token`, `best_prefix`, `best_ranked_prefix`, `chain_tokens_per_step` |
| `drafter` | `LookupDrafter`, `DraftPolicy` | `new`, `economic`, `economic_over`, `begin`, `extend`, `propose`, `observe`, `index` |
| `engine` (feature `engine`) | `impl HostDrafter for LookupDrafter` | `factory` |
| `replay` | `ReplayConfig`, `ReplayReport` (and `DraftPolicy`, re-exported) | `replay`, `replay_with`, `next_token_hits`, `ReplayConfig::{drafter, step_ms, draft_step_ms}`, `ReplayReport::{tok_s, blended_tok_s, blended_tok_s_as_built}`, `synth::{quoting, records, code, prose}` |
| `rng` | `SplitMix64` | `philox4x32_10`, `uniform_at`, `uniform53`, `gumbel`, `exp64`, `weight`; the variate streams of the generator: `STREAM_SAMPLE` (K14's own), `STREAM_ACCEPT`, `STREAM_RESIDUAL`, `STREAM_DRAFT`, `STREAM_GUMBEL` |
| `stats` | `Fit` | `chi_square`, `chi_square_p`, `total_variation`, `fit`, `gamma_q`, `ln_gamma` |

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

`cargo test -p sparkplug-spec`: 62 unit tests and 29 integration tests, CPU only. The engine's host
windows are tested in `sparkplug-models` (§7.1).

| File | Establishes | Size |
|---|---|---|
| `tests/exactness.rs` | Equality emits the K = 0 sequence for any tree, any dead rows and both draws. Rejection preserves the joint distribution of the first three emitted tokens for drawn, deterministic and mixed children. Greedy is exact under both rules. Acceptance matches theory. Two wrong rules fail the same tests. | 1,500 sequences × 5 draft styles, over 20,000 accepting steps; 150,000 trials per histogram: χ² p > 10⁻⁴, total variation < 0.02; the wrong rules at p < 10⁻¹² |
| `tests/rollback.rs` | I3, I6, I7 and I8 through the whole pipeline on a toy model that reads only the window record: lookup drafter and a second drafter merged, rows dropped under a budget, verification, rollback, GDP checkpoints. The rejection rule leaves the state of what it emitted. | 36,000 tokens at mean_a above 2.0; over 15,000 jumps, 8,000 dropped rows, 800 live cuts, 400 KV moves |
| `tests/seam.rs` | Parity with the engine's reference backend (§7.3). | see §7.3 |
| `tests/no_alloc.rs` | No allocation after construction; the bytes every structure reports. | 2,000 steps per loop |
| `tests/figures.rs` | Every figure of this document that was not measured on a machine. | 7 tests, one per section with figures |
| `lookup` unit tests | The longest match is the longest there is; a running match runs no search; overlapping copies; `truncate`; fixed memory and forgetting; wrap at 2³²; candidate ranking and confidences, whatever the room for them and past 64 continuations; the calibrator. | 12,000 positions against brute force |
| `tree` unit tests | Chains are the window of version 1; attention sets hold ancestors only; broken trees are refused; the layout of the window record; merging; ranking; fixed and optimal shapes; the lattice of a block drafter. | |
| `verify`, `coroute`, `projection`, `replay`, `rng`, `stats` unit tests | Commits, stops, budgets and GDP checkpoints on small trees; coupled drafts under every truncation; a routed expert two rows choose is read once, budgets, trimming, plans as permutations of the routes; the published step part by part; the economic prefix of a ranking against every prefix built and costed (200 rankings); replay accounts; Philox known answers; χ² tables. | |

### 10.3 Measurements owed and open questions

1. **Lookup acceptance on real transcripts.** Token ids of served requests (code edits, tool calls,
   answers over retrieved text) through the replay of §8. Needs no device. Replayed on this
   repository's text instead ([V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md)):
   - with the MTP drafter on demand, +134.9 % to +176.1 % against the MTP drafter alone where the
     output copies its prompt, and +4.9 % on new code `[ESTIMATE]`;
   - as built, +130.2 % to +173.5 %, and +1.7 % on new code.

   Still owed: served transcripts, and the checkpoint's own tokenizer.
2. **What the KV rows of the MTP block cost in a step without draft steps** (§7.1): bytes and
   launches of the append, bounded here by one draft step. With item 1 it decides whether a request
   keeps the MTP drafter beside the lookup drafter: the range of the last column of §8.
3. **The streamed bandwidth of K03 and K06 at 8 rows.** The step model charges every row at the
   practical bandwidth; K06 as built is compute-bound at one row, 140 GB/s
   ([CUDA_KERNELS.md](CUDA_KERNELS.md) K06), and is not measured at eight. Needs the device.
4. **How many routed experts the rows of a tree share** (§6.2), from the routes of recorded windows
   through `CoRouter::set_routes`.
5. **The calibration of the draft head's probabilities** as confidences (§4.2), and the acceptance of
   its second and third candidates (§4.3).
6. **`DropByValue` on the device** needs, per row, the routed experts it may add
   (`floor(path probability × experts_per_token)`); the window record carries only the admission order.
7. **Lever L3 with jumps**, and **K06 beyond 16 rows**, which only a kernel set of 16 rows per launch
   would meet (§7.2).
8. **A sampling drafter.** Coupled drafts need noise in the draft head; whether the MTP drafter's
   acceptance at temperatures above 0 justifies it is `[UNVERIFIED]`.

Limits of the crate as it stands: at most 64 rows per window, 32 routes per row, 65,000 candidates per
builder; one slot per structure (a batch is one set of structures per slot); no penalties, logit bias
or logprobs in the sampler, as in K14.

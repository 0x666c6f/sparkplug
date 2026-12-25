# ADR-003 (revised): Multi-slot continuous batching with a dedicated B = 1 fast path

**Status:** accepted (2026-12-20) as "strictly one active request in version 1, with a FIFO queue";
**revised 2026-12-21** — the strict-c1 lock-in is superseded by multi-slot continuous batching;
**revised 2026-12-22** — batched steps run on the device, and measurements there replaced the rule
"K = 0 above B = 2" ([MTP policy](#the-mtp-policy-measured)); then the engine began to pick the drafts of each program and who
shares it ([what a row is worth](#what-a-row-is-worth)), to give every stream one step a round, and to read
a document once for all requests that arrive with it. The filename is kept so that every
existing link resolves; the original decision is summarised under [History](#history).

**2026-12-23:** the decision stands. Two things around it have changed. A step program takes 16 entries and 32 rows since
c533a09, where it took 8 and 24: [Decision details](#decision-details) has the new limits, and the replays of [how the rule
was chosen](#what-a-row-is-worth) are of the old ones. And since ba361fc the MTP drafter's own score of a draft counts too
where the engine picks K ([how often drafts are right](#what-a-row-is-worth)).

Version 1 generates for up to `--max-concurrency` requests at once (default **8**, configurable
**1 … 16**), each in its own state slot, advanced together by one engine thread: **continuous
batching**. A request arriving while others decode is admitted in the next round if a slot is
free; otherwise it waits in the bounded FIFO queue. A single active request runs a **dedicated
zero-overhead B = 1 fast path** — the full-step CUDA graph with MTP K = 2 — so the c1 headline number
of [SPEC.md](../SPEC.md) §10 (G-D1) is unaffected by the batching machinery.

## Context

The original decision gave up concurrent throughput (the baseline reaches 180.69 tok/s at c4 and
237.96 at c8 `[STUDY §1.5]`) to keep every number a c1 number. Three things changed:

- **Users are not one stream.** Agents fan out sub-requests; chat front-ends issue title and summary
  requests next to the main turn. Under strict c1 each waits a full generation in the queue.
- **The state layout was already c2-ready** (self-contained, position-indexed slots addressed through a
  slot record; `slot_of_row[8]` in the step control block; decode kernels written for up to 8 rows), so
  batching is additions, not changes.
- **The MTP trade-off flips with concurrency.** The `oMLX` finding: drafts pay off while the step is
  bandwidth-bound by weights; once a batch of B > 2 sequences fills the step with useful rows, `1 + K`
  rows per sequence add compute and verification cost without adding bandwidth headroom, and MTP becomes
  a net loss. The baseline's own c4/c8 numbers are consistent with that. (Measured on this engine, that
  is not so: one draft pays at every batch size, the second up to three slots.
  [The MTP policy](#the-mtp-policy-measured).)

What must not change: the c1 step. Its budget leaves 0.17 ms for overhead at the best measured
acceptance ([SPEC.md](../SPEC.md) §4.3); a scheduler on the c1 path would eat it.

## Considered options

| Option | Why not |
|---|---|
| Keep strict c1 (the original decision) | Parallel sub-requests and side requests serialise behind each other; the machine idles at a fraction of its throughput under any concurrent load. |
| The baseline's design: paged KV pool, 65 captured graphs, a general scheduler on every step | 5.83 ms of residual per 23.06 ms c1 step `[STUDY §1.7]`: exactly the overhead the c1 gate cannot afford. |
| Batching with one shape-polymorphic graph | Polymorphic graphs on `sm_121a` either re-capture or run eager; both cost the c1 step. |
| MTP off (K = 0) for B > 2, the rule of the first revision | Slower than one draft at 2 and at 8 slots, the sizes measured ([below](#the-mtp-policy-measured)). |
| **Multi-slot continuous batching: a graph per batch size, MTP at every batch size with fewer drafts in large batches, a B = 1 fast path that is the M2 step graph unchanged** | Chosen. |

## Decision details

- **Admission.** At most `min(--max-concurrency, --slots)` requests are between `Admitted` and
  `Finalizing` (invariant I1, revised). Requests are admitted in arrival order (I2 unchanged); the
  bounded FIFO queue (`--queue-capacity`, default 8) holds the rest and answers HTTP 429 with
  `Retry-After` when full. A request that a free slot is there for does not count towards it, whether or
  not the engine has looked yet: as many can arrive at once as there are slots and places in the queue.
  `--max-concurrency 1` is the original strict-c1 FIFO.
- **The round.** One engine thread runs rounds: a prefill pass, if there is a prompt to read, then one
  step of *every* decoding stream, in as many programs as that takes, or in one more where that [gets more
  done](#what-a-row-is-worth). So 16 streams that can share a program have one of 16 a round, now and then more,
  and one step each, and no stream gets ahead of another. The program with the slot that has waited longest runs first.
  A stream whose client does not read takes no steps until it does, and holds up nobody.
- **Prefill between the steps.** A pass has at most 8,192 rows (`--max-prefill-rows`, the Track 2 chunk)
  while nobody decodes, and 1,024 (`--interleaved-prefill-rows`) between two tokens of the streams, about 0.4 s
  `[ESTIMATE: 2.28 s for 8,139 rows, at 70 % of the rows per second]`. The passes go by turns to the
  request that came first and to the one with the fewest rows left: a short prompt behind a long one
  waits for one pass, and the long one still gets every other. What the prompt whose turn it is leaves of the
  pass goes to the others, shortest first, so several short prompts are read in one pass. A pass costs the
  time of 192 rows on top of its own, whatever its length `[ESTIMATE]`. With `--layered-prefill-rows N` (off by
  default) a pass between two tokens may have N rows, cut between the layers into parts that take no longer than
  such a pass, with a step of every stream after each: what a pass costs whatever its length is then paid once for
  all of them ([ARCHITECTURE.md](../ARCHITECTURE.md) §7.3).
- **What several prompts share is read once.** A request takes its slot, and the longest cached prefix with
  it, when it is admitted — unless a request ahead of it is still reading a part that both prompts begin
  with, and that part saves more than the 192 rows a pass costs. Then it waits, without a slot, until the
  part is read and a checkpoint stands at the end of it. Its turns go to the reader meanwhile, so waiting
  costs it nothing. A request that drafts does not wait for one at K = 0, which leaves no rows of the drafter.
- **Where a request resumes.** At a checkpoint of the longest cached prefix, as before. For one that drafts,
  only a prefix with the MTP drafter's KV rows counts, which requests at K = 0 do not write. It also
  resumes *before* the position where a cached conversation parts from its prompt, not at it. The
  drafter's KV row of a position is made with the token after it, so the row at the very end of the shared
  part belongs to the other conversation. The first request to part there may have to read some rows again;
  the pool keeps a checkpoint 64 positions before that place then, and the next ones resume at it. Where the
  RAM tier or the SSD has more of the prompt than any slot ([ADR-006](ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md),
  [ADR-008](ADR-008-ssd-prefix-cache.md)), the request resumes there all the same: one row of the other
  conversation can make a draft worse, but no token wrong, and costs less than reading the rest again.
- **The batch step.** Decoding slots can share a program if they have the same sampler site, head and
  drafter, and room for a window: up to `--step-batch` (16) of them. Those that K14 samples can also go
  through a program of the host's, where that [gets more done](#what-a-row-is-worth). A program of B entries
  with windows of E rows runs B · E rows. The kernel families that touch only rows (K02–K04, K06–K08)
  see a longer window; the others take `entry_rows` = E: row r is row `r % E` of the window of entry
  `r / E`, whose control block and slot record are elements `r / E` of two arrays in control memory
  ([CUDA_KERNELS.md](../CUDA_KERNELS.md) §1.4). An entry with fewer drafts than the window holds verifies
  its own and pads the rest. What a program computes for an entry is, bit for bit, what the entry
  computes alone: `crates/sparkplug-models/tests/isolation.rs` compares the windows, states, readouts, tokens
  and checkpoints of requests that run together, at 4, 8 and 16 slots, with those of each request alone,
  whoever picks K and whoever drafts.
- **Per-batch-size CUDA graphs.** A program shape — B, the window's rows, the drafts it makes, the
  head — is captured the first time it runs and replayed from then on. B is the exact number of entries:
  no padding entries. Graph addresses (control blocks, slot records, scratch) are engine-lifetime
  constants, so changing the batch composition rewrites data, never a graph.
- **The K of a program.** The engine picks it: as many drafts as are worth their rows to the slots of the
  program ([what a row is worth](#what-a-row-is-worth)), up to `--mtp-k` (2) of the MTP drafter's in a window and
  up to `--host-drafts` (7 with `--drafter hybrid`) of the host's. A request that names its K has that one, or 1
  in a program of more than **three** entries (`SPK_FULL_K_ENTRIES`, `--mtp-full-batch`), and so has every request under
  `KPolicy::Fixed`: the same requests then run the same programs every time, which is what gates and
  comparisons need. Whatever K is, a program has at most 32 rows (`SPK_STEP_ROWS`), so B entries make at most
  32 ÷ B − 1 drafts each. K is recorded per step and per request (`k_effective_max`), and the telemetry mode tag
  keeps speculative and K = 0 numbers apart ([ADR-007](ADR-007-telemetry.md)).
- **Drafts of the host.** A window can also be written by the host: by a drafter that copies from the text
  (`HostDrafter`, [V2_SPEC_TREE.md](../V2_SPEC_TREE.md) §7.4, `--drafter hybrid`), or by the constraint of a request
  (`Constraint`), which drafts the text that is certain and cuts the drafts that would break its rules. They are
  drafts like any other, under the same rule, and rolled back alike. A drafter says what it would draft and how
  likely that is right. Whose drafts run, how many of them, and whether the MTP drafter drafts behind them is
  the engine's to decide, who knows what the other slots of the program have.
- **Constrained requests.** A sampled token that the constraint of a request does not allow is drawn again
  on the host, among those that are allowed and with a second variate of the seed and the position; all
  others are served as without one, by the screen and K14. Both are functions of the text before, so what a
  request emits still does not depend on K or on its neighbours.
- **The B = 1 fast path** is the M2 full-step graph with MTP K = 2 exactly as specified before this
  revision: one graph launch per step, the device advances position, window and ring base itself, and
  the host writes nothing between steps (the slot record and control block are swapped only when the
  resident slot changes, which never happens with one active request). As built, the control block is also
  written when the host has changed it: another window, or drafts of its own.
- **State.** Each slot owns its KV arena *and its own GDP state ring* (`ring_entries × 28,409,856 B`).
  Slots share one 64-token-grid prefix cache: a prompt whose longest cached prefix lives in a slot that
  another active request holds is **forked** into a free slot — the KV rows `[0, R)` copied and the GDP
  checkpoint at `R` restored into the new slot's ring — so concurrent conversations sharing a system
  prompt or a conversation history never recompute it ([ADR-006](ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md)).
- **Readback.** Per-step outputs of every batch entry (emitted ids, `n_emit`, flags) are appended by the
  device to a **16 MiB pinned host staging buffer** (`SPK_MEM_STAGING`, `SpkStagingView`), so token
  readback never waits on a pageable copy or a page fault (ARCHITECTURE.md §5.3). As built, only the separate
  step-graph design named below has such a buffer: the engine copies the control blocks of a program's entries to
  the host after each program.
- **Sampling parameters are per control block**, so every slot keeps its own temperature, seed and
  stop ids; I8 (tokens depend only on prompt, parameters and seed) holds per slot.

Both backends implement the batched programs. On the CPU reference backend, `entry_rows` is a loop over
the entries; it is the oracle the device kernels are held to (`crates/sparkplug-cuda/tests/batch.rs`).
`SpkBatchView`, `ctl->batch`, padding entries and graph sizes of 1, 2, 4, 8 and 16 belong to a separate design in
`crates/sparkplug-cuda/src/step_graph` ([M2_STEPGRAPH_NOTES.md](../M2_STEPGRAPH_NOTES.md)), which the
engine does not use.

## The MTP policy, measured

GB10, recipe `w25-int4-mxfp8`, `sparkplug serve` (working tree of 12cb969), c streams with distinct prompts of
4,973 to 7,254 tokens, temperature 0, 256 tokens a stream. Aggregate tok/s including TTFT; step times are
the median gap between two chunks of a stream `[MEASURED]`:

| Streams | K = 1 | K = 2 | K = 1 over K = 2 | Step, K = 1 / K = 2 |
|---:|---:|---:|---:|---:|
| 2 | 152.5 | **165.8** | 0.92 | 22.4 / 25.5 ms |
| 3 | 192.0 | **199.9** | 0.96 | 26.2 / 30.8 ms |
| 4 | **226.6** | 219.4 | 1.03 | 28.9 / 36.2 ms |
| 5 | **246.2** | 222.7 | 1.11 | 33.3 / 44.5 ms |
| 6 | **264.9** | 241.4 | 1.10 | 37.4 / 49.7 ms |
| 8 | **300.4** | 272.4 | 1.10 | 44.2 / 59.1 ms |

Medians of 3 passes; host load 8–14 for 2 to 6 streams, 4–6 for 8. At 8 streams K = 0 made 280 to 286 tok/s
with steps of 28.0 to 28.5 ms (2 passes, load 11–13).

Why: the tokens a step commits per slot were 1.69 at K = 1 and 2.06 at K = 2. The second draft adds
0.37 tokens, about 22 %, whatever the batch, while the time it costs grows with the batch: 14 % at two
slots, 33 % from five on, because the rows of a large batch no longer share much of what they stream.
The first draft adds 0.69 tokens for 57 % more time at eight slots. A text whose drafts are accepted more
often than these moves the crossover up: K = 2 is the better choice at 8 slots when the second draft
is accepted in more than about 82 % of the cases in which the first one is, at a first-draft acceptance of
69 % `[ESTIMATE: from the step times above]`.

**The kernels have become faster since**, the more so the more rows a step has ([M2_NOTES.md](../M2_NOTES.md)
§13). The same gap between two chunks with the kernels of 7a314ff, medians of two to four runs `[MEASURED]`. One
stream runs G-D1's prompt, several run the prompts of the decode suite with 128 tokens each:

| Streams | K | Rows | Step before | Step now |
|---:|---:|---:|---:|---:|
| 1 | 2 | 3 | 18.2 ms | 18.3 ms |
| 1 | 4 | 5 | 23.2 ms | 22.9 ms |
| 1 | 7 | 8 | 29.9 ms | 28.4 ms |
| 4 | 1 | 8 | 28.9 ms | 27.4 ms |
| 8 | 1 | 16 | 44.2 ms | 38.7 ms |
| 8 | 2 | 24 | 59.1 ms | 50.1 ms |

"Before" is the table above, and M2_NOTES §12 for one stream. K = 1 stays the faster one at eight streams,
348.6 against 318.4 decode tok/s (host load 5–11 and 18–28), but a second draft would pay there from about
71 % on instead of 82 % `[ESTIMATE]`. K = 2 at four streams has not been timed with these kernels. The eight
prompts brought 1.714 tokens a step at K = 1 and 2.116 at K = 2: 0.71 of the first drafts were right, and
0.56 of the second ones behind them.

## What a row is worth

So K follows the text and the streams instead of the number of slots alone. K never decides which tokens a
request emits, only how many a step does: the rule is about time, and it may change from one step to the
next.

- **What rows cost.** A table with a time for every program (`StepCosts`): by its slots, the rows of their
  windows, and what the drafter does behind them. `tools/step_sim --json` writes one for the kernels of a
  build, with the steps that were timed on the device beside those of its model, and `--step-costs FILE`
  reads it (`sparkplug_spec::engine::step_costs`). Without a file the engine has a table of its own. Nine steps
  in it are as they were timed: for one slot 14.4 ms at K = 0 `[MEASURED: G-D0]` and 18.2, 20.9, 23.2, 26.7 and
  29.9 ms at K = 2, 3, 4, 5 and 7 `[MEASURED: M2_NOTES §12, 2026-12-22]`, kernels of 3a718e6; for four and eight slots
  the last three of the table above. The other shapes come from the model of `tools/step_sim` for the kernels of
  816f28d `[ESTIMATE]`: what lies between two steps that were timed, or beyond them, is off by as much as they
  are, in proportion. The engine's own table ends at eight slots and 24 rows; beyond that its last two values are
  carried on in a straight line. Six numbers do as well for a machine nobody has a model of (`CostLine`, `--step-costs
  row=1.6,pass=10.9`): a pass over the weights 12.7 ms, every row 1.3 ms, 2.7 ms once if there is more than one
  entry, 0.09 ms for each entry, and 0.85 ms for each draft made for the next step, plus 0.11 ms for every further
  entry, which misses none of the steps of 7a314ff by more than 3 %. Only what the times are in proportion to each
  other decides a K: a machine that is slower by the same factor everywhere picks the same one.
- **What the host's samples cost.** The host samples a request that asks for log-probabilities, a logit bias, a
  penalty, a temperature above 1 or, above 0, a `min_p` below 0.005. One such request used to cost everybody a second
  pass over the weights in every round. It need not: the host draws for any request the token that K14 would, by the
  same definition from the same seed and position, so all of them can share a program of the host's. The table says what
  that program takes longer (`HostCosts`). Once, 1.05 ms: 0.95 for the full head instead of the screen `[MEASURED:
  M2_NOTES §8]`, and 0.1 for the second half of the step `[ASSUMPTION]`. And for each row 0.15 ms: 0.09 to read its
  logits and 0.06 to draw from them `[MEASURED-CPU: one X925 core, 24 rows, logits in the host's memory]`. That is what
  one thread takes; that several may draw side by side ([ARCHITECTURE.md](../ARCHITECTURE.md) §9.3) is left out. A round
  with both kinds is planned with them apart, each program at its price, and with them together; the plan that gets more
  done per ms runs. With one kind there is nothing to choose, and the plan is the one there always was.
- **How often drafts are right.** For each request, each kind of draft and each place in the window, starting
  from the average (0.71 for the first MTP draft, 0.56 for the next one behind a right one) and following the
  text; half of what is known is forgotten after 34 windows. A draft counts whether a row verified it or not,
  because the tokens that came tell. The hybrid drafter says of each of its drafts how likely it is right.
  (2026-12-23: since ba361fc the MTP drafter does so too, where the engine picks K. Its screened head writes a score for
  each draft into `SpkStepCtl::draft_confidence`: the winner's share of the softmax over the candidates it has rescored, or 0
  for none. For the window at hand the score stands in place of the history. As long as a request has no history, the first
  draft of its window takes the harmonic mean of the score and the average, if the score is the lower one. For the drafts to
  be made next, score and history count half each. The history still learns from the tokens that came, and from nothing
  else.)
- **What a slot can do with a window.** It may have several chains of drafts for the same tokens: the MTP
  drafts that the last program left, and up to two copies that the host drafter proposes, each cut by the
  request's constraint and carried on where that is certain. For each depth from 0 to 7 the window begins the
  chain that is expected to emit the most tokens.
- **The plan of a round** is the one that gets the most *work* done per ms: who shares a program, and how deep
  its windows are. The work of a slot's tokens is the time that they take it at its best, the least ms per
  token of a program of slots like it. The most tokens per ms would be the wrong aim: a copy has only so many to give,
  and they come cheap in any step, so hurrying through them is worth little. The slots stand in the order of what
  depth is worth to them, and programs are stretches of that order. For a rate `r` the stretches and depths with the
  most `work − r × ms` are found exactly, by dynamic programming; then `r` is the rate of that plan, until it no
  longer grows. Of all ways to part up to five slots, those that keep no such order included, the best gets 0.04 %
  more done on average and 3 % at worst `[MEASURED-CPU: random rounds]`.
- **The MTP drafts for the step after** are as many as are worth the time of making them and of their rows
  (`KRule::make`). That time is worth the tokens that the program's slots would have in it with the MTP drafter at
  its best. A slot that copies needs drafts only if its copy breaks, and counts as likely as that is.
- **On demand.** A program whose windows are all copies makes none. Once its tokens are known, so is who has
  nothing to go on with; if it pays, those drafts are made then, in a program of their own that costs their time and
  0.1 ms `[ASSUMPTION]`.
- **Probes.** One program in 17 makes one draft more than pays. Nobody verifies it unless it turns out to
  be worth a row, but the next tokens show whether it was right. So a text that has become easy to predict
  is noticed, even by a stream at K = 0.

Eight streams, of which the host samples one, take in a round, in ms `[ESTIMATE: the costs above]`:

| K | apart: seven, and the host's one | together | for comparison: eight that K14 samples |
|---:|---:|---:|---:|
| 0 | 26.0 + 15.6 = 41.6 | 29.8 | 27.6 |
| 1 | 36.5 + 17.3 = 53.8 | 42.2 | 38.7 |
| 2 | 47.0 + 19.7 = 66.7 | 54.8 | 50.1 |

Two rules come before the price. An engine whose screen may miss a token (a margin below 10, or a cap
below 512) has no programs with both: the full head finds what such a screen misses, so what a request says would depend
on who else is there. And where the requests name their K, kinds that share programs part again only in a round in
which nobody waits for more programs than there are others.

At the default costs, for slots alike, the first draft pays from this acceptance on, and a second one, if it is
right as often as the first `[ESTIMATE: the costs above]`:

| Slots in the program | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first draft | 0.10 | 0.28 | 0.29 | 0.30 | 0.37 | 0.38 | 0.40 | 0.39 |
| second draft | 0.45 | 0.46 | 0.60 | 0.62 | 0.62 | 0.71 | 0.70 | 0.71 |

At the averages that is K = 2 up to three slots and K = 1 from four on, as with the fixed rule. It stays K = 2 for
a lone slot when seven drafts are allowed, and it was K = 2 that was fastest there. Which kernels the table is
of matters: by the steps of 6562d82, which has faster ones for a batch, a second draft pays up to five slots
`[ESTIMATE: tools/step_sim]`.

**How the rule was chosen.** There were two before it. The engine had one that asked of every draft whether it paid
in the program that its slot was in, with the slots in the order they had waited, and every host drafter decided
alone what to propose. `sparkplug-spec` had a coordinator, which searched as above and which no engine called. Both ran
over the same requests, beside the same stand-in for the MTP drafter and at the same step times (`compare_policies`,
1d47228); the search went into the engine and was compared once more (62ffaa6). Tokens per second of all streams
`[ESTIMATE]`, with the hybrid drafter and up to 7 of its drafts in a window (2026-12-23: this table and the figures below
it are of programs with 8 entries and 24 rows at most, and have not been made again; the limits did not bind one stream):

| Text | Streams | MTP drafts alone | The engine's first rule | The coordinator | The engine now |
|---|---:|---:|---:|---:|---:|
| This repository's | 1 | 126.5 | 157.6 | 157.4 | 157.4 (+24.5 %) |
| | 4 | 271.8 | 279.5 | 294.1 | 293.9 (+8.1 %) |
| | 8 | 369.5 | 346.4 | 379.3 | 379.6 (+2.8 %) |
| | 16 | 375.1 | 350.7 | 396.7 | 397.6 (+6.0 %) |
| What the model itself wrote | 1 | 112.6 | 116.9 | 116.8 | 117.1 (+4.0 %) |
| | 4 | 244.4 | 242.7 | 245.6 | 245.7 (+0.5 %) |
| | 8 | 344.9 | 339.7 | 346.2 | 346.0 (+0.3 %) |
| | 16 | 344.6 | 340.2 | 346.7 | 346.7 (+0.6 %) |

- **The first rule lost to MTP drafts alone from eight streams on**, because one slot's long copy made a row for
  everybody, and because nobody asked who should share a program.
- **It holds at other prices, draws and stand-ins**: on the repository's texts the engine gains 28.4, 6.9, 2.7 and
  5.8 % at the step times of 6562d82, and 43.3, 22.5, 11.9 and 17.2 % beside an MTP drafter that is no better at copies
  than elsewhere.
- **Tried and left out** `[ESTIMATE]`, in the same replays: at least one MTP draft behind every program, no probes
  (0.3 % more on new text at eight and sixteen streams, but nothing would notice a text that has become easy), three
  orders of the slots instead of one (0.4 % more at sixteen streams, for three searches), programs that never part
  (0.4 % less at eight), and rows of the next step priced for all slots of the program at one depth (0.7 % to 0.9 % less at
  eight and sixteen).

None of this has been timed on the device, and neither has what the rule gains over the fixed K on texts that are easier
or harder to predict than the average. [V2_LOOKUP_ACCEPTANCE.md](../V2_LOOKUP_ACCEPTANCE.md) §7 has the gains by kind of
text.

## Consequences

- Concurrent clients share the machine as a batch instead of queuing behind each other; aggregate
  throughput under load approaches the baseline's batched numbers instead of staying at c1.
- The c1 gate is measured exactly as before (`bench --suite decode`, one client): with one active
  request the engine runs the B = 1 fast path, so batching costs the c1 step nothing.
- Every step and every request records its batch size and effective K; numbers measured at B > 1 are
  never reported as c1 numbers, and `lossless_k0` numbers are never mixed with speculative ones.
- Fairness is per round: every stream has one step in it, and prompts are read by turns. There is no
  priority or pre-emption. A long prompt delays the streams by 1,024 rows a round, not by the whole of it, and
  takes longer to read itself: about 70 % of the rows per second of 8,192-row passes `[ESTIMATE]`.
- Where the engine picks K, two runs of the same requests may run different programs, because they arrive
  differently; their tokens are the same. What has to run the same programs names its K. A host drafter also keeps
  what it learned of its last request about how often each kind of copy holds, so the programs of a request, and
  never its tokens, depend on those before it.
- **Copies are paid for by the new text beside them.** The plan is the best for all streams together, and not
  for each. Beside one stream of any kind of text, one that writes new prose is 8 % slower than if nobody copied, and
  7 % among four, because the others' copies make the windows deeper; among eight and sixteen it is about 1 % slower or
  less, or up to 10 % beside an MTP drafter that is no better at copies than elsewhere `[ESTIMATE]` (2026-12-23: for four
  streams and more, in programs of 24 rows at most). No option bounds
  that yet. One would go into `plan_steps`, right behind `Search::best`, and has to hold for the round: the time of
  all its programs for each token of a stream without a copy, against the same in the plan of a round without the
  copies; while it is too much, the search is made again with windows one draft less deep. A bound for each program
  alone would do harm. It would part the new text from the copies, and a stream has one step in a round, so it would
  wait for both programs: of two streams, about 43 ms a round instead of 35 by the engine's table `[ESTIMATE]`.
- The engine thread still owns all GPU objects; there are no locks around the model.
- Memory: one KV arena and one GDP ring per slot. With the defaults (8 slots, 131,072 tokens) the arenas
  reserve 6,228,541,440 B, touched lazily, and the rings 909,115,392 B (ARCHITECTURE.md §6).

### An extra decode round during a long prompt

I kept the normal prefill turn. I tried letting a sole reader yield after a pass beside
decoders, with more than a pass left and at least two decoders ready. One had to be
within its first 32 output tokens. The reader got the next turn even if a shorter prompt
arrived. This can speed up the start of a reply while delaying someone else's first token.

[MEASURED-CPU] I replayed 208 completed calls from `agent_replay.py` forks with carried
tails, seed 4, four clients, eight slots and a shared pool of 1,048,576 positions. The Rust
scheduler and cache made the admission, restore and pass decisions. The policy deferred
110 passes. I held the recorded emissions per step and delays after dependencies fixed.

[ESTIMATE] Summing GB10 MXFP4 trace costs (median by pass size and context for interleaved
prefill, linear cost for larger passes, mean by batch size, preceding prefill and first
output for decode), p90 from submission to token 32 fell from 6.484 to 6.292 s. But p90
to first token rose from 3.772 to 4.056 s. These percentiles can describe different calls.
Compare both from submission and check time to drain the same work in any further trial.

## History

The original decision (2026-12-20): exactly one request generated at a time (c1); others wait in a
bounded FIFO queue; no batching, scheduler, pre-emption, priority or time slicing; state laid out so
that c2 could be added later without changing existing structures. Its c2-readiness provisions —
self-contained slots, the slot record, `slot_of_row[8]`, 8-row decode kernels, per-control-block
sampling parameters — are exactly what this revision builds on.

The rule for K has had four forms: K = 0 above two slots, on the strength of the `oMLX` finding; `--mtp-k` up to three
slots and 1 above, from measurements (d97241c), which is what `KPolicy::Fixed` still does; a price for each draft in the
program that its slot is in (1755e1a to 8949f34); and the plan of a whole round, above. (2026-12-23: the plan stayed. Since
ba361fc it also goes by the MTP drafter's scores.)

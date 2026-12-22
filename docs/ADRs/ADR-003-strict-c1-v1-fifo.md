# ADR-003 (revised): Multi-slot continuous batching with a dedicated B = 1 fast path

**Status:** accepted (2026-12-20) as "strictly one active request in version 1, with a FIFO queue";
**revised 2026-12-21** — the strict-c1 lock-in is superseded by multi-slot continuous batching;
**revised 2026-12-22** — batched steps run on the device, and measurements there replaced the rule
"K = 0 above B = 2" ([MTP policy](#the-mtp-policy-measured)); then the engine began to pick K for each
program ([what a row is worth](#what-a-row-is-worth)), to give every stream one step a round, and to read
a document once for all requests that arrive with it. The filename is kept so that every
existing link resolves; the original decision is summarised under [History](#history).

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
  step of *every* decoding stream, in as many programs as that takes. So 16 streams have two programs of
  8 a round and one step each, and no stream gets ahead of another. The slots that have waited longest
  are in the first program, which also keeps the programs' slots together from round to round. A stream
  whose client does not read takes no steps until it does, and holds up nobody.
- **Prefill between the steps.** A pass has at most 8,192 rows (`--max-prefill-rows`, the Track 2 chunk)
  while nobody decodes, and 1,024 (`--interleaved-prefill-rows`) between two tokens of the streams, about 0.4 s
  `[ESTIMATE: 2.28 s for 8,139 rows, at 70 % of the rows per second]`. The passes go by turns to the
  request that came first and to the one with the fewest rows left: a short prompt behind a long one
  waits for one pass, and the long one still gets every other. Several short prompts are read in one round
  if they end there and take no longer than one long pass; each counts 192 rows on top of its own, which is
  what a pass costs whatever its length `[ESTIMATE]`.
- **What several prompts share is read once.** A request takes its slot, and the longest cached prefix with
  it, when it is admitted — unless a request ahead of it is still reading a part that both prompts begin
  with, and that part saves more than the 192 rows a pass costs. Then it waits, without a slot, until the
  part is read and a checkpoint stands at the end of it. Its turns go to the reader meanwhile, so waiting
  costs it nothing.
- **Where a request resumes.** At a checkpoint of the longest cached prefix, as before; one that drafts
  resumes *before* the position where a cached conversation parts from its prompt, not at it. The MTP
  drafter's KV row of a position is made with the token after it, so the row at the very end of the shared
  part belongs to the other conversation. The first request to part there may have to read some rows again;
  the pool keeps a checkpoint 64 positions before that place then, and the next ones resume at it. Where the
  RAM tier or the SSD has more of the prompt than any slot ([ADR-006](ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md),
  [ADR-008](ADR-008-ssd-prefix-cache.md)), the request resumes there all the same: one row of the other
  conversation can make a draft worse, but no token wrong, and costs less than reading the rest again.
- **The batch step.** The decoding slots of a round that can share a program (same sampler site, head and
  drafter, and room for a window) run as one, up to `--step-batch` (8, at most 16) entries. A program of B entries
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
- **The K of a program.** The engine picks it for each program, up to `--mtp-k` (2): a draft gets a row if
  it is right more often than the row costs ([what a row is worth](#what-a-row-is-worth)). A request that
  names its K has that one, or 1 in a program of more than **three** entries (`SPK_FULL_K_ENTRIES`,
  `--mtp-full-batch`), and so has every request under `KPolicy::Fixed`: the same requests then run the
  same programs every time, which is what gates and comparisons need. Whatever K is, a program has at most
  24 rows (`SPK_STEP_ROWS`), so B entries make at most 24 ÷ B − 1 drafts each. K is recorded per step and per
  request (`k_effective_max`), and the telemetry mode tag keeps speculative and K = 0 numbers apart
  ([ADR-007](ADR-007-telemetry.md)).
- **Drafts of the host.** A window can also be written by the host: by a drafter that copies from the text
  (`HostDrafter`, [V2_SPEC_TREE.md](../V2_SPEC_TREE.md) §7), which then says whether the MTP drafter should draft behind its window, or by the
  constraint of a request (`Constraint`), which drafts the text that is certain and cuts the drafts that
  would break its rules. They are drafts like any other, under the same rule, and rolled back alike.
- **Constrained requests.** A sampled token that the constraint of a request does not allow is drawn again
  on the host, among those that are allowed and with a second variate of the seed and the position; all
  others are served as without one, by the screen and K14. Both are functions of the text before, so what a
  request emits still does not depend on K or on its neighbours.
- **The B = 1 fast path** is the M2 full-step graph with MTP K = 2 exactly as specified before this
  revision: one graph launch per step, the device advances position, window and ring base itself, and
  the host writes nothing between steps (the slot record and control block are swapped only when the
  resident slot changes, which never happens with one active request).
- **State.** Each slot owns its KV arena *and its own GDP state ring* (`ring_entries × 28,409,856 B`).
  Slots share one 64-token-grid prefix cache: a prompt whose longest cached prefix lives in a slot that
  another active request holds is **forked** into a free slot — the KV rows `[0, R)` copied and the GDP
  checkpoint at `R` restored into the new slot's ring — so concurrent conversations sharing a system
  prompt or a conversation history never recompute it ([ADR-006](ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md)).
- **Readback.** Per-step outputs of every batch entry (emitted ids, `n_emit`, flags) are appended by the
  device to a **16 MiB pinned host staging buffer** (`SPK_MEM_STAGING`, `SpkStagingView`), so token
  readback never waits on a pageable copy or a page fault (ARCHITECTURE.md §5.3).
- **Sampling parameters are per control block**, so every slot keeps its own temperature, seed and
  stop ids; I8 (tokens depend only on prompt, parameters and seed) holds per slot.

Both backends implement the batched programs. On the CPU reference backend, `entry_rows` is a loop over
the entries; it is the oracle the device kernels are held to (`crates/sparkplug-cuda/tests/batch.rs`).
`SpkBatchView`, `ctl->batch`, padding entries and graph sizes of 1, 2, 4 and 8 belong to a separate design in
`crates/sparkplug-cuda/src/step_graph` ([M2_STEPGRAPH_NOTES.md](../M2_STEPGRAPH_NOTES.md)), which the
engine does not use.

## The MTP policy, measured

GB10, stock artifact, `sparkplug serve` (working tree of 3abf9e1), c streams with distinct prompts of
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
§13). The same gap between two chunks with the kernels of 6d795e7, medians of two to four runs `[MEASURED]`. One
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

So K follows the text and the program instead of the number of slots alone. K never decides which tokens a
request emits, only how many a step does: the rule is about time, and it may change from one step to the
next.

- **What rows cost.** A line through the steps of today's kernels (`StepCosts`): a pass over the weights
  12.7 ms, every row 1.3 ms, 2.7 ms once if there is more than one entry, 0.09 ms for each entry, and 0.85 ms
  for each draft made for the next step, plus 0.11 ms for every further entry. It misses none of the six
  steps timed above by more than 3 %, nor three of up to four rows, whose kernels have not changed: 14.4 ms
  at K = 0 (G-D0) and 20.9 ms at K = 3 for one stream, 22.4 ms at K = 1 for two. The other shapes were
  weighed in as the first table has them, less what the kernels have gained at as many rows `[ESTIMATE]`.
  The costs are configuration: another machine, or faster kernels, have others.
- **How often drafts are right.** For each request and each place in the window, starting from the average
  (0.71 for the first MTP draft, 0.56 for the next one behind a right one) and following the text; half
  of what is known is forgotten after 34 windows. A draft counts whether a row verified it or not, because the
  tokens that came tell. A host drafter may say how sure it is of each proposal.
- **The rule.** Of all K that a program has rows for, take the one that emits the most tokens per ms if
  every step makes and verifies that many. That is the best the slots can do, and what a row has to beat:
  a draft at hand gets one if it brings more tokens per ms than that rate. The slots of a program share one
  K, so what counts is the sum over them, and a slot with fewer drafts pads.
- **Probes.** One program in 17 makes one draft more than pays. Nobody verifies it unless it turns out to
  be worth a row, but the next tokens show whether it was right. So a text that has become easy to predict
  is noticed, even by a stream at K = 0.

At the default costs, the first draft pays from this acceptance on, and a second one, if it is right as
often as the first `[ESTIMATE: the costs above]`:

| Slots in the program | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first draft | 0.09 | 0.14 | 0.19 | 0.23 | 0.28 | 0.31 | 0.34 | 0.37 |
| second draft | 0.44 | 0.49 | 0.56 | 0.61 | 0.65 | 0.69 | 0.71 | 0.74 |

At the averages that is K = 2 up to three slots and K = 1 from five on, as with the fixed rule. At four
slots, where that one has K = 1, the two are within 1 % of each other. It stays K = 2 for a lone slot when
seven drafts are allowed, and it was K = 2 that was fastest there. What the rule gains over the fixed one, on
texts that are easier or harder to predict than the average, has not been measured on the device.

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
  differently; their tokens are the same. What has to run the same programs names its K.
- The engine thread still owns all GPU objects; there are no locks around the model.
- Memory: one KV arena and one GDP ring per slot. With the defaults (8 slots, 131,072 tokens) the arenas
  reserve 6,228,541,440 B, touched lazily, and the rings 909,115,392 B (ARCHITECTURE.md §6).

## History

The original decision (2026-12-20): exactly one request generated at a time (c1); others wait in a
bounded FIFO queue; no batching, scheduler, pre-emption, priority or time slicing; state laid out so
that c2 could be added later without changing existing structures. Its c2-readiness provisions —
self-contained slots, the slot record, `slot_of_row[8]`, 8-row decode kernels, per-control-block
sampling parameters — are exactly what this revision builds on.

# ADR-003 (revised): Multi-slot continuous batching with a dedicated B = 1 fast path

**Status:** accepted (2026-12-20) as "strictly one active request in version 1, with a FIFO queue";
**revised 2026-12-21** — the strict-c1 lock-in is superseded by multi-slot continuous batching;
**revised 2026-12-22** — batched steps run on the device, and measurements there replaced the rule
"K = 0 above B = 2" ([MTP policy](#the-mtp-policy-measured)); a tick has one prefill pass, a short one
while anything decodes, or a few short prompts that take no longer; and the queue bound counts the
free slots. The filename is kept so that every existing link resolves; the original decision is
summarised under [History](#history).

Version 1 generates for up to `--max-concurrency` requests at once (default **8**, configurable
**1 … 16**), each in its own state slot, advanced together by one engine thread: **continuous
batching**. A request arriving while others decode is admitted at the next engine tick if a slot is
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
  `Retry-After` when full. `--max-concurrency 1` is the original strict-c1 FIFO. Full means one request
  for every slot and `--queue-capacity` more. Requests are admitted between ticks, so counting the
  waiting ones alone refused 7 of 16 simultaneous requests while 7 of 8 slots were free.
- **The engine tick.** One engine thread runs, per tick, one prefill pass, for a request that still has
  prompt to read, and then one decode step of every decoding slot, the ones whose prompt was read to its
  end in this tick included. Between two steps of a stream there is one pass at most, or a few short ones
  that take no longer (below), however many prompts wait. Before, every prefilling request ran a pass in
  every tick: seven of them put seven passes, up to 2.3 s each, between two tokens.
- **The length of a pass.** With nothing decoding, ≤ 8,192 rows (`--max-prefill-rows`, the Track 2
  chunk), so the time to the first token of a lone request is what it was. While anything decodes,
  ≤ 1,024 (`--interleaved-prefill-rows`): about 0.4 s a pass, at 70 % of the rows per second, because every
  pass streams the experts anew `[ESTIMATE: 8,139 rows in 2.276 s, M2_NOTES.md §1; up to 113 ms per pass
  for the experts, CUDA_KERNELS.md K07]`.
- **Whose pass.** By turns the request admitted first and the one with the fewest rows left. Strict
  arrival order would make a short question wait for the whole of a long document ahead of it; plain round
  robin would give every prompt of a burst its first token at the end of the burst.
- **Short prompts share a tick.** Every further tick costs the prompts that still wait a step of all
  streams. So while anything decodes, other prompts that end with one pass get it in the same tick, the
  shortest first, as long as the passes are together worth at most `--interleaved-prefill-rows` rows. Each
  counts 192 rows on top of its own, about 75 ms, for what a pass costs whatever its length: 40 ms with one
  row (M2_NOTES.md §10), up to 113 ms for the experts once it needs them all. That makes five prompts of a
  few rows a tick. No prompt is cut to fill what is left, so two long ones never share a tick. The rule was
  made for steps that ran slot after slot: there, the last of eight requests with one row to read had its
  first token after about 0.43 s, instead of 0.75 s at one pass a tick `[ESTIMATE: the costs of M2_NOTES.md
  §10]`. Steps are batched now, so a tick costs less; what the rule gains has not been measured since.
- **The batch step.** The decoding slots of a tick that can share a program (same sampler site, head and
  drafter, and room for a window) run as one, up to `--step-batch` (8) entries and 24 rows
  (`SPK_STEP_ROWS`). A program of B entries with windows of E rows runs B · E rows. The kernel families
  that touch only rows (K02–K04, K06–K08) see a longer window; the others take `entry_rows` = E: row r is
  row `r % E` of the window of entry `r / E`, whose control block and slot record are elements `r / E` of
  two arrays in control memory ([CUDA_KERNELS.md](../CUDA_KERNELS.md) §1.4). An entry with fewer drafts than
  the window holds verifies its own and pads the rest. What a program computes for an entry is, bit for
  bit, what the entry computes alone.
- **The order of the programs.** When the slots of a tick need several programs, the slots that have
  waited longest are in the first. So the programs keep their order from tick to tick, a new stream comes
  last, and no slot waits for more programs than there are others.
- **Per-batch-size CUDA graphs.** A program shape — B, the window's rows, the drafts it makes, the
  head — is captured the first time it runs and replayed from then on. B is the exact number of entries:
  no padding entries. Graph addresses (control blocks, slot records, scratch) are engine-lifetime
  constants, so changing the batch composition rewrites data, never a graph.
- **MTP concurrency policy.** Programs of up to **three** entries make K = `--mtp-k` (2) drafts a slot,
  larger ones **one** (`SPK_FULL_K_ENTRIES`, `--mtp-full-batch`). Whatever K is, a program has at most 24 rows
  (`SPK_STEP_ROWS`), so B entries make at most 24 ÷ B − 1 drafts each. The policy is evaluated per batch step
  and recorded per step and per request (`k_effective_max`), and the telemetry mode tag keeps
  speculative and K = 0 numbers apart ([ADR-007](ADR-007-telemetry.md)). Slots whose windows hold drafts of
  a host drafter ([V2_SPEC_TREE.md](../V2_SPEC_TREE.md) §7) run in programs of their own, which make no
  MTP drafts and hold as many drafts a slot as fit the 24 rows.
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
69 % `[ESTIMATE: from the step times above]`. A rule that follows each stream's acceptance could gain a
few percent on such texts; it is not built.

## Consequences

- Concurrent clients share the machine as a batch instead of queuing behind each other; aggregate
  throughput under load approaches the baseline's batched numbers instead of staying at c1.
- The c1 gate is measured exactly as before (`bench --suite decode`, one client): with one active
  request the engine runs the B = 1 fast path, so batching costs the c1 step nothing.
- Every step and every request records its batch size and effective K; numbers measured at B > 1 are
  never reported as c1 numbers, and `lossless_k0` numbers are never mixed with speculative ones.
- Fairness is per tick; there is no priority or pre-emption. A prompt delays the streams by one short pass
  per tick, not by its whole length and not once per waiting prompt. It pays for that with a later first
  token when it arrives while others decode: its passes are shorter, and a step of every stream runs
  between two of them.
- The engine thread still owns all GPU objects; there are no locks around the model.
- Memory: one KV arena and one GDP ring per slot. With the defaults (8 slots, 131,072 tokens) the arenas
  reserve 6,228,541,440 B, touched lazily, and the rings 909,115,392 B (ARCHITECTURE.md §6).

## History

The original decision (2026-12-20): exactly one request generated at a time (c1); others wait in a
bounded FIFO queue; no batching, scheduler, pre-emption, priority or time slicing; state laid out so
that c2 could be added later without changing existing structures. Its c2-readiness provisions —
self-contained slots, the slot record, `slot_of_row[8]`, 8-row decode kernels, per-control-block
sampling parameters — are exactly what this revision builds on.

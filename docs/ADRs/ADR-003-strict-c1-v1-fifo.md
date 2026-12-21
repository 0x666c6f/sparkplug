# ADR-003 (revised): Multi-slot continuous batching with a dedicated B = 1 fast path

**Status:** accepted (2026-12-20) as "strictly one active request in version 1, with a FIFO queue";
**revised 2026-12-21** — the strict-c1 lock-in is superseded by multi-slot continuous batching;
**amended 2026-12-22** — one prefill pass per tick, a short one while anything decodes, or a few short
prompts that take no longer; and a queue bound that counts the free slots. The filename is kept so that every existing link resolves; the original
decision is summarised under [History](#history).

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
  a net loss. The baseline's own c4/c8 numbers are consistent with that.

What must not change: the c1 step. Its budget leaves 0.17 ms for overhead at the best measured
acceptance ([SPEC.md](../SPEC.md) §4.3); a scheduler on the c1 path would eat it.

## Considered options

| Option | Why not |
|---|---|
| Keep strict c1 (the original decision) | Parallel sub-requests and side requests serialise behind each other; the machine idles at a fraction of its throughput under any concurrent load. |
| The baseline's design: paged KV pool, 65 captured graphs, a general scheduler on every step | 5.83 ms of residual per 23.06 ms c1 step `[STUDY §1.7]`: exactly the overhead the c1 gate cannot afford. |
| Batching with one shape-polymorphic graph | Polymorphic graphs on `sm_121a` either re-capture or run eager; both cost the c1 step. |
| **Multi-slot continuous batching: per-batch-size graphs, MTP only for B ≤ 2, a B = 1 fast path that is the M2 step graph unchanged** | Chosen. |

## Decision details

- **Admission.** At most `min(--max-concurrency, --slots)` requests are between `Admitted` and
  `Finalizing` (invariant I1, revised). Requests are admitted in arrival order (I2 unchanged); the
  bounded FIFO queue (`--queue-capacity`, default 8) holds the rest and answers HTTP 429 with
  `Retry-After` when full. `--max-concurrency 1` is the original strict-c1 FIFO. *Amended:* full means
  one request for every slot and `--queue-capacity` more. Requests are admitted between ticks, so counting
  the waiting ones alone refused 7 of 16 simultaneous requests while 7 of 8 slots were free.
- **The engine tick** (*amended*). One engine thread runs, per tick, one decode step for every decoding
  request, in admission order, and then one prefill pass for one request that still has prompt to read.
  Between two tokens of a stream there is one pass at most, or a few short ones that take no longer
  (below). Before, every prefilling request ran a pass in every tick: seven of them put seven passes, up
  to 2.3 s each, between two tokens.
- **The length of a pass** (*added*). With nothing decoding, ≤ 8,192 rows (`--max-prefill-rows`, the
  Track 2 chunk), so the time to the first token of a lone request is what it was. While anything decodes,
  ≤ 1,024 (`--interleaved-prefill-rows`): about 0.4 s a pass, at 70 % of the rows per second, because every
  pass streams the experts anew `[ESTIMATE: 8,139 rows in 2.276 s, M2_NOTES.md §1; up to 113 ms per pass
  for the experts, CUDA_KERNELS.md K07]`.
- **Whose pass** (*added*). By turns the request admitted first and the one with the fewest rows left.
  Strict arrival order would make a short question wait for the whole of a long document ahead of it;
  plain round robin would give every prompt of a burst its first token at the end of the burst.
- **Short prompts share a tick** (*added*). Decode steps are not batched yet, so every further tick costs
  a step of every stream. At one pass a tick, the last of eight requests with a cached prompt and one row
  to read would get its first token after about 0.75 s `[ESTIMATE]`; with a pass for everyone in every tick
  it took 0.34 s `[MEASURED: p95 at c8, M2_NOTES.md §10]`. So while anything decodes, other prompts that
  end with one pass get it in the same tick, the shortest first, as long as the passes are together worth
  at most `--interleaved-prefill-rows` rows. Each counts 192 rows on top of its own, about 75 ms, for what
  a pass costs whatever its length: 40 ms with one row (M2_NOTES.md §10), up to 113 ms for the experts
  once it needs them all. That makes five one-row prompts a tick, and about 0.43 s for the last of the
  eight `[ESTIMATE: the costs of M2_NOTES.md §10]`. No prompt is cut to fill what is left, so two long ones
  never share a tick.
- **The batch step.** The decoding slots of a tick form one batch step of size B. Its slots, graph
  batch and K are described by `SpkBatchView` (`batch_size`, `graph_batch`, `k_drafts`,
  `slot_ids[16]`, the per-slot step control blocks and the slot table); every launcher that takes a
  `SpkStepCtl*` reaches it through `ctl->batch`, and `ctl->batch == NULL` is the B = 1 fast path. No
  kernel or FFI entry point assumes slot 0 or B = 1: the step control block carries its `slot_id`, and
  `slot_of_row[]` the slot of each row.
- **Per-batch-size CUDA graphs** for **B = 1, 2, 4, 8**: a batch runs on the smallest captured B that
  holds it (padding entries are skipped by the kernels); B = 9 … 16 runs as one B = 8 launch plus one
  for the remainder. Graph addresses (control blocks, batch view, slot table, scratch) are
  engine-lifetime constants, so changing the batch composition rewrites data, never a graph.
- **MTP concurrency policy.** K = `--mtp-k` (2) while **B ≤ 2**; **K = 0 for B > 2**
  (`SPK_MTP_MAX_BATCH = 2`). The policy is evaluated per batch step and recorded per step and per
  request (`k_effective_max`), and the telemetry mode tag keeps speculative and K = 0 numbers apart
  ([ADR-007](ADR-007-telemetry.md)).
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

What M0 implements on the CPU reference backend: the slot table with exclusive leases and per-slot
rings, prefix forking, admission up to `min(max_concurrency, slots)`, the interleaved tick, the batch
plan and MTP policy, the ABI (`SpkBatchView`, `SpkStagingView`, `slot_id`, `batch`), and per-step
telemetry. The reference backend executes a batch step as one B = 1 program per slot behind the same
control addresses; the batched kernels and per-batch-size graphs are M1–M2 work (ROADMAP.md).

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

# ADR-003: Strictly one active request in version 1, with a FIFO queue

**Status:** accepted (2026-12-20)

Version 1 generates for exactly one request at a time (c1). Other accepted requests wait in a bounded
first-in-first-out queue; there is no batching, scheduler, pre-emption, priority or time slicing. State
is laid out so that a second concurrent request (c2) can be added later without changing existing
structures.

## Context

sparkplug serves a single user. The baseline is built for 16 concurrent sequences: it captures 65 CUDA
graphs for different batch shapes, pages a 12 GiB KV pool in 1,344-token blocks, and runs a scheduler and
a batch-aware sampler on every step `[STUDY §4.2, §4.4]`. At c1 that machinery is pure cost: 5.83 ms of
a 23.06 ms step is not memory traffic `[STUDY §1.7]`. Its throughput at higher concurrency (180.69 tok/s
at c4, 237.96 at c8 `[STUDY §1.5]`) is real, and is knowingly given up.

## Considered options

| Option | Why not |
|---|---|
| Continuous batching from the start | Requires a scheduler, shape-polymorphic graphs or many captured shapes, paged state and per-row sampling parameters: the baseline's overheads, rebuilt. |
| c2 from the start | Doubles the graph shapes and the state ring, and makes every latency number depend on whether a second request is present, while the stated user is one person. |
| Reject concurrent requests outright | Breaks ordinary clients that open a second connection (a title generator, a retry). A queue costs a bounded channel. |
| **c1 with a FIFO queue, c2-ready state** | Chosen. |

## Decision details

- The queue is the bounded command channel into the single engine thread (default capacity 8). A full
  queue returns HTTP 429 with `Retry-After`. A client that disconnects while queued is removed.
- The decode window is the rows of one sequence: `1 + K ≤ 3`. One fused step graph covers the default
  shape; no shape polymorphism.
- What keeps c2 open: slots are self-contained and position-indexed; kernels address state through an
  active-slot record rather than baked pointers; the step control block reserves `slot_of_row[8]`; decode
  kernels are written for up to 8 rows (one `n8` tensor-core operand); sampling parameters are per
  control block.
- What c2 would add: a second state ring and active-slot record, step graphs for `2 × (1 + K)` rows, and
  an admission rule. Nothing existing would change shape.

## Consequences

- Throughput under concurrent load is far below the baseline's: two simultaneous clients each see half
  the machine in turn, not a batch.
- Every performance number is a c1 number, which makes gates unambiguous.
- No fairness or starvation questions exist beyond arrival order.
- The engine thread owns all GPU objects; there are no locks around the model.
- Agents that issue parallel sub-requests will queue; this is documented in the API contract.

# ADR-005: Two execution milestones — exact decode first (M1), then MTP and the step graph (M2)

**Status:** accepted (2026-12-20)

Version 1 ships MTP drafting (K ∈ {0, 1, 2}, default 2) and a full-step CUDA Graph, but builds them in
two milestones. **M1** is exact decode: K = 0, the full INT4-g32 head, eager kernel launches, with kernel
parity against the reference backend and model parity against the baseline. **M2** adds the drafter,
verification, the Q2 screen and the fused step graph, and must prove that speculation changes speed
only. The same emission code produces both.

## Context

Most of the speed comes from M2's features: at c1 the baseline emits 2.143 tokens per step with K = 2
`[STUDY §1.7]`, and a single graph is how the 5.83 ms step residual is attacked. The same features hide
defects. A wrong kernel under MTP shows up as a lower acceptance rate, not as an error. A captured graph
exposes no intermediate buffer. The Q2 screen makes logits approximate by design. Debugging numerics
through all three at once would mean explaining a tokens-per-second number with three confounded causes.

## Considered options

| Option | Why not |
|---|---|
| Build everything, then validate end to end | Any mismatch could be a kernel, the drafter, verification, the screen or capture; no way to bisect. |
| Graph first, MTP later | The graph is the part that removes observability; doing it first maximises the time spent blind. |
| MTP first in eager mode, graph later | Viable, but the drafter's value cannot be judged before the trunk is known to be right, and its acceptance rate is the natural symptom of trunk errors. |
| Ship version 1 without MTP | Projected 66 tok/s `[ESTIMATE, SPEC.md §4.7]`, below the baseline's 92.94. |
| **Exact and observable first, then fast** | Chosen. |

## Decision details

- **One emission path.** An architecture emits kernel calls into a backend. M1 consumes them eagerly; M2
  captures the identical emission between `begin_graph` and `end_graph`. Kernels obey capture rules from
  the start (fixed shapes and pointers, all per-step variation in the step control block), so M2 adds no
  second implementation of the model.
- **Verification by equality.** A row's token is sampled from the trunk's distribution; the draft fed to
  the next row is accepted iff it equals that token. This emits exactly the trunk's distribution for
  greedy and for sampled decoding, with greedy drafts.
- **Rollback is two integers.** KV arenas are position-indexed, so rejected rows are stale data beyond
  `context_len`; GDP state for every row of the window is in a four-entry ring, so committing is choosing
  an entry. (Windows of up to K = 7 came later, over a ring of K + 2 entries: `--mtp-k`, 3a718e6.)
- **Position-keyed randomness** makes the emitted token at a position independent of K and of the
  acceptance pattern.
- **Exactness gate G-X1** closes M2: at temperature 0 with the full head, K = 2 and K = 0 emit identical
  tokens.
- **Two sampler sites.** Requests the in-graph sampler supports run as one fused graph. Requests needing
  logprobs, logit bias or penalties run as two graphs with the host sampler between them.
- **Graph shapes.** Only the default shape (K = 2, screen, fused) is captured at start-up; others on
  first use. As built, the default one is captured on first use too ([ARCHITECTURE.md](../ARCHITECTURE.md) §9.3).

## Consequences

- M1 produces a slower engine than the baseline on purpose; its throughput gate (60 tok/s exact decode)
  checks bandwidth efficiency, not competitiveness.
- The headline gate (110 tok/s) is decided only at the end of M2. The roofline analysis says it has a
  thin margin; levers L1–L4 are scheduled inside M2 for that reason.
- Eager mode remains in the product as the debugging and fallback path (as built `--precapture none`, and
  `--backend shadow`, which compares every launch with the reference; there is no `--allow-eager` and no buffer dump).
- Kernel rules are stricter than M1 alone needs (no host-side data-dependent branching), which costs some
  convenience early and avoids a rewrite later.
- Three things are measured for the first time in M2 and may force changes: per-launch cost inside a
  graph, capture time for a 526-node graph, and the acceptance rate sparkplug's own drafter achieves.

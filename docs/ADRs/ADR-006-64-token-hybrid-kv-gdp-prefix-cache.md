# ADR-006: Prefix cache for a hybrid model — position-indexed KV arenas plus sparse GDP checkpoints on a 64-token grid

**Status:** accepted (2026-12-20), amended (2026-12-22: one checkpoint per request off the grid, at its prompt's last token)

Each slot keeps contiguous, position-indexed KV rows and indexer keys for every position, and GDP
checkpoints only at selected multiples of 64 tokens: the two most recent (tail), the ends of recent
prompts and responses (turn), and a coarse regular set (anchor), all under one byte budget. A request
that shares a token prefix with a slot resumes at the latest checkpoint not beyond the shared prefix and
recomputes at most 63 tokens plus what is new. Configurable context up to 524,288 tokens, default
131,072. Mechanics: [ARCHITECTURE.md](../ARCHITECTURE.md) §8.

## Context

The model mixes two kinds of state with opposite properties:

| | Size | Valid for |
|---|---:|---|
| KV rows and indexer keys (8 DSA mixers + the MTP block) | 5,940 B per token `[TOOL]` | any continuation of the prefix (positional) |
| GDP state (32 mixers: recurrent matrices + conv windows) | 28,409,856 B per copy `[TOOL]` | exactly one position (cumulative) |

A prefix can be resumed only where a copy of the GDP state exists. The baseline stores hybrid state in
blocks sized so that an attention page is at least as large as a GDP state page, which forces 1,344-token
blocks; prefix hits land on whole blocks, and a warm request recomputes `prompt length mod 1,344` tokens
— 672 on average, 257 for the bench prompt, about 3% of a c1 bench pass `[STUDY §4.3]`. The baseline's
GDP prefill already emits checkpoints on a 64-token grid; the finer mechanisms that would use them are
switched off `[STUDY §4.3]`. For a single user in multi-turn or agentic use, almost every request extends
a previous one.

## Considered options

| Option | Why not |
|---|---|
| No prefix cache | Every turn would prefill its whole history: 8,139 tokens cost 2.485 s in the baseline `[STUDY §1.4]`. |
| Block-paged hybrid state as in the baseline | 672 tokens recomputed per turn on average; block tables and paging exist to share a pool among many sequences, which a single user does not need. |
| A GDP checkpoint at every grid position | 443,904 B per token `[ESTIMATE: 28,409,856 ÷ 64]`, 75 times the KV rows; 58.2 GB for one 131,072-token context `[ESTIMATE: 2,048 × 28,409,856 B]`. |
| A finer grid (every token, or 16) | Multiplies checkpoint production during prefill. It would save at most 63 tokens of recompute; what those cost is a prefill pass, not 63 ÷ 3,500 s — see the amendment. |
| Recompute only the GDP mixers from the last anchor, reusing KV rows | Not possible: each block's input depends on all blocks before it, so GDP state cannot be rebuilt without the full forward pass. |
| **Positional KV for everything, GDP checkpoints sparse on a 64-token grid** | Chosen. |

## Decision details

- **Arenas, not pages.** Position `p` of KV layer `l` lives at a fixed offset; rollback and truncation
  are a length. A 131,072-token slot is 778,567,680 B; a 524,288-token slot 3,114,270,720 B `[TOOL]`.
- **Retention.** Tail: 2 per slot, never evicted while the slot lives. Turn: last 8 turns per slot.
  Anchor: every 4,096 tokens. One budget (default 4 GiB, 151 checkpoints `[ESTIMATE: 2³² ÷ 28,409,856]`);
  eviction takes turn checkpoints of the least recently used slot first.
- **Production.** In prefill the GDP scan writes exactly the grid positions the pool asks for. In decode,
  the state ring already holds the state after each row of the window, so a checkpoint at a crossed grid
  position is one copy of a ring entry (28.4 MB once per 64 tokens).
- **Restore.** Longest common token prefix `H` over all slots; restore point = largest checkpoint position
  `≤ min(H, prompt length − 1)`; reuse the slot in place if the shared prefix is at least half of it,
  otherwise fork (copy the shared prefix into a fresh slot) so conversations sharing only a system prompt
  do not evict each other.
- **Correctness rests on one invariant**: a checkpoint at `P` equals the GDP state after exactly tokens
  `[0, P)`. It holds because sparkplug's GDP prefill performs the same operations as its decode
  ([CUDA_KERNELS.md](../CUDA_KERNELS.md) K10), so a checkpoint is valid whichever path produced it.
- **Generality.** An architecture without recurrent state reports a grid of 1 and no checkpoint bytes;
  the same code is then plain KV-prefix reuse.

## Consequences

- Warm requests recompute `prompt length mod 64` tokens plus new tokens: 1 token for the 5,633-token
  bench prompt instead of the baseline's 257.
- Memory is spent on checkpoints deliberately: 0.91 GB of anchors for a full 131,072-token conversation
  `[ESTIMATE: 32 × 28,409,856 B]`.
- A rewind to an arbitrary earlier point costs up to `anchor_interval − 1` tokens of recompute once turn
  checkpoints have been evicted (4,095 tokens ≈ 1.2 s at 3,500 tok/s `[ESTIMATE]`).
- The decode gate does not depend on the cache, but the bench metric includes warm TTFT, so the cache is
  worth about 1% of the headline number `[ESTIMATE: 111.0 → 110.0 tok/s for a 20 ms warm TTFT]`
  ([SPEC.md](../SPEC.md) §4.4).
- The design fixes the grid at 64 in the artifact's architecture geometry; changing it is an
  architecture-adapter change, not an engine change.
- Slots are independent, which is what makes multi-slot batching possible: a prompt sharing a prefix with
  a busy slot forks that prefix into a free slot, so the 64-token cache is shared across slots without
  aliasing ([ADR-003](ADR-003-strict-c1-v1-fifo.md), revised).
- **Measured (Spark A Track 1, GO):** 64-token sub-block reuse cut repeat TTFT by 36 % (369 → 234 ms).
  Telemetry ([ADR-007](ADR-007-telemetry.md)) tracks the exact cached tokens, the hit rate and TTFT per
  cache outcome (`miss`, `repeat`, `continuation`) so the result is re-checked on every run.

## Amendment (2026-12-22): a checkpoint at the prompt's last token

The table above priced the recompute of a repeat at `63 ÷ 3,500 tok/s`, 18 ms. That was wrong: a prefill
pass costs its launches and one trip through all weights whatever its length, so the 33 rows between the
grid and the end of the c1 bench prompt (4,961 tokens) took 73 ms of TTFT `[MEASURED, M2_NOTES.md §9]`.

So prefill now ends *before* the prompt's last token. That token is the input of the request's first
decode step, a window of one row like any other, whose sample is the first token; and the state at `L − 1`,
which prefill leaves in the ring, is stored as a turn checkpoint off the grid. A repeat of the prompt
resumes at `L − 1` and starts with that step: no prefill pass, 17 ms of TTFT `[MEASURED]`. Three things
follow:

- A repeat is bit for bit its cold run: both compute the last prompt row with the decode kernels from the
  same state. Before, a repeat recomputed the tail in a pass of other rows than the cold run's.
- The first token is an ordinary step, so it can share a batch step with other requests' tokens (ADR-003).
- One checkpoint more per turn, under the same retention and budget. Everything else — the grid of 64 for
  tails and anchors, the restore rule, the fork — is unchanged: `StatePool` never needed positions to be on
  the grid, only the prefill scan does.

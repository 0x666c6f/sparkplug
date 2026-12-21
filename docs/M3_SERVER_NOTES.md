# M3 server and prefix-cache notes

Status of the HTTP, server and prefix-cache items of Milestone M3 ([ROADMAP.md](ROADMAP.md) §6, items 1–4
and 6; M2 item 12), built on branch `feat/m3-server-prefix`, and every place where the code had to decide
something the documents leave open or differ from their text. Each item names the code that carries it.

**Everything here was developed and tested on the reference backend, on CPU.** The GB10 was reserved for
the M1 benchmarks while this was written: no CUDA test and no GPU benchmark was run. What that leaves
owed is in §4.

## 1. Status

| Item | What | State | Tests |
|---|---|---|---|
| 4 | Prefix cache: retention (tail, turn, anchor), longest-common-prefix match on the 64-token grid, fork or in place, eviction under the budget, shared across slots | done on the reference backend | E-9, E-10 (`sparkplug-models/tests/prefix_cache.rs`), policy unit tests (`sparkplug-core::state`) |

## 2. What exists

### 2.1 Prefix cache (`sparkplug-core::state`)

`HostStatePool` now carries the whole policy of ARCHITECTURE.md §8. It is still the pool of both backends
(M0 deviation 14): the policy is shared code, the backend's allocator provides the memory.

- **Matching.** `acquire` takes the longest common prefix `H` of the prompt and each slot's history. A
  slot's restore point is its largest checkpoint `≤ min(H, prompt.len − 1)`. The slot with the largest
  restore point wins; ties go to an idle slot, then the longer shared prefix, then the least recently
  used slot.
- **Fork or in place.** A slot another request holds is always forked. An idle slot is reused in place
  when the prompt continues its conversation (§3, decision 2) or when the slot is the one a cold start
  would evict anyway (decision 3); otherwise its prefix is forked into the least recently used idle slot.
  A fork copies KV rows and indexer keys `[0, R)`, puts the checkpoint at `R` into the new slot's ring
  entry 0 **and stores it as the new slot's own checkpoint** (decision 4).
- **Retention.** One record can be kept for several reasons (tail, turn, anchor); it is freed when none
  is left. Two tails per slot; turn checkpoints of the last `turn_keep` storing requests of a slot;
  an anchor at every multiple of `anchor_interval`.
- **Eviction.** A new checkpoint takes a free record; else, slot by slot from the least recently used
  (the requesting slot last): turn checkpoints oldest first, then anchors, finest spacing first (an anchor
  at an odd multiple of the interval goes before one at a multiple of 2, 4, 8 … intervals). A tail then
  replaces its own slot's older tail, and as the last resort evicts the least recently used *idle* slot
  whole. Anything else is dropped and counted (`PoolStats::checkpoints_dropped`).
- **Prefill.** `StatePool::prefill_pass_rows` (new, with a default) lets the pool end a pass early, so
  that a pass never crosses more checkpoints it must keep than there are staging records
  (`MAX_PASS_CHECKPOINTS` = 4). The engine plans its passes with it (`engine::prefill::passes_with`).
  With the defaults (8,192-row passes, anchors every 4,096) no pass is ever cut.
- **Policies.** `use_only` restores and stores nothing; `bypass` starts cold, stores nothing, and leaves
  its slot first in line for reuse.
- **No recurrent state.** With `recurrent_bytes == 0` there is no grid: a prefix resumes at any position
  with the same matching rules (SPEC user story 69). Only a pool-level test covers this — no architecture
  without recurrent state exists to run at seam S1.

New knobs: `HostStatePool::with_policy(anchor_interval, fork_threshold)` (defaults 4,096 and 0.5).
`PoolConfig` is unchanged, so no caller had to change.

New counters in `PoolStats`: `tail_checkpoints`, `turn_checkpoints`, `anchor_checkpoints`,
`checkpoints_evicted`, `slots_evicted`, `in_place`, `cold` (next to `forks`, `checkpoints_dropped`).

**Tests.** E-9 and E-10 run the real engine on the tiny fixture and the reference backend. Every request
of every scenario is compared, token for token, with a second rig that only ever runs cold (E-10), and
has its prefill rows counted at the kernel seam: exactly `prompt.len − cached_tokens`. Every checkpoint
left at the end of a scenario is compared byte for byte with the state a cold prefill of its history
leaves (I7). The scenarios: a growing conversation (G-K1: every turn resumes at `floor64` of what the
previous turn left), restore-point edge cases, shared system prompts over three slots with fork, in-place
continuation, regeneration and LRU reuse, `fork_threshold`, retention of each kind and what each kind
restores, a long prefill with anchors every 64 tokens, eviction under a six-record budget, three
requests running at once from one cached prefix, interruption at seven points relative to the grid
(greedy and seeded sampling), and the three cache policies. The pool's own unit tests drive it with
fingerprint states through the same protocol and pin the exact eviction order.

## 3. Deviations and decisions

1. **The slot with the largest restore point, not the largest `H`.** ARCHITECTURE.md §8.3 step 2 chooses
   the slot with the longest common prefix. A slot can share more and still offer less (its checkpoints
   inside the shared part were evicted), so the pool ranks by the restore point, which is what the
   request pays for. With intact checkpoints the two rules pick the same slot. (`state::Match::rank`.)

2. **In place only if the prompt contains the conversation's first prompt.** The architecture's rule is
   `H ≥ fork_threshold × slot.len`. Alone, it rewinds a conversation whenever a *different* conversation
   shares a system prompt longer than half of it — two short conversations behind one large system prompt
   would rewind each other on every turn, which is what SPEC user story 35 asks not to happen. Each slot
   therefore remembers the length of the prompt its conversation started with; a prompt that does not
   share at least that much is another conversation and is forked, whatever the ratio. The threshold
   still applies on top (a regeneration of an early turn of a long conversation forks). Tests:
   `conversations_that_share_a_long_system_prompt_do_not_rewind_each_other`,
   `e9_shared_prefixes_fork_and_conversations_continue_in_place`.

3. **The least recently used idle slot is reused in place, never forked out of.** When the best slot is
   also the slot a cold start would take, forking would evict a *newer* conversation to preserve an older
   one, and pay a copy for it. The pool rewinds the slot instead.

4. **A fork owns a checkpoint at its restore point.** M0's fork only filled the ring. A forked request
   that ended before the next grid position then left a slot with no checkpoint at
   `floor64(context_len)` (I4) and could not be resumed. Cost: one more checkpoint copy per fork.

5. **Branch checkpoints.** When a prompt leaves the closest cached history at a point where no checkpoint
   exists (the usual case for the second conversation behind a system prompt: the first one kept nothing
   inside it), prefill keeps one more checkpoint at `floor64` of that point, as a turn checkpoint of the
   request. The second conversation still starts cold; from the third on the system prompt is cached.
   Not in ARCHITECTURE.md §8.2's table. Cost: at most one extra record per request, under the same
   retention and eviction as any turn checkpoint.

6. **Turn checkpoints of a prompt that ends on the grid.** A repeat of a prompt of length `L` can resume
   no higher than `L − 1`. When `L` is a multiple of 64 the pool therefore also keeps `L − 64` as a turn
   checkpoint, and such a repeat recomputes 64 tokens. G-K1's bound (≤ 63 + tokens added) is stated for a
   conversation that grows, where at least one token is added; it holds there.

7. **A regeneration is a turn.** `turn_keep` counts storing requests on a slot. Regenerating the last
   turn eight times expires the first turn's checkpoint.

8. **Eviction details the text leaves open.** "Anchors, coarsest spacing last" is implemented as: by the
   number of times the anchor's position divides by two intervals, lowest first; among equals, the lowest
   position first. A checkpoint that is both a turn checkpoint and an anchor is evicted as an anchor.
   An anchor never evicts another checkpoint of its own slot. A leased slot's tails are never evicted;
   its turn checkpoints and anchors can be.

9. **`bypass` leaves its slot first in line.** Its history stays (I4) but has no checkpoint, so nothing
   can resume from it; `last_used` is reset so the next cold start takes that slot rather than a useful
   one.

## 4. What is owed

- **E-10 on the GPU** (SPEC: "no (and yes, repeated on GPU)", gate G-K1). The pool is the same code on
  both backends, but the CUDA path was not run here: the device suite
  (`cargo test --release -p sparkplug-cuda --features cuda`, M1_NOTES.md §2) has to be re-run on this
  branch, and the E-10 scenarios repeated on the device.
- **Warm TTFT on the device** (ROADMAP item 4 quotes Spark A Track 1: repeat TTFT 369 → 234 ms). Not
  measured: no GPU benchmark was run.

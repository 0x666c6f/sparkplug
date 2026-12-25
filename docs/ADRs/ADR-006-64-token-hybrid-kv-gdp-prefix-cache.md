# ADR-006: Prefix cache for a hybrid model — position-indexed KV arenas plus sparse GDP checkpoints on a 64-token grid

**Status:** accepted (2026-12-20), amended (2026-12-22: one checkpoint per request off the grid, at its
prompt's last token), amended (2026-12-22: one prefix tree over all slots, a RAM tier for what they lose,
and only whole states are copied out), amended (2026-12-22: the budget takes branch checkpoints after the
anchors, and last the deepest checkpoint before the end of a slot's last prompt)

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
  (2026-12-23: [ADR-017](ADR-017-shared-paged-kv-pool.md) proposes one pool of pages that all slots share and would
  supersede this sentence. It is proposed, and nothing of it runs in the engine: #122 brought its allocator and
  K11 and K12 for the CPU that read through a page table, beside today's path. This sentence stands until the
  gates of that ADR are met. Its first stage has met its own since: the device kernels read through a table
  that only tests give, and the engine has arenas as before. Since its second stage `serve --kv-pool` has the pool in
  place of the arenas. It is off by default, so this sentence says what the engine does unless it is told otherwise.)
- **Retention.** Tail: 2 per slot, never evicted while the slot lives. Turn: last 8 turns per slot.
  Anchor: every 4,096 tokens. One budget (default 4 GiB, 151 checkpoints `[ESTIMATE: 2³² ÷ 28,409,856]`);
  eviction begins with the least recently used slot, and there with turn checkpoints, then anchors, the finest
  spacing first. The turn checkpoints where prompts have parted from a cached history (branch) go after those, and
  the deepest checkpoint before the end of the slot's last prompt goes last. Both are what the next prompt with the
  same beginning resumes from: without them it falls back to a coarse anchor. (2026-12-24: a request can ask to keep
  its state longer than that of others. That changes this order within bounds, [ARCHITECTURE.md](../ARCHITECTURE.md) §8.2.
  2026-12-25: no slot gives up the last one, or one after it, while another slot has an older one to spare. Slot by slot,
  the least recently used conversation lost its place before the next one lost its first anchor. With more conversations
  than slots, in a shared pool of pages, that was most of what agents had to read again.)
- **Production.** In prefill the GDP scan writes exactly the grid positions the pool asks for. In decode,
  the state ring already holds the state after each row of the window, so a checkpoint at a crossed grid
  position is one copy of a ring entry (28.4 MB once per 64 tokens).
- **Restore.** Longest common token prefix `H` over all slots; restore point = largest checkpoint position
  `≤ min(H, prompt length − 1)`; reuse the slot in place if the shared prefix is at least half of it,
  otherwise fork (copy the shared prefix into a fresh slot) so conversations sharing only a system prompt
  do not evict each other. (2026-12-23: the slot with the deepest restore point wins. It is reused in place only
  if the prompt also contains the first prompt of its conversation, or if a cold start would evict it anyway. The
  engine adds two rules, in `engine/prefix.rs`. A request that drafts does not resume at the very position where a
  slot's conversation parts from its prompt, but at the checkpoint before: the drafter's KV row there was made with
  the other's next token. And a request whose prompt shares at least 192 tokens with one that is still being read,
  beyond what is cached, waits for that prefix instead of computing it. [ARCHITECTURE.md](../ARCHITECTURE.md) §7.3
  and §8.3 have the whole of it.)
- **Correctness rests on one invariant**: a checkpoint at `P` equals the GDP state after exactly tokens
  `[0, P)`. It holds because sparkplug's GDP prefill performs the same operations as its decode
  ([CUDA_KERNELS.md](../CUDA_KERNELS.md) K10), so a checkpoint is valid whichever path produced it.
- **Generality.** An architecture without recurrent state reports no checkpoint bytes (`recurrent_bytes` = 0)
  and resumes at any position; the same code is then plain KV-prefix reuse.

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

Measured on the GB10 with the 95B model (2026-12-23), one request at a time `[MEASURED]`:

- A follow-up of a conversation of 8,000 or of 32,000 tokens has its first token after 66 to 72 ms, of which
  the queue and the restore are 0.2 ms, one prefill pass of 27 to 31 rows 50 to 54 ms and the first step 16
  to 17 ms. Its cold run takes 2.0 s and 8.5 to 8.7 s. Beside a stream that decodes it is 83 to 93 ms, and that
  stream has one step period of 68 to 71 ms instead of 18.
- A pass of 8 to 84 rows takes 36.4 ms and 0.50 ms for each row (11 passes, none further than 2.3 ms from
  that line). So the pass is the cost of a warm request, and the cache around it is not: the copies of GDP
  states that a request enqueues, 28.4 MB each, add 0.3 to 0.5 ms to the step that follows one.
- A client that sends the reasoning back, or whose model wrote none, shares the whole answer with the slot.
  Its follow-up resumes on the grid below the end of the answer, because the turn checkpoint of a response
  is `floor64` of its end: 61 and 25 rows were read again in two such turns, 30 and 12 ms of first-token
  times of 107 and 86 ms `[ESTIMATE: rows × 0.50 ms]`. A checkpoint at the end of the response, as there is
  one at the end of the prompt, would save them. It is not built. The rows it keeps were made by decode
  steps, where today's follow-up makes them again in a prefill pass, and on the device the two are not known
  to agree in every bit.

## Amendment (2026-12-22): one prefix tree over all slots, and a RAM tier for what they lose

A prefix lived only in the slot that had computed it, and a slot holds one conversation, however short. So
eight slots remember eight conversations: the ninth evicts one, and its next turn is a cold prefill. Going
back to an earlier message has a price too, because the slot is cut there and the branch it had is gone. Two
things change. One **prefix tree** finds what is cached, whoever has it. And with `--ram-tier SIZE` what a
slot loses stays in RAM, in a **RAM tier** with a byte budget. A restart is the business of
[ADR-008](ADR-008-ssd-prefix-cache.md).

| Option | Why not |
|---|---|
| More slots | A slot is made for the largest context: 778.6 MB of KV rows at 131,072 tokens `[TOOL]`, for a conversation that has perhaps 3,000. 1 GiB buys one more conversation that way, and 180,608 tokens of them in the tier. |
| KV rows in pages that slots share | Every kernel reads KV rows by position from one contiguous arena, which is what this ADR chose and what keeps the step at one address computation. Sharing would put a page table into the step to save copies outside it. |
| Let a slot read a prefix out of another slot | Two owners of rows of which one is still writing. A copy is what isolates requests (ADR-003). |
| Save on every eviction, also those of the checkpoint budget and of rolling tails | They take place while a request runs. A step has 0.17 ms of slack `[SPEC.md §4.3]`, a GDP checkpoint is 28.4 MB. |
| Evict the least recently used | It keeps what is newest, also where that is cheap to compute again: at 4 GiB it recomputes 1.6 to 4.1 times as much as what was chosen (table below). |
| **One tree as the index, one arena of frames behind it, saved to and restored from in `acquire` only** | Chosen. |

### Decision

- **The tree.** A node is a strip of 64 tokens, and stands for the prefix that ends with it. It says how
  many slots have it and which frame of the tier holds its KV rows. One walk along the prompt gives the
  shared prefix with every slot and with the tier. A conversation's last strip may be shorter, where a
  prompt ended (the amendment above); nothing hangs below such a node. The tree is an index and owns no
  bytes.
- **The tier.** Its memory is taken at start-up and cut into frames of one strip: 380,160 B of KV rows and
  indexer keys, and 256 B of token ids that count towards the budget. 1 GiB is 2,822 frames, 180,608 tokens.
  A GDP checkpoint takes 75 frames, wherever they are free, so one budget serves both and nothing is set
  aside. A strip that several conversations share is held once. With a strip the tier holds every strip
  before it, and every path ends at a restore point: whatever is in it can be resumed from it alone.
- **What it takes.** When a slot is reused, cut back or forked into, the restore points it loses: the
  deepest, where the next turn would have gone on, and then its turn checkpoints and anchors from the
  shallowest up. A tail that is not the deepest is not worth 28.4 MB. What the tier has already is not
  copied again.
- **When it serves.** Where its deepest restore point lies beyond that of every slot. The prefix is copied
  into the slot whose conversation the prompt goes on from, from where the two part, or else into the least
  recently used idle slot. The tier keeps its copy.
- **Whole states only.** A state may be copied out of a slot (into a checkpoint, another slot, the tier, the
  SSD) only if it is stored in full: KV rows of committed positions, and a GDP state from the ring entry of
  a grid position or from the one that a prefill or a restore ended with. After a draft row a kernel may
  leave no more than the factors of its update in the ring (`SPK_GDP_FACTOR_COMMIT`), which is a state to
  the next step and to nobody else. The pool checks this itself in `store_checkpoint` and
  `absorb_checkpoints`, stores nothing else, and counts what it refuses (`checkpoints_refused`); every copy
  starts from what these two let in.
- **A branch point is a turn checkpoint also when a prompt resumes from it.** It was one only when prefill
  had to compute it. Several conversations with one system prompt could then leave a tier that knew all of
  them and had no restore point in what they share, so that the next one started cold.
- **Idle work.** `StatePool::maintain` is one bounded unit of work for an engine with nothing to do. The
  tier needs none; ADR-008 saves its slots there.

### What goes first

*GreedyDual-Size* (Cao and Irani, 1997). A restore point is worth the tokens that a request would compute
again without it, per frame that its loss would free: the tokens since the restore point before it, over its
GDP state and the strips only it needs. On top comes the worth of what was last given up at the time of its
last use, so that whatever nobody asks for is overtaken in the end. A newcomer that is worth less than
everything there is refused, and nothing goes for it.

Requests go on from the end of a conversation far more often than they go back into it. So a restore point
with exactly one way on, to another restore point, counts for **1/8** of its tokens. At full weight (1 in the
table) the tier fills up with old turns. Simulated chat traffic through the real pool: 8 slots, 4 GiB of
checkpoints, three histories of 4,000 requests one after the other; prompt tokens computed again per
request, beyond those that are new
`[MEASURED: cargo run --release -p sparkplug-ssd-cache --example ram_tier_bench, 2026-12-22]`:

| Traffic | Without a tier | Budget | LRU | 1 | 1/4 | **1/8** | 1/16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 24 conversations | 2,199 | 1 GiB | 1,638 | 1,309 | 1,170 | **1,116** | 1,100 |
| | | 4 GiB | 910 | 372 | 218 | **220** | 250 |
| | | 16 GiB | 181 | 63 | 61 | **72** | 88 |
| 60 conversations | 3,789 | 1 GiB | 3,119 | 2,755 | 2,594 | **2,546** | 2,505 |
| | | 4 GiB | 2,010 | 1,302 | 894 | **841** | 808 |
| | | 16 GiB | 646 | 171 | 115 | **128** | 158 |
| 25 % edits, 15 % repeats | 1,543 | 1 GiB | 1,171 | 862 | 846 | **875** | 914 |
| | | 4 GiB | 664 | 309 | 316 | **363** | 396 |
| | | 16 GiB | 218 | 107 | 134 | **157** | 186 |
| Agents with long tool outputs | 7,745 | 1 GiB | 6,784 | 6,547 | 6,254 | **6,201** | 6,180 |
| | | 4 GiB | 4,674 | 3,981 | 3,229 | **2,974** | 2,865 |
| | | 16 GiB | 1,492 | 655 | 243 | **255** | 331 |

Anything from 1/16 to 1/4 does about as well. The traffic is made up: no log of real use exists yet, and the
order of the columns is what to take from the table, not the figures. The bench prints the pool as it is,
without a tier and with one; its header says what to change for the other columns.

### What it costs

- **Nothing on the step path and in a prefill pass.** All of it is in `acquire`, and without `--ram-tier`
  only the tree is left.
- **On the CPU**, `acquire` with 4 GiB takes 0.35–2.4 ms at p99, and with 16 GiB 1.3–6.8 ms, in the traffic
  where it takes longest: five runs, and what else ran on the machine makes the difference. The longest
  single call says more about the scheduler, with up to 25 ms, and 16 ms without a tier
  `[MEASURED: the same bench]`.
- **On the device**, copies. In the traffic that has the most of them, and with budgets from 1 to 16 GiB, an
  `acquire` copies 128–154 MiB in 145–355 calls at the median, and 0.9–1.25 GiB or 1,056–4,092 calls at p99;
  without a tier it is one call with 27 MiB, and 100 MiB or 20 calls `[MEASURED: the same bench]`.
  **Nobody has timed them on a GPU.** At 4 µs a call, launching those of the p99 takes 4–16 ms `[ESTIMATE]`,
  besides moving the bytes. What they replace is prefill: with 60 conversations and 4 GiB 2,948 tokens a
  request, 0.8 s `[ESTIMATE: (3,789 − 841) ÷ 3,500 tok/s]`.
- **At start-up**, `cudaMalloc` of the budget: 1.0–1.1 s for 31.8 GB, so about 35 ms per GiB
  `[ESTIMATE: M1_NOTES.md]`. The `state` stage has 0.20 s and uses 0.07.

So the tier is **off by default** until the GPU lane has measured the copies and a cold start with it. The
size to begin with is then 4 GiB: it saves nine tenths of the recompute of 24 conversations.

### How it is held to account

- **An oracle** (`state/oracle.rs`). Random conversations with branches, edits, repeats, cancelled and
  faulted requests run through the pool, several at a time, with budgets from "never full" to "not even one
  conversation". KV rows and GDP states are a hash of the tokens before them, and the memory around them
  holds what an engine leaves there: rejected drafts, factors, rubbish. After every `acquire`, the restore
  point has to be the longest prefix that *any* slot or the tier can resume, found by comparing the prompt
  with everything there is, and every byte the request starts from has to be the one a cold run computes. So
  does every other byte that is held. A run of the tests takes 300 histories, `SPARKPLUG_TREE_HISTORIES` as
  many as wanted.
- **The policy** against a naive version of it that recomputes every worth from scratch, down to the last bit.
- **Through the engine** (`crates/sparkplug-models/tests/prefix_tree.rs`): what comes back from the tier is, byte for
  byte, the state of a run that never stopped.

### Consequences

- Only a request that drafts writes the drafter's KV rows. Every slot and every strip of the RAM tier knows
  whether it has them (`StatePool::drafted`). A request that drafts resumes no further than they go and
  computes the rest again, rows included; one at K = 0 resumes anywhere. A strip that the tier has without them
  is copied once more when a slot that has them loses it, into the same frame.
- The tier may give up what a slot still holds, because the slot hands it over again when it loses it. Two
  losses are not handed over: a slot whose request faulted, whose bytes nobody can trust, and the
  checkpoints that the budget evicts while a request runs.
- A request that faults may have lost something to the tier before, or somebody who had copied from it. The tier
  does not know which of its strips are whose, so it then gives up all it has (ARCHITECTURE.md §9.4).
- Memory: the budget, in full, from the start; the memory plan names it, in the log and as
  `sparkplug_memory_plan_bytes{part="ram_tier"}`. `HostStatePool::ram_tier_monitor`
  reads the counters from any thread, and `TierStats::render_prometheus` writes them to `/metrics` as
  `sparkplug_ram_tier_*`.
- Owed, on the GPU: the time of the copies in `acquire`, a cold start with 4 GiB, and TTFT when a
  conversation comes back.

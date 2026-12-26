# ADR-017: One pool of KV pages for all slots — pages of 256 positions, a page table per slot, prefixes shared and copied on write

**Status:** accepted. Stage 1 (2026-12-23, §13) and Stage 2 (2026-12-24, §14) are built: `serve --kv-pool POSITIONS`, off by
default. The native window of Stage 3 is available with the pool (§14.6). The tier changes and defaults remain open.
With the flag it supersedes two sentences: "Arenas, not pages" of
[ADR-006](ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md), and rule 2 of
[ARCHITECTURE.md](../ARCHITECTURE.md) §6. Both say what the engine does without it.

**When this was proposed, nothing of it ran in the engine.** What existed was the half that needs no GPU: the allocator
(`crates/sparkplug-core/src/state/paged.rs`) and K11 and K12 for the CPU that read through a page table
(`crates/sparkplug-core/src/reference/paged.rs`), with their tests. No kernel was changed, no step was timed, and
today's path is what it was. Tags as in [SPEC.md](../SPEC.md), plus:

| Tag | Meaning |
|---|---|
| `[ESTIMATE]` | computed from constants of the code, which the place names; or a projection, with its derivation |
| `[MEASURED-CPU]` | counted or read on the CPU of the machine this was written on, by a test of this change. It says nothing about a GPU |

*(Since Stage 1, 2026-12-23: K11 and K12 on the device read through a page table, and every gate of Stage 1 is
met; §13 has what was built and measured. The engine still gives every slot an arena and no table: a table
comes from tests only, and there is no pool in the engine.)* *(Since Stage 2, 2026-12-24: with `--kv-pool` the engine
has the pool in place of the arenas; §14.)*

The idea is not mine. Another engine for the same model, `nemochonk-engine` (Apache-2.0), keeps its KV rows in
pages of 256 positions that requests share, with a context of 524,288 by default and up to 1,048,576. I read
its code and its numbers. Nothing of it was copied: the allocator and the kernels here are written from this
repository's own, and `NOTICE` does not change.

**Decisions in one paragraph each.**

1. **One pool, and a slot is a page table.** The KV rows and indexer keys of 256 consecutive positions, in all
   nine KV layers, are one physical page of 1,520,640 B. A slot names its pages in a table of `u32`. Memory
   then follows the tokens that are held, not slots × the longest context: 4,194,304 positions for all slots
   together cost 23.20 GiB, which is what eight slots of 524,288 cost today, and a context of 1,048,576 fits
   beside seven other conversations (§2).
2. **Pages of 256 positions, not 64.** K11's scan already works on spans of 256 positions, so a page is a span
   and the scan needs one more load for the 264 it has. With 64 a span would be four pieces, and the loop would
   change, not an address (§3).
3. **A prefix that two requests have is there once.** A page has a count of the tables that name it. A fork
   and a cached prefix name pages and copy nothing. A slot writes at its end and only into pages it alone
   names, so the only copy is of the page a shared prefix ends in: 1.52 MB at most, in the launch that admits
   the request (§5).
4. **A kernel learns one thing:** `row = table[pos >> 8] << 8 | pos & 255`. A slot record without a table
   means what it means today, bit for bit, and that stays the path of every other model (§4, §10).
5. **Running out of pages is decided at admission, in FIFO order.** A request has its prompt's pages before it
   starts. Cached prefixes that nobody uses go first; no request is ever stopped for another one (§6).
6. **In four stages, each with a gate** (§11). Stage 0 is this change. Stage 1 teaches the kernels and has to
   show on the GPU that a step is no slower and no bit different. Until then the decision is a proposal.

## 1. Context: what is shared today, and what is not

Four things know about KV rows today. I read all four to see what a pool would replace and what it must not
build a second time.

| | Holds | Shared between requests? |
|---|---|---|
| **Slot arena** (`state/arena.rs`, `Arena::new`) | for each of 9 KV layers two buffers of `capacity_tokens` × 528 B and × 132 B, allocated at start-up | No. One conversation at a time, and room for the longest there can be |
| **Prefix tree** (`state/tree.rs`) | token ids in strips of 64, and for each node who has its rows: a slot, the RAM tier, or both | It is the index. It owns no row |
| **RAM tier** (`state/tier.rs`, `--ram-tier`, off by default) | frames of 64 positions (380,160 B + 256 B of ids), and GDP states in 75 frames each | A prefix of two conversations is in the tier once. But it is a copy of what a slot had, and a slot that resumes from it copies it back |
| **SSD tier** ([ADR-008](ADR-008-ssd-prefix-cache.md)) | the same strips in a log, named by a hash chain | As the RAM tier: once on disk, copied in and out |

So **the lookup is shared already, and the bytes are not.** What is doubled, and what it costs:

- **A fork copies.** `fork` (`state.rs:711`, the copy at `:714`) copies positions `[0, upto)` of every layer from one
  arena into another. Two requests with the same system prompt of 100,000 tokens hold 594 MB twice, and the
  second one waits for the copy: 5.3 ms `[ESTIMATE: 2 × 100,000 × 5,940 B ÷ 225 GB/s]`.
- **The tier copies twice.** Saving a slot's prefix copies strips out of the arena, restoring copies them into
  one (`tier.rs:327`, `:444`, `:466`). With the tier on, a prefix that a slot holds and the tier keeps is in
  memory twice.
- **A slot is as large as the longest context.** A conversation of 3,000 tokens in a slot for 131,072 uses
  2.3% of its 778.6 MB. Eight slots at 524,288 are 23.20 GiB whether they hold eight long documents or eight
  greetings; at 1,048,576 they would be 46.41 GiB. This is why ARCHITECTURE.md §6 tells a long-context
  deployment to lower `--slots`.
- **Private slots have a limit of 524,288** (`MAX_ARENA_CONTEXT` in `sparkplug-core/src/engine/mod.rs`),
  because every slot pays for it.

ADR-006 looked at pages and said no: "Every kernel reads KV rows by position from one contiguous arena ... Sharing
would put a page table into the step to save copies outside it." Its other objection was to a slot that reads a
prefix out of another slot: "Two owners of rows of which one is still writing." Both are right about what they
describe. What has changed is the question. Then it was copies in `acquire`; now it is whether eight slots can
have a long context at all. The second objection is answered by a rule and not by a copy: a page that two
tables name is never written (§5). The first is the price, and §10 and §11 say how it is measured before it is
paid.

**What a pool replaces:** the arenas, the fork's copy, and in its last stage the KV half of the RAM tier.
**What it leaves alone:** the prefix tree, which stays the one index; GDP states, their rings, their checkpoint
records and their budget; the SSD log and its names; the scratch; the token histories.

## 2. Memory

Everything here is computed from constants of the code, and every figure is an `[ESTIMATE]` in that sense: no
process was started to read it.

**Per position** (`geometry.rs:5` `kv_row_bytes`, `:10` `index_key_bytes`; `kv_layers` in
`sparkplug-models/src/hybrid.rs:411`: eight DSA mixers and the MTP drafter):

| Array | Bytes per position | From |
|---|---:|---|
| KV row of one layer: 256 codes of K, 256 of V, 4 scales of 4 B | 528 `[ESTIMATE]` | `2 × 256 + 2 × 4 × ⌈256 ÷ 128⌉` |
| Indexer key of one layer: 128 codes, 1 scale | 132 `[ESTIMATE]` | `128 + 4` |
| Eight DSA layers, rows and keys | 5,280 `[ESTIMATE]` | `8 × 660` |
| The MTP layer, row and key | 660 `[ESTIMATE]` | |
| **All nine layers** | **5,940** `[ESTIMATE]` | 4,752 B of rows, 1,188 B of keys |
| Token id, on the host | 4 `[ESTIMATE]` | not device memory |
| Page table, 256 positions a page | 0.016 `[ESTIMATE]` | `4 B ÷ 256` |
| Count and free-list entry of a page | 0.031 `[ESTIMATE]` | `8 B ÷ 256` |

**Not per position.** The GDP state is 28,409,856 B whatever the context: 32 mixers × 887,808 B (a recurrent
state of 786,432 B and a convolution state of 101,376 B). A slot has a ring of four: 113,639,424 B. The
checkpoint records are 151 under the budget of 4 GiB and 5 beside it: 4,431,937,536 B. A pool does not touch
any of it (§8).

**A page** of 256 positions is 1,520,640 B `[ESTIMATE: 256 × 5,940]`: per layer 135,168 B of rows (1,056 lines
of 128 B, and 33 blocks of 4 KiB exactly) and 33,792 B of keys (264 lines).

**Eight slots.** "Scratch" is the 2.79 GiB of ARCHITECTURE.md §6 at 131,072, of which the indexer's scores are
`256 × context × 4 B` (`hybrid.rs:578`) and grow with the context limit: 0.125, 0.5 and 1.0 GiB. Weights are
the default recipe's 31,794,925,568 B.

| `[ESTIMATE]`, GiB | 131,072 | 524,288 | 1,048,576 |
|---|---:|---:|---:|
| One slot's arena today (B) | 778,567,680 | 3,114,270,720 | 6,228,541,440 |
| **Today: eight arenas** | **5.80** | **23.20** | **46.41** (not allowed today) |
| Rings, 8 × 113,639,424 B | 0.85 | 0.85 | 0.85 |
| Checkpoint records | 4.13 | 4.13 | 4.13 |
| Scratch | 2.79 | 3.17 | 3.67 |
| Weights | 29.61 | 29.61 | 29.61 |
| **Today, total** | **43.18** | **60.95** | **84.66** |
| Today with `--ram-tier 4G` (722,560 positions if it held rows only) | 47.18 | 64.95 | 88.66 |
| **Pool for eight full slots** (the worst case: nothing shared, every slot at the limit) | 5.80 | 23.20 | 46.41 |
| Pages of that pool | 4,096 | 16,384 | 32,768 |
| **Pool of 2,097,152 positions** (8,192 pages, 12,457,082,880 B) | 11.60 | 11.60 | 11.60 |
| Total with it | 48.98 | 49.35 | 49.85 |
| **Pool of 4,194,304 positions** (16,384 pages, 24,914,165,760 B) | 23.20 | 23.20 | 23.20 |
| Total with it | 60.58 | 60.95 | 61.45 |
| Page tables of eight slots (B) | 16,384 | 65,536 | 131,072 |
| Counts and free list, pool of 4,194,304 (B) | 131,072 | 131,072 | 131,072 |

The machine reports 121.6 GiB of memory `[MEASURED-CPU: MemTotal 127,533,224 kB]`, of a nominal 128 GB. Against
it, a pool of 4,194,304 positions with a context limit of 1,048,576 leaves 60 GiB; eight arenas of 1,048,576
would leave 37 GiB and hold no more conversations.

What the three rows of pools say:

- **The worst case costs what it costs today.** Eight requests of the longest context with nothing in common
  need eight arenas' worth of pages. A pool does not make rows smaller. Its overhead over arenas is the
  tables: 16 KiB a slot at 1,048,576.
- **The pool is sized by positions, not by the limit.** With 4,194,304 positions the limit can be 524,288 or
  1,048,576 at the same 23.20 GiB. That pool holds one conversation of 1,048,576 and seven that share the
  other 3,145,728, or 1,365 conversations of 3,000 tokens (12 pages each), where today there are eight.
- **A pool of 2,097,152 positions is 5.80 GiB more than today's default** and holds sixteen full contexts of
  131,072, or two of 1,048,576.

**What sharing saves** is not in the table, because it depends on the traffic: each page of a prefix that `n`
tables name saves `(n − 1) × 1,520,640 B`. Eight requests over one document of 500,000 tokens hold 1,954 pages
(2.77 GiB) once, where eight arenas hold it eight times (22.1 GiB `[ESTIMATE: 8 × 500,000 × 5,940 B]`).

**What a page wastes** is the unused end of the last page of each table that ends in a page of its own: half a
page on average, 760,320 B. Eight slots: 6.1 MB. It matters for many short cached prefixes: a conversation of
3,000 tokens takes 12 pages, 3,072 positions, so 2.3% of a pool of short conversations is unused ends.

## 3. Page size: 256 positions

Both candidates have a reason. 64 is the grid of ADR-006 and the strip of ADR-008. 256 is what K11's scan uses
as its span, and what the other engine chose.

| `[ESTIMATE]` | 64 positions | 256 positions |
|---|---:|---:|
| Bytes of a page, nine layers | 380,160 | 1,520,640 |
| Rows of a layer in it | 33,792 B = 264 lines = 8.25 blocks of 4 KiB | 135,168 B = 1,056 lines = 33 blocks |
| Keys of a layer in it | 8,448 B = 66 lines | 33,792 B = 264 lines |
| Table entries a slot, at 131,072 / 524,288 / 1,048,576 | 2,048 / 8,192 / 16,384 | 512 / 2,048 / 4,096 |
| Table of a slot at 1,048,576 | 64 KiB, 512 lines | 16 KiB, 128 lines |
| Pages, counts and free list of a pool of 4,194,304 | 65,536 pages, 512 KiB | 16,384 pages, 128 KiB |
| Unused end of a table, on average | 190,080 B | 760,320 B |
| Conversations of 3,000 tokens in 2,097,152 positions | 697 (47 pages each) | 682 (12 pages each) |
| The copy when a slot writes into a shared page, at most | 0.38 MB | 1.52 MB |
| Pieces of one scan item of K11 (256 positions) | 4 | 1 |
| Table loads of a scan over 1,048,576 positions, a query group | 16,384 | 4,096 |
| Strips of ADR-008 in a page | 1 | 4 |

**The scan decides.** `k_dsa_scan` (`k11_dsa.cu:387`) takes the context in items of `p.span` positions, which
is 256 for this model (`k11_dsa.cu:1251`), starting at multiples of the span (`:409`). An item copies its key
records into shared memory as one run of 128-byte lines from one address (`:434`–`:437`), and scores them
there. With pages of 256 an item is a page, or its beginning: one table load, and the address is computed as
before. With pages of 64 an item is four runs from four addresses, each with its own lines and its own offset
into the staged copy. That is a different loop in the kernel that reads the most bytes of a long context, and
its gain would be 0.57 MB of unused ends a slot. Models whose keys are wider get a span of 128, which divides
256 as well.

**Lines and `cp.async`.** The kernels never read a record by its own address: they round it down to its
128-byte line and copy whole lines (K11's scan), or pieces of 16 bytes at 16-byte addresses (K12's gather,
`cp_async16` and `spk_ld_gather16`). A page therefore has to begin and end on a line in both arrays, or a
load would reach into a neighbour's page. Rows need a page of a multiple of 8 positions for that, keys one of
32 `[ESTIMATE: 528 = 16 × 33, 132 = 4 × 33]`. Both sizes have it. 256 has one thing more: a page's rows of one
layer are exactly 33 blocks of 4 KiB.

**The grid.** Every multiple of 256 is a multiple of 64. So every fourth grid position is a page boundary, and
so is every anchor (multiples of 4,096). A checkpoint at a grid position inside a page costs nothing: a slot
that resumes there shares the pages before it and copies the one it is in (§5).

**The SSD tier** favours neither. Its records are aligned by their own padding, 93 blocks of 4 KiB a strip
(ADR-008), whatever the arena looks like. A strip lies wholly inside a page in both sizes: strip `i` is in page
`i >> 2`, from row `(i & 3) × 64`. With 64 a strip *is* a page, which would make the accounting of a spill a
little simpler and nothing faster.

**Against 256:** four times the unused end, and four times the bytes of the one copy. The copy is 13.5 µs
against 3.4 µs `[ESTIMATE: 2 × page ÷ 225 GB/s]`, once for a request that resumes inside a page.

The allocator takes any power of two (`PagedPoolConfig::page_tokens`), and the reference kernels any shift. So
Stage 1 can still time 64 against 256 if the scan turns out to matter less than I think.

## 4. The page table, as a kernel sees it

**One physical page number for all nine layers.** A page is not nine allocations. The pool has eighteen
arrays, rows and keys of each layer, each of `total_pages × 256` records, and physical page `n` is records
`[256n, 256n + 256)` of every one of them. So there is one table a slot, one count a page, and one lookup for a
position whatever the layer. The alternative, a table per layer, would share nothing more: a position's rows
are written by one step in all layers together.

**What a slot record says.** `SpkSlotView` (`sparkplug_cuda.h:176`) keeps its fields and gets one:

```c
typedef struct SpkSlotView {
  void*    kv_rows[16];      /* flat: the slot's arena of the layer. Paged: the pool's array of the layer */
  void*    index_keys[16];
  void*    ring;
  uint64_t capacity_tokens;  /* the most positions of the slot, as today; it bounds the table too */
  uint32_t kv_layers, ring_entries;
  uint64_t recurrent_bytes;
  const uint32_t* page_table; /* NULL: flat. Else entry i is the physical page of positions [i << 8, (i + 1) << 8) */
} SpkSlotView;               /* 288 B → 296 B */
```

- `page_table == NULL` is today's meaning of every field, and today's address. It stays the form of the
  reference backend's slots, of the other models (ADR-014), and of every test that exists.
- With a table, `kv_rows[l]` and `index_keys[l]` are the same for all slots: the pool's arrays. Position `p` is
  record `row(p) = (uint64_t)table[p >> 8] << 8 | (p & 255)`, and its address is `kv_rows[l] + row(p) × 528`
  as before. The shift is a constant of the ABI, `SPK_KV_PAGE_SHIFT`, so it is an immediate in the kernel and
  no register.
- A table has `⌈capacity_tokens ÷ 256⌉` entries that mean something, and `capacity_tokens` is checked where it
  is checked today, so no kernel indexes past a table. An entry that names no page is `0xFFFFFFFF`
  (`paged::UNMAPPED`). A kernel that meets one declines, as it declines a position past the capacity.
- The tables of all slots are one allocation of `SPK_MEM_CONTROL`, `[slots][stride]` of `u32`, with a stride
  that is a multiple of 32 entries. A table therefore starts on a 128-byte line and no two slots share one.
  `PagedPool::slot_tables` is that array, in that layout: the host copies the lines that changed. 16 KiB a
  slot at 1,048,576.
- The pointer is a field of the record and not a kernel parameter, for a reason of this toolchain: a global
  address that is `parameter + parameter × scale` is what ptxas can lower to a 32-bit `ULEA`
  (`common.cuh:278`–`:282`, `build.rs:179`). A pointer that was loaded from the record is not in a uniform
  register.
- Rows are 2<sup>31</sup> at most, because K12 keeps a selected position's row in an `int32_t` (`spos`). That
  is a pool of 11,880 GiB. The allocator refuses a larger one.

The ABI changes: `SPK_ABI_VERSION` 1 → 2 (`sparkplug_cuda.h:41`, `backend.rs:17`), `SPK_LAYOUT(SpkSlotView, 296,
ring, 256)` (`sparkplug_cuda.h:220`), `SpkSlotView::BYTES` and its `from_bytes` and `to_bytes`
(`backend.rs:413`–`:445`).

## 5. Sharing a prefix, and copying on write

**Counts.** `refcount[page]` is the number of tables that name the page: slots, and *published prefixes*, which
are page tables that nobody writes through. A page with count 0 is on the free list. The list is a stack, so
taking and giving a page is one move each.

**Two rules** make sharing safe without a lock and without a copy:

1. A slot writes at its end or behind it, never before. This is true today: K11 appends at
   `ctl.position + row`, a rollback is a shorter length, and a request that resumes sets the slot's end first.
2. A slot writes only into pages with count 1. `PagedPool::append` refuses anything else (`PageShared`).

From these: every page that is wholly before a slot's end is read-only for that slot, so it does not matter who
else names it. The only shared page a slot can come to write into is the one its end lies in, when its end is
not a page boundary. `PagedPool::prepare_append` sees that case and returns `CowAction::Copy { src_phys,
dst_phys }`: the slot's table names a fresh page, and the caller copies the old one there before anything
reads through the table. The old page is what it was, for whoever else names it.

**Who shares what.**

- **A fork** (`fork_slot`): the new slot's table gets the first `⌈n ÷ 256⌉` entries of the other's, and each
  of those pages one more count. No byte moves. Today's fork copies `n × 5,940` B.
- **A published prefix** (`publish_prefix`, `share_prefix`, `unpublish_prefix`): the same, with a table that
  belongs to no slot. It is what a cached prefix is when its slot goes to another conversation: the pages stay,
  named by the handle, and the prefix tree points at the handle where it points at tier frames today. Two
  published prefixes of one conversation, one longer than the other, name the same pages.
- **In-slot checkpoints need nothing.** A slot's own table covers every position before its end. Its GDP
  checkpoints are restore points into rows it holds anyway.

**The copy.** It is one page at most for a request, 1,520,640 B, and only if the shared prefix ends inside a
page. It belongs in the launch that admits the request: one kernel, eighteen runs of bytes, 13.5 µs of memory
traffic `[ESTIMATE: 2 × 1,520,640 B ÷ 225 GB/s]` beside a launch. It can copy the whole page and not only the
rows before the end: what lies behind a slot's end is never read (K11 scores positions below the row's own,
K12 reads what K11 selected).

Two slots that share a prefix ending inside a page and both go on each make a copy, where one would do if the
last one could keep the page. I leave that: the count would have to be read at the moment of writing, and the
page costs less than the bookkeeping.

**The drafter's rows.** In the other engine the last layer writes the row of the position *before* the
current one, so its copy-on-write looks at the page of `cur_pos − 1`. Here the MTP layer's row of a position
is written in the step that computes the position, with the token sampled in that step
(`engine/step.rs`, `draft_on_demand`), so it lies at the slot's end like the other eight. What corresponds is
a rule that exists already: a request that drafts does not resume at the very position where it parts from a
cached conversation, because the drafter's row of the position before was made with the other conversation's
next token. It resumes at a checkpoint before (`engine/prefix.rs`, `Offer::best`), and writes from there. So
its end is set below the row it must not keep, and rule 1 covers it. Stage 2 has to prove that with the guard
(§10.4) and not with this paragraph.

**What isolation means now.** ADR-003 isolates requests by giving each a slot, and ADR-006 by copying. Here it
is: no request can write a byte another request can read. That is rule 2, the allocator enforces it, and its
tests break it on purpose to see the refusal (§12).

## 6. Admission, and running out of pages

Today nothing can run out: a slot has its arena. With a pool, pages can. The rule of
[ADR-003](ADR-003-strict-c1-v1-fifo.md) stays: requests are admitted in the order they came, and a request
that is running is not stopped for one that is waiting.

**A request has its pages before it starts.** `admit` (`engine/admit.rs:85`) knows the prompt and what the
pool offers of it. It needs `⌈(prompt + 1) ÷ 256⌉` pages less those of the shared prefix, one more if that
prefix ends inside a page, and a **decode quantum** of 16 pages (4,096 positions, 24.3 MB). It reserves them
(`PagedPool::reserve`): what is promised to one slot is not given to another, whatever comes. The prefill then
cannot fail for want of a page in its middle.

**If they are not there**, in this order:

1. **Published prefixes that no slot uses** are given back, the least valuable first, by the worth the RAM
   tier computes today (recompute cost over bytes, ADR-006). `prefix_exclusive_pages` says what each would
   free: a prefix whose pages a running slot names frees nothing and is not touched.
2. **Idle slots** are emptied, least recently used first, as `acquire` evicts today.
3. Otherwise the request **waits at the head of the queue**, and those behind it wait too. That is the
   back-pressure of ADR-003, and `wake` (`admit.rs:184`) tries again when a request ends. Admitting a smaller
   request past it would starve long prompts.

With `EngineConfig::retry_shared_pages` (off by default), the head can also try again after
a committed prefill pass. A short extension of a cached prefix can finish a page that the
waiting prompt can inherit, even if it saved too few rows to wait for the reader in the
first place. The engine checks that a longer prefix really can be restored and covers
another whole page. It requires the initial reservations of the head and all live leases
to cover their last possible writes, including draft windows. A failed retry keeps the
same queue position and wait time. Decode steps alone never trigger this check.

**A prompt that the pool could never hold**, even empty, is refused before it is queued, as `TooLong` is today
(`engine/mod.rs:512`).

**Growing while decoding.** A request that uses up its quantum asks for another, between steps. If the pool
has none after 1 and 2, **that request ends** with `finish_reason: "length"`, as it does at the context limit.
Nobody else is stopped. I chose this over two alternatives:

| Option | Why not |
|---|---|
| Reserve `max_tokens` at admission | A request without `max_tokens` would reserve the rest of the context: eight of them reserve eight arenas, and the pool is today's arenas again |
| Stop another request and give its pages away | It needs a way to resume a request that was stopped, which the engine does not have, and it breaks ADR-003's promise that an admitted request runs |
| **A quantum at admission, more between steps, `length` when there is none** | Chosen |

The operator's defence is the size of the pool, and a metric: free pages, reserved pages, pages of published
prefixes, requests ended for want of pages. `PagedPoolStats` has the free and the reserved pages, the most that were in use, the copies and the number of
published prefixes.

With `serve --kv-grow-ready-only` (off by default), the engine checks whether a decoding stream has room
for another step's events before asking the pool to grow its slot. A paused reader keeps its mapped pages
and current reservation without renewing another quantum. The engine records those blocked request IDs
before growth and skips them at dispatch too, so a reader that resumes while another slot grows waits
until the next round rather than writing an unmapped row.

**All or nothing.** Every operation of the allocator that needs pages takes all of them or changes nothing
(`OutOfPages { needed, available }`), so a request that cannot be admitted leaves no trace.

## 7. Drafts that are refused

A step writes the rows of a whole window: the verified token and up to K drafts. Today refusing drafts is a
shorter length; the rows stay where they are and are overwritten. With pages a window can start a new page.

- **The engine maps before it launches and commits after.** `prepare_append(slot, window)` maps the pages of
  the whole window. After the step, `append(slot, accepted)` moves the end by what was accepted. Rows of
  refused drafts lie behind the end in pages the slot alone names, and the next step overwrites them. So
  rollback is still two integers, and a page that a window started stays mapped: the next window needs it
  anyway.
- **`rollback_slot_to(slot, committed)`** is for the cases where the end really goes back: a request that is
  cancelled, a rewind to an earlier message. It sets the end and frees every page that lies wholly behind it;
  a page others name stays theirs.
- **No leak either way.** A page mapped for a window is in the slot's table, and a slot's pages are freed when
  the slot is. A reservation is consumed by the pages it paid for and is not refunded by a rollback, so a
  request cannot gain pages by drafting.
- **G-X1 is untouched:** which page a refused row was in has no effect on any row that stays (§9, §12).

## 8. GDP checkpoints, the RAM tier, the SSD tier

**GDP state (ADR-006).** A GDP state is 28,409,856 B that belong to one position of one conversation. It is
not per position, it is overwritten in place in the ring, and two requests never read the same one while one
writes. Nothing of it gains from pages, and it stays as it is: rings per slot, checkpoint records under their
budget, the grid of 64, the retention classes. (It would be 19 pages of 256 `[ESTIMATE: 28,409,856 ÷
1,520,640 = 18.7]`; I see no reason to put it there.)

What changes is what a checkpoint is good for. A checkpoint at position `c` is a restore point if the KV rows
of `[0, c)` are there. Today they are in the same slot. With a pool they are in whatever table names them, so:

- a slot that is recycled can leave its prefix as a published prefix **together with** its checkpoint records.
  The rows cost no copy. The states are copied into frames, as the tier does today;
- a request that resumes at `c` in another slot shares the pages below `c`, copies at most one, and gets the
  state from the record. Today that is a copy of `c × 5,940` B.

**The RAM tier** has two kinds of frames today: KV strips and GDP states. In Stage 3 the first kind goes away:
a cached prefix's rows are a published prefix in the pool, and the tier's budget counts the pages that only
published prefixes name. The tree, the worth, the order of eviction and the frames of GDP states stay. Saving a
prefix then copies 28.4 MB a restore point and no rows; restoring it copies the same and at most one page.
Before Stage 3 the tier works as today, reading and writing rows through the slot's table.

**The SSD tier (ADR-008)** keeps its format, its names and its commit protocol. Its unit is the strip of 64
positions, and a strip lies inside one page (§3). A spill reads a strip through the table: one lookup, then
eighteen runs as today (`sparkplug-ssd-cache/src/pool.rs:921`–`:922`). A restore writes strips into pages the
slot alone names (`:934`–`:935`), four to a page, and the last page may be partly filled like any slot's. The
hash chain is over tokens, not over addresses, so a log written by today's engine restores into a pool and the
other way round.

## 9. What stays bit for bit

1. **Flat is today.** With `page_table == NULL` no value and no address changes. The gate of Stage 1 is the
   existing suites, unchanged, and the step time.
2. **Paged equals flat, whatever the pages.** A page table changes where a record is, never what is in it or
   in which order values meet. On the CPU that holds: `reference/paged.rs` against `reference/k11.rs` and
   `k12.rs`, every output and every stored byte equal, for tables that are in order, reversed, shuffled and
   scattered (§12) `[MEASURED-CPU]`.
3. **The stored format does not change.** A KV row is 256 E4M3 codes of K, 256 of V and four power-of-two
   scales; an indexer key is 128 codes and a scale. A page holds 256 of each, back to back, as an arena does.
   A page of a pool, read through its table, is byte for byte the same stretch of an arena.
4. **K11's order.** The scan scores a position from its key and the row's query; the score does not depend on
   the item it was in. The selection takes the `topk` highest, ties to the higher position, and writes them in
   ascending order of **position**, not of row in the pool. `sel` stays in positions.
5. **K12's order.** It sums over the selected positions in the order of `sel`, in chunks of 32, and merges the
   chunks in a fixed order (`k_smqa_merge`). The translation happens after that order is fixed: where a
   position's row is read from changes no partial sum. K12 on the GPU is within 1e-4 of the reference today and
   not equal to it (the header of `k11_dsa.cu`); that does not change. What Stage 1 must show is that K12
   through a table equals K12 without one, bit for bit, on the GPU. *(It does: §13.3.)*
6. **G-X1.** A draft that is refused leaves no trace in what follows, and a request computes the same tokens
   whether or not it shares pages with another. On the CPU: a run with windows of drafts through a pool equals,
   row for row, a run that never drafted in an arena (§12) `[MEASURED-CPU]`.

## 10. The kernel edits of Stage 1

Lines are those of `crates/sparkplug-cuda/kernels/k11_dsa.cu` at `f061b520b8`. K12 lives in the same file.
**No `.cu` file is changed by this ADR.** *(Stage 1 has made these edits since; §13.1 says where the code differs
from this section.)* No other kernel computes a KV address: `kv_rows` and `index_keys`
appear in no other file under `kernels/`.

### 10.1 One helper

`crates/sparkplug-cuda/kernels/common.cuh`, beside `row_at` (`:263`):

```c
/* The record of position `pos` in a KV array: itself, or through the slot's page table. */
__device__ __forceinline__ uint64_t spk_kv_row(const SpkSlotView* sv, uint64_t pos) {
  const uint32_t* t = sv->page_table;
  return t ? ((uint64_t)t[pos >> SPK_KV_PAGE_SHIFT] << SPK_KV_PAGE_SHIFT) | (pos & ((1u << SPK_KV_PAGE_SHIFT) - 1u)) : pos;
}
```

The entry is widened before the shift, so the row is 64 bits from its first use and the address is
`loaded pointer + loaded value × constant`, which is not the pattern of the `ULEA` miscompile. The SASS check
of `build.rs` is the gate for that, not this sentence.

### 10.2 K11

| Where | Today | Change |
|---|---|---|
| `struct DsaP`, `:78` | | none: the table comes with `p.slot` |
| `dsa_base`, `:107` | the entry's first position | none: positions stay logical |
| `k_dsa_append`, `:201`; `pos` at `:210`, `store` at `:213` | `pos < capacity_tokens && kv_layer < kv_layers` | after `:213`: `const uint64_t at = store ? spk_kv_row(sv, pos) : 0;` once a block, and `store &= at >> SPK_KV_PAGE_SHIFT != 0xFFFFFFFF` |
| KV row, `:265` | `kv_rows[l] + pos * (2·hd + 8·ng)` | `kv_rows[l] + at * (2·hd + 8·ng)` |
| Key record, `:354` | `index_keys[l] + pos * (idim + 4)` | `index_keys[l] + at * (idim + 4)` |
| `k_dsa_scan<R>`, `:387`; `chunks` `:405`, `c0` `:409`, `cap` `:412`, `vis0` `:415` | items of `span` positions from `c0`, a multiple of `span` | none: all of it is in positions |
| The item's keys, `:434`–`:436` | `a = keys + c0 * ikb` | `a = keys + spk_kv_row(sv, c0) * ikb`. `n`, `a0`, `o`, `nl` and the loop over lines follow from `a` as before: an item lies inside one page |
| `k_dsa_select`, `:501` | reads `scores`, writes `sel`; `capacity_tokens` at `:514` | none |
| `spk_k_dsa_index`, `:1199`; `p.span` at `:1251` | 256 or 128 | one `SPK_REQUIRE`: `(1u << SPK_KV_PAGE_SHIFT) % p.span == 0` |

### 10.3 K12

| Where | Today | Change |
|---|---|---|
| `struct SmqaP`, `:618` | | none |
| `k_smqa`, `:658`; `cap` `:673`, `kv` `:674` | | none |
| The chunk's positions, `:694`–`:696` | `ok = (s >= 0 && s < cap) ? s : -1; spos[lane] = ok;` | `spos[lane] = ok < 0 ? -1 : (int32_t)spk_kv_row(sv, ok);` with an unmapped page giving −1. `spos` then holds rows, which is all its readers want |
| The gather, `:718` | `kv + (uint64_t)s * kvb` | none |
| `kv_rows_by_sector` `:857` (address `:863`), `kv_rows_by_line` `:881` (address `:887`) | `kv + spos[..] * kvb` | none |
| `k_smqa_tc`, `:920`; `:974`–`:976` | as `:694`–`:696` | the same change |
| `k_smqa_merge`, `:1137` | | none |
| `spk_k_smqa_attend`, `:1300` | | none |

Six lines of kernel change, one helper and one check. The translation is in warp 0 of K12, where the chunk's
positions are read, so the gather's inner loops do not see it.

### 10.4 Around the kernels

| File | What |
|---|---|
| `crates/sparkplug-cuda/include/sparkplug_cuda.h` `:41`, `:176`–`:183`, `:220` | `SPK_ABI_VERSION 2u`; the field; `SPK_KV_PAGE_SHIFT 8`; the layout assertion at 296 B |
| `crates/sparkplug-core/src/backend.rs` `:17`, `:413`–`:445`, the layout table and its assertions | the mirror of the above |
| a new kernel, one launch | copies one page in all eighteen arrays, for §5 |
| `crates/sparkplug-cuda/src/shadow.rs` `:459`–`:460` | the shadow compares a run of rows at `kv_rows[l] + (base + first) * kvb`: by page runs through the table |
| `crates/sparkplug-core/src/reference/guard.rs` `:155` | a slot owns its allocations today. With a pool it owns pages: a write is the slot's if the page's count is 1 and its table names it |
| `crates/sparkplug-core/src/reference/tree.rs` `:103` | draft trees copy rows by position: through the table |
| `crates/sparkplug-ssd-cache/src/pool.rs` `:921`–`:935` | strips are read and written by position: through the table (§8) |
| `crates/sparkplug-core/src/reference/k11.rs`, `k12.rs` | take the table from the record, as `reference/paged.rs` takes it as an argument today |

### 10.5 What it should cost

No division: the page size is a power of two and a constant, so a translation is a shift, a load of 4 B, a
shift and an OR. No kernel parameter is added. One pointer is loaded from a record whose other fields are
loaded already.

| `[ESTIMATE]`, none measured | Translations | Beside |
|---|---|---|
| `k_dsa_append` | 1 for a row and layer, in a block that writes 660 B | 256 threads that read `at` instead of `pos`: one more value live across the block |
| `k_dsa_scan` | 1 for an item | the item's 264 line loads: 0.4% more loads, and 4 B for 33,792 B read |
| `k_smqa`, `k_smqa_tc` | 1 for a selected position, 32 a chunk, in warp 0 | 5 line loads of 128 B a row: 4 B beside 640 B, and a load that the row's loads wait for |

The table of a slot at 1,048,576 is 16 KiB, and a scan reads it front to back, an entry for 33,792 B of keys:
it stays in L1 or L2 and is 0.01% of the scan's traffic. K12 is the one to watch. Its positions are scattered,
so its table loads, as many as the top-k (2,048) a row and layer, hit up to 128 lines of the table, and each row's gather starts one
dependent load later. If that shows, warp 0 can translate the next chunk while the others gather this one.
Register pressure is the other thing to read from the build: `k_dsa_scan` is launched with `__launch_bounds__(256,
R < 4 ? 4 : 2)` and must keep its blocks per SM.

For scale: a long context costs the scan `positions × 132 B` per mixer and step whatever the layout, 3.04 ms a
step at 524,288 (SPEC.md §4.6) and 6.1 ms at 1,048,576 `[ESTIMATE: (10 × 1,048,576 × 132 B − 7.4 MB) ÷ 225 GB/s]`,
so about 84 tok/s at c1 where 131,072 has 107 `[ESTIMATE: 111.0 × 19.31 ÷ (19.31 + 6.12)]`. A context of a
million tokens is paid for in the scan, not in the table.

## 11. Stages and gates

| Stage | What | Go if | Otherwise |
|---|---|---|---|
| **0** (this change) | The allocator and the paged K11 and K12 on the CPU, used by nothing | On the CPU: paged equals contiguous bit for bit over every table shape; pages are conserved and counts exact over 150,000 random operations; no operation allocates. **Met** `[MEASURED-CPU]`, §12 | — |
| **1** | §10: the kernels read through a table. The engine still gives every slot an arena and no table. A test backend gives tables: in order, and shuffled | On the GPU, three things. **Flat:** every existing suite passes unchanged, and the step time at c1 and c8 and the prefill rate are within the run-to-run spread of the ledger. **Paged equals flat:** with a table in order and with a shuffled one, the stored rows, `sel` and K12's output equal the flat run's bit for bit, at lengths below and above the top-k and over a page boundary. **Cost:** a step through a table in order is at most 0.5% slower at c1 and c8, and prefill at most 1% slower; `build.rs` finds no `ULEA` hazard; `k_dsa_scan` keeps its blocks per SM. **Met** `[MEASURED]`, §13 | Keep arenas. Time 64 against 256 only if the scan is what costs. If K12's dependent load is what costs, try the translation one chunk ahead, once |
| **2** | The pool takes the arenas' place behind a flag that is off: `--kv-pool POSITIONS`. Slots are tables, a fork shares, a recycled slot publishes, admission reserves (§6) | Every test of `state.rs` and its oracle passes with the pool on. G-X1 passes with it. The guard sees no write into a page with a count above 1, with drafts on. A fork of `n` positions copies at most one page, counted. Eight slots at a limit of 524,288 start in 11.6 GiB of KV with a pool of 2,097,152. A soak of 30 minutes ends with free + used = total and no page that no table names. The step time is that of Stage 1 | The flag stays off. The cause decides whether it is the rule of §5 or the admission of §6 that is wrong |
| **3** | The paged limit goes to 1,048,576 (`MAX_PAGED_CONTEXT`). The RAM tier's rows become published prefixes, the SSD tier reads and writes through tables (§8). The pool becomes the default, with a default limit of 524,288 | A prompt of 1,048,575 tokens leaves room for one answer token, a prompt of 1,048,576 is refused, and sampled positions equal the reference's. A log written before restores after, and the other way round. `acquire` with the tier on copies no rows: bytes copied a request fall to the GDP states and at most one page. The decode rate at 524,288 and 1,048,576 is reported, as SPEC.md §4.6 reports it today | The pool stays opt-in at 524,288 |

Stage 1 is the one that decides. If a table costs the step more than the gate allows, the answer to this ADR
is ADR-006's, with a number where it had an argument.

## 12. What is built, and how it is held to account

**The allocator**, `state/paged.rs`: `PagedPool` with a configurable page size (a power of two), page count,
slot count, table length and number of published prefixes. Counts, a free-list stack, per-slot tables in the
layout of §4, published prefixes with handles that go stale, reservations, `prepare_append` / `append`,
`cow_page`, `rollback_slot_to`, `fork_slot`, `release_slot`. It holds no bytes of rows: it says which page, and
the caller copies. Everything is allocated in `new`. Errors are values of `PagedPoolError`.

- 13 tests `[MEASURED-CPU]`. Among them a model of the pool with a cell of memory for every row: 150,000
  random operations over five shapes of pool (appends, windows with refused drafts, rewinds, forks,
  publications, copies, releases, reservations), and after each one every page is free or named by exactly as
  many tables as its count says, nothing is free twice, every slot and every published prefix reads the values
  it was given through its table, and a refused operation changed nothing. 8,976 of the operations ended in a
  copy on write, 8,880 were refused for want of pages, table entries or handles, and three of the five pools
  were full at some time `[MEASURED-CPU]`.
- **No allocation:** the test build counts calls of the allocator on the calling thread. Every one of the
  random operations runs under a check that there was none, and the pool's twelve buffers are where and as
  long as they were. A control test shows the counter sees an allocation.

**The reference kernels**, `reference/paged.rs`: `dsa_index_paged` and `smqa_attend_paged`, which are
`reference/k11.rs` and `k12.rs` with one more argument, the table. They call the same helpers in the same
order.

- 5 tests `[MEASURED-CPU]`, all comparing bytes with the contiguous kernels in the same memory, with two KV
  layers, a head dimension of two scale groups and a top-k of 8:
  - 128 runs over page sizes of 1, 4, 8 and 32 positions, lengths below a page, of whole pages and with a
    partial last page, and tables in order, reversed, shuffled and with gaps: 2,288 rows, 812 that see every
    position and 1,476 that select, each with `sel`, the head weights, `x_ln` and K12's output equal, every
    stored row and key equal, and no byte of the pool written outside the slot's pages;
  - two slots that share a published prefix and part, inside a page, on a page boundary and inside the first
    page: each equals its own contiguous run, the copies are as many as §5 says (none, one or two), and the
    published pages are byte for byte what they were;
  - windows with drafts that are refused, in both styles of §7, while another slot takes and returns pages in
    between: every window equals the contiguous one, every row that stays equals the row of a run that never
    drafted, and the pages are where §7 says;
  - positions in unmapped pages, behind a table and past the capacity are refused.
- **Do the tests see a wrong kernel?** I broke the paged kernels in five places, one at a time: the append,
  the scan and the gather each ignoring the table, the copy on write left out, and one bit of the offset
  dropped. Each turned at least one test red `[MEASURED-CPU]`.

**Not covered:** draft trees (`reference/tree.rs`), which mask and copy rows by position and need the same
translation; the ring and GDP state, which a pool does not touch; anything on a GPU. *(The GPU since: §13. Draft
trees still refuse a table.)*

## 13. Stage 1, measured

Stage 1 is built as §10 describes it, on `main` at #128, and was held against the three gates of §11 on a DGX
Spark (GB10, `sm_121a`, CUDA 13.0, nvcc 13.0.88) on 2026-12-23. The machine was shared with other work that
built and measured on it, the load average was between 2 and 21, and the SM clock moved between 1,930 and
2,470 MHz. So every comparison below is of runs taken by turns, and what I give is the median of the
ratios of neighbours with the lowest and the highest, not a difference of two averages. `[MEASURED]` is a run
on that GPU; the other tags are those of the head of this document.

**Verdict: go.** Every gate of Stage 1 is met, so the decision is accepted for Stage 2. Arenas stay what the
engine uses until Stage 2 has met its own gate.

| Gate of §11 | Result | |
|---|---|---|
| Flat: the existing suites pass | the device suite of `sparkplug-cuda`, 30 binaries: 221 passed, none failed, 21 ignored (the 20 of `main` and the timing aid of §13.4) `[MEASURED]`; the CPU tests of `sparkplug-core`, `sparkplug-cuda`, `sparkplug-cli` and `sparkplug-server` pass `[MEASURED-CPU]`. Tests are as they were but for the size of a slot record and the ABI version where one had them as a number | met |
| Flat: the bits | 70 hashes of stored rows, keys, `sel` and K12's output from ten scripts of launches are the same from `main`'s kernels and from these, twice each `[MEASURED]` (§13.3) | met |
| Flat: step time and prefill within the run-to-run spread | six pairs of engines by turns, this build against `main`: step time −0.26% at c1, −0.90% at c8, cold prefill −1.48% and −0.55%, each inside what `main` differs from itself (§13.5) `[MEASURED]` | met |
| Paged equals flat, bit for bit | in order and shuffled, below and above the top-k, across page boundaries, one slot and three in a step program, a page that is not mapped; six broken kernels each turn tests red (§13.3) `[MEASURED]` | met |
| Cost: a step through a table in order at most 0.5% slower at c1 and c8 | −0.01% at c1 (95% interval of the median −0.23% to +0.25%), −0.05% at c8 (−0.78% to +0.35%), 48 rounds in one engine (§13.5) `[MEASURED]` | met |
| Cost: prefill at most 1% slower | +0.32% at 5,960 tokens (−0.16% to +0.82%), +0.19% at 8,139 (−0.23% to +0.56%), the same 48 rounds (§13.5) `[MEASURED]` | met |
| `build.rs` finds no `ULEA` hazard | none, with the check running (§13.2) `[MEASURED-CPU]` | met |
| `k_dsa_scan` keeps its blocks per SM | 4 and 3 by registers before and after, 2 with the served model's shared memory before and after (§13.2) `[MEASURED-CPU]` | met |

The translation one chunk ahead in K12 (§10.5) was not tried: the gate did not ask for it.

### 13.1 What was built, against §10

The lines of §10 are those of an older commit. Cold prefill (#121) and memory on demand (#125, #128) have
landed since; the places are the same ones, and both claims of §10 still hold: `kv_rows` and `index_keys` occur
in `sparkplug_cuda.h` and `k11_dsa.cu` and in no other file under `kernels/`, and an item of the scan is a span
of 256 or 128 positions that begins at a multiple of the span, so it lies inside one page.

- **The helper** is §10.1's, word for word. **The append** is §10.2's. **K12** is §10.3's in both kernels,
  through one small function (`smqa_row`) that also gives −1 for a record at or past 2<sup>31</sup>.
- **The scan at a page that is not mapped.** §10.2 did not say. The positions of such an item that a row may
  see score −∞ and no key is read, so a selection takes none of them while it has the top-k among the others.
  A selection can still name one (a row that sees no more positions than the top-k takes them all); K12 reads
  no row for it.
- **The reference backend refuses what the device declines.** `reference/k11.rs` and `k12.rs` take the table
  from the record and call `reference/paged.rs`, which returns an error for a position in a page that is not
  mapped. The device stores nothing and reads nothing there. The device tests therefore hold that case to what
  a slot without a table computes, not to the reference.
- **Draft trees are not paged.** No kernel on the device builds a tree; `reference/tree.rs` refuses a record
  that has a table. Committing rows of a window (`SPK_ROWS_COMMIT`) goes through the same three places as
  everything else.
- **Of §10.4** only the ABI, its mirror and the reference kernels are built. The page copy, the shadow, the
  guard, and the SSD tier's strips belong to a pool and are Stage 2's.
- **Who gives a table.** `testing::PageTabledPool` puts itself around a pool and adds one table, in order or
  shuffled, to every slot record. Nothing else does. For the timing of §13.5 the command line can put that pool
  around a loaded model's (it could: Stage 2 has taken the variable out): `SPARKPLUG_TEST_KV_PAGE_TABLE=in-order`,
  or `in-order@FILE` for the requests that are admitted while FILE exists. It is an environment variable and no option, it says so in the log when it
  is set, and it knows no other order: a shuffled table over arenas would move rows away from where the tier
  and a fork copy them by position.

### 13.2 The build

Registers a thread, from `tools/kernel_lab/report.py` `[MEASURED-CPU]`:

| Kernel | `main` | Stage 1 | Blocks an SM by registers | Why |
|---|---:|---:|---|---|
| `k_dsa_append` | 64 | 64 | | |
| `k_dsa_scan<1>` | 63 | 64 | 4 → 4 | the branch for a page that is not mapped |
| `k_dsa_scan<2>`, `<3>` | 64, 63 | 64, 63 | 4 | |
| `k_dsa_scan<4>` | 80 | 78 | 3 → 3 | what the compiler makes of the instance with that branch in it |
| `k_dsa_select` | 62 | 62 | | |
| `k_smqa` | 128 | 128 | 2 | |
| `k_smqa_tc` | 126 | 127 | 2 → 2 | the table's pointer in warp 0 |
| `k_smqa_merge` | 64 | 64 | 4 | |

An SM counts registers in eights (`tools/kernel_lab/limits.py`), so no count changes. With the shared memory
of the served geometry each of the scan's instances and both K12 kernels have 2 blocks an SM, before and after.
No kernel spills, none has a larger stack. Those three lines are all that `tools/kernel_lab/budget.json`
changed by, and `report.py --check` passes over 129 kernels. The release build runs the SASS check of
`build.rs` (it is not skipped) and it finds no hazard.

### 13.3 The bits

`crates/sparkplug-cuda/tests/paged.rs`, five tests on the device `[MEASURED]`. One script of launches runs on
slots with an arena each and no table, on the same arenas through a table in order, and on one pool that all
slots share through shuffled tables. Every stored KV row and key, read back in the order of positions, the
head weights, `sel` and K12's output are compared byte for byte.

- Three geometries, which between them run all four instances of the scan and both K12 kernels: the served
  model's (top-k 2,048, a span of a page, K12 on the tensor core), one with a head dimension of two scale
  groups and a top-k of 300, and one with keys so wide that a page is two spans.
- Prefill passes that end below and above the top-k; a window of a step that begins two positions before a
  page ends; step programs over three slots of different lengths, with windows of two and of three rows.
- A page that is not mapped: nothing is written to the pool, a step's selection is the top-k of the other
  positions, and K12's output is that of a slot without a table whose selection names nothing of the page.
- The device against the reference through a shuffled table: rows, keys, head weights and `sel` equal, K12
  within 1e-4 as §9.5 says, and K12 through the table equal to K12 without it.
- An engine on the fixture model, four requests side by side with and without drafts, emits over slots with a
  table in order and with a shuffled one the tokens it emits over slots without.

**Do the tests see a wrong kernel?** Six builds, each with one fault `[MEASURED]`: the append, the scan and K12
each ignoring the table, and each of the three treating a page that is not mapped as page 0. The first three
turn all five tests red; the other three turn exactly the test of the unmapped page red; the build without a
fault passes. On the CPU, the test of the reference fails when either of its two kernels stops asking the
record for its table `[MEASURED-CPU]`.

**Flat against `main`.** The tests above compare this build with itself. So a copy of the scripts without
tables ran on `main`'s kernels and on these: ten scripts over the three geometries, seven arrays each (rows,
keys, head weights, `x_ln`, `sel`, K12's output before and after the merge), hashed. All 70 hashes are equal,
in two runs of each build `[MEASURED]`. In the timings of §13.5 the stream at c1 and the eight streams at c8
on the bench prompt have the same text from `main` and from this build in all six pairs, and with and
without a table in order in every round `[MEASURED]`.

### 13.4 The cost, kernel by kernel

The ignored test `time_k11_and_k12_through_a_table` launches K11's append, K11's scan with its selection, and
K12 on one KV layer of the served geometry, a window of three rows a slot, 16 launches a turn, the three
layouts by turns for 31 turns. Lengths of 4,096, 16,384, 65,536, 262,144 and 524,288 positions, one slot and
eight, two runs of each. A run's figure is the median over its turns of the ratio to the flat launch beside
it; below is the median of the ten runs' figures and the lowest and highest of them `[MEASURED]`.

| Kernel | Slots | Flat, µs | Table in order | Shuffled table over a pool |
|---|---:|---:|---|---|
| K11 append | 1 | 10.5 | ×1.0118 (1.0045 to 1.0203), +0.1 µs | ×1.0177 (1.0056 to 1.0228) |
| K11 append | 8 | 18.1 | ×1.0139 (1.0019 to 1.0191), +0.3 µs | ×1.0100 (1.0026 to 1.0145) |
| K11 scan and selection | 1 | 19.4 at 4,096 to 1,771 at 524,288 | ×1.0057 (0.9902 to 1.0122) | ×1.0067 (0.9934 to 1.0120) |
| K11 scan and selection | 8 | 55.0 to 5,125 | ×1.0010 (0.9945 to 1.0042) | ×1.0021 (0.9894 to 1.0062) |
| K12 | 1 | 20.6 to 29.1 | ×1.0135 (1.0039 to 1.0356), +0.35 µs | ×1.0148 (0.9772 to 1.0273) |
| K12 | 8 | 267 to 294 | ×1.0003 (0.9817 to 1.0534) | ×1.0071 (0.9897 to 1.0265) |

The append and K12 for one slot pay about one percent of a launch that takes 10 to 30 µs; the scan, where a
long context spends its time, pays nothing I can tell from its spread, at 524,288 positions as at 4,096. A
shuffled table costs what a table in order costs. Put together for a step of the served model, nine KV layers
with the bench prompt at c1: 9 × (0.1 + 0.2 + 0.35) µs, about 6 µs of a step of 18 ms, 0.03%
`[ESTIMATE: the three medians above, the scan's at 19 to 54 µs]`. That is below what a step can show, and
§13.5 agrees.

### 13.5 The cost, in the served model

NemoChonk-Nano, 95B, served by `sparkplug serve --max-concurrency 8`; decode by `prod-bench decode` at
concurrency 1 and 8 with the bench prompt of 5,633 tokens (at c8 every stream has that same prompt, which
flatters the rate and is the same on both sides), step time from `/metrics`; cold prefill by `sparkplug bench
--suite prefill`, prompts of 5,960 and 8,139 tokens that the engine has not seen, time to the first token.
Positive is slower.

**`main` against this build, no table.** One engine a run, `main` and this build by turns, six pairs (the
first was the trial of the protocol; I count it) `[MEASURED]`:

| | Median of the six pairs | Lowest, highest | `main` against itself, range of its six runs |
|---|---:|---|---:|
| step time, c1 | −0.26% | −1.44%, +3.78% | 3.3% |
| step time, c8 | −0.90% | −5.13%, +2.27% | 8.0% |
| step time, c8, eight different prompts | −0.69% | −1.84%, +0.15% | 2.9% |
| cold prefill, 5,960 tokens, median of 5 | −1.48% | −6.11%, +13.70% | 7.8% |
| cold prefill, 8,139 tokens, median of 5 | −0.55% | −12.76%, +2.72% | 13.4% |

`main` gave 109.2 to 112.8 tok/s at c1 and 494 to 533 at c8; this build 107.8 to 112.8 and 498 to 545. Two
engines started one after the other differ by more than the two builds do. That is why the table could not be
judged this way.

**With a table in order against without, in one engine.** One engine with the file switch of §13.1; a round is
a c1 pass, a c8 pass and the two prefill prompts without a table and the same with one, and which comes first
changes every round. Six rounds a hold of the GPU. I had planned four holds, found the interval of the first
three too wide to judge half a percent, and added four more: 48 rounds, all of them below `[MEASURED]`. The
interval is the pair of order statistics that holds the median of the 48 ratios with 95%.

| | Without a table, median | With a table in order, median | Median of the 48 ratios | 95% interval of that median | Quartiles of the ratios |
|---|---:|---:|---:|---|---|
| step time, c1 | 18.218 ms | 18.251 ms | −0.01% | −0.23% to +0.25% | −0.66% to +0.60% |
| step time, c8 | 24.990 ms | 24.996 ms | −0.05% | −0.78% to +0.35% | −1.12% to +1.37% |
| decode rate, c1 | 111.11 tok/s | 110.87 tok/s | +0.01% in time | −0.26% to +0.29% | −0.61% to +0.67% |
| decode rate, c8 | 532.8 tok/s | 533.6 tok/s | −0.06% in time | −0.86% to +0.33% | −1.28% to +1.10% |
| cold prefill, 5,960 tokens | 1,400.2 ms | 1,406.4 ms | +0.32% | −0.16% to +0.82% | −0.44% to +1.80% |
| cold prefill, 8,139 tokens | 1,915.7 ms | 1,920.5 ms | +0.19% | −0.23% to +0.56% | −1.03% to +0.94% |

The medians of the single holds lie between −0.35% and +1.67% at c1, −1.44% and +0.87% at c8, and −7.44% and
+1.77% for prefill: six rounds on this machine do not judge half a percent. Nor do 24: at c8 the planned four
holds alone say −0.89% (−1.29% to −0.04%) and the four I added +0.47% (−0.06% to +1.79%), for prefill −0.15%
and −0.13% against +0.59% and +0.39%. The two halves miss zero on opposite sides, so what is left is the
machine and not the table; the gate is judged on all 48, and §13.4 gives the size to expect, a few µs a step.
The SM clock was between 1,930 and 2,463 MHz and the load average between 2 and 21. The texts are the same
with and without a table in every round. At c8 with eight different prompts I have four rounds, +0.53% in step
time between −1.74% and +2.17%, which says nothing either way.

**Was the table there?** A table in order changes no bit, so the texts cannot say. Three things do: the
engine test of §13.3 goes red when a kernel ignores the table, so a record's table reaches the kernels through
an engine; the pool that test uses is the one the switch puts around the served model's, and a unit test of
`state.rs` holds the switch to its file `[MEASURED-CPU]`; and the server's log has the line that says the
switch is on.

### 13.6 What Stage 2 has to know

- **A slot record's table is read once a launch, from the record.** The host may change a slot's table between
  launches and not during one. Nothing on the device caches a translation.
- **An unmapped page inside a slot's length is a fault of the host, not a state.** The device makes it
  harmless (no write, no read); the reference refuses it. Stage 2 should keep it that way: admission maps a
  prompt's pages before the launch (§6).
- **The host-side readers by position are untouched**: the shadow, the guard, the RAM and SSD tiers, forks
  and the draft trees of the reference. They are right for arenas and for a table in order, and wrong for any
  other table. They are the work of §10.4.
- **`SPARKPLUG_TEST_KV_PAGE_TABLE` is a measuring aid.** Stage 2 has `--kv-pool` and should take the variable
  out with the last measurement that needs it. *(It has.)*
- **The step-time gate needs one engine.** Two engines differ by 3 to 8% from run to run on a shared machine;
  the same engine with and without a table by turns resolves a few tenths of a percent.

**A finding that is not of this change.** At c8 with eight different prompts one stream sometimes leaves the
text it has alone, in `main` as in this build: when the prompts of 4,973 and 5,295 tokens are prefilled cold
at the same time, one of the two can differ from its solo text from a fixed character on (13 of 21 trials on
`main`, 19 of 24 on this build; never in two other pairs of prompts, and never for one cold prompt beside
streams that decode). The six solo texts and the two deviating ones have the same hashes on both builds
`[MEASURED]`. It is G-I1 that this touches. It was there before this change, a table has no part in it, and I
have not found its cause; it wants a change of its own.

## 14. Stage 2, built and measured

`serve --kv-pool POSITIONS`, off by default. The answers are the same to the last digit of their log-probabilities, the memory is what §2 computed, and
the medians of a step and of a prefill are within a tenth of a percent of those with arenas. The gates are met, with two remarks. At c8 the 95% interval of the
step time ends at +0.84%, above the limit of 0.5%, so there the gate is met by the median and not by the interval.
The soak of thirty minutes ran on the CPU; on the device it was two minutes.

| Gate of §11 | Result | |
|---|---|---|
| Every test of `state.rs` and its oracle passes with the pool on | every test that opens a pool runs a second time over pages, the oracle has a round of its own over shared pools (§14.2) `[MEASURED-CPU]` | met |
| G-X1 passes with it | every isolation case again with one pool for all slots, 1 to 16 slots (§14.2) `[MEASURED-CPU]` | met |
| The guard sees no write into a page with a count above 1, with drafts on | none in those cases, which run with the guard and with drafts; a planted launch with another slot's record is found (§14.2) `[MEASURED-CPU]` | met |
| A fork of `n` positions copies at most one page, counted | the oracle asserts it at every admission: 1,173 pages for 10,899 requests `[MEASURED-CPU]`; 16 pages for 16 requests that go on from another's prefix, on the device (§14.3) `[MEASURED]` | met |
| Eight slots at a limit of 524,288 start in 11.6 GiB of KV with a pool of 2,097,152 | 12,457,082,880 B, 11.60 GiB, on the device with the served model (§14.5) `[MEASURED]` | met |
| A soak of 30 minutes ends with free + used = total and no page that no table names | 1,800 s of load, 122 free + 70 used = 192, all 70 named by a conversation (§14.2) `[MEASURED-CPU]`; two minutes with the served model, 172 + 84 = 256, all 84 named (§14.3) `[MEASURED]` | met on the CPU; on the GPU for two minutes, not for 30 |
| The step time is that of Stage 1; the pool at most 0.5% slower a step at c1 and c8, and at most 1% slower in prefill | step +0.06% (−0.16% to +0.35%) at c1 and +0.05% (−1.09% to +0.84%) at c8; prefill −0.03% (−0.20% to +0.33%) and +0.08% (−0.22% to +0.28%); medians of 32 rounds in one engine with their 95% intervals (§14.4) `[MEASURED]` | met by the medians; the intervals at c1 and in prefill lie within the limits, the one at c8 ends above its limit, below 1% |
| *(not in §11)* Without the flag nothing changes | 4 pairs against the build before: step +0.16% at c1, +0.28% at c8, prefill −0.04% and +0.08%; the same texts, the same memory, the same kernels (§14.4) `[MEASURED]` | met |
| *(not in §11)* Greedy answers of the served model equal with and without the pool, in text and log-probabilities | alone, 8 and 16 at once, from common prefixes and after conversations were given up: 49 of 49 in a large pool and in a small one; 32 of 32 through four slots; 26 of 26 about pictures; random groups, 140 of 140, and 40 of 40 with experts at 4 bits (§14.3) `[MEASURED]` | met |

### 14.1 What was built, against §5 to §8

- **The pool** (`state/shared.rs`, inside `HostStatePool`). All KV rows and indexer keys are one allocation for each of
  the eighteen arrays, a slot is a table, and `PagedPool` of Stage 0 says who has which page. Without the flag a slot
  has its arena and the code takes the path it took.
- **The copy is made at admission**, in `acquire`, not at the first write: the end page of a shared prefix is copied
  before the request's first launch, with `Backend::copy` in eighteen runs. §10.4 has a kernel for it; I did not write
  one, because a copy is once a request and the runs are what a fork does today. No kernel was changed.
- **A conversation that loses its slot is published** with its checkpoints: the pages stay, named by a table that no slot
  has, and the records of its GDP states stay where they are. Nothing is copied. A request finds it as it finds what the
  RAM tier has, and resumes from it by naming its pages. What it has behind its last checkpoint goes with the slot. There can
  be as many such conversations as `--checkpoint-budget` has checkpoints, and no more than the pool has pages. A lookup goes
  through the checkpoints once for all of them.
- **Who goes first.** §6 has the worth of the RAM tier for published prefixes and the last use for idle slots. I use one
  order for both: what a request said about keeping its state (`prompt_cache_retention`, `x_cache_priority`), and
  otherwise the last use. A published conversation and an idle slot are the same thing to a client, and two orders
  would let a conversation that asked to stay go before one that did not. A conversation whose pages others name
  frees nothing, and is passed by.
- **The reservation** is §6's: the prompt and one position, less what is shared, one page for the copy, and a quantum of
  16 pages, no more than the context allows. It is made after everything else that can fail.
- **Waiting.** The request whose turn it is keeps it, and nobody behind it starts. If nobody runs and there are still too
  few pages, which a prompt that the pool can hold does not come to, the request ends with 429 `memory_full` and
  does not wait for ever.
- **The context limit is never longer than the pool.** With `--kv-pool` below `--max-context` the pool's size is the limit,
  so a prompt that could never fit gets the 400 of a prompt that is too long.
- **The guard** knows a page's owner from the tables: a launch that writes into a page that its slot's table does not
  name, or that another table names too, is refused (`reference/guard.rs`).
- **Pictures** (`--vision`) need nothing of their own. A picture's place in the prompt is a run of marks that the prefix tree
  compares like tokens, its rows are KV rows like others, and a prefix with a picture in it is shared, published and resumed
  from by its pages. The encoder and what it has made stay outside the pool, and the memory plan counts both.
- **What is seen of it.** `/metrics` has the pages (`kv_pool_*`), and so has the live page of `serve --dashboard`: its memory list has the
  pool once, with the pages in use, and it names a wait for pages as the reason of a queue.
- **What does not go with it** is refused at the start with exit code 2, by `serve` and by `doctor`: `--on-demand-kv`, which
  gives each slot memory of its own; `--ssd-cache`, whose strips are read by position until Stage 3; and models whose
  kernels read no page table. The RAM tier works, and copies rows through the table as §8 says.

### 14.2 On the CPU

All of this ran on the CPU `[MEASURED-CPU]`.

- **The tests of the state pool, over pages.** Every test of `state.rs` that opens a pool runs a second time with one
  shared pool in place of the arenas, and so does its oracle. In the default 300 random histories the oracle sees 10,899
  requests, of which 4,424 wait for pages; 4,019 conversations given up; 565 requests that resume from a conversation
  without a slot; 1,173 copies of a page; and 10 answers that end because the pool does. Every restore is the longest
  prefix there is and byte for byte a cold run, and after every step each page is free or is named as often as its count
  says. A thousand further histories with other seeds passed too.
- **What was lost, and why.** The counts of tokens that a request found lost (`state/loss.rs`) are the same over pages, and a
  conversation counts as lost when its pages are given up, not when its slot goes.
- **Who starts and who goes, against a model.** `who_starts_and_who_goes_is_what_the_model_says` holds the pool to a
  small model that has no pages, only lengths and counts: 5,238 requests waited, 1,155 ended for want of a page, 10,256
  conversations were given up and 3,264 taken up again, each as the model said.
- **Tenants (G-X1).** Every case of `sparkplug-models/tests/isolation.rs` also runs with one pool for all slots, with drafts and
  with the guard on. Seven sets of cases with 1, 4, 8 and 16 slots give up 18 to 62 conversations each, let up to 57
  requests wait and copy up to 16 pages for up to 31 forks, never more pages than forks. No write went into a page that
  another table names, and a launch with another slot's record is found with a pool as it is without.
- **The engine.** Six tests on the toy model: a request without pages waits and keeps its turn; one that is cancelled while it
  waits lets the next begin; a prompt longer than the pool is refused with a 400; an answer ends with `length` where the pool
  does; a program that reads no table gets no pool; and whoever asks a small pool for much gets an answer.
- **Pictures.** All cases of `sparkplug-models/tests/pictures.rs` also run with one pool for all slots. Four more ask what only a
  pool can get wrong: three questions at once about one picture that lies across the end of a page have its pages once
  between them, and every slot reads the rows that it would have written alone; a conversation with a picture goes on from its
  pages and its last checkpoint after another one with a picture of the same size at the same place had its slot, and begins
  again where the pool has no room for both; nine requests with two pictures each wait for pages in four slots, with passes
  that end inside a picture, and answer as they do alone; and a hint keeps the pages of a picture when the pages run out.
- **What a client sees.** `serve --vision` with a pool encodes two pictures where an arena encodes four, and says the same.
  `doctor` and the server count the pool and the encoder to the same byte. The live page has the pool's pages, and says so
  when a queue waits for them.
- **Do the tests see a wrong pool?** Twenty builds with one fault each. Thirteen are wrong in the pool: a copy not made, a table not written, a
  promise of pages never taken back, the retention hint ignored, checkpoints left with their old owner, and so on. Seven are wrong in what is said of
  it, in the memory plan, in `/metrics` and on the live page. Every one fails a test. The first version of the tests missed one,
  a conversation given up although all its pages belong to running requests as well, so I wrote
  `a_conversation_whose_pages_a_running_request_has_is_not_given_up_for_them`.
- **Thirty minutes of `bench --suite soak`** against a server with 8 slots, a context of 16,384 and a pool of 192 pages, on the
  small test model and the reference backend: 23,207 requests, 2,844 of them cancelled by their client, none failed; 10,285
  conversations given up, 10,154 pages copied, at most 79 pages in use and 63 conversations without a slot. In 930 samples of
  `/metrics` free and used always add up to 192. At the end 70 pages are in use, and conversations without a request
  name all 70. The suite held 17,946 answers against an earlier one to the same request, and none differs.

### 14.3 The answers, on the device

**How the comparison works.** NemoChonk-Nano, greedy, one engine a run. An answer is equal if its text is equal and with it the
log-probability of every token and of the five likeliest tokens beside it, to the last digit that the server writes. Requests that are asked at once
are taken together: a throwaway build holds the queue until the whole group is there. A second run with arenas is the control.

**Conversations.** 16 slots and a context of 32,768, first with an arena for each slot, then with a pool of 524,288 positions, which is as
much memory, then with one of 65,536, an eighth of it. The same 49 answers of 96 tokens each time, one draft a step `[MEASURED]`:

| Scenario | Answers | Pool of 524,288 | Pool of 65,536 |
|---|---:|---|---|
| eight prompts of 2,282 to 4,632 tokens, one after the other, cold | 8 | equal | equal |
| the same eight at once, from the cache | 8 | equal | equal |
| the next turn of each, four alone and four at once | 8 | equal | equal |
| one question about a document, alone, from a prefix of 4,416 tokens | 1 | equal | equal |
| sixteen questions about it at once, from the same prefix | 16 | equal | equal |
| the eight prompts again after eight other long ones | 8 | equal | equal |
| conversations given up for their pages | | 0 | 28 |
| requests that waited for pages | | 0 | 1 |
| pages copied, for 16 requests that go on from another conversation's prefix | | 16 | 16 |

The prefix is 17 pages and a quarter: the sixteen conversations name the 17 together, and each has a copy of the page the
prefix ends in. After the run with the large pool `/metrics` counts 17 shared pages. The second run with arenas gives the same 49 once more, and
the eight prompts give the same alone as at once.

**Conversations that lost their slot.** The eight prompts through four slots: one after the other, again one after the
other, then all at once, and then the next turn of each. With arenas no request finds anything in the cache, because a
slot has gone to four others before its conversation comes back. With a pool of 262,144 every request after the first round
resumes at the end of its prompt, at 2,281 to 4,631 tokens, and the pool never has more than 117 of its 1,024 pages in use,
less than a quarter of what the four arenas of 32,768 take. The 32 answers are equal, and equal to those with 16 slots `[MEASURED]`.

What limits this is not only pages. When the budget of the GDP checkpoints is full, the conversation that goes first gives up
its older checkpoints before others lose any, and keeps the one at its end: its next turn still resumes, the same prompt
asked again does not. In the table above the last eight prompts are cold for that reason even in the large pool, which had
1,617 of its 2,048 pages free (budget 2 GiB). An earlier build found all eight in the cache with a budget of 8 GiB `[MEASURED]`.
*(2026-12-25: that order has changed, [ADR-006](ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md): the older checkpoints of all
conversations go before any of them loses the last one before the end of its prompt. I have not run this table again.)*

**Pictures.** The artifact with the image encoder, 8 slots, a context of 32,768: a conversation about two pictures over four turns, eight questions
about six pictures at once and once more, ten long prompts that take slots and pages, then the conversation again and a question
about two pictures; 26 answers of 160 tokens `[MEASURED]`.

| | Equal to arenas | Conversations given up | Pages copied | Pictures encoded | Tokens found in the cache |
|---|---:|---:|---:|---:|---:|
| arenas | | – | – | 9 | 7,005 |
| pool of 262,144 | 26 of 26 | 0 | 4 | 9 | 7,143 |
| pool of 65,536 | 26 of 26 | 12 | 3 | 9 | 7,005 |
| arenas once more | 26 of 26 | – | – | 9 | 7,005 |

**Groups of requests at once, in one engine.** The throwaway build has arenas and a pool side by side. Each group runs with arenas, with the
pool and with arenas once more, in a drawn order: questions about one document from its prefix, different cold prompts, and next turns, 2 to 16 at
once, with 0, 1 or 2 drafts a step `[MEASURED]`:

| Artifact | Pool | Answers | Conversations given up | Other answer with the pool | Other answer with arenas once more |
|---|---:|---:|---:|---:|---:|
| experts at 2.25 bits, the default | 524,288 | 61 | 0 | 0 | 0 |
| the same | 98,304 | 79 | 37 | 0 | 0 |
| experts at 4 bits | 98,304 | 40 | 0 | 0 | 0 |

With the experts at 4 bits a text could depend on which requests shared its prefill pass, with arenas too (§13.6 has a case). The rows of a pass have become
independent of each other since. I have not measured that again; here both sides have the same requests in the same groups.

**The device tests.** The suite of `sparkplug-cuda`, 33 programs: 257 passed, none failed, 21 ignored `[MEASURED]`. In `tests/paged.rs`,
`an_engine_over_one_pool_emits_the_tokens_of_one_with_arenas` runs the small model for both expert formats, with and without drafts, over a pool of 64
pages and over one of nine, in which requests wait and conversations are given up. The test of the page tables themselves now has a pass of
64 rows too, because K11 scores groups of 32 rows and more with another kernel.

**Two minutes of `bench --suite soak`** against the served model with 8 slots and a pool of 65,536: 1,965 requests, 278 of them
cancelled, none failed; 162 pages copied; in 62 samples free and used always add up to 256, and at the end conversations name all 84 pages in use. 1,762 answers were
held against an earlier one to the same request, and none differs `[MEASURED]`.

### 14.4 The cost

**The pool against arenas, in one engine,** with the default artifact. Two engines differ by more than the gate allows (§13.5). So a throwaway build, which is
not in the tree, had both: twelve slots with an arena of 131,072 each, and a pool of 1,310,720 positions. A file says where the next
request goes while nobody has a slot. A round is, on each side, the bench prompt at c1, eight different prompts at c8, 256 tokens each and
all from the cache, and two cold prompts; which side comes first is drawn, and a round begins after a random pause. Four rounds a hold of the
GPU, 8 holds, 32 rounds, all of them below `[MEASURED]`. Positive is slower with the pool. The interval is the pair of order statistics that
holds the median of the ratios with at least 95%.

| | Arenas, median | Pool, median | Median of the 32 ratios | 95% interval of that median | Quartiles of the ratios |
|---|---:|---:|---:|---|---|
| step time, c1 | 18.141 ms | 18.144 ms | +0.06% | −0.16% to +0.35% | −0.18% to +0.46% |
| step time, c8 | 38.849 ms | 38.839 ms | +0.05% | −1.09% to +0.84% | −1.14% to +1.22% |
| time a token, c1 | 7.976 ms | 7.976 ms | +0.08% | −0.17% to +0.37% | −0.19% to +0.50% |
| time a token of all eight, c8 | 2.577 ms | 2.567 ms | +0.13% | −0.96% to +0.84% | −1.07% to +1.07% |
| cold prefill, about 4,740 tokens | 1,094.378 ms | 1,094.861 ms | −0.03% | −0.20% to +0.33% | −0.36% to +0.51% |
| cold prefill, about 6,450 tokens | 1,460.617 ms | 1,461.608 ms | +0.08% | −0.22% to +0.28% | −0.25% to +0.32% |

The texts are the same on both sides in every round. I had planned sixteen rounds. At c8 they gave +0.43% with an interval from
−0.62% to +1.29%, too wide to say anything about one percent, so I added sixteen more; the table has all of them. The load average at the start of a hold was
between 1.6 and 10.7. The prefill times are those a client sees, so what admission takes is in them.

Four of these 64 passes are more than 10% slower than the median in a part, one with the pool and three with arenas, in three stretches of 3 to 5 seconds. In each of the three
the machine's kernel moved 0.3 to 1.0 million pages of memory, which is what slowed the longer series too (see below).

**A longer series before it.** The build before this one, without the faster prefill that `main` has now, was timed the same way over 108
rounds `[MEASURED]`: step +0.07% (−0.02% to +0.20%) at c1 and −0.11% (−0.66% to +0.53%) at c8, cold prefill +0.06% (−0.05% to +0.17%) and
+0.17% (+0.05% to +0.27%). What the pool does in a step has not changed since. That series is also where the slow stretches below come from.

**Slow stretches.** Thirteen of the 216 passes of that series are more than 10% slower than the median in a part or in all of it,
by up to 195%, in eleven stretches of a second to twenty: eleven passes with the pool, two with arenas. The first nine
stretches were all on the pool's side, which looked like a cost that a median hides, so I looked for their cause, with
a sampler of the kernel's counters and the GPU's clock beside the last 66 of the 108 rounds. In all six stretches it
saw, the machine's kernel was moving memory to make free memory contiguous (its compaction thread, `kcompactd`), up to
1.8 million pages in one of them:

- *No slow part without moved pages.* In those rounds a part of a pass in which the kernel moves fewer than 1,000
  pages a second is at most 7% slower than the median with arenas and 6% with the pool. The cold prompts during which
  it moved more than 20,000 pages lost 3.5 s a million pages with arenas and 4.3 s with the pool (seven and seventeen
  prompts, those of the third point below among them; single ones from 0.6 to 29 s, so the two do not differ in this)
  `[MEASURED]`.
- *The kernel starts by its own clock.* It begins every 33 seconds, counted from about when the engine has loaded, and
  mostly ends within a second. My first 78 rounds had a fixed rhythm too, so the same passes met it in every hold. In
  the last 30 rounds a hold begins with a random pause and the order of the sides is drawn: two slow passes with
  arenas, one with the pool.
- *Arenas slow down as well when I make the kernel move pages,* with a program that asks for large pages beside the
  engine, six rounds: cold prefill +25% and +47% with arenas, +30% and +45% with the pool `[MEASURED]`. The sides do
  not get the same share of the moves, so this says that both are hit, not which one more.
- *Other load slows both alike.* With twelve processes that only copy memory, eight rounds, a step takes 56% longer at
  c1 and 45% at c8 with arenas, 56% and 47% with the pool `[MEASURED]`.

The build before this change, which has no pool, had such a pass too, 14% slower a step at c1 and 29% at c8, in a pair
of runs like those of the next table. What the kernel did in the five stretches before the sampler nobody recorded, and why moved pages
slow the GPU I have not looked into. Without the thirteen rounds that have a slow pass the medians are +0.07% at c1
(−0.03% to +0.19%), −0.21% at c8 (−0.86% to +0.42%), and +0.05% (−0.08% to +0.15%) and +0.13% (+0.04% to +0.25%) for
the two prompts.

Why twelve slots and not eight: a trial with eight had the pool 25% faster a token at c8. Nine conversations do not fit into eight arenas, so
that side read prompts in the middle of the pass, and the pool did not. That is what a pool is for, but it is not what a page table costs.
The rounds above count only if both sides find the same in the cache, which the client checks.

**Without the flag.** One engine a run with twelve slots, the build before this change and this one by turns, 4 pairs, 8 rounds
`[MEASURED]`:

| | Before, median | This build, median | Median of the 8 ratios | Lowest and highest pair |
|---|---:|---:|---:|---|
| step time, c1 | 18.187 ms | 18.219 ms | +0.16% | −0.12% to +0.36% |
| step time, c8 | 39.577 ms | 39.500 ms | +0.28% | −0.68% to +1.46% |
| time a token, c1 | 7.990 ms | 8.008 ms | +0.20% | −0.07% to +0.42% |
| time a token of all eight, c8 | 2.596 ms | 2.588 ms | +0.03% | −0.76% to +1.63% |
| cold prefill, about 4,740 tokens | 1,098.016 ms | 1,099.919 ms | −0.04% | −0.52% to +0.48% |
| cold prefill, about 6,450 tokens | 1,463.583 ms | 1,465.947 ms | +0.08% | −0.39% to +0.49% |

The texts are the same in every round, both builds reserve the same bytes for KV, and no kernel source is different.

**On the host.** With the pool a slot gets an entry in its page table once in 256 tokens, and the few bytes for that are allocated in the step that needs
them. Without the flag a step allocates what it did.

### 14.5 Memory

Four starts of the served model with eight slots, a checkpoint budget of 2 GiB, `kv_reserved` of `/metrics` and the size of
the process on the GPU `[MEASURED]`. The last column is what §2 computed.

| Slots | KV memory | Process on the GPU | §2 |
|---|---:|---:|---:|
| 8 with an arena each, context 131,072 | 6,228,541,440 B | 42,355 MiB | 5.80 GiB |
| 8 in one pool of 1,048,576, context 131,072 | 6,228,541,440 B | 42,355 MiB | 5.80 GiB |
| 8 in one pool of 2,097,152, context 524,288 | 12,457,082,880 B | 48,679 MiB | 11.60 GiB |
| 8 in one pool of 4,194,304, context 524,288 | 24,914,165,760 B | 60,559 MiB | 23.20 GiB |

A pool takes what the same positions take as arenas, and eight slots of 524,288 with an arena each would take what the last row
does. The page tables come on top: 16,384 B for eight slots at 131,072 and 65,536 B at 524,288, both in the memory plan. From
the second row to the third the process grows by 384 MiB more than its KV memory: that is the scratch of a longer context,
which the memory plan has too and which arenas need as well.

### 14.6 What Stage 3 has to know

- **The SSD tier reads and writes strips by position**, and is refused beside a pool. The RAM tier shows the way: it moves
  its frames through the slot's table, in runs that end at a page boundary (`state/arena.rs`, `Rows::runs`).
- **The RAM tier still copies.** With a pool, a conversation that lost its slot already is what §8 wants a published prefix
  to be, so what is left for the tier is the prefix whose pages were given up. Its rows can go once that order is
  settled.
- **The native window is opt-in.** For a hybrid artifact that declares it, `--max-context 1048576 --kv-pool 2097152`
  allows one conversation to use up to 1,048,576 positions. A smaller pool bounds the window by its whole pages.
  Private slots and artifacts with no declared limit retain the 524,288 cap. At fixed pool size, going from 524,288
  to 1,048,576 leaves KV bytes unchanged. The extra device tables cost 8 × (4,096 − 2,048) × 4 = 65,536 B for
  eight slots and score scratch grows by 256 × 524,288 × 4 = 512 MiB [ESTIMATE].
- **The quantum of 16 pages is a guess that no measurement has touched.** It decides how many requests start in a small
  pool, and how many answers end early in it.
- **Draft trees refuse a table** (`reference/tree.rs`); the engine starts none.

## Considered options

| Option | Why not |
|---|---|
| Keep arenas, lower `--slots` for long contexts | What ARCHITECTURE.md §6 says today. It trades conversations for context one to one, and a context of 1,048,576 is 5.80 GiB a slot whatever it holds |
| Arenas whose memory comes as positions are written | Memory follows use, and no kernel changes, so it can come first and does not exclude this. But nothing is shared: a fork and the tier still copy, and a slot's address range is still that of the longest context |
| A page table per layer | Nine tables and nine counts for rows that are always written together. Nothing more is shared |
| Pages of 64 positions | §3: four pieces a scan item |
| Pages for GDP states too | §8: nothing to share |
| Copy the whole shared prefix on the first write | Today's fork, later |
| **One pool, pages of 256 positions for all layers, a table a slot, copy on write of the last page** | Accepted; `--kv-pool` (§14) |

## Consequences

- **Good:** memory for KV follows the positions that are held. Eight slots can have a limit of 524,288 or
  1,048,576 in a pool chosen by the operator; a prefix that many requests share is there once; a fork, a save
  and a restore copy one page at most where they copy the prefix today.
- **Bad:** one more load on the path of every KV address, in the two kernels a long context spends its time
  in. It is unmeasured *(measured since, §13.4 and §13.5: about one percent of the two short launches, nothing
  in the scan, and nothing a step or a prefill shows)*. Running out of pages is a new way for a request to end
  (§6). A slot's rows are no longer one stretch of memory, so every host-side reader of rows goes through a table (§10.4), and a
  debugger sees pages.
- **Neutral:** the file formats, the names of the SSD tier, the prefix tree and the GDP checkpoints do not
  change. Other models keep flat slots.
- **Open:** whether the tier's worth is the right order for giving published prefixes back when the cost of
  keeping one is pages and no longer copies; the size of the decode quantum; whether a default pool should be
  sized from the machine's memory. None of them blocks Stage 1. *(Stage 2 gives idle slots and published conversations back
  in one order, by what requests asked for and then by last use, §14.1. The other two are still open.)*

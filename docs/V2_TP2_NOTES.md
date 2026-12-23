# V2 TP = 2 notes: rank views, collectives, CPU parity and the step on one time axis

Status of the CPU side of TP = 2 ([ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md), [ROADMAP.md](ROADMAP.md)
§11 track 1) as implemented in `crates/sparkplug-tp`, 2026-12-21. Updated on 2026-12-22 (branch
`feat/w6-tp2-dataplane`) with the whole step of the tiny fixture on two ranks (§4.5), the step on measured
kernel times (§5.8) and two more corrections (§6), and on 2026-12-23 with the loss of the link in the middle
of a generation (§4.6), a seal on every message (§3.1) and the two corrections that came of them; ADR-009
itself has all of them now.
Everything below was computed or tested on the CPU of Spark A. **This work ran no kernel on a GPU, used no
link and measured nothing on two Sparks**: the ConnectX-7 is still not enumerated on Spark A (ADR-009,
"Context"). §5.8 starts from kernel times that the GPU lane measured. The crate still depends on `libc`
alone, links neither `libibverbs` nor `libnccl`, and nothing in the engine depends on it. The transports
between processes, TCP and RDMA WRITE, have their own document: [V2_RDMA_TRANSPORT.md](V2_RDMA_TRANSPORT.md).

**Tags.** As in [SPEC.md](SPEC.md), with four readings that matter here:

| Tag | In this document |
|---|---|
| `[ROOFLINE]` | the step model of SPEC.md §4.1, `bytes ÷ 225 GB/s + launches × 2.5 µs`, with bytes computed to the byte from the tensor table of [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §8.4. A bound, not a build: M1 measures 16.4 ms per K = 0 step where this model says 15.14 ms |
| `[ESTIMATE]` | a roofline plus the link of ADR-009: 8.7 µs one way for a write and its flag, 98 Gb/s on one rail, no loss — all three `[ASSUMPTION]` until gate G-T1. **Every TP = 2 step time and every TP = 2 tok/s figure below is an `[ESTIMATE]`** |
| `[MEASURED: test]`, `[MEASURED-CPU: test]` | the result of a CPU test of this crate, as ADR-009 uses the tag: bits, counts and bounds, never times. With a date instead of a test: one run that no test repeats |
| `[MEASURED: GPU lane]` | a time on Spark A's GB10, taken by the lane that owns the GPU and copied here (§5.8) |

**Words.** The brief for this work used the vocabulary of other stacks; this document uses the
repository's ([GLOSSARY.md](GLOSSARY.md)):

| Elsewhere | Here | Note |
|---|---|---|
| sharding plan, shard | rank-view plan, rank view | nothing is cut out of the artifact: both ranks map the same complete `.splug` |
| column-parallel linear (Megatron `ColumnParallelLinear`) | **row split** | the output rows of `W[N, K]` are divided; a row is one rank's sum |
| row-parallel linear (Megatron `RowParallelLinear`) | **column split** | the input columns are divided; two partial sums meet in an all-reduce |
| vocab-parallel head | the head split by rows | the lower token ids on rank 0 |
| tensor-parallel / expert-parallel MoE | hidden split / whole experts per rank | §2.2 |
| sync point, barrier | exchange point | |

**What was found, in short.**

1. The plan recomputes the ledger of ADR-009 from the tensor table: 4,049.7 MB per K = 2 step at TP = 1,
   to the byte. A rank streams 2,149.4 MB, not 2,147.7 (the rescore cannot be halved without an exchange),
   and 2,181.6 MB in whole 128-byte lines (§2.5).
2. Two banks per exchange point turn ADR-009's reuse rule from a property of the whole step graph into a
   property of one exchange point. All-reduce, reduce-scatter and all-gather are one state machine (§3).
3. Two ranks reproduce **bit for bit** the single-rank computation that forms every cut sum as (rank 0's
   part) + (rank 1's part). Against the orders a TP = 1 engine uses today they differ by rounding only,
   inside a proven bound, and the consuming K02 turns that into a different BF16 value for about one value
   in 2,000 to 30,000. With changes of summation order at TP = 1, the first of them a pairwise instead of
   a left-to-right reduction of K03's column ranges, TP = 2 against TP = 1 becomes an exact comparison (§4).
4. On one time axis, ADR-009's schedule gives 12.22 ms and 175.4 tok/s at c1, K = 2 (its first version:
   12.18 ms, 175.9). Reordering the launches inside a latent MoE block hides 60 of the 111 exchanges behind work the
   rank has anyway: **11.59 ms, 184.9 tok/s, × 1.67 over one Spark instead of × 1.58**, and break-even
   moves from 72.6 µs to 115.3 µs of base time per exchange (§5.2, §5.3).
5. Two ranks in lock-step move at the **mean** of their work, not at the pace of the slower one, while
   they are less than one link time apart. That prices kernel jitter, a slower Spark and the imbalance of
   whole-expert splits (§5.4).
6. Whole experts dealt out alternately from the step's own routes — possible because both ranks run the
   router — are 0.135 ms per step faster than the hidden split of ADR-009, because they avoid its
   half-used scale lines (§2.2, §5.5).
7. **The whole decode step of the engine's tiny fixture runs on two ranks**, over the in-process fabric,
   TCP and the RDMA data plane on mock adapters. It is bit for bit one rank that adds in rank-root order,
   and it emits the engine's tokens in all 80 generations of 256 tokens. That needs a change to ADR-009:
   the exchange behind a latent MoE has to carry two sums. With one, a *correct* TP = 2 keeps the engine's
   256 tokens on only 14 of 32 prompts (§4.5).
8. **On the measured kernel times of today's engine** a second Spark would take c1 at K = 2 from 111–117 to
   185–191 tok/s `[ESTIMATE]`. G-T3 then holds, but only on the engine's two lanes. For eight streams two
   Sparks as one engine would make about 6% more than two engines at e9a437f, and G-T4 asks for 15% (§5.8).
9. **A generation outlives the link.** Rank 0 finishes it with the engine's tokens, wherever the link is cut:
   in front of every message of two generations of the fixture, and once in each of the 80. ADR-009's bound
   of 127 replayed tokens needs a rule that it did not have: a mirror that is late is a fault (§4.6).
   A damaged message, and two ranks that no longer compute the same, now end the same way and not in other
   tokens: every message has a seal (§3.1).
10. Sixteen points at which ADR-009 had to change or say more are listed in §6.

## 1. What exists

| Module | What | Tests |
|---|---|---:|
| `src/rankview.rs` | the rank-view plan: every tensor role of the artifact with its split, the rows and columns of each rank, the step ledger (streamed bytes per stage at TP = 1 and per rank, exact and in whole lines), launches, exchange points (as ADR-009 first had them, and as the engine's roundings need them), the state partition, resident memory per rank, a digest; NemoChonk-Nano and the tiny fixture | 22 |
| `src/collective.rs` | `Collectives`: all-reduce, reduce-scatter and all-gather of two ranks, double-buffered, as `post` / `poll` / `wait` over any `Transport`, with or without a seal on every message | 14 |
| `src/seal.rs` | the seal on a message: a checksum of it, and a witness of what both ranks must have computed alike (§3.1) | 5 |
| `src/simlink.rs` | `SimFabric`: a two-rank loopback `Transport` in virtual time (picoseconds), one FIFO rail per direction | 7 |
| `src/rankops.rs` | the CPU reference of what a rank view cuts, on one rank and as one rank of two: row and column splits of a projection, the two-matrix feed-forward network, the latent MoE (router, dispatch, three expert splits, combine), a recurrent-state mixer cut by head, the head with its candidate merge, a chained tiny model with a greedy sampler | 14 |
| `src/overlap.rs` | the timing simulator: a step as a program of work, posts and waits; a max-plus recurrence and a trace through the real `Collectives`; two schedules; jitter, a slower rank, drawn expert counts, link sensitivity, break-even, gate margins; the tables of ADR-009 | 16 |
| `src/measured.rs` | the same step on measured kernel times: the launches of a K = 2 and a K = 0 step on a GB10, one lane or the engine's two, one Spark or two (§5.8) | 15 |
| `src/step.rs`, `src/fixture.rs`, `src/scalar.rs` | the whole decode step of the engine's tiny fixture on one rank or on one of two: prefill, window, verification, rollback, drafter, with the engine's weights, number formats and roundings (§4.5); rank 0 goes on alone if rank 1 is lost (§4.6) | 8 |
| `src/mirror.rs` | rank 1's half of the recurrent state on rank 0, every 64 tokens: what a request needs to outlive rank 1 (§4.6) | 6 |
| `tests/parity.rs` | two ranks on two threads over the in-process `Fabric` against the single-rank reference, operation by operation | 13 |
| `tests/fixture_step.rs` | the step of the fixture: one rank against values recorded from the engine, two ranks against one | 8 |
| `tests/fixture_fallback.rs` | in the middle of a generation of the fixture the link is lost, a message is damaged, or the two ranks part: rank 0 against one rank that never had a peer, and against the engine's tokens (§4.6) | 14 (15 with `rdma`) |
| `examples/tp2_report.rs` | prints the tables of this document and of ADR-009, but for those of §4.5 and §4.6 and the kernel rates of §5.8, which are test results | — |

The other modules — `dl`, `provider`, `transport`, `allreduce`, `session`, `projection`, and what belongs
to the transports and their benchmark — are described in ADR-009 and in V2_RDMA_TRANSPORT.md.

```
cargo test -p sparkplug-tp --locked                         # 257 tests
cargo test -p sparkplug-tp --features rdma --locked         # 308: also the RDMA data plane, on mock adapters
cargo clippy -p sparkplug-tp --all-targets --locked -- -D warnings
cargo run --release -p sparkplug-tp --example tp2_report    # a few seconds; the numbers below
```

Figures that the tests pin are quoted with the test's name; the rest is the report's output.

## 2. The rank-view plan

`Plan::new(geometry, moe_split)` is a pure function of the model's geometry (`params.json`): no file is
read and no state is kept, so both ranks derive the same plan. `Plan::digest()` (FNV-1a over the canonical
description, `8eb5634589238883` for ADR-009's split) is meant for the handshake, next to `payload_blake3`:
two builds that would cut a tensor differently must never exchange.

### 2.1 Every tensor role and its split

A matrix `y = W·x`, `W[N, K]`, is cut by output rows (whole 16-row tiles, and whole heads where rows belong
to heads), by input columns (the first or second half of each tile's lines), or not at all.

| Role | Instances | Shape | Split | A rank computes | All MB | A rank MB (whole lines) |
|---|---:|---|---|---|---:|---:|
| `gdp.wqkv_gate` | 32 | [18432, 3072] | rows | 12 of 24 heads in each of the q, k, v and gate parts | 1,047.5 | 523.8 |
| `gdp.w_decay_beta`, `gdp.conv1d` | 32 | [96, 3072], [16896, 4] | rows | the same heads | 23.2 | 11.6 |
| `gdp.o_proj` | 32 | [3072, 1536] | columns | the 768 columns of its heads | 87.3 | 43.6 (44.0) |
| `dsa.qkv_proj` | 8 | [4608, 3072] | rows + both | the q rows of 8 of 16 query heads; the 512 k and v rows on both ranks | 116.8 | 64.9 |
| `dsa.o_proj` | 8 | [3072, 4096] | columns | the columns of its query heads | 103.8 | 51.9 |
| `dsa.indexer.wq_b`, `…wk_weights_proj` | 8 | [512, 3072], [132, 3072] | both | the indexer, on both ranks | 19.5 | 19.5 |
| `mlp.w1` / `mlp.w2` | 4 | [12288, 3072] / [3072, 12288] | rows / columns | 6,144 of 12,288 hidden units | 174.6 | 87.3 |
| `moe.gate`, `moe.latent_down` | 28 | [512, 3072], [768, 3072] | both | router and latent projection, on both ranks | 156.2 | 156.2 |
| `moe.latent_up` | 28 | [3072, 768] | columns | 384 of 768 latent values | 68.1 | 34.1 (34.4) |
| `moe.shared.w1` / `.w2` | 28 | [4096, 3072] / [3072, 4096] | rows / columns | 2,048 of 4,096 hidden units | 407.4 | 203.7 |
| `moe.experts` | 28 × 512 | records of 1,769,472 B | hidden | 2,048 of 4,096 hidden units of every expert | 25,367.2 | 12,683.6 (13,388.2) |
| `head.lm` | 1 | [262144, 3072] | rows | token ids 0 … 131,071 on rank 0, the rest on rank 1 | 465.6 | 232.8 |
| `head.q2.codes`, `head.q2.params` | 1 | [262144, 3072] | rows | the same halves | 251.7 | 125.8 |
| `embed.tok` | 1 | [262144, 3072] | both | a few rows per step, by token id | 1,610.6 | 1,610.6 |
| `mtp.*` (drafter) | 1 | | as their trunk roles; `mtp.eagle` [3072, 6144] by columns, `mtp.draft_head` [44800, 3072] by rows, `mtp.moe.experts` hidden | | 1,854.3 | 932.0 (957.2) |
| norms, logits, biases | | | both | widened at load, streamed by no step | 1.2 | 1.2 |

- The inventory is WEIGHT_FORMAT.md §8.4 row by row: 666 tensors, 31,754,837,438 B, and with metadata and
  padding the 31,794,925,568 B of the file `[MEASURED: rankview test
  "the_inventory_is_the_byte_budget_of_the_artifact"]`.
- Rows are head-major, so a rank's rows of `gdp.wqkv_gate` are four ranges: rank 0 computes
  `[0..1536, 3072..7680, 12288..14592, 16896..17664]`, rank 1 the rest. Of `dsa.qkv_proj` rank 0 computes
  `[0..2048, 4096..4608]` and rank 1 `[2048..4608]`: rows 4,096 … 4,607 are the k and v rows.
- The two views of every tensor cover it, and overlap only where the plan says so `[MEASURED:
  "the_two_views_of_every_tensor_cover_it"]`. A geometry whose heads do not halve is refused, not rounded.
- Of the tensors, the graphs of one rank can touch 16,782,443,966 B (52.9%), 17,513,014,912 B counted in
  whole lines (55.2%).

### 2.2 The routed experts, three ways

Both ranks run the router on the same bits (the shortcut read is a K02 result that both hold), so both know
the step's routes before any expert is read. That allows three splits (`MoeSplit`):

| Split | A rank reads | Balance between the ranks | Cost |
|---|---|---|---|
| `Hidden` (tensor-parallel, ADR-009) | of every routed expert: half the rows of W1 and S1, half of every row of W2 and S2 | exact: the same bytes on both | S2 is one 128-byte line per latent row and each rank uses half of it: +49,152 B per expert per rank (5.6%) |
| `ExpertsById` (expert-parallel, even ids on rank 0) | whole experts | binomial: one rank has 1.87 experts more than its half of 22.18 on average (17%) | the imbalance, block after block |
| `ExpertsBalanced` (expert-parallel over the step's routes) | whole experts: the distinct experts of the window in ascending id order, alternately | at most one expert | a rank may need any expert, so no expert is outside its view |

On the time axis (§5.5) the hidden split takes 12.222 ms per K = 2 step, experts by id 12.420 ms and
balanced experts 12.087 ms. ADR-009's rejection of the split by id stands. The balanced split is new: it
keeps the exactness argument (the dispatch is a function of bits both ranks hold) and loses nothing while
both ranks hold the whole artifact, which the fallback requires anyway. The plan's default remains
`Hidden`, as decided; the choice is worth reopening when K06 has a rank view and the line cost can be
measured.

### 2.3 State

| State | Size | Held by | Why |
|---|---|---|---|
| GDP state: recurrent part and convolution window | 786,432 + 101,376 B per mixer; 28,409,856 B per slot | each rank the 12 heads it computes: 14,204,928 B per slot | a head's state is read and written by that head's rows only |
| KV row and indexer key | 528 + 132 B per token per DSA mixer; 5,940 B per token over the nine mixers | both ranks, whole | both compute the k and v rows and run the indexer, so that the top-2,048 selection is the same bits; the leader needs them after a fallback |
| Residual streams | [M, 3, 3072] BF16 | both ranks | K02 runs on both, on identical sums |
| GDP checkpoints of the prefix cache | 151 of them in the 4 GiB budget | the leader | each holds its half and the mirrored half |
| GDP mirror regions | 2 × 14,204,928 B per slot | the leader | the follower's half on the 64-token grid |

A rank that holds the state of its heads can continue them alone, and the leader can continue all of them
from a mirror: with a recurrent mixer cut by head, the two halves are the single-rank state bit for bit,
and after losing the follower at token 21 the leader restores both halves at the grid point of token 16,
replays, and continues with the same bits `[MEASURED: parity test
"recurrent_state_is_cut_by_head_and_a_mirror_resumes_it_bit_for_bit", 3 shapes × 4 seeds]`. §4.6 does this
with the whole step.

### 2.4 The head

The vocabulary is cut by tiles with the lower token ids on rank 0, in the full head, the Q2 screen and the
draft head alike. Each rank sends its 64 best `(token, logit)` pairs per row — as many as one rank would
keep in all, because all of them may lie in one half — and both merge the same list in the same order: the
higher logit first, of two equal logits the lower token id, a NaN never. The merged candidates are those
of one rank, tokens and logit bits, for 1, 8 and 64 candidates, with ties across the rank boundary and with
non-finite logits `[MEASURED: parity tests "the_head_split_by_vocabulary_gives_the_candidates_of_one_rank",
"ties_across_the_rank_boundary_go_to_the_lower_token_on_both_ranks"]`.

The rescore of `speculative` does not halve. A rank cannot know how the 40 best tiles of a row fall on the
two halves without an exchange, and an exchange costs more than the tiles; each rank rescores the 40 best
tiles of its own half.

### 2.5 Streamed bytes per step

`Plan::ledger(shape)` is CUDA_KERNELS.md §4.2 recomputed from the tensor table, per stage, at TP = 1 and
per rank `[MEASURED: "the_ledger_of_a_k2_step_is_that_of_the_kernel_document_and_of_adr_009"]`. Both ranks
stream the same amount in every row, so one column stands for both. c1, K = 2, in MB:

| Stage | Instances | TP = 1 | Read in full by both ranks | A rank | A rank, whole lines |
|---|---:|---:|---:|---:|---:|
| GDP mixer | 32 | 1,258.7 | 0.0 | 629.3 | 629.7 |
| DSA mixer | 8 | 272.0 | 64.3 | 168.2 | 168.2 |
| Latent MoE: router, `latent_down`, routed experts | 28 | 1,255.1 | 156.2 | 705.7 | 736.2 |
| Latent MoE: `latent_up` | 28 | 68.1 | 0.0 | 34.1 | 34.4 |
| Latent MoE: shared expert | 28 | 407.4 | 0.0 | 203.7 | 203.7 |
| Dense MLP | 4 | 174.6 | 0.0 | 87.3 | 87.3 |
| Head: Q2 screen and rescore | 1 | 255.1 | 3.4 | 129.2 | 129.2 |
| Draft steps | 2 | 358.7 | 25.1 | 191.9 | 192.9 |
| **Step** | | **4,049.7** | **249.0** | **2,149.4** | **2,181.6** |

| Step | Launches | Exchanges | Payload per rank, B | TP = 1 MB | Both MB | A rank MB | Whole lines MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| c1, K = 2 | 526 | 111 | 2,994,688 | 4,049.7 | 249.0 | 2,149.4 | 2,181.6 |
| c1, K = 0 | 481 | 101 | 971,264 | 3,135.3 | 203.2 | 1,669.3 | 1,681.1 |
| c8, K = 0 | 481 | 101 | 7,770,112 | 5,563.3 | 305.4 | 2,934.4 | 3,001.1 |

Two accountings (`Accounting::Exact`, `Accounting::Lines`), because the memory system of the GB10 charges
whole 128-byte lines (CUDA_KERNELS.md §1.2 rule 10, measured in M1). Where half of a tile or of a record is
not a whole number of lines, both ranks pay for the line. Per rank and K = 2 step `[MEASURED:
"whole_lines_cost_a_rank_32_mb_per_k2_step"]`:

| Role | Overhead per rank, B | Why |
|---|---:|---|
| `moe.experts` | 30,525,501 | 28 blocks × 22.18 experts × 49,152 B: half of every S2 line |
| `mtp.moe.experts` | 983,040 | the same, 10 experts per draft step |
| `gdp.o_proj` | 393,216 | 48 groups: the zero points of a tile are three lines, a half is one and a half |
| `moe.latent_up`, `mtp.moe.latent_up` | 368,640 | 24 groups: the scales of a tile are three lines |
| **all** | **32,270,397** | **+0.143 ms per step**; every other role halves on line boundaries |

### 2.6 Resident memory per rank

8 slots, 131,072 tokens of context, 4 ring entries (the defaults of ARCHITECTURE.md §6), in bytes
`[MEASURED: "the_memory_plan_of_each_rank"]`. Scratch and staging are the same everywhere and left out.

| | TP = 1 | Leader | Follower |
|---|---:|---:|---:|
| Artifact, mapped | 31,794,925,568 | 31,794,925,568 | 31,794,925,568 |
| KV arenas | 6,228,541,440 | 6,228,541,440 | 6,228,541,440 |
| GDP state rings | 909,115,392 | 909,115,392 | 454,557,696 |
| GDP checkpoints | 4,289,888,256 | 4,289,888,256 | 0 |
| GDP mirror regions | 0 | 227,278,848 | 0 |
| Exchange window | 0 | 62,812,160 | 62,812,160 |
| **Total** | **43,222,470,656** | **43,512,561,664** | **38,540,836,864** |

- TP = 2 costs the leader 290 MB and saves the follower 4.68 GB. Neither matters on a 121 GiB machine: the
  rank view buys bandwidth, not memory.
- The leader's rings are counted in full: after a fallback it holds both halves and allocates nothing.
- A rank view does not shrink what must be resident even in principle. By 4 KiB pages the hidden split
  touches every page of W2 and S2: `(393,216 + 49,152 + 786,432 + 98,304) ÷ 1,769,472` = 75% of an expert
  record, not 50% `[ESTIMATE]`.
- The exchange window holds, per exchange point and bank, a send area, a receive area and two flags, sized
  for 16 trunk rows and 2 draft rows: 62.8 MB, of which the second bank is half (§3.3). With the exchanges
  that §4.5 asks for it is 86.4 MB, and 88.3 MB when all eight slots draft, as they do on `main` since
  2026-12-22 `[MEASURED-CPU: "the_exchanges_as_run_carry_two_sums_and_the_window_of_the_first_draft"]`. Since
  c533a09 (2026-12-22) a step program has room for 16 slots and 32 rows; for 16 slots with a draft each the same
  rule gives 176.7 MB.

### 2.7 Exchange points

`Plan::exchange_points(shape)`, in graph order; a point's index names its mailboxes and is the same in
every step. What a point carries comes in two versions: as ADR-009 first had it (`Exchanges::AsWritten`,
the default, on which §5.1 to §5.7 are computed) and as a step needs it to round like the engine
(`Plan::as_run`, §4.5). c1, K = 2 `[MEASURED: "exchange_points_and_what_they_carry",
"the_exchanges_as_run_carry_two_sums_and_the_window_of_the_first_draft"]`:

| Site | Collective | Points | Bytes per rank and point, as written | as run |
|---|---|---:|---:|---:|
| GDP mixer / DSA mixer: the mixer's update | all-reduce | 32 / 8 | 36,864 | 36,864 |
| Latent MoE: the routed experts' sum, before the latent norm | all-reduce | 28 | 9,216 | 9,216 |
| Latent MoE: `latent_up` and the shared expert | all-reduce | 28 | 36,864: their sum | **73,728: both** |
| Dense MLP: its update | all-reduce | 4 | 36,864 | 36,864 |
| Head: candidates | all-gather | 1 | 1,536 | 1,536 |
| Draft step: Eagle fusion and mixer | all-reduce | 2 × 2 | 12,288 | **36,864 in the first step**, 12,288 in the second |
| Draft step: latent sum | all-reduce | 2 | 3,072 | 3,072 |
| Draft step: update | all-reduce | 2 | 12,288 | **24,576** |
| Draft step: candidates | all-gather | 2 | 512 | 512 |
| **all** | | **111** | **2,994,688** | **4,100,608** |

The trunk's 101 points keep their index when the draft steps are added. 51 of the 111 (45 of 101 at K = 0)
are *hard*: the last exchange of a block, the mixer's in front of a dense MLP, the head merge and three of the
five of a draft step, where a rank has nothing left to do until the sum is there. The other 60 (56) can hide
(§5.2).

The table counts values alone. The seals of §3.1 add 16 B to each of the 111 messages that a rank sends: 1,776 B
per K = 2 step.

## 3. The collective protocol

### 3.1 Banks, flags and the state machine

`Collectives` is one rank's end of every exchange point, over any `Transport`.

- An exchange point has **two banks**: two mailboxes per direction, `channel = 2 · point + bank`. Round `u`
  of a point uses bank `u mod 2` and the flag value `u · 128 + point + 1`. When every point is used once
  per step, the round is the step number: the flag of ADR-009, and a bank index of `step & 1`.
- A rank moves through a point in strict alternation: **post**, then **complete**. `post` never waits: it
  keeps the rank's values in the send area of the round's bank and writes the peer's share and the flag
  into the peer's bank. `poll` completes if the flag is there and says `Pending` otherwise; `wait` spins up
  to a timeout. Splitting the exchange this way lets the caller decide what runs between its two halves.
- Reported, never papered over: a point posted twice or completed before it is posted, values beyond a
  point's capacity, an output of the wrong size, a peer that sent another size, a flag that is already
  past the one waited for (a lost message), more than 128 points, a capacity that no memory holds, a world of
  more than two ranks. After a timeout the point is still posted and can be waited for again; the sticky abort
  of the transport ends every wait and refuses every post `[MEASURED: collective tests
  "the_protocol_is_checked", "a_capacity_that_no_memory_holds_is_refused",
  "a_dead_peer_times_out_and_an_abort_ends_every_wait"]`.
- **A message can carry a seal** (`Collectives::sealed`, `src/seal.rs`), four words behind its values:
  `[ values ][ witness, 2 words ][ checksum, 2 words ]`. Every message of the step of §4.5 does. The receiver
  looks at the checksum, then at the witness, before it uses a value:
  - The **checksum** is a digest of 64 bits over all words in front of it, and it starts from the flag value. A
    flipped bit, a missing tail or an earlier message of the bank, behind a flag that is right, is
    `TpError::Damaged`. One changed word never passes; several do by chance, once in 2⁶⁴.
  - The **witness** is a digest of what the sender's values rest on and the receiver must have computed too: the
    size of the request, the input of every part that is cut, the KV rows, and the positions, the experts and
    their weights that were picked. If it is not the receiver's own, the two ranks have parted:
    `TpError::Diverged`.

  The sums are the same with a seal and without `[MEASURED-CPU: collective test
  "a_seal_changes_no_value_and_adds_four_words_to_a_message"]`. The benchmark's messages have none.
- Over `Loopback` (a world of one) every operation is the identity and sends nothing: when
  `provider::plan` returns `Tp1`, the same calls run and no second code path exists.

### 3.2 The three operations

| Operation | Each rank sends | Each rank gets | Where |
|---|---|---|---|
| `AllReduce` | its `n` values | `p0 + p1`, added once in rank order: the same expression, hence the same bits, on both | 108 of the 111 points of a K = 2 step |
| `AllGather` | its own values (the parts may differ in size) | rank 0's values, then rank 1's | the 3 candidate merges |
| `ReduceScatter { split }` | the peer's part of its `n` values | its own part of `p0 + p1` | nowhere in the step graph |

A reduce-scatter followed by an all-gather gives the all-reduce bit for bit, in two rounds of `n/2` values
where the all-reduce takes one of `n` `[MEASURED:
"reduce_scatter_then_all_gather_is_an_all_reduce_with_half_the_bytes_per_round", six split positions]`. It
has no site in the step: every reduced sum is consumed whole on both ranks (K02 writes the whole residual;
the latent norm needs the whole latent sum), and payload is cheap next to the base time — halving a
36,864 B payload saves 1.5 µs of rail time, a second exchange costs 8.7 µs. It is implemented and tested as
part of the state machine, and planned at no exchange point.

Both ranks get the bits of the one-shot all-reduce of `allreduce`, which stays the reference `[MEASURED:
"both_ranks_get_the_bits_of_the_one_shot_all_reduce", 200 rounds over 3 points]`.

### 3.3 Why two banks

ADR-009's reuse rule: a mailbox holds one message and nothing acknowledges it, which is safe only because
"another exchange point lies in between". That is a property of the graph's shape. With two banks it is a
property of one point:

> A rank overwrites a bank when it posts round `u + 2`. It can do so only after it completed round `u + 1`,
> which needed the peer's values of round `u + 1`, which the peer posted after it completed — read — round
> `u`. So the peer is done with the bank before it is written again.

Nothing in the argument mentions another exchange point or a schedule. The test enumerates every order of
the moves of two ranks that each loop over one point `[MEASURED:
"every_interleaving_of_a_single_point_loop_is_safe_with_two_banks_and_not_with_one"]`:

| Rounds | Orders that run to the end with two banks | With one bank | Orders in which one bank loses a message |
|---:|---:|---:|---:|
| 1 | 4 | 4 | 0 |
| 2 | 24 | 16 | 12 |
| 3 | 144 | 64 | 188 |
| 4 | 864 | 256 | 2,600 |

With two banks no order loses a message. Two free-running threads loop 20,000 times over one point and
never hold more than one round outstanding; a rank may also post at three points before it completes any,
in any order `[MEASURED: "a_loop_over_one_exchange_point_is_safe_with_two_banks",
"a_rank_may_post_at_several_points_before_it_completes_any"]`.

What it buys: the loop of gate G-T1 (one exchange point, repeated) is correct as written, and the safety of
a step graph no longer has to be re-argued when its launch order changes (§5.2). What it costs: 31.4 MB of
registered memory per rank. No message, no byte on the wire and no launch is added.

### 3.4 The link in virtual time

`transport::Fabric` delivers in wall-clock time between threads, which a timing model cannot use.
`SimFabric` gives each rank a clock in picoseconds: a `put` stamps the message with the sender's clock, the
time its bytes take on the rail and the base time of the link; a `get` moves the receiver's clock to the
arrival if it has to wait. The rail is a FIFO per direction, as one reliable queue pair is. Everything runs
on one thread and the clocks do not depend on the order in which the ranks are stepped.

## 4. Parity on the CPU

### 4.1 What is compared

Every operation a rank view cuts exists three times in `rankops`:

- **(a)** on one rank as a TP = 1 engine computes it: every row one left-to-right FP32 sum, or the `ksplit`
  column ranges of K03 reduced left to right, as built;
- **(b)** on one rank in the **rank-root** order: every cut sum as (rank 0's part) + (rank 1's part);
- **(c)** on two ranks: two threads, each with its rank view, exchanging through `Collectives`.

Weights are synthetic FP32 (SplitMix64, fixed seeds), plain and with magnitudes over twelve binades so that
sums cancel. This tests the algebra of the split — which sums are cut and in what order they are joined —
not the arithmetic of the engine's formats. §4.5 has that: the whole step, on the weights of the fixture.

### 4.2 Results

| Operation | Shapes, seeds | Two ranks against (b) | Two ranks against (a) |
|---|---|---|---|
| Row split of a projection | 5 shapes × 6 seeds × 2 distributions × 3 orders | — | **bit-exact**: no sum is cut |
| The plan's row ranges | 7 roles at their real row counts | — | bit-exact; every row computed once, the 512 k and v rows twice |
| Column split of a projection | 6 shapes (1,536, 4,096, 768, 12,288, 6,144 and 64 columns) × 5 seeds × 2 distributions × 7 orders | — | bit-exact for the 4 orders whose last addition joins the halves; within the bound for the other 3, which really differ |
| ⇄ `gdp.o_proj` at [3072, 1536], 3 rows, through an all-reduce of 36,864 B | 1 | bit-exact, the same bits on both ranks | within the bound, `rel` < 1e-6, not bit-exact |
| ⇄ Feed-forward network cut along its hidden units | 4 shapes × 6 seeds | bit-exact | within the bound, `rel` < 1e-5 |
| ⇄ Latent MoE: router, dispatch, experts, combine | 4 shapes × 1, 3, 8 rows × 3 seeds × 3 splits | bit-exact | routes identical; latent sum and update within their bounds; end to end `rel` < 5e-5 |
| Dispatch | 8 seeds | — | every route on exactly one rank (whole experts) or half on each (hidden); balanced: ⌈n/2⌉ and ⌊n/2⌋ experts |
| ⇄ Head: candidates, ties, NaN | 5 shapes × 6 seeds × 3 candidate counts | — | bit-exact: tokens and logit bits, in order |
| ⇄ Recurrent state cut by head, mirror, fallback | 3 shapes × 4 seeds, 40 tokens | bit-exact, before and after the fallback | the state is bit-exact; the update is within the bound |
| ⇄ A chained tiny model, greedy | 3 patterns × 3 splits × 3 seeds × 24 steps | tokens, logit bits and residual identical on both ranks | the same token unless two logits are within 1e-4 |

All `[MEASURED: tests/parity.rs]`. Rows marked ⇄ run (c): two threads and real exchanges. The others add
the two partials in process, in rank order, which is what the all-reduce does. Every "bit-exact against
(b)" holds for all three expert splits.

**The bound.** Two FP32 sums of the same terms differ by at most `(γ_a + γ_b) · Σ|term|`, where
`γ_n = n·u ÷ (1 − n·u)`, `u = 2⁻²⁴`, and `a`, `b` are the heights of the two summation trees (Higham,
*Accuracy and Stability of Numerical Algorithms*, §4.2). The tests hold every value to its own bound. The
largest share of the bound that any value used is 0.8%, with cancelling magnitudes: the bound is rigorous,
not tight.

### 4.3 How far apart, and what K02 makes of it

Column split against one rank, 3 seeds, all rows (report §5):

| Shape | Single-rank order | Rows bit-identical | Max `rel` |
|---|---|---:|---:|
| [3072, 1536] | one left-to-right sum | 5.5% | 7.0e-7 |
| | 4 ranges, left to right (K03 as built) | 71.3% | 4.5e-8 |
| | 8 ranges, left to right (K03 as built) | 53.8% | 6.1e-8 |
| | 2 ranges; 4 or 8 ranges reduced pairwise | 100% | 0 |
| [3072, 12288] | one left-to-right sum | 1.9% | 1.9e-6 |
| [3072, 4096], [3072, 768], [768, 3072] | one sum / 4 / 8 ranges left to right | 3–7% / 70–71% / 54–55% | ≤ 1.1e-6 |

`rel` is that of CUDA_KERNELS.md §6.1. K03 is held to 2e-3 against its reference and K06 to 5e-3: the
reordering of TP = 2 is three to five orders of magnitude inside both.

The consuming K02 is another matter. It stores `to_bf16(residual + sum)`, and a value next to a rounding
boundary lands on its other side. A [3072, 1536] column split, 48 residual vectors of 3,072 values:

| Single-rank order | BF16 values that differ | Vectors with one | Max `rel` of a vector |
|---|---:|---:|---:|
| one left-to-right sum | 80 of 147,456 | 39 of 48 | 1.8e-4 |
| 4 ranges, left to right (K03 as built) | 5 | 4 | 8.0e-5 |
| 8 ranges, left to right (K03 as built) | 8 | 8 | 4.0e-5 |
| 2 ranges; 4 or 8 ranges reduced pairwise | 0 | 0 | 0 |

A stored value differs by one BF16 step (more only where residual and sum cancel), and one such value in a
vector can be a `rel` past the 1e-5 that K02 is held to against its own reference `[MEASURED: parity test
"the_bf16_write_after_an_exchange_moves_a_few_values_across_a_rounding_boundary"]`. Synthetic values: the
rate on the model depends on the ratio of update to residual, which no CPU test here knows. (2026-12-23:
K02's 1e-5 holds before the store. Of a stored output the harness lets 1% of the values be off by one BF16
step each, `shadow::Check::Stored`, so what fails there is a value that is further off.)

### 4.4 What this means for gates G-T2 and G-T5

1. As worded ("within the tolerances of CUDA_KERNELS.md §6"), G-T2 passes on FP32 partial sums and on
   logits with orders of magnitude to spare, and can fail on a residual at K02's tolerance in a correct
   TP = 2. The gate should name what is compared: partial sums and logits by tolerance, tokens exactly.
2. There is a stronger option: make TP = 1 sum in the rank-root order. Three changes, none to a format:
   - K03 reduces its `ksplit` ranges pairwise instead of left to right, so that its last addition joins the
     first half of the columns to the second. With 2 ranges it already does.
   - K06 adds the two halves of an expert's hidden units last, and K06's slot reduction keeps its order.
   - The update of a latent MoE block is `latent_up` plus the shared expert. TP = 1 does not only add
     `(s0 + s1) + (r0 + r1)`: it **rounds** `latent_up`, `r0 + r1`, to BF16 before it adds the shared expert.
     A rank that sends one sum of its two partials cannot do that, so this exchange carries the two
     separately (§4.5): twice the payload of that point, 0.086 ms of rail per K = 2 step.

   Then G-T2 and G-T5 are exact comparisons: the same tokens by construction, and any difference is a bug.
   `[UNVERIFIED]`: this assumes that a rank's half sum is formed in the order of the same half at TP = 1,
   which holds for nested `ksplit` ranges but depends on how the tensor-core kernels accumulate in a range.
3. Until then, a token can differ where two logits are within rounding of each other, as ADR-009 question
   10 says. The tiny model never showed it (6 seeds × 48 steps × 6 configurations in the report, all
   tokens equal), and neither did the fixture (§4.5: 20,480 tokens); a 72-sublayer model has more chances.

### 4.5 The whole step of the engine's fixture

`step::Decoder` runs the decode step of the tiny fixture of `sparkplug-format` (pattern `M-*E`, width 64, 512
tokens, 8 routed experts, its MTP drafter), which the engine's own tests run on a CPU: prefill in windows,
verification of up to two drafts, rollback, the recurrent state, the KV rows and the indexer, the router,
the drafter with its own KV layer. The weights and the arithmetic are those of the engine's reference
backend: INT4, MXFP8, W25 and MXFP4 weights, BF16 activations, E4M3 rows, and the same places at which a
value is rounded. As one of two ranks it computes with the weights its view selects and has NaN in all others,
and in every value it does not compute. A sum that should have been exchanged and was not therefore ends in a
wrong token, not in a small difference.

**One rank is the engine.** `tests/data/fixture_golden.txt` has digests that were written from the engine's
reference backend: 51 tensors, and the tokens, the logits and the drafts of 80 generations of 256 tokens —
the 32 prompts of G-X1 at K = 0 and at K = 2, and 16 with scripted drafts, of which most are right. With the
sums as built (`Sums::AsBuilt`) one rank gives every digest `[MEASURED-CPU:
"one_rank_as_built_is_the_engine"]`. `crates/sparkplug-models/tests/tp_golden.rs` writes this file and compares it
with the live engine, so a change of the engine's arithmetic does not go unnoticed here. It passed at b4a27b1, on
`main` at 1582b84, and with the engine of Wave 6 `[MEASURED-CPU: 2026-12-22]`.

**Two ranks are one rank.** Against one rank that adds in rank-root order they agree in every bit of every
exchanged sum, every hidden state, their own halves of the logits, all KV rows and their own heads of the
recurrent state:

| Transport | Generations | Schedules |
|---|---|---|
| in-process fabric, two threads | all 80 | the two of §5.2, in turns over the prompts, on each rank for itself |
| TCP, two threads | 4: K = 0, K = 2 and two with scripted drafts, 117 tokens of prompt | both |
| TCP, two processes | the same 4 | overlapped |
| RDMA data plane on mock adapters (`--features rdma`) | the same 4 | blocking, posted by the caller; overlapped, posted by the proxy thread |

and they emit **the engine's tokens in all 80 generations** `[MEASURED-CPU: tests/fixture_step.rs]`. The
overlapped schedule changes no bit, which is evidence for §5.2: the routed path does not need the mixer's sum.

**The update of a latent MoE needs two sums.** ADR-009 first had one: each rank adds its halves of
`latent_up` and of the shared expert and sends the result. The engine rounds `latent_up` to BF16 first. With
one sum two ranks still are, bit for bit, one rank that adds the same way — the exchange is not at fault — but
that rank rounds once where the engine rounds twice `[MEASURED-CPU:
"one_sum_for_the_update_of_a_latent_moe_changes_the_tokens"]`:

| Update of a latent MoE | Prompts that keep the engine's 256 tokens (K = 0) | Positions with the same best token, each from the engine's own prefix |
|---|---:|---:|
| one sum | **14 of 32** | 19,346 of 19,632 (98.5%) |
| two sums | **32 of 32** | 19,632 of 19,632 |

With one sum the largest difference among the logits of a position is 0.0065 in the median and 0.023 at
worst. With two, 99.7% of all logits are bit-identical and the largest difference is 0.027
`[MEASURED-CPU: 2026-12-22]`: a difference is rare, but not smaller.

So the exchange carries both, `Exchanges::AsRun` of the plan. The same run showed a second, smaller gap: the
first draft step fuses and attends with every row of the window, because the engine does so before the
verification says which row counts. Its two exchanges carry 1 + K rows, not one. Both together take the
payload of a K = 2 step from 2,994,688 to 4,100,608 B per rank and the exchange window from 62.8 to 86.4 MB;
on the measured step that costs 0.09 ms (§5.8).

**What the order of additions alone does.** At every exchange point the sums of both orders from the same
inputs, over 19,664 positions `[MEASURED-CPU:
"on_equal_inputs_the_two_orders_agree_within_the_kernel_tolerances"]`. The last column is what reaches the next
kernel: how many values round to another BF16 value.

| Exchange point | Bit-identical | Max `rel` of a row | Other BF16 value |
|---|---:|---:|---:|
| GDP mixer | 80.5% | 8.0e-8 | 15 of 1,258,496 |
| DSA mixer | 100% | 0 | 0 |
| Dense MLP | 74.6% | 7.6e-8 | 13 of 1,258,496 |
| Latent MoE: the routed sum | 16.6% | 3.9e-7 | 498 (a norm comes before it is stored) |
| Latent MoE: update, two sums | 87.9% | 7.7e-8 | 30 of 2,516,992 |
| Hidden state, logits, from equal sums | 100% | 0 | 0 |

The tolerances of CUDA_KERNELS.md §6.1 are 2e-3 for K03 and K13 and 5e-3 for K06.

**What a flipped value can do.** A token changes when the two best logits are closer than the drift. On the
fixture the gap between them is 0.0002 at the first percentile of positions, 0.043 at the tenth and 0.22 in
the median `[MEASURED-CPU: 2026-12-22]`, and the drift with two sums can reach 0.027. Equal tokens over 20,480
positions are therefore a result, not a matter of course, and G-T2 on the model may still meet a near-tie.

**Not covered:** the Q2 screen (the fixture runs the full head), an end-of-sequence token, a real adapter,
and any kernel of the GPU.

### 4.6 The link is lost in the middle of a generation

If an exchange fails, rank 1 ends and rank 0 finishes the request alone. This is ADR-009's fallback in the
decoder of §4.5: gate G-T5 on a CPU, but for the time it takes.

- **A pass changes the request at its very end.** The tokens, the counts and the next drafts are written
  after its last exchange. A pass that fails has given nothing out, and can be run again with the same drafts.
- **The mirror** (`src/mirror.rs`). When a pass has taken the request across a multiple of 64 tokens, rank 1
  sends its half of the recurrent state there, as soon as the verification says which rows count and ahead of
  the drafts. Rank 0 keeps its own half of the same moment.
- **After a fault** rank 0 raises the abort flag, takes the newest state of which it has both halves, replays
  the tokens since with all weights, runs the failed pass again and goes on as one rank. It has all KV rows,
  the drafter's too, but the replay makes the rows since that state again: if the two ranks have parted, its
  own may be the wrong ones.
- **A message behind a wrong seal is a fault too** (§3.1), whether it was damaged or the two ranks have parted.
  The mirror has a seal as well. Behind a wrong one it is as good as none: a fault when it is due, and after a
  fault the one before it counts.
- **TP = 2 comes back between two requests**, with a new link and new decoders.

`[MEASURED-CPU: tests/fixture_fallback.rs]`. *Every bit* is the tokens, the counts, all logits since rank 0
is alone, and the state at the end, against one rank that adds in rank-root order and never had a peer:

| What is lost | Generations | What rank 0 gives |
|---|---:|---|
| the link, in front of **every message** of rank 1 in two generations (133 messages in 23 passes at K = 0, 227 in 19 at K = 2), under both schedules | 720 | every bit; at most 64 tokens replayed |
| the link, at one random message in each of the 80 generations of 256 tokens | 80 | every bit |
| the same, and rank 0 goes on adding as the engine does today | 80 | **the engine's tokens in all 80**: 11,965 of 20,480 given alone, and none of 2,593 replayed KV rows changes |
| the link, but nobody says so and a wait runs out; or rank 1 gives up | 20 | every bit |
| the mirror alone, from the first, the second or the third on | 6 | every bit; TP = 2 ends in front of the next grid point, with at most 127 tokens replayed |
| the TCP connection, closed at either end | 12 | every bit |
| the process of rank 1, killed in the second of four requests, over TCP | 12 | the engine's tokens: the second request is finished alone, the third given alone, the fourth given on two ranks with a new process |
| one rail of two, that of the exchanges or that of the mirror (RDMA data plane on mock adapters) | 10 | every bit |

**A damaged message, and ranks that part.** Before f056fde nothing looked at either, and the generation went on
with what came. The same runs without seals and with them `[MEASURED-CPU: 2026-12-23, f056fde]`:

| What is wrong | Runs | Without seals | With seals |
|---|---:|---|---|
| one of the 360 messages of rank 1 in the two generations above, in a bit or in its tail | 720 | 80 generations with other tokens, 121 that ended in another state, one panic; an error in none | every damaged message that is used is refused; every bit |
| on rank 1 alone, one row of a weight that both ranks compute with | 409 | other tokens in 192 of the trunk's 210; an error in none | all refused; every bit |

The tests also damage each message of rank 0, give rank 1 another request, change on one of the ranks what comes
out of an exchange, and have the mock adapters lose the last packet of a message or flip a bit of it, on either
rail.

`Decoder::replay`, which runs given tokens and does not generate, has no fallback. A rank on which it fails raises
the abort flag, so that the other does not wait for it until its timeout `[MEASURED-CPU:
"a_replay_that_ends_on_one_rank_ends_on_the_other"]`.

**What a seal does not show:**

- what a rank makes with its own half of the weights: both ranks add the same wrong sum and stay in step;
- without a drafter, a token that rank 0 itself picks wrongly: it is given out before the next message;
- whether a kernel can see the flag of an adapter before the payload. That is question 3 of ADR-009, open until
  gate G-T0. A seal only turns such a read into a fault instead of a wrong sum.

**What ADR-009 did not say.**

1. *A mirror that is late has to be a fault.* The mirror has a rail of its own. If that one delivers nothing,
   the exchanges can go on over the other for as long as they like, and the state to go back to only gets
   older. So in front of a pass that may reach the next grid point rank 0 has to have the mirror of the last
   one, and waits for it as for an exchange. On a link that works this costs nothing while tokens are given,
   since a mirror takes 1.16 ms and has about 30 steps, and at most 1.16 ms per window of a long prefill
   `[ESTIMATE]`.
2. *Behind a prefill window of more than 64 rows the 127 tokens are not the bound.* The mirror can only follow
   the window, so the window, rounded up to the grid, takes the place of the 64 `[MEASURED-CPU: mirror test
   "the_leader_always_has_a_state_to_go_back_to"]`. For 8,192 rows at the rate of G-P1 that is a replay of
   2.4 s `[ESTIMATE]`, where G-T5 allows 0.5 s. If rank 0 holds the first token until the mirror of the prompt
   is there, 1.16 ms, this cannot happen to an answer that has begun. That is for the engine to do: the
   fixture's windows have 16 rows, and nothing here tests it.
3. *The flag of a mirror needs the number of the request.* The grid points are the same in every request, and
   the last mirror of one may arrive in the next.

**Not covered:** how long a fallback takes, several streams in one step, a prefill split by position, a slot
restored from the prefix cache, the budget of a wait inside a CUDA graph, what the digests of the seals cost on
a GPU, a real adapter.

## 5. The step on one time axis

### 5.1 The model

`projection` prices an exchange at a flat mean, 11.9 µs, and adds it 111 times. `overlap` puts the kernels
of both ranks and the link on one time axis instead. A step is a `Program`: per rank the stretches of work
between exchanges (`bytes ÷ 225 GB/s + launches × 2.5 µs` `[ROOFLINE]`, bytes from the ledger), the posts
and the waits. Two engines run it and agree to the picosecond `[MEASURED: overlap test
"the_trace_through_the_collectives_is_the_recurrence_to_the_picosecond"]`:

- a max-plus recurrence: a post stamps `max(clock, rail free) + payload ÷ rate + base`, a wait is
  `clock = max(clock, stamp)`;
- a trace that executes the program through the real `Collectives` over `SimFabric`, with values checked
  on arrival: 4 steps are 888 messages and 23,957,504 B.

An exchange then costs a rank what it *waits*, and a rank waits only if it reaches the consuming kernel
before the peer's partial has arrived. §5.1 to §5.7 price the exchanges as ADR-009 first had them
(2,994,688 B per K = 2 step). Those of §4.5 take 0.09 ms more per K = 2 step.

Kernel time of a sublayer against its exchanges, c1, K = 2, whole lines, µs. One exchange of [3, 3072] FP32
is 8.7 + 3.0 µs one way.

| Sublayer | Count | TP = 1 `[ROOFLINE]` | One rank `[ROOFLINE]` | Exchanges | Waited, blocking `[ESTIMATE]` | Waited, overlapped `[ESTIMATE]` | × blocking | × overlapped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GDP mixer | 32 | 184.8 | 97.5 | 1 | 11.7 | 4.4 | 1.69 | 1.81 |
| DSA mixer | 8 | 168.6 | 110.9 | 1 | 11.7 | 0.0 | 1.37 | 1.52 |
| Latent MoE | 28 | 299.7 | 179.6 | 2 | 21.2 | 11.7 | 1.49 | 1.57 |
| Dense MLP | 4 | 201.5 | 104.5 | 1 | 11.7 | 11.7 | 1.73 | 1.73 |
| Embedding, head, sampler | 1 | 1,148.6 | 589.4 | 1 | 8.8 | 8.8 | 1.92 | 1.92 |
| Draft step | 2 | 852.2 | 483.7 | 5 | 46.8 | 28.1 | 1.61 | 1.66 |

The DSA mixer scales worst: its k and v rows, its indexer, its KV gather and its scan are on both ranks.

### 5.2 Two schedules

**Blocking** is ADR-009 as written: the launch list of TP = 1, where the kernel after a producing kernel is
its consumer, so a rank waits at every exchange.

**Overlapped** reorders the launches inside a latent MoE block; nothing is added or removed. The routed
path — router, `latent_down`, routed experts — reads the **shortcut**, which the block's first K02 takes
from the streams before the mixer's write (CUDA_KERNELS.md K02; `hybrid.rs`: "The routed experts read the
shortcut (`xb`) alone, which the read above wrote"). It does not need the mixer's sum:

```
blocking:    mixer ▸ post mix ▸ wait mix ▸ K02, router, latent_down, experts ▸ post lat ▸ wait lat
             ▸ reduce+norm, latent_up, shared expert ▸ post upd ▸ wait upd
overlapped:  mixer ▸ post mix ▸ router, latent_down, experts ▸ post lat ▸ wait mix ▸ K02, shared expert
             ▸ wait lat ▸ reduce+norm, latent_up ▸ post upd ▸ wait upd
```

The mixer's partials cross while the routed experts run (129 µs of work against 11.7 µs of link), the
latent partials while the K02 and the shared expert run (40 µs against 9.5 µs). The same holds in a draft
step, whose routed input is `shortcut_norm` of the residual before the attention; that norm would move into
the earlier K02 launch. What cannot hide is the last exchange of every block, a mixer's exchange in the 12
blocks without a latent MoE, the head merge, and Eagle, update and candidates of a draft step.

### 5.3 Step time and tokens per second

All `[ESTIMATE]`; TP = 1 `[ROOFLINE]`. "Exact" and "lines" are the two accountings of §2.5 `[MEASURED:
"the_blocking_schedule_is_adr_009_without_its_skew_allowance",
"overlap_hides_the_exchanges_a_rank_has_work_for"]`.

| Step | TP = 1 ms, tok/s | Schedule | Work per rank ms | Waits | Exchange ms | TP = 2 ms (exact) | **TP = 2 ms (lines)** | **tok/s** | **×** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| c1, K = 2 | 19.31, 111.0 | blocking | 11.011 | 111 | 1.210 | 12.078 | **12.221** | **175.4** | 1.580 |
| | | overlapped | 11.011 | 51 | 0.580 | 11.448 | **11.591** | **184.9** | 1.666 |
| c1, K = 0 | 15.14, 66.1 | blocking | 8.674 | 101 | 0.958 | 9.580 | **9.632** | **103.8** | 1.572 |
| | | overlapped | 8.674 | 45 | 0.436 | 9.057 | **9.110** | **109.8** | 1.662 |
| c8, K = 0 | 25.93, 308.5 | blocking | 14.541 | 101 | 1.513 | 15.757 | **16.054** | **498.3** | 1.615 |
| | | overlapped | 14.541 | 45 | 0.745 | 14.989 | **15.285** | **523.4** | 1.696 |

The first version of ADR-009 had 12.18 ms and 175.9 tok/s, 9.68 and 103.3, 15.86 and 504.5. The blocking
schedule with exact bytes is that less its allowance of 1 µs of skew per exchange, plus the unhalved rescore.
Today's tables in ADR-009 are these in whole lines with the exchanges of §4.5, which cost 0.09 ms more at
c1, K = 2: 12.31 and 11.68 ms, 174.1 and 183.5 tok/s `[MEASURED: "the_tables_of_adr_009"]` (report §6.10).

Why the factor is not 2 — c1, K = 2, overlapped, whole lines:

| | ms |
|---|---:|
| Half of the TP = 1 step | 9.657 |
| Launches do not halve: 526 × 2.5 µs on each rank | + 0.658 |
| 249.0 MB that both ranks read in full | + 0.553 |
| Whole lines: 32.3 MB | + 0.143 |
| Exchanges a rank waits for: 51 (blocking: 111, + 1.210) | + 0.580 |
| **Step** | **11.591** |

Gate margins, in the one number nobody has measured — the base time of an exchange `[MEASURED:
"sensitivity_to_the_link", "the_link_time_that_gate_g_t3_leaves"]`:

| | Blocking | Overlapped |
|---|---:|---:|
| Assumed base time | 8.7 µs | 8.7 µs |
| G-T3 `speculative` ≥ 165 tok/s holds up to | 15.6 µs | 36.1 µs |
| G-T3 `lossless_k0` ≥ 90 tok/s holds up to | 23.3 µs | 48.0 µs |
| Break-even with TP = 1 at c1, K = 2 / c1, K = 0 / c8, K = 0 | 72.6 / 63.2 / 106.5 µs | 115.3 / 103.1 / 165.7 µs |

These are margins of the roofline, not of a build. Blocking, a step grows by 111 base times; overlapped it
is not linear, because an exchange stops hiding when the link takes longer than the work in front of it: at
K = 0 the latent exchange hides behind 40 µs, and at a base time of 48 µs a rank waits 73 times per step
instead of 45.

### 5.4 Lock-step: the mean, not the slower rank

At an exchange let `L` be the one-way time and `Δ` how much later one rank posts than the other.

- `|Δ| ≤ L`: both wait, the late rank less. The early rank resumes `L` after the late post, the late rank
  `L` after the early post: the offset changes sign, and the pair has advanced by the **mean** of the two
  stretches of work plus `L`.
- `|Δ| > L`: the late rank does not wait at all, and the pair pays half of the excess.

`[MEASURED: overlap test "two_ranks_in_lock_step_move_at_the_mean_of_their_work"]`, 100 µs of work per
exchange, `L` = 10 µs:

| Imbalance | Per exchange | Reading |
|---|---:|---|
| none | 110 µs | work + `L` |
| rank 1 always slower by 4, 10, 16, 20 µs | 112, 115, 118, 120 µs | `max(mean + L, slower)`: half the imbalance is paid |
| rank 1 always slower by 30, 50 µs | 130, 150 µs | beyond `2L` the slower rank sets the pace and never waits |
| 8 µs that changes sides at every exchange | 118 µs | the worst case: paid in full |
| 8 µs that changes sides at every second exchange | 114 µs | absorbed: the mean |
| ±1 µs of jitter | 110.0 µs | absorbed |

Zero-mean jitter makes the offset a random walk that the link time reflects. While the standard deviation
`σ` of one stretch of work is below `L` it costs about `σ² ÷ (2L)` per exchange — quadratic, so small
jitter is nearly free (±8 µs: 109 µs per step by this rule, 106 in the simulator); beyond `L` it grows
linearly. On the K = 2 step, 400 drawn steps, whole lines:

| Every stretch of work moved by an even draw from | Blocking, µs per step | Overlapped, µs per step |
|---|---:|---:|
| ±1 µs | + 2.0 | + 1.7 |
| ±5 µs | + 45.4 | + 38.2 |
| ±8 µs | + 105.8 | + 86.1 |
| ±10 µs | + 155.1 | + 128.0 |
| ±20 µs | + 466.3 | + 370.8 |
| ±5% / ±10% / ±20% of its length | + 42.8 / + 133.8 / + 388.2 | + 37.4 / + 114.1 / + 317.5 |

- The 1 µs per exchange that ADR-009 first allowed is 111 µs per step: it stands for kernels that vary by about
  ±8 µs, or ±9%, from one launch to the next, independently on the two ranks. Below that it is generous,
  above it short.
- One Spark that is slower all the time costs half its slowdown while it stays within the link time: 2%
  slower is + 0.110 ms on 12.221 ms. At 10% it pays 54% (blocking), at 30% 70%, and the step is then
  within 2% of the slower rank's own work.
- `Accounting::Pace` — the slower rank of every interval — is therefore an upper bound, and a loose one.

### 5.5 The expert splits on the time axis

400 steps with the routed experts of every block drawn: a whole number of distinct experts around the
occupancy mean, dealt to the ranks as the split says (by id: fair coins `[ASSUMPTION]`). Whole lines
`[MEASURED: "the_three_expert_splits_on_the_time_axis"]`:

| Split | c1, K = 2 blocking | overlapped | Bound: slower rank of every interval | c1, K = 0 | c8, K = 0 |
|---|---:|---:|---:|---:|---:|
| `Hidden` | 12.222 ms, 175.3 tok/s | 11.592 ms, 184.9 | 12.221 / 11.591 ms | 9.633 / 9.110 ms | 16.053 / 15.285 ms |
| `ExpertsById` | 12.420 ms, 172.5 | 11.772 ms, 182.0 | 12.529 / 11.899 | 9.739 / 9.212 | 16.242 / 15.419 |
| `ExpertsBalanced` | 12.087 ms, 177.3 | 11.457 ms, 187.1 | 12.136 / 11.506 | 9.586 / 9.064 | 15.763 / 14.995 |

- The bound is `Accounting::Pace` on the mean expert count, not on the draws: for `Hidden`, whose ranks
  never differ, it is the undrawn step of §5.3, and the drawn mean lies 1 µs beside it.
- By id costs 0.20 ms per step, not the 0.31 ms of the bound: the link absorbs a third of the binomial
  imbalance. It is still the worst of the three.
- Balanced experts beat the hidden split by 0.135 ms at c1 and 0.29 ms at c8 (507.5 against 498.3 tok/s).
  All of it is the whole-line cost of S2: counted in exact bytes the two are equal (12.084 against
  12.078 ms). The gain is as real as rule 10 is for a rank's half of a scale line, which is `[UNVERIFIED]`
  until K06 has a rank view.
- Parity does not choose between them: all three are bit-exact against the rank-root order, and whole
  experts are closer to the left-to-right order (`rel` of the latent sum 7e-8 to 1e-7 against 1.5e-7 to
  3.5e-7), because only the sum over a row's routes is regrouped.

### 5.6 The link

c1, K = 2, whole lines `[MEASURED: "sensitivity_to_the_link"]`:

| Link | Base µs | Rail Gb/s | Blocking ms, tok/s | Overlapped ms, tok/s |
|---|---:|---:|---|---|
| ADR-009's assumption | 8.7 | 98 | 12.221, 175.4 | 11.591, 184.9 |
| Exchanges striped over both rails | 8.7 | 196 | 12.099, 177.1 | 11.523, 186.0 |
| Fast: half the base time, both rails | 4.4 | 196 | 11.622, 184.4 | 11.304, 189.6 |
| Slow: three times the base time | 26 | 98 | 14.142, 151.5 | 12.474, 171.8 |
| | 50 | 98 | 16.806, 127.5 | 14.024, 152.8 |
| | 100 | 98 | 22.356, 95.9 | 18.074, 118.6 |

- The base time is what matters. The payload of a K = 2 step is 2,994,688 B: 0.244 ms on one rail, 0.122 ms
  on two. A second rail for the exchanges buys 1.7 tok/s.
- The overlapped schedule is worth the more, the worse the link: + 9.5 tok/s at 8.7 µs, + 20.3 at 26 µs.
- RoCEv2 framing `[ESTIMATE]`: 86 B travel beside every packet's payload (preamble 8, Ethernet 14, VLAN 4,
  IPv4 20, UDP 8, BTH 12, ICRC 4, FCS 4, gap 12). At a path MTU of 4,096 that leaves 97.9% of the line
  rate, 195.9 Gb/s of 200 — the "196 Gb/s on both rails" owners report. At 1,024 it leaves 92.3 Gb/s of a
  100 Gb/s rail, the low end of the reported 92–98. Whether the MTU explains that spread is `[UNVERIFIED]`;
  the bring-up check of G-T0 should record it.
- **The mirror must not share a queue with the exchanges.** A rank's GDP half is 14,204,928 B: 1.160 ms of
  one rail. Queued in front of a step's first partial it lengthens that step by 1.060 ms, in either
  direction; eight slots that reach a grid point in the same step would hold the rail 9.3 ms, past the 2 ms
  wait budget, and trip the fallback `[MEASURED: "a_mirror_on_the_rail_of_the_exchanges_stalls_the_step"]`.
  ADR-009 puts the mirror on the second rail; this is why that is not optional, and why striping the
  exchanges over both rails is not worth its 1.7 tok/s.

### 5.7 Context length, and the build as it is

The indexer scan grows with the context and both ranks read all of it (ten scans per K = 2 step). c1,
K = 2, whole lines:

| Context tokens | Scan MB per rank | TP = 1 ms, tok/s | Blocking ms, tok/s | Overlapped ms, tok/s |
|---:|---:|---|---|---|
| 5,633 | 7.4 | 19.31, 111.0 | 12.221, 175.4 | 11.591, 184.9 |
| 32,768 | 43.3 | 19.47, 110.1 | 12.380, 173.1 | 11.751, 182.4 |
| 131,072 | 173.0 | 20.05, 106.9 | 12.957, 165.4 | 12.327, 173.8 |
| 524,288 | 692.1 | 22.36, 95.9 | 15.264, 140.4 | 14.634, 146.4 |

With the accounting of the first ADR-009 the plan reproduces the 165.9 and 140.8 tok/s it had `[MEASURED:
"a_long_context_costs_both_ranks_the_whole_scan"]`. At 131,072 tokens the blocking schedule sits on
G-T3's 165 tok/s.

TP divides only the time a build spends streaming at the bound. With M1's measured K = 0 step
([M1_NOTES.md](M1_NOTES.md) §3: 16.4 ms, of which 12.7 ms at the bound) `[ESTIMATE; MEASURED:
"two_ranks_of_the_build_as_it_is"]`:

| Build | TP = 1 | The first ADR-009's formula | Blocking, whole lines | Overlapped, whole lines |
|---|---|---|---|---|
| Its row: 19.2 ms per step | 52.1 tok/s | 14.32 ms, 69.8 tok/s | 14.27 ms, 70.1 | 13.75 ms, 72.8 |
| M1 today: 16.4 ms per step | 61.0 tok/s (measured: 60.9) | 11.52 ms, 86.8 tok/s | 11.47 ms, 87.2 | 10.95 ms, 91.4 |

Both rows are estimates from two numbers of a build that is two milestones old. §5.8 replaces them.

### 5.8 The step on measured kernel times

`overlap` gives a kernel its bytes at 225 GB/s and 2.5 µs per launch: the build the design aims at. `measured`
starts from the engine there is: the time of every launch of a step at c1, `[MEASURED: GPU lane]` on
2026-12-21 (build 2762403, `bench --suite kernels`, a sync after every launch; docs/M2_NOTES.md §9 on `main`
has the totals per family). Four steps lead from there to two Sparks:

1. **A launch is a fixed time and its bytes at the rate of its kernel.** The rate is the slope through
   launches of different sizes:

   | Kernel | GB/s | Fixed µs |
   |---|---:|---:|
   | K03, INT4: three rows / one row | 225.4 / 221.4 | 10.6 / 7.1 |
   | K03, MXFP8: three rows / one row | 209.8 / 232.4 | 10.1 / 10.3 |
   | K06, routed experts | 192.7 | 14.4 |
   | K08, the drafter's experts (one size timed; K06's fixed time `[ASSUMPTION]`) | 204.8 | 14.4 |
   | K13, the Q2 screen on one row | 218.9 | 57.7 |

   INT4 launches of 2.7 to 32.7 MB lie on their line within 1.7%, but for `mlp.w2`, which is too wide for
   their kernel and runs in an older one. Small MXFP8 launches are up to a fifth off. So every launch keeps
   its own time and takes only the rate from the line.
2. **In a step graph every launch costs 5.5 µs less** than with a sync behind it. This one number is fitted
   to one step.
3. **Two lanes share the memory.** The engine runs the routed experts beside the mixer and the shared expert
   (ADR-013 §3). The bandwidth both get together is fitted to one step of a build: 186 GB/s for 2762403, 214
   for `main` at 411c82a, whose faster kernels are in that number too. The commits up to e9a437f were measured
   at 18.5 to 18.7 ms on a busier host, so that row still stands for `main`.
4. **A rank streams the whole lines of its view, and every fixed time stays.** The last part is on the safe
   side: of the GDP scan, the attention and the candidate search a rank also has only half to do.

Against steps of one Spark (tests "one_number_takes_the_launches_into_the_graph" and
"two_lanes_share_the_memory_as_the_engine_does"):

| Step at c1 | Lanes | Model ms | Measured ms | |
|---|---|---:|---:|---|
| K = 2 | one | 21.49 | 21.73 | an older K08, 0.24 ms slower; the 5.5 µs are fitted here |
| K = 0 | one | **15.31** | **15.03–15.08** | not fitted |
| K = 2 | two, 2762403 | 19.42 | 19.39–19.44 | the bandwidth is fitted here |
| K = 0 | two, 2762403 | **14.20** | **14.29** | not fitted |
| K = 2 | two, 411c82a | 18.45 | 18.45 | the bandwidth is fitted here |

The K = 0 steps are close to the roofline's 15.14 ms, and under it on two lanes, because they stream less: the
engine read the Q2 screen (252 MB) and fell back to the full head (466 MB) twice in 255 steps.
The tuned margin of 10.0 has empirical validation but no [certified bound](V2_SHORTLIST_QUANT.md).
By default the engine now checks every 128th screened step against the full head and uses the
full-head result on disagreement. Misses between audits can go undetected. The roofline of `lossless_k0` reads the full head.

Two more checks that nothing was fitted to: an nsys profile of the one-lane step agrees stage by stage,
within 2.1% in the trunk and 6% in the drafts; and one lane at TP = 2 takes to the nanosecond as long as the
recurrence of §5.1 says for the same acts.

**Two Sparks** `[ESTIMATE]`: the link of ADR-009 and the exchanges of §4.5.

| Step at c1 | Lanes | TP = 1 ms, tok/s | TP = 2 ms | **tok/s** | × | Waited ms | As fast as TP = 1 up to a base time of | G-T3 met up to |
|---|---|---|---:|---:|---:|---:|---:|---:|
| K = 2 | one, blocking | 21.49, 100.6 | 14.79 | 146.1 | 1.45 | 1.30 | 69 µs | never |
| | one, overlapped | 21.49, 100.6 | 14.16 | 152.6 | 1.52 | 0.67 | 113 µs | never |
| | two, 2762403 | 19.42, 111.3 | 11.66 | **185.3** | 1.66 | 0.95 | 104 µs | 25.7 µs |
| | two, 411c82a | 18.45, 117.1 | 11.31 | **191.1** | 1.63 | 0.95 | 97 µs | 30.1 µs |
| K = 0 | one, blocking | 15.31, 65.3 | 10.26 | 97.5 | 1.49 | 0.99 | 59 µs | 17.1 µs |
| | one, overlapped | 15.31, 65.3 | 9.74 | 102.7 | 1.57 | 0.46 | 97 µs | 39.1 µs |
| | two, 2762403 | 14.20, 70.4 | 8.63 | **115.9** | 1.65 | 0.74 | 86 µs | 43.5 µs |
| | two, 411c82a | 13.69, 73.1 | 8.37 | **119.5** | 1.64 | 0.74 | 82 µs | 47.0 µs |

Rates are decode only, at the 2.16 tokens per step of the measured run. `main` counts 2.12 since c4dafdd,
where the first token is a step of its own: the 411c82a row then reads 114.9 → 187.4 tok/s.

- **G-T3 needs the two lanes.** On one lane K = 2 misses 165 tok/s on any link, because 13.5 ms of kernels
  are left. On two it holds with a margin: at the slowest link that passes G-T1 (a base time of 12 µs) K = 2
  is still at 187 tok/s.
- The two sums of §4.5 and the three rows of the first draft step cost 0.09 ms of the 11.31.
- How the lanes share the memory is known from one profile only. With other shares, from half to eight times
  as much for the experts, and the bandwidth fitted again, K = 2 stays between 175 and 193 tok/s (test
  "the_estimate_with_other_parts_for_the_lanes").

**Several streams: gate G-T4.** At c8 the gate asks two Sparks for 1.5 × one Spark and for 1.15 × two
independent engines at c4 each. This is what one Spark serves on `main` at e9a437f, with different prompts, two
drafts a slot at c1 and one from c4 on `[MEASURED: GPU lane; docs/M2_NOTES.md §10 as of 1582b84]`:

| Streams | Rows per step | ms between events, median | Decode tok/s of all streams |
|---:|---:|---:|---:|
| 1 | 3 | 19.18 | 111.6 |
| 4 | 8 | 29.25 | 225.8 |
| 8 | 16 | 45.55 | 292.6 |

At 1582b84, M2_NOTES.md calls this build by its older name, 617613d. Since 9563432 its §10 has a later build,
6562d82, on a calm host. Nothing below was redone with it.

A step takes 12.95 ms, and 2.04 ms more for every row. Two engines share the rows and lose only the first
part: at c4 each they make 451.6 tok/s. So the gate wants 519 tok/s at c8. What two Sparks can be expected to
gain over one (test "two_engines_are_hard_to_beat_at_c8"):

| c8 on two Sparks | × TP = 1 | tok/s |
|---|---:|---:|
| the roofline of this step, launch order of TP = 1 `[ESTIMATE]` | 1.56 | 456 |
| the same, reordered `[ESTIMATE]` | 1.64 | 481 |
| as much as c1 gains on measured kernels `[ESTIMATE]` | 1.63–1.66 | 477–486 |
| **the gate's second clause** | **1.77** | **519** |
| a perfect half of today's step and its payload on the rail, nothing else `[ESTIMATE]` | 1.86 | 543 |

The first clause holds in every row. The second fails: two Sparks as one engine would make about 6% more than
as two. With eight copies of one prompt, whose rows share experts, the gate wants × 1.79 (2 × 259.0 against
332.1 tok/s) and the answer is the same.

The first ADR-009 expected 1.29 × two engines, because in its roofline the rows share more: a step takes 15.0 ms
and 1.4 ms a row `[ROOFLINE: 4 to 8 rows]`, where the engine takes 13.0 and 2.0. Every row brings its own
experts, its recurrent state and its attention: 12.7, 4.5 and 5.5 ms of a c8 step of 42.5 `[MEASURED: GPU lane,
nsys on 919bb23]`. Most of that halves on two Sparks, but it halves on two engines as well, and what is left to
gain is the part that the rows share. Today a second Spark is worth its link for the speed of one stream.

## 6. What ADR-009 had to change

Nothing here contradicts the decision. These are corrections and additions; the text of ADR-009 has all of
them, the last two since 2026-12-23.

| # | ADR-009 had | Found here | Section |
|---:|---|---|---|
| 1 | a rank streams 2,147.7 MB per K = 2 step | 2,149.4 MB: the rescore cannot be halved without an exchange | §2.4 |
| 2 | bytes are counted exactly | whole lines add 32.3 MB per rank and K = 2 step (0.143 ms), 66.7 MB at c8 | §2.5 |
| 3 | 1 µs of skew per exchange, flat | skew is what the clocks show: none for balanced ranks; 111 µs per step corresponds to ±8 µs of kernel jitter, and the cost is quadratic in it | §5.4 |
| 4 | "the slower rank sets the pace" | two ranks move at the mean of their work within one link time; half of a persistent imbalance is paid | §5.4 |
| 5 | TP graphs differ "not in the launch list" | reordering the launches of a latent MoE block hides 60 of 111 exchanges: + 9.5 tok/s, break-even at 115 µs instead of 73 µs. The order is valid at TP = 1 too, so the lists can stay equal | §5.2 |
| 6 | reuse rule: safe because another exchange point lies in between | two banks per point: safe per point, in every interleaving; + 31.4 MB of exchange window per rank | §3.3 |
| 7 | routed experts by id rejected; hidden split chosen | by id costs 0.20 ms, not 0.31; a balanced split by the step's own routes is 0.135 ms *faster* than the hidden split | §2.2, §5.5 |
| 8 | mirror of 12.6 MB per slot, 1.03 ms of one rail | 14.2 MB, 1.16 ms: a GDP checkpoint record holds the convolution windows too (887,808 B per mixer) | §2.3 |
| 9 | mirror "over the second rail" | required, not preferred: on the exchanges' rail one mirror stalls a step by 1.06 ms and eight trip the fallback | §5.6 |
| 10 | restore from the prefix cache at TP = 2: not covered | a GDP checkpoint on the leader holds both halves; restoring a slot must send the follower its half (14.2 MB, 1.16 ms of one rail per restore), or the follower needs its own pool (2.1 GB for 151 GDP checkpoints). The memory plan of §2.6 assumes the first | §2.6 |
| 11 | G-T2: "within the tolerances of CUDA_KERNELS.md §6" | holds on partial sums and logits by three to five orders of magnitude; can fail on a residual at K02's 1e-5 once one BF16 value flips. Name what is compared, or make TP = 1 sum in the rank-root order and compare exactly | §4.3, §4.4 |
| 12 | as built: 52.1 → 69.8 tok/s; "29 tests" | on the measured kernels of today's engine 111–117 → 185–191 at K = 2 and 70–73 → 116–120 at K = 0; the crate has 257 tests, 308 with the RDMA data plane | §5.8, §1 |
| 13 | the exchanges of a draft step carry one row per slot | in the first draft step the Eagle fusion and the mixer carry all 1 + K rows: the engine drafts before the verification says which row counts | §4.5 |
| 14 | one sum for the update of a latent MoE | **two**: `latent_up` and the shared expert. The engine rounds the first before it adds the second; with one sum a correct TP = 2 emits other tokens on 18 of 32 prompts. With 13: 4,100,608 B per K = 2 step instead of 2,994,688, and 86.4 MB of exchange window instead of 62.8 | §4.5 |
| 15 | a replay has at most 127 tokens | only if a mirror that is not there when the next one may be due is a fault; and behind a prefill window of more than 64 rows the window counts instead, unless the first token waits for the mirror of the prompt (1.16 ms) | §4.6 |
| 16 | the flag publishes the payload, and both ranks continue from identical bits | nothing checked either: a damaged message, or a rank with another weight, ended in other tokens and in no error. Now every message and every mirror has a seal, and a wrong one is a fault like a lost link: 16 B a message, 1,776 B per rank and K = 2 step | §3.1, §4.6 |

Two more that are no corrections, and in the text as well. The handshake should compare the plan digest too,
beside `payload_blake3`, the engine version and the kernel build hash; both transports already compare a digest
that the caller makes of these. And G-T4's second clause asks for more than today's engine would gain (§5.8):
for many streams two engines are what ships, until a row costs the engine less.

## 7. Not done, not verified

- **No GPU work.** No kernel has a rank view, no wait sits in a prologue and no post in an epilogue;
  `sparkplug-cuda` and `sparkplug-models` are untouched and the plan is consumed by nothing yet.
- **No link.** `provider::plan` still returns `Tp1(NoRdmaDevice)` on Spark A. The RDMA WRITE data plane
  behind `Transport` exists and has only met a mock verbs provider
  ([V2_RDMA_TRANSPORT.md](V2_RDMA_TRANSPORT.md)). The base time, the rail rate and the visibility of an
  adapter-written flag to `ld.acquire.sys` are as unverified as in ADR-009.
- **No kernel of a rank has been timed.** §5.1 to §5.7 are rooflines. §5.8 starts from measured launches, but
  a rank's half of one is a calculation: the slope through launches of other sizes. Rule 10 says that a small
  matrix has to be split by columns to occupy enough streaming warps; launches from 2.7 MB up lie on the
  line, which speaks for the calculation and does not replace a measurement.
- **The overlapped schedule is a launch order on paper.** It relies on the shortcut read being taken before
  the mixer's write. The fixture gives the same bits in both orders (§4.5), and the engine's two lanes already
  run the routed path beside the mixer; as a single-lane order of launches it has not run on a device.
- **Parity on the model is open.** §4.5 is the engine's arithmetic on a model of width 64 and 4 sublayers, as
  the reference backend computes it. The in-range summation order of the tensor-core kernels is modelled as
  left to right; the bit-exactness route of §4.4 depends on it.
- **Not modelled:** prefill split by position (ADR-009: × 1.95), a step of several streams on measured kernels
  (§5.8 takes the roofline's gain and c1's for it), the proxy thread's own scheduling, loss and
  retransmission on the link, the time a fallback takes (§4.6).

Order of work this suggests, once G-D1 has passed and the link exists: G-T0 with the path MTU recorded;
G-T1 as a loop over one double-buffered exchange point; the rank-root order in K03 and K06 at TP = 1, so
that G-T2 is exact from its first run; the overlapped launch order at TP = 1, measured for a regression
before any rank view exists; then rank views kernel by kernel against `rankops`.

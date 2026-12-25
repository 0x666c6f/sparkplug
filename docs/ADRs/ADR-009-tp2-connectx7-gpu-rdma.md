# ADR-009: TP = 2 over ConnectX-7 — rank views of one artifact, flag-synchronised all-reduce inside the step graph

**Status:** proposed (2026-12-21); revised 2026-12-22 and 2026-12-23 with what `crates/sparkplug-tp` found on
a CPU, change by change in [V2_TP2_NOTES.md](../V2_TP2_NOTES.md) §6. The decision is the same. Version 2,
[ROADMAP.md](../ROADMAP.md) §11 track 1. No version 1 interface changes, and no work on it in the engine
starts before G-D1 passes (grill question 8 says why). On `main` it has, with 112.8 tok/s against 110 at a host
load of 4–6. On a fully busy host (load 20–22) the same code made 105.6, below the gate
`[MEASURED: docs/M2_NOTES.md §1 on main, eb5799b]`. Tags as in [SPEC.md](../SPEC.md), plus
`[PUBLISHED: source]`: read from a public document, not checked on Spark A, and `[MEASURED-CPU: test]`: a test
of `crates/sparkplug-tp`, which shows bits, bytes and counts, and never a time of the link.

Two DGX Sparks run one decode step together. Both map the **same, complete** `.splug` artifact; each
computes the half of every sublayer that its **rank view** selects, and the halves meet in a **one-shot
all-reduce**: each rank writes its FP32 partial sum into memory the peer has registered with the network
adapter (an RDMA WRITE over RoCE), then a sequence number into a flag word, and the kernel that needs the
sum spins on its own flag. The flag is written with `st.release.sys` and read with `ld.acquire.sys`; the
wait sits in the prologue of a kernel the step graph already contains, so the 526 launches of a K = 2
step stay 526 and the host is never called. `libibverbs` and `libnccl` are found with `dlopen` at run
time and linked by nothing. A missing library, a missing device, a mismatching peer or a link that dies
in the middle of a generation all end in the same place: **TP = 1 on rank 0**, with the request kept
alive.

Projection `[ESTIMATE: crates/sparkplug-tp, src/measured.rs and src/overlap.rs, pinned by their tests and
printed by examples/tp2_report.rs]`:

- **On the measured W25 kernel times of the original builds**, c1 `speculative` goes from **111–117 to 185–191 tok/s**
  (step 19.42 → 11.66 ms on one build, 18.45 → 11.31 ms on a later one) and K = 0 from 70–73 to 116–120.
- **On the roofline at 225 GB/s**, c1 `speculative` goes from 111.0 to 174.1 tok/s with the launch order of
  TP = 1 and to 183.5 with a better one (19.31 → 12.31 and 11.68 ms), and c8 `lossless_k0` from 308.5 to
  491.5 and 515.8.
- **For eight streams** the engine of e9a437f would gain about 6% over two independent engines, not the 15% that
  gate G-T4 asks for.

`crates/sparkplug-tp` (CPU only; 214 tests, 256 with its feature `rdma`; 2026-12-23: 266 and 321) has the rank views, the exchange
protocol, an RDMA data plane, the fallback logic, and the whole decode step of the engine's tiny fixture on
two ranks, which emits the engine's tokens, also if the link is cut in the middle of a generation. **No network
adapter, no GPU kernel and no second Spark has taken part in any of it**, and nothing in the engine depends on
that crate.

### Checking a Nano decode budget

The tables below and the plain `tp2_report` reproduce the original W25 study. For both Nano recipes and
the two-sum exchanges (`AsRun`), run the following calculation on Linux. It uses the layout code alone
and opens no adapter.

```bash
cargo run -p sparkplug-tp --features rdma --example tp2_report -- --budget
```

- **Mapped file per rank.** Both ranks map every trunk expert. The MTP experts already use MXFP4
  in both recipes. See [the file layouts](../WEIGHT_FORMAT.md) and `tests/deployment.rs`.
- **Registered window per rank.** The calculation takes the largest payload of each exchange point
  across legal batches. The first Eagle projection and draft mixer take every verification row.
  Later drafts take one row per entry. Host proposals widen verification without adding MTP points.
  Both banks include seals. The layout includes the aligned send and receive areas, flags, doorbells,
  headers and both mirror channels per slot. The old estimate accounts for mirror storage separately.
  The report gives ring entries per slot and excludes scratch, prefill, KV, checkpoints and allocator rounding.
- **Limits.** `[MEASURED-CPU]` With up to 16 entries and 32 rows, native K = 5, 6 and 7 need 126, 131
  and 136 points. The existing stride admits 128. The last two graphs are refused before allocating
  mailboxes. The executable tiny decoder supports up to two drafts. No GPU decoder or link throughput
  follows from these sizes.

## Context

**What a step costs.** A decode step is bandwidth-bound: `step = streamed bytes ÷ bandwidth + launches ×
2.5 µs` ([SPEC.md](../SPEC.md) §4.1). A second machine helps only by halving the bytes each machine
streams. Tensors split three ways: by output rows (whole 16-row tiles), by input columns (whole 128-byte
lines of each tile, as `ksplit` of K03 already does), or not at all.

| Per K = 2 step at c1 | MB | A rank streams | Source |
|---|---:|---:|---|
| Tensors and state a rank reads half of | 3,800.6 | 1,900.3 | `[ESTIMATE]` from [SPEC.md](../SPEC.md) §4.2 and [WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §8.4, tensor by tensor in `src/rankview.rs` |
| Read in full by both ranks: router gates 88.1, `moe.latent_down` 68.1, k and v rows of `dsa.qkv_proj` 13.0, `dsa.indexer.wq_b` 13.0, indexer key projection 6.5, KV gather 30.3, indexer scan 7.4, drafter 19.3, the rescore of `speculative` 3.4 | 249.0 | 249.0 | same |
| **Streamed bytes** | **4,049.7** | **2,149.4** (53.1%) | |
| **In whole 128-byte lines**, as the memory system moves them ([CUDA_KERNELS.md](../CUDA_KERNELS.md) §1.2 rule 10) | 4,049.7 | **2,181.6** (53.9%) | half of a W2 scale line is unused in every expert a rank reads |

The rescore cannot be halved: no rank knows how the best tiles of a row fall on the two halves of the
vocabulary without an exchange, which costs more than the tiles.

**What the link is.** Facts reported by owners of Spark pairs, none verified here:

- One QSFP cage appears as two RDMA devices (`rocep1s0f0`, `roceP2p1s0f0`), each behind its own PCIe
  Gen5 x4 link, because the GB10 offers no wider link. One device ("rail") carries 92–98 Gb/s in
  `ib_write_bw`; both carry 196 Gb/s; a second cable adds nothing
  `[UNVERIFIED: forums.developer.nvidia.com/t/350417, /t/376298, /t/363461]`.
- A pair can negotiate 200 G and carry 13 Gb/s until both ends reboot with the cable in place; the state
  returns after a hot-plug `[UNVERIFIED: forums.developer.nvidia.com/t/363461,
  dataiku.com/tech-blog/two-nvidia-dgx-sparks-one-cluster]`.
- "GPU Direct RDMA is not implemented on Spark" `[UNVERIFIED: forums.developer.nvidia.com/t/350417, post
  20]`; a user registered `cudaHostAlloc` memory with `ibv_reg_mr` and measured 105–108 Gb/s
  `[UNVERIFIED: forums.developer.nvidia.com/t/363461, post 4]`.
- No latency measurement of the link exists in those threads. The only published figure for GPU-initiated
  small messages is NCCL's: a ping-pong round trip of 16.7 µs with the GPU ringing the doorbell and
  18.0 µs through a host proxy thread, on H100s over InfiniBand `[PUBLISHED: arXiv 2511.15076]`.

**What Spark A has today** `[MEASURED-CPU: cargo test -p sparkplug-tp --test no_link_dependency, 2026-12-21]`:
`libibverbs.so.1` loads and exports every function of the data plane, `ibv_reg_dmabuf_mr` included; it
lists **no RDMA device**; `libnccl` is not installed. The PCI bus shows no ConnectX function behind
either Gen5 x4 root port `[MEASURED: sysfs, read-only]`. The probe therefore plans `Tp1(NoRdmaDevice)`.
Bring-up of the link is the first task of this track, and the fallback is what runs until then.

**What the flags are.** TensorRT-LLM's custom all-reduce synchronises GPUs of one machine with
`st.global.release.sys.b32` and `ld.global.acquire.sys.b32` on a flag per rank, for `__CUDA_ARCH__ ≥ 700`
`[PUBLISHED: apache.googlesource.com/tvm, 3rdparty/tensorrt_llm/custom_allreduce_kernels.cu]`, and
NVIDIA's atomics ABI maps C++ release stores and acquire loads to `st.release.<scope>` and
`ld.acquire.<scope>` `[PUBLISHED:
docs.nvidia.com/cuda/ptx-writers-guide-to-interoperability/atomic-abi.html]`. There the writer is another
GPU. Here the writer of a received flag is a network adapter; grill question 3 is about that difference.

## Considered options

| Option | Why not |
|---|---|
| **Rank views of one artifact; one-shot all-reduce fused into the producing and consuming kernels; flags in registered memory; providers by `dlopen`; fallback to TP = 1** | **chosen** |
| Host-initiated `ncclAllReduce` at each exchange | 111 host round trips per step, each a stream synchronisation and a library call: at 30–50 µs each `[ASSUMPTION]` they cost 3.3–5.6 ms of the 8.3 ms of streaming TP saves, and the step is no longer one graph |
| Pipeline parallelism: blocks 0–19 on A, 20–39 on B | one hand-off per step, but every token still streams every byte once: c1 does not move. It doubles throughput only with two requests in flight, which two independent engines also do |
| Two independent engines behind a balancer | the baseline to beat, not a design: 0% at c1. For eight requests the roofline has 391.0 tok/s against 491.5–515.8 for TP = 2 `[ESTIMATE]`, because TP = 2 streams the dense trunk once per step instead of once per machine. On the engine of e9a437f the lead is about 6% (question 7) |
| Half the weights on each machine | no fallback (neither machine can serve alone), a new artifact layout, and nothing gained: 31.8 GB fits each Spark four times |
| Routed experts split by expert id | the 22 experts of a step fall unevenly on two ranks (binomial: about 17% mean imbalance `[ESTIMATE: √(2 ÷ (π · 22.18))]`). The link hides a third of what that costs, and 0.20 ms per K = 2 step is left; a split along the hidden dimension is exact |
| Whole experts dealt out by the step's own routes | possible, because both ranks run the router and know the routes before any expert is read. On paper 0.135 ms per K = 2 step *faster* than the hidden split, whose half-used scale lines it avoids `[ESTIMATE]`. Not chosen on paper: to be decided on a GB10 when K06 has a rank view |
| Ring all-reduce | the same bits at two ranks, two writes in sequence instead of one round `[MEASURED-CPU: crates/sparkplug-tp allreduce tests]` |
| NVSHMEM or MPI with UCX | the same operation (put and signal) behind more libraries; NCCL's device-side interface is NVIDIA's supported route to a GPU-rung doorbell and is used when present |
| TP-style prefill (all-reduce at prefill) | the 101 exchanges of a pass over 8,192 rows are 10.8 GB: 0.88 s of one rail against a 2.3 s prefill `[ESTIMATE]`. Prefill is split by position instead |

## Decision details

**Ranks and artifact.**

- Rank 0 is the **leader**: HTTP server, tokenizer, sampler, prefix cache. Rank 1 is the **follower**: it
  runs the same graphs on its rank view and holds no request state that the leader could not rebuild.
- Both ranks map the same file. The handshake compares `payload_blake3`, the engine version, the kernel
  build hash and the digest of the rank-view plan; any difference is a fallback, not a warning.
- A **rank view** is a function of geometry, not a property of the file: for a row split, tiles
  `[0, n/2)` or `[n/2, n)`; for a column split, the first or second half of each tile's 128-byte lines.
  [WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) does not change.

**The split.** Exchanges are all-reduces of FP32 partial sums unless noted.

| Sublayer | A rank computes | Both ranks compute | Exchanges |
|---|---|---|---:|
| GDP mixer (32) | its 12 of 24 heads: rows of `wqkv_gate`, their state, their 64-value norm, its columns of `o_proj` | K02 | 1 × `[M, 3072]` |
| DSA mixer (8) | its 8 of 16 query heads: q rows of `qkv_proj`, attention, its columns of `o_proj` | k and v rows, the KV arena, the indexer and its top-2,048 selection | 1 × `[M, 3072]` |
| Latent MoE (28) | 2,048 of the 4,096 hidden units of every routed expert and of the shared expert (rows of W1, columns of W2); its columns of `latent_up` | router gate and selection, `latent_down`, the latent norm | 2: `[M, 768]` before the latent norm; `[M, 2 × 3072]` at the end, `latent_up` and the shared expert side by side |
| Dense MLP (4) | 6,144 of 12,288 hidden units | K02 | 1 × `[M, 3072]` |
| Head | half of the vocabulary: Q2 screen and rescore, or half of the full head | sampling and verification | 1 merge of candidates |
| Draft step (K) | as above, with the Eagle fusion split by columns | as above | 5 |

- A K = 0 step has **101** exchanges, a K = 2 step **111**. One rank sends 4,100,608 B per K = 2 step at c1:
  44 × 36,864 for the mixers and dense MLPs, 28 × (9,216 + 73,728) for the latent MoEs, 1,536 for the head,
  101,888 and 52,736 for the two draft steps `[MEASURED-CPU: rankview test
  "the_exchanges_as_run_carry_two_sums_and_the_window_of_the_first_draft"]`. The seals (below) add 16 B a
  message, 1,776 B a step.
- **Behind a latent MoE the ranks exchange two sums, not their total.** The engine rounds `latent_up` to BF16
  before it adds the shared expert, and a rank that sends the total of its two partials leaves the other no
  way to do that. With one sum a *correct* TP = 2 keeps the engine's 256 tokens on 14 of the fixture's 32
  prompts, with two on all 32 `[MEASURED-CPU: tests/fixture_step.rs
  "one_sum_for_the_update_of_a_latent_moe_changes_the_tokens"]`.
- **The first draft step carries all 1 + K rows** in the exchanges of its Eagle fusion and its mixer, because
  the engine drafts before the verification says which row counts. With the second sums that costs 0.09 ms per
  K = 2 step `[ESTIMATE]`.
- Both ranks add in rank order, `p0 + p1`, once, in FP32; the consuming K02 rounds to BF16. Both ranks
  therefore continue from identical bits, which the duplicated router, indexer and sampler rely on. The seal of
  each message shows whether they still do (below).
- TP = 2 equals TP = 1 **bit for bit if TP = 1 adds in rank-root order**, every cut sum as (rank 0's part) +
  (rank 1's part). Against the orders the engine uses today it agrees within the kernel tolerances of
  [CUDA_KERNELS.md](../CUDA_KERNELS.md) §6: two half sums added at the end are not one sum. The fixture's whole
  decode step does both on two ranks: it has the bits of one rank in rank-root order, and it emits the tokens
  of the engine as built in all 80 generations of 256 tokens `[MEASURED-CPU: tests/fixture_step.rs]`. The
  fixture is 64 values wide and four sublayers deep; the model is gate G-T2.

**Exchange protocol.**

- Each rank owns an **exchange window**: page-locked host memory, registered once with `ibv_reg_mr` and
  once with `cudaHostRegister`, 88.3 MB for eight slots with a draft each. Every exchange point has two **banks** in
  it, each with a send area, a receive area and an 8-byte flag; the window also holds the local flags that the
  proxy watches and an abort word. [V2_RDMA_TRANSPORT.md](../V2_RDMA_TRANSPORT.md) §3.4 has the layout. The
  CUDA backend adds a fault word. (2026-12-23: a step program takes 16 slots and 32 rows since c533a09. With a draft
  each they need 176.7 MB.)
- Send: the producing kernel's epilogue leaves the partial in the send area and stores the sequence
  number `round · 128 + point + 1` in a local flag with `st.release.sys`. `round` counts the uses of the point:
  in a step graph it is the step. A write of the payload and then a write of the flag reach the peer on **one
  reliable queue pair**, whose in-order delivery makes the flag the publication of the payload.
- Who posts the two writes is a **data plane**, chosen at start: a host **proxy** thread pinned to one
  core that spins on the local flags (default; needs `libibverbs` only), or the device itself through
  NCCL's GPU-initiated networking (only if `libnccl` ≥ 2.28.7 is found and measures faster). The proxy exists
  and has run on mock adapters `[MEASURED-CPU: tests/rdma_mock.rs]`; NCCL's path is not written.
- Receive: the consuming kernel's prologue spins on its receive flag with `ld.acquire.sys` until it
  equals the sequence number, checking the abort word and an iteration budget.
- **Seal.** A flag says that a message has come, not that it is whole, nor that the two ranks still compute the
  same. A damaged sum, or one over other experts, is a number like any other: the generation would go on, with
  other tokens. So a message has four words behind its values: a checksum of the message and its flag value, and
  a witness, a digest of what the sender's part rests on and the receiver must have computed too (the input of
  every part that is cut, the KV rows, what the indexer and the router pick). The receiver looks at both before
  it uses a value; a wrong one is a fault. A seal does not show what a rank gets wrong with its own half of the
  weights, since both ranks add the same wrong sum. So far only the fixture's decoder has it, on a CPU
  `[MEASURED-CPU: tests/fixture_fallback.rs]`. No kernel computes a digest yet, and its cost is not measured.
- **Reuse rule.** A mailbox holds one message and nothing acknowledges it. Round `u` of a point uses bank
  `u mod 2`. A rank writes a bank again only after it has completed the round in between, and that needed a
  message the peer sent after it had read the bank. So no message is overwritten unread, in any order of the
  two ranks' moves and whatever lies between two uses of a point `[MEASURED-CPU: collective test
  "every_interleaving_of_a_single_point_loop_is_safe_with_two_banks_and_not_with_one"]`. The second bank is
  half of the window and adds no message. With one bank, as this record first had it, the rule was a property
  of the whole graph: safe only because another exchange point lay in between.
- One step graph per batch size, as at TP = 1; the TP graphs differ in the rank view constants and in
  the prologues and epilogues, not in which kernels they launch.
- **The order of the launches inside a latent MoE block may change.** Its routed path reads the shortcut and
  not the mixer's sum, so the mixer's exchange can cross while the routed experts run, and the latent exchange
  while the shared expert runs. That hides 60 of the 111 exchanges behind work a rank has anyway: 9.4 tok/s on
  the roofline `[ESTIMATE]`, and no bit of the fixture's step changes `[MEASURED-CPU: tests/fixture_step.rs]`.
  The order is valid at TP = 1 too, and the engine's second lane
  ([ADR-013](ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §3) already runs the routed path beside the mixer.

**Providers.**

- `dlopen("libibverbs.so.1")`, then `"libibverbs.so"`; `dlopen("libnccl.so.2")`, then `"libnccl.so"`;
  `RTLD_NOW | RTLD_LOCAL`; never closed. The one-Spark build has no reference to either
  `[MEASURED-CPU: the test binary maps neither before the probe]`.
- `ibv_post_send` and `ibv_poll_cq` are inline functions of `verbs.h` that call through the function
  table of the opened context; the engine carries its own declaration of that table. 241 sizes, offsets and
  constants match the rdma-core 50.0 header of Spark A `[MEASURED-CPU: tests/verbs_layout.rs]`, and every rail
  proves the table at start by posting one write to itself `[UNVERIFIED on an adapter: it has run on mock
  adapters only]`.
- `plan(ranks, probe)` gives `Tp2 { devices, data_plane }` or `Tp1(reason)`: `Requested`,
  `VerbsMissing`, `VerbsIncomplete`, `NoRdmaDevice`, `NoConnectX7` (only other adapters, or Soft-RoCE),
  `UnsupportedWorld`. (2026-12-23: the `data_plane` of `plan` is the host proxy, whatever NCCL the probe found.
  `plan_measured` takes a measurement of both data planes and gives the doorbell to the device only if NCCL offers
  it and it measured faster. No such measurement exists.)
- Proposed flags: `--tp 2 --tp-peer ADDR`; `--tp-strict` turns every fallback at start into an error.

**Fallback to TP = 1.**

- *At start:* the plan above, a failed handshake, or a link below 90 Gb/s per rail in the bring-up check.
- *In a step:* a wait that exhausts its budget (2 ms, about 170 mean exchanges) sets the fault word and
  falls through with zeros; the abort word is sticky, so every later wait of the graph returns at once and
  the graph ends in bounded time. The host discards the step — rollback is two integers, as for a
  rejected draft. A message behind a wrong seal is the same fault.
- *State:* the follower's half of the GDP state (14.2 MB per slot, the convolution windows included) is
  mirrored to the leader on the 64-token grid, into two alternating regions; 1.16 ms of one rail per GDP
  checkpoint `[ESTIMATE: 14,204,928 B at 98 Gb/s]`. **The second rail is required for it.** On the rail of the
  exchanges one mirror stalls a step by 1.06 ms, and eight slots at the same grid point would hold the rail for
  9.3 ms, past the budget of a wait `[ESTIMATE]`. A mirror that is not there when the next one may be due is a
  fault, like an exchange that does not come: otherwise the exchanges could go on over one rail while the other
  delivers nothing, and nothing would bound the replay. A mirror has a seal too, and behind a wrong one it counts
  as not there. The KV arenas and the indexer are on both ranks already.
- *Prefix cache:* a GDP checkpoint of the leader holds both halves. A slot restored from it at TP = 2 needs
  the follower's half sent over: 14.2 MB, 1.16 ms of one rail `[ESTIMATE]`. The alternative, a pool on the
  follower, takes 2.1 GB for the same 151 GDP checkpoints and is not planned.
- *Recovery:* the leader restores both halves at the newest GDP checkpoint the follower delivered,
  replays at most 63 tokens (127 if the last one was still in flight) with the prefill kernels — the
  path of a prefix-cache restore — and continues the request at TP = 1. (2026-12-23: at the newest one that the
  leader has of both ranks. The follower can be one ahead, and for that one the leader has no half of its own.)
  Behind a prefill window of more than
  64 rows the window takes the place of the 64. The first token should therefore wait for the mirror of the
  prompt, 1.16 ms `[ESTIMATE]`, so that this cannot happen to an answer that has begun; the fixture, with
  windows of 16 rows, does not show it. The fixture gives the same bits for a cut in front of any message of a
  generation `[MEASURED-CPU: tests/fixture_fallback.rs]`, and the mock the same values for a fault before any
  exchange of a step and with a lost GDP checkpoint
  `[MEASURED-CPU: session tests, 6 fault positions, 2 algorithms, 2 and 3 ranks; tests/rdma_mock.rs with a cut
  cable]`. A damaged message and two ranks that have parted end here too, with the same bits on the fixture. The
  replay therefore writes the KV rows since that GDP checkpoint again: after such a fault the leader's may be the
  wrong ones.
- TP = 2 is re-armed only between requests and only by a passed bring-up check; there is no flapping.
- If rank 0 fails, serving stops, as at TP = 1. This design adds speed, not availability.

**Prefill** is split by position, not by tensor: rank 0 takes rows `[0, n/2)`, rank 1 rows `[n/2, n)`,
one mixer behind, because it needs rank 0's GDP state and KV rows at the split position (0.9 MB and 2.7
MB per mixer). Speed-up `2 ÷ (1 + 1/40)` = **1.95** `[ESTIMATE]`: the G-P1 probe would go from 1.703 s to
about 0.87 s. Possible only because both ranks hold all weights.

**Projections** `[ESTIMATE]`. The link: a *base* of 8.7 µs one-way for a small write and its flag (half the
published proxy round trip) and 98 Gb/s on one rail, both `[ASSUMPTION]` until G-T1. Both ranks and the link
run on one time axis, so an exchange costs a rank what it *waits* for the peer's partial and no flat price. A
rank streams whole lines. Two ranks in lock-step move at the mean of their work while they are less than one link time
apart, not at the pace of the slower one: kernels that vary by ±8 µs from launch to launch would add 0.1 ms to
a step, and half that variation a quarter of it ([V2_TP2_NOTES.md](../V2_TP2_NOTES.md) §5.4).

*The roofline of [SPEC.md](../SPEC.md) §4.1*, `bytes ÷ bandwidth + launches × 2.5 µs`. With the launch order of
TP = 1 a rank waits at all 111 exchanges of a K = 2 step, 1.30 ms; reordered, at 51 of them, 0.67 ms:

| Step | TP = 1 ms, tok/s | TP = 2, order of TP = 1 | × | TP = 2, reordered | × |
|---|---:|---:|---:|---:|---:|
| c1, K = 2, `speculative`, 225 GB/s, 57.14% acceptance | 19.31, 111.0 | 12.31, **174.1** | 1.57 | 11.68, **183.5** | 1.65 |
| same at the live acceptance of 52.71% | 19.31, 106.4 | 12.31, 166.8 | 1.57 | 11.68, 175.9 | 1.65 |
| same at 273 GB/s | 16.15, 132.7 | 10.61, 202.0 | 1.52 | 9.97, 214.8 | 1.62 |
| c1, K = 0, `lossless_k0`, 225 GB/s | 15.14, 66.1 | 9.66, 103.5 | 1.57 | 9.14, 109.4 | 1.66 |
| c8, K = 0, `lossless_k0`, 225 GB/s | 25.93, 308.5 | 16.28, 491.5 | 1.59 | 15.51, 515.8 | 1.67 |

*The kernel times of today's engine at c1*, every launch timed on a GB10 `[MEASURED: GPU lane, 2026-12-21]`. A
rank's half of a launch is its fixed time plus its bytes at the rate its kernel shows over launches of several
sizes ([V2_TP2_NOTES.md](../V2_TP2_NOTES.md) §5.8). Two numbers are fitted, both at K = 2: what a launch saves
inside a graph, and for each build the bandwidth its two lanes share. The K = 0 step then comes out at 14.20 ms,
where 14.29 were measured. Two lanes are the engine's dual stream
([ADR-013](ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §3). K = 0 reads the Q2 screen here and the full head above.
The screen uses an empirically validated margin of 10.0 without a certified bound
([V2_SHORTLIST_QUANT.md](../V2_SHORTLIST_QUANT.md)). Periodic audits now check this tuned margin
by comparing emitted tokens with full-head samples and repairing disagreements before emission.

| Step at c1 | Lanes, build | TP = 1 ms, tok/s | TP = 2 ms, tok/s | × |
|---|---|---:|---:|---:|
| K = 2, 2.16 tokens per step | one, reordered | 21.49, 100.6 | 14.16, 152.6 | 1.52 |
| | two, 2762403 | 19.42, 111.3 | 11.66, **185.3** | 1.66 |
| | two, 411c82a | 18.45, 117.1 | 11.31, **191.1** | 1.63 |
| K = 0 | one, reordered | 15.31, 65.3 | 9.74, 102.7 | 1.57 |
| | two, 2762403 | 14.20, 70.4 | 8.63, 115.9 | 1.65 |
| | two, 411c82a | 13.69, 73.1 | 8.37, 119.5 | 1.64 |

`main` counts 2.12 tokens per step since the first token is a step of its own (c4dafdd). In that count the
411c82a row reads 115 → 187 tok/s.

| c1, K = 2, tok/s if… | Roofline, order of TP = 1 | Roofline, reordered | Measured kernels, 411c82a |
|---|---:|---:|---:|
| the link is as assumed | 174.1 | 183.5 | 191.1 |
| the exchange base is 4.4 µs and both rails carry payload | 183.7 | 188.8 | 199.9 |
| the exchange base is 26 µs (three times the assumption) | 150.6 | 170.6 | 169.4 |
| Break-even with TP = 1 at an exchange base of | 72 µs | 114 µs | 97 µs |

**Gates** `[GATE]`, proposed, each with the same mode tags on both sides:

| Gate | Passes when |
|---|---|
| **G-T0** link | both rails ≥ 92 Gb/s in `ib_write_bw`, with the path MTU on record; 10⁹ checksummed flag exchanges without a stale or torn read |
| **G-T1** exchange | one-shot all-reduce of 36,864 B inside a graph, looped over one exchange point with its two banks: median ≤ 15 µs, p99.9 ≤ 40 µs |
| **G-T2** parity | TP = 2 against TP = 1: the exchanged sums and the logits within the tolerances of [CUDA_KERNELS.md](../CUDA_KERNELS.md) §6; G-X1's 32 prompts emit the same tokens at temperature 0. If TP = 1 adds in rank-root order: every bit |
| **G-T3** c1 | `speculative` ≥ 165 tok/s and `lossless_k0` ≥ 90 tok/s (1.5 × G-D1 and G-D0) |
| **G-T4** c8 | ≥ 1.5 × TP = 1 at c8 **and** ≥ 1.15 × two independent engines at c4 each |
| **G-T5** fault | the cable pulled during a generation: the response continues, stalls ≤ 0.5 s, and passes G-T2 against a TP = 1 run |

Where they stand before any hardware:

- **G-T2** names what it compares, because "within tolerance" on every tensor would fail a correct TP = 2: a sum
  that differs in its last bits rounds to another BF16 value about once in 2,000 to 30,000, and one such value in
  a row of the residual exceeds the 1e-5 that K02 is held to `[MEASURED-CPU: tests/parity.rs]`. (2026-12-23: it can
  exceed it, and need not. And K02 is held to the 1e-5 before it stores the row.) The tiny fixture passes the gate
  on a CPU, in its strict form too.
- **G-T3** needs the engine's two lanes: on one lane the measured kernels miss 165 tok/s over any link. On two
  it holds up to an exchange base of 26–30 µs at K = 2 and 43–47 µs at K = 0 `[ESTIMATE]`.
- **G-T4** has a first clause that the estimates meet (× 1.64) and a second that they miss: two engines at c4
  make 2 × 225.8 tok/s on e9a437f `[MEASURED: docs/M2_NOTES.md §10 as of 1582b84]`, so it asks for × 1.77 over one
  Spark at c8 (question 7).
- **G-T5** passes on the tiny fixture but for its 0.5 s, about which a CPU says nothing. With the link cut once
  in each of 80 generations of 256 tokens, a leader that goes on adding as the engine does today emits the
  engine's tokens in all of them, and one that adds in rank-root order gives every bit of an unbroken run
  `[MEASURED-CPU: tests/fixture_fallback.rs]` ([V2_TP2_NOTES.md](../V2_TP2_NOTES.md) §4.6).

## Consequences

- TP = 2 is a second set of graphs and one registered exchange window in the CUDA backend; none of the
  six traits and no section of the artifact changes. Telemetry gains `tp` (1 or 2), `tp_fault_total`, the
  exchange time per step and the data plane.
- Each machine needs the whole artifact resident. For the reference Nano files that is 31,794,925,568 B
  per rank for `w25-int4-mxfp8` or 54,343,503,872 B for `mxfp4` `[MEASURED-CPU]` (`tp2_report --budget`).
- A proxy data plane spends one of 20 cores spinning.
- The roofline projections are at the 5,633-token bench prompt. The indexer scan is read in full by both
  ranks, so a long context costs TP = 2 the milliseconds it costs TP = 1: 164.2 tok/s at 131,072 tokens
  and 139.6 at 524,288, reordered 172.6 and 145.6 `[ESTIMATE]`. Splitting the scan by position is listed in
  [V2_IDEAS.md](../V2_IDEAS.md) §4.
- The follower holds nothing that cannot be rebuilt: it can be restarted, re-handshaken and re-armed
  between requests.
- `crates/sparkplug-tp` stays out of the engine until G-T0. Its `Transport` trait has the verbs data plane
  behind it (feature `rdma`, off by default: [V2_RDMA_TRANSPORT.md](../V2_RDMA_TRANSPORT.md) §3), and its mock
  fabric and mock adapters remain the test doubles of the data plane and of the fallback logic.
- Unverified today and first on the bring-up list: the ConnectX-7 is not enumerated on Spark A; no latency
  figure exists for the link; the data plane has met no real adapter; visibility of an adapter-written flag to
  `ld.acquire.sys` (question 3); what a kernel takes for half of its bytes, since no rank view has run on a GPU;
  what the digests of the seals cost in a kernel;
  whether NCCL's GPU-rung doorbell works on a GB10 at all.

## Adversarial grill-me Q&A

**1. A step is bandwidth-bound and an exchange costs microseconds 111 times. Why would two machines beat
one?** Because the bytes fall faster than the exchanges add. A rank streams 2,181.6 MB in whole lines
instead of 4,049.7: 8.30 ms saved at 225 GB/s. The exchanges cost 1.30 ms of waiting, or 0.67 ms once those
that can hide do. TP = 2 breaks even at an exchange base of **72 µs**, eight times the assumption, and
reordered at 114. What does not shrink is the 249.0 MB both ranks read and the 1.32 ms of launches, which is
why the factor is 1.57 to 1.65 and not 2.

**2. "Zero link-time dependency." Prove it, and say what it costs.** The proof is a test:
`tests/no_link_dependency.rs` reads `/proc/self/maps` before the first probe and finds neither library,
then finds `libibverbs` after it. The crate's only dependency is `libc`. The cost is that the engine
carries its own declarations of the 18 verbs it resolves and of the context's function table, and must
check them itself: a test holds them against the installed header, and every start writes one word to
itself. NCCL's device-side interface is C++ headers compiled into kernels, so the GPU-rung doorbell would be
a **build-time** option of the kernel library — still nothing at link time, and not the default.

**3. `st.release.sys` and `ld.acquire.sys` order threads of one program. The flag you wait for is written
by a network adapter. Is that even defined?** No, and the ADR does not pretend it is. Three things carry it.
The adapter writes into page-locked host memory, which on the GB10 is the same DRAM the device reads;
kernels already read host-registered memory (`HostRegisterSupported` 1, a device atomic on pinned memory
costs 0.4 µs `[MEASURED: M0_NOTES.md]`). The reliable queue pair delivers the payload before the flag.
And `ld.acquire.sys` keeps the load in the spin loop from being hoisted and orders the payload reads
after it. The device-to-proxy direction *is* covered: release store on the device, acquire load on the
host thread. The adapter-to-device direction is G-T0: 10⁹ checksummed exchanges. No test of the data plane
answers it before that, since the mock adapters write in order by construction. If one read is stale, the
receive side moves to `.mmio` loads or to NCCL's signals, which exist for this, and the rest stands. Since
2026-12-23 the protocol has an answer for such a read: its seal is wrong, so it is a fault and not a sum, and the
request goes on at TP = 1. Whether it happens is still for G-T0 to say.

**4. Ring or one-shot? TensorRT-LLM has a selector with three strategies.** One-shot. At two ranks the
two give the same bits; the ring needs two writes in sequence, one-shot one round of two concurrent
writes `[MEASURED-CPU: Algorithm::depth, allreduce tests]`. TensorRT-LLM's own selector picks one-shot for
every message up to its workspace when the world is two `[PUBLISHED: custom_allreduce_kernels.h,
SelectImplementation]`. The payload is 36,864 B at c1, K = 2 and 98,304 B at c8, K = 0, and twice that behind
a latent MoE. The ring stays in the crate as the reference the one-shot is checked against, and for a world
this design does not plan.

**5. A kernel that spins on a flag inside a CUDA Graph can hang the graph, the stream and the process.
What bounds it?** Three things, none of them a host call in the step. An iteration budget in every wait
(2 ms). A sticky abort word in the exchange window that the proxy thread, the watchdog of the control
connection or a faulting kernel can raise, and that every wait checks. And fall-through: a wait that
gives up writes the fault word and continues with zeros, so the graph always ends; the host then
discards the step. The mock has the same three and its tests cut the link at six positions of a step.

**6. The cable is pulled at token 700 of a generation. Rank 1 held half of the GDP state. What does the
user see?** A pause, then the rest of the answer at TP = 1 speed. The leader has its own half up to date,
the follower's half as of the last GDP checkpoint, both KV arenas and the tokens. It restores,
replays at most 63 tokens (127 in the worst case) through the prefill kernels, and continues:
`[ESTIMATE]` 0.05–0.2 s, bounded by G-T5 at 0.5 s. Telemetry shows `tp` going from 2 to 1 and one
`tp_fault`. In the mock the replayed outputs are compared with what was emitted before the fault:
zero mismatches. In the engine the replay runs TP = 1 kernels, so the continuation equals an unbroken
run within tolerance, and bit for bit only if TP = 1 adds in rank-root order.

**7. Why not two independent engines and a load balancer? It works today.** At one request it gives
nothing, and c1 is what this project is measured on. At eight requests it is a better answer than the first
version of this record said. The roofline gives two engines with four slots each 391.0 tok/s and TP = 2
491.5–515.8 (× 1.26–1.32): a TP = 2 step streams the 2,204.4 MB dense trunk once for eight rows, two engines
stream it twice. Today's engine spends its time differently. Its step takes 13 ms and 2.0 ms more for every row,
from 3 rows to 16 `[MEASURED: c1, c4 and c8 on e9a437f, docs/M2_NOTES.md §10 as of 1582b84]`: every row brings
experts of its own, its recurrent state and its attention. Two engines share the rows and lose only the 13 ms.
At c4 each they make 2 × 225.8 = 452 tok/s; TP = 2 at c8 would make about 480 `[ESTIMATE: 292.6 × 1.64]`, and
G-T4 wants 519. **So for many streams replication is what ships** until that changes, and G-T4 is defined
against it for that reason. TP = 2 is worth its link for the speed of one stream. (Since 9563432 that §10 has a
later build, 6562d82; nothing here was redone with it.)

**8. 185–191 tok/s rests on an exchange nobody has measured on this hardware.** Yes. The published figure
is from H100s and InfiniBand; Spark threads report throughput only. So the table carries the sensitivity:
three times the assumed base still gives 169.4 tok/s, and break-even is at 97 µs. What a kernel takes for
half of its bytes is a calculation too, and no rank view has run on a GPU to check it. The larger risk used
to be the build: TP divides only time spent streaming, and 6.5 ms of M1's
19.2 ms step were not, so a second machine would have passed a gate that one machine is meant to pass. Hence
the rule in the status line, G-D1 first. That gate has passed, and what the build costs TP = 2 today is in the
second table: × 1.52 on one lane, × 1.63 to 1.66 on two.

**9. GPUDirect RDMA is reported as not implemented on Spark. Does that not end "GPU-driven RDMA"?** It
ends one reading of it. A GB10 has one pool of unified memory and nothing else, so the exchange window
is host memory registered twice, and no peer-memory module is involved; a Spark owner has registered
`cudaHostAlloc` memory with `ibv_reg_mr` and run the link at full rate. "GPU-driven" then means that
kernels drive the protocol and no host code runs per exchange *in the step*: with the proxy, a host
thread posts writes that kernels asked for; with NCCL's doorbell, not even that. The published cost of
the proxy against the doorbell is 18.0 against 16.7 µs per round trip.

**10. Does this change a version 1 interface, the artifact, or what `lossless_k0` promises?** No
interface and no byte of the artifact. `lossless_k0` promises parity with the reference backend within
stated tolerances; TP = 2 is held to the same tolerances by G-T2 and reports `tp = 2` next to the mode
tag. What it cannot promise is the token stream of a TP = 1 run at a near-tie: that is true between any
two orders of summation, and G-T2 measures it on G-X1's prompts instead of assuming it. The way out is in the
engine's hands and changes no format: if TP = 1 forms every cut sum as first half plus second half, and each
half in the order a rank uses, the two agree bit for bit ([V2_TP2_NOTES.md](../V2_TP2_NOTES.md) §4.4).

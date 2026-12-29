# sparkplug — CUDA kernel inventory for `sm_121a`

Status: as built on `main` at `359a852`: the design, with paragraphs marked "As built" where the kernels differ
from it. Date: 2026-12-23.
Vocabulary: [GLOSSARY.md](GLOSSARY.md). Byte layouts: [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md). How the
host drives these kernels: [ARCHITECTURE.md](ARCHITECTURE.md) §5–§8. Source tags (`[STUDY §n]`,
`[WT:path]`, `[SCU:path]`, `[CKPT]`, `[TOOL]`, `[ESTIMATE]`, `[ASSUMPTION]`, `[UNVERIFIED]`) are defined
in [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §0.

**The design: 14 kernel families (K01–K14), a `.cu` file and a launcher for each, 30 `__global__` entry points.
As built: 21 `.cu` files, 62 `__global__` kernels and 16 launchers (`spk_k_*`), one for each family and two for
the EAGLE-3 drafter.** The entry points in the tables of §2 and §3 are the design's; §2 also names the kernels
that do their work.

**As built (M1).** The 14 launchers were first built in 10 files with 23 `__global__` entry points (families
that share operand decode share a file and templates), plus the residency probe's `stream.cu`. Paragraphs marked
"As built (M1)" below record where that implementation differs from this design and what was measured; the
full account is [M1_NOTES.md](M1_NOTES.md).

**As built (M2).** Families have grown files of their own since: K03 and K06 for the rows of several slots
(`k03_batch.cu`, `k06_batch.cu`), K07 for its ring (`k07_ring.cu`), K08 for a prefill pass (`k08_prefill.cu`),
for W1 of a step's rows (`k08_batch.cu`), for W2 by column (`k08_columns.cu`) and for packed scales (`k08_s2.cu`), K09 for
the decode step (`k09_decode.cu`, apart from the prefill kernels in `k10_prefill.cu`) and K13 for the Q2 screen
(`k13_screen.cu`). The draft head's screen is `l1_draft_screen.cu`. `stream.cu` also
holds the kernel that computes the CRC32C of device memory (`spk_rt_crc32c`), with which the loader checks
its device copies of the weights against the artifact's checksums. Paragraphs marked "As built (M2 …)"
describe the step as it runs; its measurements are in [M2_NOTES.md](M2_NOTES.md).

---

## 1. Target and ground rules

### 1.1 Device facts used for sizing

| Fact | Value | Source |
|---|---|---|
| Compute capability | `sm_121a` | `[WT:w25/Makefile]` (`nvcc -arch=sm_121a -O3`) |
| Peak / practical / conservative bandwidth | 273 / 225 / 200 GB/s | `[SCU:ARCHITECTURE.md:44-45]`, used by `[STUDY §1.7]` |
| L2 cache | 24 MiB | `[SCU:ARCHITECTURE.md:5]` |
| Streaming multiprocessors | 48 | `[SCU:src/kernels_mxfp4.cuh:619]` (comment "384 CTAs = 8× 48 SMs"); not read from the device |
| Register file per SM | 65,536 | `[ASSUMPTION]`, consistent with compiled register caps `[STUDY §1.2]`; not read from the device |
| Proven tensor-core instruction | `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` | `[WT:vllm/models/mistral/mistral_large5/nvidia/q2_head/screen.cu]` |
| CUDA toolkit | 13.0 (`CUDART_VERSION 13000`) | `[MEASURED: /usr/local/cuda/include]` |

Read from the device and measured in M0 pass 3 and M1 ([M0_NOTES.md](M0_NOTES.md) §4.2,
[M1_NOTES.md](M1_NOTES.md) §5): 48 SMs; 65,536 registers, 1,536 threads and 102,400 B of shared memory per
SM; L2 25,165,824 B. A streaming read runs at **233 GB/s from device memory and 162 GB/s from host
memory** (registered or pageable), so 225 GB/s is a fair practical figure for device-resident weights
and 273 GB/s was never observed. `mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32` (4-bit integer
operands) works on `sm_121a` and is used by K03.

### 1.2 Rules every kernel obeys

1. **Graph-capturable.** No host synchronisation, no allocation, no host-side branching on device data.
   Shapes, grids and pointers are fixed at capture. Everything that varies between steps (positions, token
   ids, sampling parameters, accepted-row index, context length) is read from the **step control block**
   or from device buffers.
2. **One launcher per family.** `SpkStatus spk_k_<family>(SpkRt*, const Spk<Family>Args*)` enqueues the
   family's entry points on the runtime's stream and returns. The same call is used in eager mode, under graph
   capture and by the reference backend.
3. **Weight-stationary decode.** A decode kernel reads each weight byte once and applies it to all rows
   of the window (at most 8) in the same pass. This is why K = 2 costs the dense trunk once, not three times,
   and why a batch of B slots costs the weights once per launch, not B times.
8. **Slot-indexed state.** Per-row state — KV rows, indexer keys, GDP ring entries, positions — is
   addressed through the control block and the slot record (`SpkSlotView`) of the row's entry (§1.4); weights and
   scratch are shared by all rows. Slot ids are *data*, never baked into a graph. The number of entries belongs to
   the step shape, and every program has a graph of its own.
9. **NVTX ranges (not built).** Every launcher was to open an NVTX range named after its family and layer
   (`K03.L17`) when compiled with NVTX (always, in release builds); with no profiler attached an NVTX call is a
   branch on a null callback. No launcher does; `SPARKPLUG_KERNEL_TRACE=1` gives the time of every kernel by name
   ([ARCHITECTURE.md](ARCHITECTURE.md) §10).
4. **Dtype placement mirrors the baseline** so that parity differences come only from summation order and
   tensor-core operand conversion: residual streams and inter-kernel activations are BF16; accumulation is
   FP32; router logits, GDP gates and recurrent state, attention scores and LM-head logits are FP32
   (`unemb_logits_in_fp32 = true` `[CKPT]`); the W25 path uses FP16 for the rotated latent and hidden and
   FP32 for per-route outputs, as the baseline's does `[WT:w25/binding.cpp]`.
5. **Clamped ReLU² follows the baseline per site.** Dense MLP and shared experts round the clamped value
   to BF16 before squaring (vLLM `clamped_relu2`, `[WT:…/nvidia/moe.py]`); routed experts stay in FP32
   (`c = 16·tanhf(x/16); r = max(c, 0); r·r`), as the W25 kernels do `[SCU:src/kernels_mxfp4_w25.cuh]`.
6. **Register budget.** Streaming kernels target at most 64 registers per thread with
   `__launch_bounds__(256, 4)` (or `(128, 8)`), so that a full wave is resident:
   4 blocks × 256 threads × 64 = 65,536 `[ESTIMATE: under the register-file assumption]`. The baseline's
   m16 kernels compiled to 128 and 122 registers and ran as two waves `[STUDY §1.2]`; that is the mistake
   this rule exists to avoid.
7. **No positional encoding.** The model is NoPE (`"nope": "nope"`, `dsa.rope_head_dim = 0` `[CKPT: params.json]`).
   There is **no RoPE kernel**; the "fused RMSNorm / RoPE / ReLU²" item of the brief is realised as K02
   (RMSNorm fused with the wide-residual read and write) plus activation epilogues in K03, K04, K06, K07, K08.
10. **Whole lines only** (added in M1 from measurement, [M1_NOTES.md](M1_NOTES.md) §5.2). The memory
    system charges per request: a streaming kernel reads weights with full 128-byte loads that one warp
    issues as a single coalesced instruction, never with per-lane loads from different rows or partial
    lines (a 32-byte read costs like its whole line). A warp is served about one line per 190 ns
    whatever it does, so bandwidth is a count of streaming warps: about 1,500–2,300 of the device's
    2,304 are needed to reach the DRAM bound, and a small matrix must be split by columns to occupy
    them. Data that several lanes need (scales, zero points) is loaded as whole lines and passed
    through per-warp shared scratch.
11. **Weight loads carry an L2 hint** (`spk_ld_weight` in `common.cuh`;
    [ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §5): fetch 256-byte blocks, and evict first
    what a step reads once. A kernel makes the policy once, before the wait; `k_linear_decode` makes it in the
    branch that loads. ptxas may move weights that are asked for before the wait behind it;
    `spk_ld_weight_early` stays in front. The hint is a build define for each family: on (mode 2) for
    `SPK_L2HINT_K03`, `_K05`, `_K06`, `_K12` and `_K13`, off for `_L1`, the draft head's screen.
    `-DSPK_L2_HINTS=0` in `SPARKPLUG_NVCC_FLAGS` turns them all off.

### 1.3 Launch cost model

`[STUDY §1.3]` measured the baseline W25 path at M = 1 as 59.61 µs for 10.6 MB over 5 launches
(178 GB/s effective). Streaming 10.6 MB at 225 GB/s takes 47.1 µs; the remaining 12.5 µs over 5 launches is
**2.5 µs per kernel** of non-streaming cost (launch gap, ramp, tail) `[ESTIMATE: (59.61 − 10.6 MB ÷ 225 GB/s) ÷ 5]`.
Check against a second measured point: M = 3 is 150.18 µs at 208 GB/s effective, i.e. 31.2 MB; the model
gives 31.2 MB ÷ 225 GB/s + 5 × 2.5 µs = 151.3 µs (+0.7%). Every time projection below uses
`time = streamed bytes ÷ bandwidth + 2.5 µs × launches`.

**As built (M1).** Measured on the GB10: an empty kernel costs 2.0 µs per launch when launches are
queued back to back and 4.9 µs with a sync each, whatever its grid; a kernel that stages activations in
shared memory before it streams adds 4–9 µs. The fixed part of a K03 launch is therefore 6–11 µs, not
2.5 µs: a 7.27 MB matrix takes 45 µs where the model predicts 34.8 µs. An eager K = 0 step is 396
launcher calls and 537 kernel launches, so this fixed part is a large share of the difference between
the projections below and what M1 measures.

### 1.4 Graphs, staging and kernel profiling

- **Per-batch-size step graphs.** Every step program has a graph of its own, captured the first time it
  runs: one for every batch size B = 1 … 16, without padding entries. An entry with fewer drafts than
  the program's window pads its own rows. The engine picks the number of drafts program by program, up to
  `--mtp-k` (2), from what a step costs, how many drafts are kept and how sure the drafter is of them
  (`SpkStepCtl::draft_confidence`, §3, K13). With `--k-policy fixed`, and for a request that names its K, an
  entry makes K drafts in programs of up to three entries and one draft in larger ones
  ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md), with the measurements behind both rules).
- **MTP verification graph per draft length L.** A window of `1 + L` rows is a step shape too, so short
  drafts do not pay for unused rows ([ARCHITECTURE.md](ARCHITECTURE.md) §9.3).
- **The rows of several slots: `entry_rows`.** The kernels that touch a slot's state (K01, K05, K09,
  K11–K14) take `entry_rows` = E. Row r of the call is then row `r mod E` of the window of entry `r div E`,
  and uses that entry's control block `ctl[r div E]` and slot record `slot[r div E]`. E = 0 is a call of
  one entry. K02–K04 and K06–K08 know no slots; they see more rows, at most 32 (`SPK_STEP_ROWS`). That fits
  sixteen entries of two rows or four of eight.
  - What a batched call computes is defined as what the calls of its entries compute
    (`KernelCall::split_entries`), and the reference backend runs it that way.
  - Every row has the bits it has alone (`tests/batch.rs`), so a slot's tokens do not depend on the
    company it decodes in.
  - So a batch may change which block, warp, round or launch computes something, and never the order of
    a row's sums. That order is fixed by K03's column split (a function of the matrix), by K12's split of
    the selected positions (that of one entry alone) and by K02's block.
- **The rows of a prefill pass.** How many rows a pass has is decided by the other prompts in it and by where a
  prompt is cut, so no launch of a prefill may choose the order of a row's sums by its number of rows. A pass of one
  row takes the kernels of a pass of 8,192: K04 and the router's gate `k_linear_gemm`, K07 `k_expert_gemm`, K08 the
  kernel of its long passes (`SPK_EXPERT_PREFILL` in `SpkExpertArgs.flags`), and K12 gets no `parts`, so one block adds
  up a row. K10 and K11 choose kernels by the rows too, but theirs give the same bits. `tests/prefill_rows.rs` compares
  launches of 1 to 145 rows with one of 200, and a prompt cut by its neighbour with the prompt alone.
  - What it costs: behind a cached prefix, a tail of 5 to 35 rows has its first token 0.5 to 1.6 ms later, of 50 to
    77 ms `[MEASURED]`. From about 38 rows on, and for a cold prompt, no difference shows.
  - This holds among prefill passes. A decode step adds in another order, so the row a step computes and the row a
    prefill computes at the same position agree to the tolerance of §6.1, not to the bit.
- **Pinned staging buffer (as designed).** One 16 MiB `SPK_MEM_STAGING` buffer (`SPK_STAGING_BYTES`,
  `SpkStagingView`) receives a per-step record from K14 (`emit_ids`, `n_emit`, `n_acc`, flags, per slot) and
  host-sampler logits (16 rows × 262,144 × 4 B = 16 MiB); the host streams from it without a pageable copy. The
  engine as built allocates none: it reads the control blocks, and the logits where the host samples, after the
  step ([ARCHITECTURE.md](ARCHITECTURE.md) §5.3).
- **`--profile-kernels` (M1–M3, not built).** A diagnostic mode that brackets every launcher with CUDA
  events and reports the µs per family K01–K14 and per layer, plus the gap between launches. It replays the
  step eagerly (events inside a graph would perturb what they measure) and is therefore never the measured
  configuration of a gate; the graph's own residual comes from the step trace (ROADMAP M2 item 6). What
  times the launches today is in [ARCHITECTURE.md](ARCHITECTURE.md) §10.

---

## 2. Inventory

| ID | Family / file / launcher | Entry points | Purpose |
|---|---|---|---|
| K01 | `embed_gather` | `embed_gather` | Token ids → embedding rows → initial wide residual |
| K02 | `resid_norm` | `resid_norm` | Wide-residual write, read mix and RMSNorm, fused |
| K03 | `linear_decode` | `linear_decode_int4`, `linear_decode_mxfp8`, `linear_decode_bf16` | Weight-stationary dense linear for windows of ≤ 8 rows |
| K04 | `linear_prefill` | `linear_prefill_int4`, `linear_prefill_mxfp8`, `linear_prefill_bf16` | Tensor-core dense linear for up to 8,192 rows |
| K05 | `router_topk` | `router_gate`, `router_select` | Router scores, top-10, adaptive pruning, weights, route grouping |
| K06 | `w25_decode` | `w25_w1`, `w25_w2`, `w25_reduce_norm` | W25 routed experts for the rows of a step program (≤ 32) |
| K07 | `w25_prefill` | `w25_mm_w1`, `w25_mm_w2` | W25 routed experts, single-chunk tensor-core path |
| K08 | `mxfp4_moe` | `mxfp4_w1`, `mxfp4_w2`, `mxfp4_mm_w1`, `mxfp4_mm_w2` | MXFP4 routed experts (MTP drafter; trunk in recipe `mxfp4`) |
| K09 | `gdp_decode` | `gdp_decode` | GDP conv, gates, delta-product recurrence, gated norm, state-ring write |
| K10 | `gdp_prefill` | `gdp_prefill_prep`, `gdp_prefill_scan` | GDP over a prompt; GDP checkpoint emission on the 64-token grid |
| K11 | `dsa_index` | `dsa_append`, `dsa_index_topk` | KV-row and indexer-key append; indexer scoring and top-2,048 |
| K12 | `smqa_attend` | `smqa_attend` | Sparse MQA over the selected FP8 KV rows |
| K13 | `head_screen` | `head_q2_screen`, `head_int4_rescore`, `head_int4_full` | LM head: Q2 screen + exact rescore, or full INT4-g32; draft head |
| K14 | `sample_verify` | `sample_rows`, `verify_commit` | In-graph sampling, verification, commit bookkeeping |

Entry points: 1 + 1 + 3 + 3 + 2 + 3 + 2 + 4 + 1 + 2 + 2 + 1 + 3 + 2 = **30**.

**As built**, the kernels behind each launcher, in `crates/sparkplug-cuda/kernels/`:

| ID | Launcher | Files | Kernels |
|---|---|---|---|
| K01 | `spk_k_embed_gather` | `k01_embed.cu` | `k_embed_gather` |
| K02 | `spk_k_resid_norm` | `k02_resid_norm.cu` | `k_resid_norm` |
| K03 | `spk_k_linear_decode` | `k03_linear.cu`, `k03_batch.cu` | one row and windows: `k_linear_u4`, `k_linear_u4_rows`, `k_linear_decode`, `k_linear_decode_bf16`; rows of several slots: `k_linear_u4_batch`, `k_linear_fp16_batch`, `k_linear_parts` |
| K04 | `spk_k_linear_prefill` | `k03_linear.cu`, `k04_fp8.cu` | `k_linear_gemm`; with `--prefill-fp8`, for the calls of its rule, `k_fp8_quant` and `k_fp8_gemm` |
| K05 | `spk_k_router_topk` | `k05_router.cu` | `k_router_gate`, `k_router_gate_rows`, `k_router_select`, `k_router_fill` |
| K06 | `spk_k_w25_decode` | `k06_experts.cu`, `k06_batch.cu` | `k_expert_line`, `k_expert`, `k_expert_reduce`; from 5 rows `k_expert_batch_w1`, `k_expert_batch_w2` |
| K07 | `spk_k_w25_prefill` | `k06_experts.cu`, `k07_ring.cu` | `k_expert_gemm`; with `--expert-ring` `k_expert_ring` |
| K08 | `spk_k_mxfp4_moe` | `k06_experts.cu`, `k08_batch.cu`, `k08_prefill.cu`, `k08_columns.cu`, `k08_s2.cu` | `k_expert_line` and `k_expert` compiled for MXFP4; W1 of a step of 2 to 32 rows `k_expert_batch_mxfp4`; from 33 rows `k_expert_mxfp4_gemm`; W2 by column: `k_w2_columns`, from 601 rows `k_w2_columns_gemm` (reordered by `spk_rt_w2_columns`: `k_columns_scales`, `k_columns_codes`); packed scales: `k_s2_line`, `k_s2_wide` (packed by `spk_rt_s2_pack`: `k_s2_pack`, `k_s2_check`) |
| K09 | `spk_k_gdp_decode` | `k09_decode.cu` | `k_gdp_step` |
| K10 | `spk_k_gdp_prefill` | `k10_prefill.cu` | `k_gdp_gates`, `k_gdp_prep_scan`, `k_gdp_norm`; other geometries `k_gdp_prep_rows` and `k_gdp_scan_rows` for the second; up to 15 rows `k_gdp_prep`, `k_gdp_scan` |
| K11 | `spk_k_dsa_index` | `k11_dsa.cu` | `k_dsa_dots`, `k_dsa_dots_rows`, `k_dsa_append`, `k_dsa_scan`, `k_dsa_select`; in a step `k_dsa_scan_step` and `k_dsa_select_step`; from 32 rows of one entry `k_dsa_scan_rows`; for long prefill groups `k_dsa_scan_tc`, `k_dsa_select_tc` and `k_dsa_tc_repair`, or `k_dsa_select_prefill`; with `--mtp-reuse-selection` `k_dsa_extend` |
| K12 | `spk_k_smqa_attend` | `k11_dsa.cu` | `k_smqa_tc`, `k_smqa`, `k_smqa_merge` |
| K13 | `spk_k_head_screen` | `k13_head.cu`, `k13_screen.cu`, `head_rescore.cuh` | full head: K03's and `k_head_post`; screen: `k_head_screen`, `k_head_screen_rows`, `k_head_collect`, `k_head_order`, `k_rescore_u4`, `k_rescore_mma` |
| K13, draft head | `spk_m2_draft_head_screen` | `l1_draft_screen.cu`, `head_rescore.cuh` | `k_q2_screen`, `k_q2_select`, `k_pick`, `k_pick_draw`, and the rescore kernels |
| K14 | `spk_k_sample_verify` | `k14_sample.cu` | `k_pick_parts`, `k_sample_verify`, `k_sample_coupled`; `k_sample_weights` is there for a test |
| EAGLE-3 | `spk_k_eagle3_tap`, `spk_k_eagle3_fuse` | `eagle3.cu` | `k_tap`; `k_fc_bf16`, `k_fc_group` ([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §2) |
| L2 | `spk_m2_mxfp4_w2_sparse` | `l2_sparse_w2.cu` | `k_w2_sparse`; the engine's step does not use it ([M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md)) |
| Graph glue | `spk_sg_begin`, `spk_sg_end` | `step_graph_ffi.cu` | `k_sg_begin`, `k_sg_end`; nor these ([ARCHITECTURE.md](ARCHITECTURE.md) §5.3) |
| Runtime | `spk_rt_stream_read`, `spk_rt_crc32c` | `stream.cu` | `k_stream_read`, `k_stream_crc` |
| Image encoder | `spk_v_linear`, `spk_v_norm`, `spk_v_attend`, `spk_v_unfold` | `vision.cu` | `k_vis_linear`, `k_vis_norm`, `k_vis_attend`, `k_vis_unfold`; launched only by `sparkplug_cuda::vision::VisionEncoder`, which `--vision` opens ([P6_VISION_GPU.md](P6_VISION_GPU.md)) |

The fused entry points of `l4_fused.cu` have no kernel of their own: they call launchers (§4.1).

**Version 2, reference backend only** ([ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md)): the
dense GQA architecture adds two families that are not in this count, not in `KernelCall` and not in the
C header. They are launched through `Backend::launch_dense(&DenseCall)`, which a backend without them
answers `Unsupported`, and no `.cu` file exists for either yet:

| ID | Family | Calls | Purpose |
|---|---|---|---|
| K15 | `gqa_kv` | `SPK_GQA_ROPE_APPEND`, `SPK_GQA_KV_MOVE` | RoPE (rotate-half, `ROPE_INV_FREQ`) on a pass's q and k rows in place, and the append of K and V to the slot's packed KV arena at position `base + depth(row)`; or the move of an accepted tree path's KV rows into consecutive positions |
| K16 | `gqa_attend` | `gqa_attend` | Grouped-query attention of a window's rows over the committed positions and the window: causal for a chain, ancestors and self for a tree (`SpkGqaAttendArgs.tree`, a parent per row, up to 16 rows) |

K03 gains the epilogue `SWIGLU_BF16` (6), `y = silu(other) ⊙ W·x`, on the reference backend; the CUDA
K03 refuses it as an unknown epilogue.

Two more sets of launches are on the reference backend only, in the same way:

- `Backend::launch_tree(&TreeCall)`: K09, K11 and K14 over the rows of a draft tree, and the move of the accepted
  path's KV rows ([V2_SPEC_TREE.md](V2_SPEC_TREE.md)).
- `Backend::launch_v3(&V3Call)`: the 33 operations (`V3Op`) that Qwen4 MoE and Muse-Glimmer need, forms of K01–K03,
  K13, K15 and K16 and the families K17–K19 ([ADR-014](ADRs/ADR-014-muse-qwen4.md) §5, [MUSE_W7.md](MUSE_W7.md)).

Row counts: `M` is the number of rows in a pass. In a decode step `M = B × (1 + K)` for a batch of B
slots: B = 1, K = 2 → 3 (the fast path); B = 2 and 3, K = 2 → 6 and 9; B = 4 … 16, K = 1 → 8 … 32. The
launchers accept 32 rows (`SPK_STEP_ROWS`) in windows of up to 8 (`SpkStepCtl::window_ids`): `--mtp-k` goes
to 7, and a program of B entries makes at most ⌊32 ÷ B⌋ − 1 drafts for each. Row `r` belongs to entry
`r div E` (§1.4); no kernel assumes slot 0 or B = 1.
In prefill `M ≤ 8,192` (`max_prefill_rows`, the baseline's `--max-num-batched-tokens 8192` `[STUDY §4.4]`).

**The image encoder** is no family of the step and has no number: its interface is `sparkplug_vision.h`, its calls are not in
`KernelCall`, and `Device::launch_vision` refuses them while a graph is captured. It departs from §1.2 in two rules, for one
reason: BF16 between its steps moves its result by 5e-2 to 1.5e-1 on the published weights. Its activations are FP32 and
not BF16 (rule 4), and it has a RoPE, in two dimensions, as an epilogue of the products for q and k (rule 7). Nor
does the register budget of rule 6 fit them, since they are bound by arithmetic and not by streaming: an SM holds two blocks
of `k_vis_linear` with 256 threads of 128 registers, or one of `k_vis_attend` with 256 threads of 220.
[P6_VISION_GPU.md](P6_VISION_GPU.md) has the kernels, the memory, the checks and the times.

---

## 3. Kernel specifications

Bytes are per decode step at c1, K = 2 (M = 3), recipe `w25-int4-mxfp8`, from `[TOOL]` unless marked.
Times are `bytes ÷ bandwidth`, launch cost excluded, all `[ESTIMATE]`.

### K01 `embed_gather`

| | |
|---|---|
| Inputs | `ids: u32[M]` (step control block or prefill id buffer); `EMBED_TOK` BF16 [262144, 3072] |
| Outputs | wide residual BF16 [M, 3, 3072] (each stream = the embedding row — the model's initialisation); optionally a plain copy BF16 [M, 3072] (drafter input) |
| Grid / block | `<<<ceil(M·3072 / 2048), 256>>>`; each thread moves 8 elements with one 16-byte load |
| Registers / shared | < 32 / none |
| Bytes | 3 × 6,144 = 18,432 read; 55,296 written |
| Notes | Rows are gathered, so the EMBED section is advised `MADV_RANDOM`. Prefill, M = 8,192: 50.3 MB read, 151.0 MB written. |

**As built (M2, reference backend).** The drafter uses K01 in three more ways, all with `streams` null:
the embeddings of the tokens K14 sampled (`ids` = the `sampled` buffer), of a draft (`ids` =
`&ctl->window_ids[j]`), and as a plain row gather — `table` is a scratch buffer of M rows described as
RAW_BF16 [M, d] and `ids` = `&ctl->commit_row`, which copies the commit row of that buffer into a one-row
buffer ([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §4, item 5). The device kernel's grid is
`<<<dim3(⌈3,072 / 2,048⌉, M), 256>>>`: every row has two blocks of its own.

### K02 `resid_norm`

Realises every interaction with the wide residual `[WT:…/nvidia/wide_residual.py, model.py]`. One entry
point with an operation mask:

- `WRITE`: `stream_s ← stream_s · (1 − 0.1·σ(−retention_logit_s)) + 2·σ(write_logit_s) · update` for
  `s = 0, 1, 2` (`max_forget = 0.1`, `[CKPT: params.json residual.wide_residual]`).
- `READ_A`: `mix = Σ_s σ(read_logit_s) · stream_s`; `out = mix · rsqrt(mean(mix²) + 1e-5) · weight`.
- `READ_B`: a second read with its own logits and weight from the same (pre-write) streams — the
  **shortcut** read of a latent MoE block.
- `PLAIN`: RMSNorm of a plain [M, 3072] input (drafter norms).

The trunk never launches a write by itself: block *b*'s FFN update is written by the same launch that
performs block *b+1*'s mixer read, and a mixer's update by the launch that performs its FFN read. Both
reads of a MoE block's first launch (mixer read and shortcut read) use the streams *before* the mixer
write, as the baseline does.

| | |
|---|---|
| Inputs | streams BF16 [M, 3, 3072]; `update` BF16 [M, 3072]; logits and norm weights (pre-widened f32 constants) |
| Outputs | streams (in place); `out_a`, `out_b` BF16 [M, 3072] |
| Arithmetic | FP32 inside; BF16 round-to-nearest-even on store |
| Grid / block | `<<<M, 256>>>`: one block per row, 12 columns per thread, warp-shuffle + 8-float shared reduction for the mean |
| Registers / shared | < 32 / 64 B |
| Bytes | ≈ 49 KB per row per launch (read 18,432 + 6,144; write 18,432 + 6,144), +6,144 with `READ_B`; L2-resident in decode |
| Launches per step | 73 in the trunk (40 mixer reads + 32 FFN reads + 1 final readout) |
| Prefill | 73 × 49,152 + 28 × 6,144 = 3.76 MB per token → 30.8 GB for 8,192 tokens, 137 ms at 225 GB/s `[ESTIMATE]`. The wide residual makes this traffic inherent; fusing write and read is what keeps it at one read and one write of the streams per sublayer. |

**As built (M1).** `<<<M, d/4>>>` (768 threads at d = 3,072, at most 1,024): a thread owns u32 words, two
adjacent BF16 columns each, so every load and store of a warp is one whole 128-byte line, and it owns
two words instead of twelve columns. One block-wide reduction serves both reads. The first version
(`<<<M, 256>>>`, one BF16 value per lane per load) issued half-line requests in a chain twelve deep and
took 12.7 µs per launch in decode; this one takes 8.9 µs (with a sync each; an empty launch is 4.9 µs).
The streams stay bit-identical to the reference; the order of the mean's sum depends on d only, so
decode and prefill agree bit for bit. Requires an even `d_model` ≤ 8,192 and 4-byte aligned buffers.

**As built (M2, reference backend).** A fifth operation, `PAIR` (`SPK_RN_PAIR = 16`, with `PLAIN`): a
second plain input, `update`, is normed with `weight_b`, and the two normed rows are stored side by side,
`out_a[r] = [norm_a(plain_in[r]) ‖ norm_b(update[r])]`, 2 · 3,072 values per row. It serves the drafter's
two pairs: `[norm_e(embedding) ‖ norm_h(hidden)]`, the input of `eagle`, and
`[ffn_norm(residual after attention) ‖ shortcut_moe_pre_norm(block input)]`, the two reads of its FFN.
The M1 device kernel did not have it ([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §5); the device kernel has had it since M2.

**As built (M2, round trips).** A thread stages all of its words of every input at once, and reads the norm
weights before it waits for the kernel ahead of it (no kernel writes them). Every warp then adds the warps'
sums itself after one barrier, where the block took two. The operations and their order are the same, so
the bits are. Charged time of the 83 launches of a K = 2 step (nsys): 0.79 → 0.42 ms.

**As built (M2, dual stream).** A sixth operation, `SUM` (`SPK_RN_SUM = 32`, with `WRITE`): the update of
row r is `BF16(plain_in[r] + update[r])`, `plain_in` an f32 row, added in FP32 and rounded once. That is
what K03's `ADD_BF16` epilogue stores, bit for bit, so a MoE block's two outputs can come from two lanes:
`shared.w2` stores f32 beside the routed experts, and the next K02 adds `lat_up` after the join.

**As built (EAGLE-3).** A seventh operation, `TAP` (`SPK_RN_TAP = 64`), has a launcher and a kernel of its own,
`spk_k_eagle3_tap` and `k_tap`: `out_a[r] = plain_in[r] · 1/√(mean(plain_in[r]²) + eps)`, without a weight, at a
pitch of three rows, so that the drafter's three taps lie side by side. `spk_k_eagle3_fuse` projects them and adds
the final hidden state, with the epilogue `ADD_ROUNDED_BF16` (7). Both sum in the reference's order
([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §2).

### K03 `linear_decode`

The workhorse of decode: 2,086.6 MB of the 2,204.4 MB dense trunk pass through it every step.

| | |
|---|---|
| Inputs | `x` BF16 [M, K] (converted to FP16 operands; exact for magnitudes ≥ 2⁻¹⁴); weights `INT4G32_T16`, `MXFP8_T16` or `RAW_BF16` |
| Outputs | `y` [M, N], dtype and post-processing chosen by `epilogue` |
| Epilogues | `NONE` (BF16); `CLAMPED_RELU2_BF16`; `ADD_BF16` (`y += other`, used to sum shared and routed FFN outputs into one update); `WHT64_HALF` (rotate in 64-blocks and store FP16 — the latent projection feeding W25, [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.5); `F32`; as built also `HALF` (FP16 without the rotation, for MXFP4 experts) |
| Method | One warp owns one tile (16 output rows) for a contiguous range of groups. Per k-step: load the lane's code word (INT4: one `u32`, 8 nibbles; MXFP8: 8 bytes), convert to an FP16 A fragment in registers (INT4: `code − zp` as small integers; MXFP8: E4M3 → FP16, exact), one `mma m16n8k16` against the activation B fragment, FP32 accumulate. After each group of 32 columns: `total += scale[row, g] · group_acc` in FP32 (INT4: BF16 scale; MXFP8: `2^(e−127)`), reset `group_acc`. Weights are never staged in shared memory. Activations are staged in shared memory in windows of at most 512 columns, as `screen.cu` does. |
| K-split | For matrices with few rows, `ksplit ∈ {1,2,4,8}` warps share one tile, each covering `K/ksplit` columns, combined by an in-block FP32 reduction, so that enough warps stream concurrently. |
| Grid / block | `<<<tiles · ksplit / 8, 256>>>` (table below) |
| Registers / shared | ≤ 64 / ≤ 8,192 B activations + 4,096 B reduction |
| Parity note | The baseline's reference path forms `(code − zp)·scale` in BF16 per weight; sparkplug applies the scale to an exact integer partial sum in FP32. The two differ only by BF16 rounding of products. |

Launch plan (design starting point, tuned in M2):

| Tensor | N | K | Tiles | `ksplit` | Warps | Blocks | Bytes per launch |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gdp.wqkv_gate` | 18,432 | 3,072 | 1,152 | 1 | 1,152 | 144 | 32,735,232 |
| `gdp.o_proj` | 3,072 | 1,536 | 192 | 8 | 1,536 | 192 | 2,727,936 |
| `mlp.w1` | 12,288 | 3,072 | 768 | 2 | 1,536 | 192 | 21,823,488 |
| `mlp.w2` | 3,072 | 12,288 | 192 | 8 | 1,536 | 192 | 21,823,488 |
| `moe.shared.w1` | 4,096 | 3,072 | 256 | 4 | 1,024 | 128 | 7,274,496 |
| `moe.shared.w2` | 3,072 | 4,096 | 192 | 8 | 1,536 | 192 | 7,274,496 |
| `dsa.qkv_proj` | 4,608 | 3,072 | 288 | 4 | 1,152 | 144 | 14,598,144 |
| `dsa.o_proj` | 3,072 | 4,096 | 192 | 8 | 1,536 | 192 | 12,976,128 |
| `dsa.indexer.wq_b` | 512 | 3,072 | 32 | 8 | 256 | 32 | 1,622,016 |
| `moe.latent_down` | 768 | 3,072 | 48 | 8 | 384 | 48 | 2,433,024 |
| `moe.latent_up` | 3,072 | 768 | 192 | 8 | 1,536 | 192 | 2,433,024 |
| `mtp.eagle` | 3,072 | 6,144 | 192 | 8 | 1,536 | 192 | 10,911,744 |

192 blocks of 256 threads is one resident wave at ≤ 64 registers (4 per SM × 48 SMs) `[ESTIMATE]`.

**Per step:** INT4-g32 1,716.8 MB (GDP 1,134.8 + dense MLP 174.6 + shared experts 407.4) and MXFP8
369.8 MB (DSA 233.6 + latent 136.2) = **2,086.6 MB → 9.27 ms at 225 GB/s, 7.64 ms at 273 GB/s**.

**As built (M1).** Two paths. (1) Single-row INT4 (`k_linear_u4`): the stored tile words are the A
operand of the 4-bit integer tensor core (`m16n8k64`, u4 × s4); the row's activations are staged once
as eight signed base-16 digits of a 30-bit fixed-point value, zero points fold exactly as
`Σ code·x − zp·Σ x`, group scales and the sum over groups are FP32. It applies when `rows == 1` (or the
commit row), `K/32` is a multiple of 16, the activations fit shared memory and the epilogue is not
`WHT64_HALF`; the launch plan is 24-warp blocks, two per SM, with a column split that puts up to 2,304
warps on the matrix. (2) Everything else (`k_linear_decode<FMT>`: MXFP8, `[3072×12288]`, M > 1) follows
the method above with FP16 operands. Measured: 12.05 ms per step for 2,086.4 MB (173 GB/s); by matrix
from 202 GB/s (`gdp.wqkv_gate`) down to 80 GB/s (`dsa.indexer.wq_b`), the small ones bounded by the
fixed cost of a launch ([M1_NOTES.md](M1_NOTES.md) §3, §5.3). The parity note holds with one change: on
the integer path the per-group sum is exact, so the only differences from the reference are the FP32
order of the sum over groups and BF16 rounding of the result.

**As built (M2, the window's grid).** `k_linear_u4_rows` (2 … 4 rows, one block per SM) runs in as few
rounds as 48 blocks of 24 warps hold the matrix in, and every round is as full as the others: with the
earlier 32-warp blocks a matrix whose tiles did not divide the grid ended in a round of a few SMs. A warp
requests its first round's code lines into L2 before it waits for the kernel ahead (PDL). Tiles, column
ranges and sums are unchanged, so rows stay bit for bit the rows alone.

**As built (M2, the rows of several slots).** `k03_batch.cu` serves 5 … 32 rows with one pass over the
weights. The staging of a window's kernel does not carry over: 24 rows are three times a block's shared
memory. Here a block owns column ranges as well as tiles and stages the activations of its own columns
only, one window at a time when a range is longer than what fits. A warp owns one tile × one column range
and leaves the range's sums in a scratch buffer (`rt->linear_parts`). A second, short grid
(`k_linear_parts`) adds the ranges in their order and applies the epilogue.

- `k_linear_u4_batch` is for INT4 matrices whose single row takes the integer path. The integers come
  from the 8-bit tensor core, two rows an MMA, and are the exact ones of `k_linear_u4`.
- One of its blocks has an SM to itself, and with it the SM's registers: 80 a thread with 24 warps, up to 128
  with 16. Up to eight rows it runs 24 warps. From 9 to 16 rows it runs 16, because the sums no longer fit 80
  registers beside what is in flight (at 16 rows the build for 24 warps spilled). `[18432 × 3072]` at 16 rows
  took 185–190 µs instead of 199–205, `[3072 × 1536]` 22–23 instead of 26–27
  (`time_the_int4_layers_of_a_step`).
  With 16 warps held to 80 registers the times are those of 24 warps, so it is the registers that count. Rows
  17 to 24 use 16 warps. Rows 25 to 32 use eight warps to fit 64 accumulators per thread.
- A warp asks L2 for its first 16 groups before the wait, while the grids before this one still compute, and
  from then on for the group four after the one it computes. It used to stay 16 to 23 groups ahead. The likely
  reason why less is better: whatever has been asked for early still has to be computed at the end of the
  launch, when there is nothing left to ask for and the memory stands still. Asking for 4 or 8 groups before the
  wait instead of 16 loses part of the gain again, because the time under the norm and the staging is free.
- `k_linear_fp16_batch` is for MXFP8 from nine rows on (eight still fit one launch of `k_linear_decode`), and for
  `[3072 × 12288]`, which has too many columns for that path. For 25 to 32 rows it uses four groups of eight rows
  and 16 warps.
- The stream's first matrix behind a fork, a mixer's in-projection or its `q ‖ k ‖ v`, runs on 36 blocks. The
  other 12 SMs are for the router, which starts at the same time on the side (K05, "the start of a block").
  While both lanes run, `k_linear_parts` is not a dependent launch: its blocks would take those SMs early and
  only wait there.
- A window that `k_linear_u4_rows` cannot stage takes `k_linear_u4_batch` as well: the drafter's `eagle`
  `[3072 × 6144]`, which would need 120 KB at three rows. It used to be streamed twice (two rows, then
  one). In one pass its share of a K = 2 step went from 102 to 53 µs (nsys).
- One window of 5 … 8 rows is a batch to K03 and runs here too. K13's full head asks for the same promise,
  that every row has the bits it has alone (`spk_linear_launch(…, steps)`). As a prefill launch, which it
  used to be, 5 … 8 rows took the FP16 kernel, and a rescored logit then differed from the full head's.

### K04 `linear_prefill`

| | |
|---|---|
| Inputs / outputs | as K03 with `M ≤ 8,192`; same epilogues |
| Method | Compute-bound tensor-core GEMM with **register-resident dequantisation**: the tile order of [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.2 makes a lane's load its A fragment, so no decoded weights pass through shared memory. This is the pattern `[STUDY §1.6]` recommends ("register-resident MMA") after finding that the shared-memory decode of the baseline's W25 kernels costs two barriers per 64-column step. |
| Blocking | Rows are processed in M-blocks of 2,048 so that the activation slab stays in L2 (2,048 × 3,072 × 2 B = 12.6 MB < 24 MiB) `[ESTIMATE]`; weights are streamed once per M-block (4 times for 8,192 rows). |
| Grid / block | `<<<dim3(N/64, M_block/64), 256>>>`: a block computes 64 output rows × 64 input rows; 8 warps × (16 × 8) accumulators × 4 passes |
| Registers / shared | ≤ 64 / 64 rows × 512 columns × 2 B = 65,536 B of staged activations |
| Roofline | Compute. Dense trunk multiply-accumulates per token: 3,384,901,632 `[TOOL]`. |

**As built (M1).** `k_linear_gemm` takes every pass, whatever its rows (§1.4). A block has 24 warps, one tile
each (384 output rows), over 96 activation rows, which it stages in windows of 256 columns (49,152 B). It
decodes the codes into BF16 operands through a table in shared memory and multiplies with
`mma…m16n8k16…bf16.bf16.f32`, so the activations need no conversion. The grid goes through the rows in slabs
whose activations fit 12 MiB, half of L2: the weights come from memory once a slab. The router's BF16 gate takes
the same kernel in prefill. What was tried beside it, with the measurements, is in [M1_NOTES.md](M1_NOTES.md)
§5.7.

**As built (M2, a block does more rows).** What bounds this kernel is not the tensor core alone but what a block does
around its MMAs, so it now does less of that for each row:

- A block has 16 warps, one tile each (256 output rows), over 144 activation rows: as many accumulators as fit 128
  registers a thread. The weights, their decoded operands and the way of the activations through shared memory
  (79,872 B with the scales) serve half as many rows again. No thread spills.
- INT4 codes become BF16 operands by one addition to a pair of them, without a table: `0x4300 | c` is 128 + c in BF16,
  and the sums with −(128 + zero point) are exact. For MXFP8, the kernel converts each pair of E4M3 codes to FP16 and then to BF16 through FP32. Each conversion of a finite code is exact.
- The outputs go from the registers through two shuffles into `Y`, a 32-byte sector of a row at a time (`gemm_put`), and
  not through shared memory. The rotation needs 64 outputs of a row at once and goes the old way, and so do a `Y` that is
  not aligned to 8 bytes and a clamp that is no power of two.
- The clamped ReLU² takes the steps of `tanhf` on a value that keeps its scale (`clamp_tanh` in `common.cuh`), with less
  than half of the instructions and the same result for each of the 2³² inputs.
- The grid groups activation tiles into slabs sized for 10 MiB of L2.

Every output has the bits it had. With 9 to 145 rows the mixers' in-projection takes about 0.05 ms longer a launch, since
its 72 blocks are two rounds on 48 SMs where 48 were one. The times of the three prefill kernels are in §5.

**Tried and dropped (other ways to stage).** K04 is 44 % of a cold prefill, so I looked for what it waits for. Without
the staging of activations after the first window it would be 13 % faster, and with the weights in cache no faster at all
`[MEASURED: a kernel with that part removed, whose output is wrong]`: it is bound by its instructions, not by memory. Four
shapes that keep every bit were no faster over the calls of the trunk `[MEASURED: by turns with K04]`: a persistent grid
that copies the next window with `cp.async.bulk` while it computes this one (0.55 to 0.8 times the speed: its
accumulators do not fit the registers beside the pipe), the same with 16 batches of rows and no spill (0.71 to 0.77), two
windows with `cp.async` (the same time), and two tiles a warp (0.76 to 0.95). Asking for the next weights in L2 made it
slower.

**The FP8 path (`k04_fp8.cu`, `fp8.cuh`; `--prefill-fp8`, off).** A W8A8 mode of K04 on
`mma…kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32…e4m3.e4m3…ue8m0`: one MMA for 32 columns where `k_linear_gemm`
needs two. **It is lossy, and it is another result than K04's**, not a faster way to the same one.

- *Which calls.* A call takes the path if it sets `SPK_LINEAR_FP8` in `SpkLinearArgs.reserved` and all of this holds:
  prefill (`spk_k_linear_prefill`, all rows, however many), format INT4G32_T16 or MXFP8_T16, N ≥ 1,024
  (`SPK_FP8_MIN_N`) and a multiple of 16, K a multiple of 64, `y` and `add` on 8-byte boundaries, and an epilogue of
  NONE, ADD_BF16 or CLAMPED_RELU2_BF16 with a clamp that is a power of two from 0.5 to 256. Any other call is computed
  as if the bit were not there, bit for bit. K03 never reads the bit: a decode step is the step it was. The rule is one
  function of the call in C (`spk_linear_fp8_takes`) and in Rust (`SpkLinearArgs::takes_fp8`); `tests/launchers.rs`
  holds the two to each other. The model sets the bit only on the prefill calls of the classes that `--prefill-fp8`
  names.
- *Activations.* `k_fp8_quant` rounds a row of BF16 activations to E4M3 codes with **one** UE8M0 scale for the row:
  the largest magnitude of the row lands in the top binade, ties go to even, a row of zeros has the unit scale. The
  codes go to scratch that the engine plans and hands over once (`spk_rt_linear_fp8`): K + 16 bytes a row, the row's
  scale in the tail. This step is what makes the result another one: E4M3 has three bits of mantissa.
- *Weights, with no copy.* A stored MXFP8_T16 tile is the operand as it is, and its UE8M0 scales go into the
  instruction. An INT4G32_T16 tile is used as stored too: a code minus its zero point is an integer from −15 to 15,
  which E4M3 holds exactly, so a lane turns its 4-bit codes into E4M3 bytes with four byte permutations from a table of
  16 bytes for the group's zero point, and the group's BF16 scale is applied to the MMA's result by four multiply-adds,
  as `k_linear_gemm` does. The weights are those of K04 to the bit; no matrix is requantised or copied.
- *The GEMM* has `k_linear_gemm`'s shape: 16 warps and tiles a block, 18 batches of 8 rows, accumulators in registers,
  activations staged by `cp.async` in two windows of 256 columns, slabs of 6 MiB of operands. The row scales are applied
  in the epilogue, which is exact (a power of two). 7 kernels, 126 to 128 registers, 0 bytes of spill
  `[MEASURED: nvcc 13.0.88]`.
- *Non-finite rows.* A row with a NaN or an infinity among its activations is NaN in all its outputs (0 behind the
  clamped ReLU², as in `k_linear_gemm`), and the rows beside it keep their bits (`tests/prefill.rs`).
- *What it gives up.* On the first 512 rows of the production artifact's matrices and 432 rows of synthetic
  activations, the output is 1.6e-2 to 2.7e-2 from the FP64 product (relative L2) where `k_linear_gemm` is 1.2e-7 to
  3.5e-7 `[MEASURED]`. All of it is the rounding of the activations: the kernel is within 3.1e-7 of the FP64 product of
  its own operands. So the bound of §6.1 for K04 against the exact product does **not** hold for a call the path takes,
  nor does the 5e-3 that K06 to K08 are held to; and a row that a prefill pass computed is not the row a decode step
  computes for the same position (ARCHITECTURE.md §7.2, I8). The reference backend computes a call of the path by the
  same rounding (`reference/fp8.rs`), so the shadow comparison of §6.1 compares like with like and keeps its bound.
- *What it gains* `[MEASURED]`. Standing alone at 5,960 rows, quantiser and GEMM together against `k_linear_gemm`:
  `gdp.wqkv_gate` 1.54 times as fast, `mlp.w1` 1.51, `mlp.w2` 1.38, `moe.shared.w1` 1.30, `moe.shared.w2` 1.29,
  `gdp.o_proj` 1.22, `dsa.qkv_proj` 1.65, `dsa.o_proj` 1.52, `moe.latent_up` 1.39. The two matrices with N below 1,024
  lose (`dsa.indexer.wq_b`, `moe.latent_down`), which is why the rule has its floor. In the engine with
  `--prefill-fp8 all`, on the production artifact: a cold prefill of 5,960 tokens in 1,159 ms where the default path
  takes 1,330 ms, and one of 8,139 tokens in 1,591 ms against 1,827 ms, 12.9 % shorter both times.
- *What it gives up in the model* `[MEASURED]`. On real activations a call's output is 0.7 % (`gdp.wqkv_gate`) to
  4.3 % (`dsa.o_proj`) from K04's. The likelihood of 76,481 tokens of the evaluation harness's texts behind such a
  prefill differs by −0.0006 ± 0.0003 nat a token from the default path's, and 18 of 22 greedy answers take other
  tokens within 192. The tables and the method are in [P1_P2_P3_PREP.md](P1_P2_P3_PREP.md) §2.11.

### K05 `router_topk`

Semantics transcribed from `[WT:vllm/models/mistral/mistral_large5/nvidia/moe.py]`:

1. `logit = gate · x_shortcut` in FP32 (`x_shortcut` is the shortcut read).
2. `key = σ(logit) + bias` (`router_bias_space = "score"`); take the 10 largest keys (`num_experts_per_tok = 10` `[CKPT]`).
3. `w = σ(logit)` (unbiased) for the selected experts.
4. **Adaptive pruning** (when enabled for the block): order the selected routes by `w` descending; keep
   route of rank `i` if `i < min_k` or the normalised mass of the routes before it is `< cum_mass`;
   pruned routes get id −1 and weight 0.
5. Renormalise kept weights to sum 1 and multiply by `routed_scale = 3.16` `[CKPT]`.
6. Group routes by expert across the window (deduplication): for every distinct expert, the list of
   (row, slot, weight). This is the baseline's `group_routes<<<1,512>>>`, which drops ids ≥ 512 and zero
   weights `[WT:w25/kernel.cu:23-38]`.

Baseline pruning configuration, reproduced by default: `min_k = 6`, `cum_mass = 0.90`; because of the
exclude-list index mismatch documented in `[STUDY §3.6]`, the baseline leaves only block 27 unpruned, and
so does sparkplug's default (`router.unpruned_blocks = [27]`). The MTP block is never pruned. Measured
mean **active k**: 8.46 `[STUDY §3.6]`.

| Entry point | Grid / block | Inputs → outputs | Bytes |
|---|---|---|---:|
| `router_gate` (decode) | `<<<64, 256>>>`: one warp per expert row, FP32 FMA | `x` BF16 [M, 3072], `MOE_GATE` BF16 [512, 3072] → `logits` f32 [M, 512] | 3,145,728 |
| `router_select` | decode `<<<1, 512>>>`; prefill `<<<ceil(M/64), 512>>>` + one grouping block | `logits`, `MOE_ROUTER_BIAS` → `ids` i32 [M, 10], `w` f32 [M, 10], `Groups` | — |

`Groups` has the baseline's shape `[WT:w25/kernel.cu]`: `limit = 512 + rows·10/16` expert entries and
`slots = 512·32 + rows·10` route entries (`int size, expert[limit], count[limit], token[slots], slot[slots];
float weight[slots]`); 1,224,708 B at 8,192 rows.
Prefill and the MTP draft router pass no control block (`ctl == NULL`). Outside the large batch path they
take the BF16 tensor-core path. For one row with NemoChonk-Nano's `[512, 3072]` gate aligned to 16 bytes
(single-stream MTP draft and a one-row prefill), K05 launches `k_linear_gate_bf16` (`<<<32, 128>>>`,
16,896 B shared): each block streams one 16-expert tile through alternating shared buffers while warp 0
runs the same BF16 MMAs in increasing column order with zeros for the unused activation rows, then writes
the FP32 logits. Direct K04 `spk_k_linear_prefill` keeps `k_linear_gemm`, and the trunk decode gate sums in
a different order.

Selection is exact integer logic: given identical
logits, the reference backend must produce identical ids. **Per step:** 28 gates = 88.1 MB → 0.39 ms at
225 GB/s.

**As built (M2, loads in flight).** In a step K05 runs beside the mixer's first matrix, whose requests fill
the memory system's queues. There a load that waits for another costs microseconds, and both kernels were
chains of such loads: twelve in the gate, sixteen in the select.

- `k_router_gate` (up to eight rows) now has a lane's whole share of a gate row in flight at once, for four rows
  and more half of it. The words are requested before the wait for the activations, and those come into the SM's
  L1 as whole lines, all together. Its grid is `<<<128, 128>>>`: a block of four warps still fits an SM beside a
  block of `k_linear_u4_rows`. (Until the words got their L2 hint, ptxas had in fact put these requests behind the
  wait. That they are in front of it now has not been timed.)
- `k_router_select` loads the keys of all its rows with the threads of the block together. One selecting
  row is ranked by the whole block, a window's rows by a warp each. It also groups the routes of up to
  eight rows; `k_router_fill` does that for more.
- `k_router_gate_rows` takes more than eight rows of a batch in one pass over the gate. A block stages
  eight rows and adds the products in `k_router_gate`'s order.

At three rows beside an attention mixer (nsys): gate 72 → 58 µs, select 31 → 16 µs. A whole step at c1 is
0.2 ms shorter ([M2_NOTES.md](M2_NOTES.md) §9).

**As built (M2, the start of a block of several slots).** The router is the head of the experts' chain, and in a
batch that chain started late. The mixer's in-projection had a block on every SM, so gate, select, fill and
`latent_down` each waited for blocks of it to end, and at 16 rows the experts started 283 µs into a GDP block
of 980. Three things together bring that to 132 µs (nsys, c8):

- the in-projection leaves 12 SMs free (K03);
- nothing is placed on them early only to wait there: `k_linear_parts` and K09 behind the in-projection are
  not dependent launches;
- `k_router_gate_rows` zeroes the counters that the select adds to. A `cudaMemsetAsync` between the two did
  that before; it is a node of its own in the graph, and the chain stood still for about 17 µs around it.

What it does for a step is in [M2_NOTES.md](M2_NOTES.md) §14.

### K06 `w25_decode`

A port of the baseline's decode path `[WT:w25/kernel.cu]`
(`moe_q2nl_w1_dedup_m16_h2_kernel<4,2,128,true,false><<<384,128>>>`,
`moe_q2nl_w2_dedup_m16_noatomic_h2_kernel<2,128,false><<<384,128>>>`) with three changes: the input
rotation is the `WHT64_HALF` epilogue of the latent projection (one launch fewer), the slot reduction is
fused with the latent RMSNorm, and the register cap is halved.

| Entry point | Does | Grid / block |
|---|---|---|
| `w25_w1` | for each distinct expert: `h = clamped_relu2(Ŵ1_rot · a) · 0.25`, then WHT64 of `h` in 64 blocks, stored FP16 | `<<<384, 128>>>` persistent grid, work items = (expert, 4-row group) |
| `w25_w2` | for each route: `y = (Ŵ2_rot · h) · w · 4`, FP32, no atomics | `<<<384, 128>>>` (288 when M ≤ 8, as spark.cu) |
| `w25_reduce_norm` | `out[row] = RMSNorm_768(Σ_slots y)` with `MOE_LATENT_NORM`, BF16 | `<<<dim3(3, M), 256>>>` |

| | |
|---|---|
| Inputs | `a` FP16 [M, 768]; `Groups`; `MOE_EXPERTS` (`W25Q2`), addressed as `base + e·1,769,472 + sub_offsets[i]` |
| Scratch | `h` FP16 [M, 10, 4096]; `y` f32 [M, 10, 768] |
| Arithmetic | codes → FP16 pairs by byte permutation; in-group dot in FP16; `fmaf` with the FP16 scale into FP32 `[SCU:src/kernels_mxfp4_w25.cuh]` |
| Registers / shared | target ≤ 64 with `__launch_bounds__(128, 8)`; the baseline compiled to 128 (W1) and 122 (W2) under `__launch_bounds__(128, 4)` `[STUDY §1.2]` |
| Small-M paths | M = 1: dedicated kernels on grids `(64, 10)` and `(48, 10)`; M = 2–4: dedup-by-4 on 384 / 288 blocks; M ≥ 5: m16 — the dispatch of `[SCU]`, which the vLLM port lacks. `[STUDY §1.7]` values this at −0.4 ms per step. A c1, K = 2 step is M = 3. |
| Measured baseline | effective 178 GB/s at M = 1 (59.61 µs), 208 at M = 3 (150.18 µs), 226 at M = 12 (526.37 µs) per layer `[STUDY §1.3]` |
| Bytes | 28 × 22.18 distinct experts × 1,769,472 = **1,098.9 MB → 4.88 ms at 225 GB/s, 4.03 ms at 273 GB/s**. Distinct experts follow the study's occupancy model, 92·(1 − e^(−8.46·M/92)) `[STUDY §2.3]`. |

**As built (M1).** Three kernels per call (W1, W2, `k_expert_reduce` with one block per row). M = 1 takes
`k_expert_line`, not a port of the baseline's M = 1 kernels: in the m16 layout every lane reads one word
of a different row per MMA, and the memory system charges per request (§1.3 and M1_NOTES §5.2). The
line kernel loads each code line once, as one coalesced load of 32 words. A word is 16 codes of one row
and four consecutive words are one 64-column scale group, so lanes 4q…4q+3 hold group q of the line. A
lane keeps its own word and presents it as A row q of `mma.m16n8k16`, with the activations of the same
columns as B column q: element (q, q) of the result is the group's Σ code · x, and four MMAs walk the 16
codes of every word. Scales are read as whole lines in the same row-major order (one scale line per
eight code lines). An item is 64 rows of W1 (a rotation block, 16 rows per warp) or 16 rows of W2 (4
per warp); a persistent grid of 128-thread blocks, as many as an SM holds (12 by threads at 40
registers, 10 for W2 by shared memory), pulls (route, item) pairs. Measured per launch with a sync
each: W1 62.0 → 51.8 µs, W2 70.3 → 45.7 µs; a K06 call 133.8 → 104.0 µs, 108 → 140 GB/s. The stage is
compute-bound, not memory-bound (M1_NOTES §5.2.6). The line kernel needs line-aligned records, rows of
at least eight groups and warps that end on a scale line; anything else, M > 1 and MXFP4 take
`k_expert<FMT, STAGE, NB>`, the m16 layout with decode in registers.

**As built (M2, device).** `k_expert_line` also takes a decode window of up to `kLineRows` = 4 rows
(408e7b2). Its rounds are of equal width, and a window launches without programmatic dependence
(aff17de, 4ee3d53; [M2_NOTES.md](M2_NOTES.md) §7). In W1 an item of a window takes up to `kLineShare` = 3
routes of one expert (4e4c3c1). Each code line is loaded and decoded into A fragments once. Every route
keeps its own activations, MMAs and sums, so each row is bit for bit the row alone. W2 and one-row calls
take one route an item, because a sharing block holds 64 registers, not 40, and an SM eight of them, not
twelve. The grid is what the device holds at once (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`): at one
row, 576 blocks for W1 and 480 for W2. Each warp keeps two code lines in flight. Measured with a sync per
launch on 4e4c3c1:

- K = 0, the bench prompt: 91.7 µs and 158.7 GB/s a call;
- K = 2, the baseline's c1 prompt, three rows: 201.2 µs and 169.5 GB/s.

MXFP4 (K08, the drafter) takes the same kernel since 2762403.

**As built (M2, two lines an MMA).** `mma.m16n8k16` has sixteen A rows, and one code line fills eight. The
other eight now hold the line with the same columns of a row further down (the next row, or the second
next in W25's W1, whose rows are one and a half lines). Both lines share the four MMAs and the B loads
from shared memory; the second line's group sums are the diagonal of the lower half. A warp holds the
scale lines of all its rows in registers (at most four). Each row keeps its order of sums, so rows are bit
for bit what they were. In the c1 step (K = 2) the line stages were the longest work of a MoE block; this
is worth 0.45 ms of the 19.5 ms step.

**As built (M2, the queue).** The items of a line stage are no longer dealt out beforehand (item = block +
round × blocks). Beside the mixer's kernels on the other lane a block may get its place on an SM late, and
it then still had its whole share to do when the others had left. The blocks now take the next item from a
counter in device memory (`rt->expert_next`, one per lane and stage), one atomic an item, while they finish
the item before. Block 0 of a stage sets the other stage's counter back to zero. Which block runs an item
changes no bit of it. At c1 a block of the trunk with experts became 8–12 µs shorter, and a step 0.35 ms
([M2_NOTES.md](M2_NOTES.md) §9). In this kernel W1 shares an item between up to three routes of an
expert; W2 leaves the lines that routes share to the L2 cache.

**As built (M2, the rows of several slots).** From five rows on a call takes the kernels of
`k06_batch.cu`, which stream an expert once for up to eight of the routes that chose it. By the study's
occupancy model (above) the 135 routes of 16 rows name about 71 different experts, so nearly half of what
the line kernel reads of W2 it has read before. Here one `mma.m16n8k16` multiplies sixteen output rows of a
scale group by the same columns of eight routes, and all of its 128 sums are used; the line kernel uses
the diagonals.

- `k_expert_batch_w1`: an item is a rotation block of 64 rows, sixteen a warp, for up to eight routes,
  whose activations the block stages whole. 128 threads, 72 registers, four blocks an SM.
- `k_expert_batch_w2`: an item is 128 rows, sixteen a warp. Eight routes of 4,096 activations are 64 KB,
  so they pass through two windows of 512 columns, one read while the other is filled. 256 threads, 80
  registers, one block an SM.
- Code and scale lines are loaded whole, as in the line kernel. An MMA wants the same scale group of
  eight (sixteen) rows; `quad_transpose` turns eight lines into eight such registers a lane with twelve
  shuffles.
- An SM would hold five blocks of W1 and two of W2. They are no faster alone, and in the step they take
  registers and shared memory from the mixer's kernels on the other lane.

A route's arithmetic is the line kernel's: the columns that share an MMA, the chain of a group's MMAs, the
product with the scale rounded on its own, eight sums by the group's index modulo 8 and the tree that
closes them. So a row keeps the bits it has alone, provided that a result of an MMA does not depend on the
place of its row and column. The PTX documentation leaves the order of accumulation open and does not
promise that; `tests/experts.rs` holds the device to it, at every number of rows from 1 to 32, with
activations of like and of widely different sizes.

| Rows | Routes, distinct experts | Line kernel | Batch kernel |
|---:|---|---:|---:|
| 3 | 25.4, 22.9 | 196–199 µs | not used |
| 5 | 42.2, 34.7 | 293–296 µs | 294–299 µs |
| 8 | 67.5, 49.5 | 407–410 µs | 402–403 µs |
| 12 | 101.2, 62.8 | 512–523 µs | 500–502 µs |
| 16 | 135.0, 72.5 | 609–635 µs | 572–573 µs |
| 24 | 202.2, 82.4 | 823–851 µs | 648–651 µs |

(`time_the_rows_of_a_step`: a call alone, queued back to back, with routes drawn evenly from 92 experts, 8.46 a
row, as that model has it; medians of two rounds at a host load of 3)

Up to four rows (a stream alone at K ≤ 3) nothing changed: the line kernel is the same machine code. W1 of MXFP4
experts has a kernel of this kind too, `k_expert_batch_mxfp4` (K08).

### K07 `w25_prefill`

A port of `grouped_mm<Down, Tiles>` `[WT:w25/prefill.cuh]`: per 64-column step, stage inputs with 16-byte
copies, load one `u64` of codes and one scale per lane, decode with
`sel = ((v >> 2l) & 0x303) * 0x22 + 0x1010; __byte_perm(0xb73fbe0b, 0x3e0b373f, sel)`, multiply by the
scale (`__hmul2`), WMMA `m16n16k16` with FP32 accumulation. Epilogues: W1 →
`clamped_relu2(acc, 16) · 0.25` then WHT64, FP16; W2 → `acc · route_weight · 4`.

| | |
|---|---|
| Dispatch | M < 256 → K06; 256 ≤ M < 1,536 → 16 routes per group; M ≥ 1,536 → 32 routes per group with grids `dim3(64, 512)` (W1) and `dim3(12, 512)` (W2), 128 threads `[WT:w25/kernel.cu]` |
| Registers / shared | 40–64 registers; 15,616 B and 22,016 B shared `[STUDY §1.2]` |
| **`kChunkRows = 8192`** | The baseline uses `kChunkRows = 3200` and `kGroupBytes = 640000` `[WT:w25/launch.h]`, so a prompt of more than 3,200 rows re-streams every latent MoE's weights once per chunk. Measured: +3.13 ms per extra chunk per layer; fit `T ≈ 4.03 ms × chunks + 2.46 µs × M`; M = 8,192 takes 32.67 ms `[STUDY §1.4]`. sparkplug sizes scratch for one chunk of 8,192 rows: `a` 12,582,912 + `h` 671,088,640 + `y` 251,658,240 + `Groups` 1,224,708 = 936,554,500 B (893 MiB) `[ESTIMATE: from the scratch shapes in WT:w25/binding.cpp; STUDY §4.5 quotes 892 MiB]`. Projected M = 8,192: 24–27 ms per layer `[STUDY §4.5]`. |
| Bytes | one stream of the layer's distinct experts per chunk; with one chunk, at most 905,969,664 B per layer, 25.4 GB per pass (113 ms at 225 GB/s `[STUDY §4.4]`) |
| Next step (P2) | replace the shared-memory decode with the register-resident pattern of K04; `[STUDY §5, Rank 2]` |

**As built (M1).** The thresholds of the table are the baseline's. K07 has its own: up to 4 rows run K06's line
kernel, up to 8 `k_expert`, and more `k_expert_gemm`, one block of 24 warps an SM with windows of 256 columns. An item
of W1 is 24 tiles for up to 96 routes of an expert, one of W2 48 tiles for up to 48, so that a route's 8 KB of `h` is
read once. Records of another geometry stay with `k_expert`, 32 routes at a time. The scratch is sized for a pass of
8,192 rows, one chunk ([M1_NOTES.md](M1_NOTES.md) §5.7).

**As built (M2, the window after this one).** W2 reads the `h` of a route once, and from memory: 8 KB. While it computes
over a window of 256 columns it now asks for the next one in L2, and for the lines its code rows get to. The epilogues read
shared memory by 16 bytes, with four spare words a route so that the four rows a warp stores at once lie in different
banks. A lane then has eight neighbouring values, three of the rotation's six stages stay within it, and `h` and `y` are
written by 16 bytes. Both have to be aligned for that, as the engine's are; other buffers take `k_expert`. W2 spills 52 B
a thread instead of 188. The bits are the same.

**Tried and dropped (W1 and W2 of the 2.25-bit records).** Each keeps the bits of `k_expert_gemm`. Memory does not bound
this kernel: with the weights and `h` in L2 a layer takes 2 % less time. Speeds are of a layer alone, random records and
evenly spread routes `[MEASURED: by turns with K07]`.

- Items from a queue, as the kernel for a step has them, and not every 48th to a block: 1.15 times the speed at 5,960 rows,
  the same time at 24 to 1,024. In the engine the experts of an 8,191-token pass took 420 ms instead of 444 (one traced
  pass each), a little over 1 % of the pass: too little for another change to this kernel.
- Both stages through a ring that stays in L2: 0.94 and 0.97 times the speed in two shapes written for this, 0.89 times
  with `k07_ring.cu` (8,191 rows, as the next two).
- Items of another shape (16 warps over 144 routes, 24 over 96 one tile high, windows of 128 columns in two buffers):
  0.94 to 1.02 times.
- A cheaper output stage (the routes' rows from shared memory, no exponential where no value of a warp needs it, 16
  values a lane and so a third fewer shuffles): 0.98 to 1.03 times.

**Through a ring (`k07_ring.cu`; `--expert-ring`, off).** `k_expert_gemm` keeps the hidden activations of
every route, 8 KB each, between its two launches: 564 MB a layer for a prompt of 8,139 tokens, which go to
memory and come back, in 640 MiB of scratch. When `h` has slots for fewer rows than the pass has
(`chunk_rows < rows`), one grid runs both stages instead, and `h` goes through 24 places of 96 routes
(18,874,368 B) that are used over and over and stay in L2.

- A chunk is up to 96 routes of one expert. Eleven items of W1 make its `h`, two items of W2 read it; an
  item is 24 tiles of 16 output rows. One block an SM takes items in order from a counter in device
  memory: in step j the W1 items of chunk j and the W2 items of chunk j − 4.
- W2 waits until its chunk's eleven items have written, W1 until the place's last tenant has been read. An
  item waits only for items before it, so there is no deadlock. The counts live behind the line stages'
  counters (`rt->expert_next`), zero before and after every call.
- The columns of an MMA and the order of the sums are `k_expert_gemm`'s, so `y` and `out` have its bits
  (`tests/expert_ring.rs`).
- W25 records of [4,096, 768] only. A pass of other experts keeps a slot for every route, and so do K06
  and K08: a call whose `h` has fewer is an error.
- 768 threads, 80 registers `[MEASURED-COMPILE]`, 80,912 B of shared memory with 512 experts. Its time on a
  device is not measured yet, which is why it is off.

### K08 `mxfp4_moe`

MXFP4 routed experts ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.6): the MTP drafter in both recipes, the
trunk in recipe `mxfp4`. No rotation. E2M1 nibbles decode to FP16 in pairs, through a table with an entry
for each of a byte's 256 values; the E8M0 scale is applied per 32 columns in FP32.

| Entry point | Use | Grid / block |
|---|---|---|
| `mxfp4_w1`, `mxfp4_w2` | ≤ 32 rows (decode, drafter) | as K06 |
| `mxfp4_mm_w1`, `mxfp4_mm_w2` | prefill, recipe `mxfp4` only | as K07 |

Drafter cost: the FFN runs on one row with 10 unpruned routes, 10 × 3,342,336 = 33.4 MB per draft step.
The baseline also keeps a sparse-W2 copy of the drafter's experts (855.6 MB) that brings its draft step to
160.8 MB `[STUDY §2.1, §3.1]`; sparkplug's dense-W2 draft step is 176.5 MB `[TOOL]`. Adopting the sparse
copy is lever L2 in [SPEC.md](SPEC.md) §4.

**As built (M2, device, 2762403).** A step's call, of up to 32 rows (a draft step has one for each entry, a trunk with
MXFP4 experts the windows of all entries; at first it was four, then 16), runs K06's line kernel, `k_expert_line<X_MXFP4>`, when the records are line-aligned and a warp's rows end
on a scale line (`lines_fit<FMT>`). Otherwise it runs the general `k_expert`.

- An MXFP4 code line is 32 words of eight E2M1 codes. Four words make one 32-column group with an E8M0
  scale, and a scale line serves sixteen code lines.
- Two MMAs walk a word. `fp4_pair` builds a byte's FP16 pair with one `__byte_perm`, bit for bit the
  table's.
- Every route keeps its own MMAs and sums, so a window's row is the row alone, bit for bit.
- The sums run in another order than `k_expert`'s, so a row is not bit for bit `k_expert`'s; both are
  held to the reference (`tests/experts.rs`).
- One token, ten routes: 185.6 µs (180.1 GB/s) against 306.5 µs (109.0 GB/s) on `k_expert`
  ([M2_NOTES.md](M2_NOTES.md) §9).

**As built (W1 of a step's rows, `k08_batch.cu`).** From two rows on, W1 of experts of the model's geometry has a
kernel of its own, `k_expert_batch_mxfp4`, whose rows have the bits of the line kernel. A step gets the same tokens whichever
of the two it takes.

- An item is 64 rows of W1 for up to eight routes of an expert, 16 rows a warp. The weights are loaded and decoded once, and an
  MMA multiplies 16 rows by eight routes, where the line kernel uses the diagonal of its MMAs and reads W1 once for three routes.
- The sums are the line kernel's: two chained MMAs from zero a scale group, the scale rounded on its own, eight sums a row and
  their tree. `quad_transpose` (K06) brings eight code lines into that shape with no load of less than a line.
- A block has three code lines a row and works on one while the next is on its way, and takes its next item before it needs it.
- W1 of a step is bound by memory, so only a read that is not made gains anything. In a step of 24 rows of eight streams 205
  routes go to 106 experts: 59 % of these have one route, 21 % two, 9 % three and 11 % more. Three routes a read are 122 reads,
  eight a read 107 `[MEASURED: the routes of 3,136 calls]`. The L2 cache had a part of the repeated ones already, so the time
  falls by less.
- W1 alone on the routes of real steps, the three kernels by turns in random order, 160 to 1,360 turns in two to six runs
  `[MEASURED]`. The times are the medians of the longest run, the last column has the least and the largest of the runs' median
  ratios. The 32 rows have made-up routes, which share fewer experts:

  | rows | `k_expert_line` | `k_expert_mxfp4_gemm` | `k_expert_batch_mxfp4` | against the line kernel |
  |---:|---:|---:|---:|---:|
  | 1 | 75.3 µs | 109.1 µs | 75.2 µs | −1.4 to +0.5 % (not taken) |
  | 2 | 112.9 µs | 152.4 µs | 112.2 µs | −1.9 to −0.8 % |
  | 4 | 215.3 µs | 263.4 µs | 211.9 µs | −2.3 to −2.1 % |
  | 8 | 512.4 µs | 592.1 µs | 495.7 µs | −3.6 to −3.0 % |
  | 16 | 573.3 µs | 658.7 µs | 550.1 µs | −4.5 to −4.4 % |
  | 24 | 810.2 µs | 910.5 µs | 779.1 µs | −4.7 to −4.0 % |
  | 32 | 1,281 µs | 1,455 µs | 1,234 µs | −4.6 to −3.3 % |

- A kernel that only loads the same lines takes 767 µs at 24 rows `[MEASURED]`: what is left to gain without reading less is 2 %.
- The GEMM of a prefill is slower at every one of these sizes, so nothing was lost when steps of more than 16 rows went back to
  the line kernel's order of sums.
- In the model with 4-bit experts, against the build before, medians of four pairs of servers in turn, decode tok/s `[MEASURED]`:
  one stream 105.5 → 106.9 at K = 2 and 106.5 → 107.7 at the engine's K (+1.3 % and +1.1 %), four streams 220.7 → 225.5 (+2.3 %),
  eight streams 300.1 → 305.7 (+2.0 %; +1.7 to +2.3 % by pair). Cold prefill did not change. Greedy texts and their log
  probabilities are those of the build before, alone and with eight streams of two drafts each.

**As built (a prefill pass, `k08_prefill.cu`).** With the 4-bit artifact a pass of more than 16 rows used to run
`k_expert`, which was made for a few rows: two thirds of a cold prefill went there. `k_expert_mxfp4_gemm` has the
shape of K07's kernel instead, one block of 24 warps an SM:

- A block takes its next item from the stage's queue, as the kernel for a step does: experts have very different numbers of
  routes, so blocks with a fixed share would end at different times.
- An item of W1 is up to 96 routes of an expert by 384 of its rows. Two buffers of 96 columns let the kernel
  load the next window as it computes the current one. Row-major W2 processes up to 48 routes by 384 rows
  in windows of 256 columns. The by-column W2 kernel uses two buffers of 128 columns each. A route's inputs are read once an item, and the codes once for all its routes.
- The order of every sum is `k_expert`'s: two chained MMAs from zero for each 32 columns, then the scale in FP32. W2's
  four ranges of 1,024 columns are summed apart and added at the end, so `h`, `y` and `out` have the same bits
  (`tests/experts.rs`).
- A layer of 5,960 rows, with a layer's real records, takes 17.8 ms against 91.0 `[MEASURED: the two kernels alone, by
  turns]`; from 17 rows on it is at least 1.59 times as fast. The rows of a decode step never run it: its sums run in
  another order than the line kernel's, and what a stream gets would depend on how many others decode beside it.
- These are figures of both stages over records as the artifact has them. With W2 by column, the default (below), W1 is
  this kernel's and W2 has kernels of its own.
- Records of another geometry, buffers that are not aligned to 16 bytes and more than 1,024 experts stay with
  `k_expert`; packed scales stay with their own kernels.

**W2 by column (recipe `mxfp4`, on unless `--no-w2-columns`; `kernels/k08_columns.cu`).** W1 ends in a clamped
ReLU², and about nine in ten of the 4,096 values it leaves in `h` are zero. A column of W2 whose `h` is zero adds
nothing to `y`. A record holds W2 by row, 256 columns of one output to a line, so no line can be left out; by column,
the 768 codes of a column are three lines that are read only if its `h` is not zero.

- `Backend::w2_columns` reorders the experts when the engine starts, in device memory and in the place they have.
  W1 stays, W2's codes are turned, and a part of 32,768 B of its E8M0 plane, that of a tile of 256 outputs, holds two
  bits an exponent over a base a row, 8,704 B. A row whose exponents span more than 3 ("far") keeps them as bytes in a
  list behind that, and a tile with more than 24 such rows ("crowded") keeps all of them as bytes. A record has the
  size and the offsets it had, and there is no second copy: 53 MB of scratch are free again afterwards. The artifact
  does not change. A tensor with an exponent of 0 or 255 would stay as it is.
- `SpkWeight.aux` is then `SPK_AUX_W2_COLUMNS`, or `SPK_AUX_W2_CROWDED` for a tensor with crowded tiles. W1 is a kernel
  above: `k_expert_line` or `k_expert_batch_mxfp4` for a step, `k_expert` for as few rows of a prefill (up to 32),
  `k_expert_mxfp4_gemm` for more. The W2 stage has two kernels:

  | rows | kernel | bits of |
  |---|---|---|
  | a step's, up to 32 | `k_w2_columns<0, …>` | `k_expert_line` |
  | a prefill's up to 32, and any 33 to 600 | `k_w2_columns<1, …>` | `k_expert`, `k_expert_mxfp4_gemm` |
  | more than 600 | `k_w2_columns_gemm` | `k_expert`, `k_expert_mxfp4_gemm` |

- `k_w2_columns<ORD, AH, CROWDED>` lists the active columns from `h` as W1 leaves it: nothing is predicted. The kernel that
  also reads crowded tiles is 13 to 15 % slower on more than 16 rows `[MEASURED]`, so only the tensors that have some
  take it.
- The 16 K positions of its MMAs are not 16 neighbouring columns but a pack: the active columns of up to eight half
  groups, one of each chain of sums. Column j of B is chain j's, with the `h` of its own columns and zeros elsewhere,
  so one MMA does the work of eight. This needs an MMA to return the same bits wherever among the K positions its
  products stand. Nothing specifies that. It held for 4,194,304 random sums, with infinities, NaN and subnormal
  numbers among them `[MEASURED]`, and `tests/columns.rs` holds it on every device it runs on.
- `k_w2_columns_gemm` leaves nothing out. In a long pass an expert has so many routes that hardly a column is zero in all
  of them, and each route read apart would cost more than the zeros save. It has the shape of `k_expert_mxfp4_gemm`: one
  block an SM, items from the stage's queue, a record's lines read once for up to 64 routes. An item is 256 outputs, so
  that it reads whole lines, and its columns pass through a window of 256. It reads 25 KB of scales a record, not 98.
- **Fewer blocks of W2 were tried and not kept.** An SM has room for two blocks of `k_w2_columns<0, …>`, 96 on the device, and
  most kernels of the main lane, which run beside the experts, want an SM for themselves. The trial had 48 blocks in a step of 5
  to 16 rows and 64 in one of 17 to 32. W1, W2 and the sum alone took 0.0 to 0.6 % less time at 8 to 32 rows. With W1 by the
  line kernel, whose 480 blocks hold every SM, four streams decoded 1.4 % faster and eight 0.45 %. `k_expert_batch_mxfp4` has
  192 blocks and lets the main lane in by itself. With it nothing was gained: medians of four pairs of servers in turn were
  +0.03 % for one stream at K = 2, and −0.3, −0.2 and −0.6 % for three, four and eight streams at the engine's K. A step of 24 rows
  took 1.2 % longer (+1.1 to +1.3 % by pair) `[MEASURED]`.
- **One stream is near the memory's limit.** Before `k_expert_batch_mxfp4`, a step of three rows (one stream, two drafts) took
  18.5 ms, and 18.0 with 2.25-bit experts `[MEASURED: one trace each]`. By the launch plan and recorded routes they read
  3,807 and 3,729 MB. Both are 206 GB/s, 89 % of the 233 GB/s of a streaming read, at which the 4-bit step would still
  take 16.3 ms `[ESTIMATE]`. W1 is 85 to 90 % of what the 4-bit experts read. Other forms of `k_w2_columns` gained nothing in such a step, or
  were slower: two sets of warps a block, fewer registers, sums by shuffles, whole lines through shared memory, prefetches of a
  line, a dependent launch `[MEASURED]`.
- `h`, `y` and `out` have the bits of the kernels by row at every number of rows (`tests/columns.rs`: 1 to 4,096 rows, both
  kinds of tensors), because the sums are taken in the same tree.
- The drafter's experts are reordered too, but only with the trunk's: recipe `w25` is computed as before.
- Only copies in device memory are reordered, never a mapped artifact, and they no longer have the CRC32C of the
  artifact's sections. With `--packed-scales`, the tensors that are packed stay by row.
- W2 of one call alone, against the kernels by row on the same experts, routes and `h` (90 % zeros), L2 flushed,
  medians of 22, of 11 from 4,096 rows on `[MEASURED]`:

  | rows | by row | by column | |
  |---:|---:|---:|---:|
  | 1 | 64.6 µs | 22.7 µs | −65 % |
  | 3 | 171.9 µs | 39.1 µs | −77 % |
  | 8 | 460.7 µs | 82.7 µs | −82 % |
  | 16 | 912.3 µs | 147.6 µs | −84 % |
  | 17 | 988.1 µs | 173.0 µs | −82 % |
  | 32 | 1,522 µs | 266.4 µs | −83 % |
  | 128 | 3,038 µs | 823.2 µs | −73 % |
  | 512 | 4,119 µs | 3,036 µs | −26 % |
  | 1,200 | 4,657 µs | 4,184 µs | −10 % |
  | 4,096 | 6,456 µs | 5,706 µs | −12 % |
  | 8,192 | 10,449 µs | 8,657 µs | −17 % |

- In the model with 4-bit experts, against the build without it, medians of four pairs of servers in turn, decode tok/s
  `[MEASURED]`: one stream 91.9 → 105.5 at K = 2 and 93.1 → 106.4 at the engine's K (+15 % and +14 %), four streams
  173.4 → 220.5 (+27 %), eight streams 222.7 → 290.0 (+30 %; +26 to +32 % by pair). A cold prefill takes 1 to 2 % less time at
  4,096, 8,192 and 32,768 tokens (−3.2 to +0.7 % by pair).

**Packed scales (MXFP4-S2, `--packed-scales`, off; not run on the device yet).** Where the exponents
of a row lie within 3 of the least one, a base and two bits a group say the same: 58,112 B of scales an
expert instead of 196,608 B, 4.14% less of its 3,342,336 B (`kernels/k08_s2.cuh`; ADR-013 §4).

- `Backend::s2_pack` packs a tensor when the engine starts, reads every exponent back, and puts the
  planes where the W1 scales were. The artifact does not change, and no memory is added: the records
  keep their stride, and the image is freed again.
- A row that spans more ("far") keeps its original exponents: W2's in the W2 scale plane, which stays,
  W1's in the rest of the plane, which has room for 1,674 rows an expert. An expert with more of them
  leaves its whole tensor as it was.
- `SpkWeight.aux` of an MXFP4 tensor is the address of its planes, or 0. With planes, K08 runs `k_s2_line`
  (a step's rows, up to 32) and `k_s2_wide` instead of `k_expert_line` and `k_expert`: the same MMAs and
  the same sums in the same order, so `h`, `y` and `out` have the same bits.
- The copies in device memory no longer have the CRC32C of the artifact's sections. Only residency
  `device` is packed; a mapped artifact never is.

**Records of format 22 (`MXFP4_S2`; not run on the device yet).** The artifact has the same planes, behind the
MXFP4 record that each of its records of 3,403,776 B begins with (ADR-013 §4.2). K08 reads them with the same
kernels, `k_s2_line<FMT, STAGE, EP>` and `k_s2_wide<FMT, STAGE>`: `FMT` is 1 for planes made at start-up and 2 for
format 22.

- `SpkWeight.aux` is the byte of a record at which its planes begin, 3,342,336 for experts of [4096, 768]. A
  call with another offset, stride or size is refused.
- The record has kept W1's scale plane, and a far row of W1 is read from there: that is all `FMT` changes. W2's
  kernels are the same ones for both, with `FMT` 1.
- Without far rows an expert is read with 4.14% fewer bytes, as above. A far row of W1 costs more here, a line
  of 128 B for its 24 B: with 15% of the rows far the saving is 1.88%, and 3.24% with planes made at start-up
  `[MEASURED-CPU: the lines the kernels read, tools/p4_p5_proto]`.
- For records of another geometry, or off a line boundary, there are no S2 kernels. K08 reads them by the
  scales of the MXFP4 record.
- The engine cannot open such an artifact yet: the inventory of `sparkplug-models` asks for experts in `W25Q2`
  or `MXFP4`.

### K09 `gdp_decode`

One launch per GDP mixer per step. Math transcribed from
`[WT:vllm/models/mistral/mistral_large5/nvidia/gdp.py, gdp_decode_prep.py, gdp_decode_triton.py]`; dimensions
`[CKPT: params.json gdp]`: 24 heads, key dimension 128, value dimension 64, 3 Householder updates per token.

For each row of the window, in order, for each head `h`:

```
# causal conv, kernel 4, over q (3072), k (9216), v (4608) channels; no bias; FP32 accumulate
c    = s0·w0 + s1·w1 + s2·w2 + u·w3          # s0..s2: the 3 previous RAW inputs, oldest first
u'   = silu(c);  conv window ← (s1, s2, u)
# gates, FP32
g    = −exp(A_log[h]) · softplus(decay_logit[h] + dt_bias[h])     # softplus linear above 20
β_j  = σ(beta_logit[h, j])                                        # FP32: BF16 would snap β > 0.998 to 1
# recurrence on S[h] ∈ R^(64×128), FP32
S   ← S · exp(g)
for j in 0, 1, 2:
    k̂  = k_j / sqrt(Σ k_j² + 1e-6)
    v'  = (v_j − S·k̂) · β_j
    S  ← S + v' ⊗ k̂
q̂   = q / sqrt(Σ q² + 1e-6) · 128^(−1/2)
o[h] = S·q̂                                    # read after all three updates
```

then `out = rms_norm_64(o ⊙ silu(z)) · o_norm_weight` with `z` the gate slice of the projection
(gate before norm; groups of 64; eps 1e-5). Layouts are head-major: key row `h·384 + j·128 + d`, value
row `h·192 + j·64 + d`; `decay_logit` and `beta_logit` come from `GDP_DECAY_BETA` applied to the normed
mixer input (rows 0–23 decay, then `24 + h·3 + j`).

| | |
|---|---|
| Inputs | `u` BF16 [M, 18432] = `gdp.wqkv_gate` output (q 3072 ‖ k 9216 ‖ v 4608 ‖ gate 1536); normed input BF16 [M, 3072]; `GDP_DECAY_BETA`, `GDP_CONV`, `GDP_DECAY_PARAMS`, `GDP_ONORM`; committed GDP state |
| Outputs | `out` BF16 [M, 1536]; state-ring entries 0…M−1 (state after each row) |
| Grid / block | `<<<dim3(24, 2), 256>>>` (head, half of the value rows): 32 × 128 state elements per block, 16 per thread, register-resident for the whole window |
| Registers / shared | ≤ 64 / 2 KB (k̂, q̂, partial dots) |
| State bytes | recurrent 24 × 64 × 128 × 4 = 786,432 B; conv window 16,896 × 3 × 2 = 101,376 B; 887,808 B per mixer, **28,409,856 B for all 32** `[TOOL]` |
| Bytes | weights 32 × (589,824 + 135,168) = 23.2 MB; state 25.2 MB read + 3 × 25.2 MB written = 100.7 MB → **123.9 MB, 0.55 ms at 225 GB/s** |
| Lever L3 | write the full state for row 0 only and, for later rows, the factors (`exp(g)`, `k̂`, `v'`: 55,392 B per mixer per row); the next step replays them in registers with the same operations in the same order, hence bit-identically. Saves about 43 MB per step `[ESTIMATE: 2 full writes avoided (50.3 MB) − factors written and re-read (2 × 2 × 32 × 55,392 B = 7.1 MB)]`. |
| Pitfalls (each is a parity test) | decay is applied once per token before the three updates; the read uses the state after all three; the L2 norm epsilon is inside the square root; gates must be FP32; the conv state holds raw pre-conv inputs; the output gate is applied before the norm |

**As built (M1).** K09 and K10 launch the same two kernels (`k_gdp_prep`, `k_gdp_scan`) with the same
thread-to-element mapping, which is what makes prefill ≡ decode hold by construction. Prep:
`<<<dim3(24, M·4), 256>>>`, one block of eight warps per (head, token, role); the gate's dot product over
d is eight segments, one per warp, read as whole lines and added in segment order, and the vectors are
32-channel chunks, one per warp. Scan: `<<<24, 1024>>>`, one block per head; a state row belongs to 16
threads and thread `part` holds the values `part, part + 16, …`, so a load instruction of a warp reads
16 consecutive values of each of its two rows. Measured per launch in decode, with a sync each: prep
16.0 → 11.4 µs (it was one warp per role, 96 half-line pairs in a chain), scan 23.8 → 13.1 µs (it was 16
contiguous values per thread, 256 partial-line requests per warp).

**As built (M2, one kernel and lever L3).** `k_gdp_step` (`k09_decode.cu`) runs the mixer step of a decode
window in one launch, `<<<dim3(24, B), …>>>`: a block per (head, entry) computes the gates, the conv
vectors and their norms, the recurrence, the state stores and the gated norm. Everything it reads is staged
in shared memory in three rounds of loads. Prefill keeps the two kernels above (`k10_prefill.cu`), and
`k09_gdp.cuh` holds what both share, so a state reached by decode still has the bits of the one prefill
reaches (P-11). (For a window of the model's geometry prefill has one kernel for the two since, see K10.)

Lever L3 is the flag `SPK_GDP_FACTOR_COMMIT`, which the planner sets for step programs. The state after a
draft row is stored as the factors of its update (`exp(g)`, the `k̂_j` and the `v'_j`: 577 floats a head
instead of 8,192), unless it lies on the checkpoint grid. The next step replays the records of the rows
that were accepted, with the operations of the recurrence on the values it used, so it starts from the
same bits. Row 0 is always stored in full. A chain is therefore at most K records long, and nothing the
engine copies out of the ring is ever in factors (`SpkStepCtl::stores_full`).

Measured: K09 took 29–32 µs a layer at one slot and takes 25; at eight slots 150–158 → 97 µs. Factor commit
alone took 0.3 ms off a c1 step ([M2_NOTES.md](M2_NOTES.md) §9).

**As built (M2, windows of up to eight rows).** A block stages its head's inputs once, whatever the rows, and
the launcher (`lay_out`) takes the first layout that fits the 101,376 B of shared memory:

| Rows | Layout | Shared memory |
|---|---|---:|
| 1 … 3 | every array has its own place | 94,672 B at 3 rows |
| 4 … 6 | the gates' segments, the conv records and their norms lie over the gates' weights and `x`, which nothing reads any more when the first of them is stored | 96,880 B at 6 rows |
| 7, 8 | also the factor records lie where `x` will: they are replayed before `x` is staged, as many at a time as fit | 96,000 B at 8 rows |

- The overlay needs a warp for every segment (32 warps, 4 gates × 8 segments), so that all segments are in
  registers when the first is stored. A smaller block refuses the window (`SPK_E_UNSUPPORTED`).
- A chain is up to 7 records long (`kMaxChain`), and the ring has at least K + 2 entries (`WindowLimits`).
- Staging the operands in four quarters instead was built and measured too. At 8 rows it took 36.0 µs a
  launch without records and 39.5 µs with seven, against 29.6 and 31.1 µs for the layout above: every
  quarter is one more round trip to memory. It was not kept.

### K10 `gdp_prefill`

| Entry point | Does | Grid / block |
|---|---|---|
| `gdp_prefill_prep` | parallel over tokens: conv + SiLU, L2 normalisation of keys and queries, gates; writes per-token per-head records (`exp(g)`, `β`, `k̂`, `v`, `q̂`) | `<<<dim3(24, ceil(M/64)), 256>>>` |
| `gdp_prefill_scan` | sequential over tokens, per head: the recurrence of K09 with the state in registers; gated norm; writes `out` and, at requested grid positions, a **GDP checkpoint** | `<<<dim3(24, 2), 256>>>` |

- **Prefill ≡ decode.** The scan performs the same floating-point operations in the same order as K09.
  A state reached by prefill is bit-identical to the state decode would have reached, so a GDP checkpoint
  is valid regardless of which path produced it. The baseline does not have this property: on `sm_12x`
  its prefill is a chunked WY formulation (64 expanded steps per chunk, BF16 triangular solve) while its
  decode is a Triton kernel `[WT:…/nvidia/gdp.py]`.
- **Checkpoint emission.** The launcher receives a bitmap of grid positions (multiples of 64 inside the
  pass) chosen by the state pool; at each, the scan stores the 786,432-byte recurrent state and the
  3-input conv window of this mixer into the checkpoint buffer. The baseline emits "align-mode checkpoints
  on a 64-token grid" `[STUDY §4.3]`; sparkplug emits only the positions that will be retained.
- **Cost.** `[ESTIMATE, weak]`: roughly 150–300 dependent instruction steps per token per thread at
  1–3 ns each gives 1.2–7 ms per mixer per 8,192 tokens, 40–230 ms for 32 mixers. Unmeasured; it is a
  named risk. Fallback: the chunked WY formulation.
- **Scratch.** Records: 24 × (384 + 192 + 128 + 4) × 4 B = 67,968 B per token per mixer, 556.8 MB for 8,192
  tokens, reused across mixers.

**As built (M1).** A window of 16 rows or more runs four launches: `k_gdp_gates` (the decays and `β_j`, 8 tokens × 8
gate rows a block), `k_gdp_prep_rows` (the conv and the norms of `q̂` and `k̂_j`, a warp for each head, token and role),
`k_gdp_scan_rows` (the recurrence, with a head's state rows split over four blocks) and `k_gdp_norm`. Shorter windows,
and geometries outside these kernels, take the two kernels that K09's M1 paragraph describes, `k_gdp_prep` and
`k_gdp_scan`. All of them share K09's arithmetic (`k09_gdp.cuh`) and its order, which is what P-11 rests on. In the
trace of a 5,961-token pass the scans of all 32 mixers take 195 ms, prep 88, gates 28 and the norm 10
([M1_NOTES.md](M1_NOTES.md) §3). The scan is thus slower than estimated above, 33 µs a token against 5 to 28; the
prefill gates pass with it (§5), so the WY fallback was not built.

**As built (M2, the vectors stay on the SM).** `k_gdp_prep_rows` wrote 68 KB of records a token and `k_gdp_scan_rows` read
them back. For the model's geometry (`key_dim` 128, three updates, `value_dim` a multiple of 32) one kernel now does the
work of both, `k_gdp_prep_scan`, `<<<dim3(24, 2), 256>>>`: a block has 32 state rows of a head and an SM to itself.

- *Producers.* Four warps, one for each of `q̂` with the output gates and the three `k̂_j` with their `v_j`, compute 16 tokens
  from `u` into shared memory, four tokens at a time. The gates still come from `k_gdp_gates` through the records.
- *Consumers.* Four warps run the recurrence over the 16 tokens before. The two halves of shared memory change hands at a
  barrier: 2 × 41,216 B, allotted at launch, because a static array may have 48 KiB.
- *The chain.* The recurrence is one chain of dependent operations a token, so its latency is what counts. A state row
  belongs to four threads with 32 values each, not to sixteen with eight, which makes a dot product two shuffles instead
  of four. The loads of a token lie in the time of the shuffles before it, and the read-out of a token beside the first
  update of the next. Of a vector, a 16-byte load gives a lane four values, and the eight lanes that read the same four
  are neighbours: such a load takes the SM's shared memory two clocks `[MEASURED]`.
- *Same bits.* Every operation on a value and its order are those of `k09_gdp.cuh`. Divisions, square roots and SiLUs take
  sequences without a branch where these equal the plain functions, checked for every float of the ranges
  (`rcp_in_range` and its siblings in `common.cuh`); a group of tokens with a value outside takes the plain functions.
  `tests/gdp.rs` holds P-11 also off the checkpoint grid, for loud activations and for a pass into its own ring entry.
- *The conv windows* of the stored states are written by `k_gdp_norm`: a pass may store into the entry it starts from,
  and a block that is still to start reads its window there.

`[MEASURED: the launcher alone, medians]` 10.2 → 3.3 ms for 5,960 rows and 13.7 → 4.8 ms for 8,139; 16 rows take 0.77 of
the time they took, 256 rows 0.37. Other geometries keep the four launches above.

### K11 `dsa_index`

Semantics from `[WT:…/nvidia/indexer.py, sparse_mqa.py, sparse_mqa_fp8_cache.py, fp8_scales.py]`.

**`dsa_append`** — for each row, at position `p`:

- **KV row** (528 B): key 256 × E4M3, value 256 × E4M3, four FP32 scales (key groups 0–127 and 128–255,
  value groups likewise). A scale is the power of two at or above `amax/448`
  (`(bits + 0x7FFFFF) & 0x7F800000`).
- **Indexer key** (132 B): `LayerNorm_128(wk · x)` (with bias, eps 1e-6) as 128 × FP8 plus one FP32 scale.
- Head weights `w' = (weights_proj · x) · 128^(−1/2) · 4^(−1/2)` → scratch f32 [M, 4].
- `x_ln = LayerNorm_3072(x)` (`q_input_norm`, with bias, eps 1e-6) → scratch, the input of the `wq_b` projection.

`wk` and `weights_proj` are one merged BF16 matrix [132, 3072] (`DSA_IDX_WK_WP`, 811,008 B). Rows of
rejected drafts are overwritten when their positions are reached again; nothing is ever erased.

**`dsa_index_topk`** — for each row `t` at position `p_t`, over positions `s ≤ p_t`:

```
score[t, s] = Σ_{h=0..3} w'[t, h] · relu( q_idx[t, h] · key[s] )        # relu per head, before the weighted sum
```

and selects the 2,048 highest (`dsa.topk = 2048` `[CKPT]`). When fewer than 2,048 positions are visible
the list is filled with −1 and the mixer is plain causal attention. Selection is a two-pass histogram
threshold followed by a position-ordered compaction; ties at the threshold go to the higher position.

| | `dsa_append` | `dsa_index_topk` |
|---|---|---|
| Inputs | `dsa.qkv_proj` output BF16 [M, 4608] (q 4096 ‖ k 256 ‖ v 256); normed input; `DSA_IDX_WK_WP`; norms | `q_idx` BF16 [M, 4, 128]; `w'`; indexer keys `[0, p]` |
| Outputs | KV rows and indexer keys at `p … p+M−1`; `w'`; `x_ln` | `sel` i32 [M, 2048] |
| Grid / block | `<<<M, 256>>>` | `<<<ceil(L/4096), 256>>>` scan + `<<<M, 256>>>` compaction inside the same entry point via a two-phase block role |
| Bytes | 811,008 weights + 660 written per row | `L × 132` per mixer per step: one scan serves all rows of the window |

**As built (M1).** (1) The indexer projection `wk_wp · x` has a defined summation order, the same in
the reference backend and on the device (`dot_lanes64`): 64 strided partial sums, pairs `2l, 2l + 1`
added, then a pairwise reduction of the 32 values at strides 16, 8, 4, 2, 1. One warp per output
reproduces it with one full-line load per 64 elements, which is what keeps index keys bit-exact at 41 µs
per mixer instead of 247 µs; it needs `d_model` to be a multiple of 64. (2) Selection uses the FP32 scores kept in a scratch buffer
(`SpkDsaIndexArgs.scores`). All radix selectors give ties to the higher position and return the chosen
positions in ascending order. (3) The append is two launches (`k_dsa_dots`, or
`k_dsa_dots_rows` with four rows a block in passes of four rows or more, then `k_dsa_append`) and the top-k
two (a scan and a selector), per group of 256 rows in prefill, where
the scan is skipped while no row of a group sees more than `topk` positions. (4) A scan block takes 256
positions at a time; their key records are contiguous (33,792 B) and are copied into shared memory as
264 whole lines before each thread scores its position from there, in the same order as before:
41 µs per launch at 6,000 positions where word loads per lane took 55 µs, and 0.30 s instead of 0.39 s
for the scans of a 5,961-row prefill.

**As built (M2, round trips).** A decode row's launches were chains of dependent loads, not bandwidth.
The append loads its row of `x` once; the scan copies eight key lines a warp at a time; the select runs
16 warps with eight scores in flight each, and finds the threshold's bucket with one warp over the 256
counts instead of one thread; K12's merge loads sixteen partial sums at a time. Every sum keeps its order,
so keys, KV rows, scores and selections stay bit-exact. One-stream profile at 5,000 positions, three
rows: append 11.7 → 8.7 µs, scan 27.4 → 17.0, select 27 → 11.4, K12's first stage 22.8 → 18.2.

**As built (M2, the rows of several slots).** K11 and K12 take the rows of up to sixteen entries in one call.
A row finds its entry's control block, slot record, position, KV rows and keys through its index. The scan
stages a span of an entry's keys once for up to four of its rows, and hands out as many items to every entry
as the one furthest on needs; items past an entry's own keys are skipped. K12 splits a row's selected
positions as its entry alone would, because that split is the order of the row's sums. A pass of up to 8 rows
(`kSmqaDecodeRows`, the longest window) is split as one row is; it was 4.

**As built (M2, the scan's arithmetic).** The scan was bound by its instructions, not by memory. For two rows
its inner loop now has 162 instructions per four key values; it was 391, because two rows took the kernel for
three. The bits stay those of the reference, which adds `q · (code · scale)` from left to right:

- a BF16 value times an E4M3 code is exact in FP32, so the product can be fused into the sum;
- the key's scale is a power of two, so it can be applied once, to the finished sum. This holds as long as
  nothing leaves the normal range of FP32;
- the codes are decoded in pairs to FP16, which holds every E4M3 value (`cvt.rn.f16x2.e4m3x2`).

A copy of the keys serves as many rows as an entry has, up to four, and takes two round trips to memory instead
of five. At c8 (16 rows, nsys) the scan takes 68 µs instead of 115 with nothing beside it, and 93 instead of
153 beside the experts. At c1 it is not on the critical path. `dsa.rs` compares every score with the
reference's sum.

**As built (the scan of a prefill pass).** `k_dsa_scan` gives a warp one to four rows, which is right for few rows. In a
prefill pass thousands of rows look at the same keys, and at 32K the scan was a tenth of the pass and more. From 32 rows
of one entry on, `k_dsa_scan_rows` takes 32 rows by 256 positions as an item: it decodes the keys once into shared memory
as BF16 and computes tiles of four rows by eight positions from registers. The sums run from left to right as above,
so every score has the same bits (`tests/dsa.rs`). The kernel alone is 2.8 to 3.0 times as fast at 8K to 100K positions,
and 1.98 times at 32 rows `[MEASURED: by turns with the kernel for a step]`. It needs 100,096 B of shared memory, one
block an SM. Rows of several entries, the append's commit and other geometries stayed with `k_dsa_scan`;
those of a step have a kernel of their own since (below).

**As built (M2, reference backend).** Two additions for the MTP block. (1) With `from_ctl != 0`,
`start_position` is an offset added to `ctl->position`: the trunk passes 0, and the pass that makes draft
`j ≥ 1` runs at `position + j − 1`. (2) `SPK_DSA_PACKED_NORMS = 4`, with the append: the two indexer
norms come from the one `[2, 3200]` tensor `MTP_IDX_NORMS` (weights `q ‖ k`, then biases `q ‖ k`), so each
bias is 3,200 values after its weight instead of directly behind it. The M1 device kernel ignored both
([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §5); the device kernel has had them since M2.

**As built (the index of a step at long contexts).** What grows with the context in a decode step is this index. From 5,988
to 129,939 tokens the step of one stream grew by 3.09 ms (4-bit experts, K = 2). Its ten launches of K11, nine with three rows
and one with one, grew by 3.13 ms in all when timed alone `[MEASURED]`. The kernels alone, with random keys and the caches
emptied before each launch, for the three rows of one stream; each figure is a median in µs and holds about 5 µs of an
empty launch `[MEASURED: GB10]`:

| Positions | Reading the keys once | `k_dsa_scan` | `k_dsa_select` | K11 before | K11 now | K12 |
|---:|---:|---:|---:|---:|---:|---:|
| 3,000 | – | – | – | 23 | 26 | 33 |
| 6,000 | 10 | 18 | 18 | 30 | 28 | 36 |
| 12,000 | 13 | 27 | 26 | 48 | 36 | 38 |
| 32,000 | 25 | 49 | 58 | 100 | 61 | 39 |
| 130,000 | 79 | 161 | 205 | 350 | 169 | 40 |
| 523,000 | 301 | 922 | 787 | 1,724 | 626 | 40 |

With four streams of three rows K11 went from 690–705 µs to 415 at 130,000 positions, where reading the keys once takes 300,
and from 43 to 32 at 3,000 `[MEASURED]`. The bus was not the limit, and page mapping costs nothing that shows: at 130,000
positions a kernel that only reads the keys gets 232 GB/s. Two other things cost the time:

- *The scan was general.* `k_dsa_scan` takes the number of heads and their dimensions at run time. It has a branch for every
  possible head and computes addresses for every four dimensions: 269 instructions in the inner loop for three rows, where
  the same loop with 4 heads of 128 as constants has 73 `[MEASURED-CPU: SASS]`. `k_dsa_scan_step` has them as constants. Its rows
  share a copy of the keys, for a window on its own too, where `k_dsa_scan` reads them once for each row. At 130,000
  positions the repeated reads came out of the cache and cost 7 µs; at 523,000 they did not, and three reads took 834 µs where one
  takes 301 `[MEASURED]`. The sums run in the same order, and so every score has the same bits.
- *The select waited for memory.* One block a row read the scores five times, 128 lines in flight, with a barrier for every
  512 positions of its last pass. `k_dsa_select_step` reads them twice, 256 lines in flight. The first read counts the scores by
  their upper 13 bits, and the topk-th highest falls into a bucket of a few hundred. The second walks the positions in order
  and keeps two lists, those above the bucket and those in it. The threshold is found inside the second list, and the two
  are merged by position. When a bucket holds more than 4,096 scores (ties, scores that hardly differ), further reads
  refine it first. The threshold, the ties and the order of `sel` are those of `k_dsa_select`.

A trace of the server's launches shows the same. With one stream these two kernels grow between 8,000 and 130,000 tokens and
no other one does; with four, K12 grows a little too. In µs a launch, before and now `[MEASURED: SPARKPLUG_KERNEL_TRACE, K = 2]`:

| Tokens | Streams | Scan | Select | K12, both launches |
|---:|---:|---:|---:|---:|
| 8,000 | 1 | 18 → 15 | 19 → 18 | 36 → 33 |
| 32,000 | 1 | 46 → 32 | 54 → 32 | 35 → 36 |
| 130,000 | 1 | 165 → 103 | 189 → 83 | 37 → 36 |
| 8,000 | 4 | 44 → 30 | 20 → 18 | 80 → 69 |
| 32,000 | 4 | 118 → 96 | 54 → 33 | 78 → 70 |
| 130,000 | 4 | 359 → 309 | 197 → 88 | 101 → 95 |

With four streams the scan is now at what the memory gives: reading their keys once takes 300 µs. The new kernels have no trace
at 522,013 tokens; the ones before took 830 and 760 µs a launch there.

In the server, with both kernels in one process and by turns over the same cached prompts, greedy, K = 2, 4-bit experts
`[MEASURED: median time between steps]`:

| Prompt | Streams | Before | Now | Pairs | Change, median (range) |
|---:|---:|---:|---:|---:|---:|
| 5,988 | 1 | 18.97 ms | 18.93 ms | 60 | −0.2 % (−1.0 to +1.1) |
| 5,988 | 4 | 24.07 ms | 23.81 ms | 48 | −0.2 % (−13.2 to +10.3) |
| 31,947 | 1 | 19.71 ms | 19.40 ms | 3 | −1.7 % (−1.8 to −1.3) |
| 31,947 | 4 | 27.90 ms | 27.80 ms | 3 | −0.5 % (−0.8 to −0.1) |
| 129,939 | 1 | 22.06 ms | 20.55 ms | 3 | **−6.9 %** (−7.0 to −6.6) |
| 129,939 | 4 | 29.77 ms | 27.17 ms | 3 | −8.9 % (−13.3 to −5.5) |
| 522,013 | 1 | 35.35 ms | 25.33 ms | 3 | **−28.5 %** (−28.5 to −28.1) |

Every text was the same with both. In tok/s that is 103.3 instead of 96.3 for one stream at 129,939 tokens, 69.9 instead of
63.9 for each of four, and 81.8 instead of 59.2 for one at 522,013.

At 3,000 positions K11 takes about 3 µs a launch longer for one stream than before `[MEASURED]`; up to `topk` positions there is
nothing to choose.

**Long prefill groups.** The launcher chooses a selector for each group using the number of visible
positions at the end of that group, including a partial final group. Through 4,608 positions it uses
`k_dsa_select`. Above that it uses `k_dsa_select_prefill` when its scratch space fits in 48 KiB.
The new selector groups equal histogram updates within a warp. It normally reads the scores twice,
refining the threshold bucket when more than 2,048 candidates remain. Larger scratch requirements
fall back to `k_dsa_select`. Decode and commit keep their existing selector paths.

**As built (the certified scan of long prefill groups).** A group of 64 to 256 rows that sees more than 4,608 positions, at the
model's index geometry and top-k, has its scores from the BF16 tensor core: `k_dsa_scan_tc`. Those scores are not the exact ones,
whose sums run from left to right, and they are only used where that cannot matter. The scan also stores, behind the scores, what
bounds their distance: `E = 512 u · Σ_h |w_h| ‖q_h‖ · max_s |scale_s| ‖k_s‖` and a pad for underflow, `u` = 2⁻²⁴. NVIDIA documents
accumulation "with at least single precision" for `mma` and leaves order, rounding and subnormal inputs open. With truncation
that is 256 u over the eight steps, the exact sum adds 127 u and the sum over the heads 10 u `[ESTIMATE: worst case]`.
`k_dsa_select_tc` finds the threshold to 24 bits. A position more than 2E above it is selected, one more than 2E below is not,
and those between are scored again exactly and ranked by that. A row has no such proof if a key, a scale or a query is NaN,
infinite or above 10⁹, if a query element that is not 0 is below 2⁻⁶⁰ (the tensor core may take a subnormal for 0, and squares in
`‖q‖` underflow), or if more than 2,048 positions lie between. `k_dsa_tc_repair` then scores and selects the whole row exactly.
It returns at once if no row asked for it. The selection has the same bits as before (`tests/dsa.rs`). The certificates take up
to eight floats behind the last visible score, so a stride without them, or one that is no multiple of 4, keeps the exact scan.

**As built (a drafter's pass without an index).** With `--mtp-reuse-selection` the drafter's passes `j ≥ 1` run `k_dsa_extend`
(`SPK_DSA_EXTEND = 8`) in place of the append, the scan and the select. It stores the row's KV row and no key, and
writes a selection of `topk + 32` entries: what the commit row selected in pass 0, then the positions of the drafts so
far, then −1. While all visible positions fit into `topk` that is the selection an index would make. Beyond that the
drafts may differ, and the emitted tokens do not, because the trunk verifies them. The key a draft pass leaves out
is written by the next step's pass 0, as the key of a rejected draft is.

**As built (page tables, [ADR-017](ADRs/ADR-017-shared-paged-kv-pool.md) stage 1).** A slot record may name a
page table, `SpkSlotView.page_table`; the engine names one with `serve --kv-pool`. Without one, position `p` is
record `p` of the slot's KV rows and keys, as it always was. With one, it is record
`page_table[p >> 8] << 8 | p & 255` (`spk_kv_row` in `common.cuh`), the same in every layer: a page is 256
consecutive positions (`SPK_KV_PAGE_SHIFT`). A table changes where a record lies and nothing else. Positions,
`sel` and the order of every sum are as without one, so the bits are the same whichever pages a table names.

- The append asks for the record of its position once a block. An entry of `0xFFFFFFFF`
  (`SPK_KV_PAGE_UNMAPPED`) names no page: nothing is stored there, as at a position past the capacity.
- The scan asks once an item. An item is a span of 256 or 128 positions that begins at a multiple of the span, so
  it lies inside one page and its key records are one run, as before; the launcher refuses a page that is not
  whole spans. The positions of a page that is not mapped score −∞ and no key is read.
- K12 asks once for each selected position, in warp 0, where a chunk's positions are read: from there on it has
  records where it had positions, and the gather does not know. A position in a page that is not mapped counts
  for nothing, like a negative entry of `sel`.

Registers, from `tools/kernel_lab/report.py` with nvcc 13.0.88 for sm_121a `[MEASURED-CPU]`: `k_dsa_scan<1>`
63 → 64, `k_dsa_scan<4>` 80 → 78, `k_smqa_tc` 126 → 127, every other kernel of K11 and K12 as before; no spill, no
larger stack. An SM counts registers in eights, so no kernel changes its blocks an SM. `tests/paged.rs` runs one script of launches
on slots without a table, through a table in order and through shuffled tables over one pool, and compares
every stored row, `sel` and K12's output byte for byte. What a table costs is in ADR-017 §13.

Per token, per DSA mixer, the KV arena holds 528 + 132 = **660 B**; with 8 trunk DSA mixers and the MTP
block, **5,940 B per token** (the baseline's packed row: 5,944 B per token slot `[STUDY §4.2]`).
Indexer scan per step over the 8 trunk mixers: 5.9 MB at the bench prompt's 5,633 tokens; 138.4 MB at
131,072; 553.6 MB at 524,288 `[TOOL]` — at long contexts the scan becomes a first-order term
([SPEC.md](SPEC.md) §4.6).

### K12 `smqa_attend`

| | |
|---|---|
| Semantics | `score[h, s] = (q_h · K_s) · 256^(−1/2)` for 16 query heads against the single key head; plain softmax over the selected valid positions; `out_h = Σ_s p[h, s] · V_s`. No positional term, no soft cap `[WT:…/nvidia/sparse_mqa.py]`. |
| Inputs | `q` BF16 [M, 16, 256]; `sel` i32 [M, 2048]; KV rows (E4M3 × per-128 scale) |
| Outputs | BF16 [M, 4096] → `dsa.o_proj` |
| Grid / block | `<<<dim3(M, 16), 256>>>` (row, head): gather keys, scores in 8 KB of shared memory, softmax, gather values |
| Registers / shared | ≤ 48 / 8,192 B |
| Bytes | 2,048 × 528 = 1.08 MB gathered per row per mixer (the 16 head blocks of a row hit the same rows in L2); 8 mixers × 3 rows = 25.9 MB per step, upper bound when the rows select disjoint sets |

**As built (M1).** Position-major, not head-major: the (row, head) grid above read every KV row 16 times
with one lane per row and took 168 µs per mixer at 300 positions and 1 ms at 2,048. `k_smqa` gives a
block (256 threads, 39.7 KB of shared memory, two blocks per SM) chunks of 32 selected positions. Per
chunk, eight warps copy the 32 KV rows into shared memory with one coalesced load per line (five lines
per row); scores for all heads come from there (a lane holds 32 key values of one position in
registers and reads `q` from a layout in which the eight slices of a warp hit eight banks); the chunk
then joins a running softmax per head — maximum so far, Σ exp(score − maximum), and per channel
Σ exp(score − maximum) · V, rescaled when the maximum moves. Grid `<<<dim3(M, B), 256>>>`: B = 1 when
the call brings no `SpkSmqaArgs.parts` (prefill, whatever its rows: §1.4) or the rows fill the device,
and the block stores the output; otherwise B is as large as `parts` and the device's block slots allow
(one block per chunk for a decode row), each block stores (maximum, sum, partial sums) and `k_smqa_merge`
`<<<dim3(M, heads), 256>>>` combines them
in block order. The result is a function of the inputs and of B, never of timing; it differs from the
reference by rounding only (rel ≤ 1e-4 holds as a stored-BF16 bound, §6.1). Any selection is accepted:
negative entries and entries past the capacity count for nothing, in any order. Limits: `head_dim` ≤
256 and a multiple of 4, at most 16 heads. Measured per mixer: 28 µs in decode at 300 positions and
about 45 µs with all 2,048 selections in use; 53 ms for a 5,961-row prefill (the first kernel: 410 ms).

**KV row copies.** For a head dimension divisible by 32, `k_smqa_tc` computes both products on
the tensor cores with BF16 operands. With L2 hints enabled and both the base and row size aligned to
16 bytes, it copies the next chunk asynchronously while computing the current one. The two buffers
each hold 32 rows. A 528-byte row needs 33 copies of 16 bytes, including the scale tail.
The cache hint favors keeping rows when the launch has more than eight query rows in total,
including batched decode. Smaller launches favor eviction. Unaligned inputs use synchronous loads.
Disabling K12 hints also switches the gather to whole-line loads.

**Through a page table.** A selected position's KV row is where the slot record says: `smqa_row` turns the
chunk's positions into records as it reads them (K11 above, "As built (page tables …)"). `k_smqa` and
`k_smqa_tc` have the same line, and `k_smqa_merge` sees no row.

### K13 `head_screen`

| Entry point | Does | Grid / block | Bytes |
|---|---|---|---:|
| `head_q2_screen` | approximate logits for all 262,144 rows from the Q2 screen; per-warp running maxima | `<<<2048, 256>>>`, one 16-row tile per warp (the baseline's `screen<8,512>`) | 251,658,240 |
| `head_int4_rescore` | global best per row; candidates = rank < 16 or `score ≥ best − margin`; exact INT4-g32 logits of the candidates from their `HEAD_INT4` tiles | `<<<dim3(64, M), 256>>>` | 28,416 per candidate tile |
| `head_int4_full` | exact logits of every row from `HEAD_INT4`; with `ARGMAX`, the greedy token (through `MTP_SHORTLIST_IDS` for the draft head) | `<<<2048, 256>>>` (LM head); `<<<350, 256>>>` (draft head, 2,800 tiles) | 465,567,744 / 79,564,800 |

- Screen parameters are the baseline's: margin 10.0, candidate cap 512 `[WT:…/q2_head/q2_head.py; STUDY §3.4]`.
  Worst-case rescore traffic: 512 × 3 rows × 28,416 = 43.6 MB; the working figure used in the roofline is
  3.4 MB (40 candidate tiles per row `[ASSUMPTION]`; the counter `sparkplug_head_rescore_candidates_total` has
  the candidates of the steps that ran).
- **Eligibility** (baseline rule `[WT:…/q2_head/integration.py]`): temperature 0, or 0 < temperature ≤ 1
  with `min_p ≥ 0.005`; no logprobs, logit bias or penalties; at most 8 rows. Anything else uses
  `head_int4_full` (+213.9 MB per step `[TOOL]`).
- Candidate overflow (> 512) sets `SCREEN_OVERFLOW` in the step control block; the host re-runs the head
  of that step with `head_int4_full` and counts `sparkplug_head_screen_fallback_total{reason="overflow"}`.
- `--head-audit N` re-scores every N-th step with the full head and records whether the emitted token
  would have changed (the baseline's audit mode).
- **Per step:** 251.7 MB + rescore → **1.12–1.31 ms at 225 GB/s**; two draft-head passes 159.1 MB → 0.71 ms.
  A Q2 screen for the draft head (lever L1) saves 73 MB per step `[STUDY §1.7]`.

**As built (M1).** Only `head_int4_full`: one `k_linear_u4` launch over the 16,384 tiles, then
`k_head_post`, which raises NUMERIC_FAULT on a non-finite logit and takes the argmax on request. The
finiteness check runs on 32 blocks per 262,144 logits (a single block read the megabyte of logits one
line per warp at a time: 101 µs; now 10.7 µs); the argmax keeps one block. K14 still scans the logits
with one block (51 µs).

**As built (M2, reference backend).** The step uses three forms. `SCREEN | RESCORE` (`min_rank` 16): the
candidates of each row and their exact logits, `cand_count[r]` in the step control block, and
`SCREEN_OVERFLOW` — cleared when a screen starts, set when a row keeps more than `cap` candidates (the
list is then cut to `cap`), and kept by K14's verification, so it describes the step that just ran.
`FULL | SCREEN | RESCORE` in one launch is the audit's head: the candidates for K14 and the full logits
for the host to compare. `FULL` alone over the final hidden vectors the trunk left is the redo of a step
whose screen overflowed. The draft head is `FULL | ARGMAX` on one row through the shortlist, without a
control block, with `argmax_out = &ctl->window_ids[1 + j]`. The engine finishes a step whose screen
overflowed, and a step whose audit disagreed, from the full logits on the host; both are counted in
`sparkplug_head_screen_fallback_total` (`reason="overflow"`, `reason="audit"`).

**As built (M2, device).** `kernels/k13_screen.cu`, `spk_head_q2_screen`. All three forms run on the
GB10 (`DeviceCaps.head_screen`), and K13 computes what the reference computes: `approx` bit for bit,
the candidate ids and `ctl` byte for byte, and the candidates' logits bit for bit those of the full head
(`tests/head_screen.rs`). Four launches:

| Launch | Does | Grid |
|---|---|---|
| `k_head_screen` | `approx` of every row: the 4 FP16 values of a row and group from `q2_half` and `q2_decode`'s multiply-then-add, times the FP32 activation staged in shared memory, one `fmaf` chain per (row, activation row) in column order from −0.0 (the reference's sequential sum); the block maxima | ⌈tiles / 60⌉ × 480, two blocks per SM; the next group's codes and the next line of parameters are in flight in registers |
| `k_head_collect` | per row: best = the largest block maximum, the `min_rank`-th largest block maximum bounds the rank floor from below; appends every row with `approx ≥ min(best − margin, that bound)` | (16, rows) × 1024 |
| `k_head_order` | sorts the appended rows by (approx descending, id ascending) — a bitonic sort in shared memory for up to 4,096, otherwise a bisection for the cut and a sort of what is above it — and keeps the reference's candidates: the first `min_rank`, then all with `approx ≥ best − margin`; cut to `cap` with `SCREEN_OVERFLOW` | rows × 1024 |
| rescore | exact logits of the candidates: the L1 rescore kernels, moved to `kernels/head_rescore.cuh` and shared | as L1 |

Per call at the LM head's shape, 16 candidates, the device to itself: 1.06 ms for one row and 1.10 ms
for three, against 2.1 ms for `head_int4_full` (`time_the_head_screen`, ignored timing aid; host load 6–7).
The screen streams the 251.7 MB at about 230 GB/s. A NaN activation is a `NUMERIC_FAULT`, as is a
non-finite exact logit.

**Parameters by the line.** The step and offset of a tile's 16 rows take 64 bytes a group, so a line holds
two groups. A lane used to load its four words of them one by one. Now the eight lanes of a tile load the
line whole, 16 bytes each, and hand each other the words by shuffles (`turn_params`). Codes and parameters
then both arrive in whole lines, and the screen takes the L2 hint it had not gained from before (mode 2 of
`spk_ld_weight`). In turn with the version before, one row went from 1.13 to 1.06 ms and three from 1.19 to
1.10. `k_head_screen_rows` does the same up to 8 rows. With 16 and 24 rows the sums need the registers, and
whole lines were slower there. The block of 480 threads is the fastest of the sizes tried (three rows: 1,150 µs
with 512 threads, 1,128 with 480, 1,182 with 448, 1,140 with 416); why, I did not find out.

**Overflow is judged per row.** The engine finishes a step from the full head only if a row it *emits*
overflowed: rows `0 ..= commit_row` (`Runner::overflow_is_emitted`). A window row after the first
rejected draft emits nothing, so its candidates cannot change a token. K14 cannot overflow on candidates
either, because `cap ≤ 512 < SPK_SV_KEEP_MAX`. On the baseline's c1 prompt at K = 2 every overflow seen
was in row 2 of a window whose commit row was 1, so the rule removed every fallback there.

**As built (M2, the rows of several slots).** `k_head_screen_rows` screens up to 32 rows in one pass over
the Q2 copy, with the sums of `k_head_screen` in its order. Collect, order and rescore take rows of many
entries, and counts and flags go to each entry's own control block. The draft head's screen
(`l1_draft_screen.cu`) takes up to 16 rows, one per entry, in launches of up to eight rows.
An entry's window has up to eight rows, one `cand_count` each. At 16 rows the main head's screen is no longer
bound by the stream of codes but by its FP32 sums: 2.0 ms against 1.2–1.3 ms for one to three rows (nsys).

Its blocks are as many warps as an SM's registers hold without a spill, each on eight tiles (T = 2). The
earlier shapes for 8, 12 and 24 rows spilled. A call alone, medians of three (`time_the_screen_of_a_step`):

| Rows | Before | Now |
|---:|---|---|
| 5 … 8 | 32 warps, T = 1: 1,514 µs | 12 warps, T = 2: 1,462 µs |
| 9 … 12 | 16 warps: 1,815 µs | 12 warps: 1,721 µs |
| 13 … 16 | 12 warps: 2,196 µs | the same |
| 17 … 24 | 12 warps: 3,615 µs | 8 warps: 3,264 µs |

These were taken on a busy host (load 20–47). On a calm one (load 6–7) the shapes of the right column take
1,408, 1,441, 1,768 and 2,671 µs, and with parameters by the line 5 … 8 rows take 1,281. The shape for 25 … 32
rows is newer than these measurements: 8 warps, T = 2, 255 registers a thread and 99,328 B of shared memory.

The FP32 units are the bound, and their rate depends on what they multiply. A kernel of nothing but fused
multiply-adds with one operand in shared memory made 11.1 · 10^12 a second on zeros and 8.2 · 10^12 on
ordinary numbers, 7.4 · 10^12 with the 2-bit table lookup. Time such kernels on real activations.

**As built (how sure the drafter is).** Where `SpkHeadArgs.draft_index` is j (1 … 7) and an entry's `flags_in`
has `SPK_CTL_IN_DRAFT_CONFIDENCE`, `k_pick` also stores the probability of the draft it picks. It is
`1 ÷ Σ exp(l − l_best)` over the exact logits of the draft screen's candidates, and goes to `draft_confidence[j − 1]`
of the entry's control block; 0 if the row has no candidate or a logit that is not finite. The engine asks for it
where it picks the number of drafts itself (§1.4). The whole draft head (`--no-draft-screen`) gives none.

**As built (sampled drafts, `--draft-rule residual`).** With `SPK_HEAD_DRAW` in `ops` and a draft index, the
launcher starts `k_pick_draw` in the place of `k_pick`: the same grid, a block a row, the same arguments. An entry
whose control block has no `draft_records` or a `draft_temperature` of 0 gets exactly what `k_pick` gives it. For
the others the block weighs the candidates at the drafter's temperature (`exp64`, as K14 does), keeps those of
`min_p`, ranks them by (logit descending, id ascending), draws the draft with the variate of its position and the
stream `SPK_STREAM_DRAFT`, and writes the token, the kept ids and their single-precision weights to the entry's
record: `SpkDraft`, 4,104 bytes, seven to a generation (`SpkDraftGen`). Draft 1 writes the generation that the
step did not begin with, stamps it with the position after the commit and flips `ctl->draft_gen`: a host that
samples the step again still finds the drafts it began with. A program without the option launches `k_pick`, the
kernel it launched before; nothing in a captured graph changes for it.

### K14 `sample_verify`

**`sample_rows`** — one token per row of the window, from the candidates (screen mode) or by argmax
(full mode, temperature 0):

1. temperature 0: argmax, ties to the lower token id;
2. otherwise `p = softmax(logit / T)` over the candidates, then `min_p` (`p ≥ min_p · p_max`), `top_k`,
   `top_p` (≤ 512 candidates, bitonic sort in shared memory), renormalise, inverse-CDF draw.

The uniform variate for position `p` is Philox4x32-10 keyed by the request seed with counter `p`: the
token sampled at a position does not depend on K or on which earlier drafts were accepted.

**`verify_commit`** — with drafts `d_1 … d_K` (rows 1…K were computed assuming them) and samples
`y_0 … y_K`:

```
n_acc = number of leading r in 0..K-1 with y_r == d_{r+1}
emit  = y_0 .. y_{n_acc}                 # 1 + n_acc tokens, truncated at the first stop token
```

Sampling `y_r` from the trunk's distribution and accepting the draft iff they are equal emits exactly
the trunk's distribution: the draft is accepted with probability `p(d)`, and otherwise the emitted token
is distributed as `p` restricted to tokens other than `d`. It writes `n_emit`, the emitted ids, the
commit row `n_emit − 1` (`n_acc`, unless a stop token cut the list), the new position and the stop flags into the
step control block, and sets its `draft_confidence` to 0; the drafter kernels that follow read the commit row
from there.

| | |
|---|---|
| Grid / block | `<<<M, 512>>>` and `<<<1, 32>>>` |
| Bytes | negligible |
| Not in the graph | logprobs, logit bias, penalties, temperature > 1, `min_p < 0.005`, and sampling with temperature > 0 from full logits. These use the host sampler ([ARCHITECTURE.md](ARCHITECTURE.md) §3.5), which reads the FP32 logits in place from unified memory. |

**As built (M2, reference backend).** (1) Step 2 of `sample_rows` is `sampler::sample_candidates`: with
the candidates in order of logit and weights `w = exp((logit − logit_max) / T)`, `min_p` keeps
`w ≥ min_p`, `top_k` the first k of those, and `top_p` the shortest prefix whose share of the *kept*
weight reaches `top_p`; the draw is the inverse CDF over what is left. Every quantity after `min_p`
depends on the kept candidates alone, so a candidate list that holds every token `min_p` keeps samples
bit for bit what the full vocabulary samples. (2) A step with a drafter launches K14 twice, `SAMPLE`
then `VERIFY`, with the drafter's pass over the window in between; a host-sampled step with a drafter
launches only `VERIFY`, on the tokens the host wrote to `sampled` (without a drafter the host verifies).
(3) Verification keeps `SCREEN_OVERFLOW` as well as `NUMERIC_FAULT` in `flags_out`. The M1 device kernel kept only
the latter ([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §5); the device kernel has kept both since M2.

**As built (M2, device).** K14 draws on the device, from the candidates and from the full logits
(`DeviceCaps.in_graph_stochastic` is true on CUDA), so the last row of the table above shrinks to:
logprobs, logit bias, penalties, temperature > 1 and `min_p < 0.005`. The host sampler works on a copy of the
logits (`HostHead::read`), not in place. The first token is a decode step's,
so it is K14's like any other. Over full logits `k_pick_parts` makes the greedy pick on every SM; the draw, the
verification and the commit are the one block of `k_sample_verify`.
What makes that exact, not approximately equal to the host sampler ([M2_NOTES.md](M2_NOTES.md) §4):

- *One `exp`.* The weights are `exp64(logit/T − best/T)`: the quotient and the difference in single
  precision, then `numerics::exp64` — a fixed sequence of IEEE-754 double operations (`k = ⌊x/ln 2 + ½⌋`,
  a two-part reduction, the Taylor polynomial of degree 13 by Horner's rule, two exact scalings) that
  the host sampler, the reference K14 and `k14_sample.cu` all run, the kernel with `__dmul_rn` /
  `__dadd_rn` / `__dsub_rn` / `__fdiv_rn` / `__fsub_rn` so that nvcc fuses nothing. A library `exp`
  differs between the host and the device in the last place now and then; a sampler that compares sums
  of weights must not. `tests/sample.rs` compares 5 million weights bit for bit.
- *One kept set.* `min_p` keeps the tokens with `w ≥ min_p` (a filter, on every site). The kernel
  compacts them into shared memory with an atomic counter, in no particular order, then ranks them by
  (logit descending, id ascending): a total order, so the list is the reference's sorted one. Tokens
  with `logit/T − best/T < −8` weigh less than `e^-8 < 0.005 ≤ min_p` and are not weighed.
- *One order of summation.* One thread adds the kept weights front to back in double precision for
  `top_k`, `top_p` and the inverse-CDF draw, as `sampler::draw` does.

**As built (sampled drafts, `--draft-rule residual`).** With `SPK_SV_COUPLED` beside `SPK_SV_SAMPLE`, over
candidates, the launcher starts `k_sample_coupled` in the place of `k_sample_verify`. It ranks and truncates a row
as `k_sample_verify` does: the same steps, as functions of its own, so that `k_sample_verify` is compiled to the
instructions it had. A row behind a sampled draft is then drawn against the draft's
record: with `r` the row's kept distribution and `q` the record's weights over their sum, both in double precision
and summed front to back, the draft `d` stays if `r_d ≥ q_d` or `u_a < r_d ÷ q_d`; otherwise the token is the
inverse-CDF draw with `u_r` over `max(r − q, 0)`. `u_a` and `u_r` are the variates of the position in the streams
`SPK_STREAM_ACCEPT` and `SPK_STREAM_RESIDUAL`. A row has a sampled draft if the temperature is above 0, the record
is stamped with the step's position, the row is under `k_drafts`, the drafts up to it are the tokens of
`window_ids`, and its record lists a token; every other row is drawn as before. `tests/sample.rs` holds the
kernel against `sampled_drafts::coupled_bounded` of the reference bit for bit, and `tests/m2_l1.rs` the draw of
`k_pick_draw` against `sampled_drafts::draw_draft` over the backend's own candidates. The verification and the
commit are unchanged: a draft is accepted where the row's token equals it.

Limits, the same on the reference backend so that the shadow backend compares `sampled` and the control
block byte for byte: K14 draws at `0 < T ≤ 1` with `0.005 ≤ min_p ≤ 1` (anything else it is asked to
draw is `NUMERIC_FAULT` on the device and `invalid` on the reference); a row of which `min_p` keeps
more than `SPK_SV_KEEP_MAX = 2048` tokens (or more than `SpkSampleArgs.cap`, drawing from the logits
with `cap ≠ 0`) takes the greedy token and sets `SCREEN_OVERFLOW`, and the engine samples that step on
the host from the full logits — the path of a screen overflow, counted under the same
`reason="overflow"`. Drawing from the logits K14 clears `SCREEN_OVERFLOW` first; a screened head's
overflow stands. Since `Σp ≤ 1`, a row can keep more than 2,048 tokens only if its best token has
`p < 1 / (2048 · min_p)` — under 10% at `min_p = 0.005`.

---

## 4. The decode step as a kernel program (c1)

This section is the B = 1 fast path, the configuration of the decode gates. A batch of B ≤ 16 runs
the same launch list once (the weights are streamed once for all rows); only the per-row work —
GDP state update, KV gather, sampling — grows with B.

### 4.1 Launch counts

| Part | Launches each | Count | Total |
|---|---|---:|---:|
| GDP mixer: K02, K03 (`wqkv_gate`), K09, K03 (`o_proj`) | 4 | 32 | 128 |
| DSA mixer: K02, K03 (`qkv`), K11 `dsa_append`, K03 (`wq_b`), K11 `dsa_index_topk`, K12, K03 (`o_proj`) | 7 | 8 | 56 |
| Latent MoE: K02, K05 ×2, K03 (`latent_down`), K06 ×3, K03 (`latent_up`), K03 (`shared.w1`), K03 (`shared.w2`) | 10 | 28 | 280 |
| Dense MLP: K02, K03 ×2 | 3 | 4 | 12 |
| K01, final K02, K13 screen + rescore, K14 ×2 | 6 | 1 | 6 |
| **Trunk step, K = 0** | | | **482** |
| Draft step: K01, K02 (`norm_e`/`norm_h`), K03 (`eagle`), K02, K03 (`qkv`), K11 ×2 + K03 (`wq_b`), K12, K03 (`o_proj`), K02 (post-attention + shortcut), K05 ×2, K03 (`latent_down`), K08 ×2, K06 `w25_reduce_norm`, K03 (`latent_up`), K03 ×2 (shared), K02 (final), K13 `head_int4_full` | 22 | K | 22·K |
| **Step, K = 2** | | | **526** |

**As built (M2, reference backend).** In launcher calls the drafter's part of a step is 21 for the first
draft and 19 for each further one, and K14 is two calls instead of one: K01, K02 (`PAIR`), K03 (`eagle`),
K02, K03 (`qkv`), K11 append; K03 (`wq_b`), K11 top-k, K12, K03 (`o_proj`); K01 ×2 (the commit row, first
draft only); K02 (`PAIR`), K05, K03 (`latent_down`), K08, K03 (`latent_up`), K03 ×2 (shared), K02 (final),
K13. A step that only keeps the MTP block's KV rows runs the first six. The routed experts of the MTP
block are one K08 call; the table above counts device kernels, of which a call may launch several. On two lanes
([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §3) the pair in front of the FFN is two K02 calls, one
a lane, so there are 22 and 20.

At 2.5 µs per launch: **1.32 ms** for K = 2, 1.21 ms for K = 0 `[ESTIMATE]`. Fusion candidates (lever L4)
if the measured residual needs it: the router gate into a two-job launch with the latent projection
(−30), `dsa_append` + `wq_b` + `dsa_index_topk` into one launch (−20), `w25_reduce_norm` into the latent
up-projection's prologue (−30); target ≤ 450 launches, −0.19 ms.

**As built (M2, lever L4).** The step does not use it. The fused entry points of `l4_fused.cu` call the
launchers of a run from one C function: they save launcher calls on the host, and the device runs as many
kernels as before. A step is a captured graph, so the host makes none of those calls when it replays.
Merging the kernels themselves was not built. A measured c1 step has 569 kernels over two lanes and idles
for about 0.05 ms, because each kernel is placed while the one before it ends; a launch no longer costs
the step 2.5 µs.

### 4.2 Streamed bytes and roofline, K = 2

| Kernel family | MB per step | ms at 225 GB/s | ms at 273 GB/s | Source |
|---|---:|---:|---:|---|
| K03 `linear_decode` (trunk) | 2,086.6 | 9.27 | 7.64 | `[TOOL]` |
| K05 `router_topk` | 88.1 | 0.39 | 0.32 | `[TOOL]` |
| K06 `w25_decode` | 1,098.9 | 4.88 | 4.03 | `[TOOL]`, occupancy model of `[STUDY §2.3]` |
| K09 `gdp_decode` weights | 23.2 | 0.10 | 0.08 | `[TOOL]` |
| K11 `dsa_index` weights | 6.5 | 0.03 | 0.02 | `[TOOL]` |
| K13 Q2 screen | 251.7 | 1.12 | 0.92 | `[TOOL]` |
| Drafter, 2 steps (K03, K05, K08, K11, K13) | 352.9 | 1.57 | 1.29 | `[TOOL]` |
| **Weights** | **3,907.9** | **17.37** | **14.31** | |
| GDP state (1 read + 3 writes) | 100.7 | 0.45 | 0.37 | `[TOOL]` |
| KV gather, trunk + drafter | 30.3 | 0.13 | 0.11 | `[ESTIMATE: (8 × 3 + 3 + 1) rows × 2,048 × 528 B]` |
| Indexer scan at 5,633 tokens | 7.4 | 0.03 | 0.03 | `[ESTIMATE: 10 scans × 5,633 × 132 B]` |
| Rescore | 3.4 | 0.02 | 0.01 | `[ASSUMPTION: 40 candidate tiles per row]` |
| **Streamed bytes** | **4,049.7** | **18.00** | **14.83** | |
| Launches (526 × 2.5 µs) | — | 1.32 | 1.32 | `[ESTIMATE]` §1.3 |
| **Step** | | **19.31** | **16.15** | |

The baseline's weight bytes per step are 3,876.6 MB `[STUDY §2.3]`; sparkplug's 3,907.9 MB differ only in
the drafter (dense instead of sparse W2: +31.3 MB). What this means for tokens per second is in
[SPEC.md](SPEC.md) §4.

For K = 0 with the full head (exact decode, milestone M1): weights 2,204.4 + 400.5 + 465.6 = 3,070.5 MB
`[TOOL]`, state ≈ 65 MB, 481 launches → 13.93 + 1.20 = 15.1 ms → 66 tok/s at 225 GB/s `[ESTIMATE]`.

---

## 5. Prefill as a kernel program

One pass of up to 8,192 rows: K01, then per block K02 → K04/K10/K11/K12 → K02 → K04/K05/K07, then, for
the last row only, the head. The drafter's attention also runs over every prefill row so that the MTP
block's KV rows exist for the whole context; its FFN runs only on the last row.

| Quantity | Value | Source |
|---|---|---|
| Baseline cold prefill | 5,960 tokens in 1.811 s (3,291 tok/s); 8,139 tokens in 2.485 s (3,276 tok/s) | `[STUDY §1.4, §5 (cold prefill probes)]` |
| Gate | ≥ 3,500 tok/s on both probes: ≤ 1.703 s and ≤ 2.325 s | [SPEC.md](SPEC.md) §10 |
| Multiply-accumulates per token | dense trunk 3,384,901,632 + latent MoE at k = 8.46: 1,490,320,097 = 4,875,221,729 | `[TOOL]` |
| Average rate the gate requires | 3,500 × 4.875 × 10⁹ = 1.71 × 10¹³ MAC/s over the whole pass | `[ESTIMATE]` |
| Average rate the baseline achieves | 3,276 × 4.875 × 10⁹ = 1.60 × 10¹³ MAC/s | `[ESTIMATE]` |
| W25 chunks in the baseline | 5,960 rows → 2 chunks; 8,139 rows → 3 chunks (rule in `[WT:w25/binding.cpp]`) | derived |
| Saving from one chunk | 28 layers × 3.13 ms (measured) to 4.03 ms (fit) per removed chunk: 87.6–112.8 ms and 175.3–225.7 ms | `[ESTIMATE from STUDY §1.4]` |
| Projection if nothing else changed | 5,960 tokens: 3,459–3,510 tok/s; 8,139 tokens: 3,523–3,603 tok/s | `[ESTIMATE]` |
| Activation traffic of K02 | 137 ms per 8,192 tokens at 225 GB/s | §3, K02 |
| GDP scan | 40–230 ms per 8,192 tokens | `[ESTIMATE, weak]` §3, K10 |

The single-chunk change alone lands on the gate for the shorter probe, not safely above it. The margin
has to come from K04's register-resident dequantisation, from K10, and from the absence of a Python
scheduler; none of these is quantified by a measurement yet. The prefill gate is a **named risk**
([SPEC.md](SPEC.md) §12, R-3).

**As built (M1).** Both probes pass: 5,961 tokens in 1.692–1.698 s (3,520 tok/s) and 8,138 in 2.314–2.319 s
(3,515 tok/s), against 1.703 and 2.325 s. Where the time goes is in [M1_NOTES.md](M1_NOTES.md) §3.

**As built (M2, prefill again).** Later the same probes failed on a busy host, by 7 and 8 % at a load of 18, and in turn
with them so did the very build that had passed on a calm one ([M2_NOTES.md](M2_NOTES.md) §1). K04, K07 and K10 as they
are now (see there) leave a margin of about 20 %. What the device spends in a pass, two passes each, with an SM clock of
2,327 MHz before and 2,294 after `[MEASURED: nsys]`:

| ms a pass | 5,960 tokens, before | after | 8,139 tokens, before | after |
|---|---:|---:|---:|---:|
| K04 | 674 | 603 | 922 | 817 |
| K07, W1 and W2 | 394 | 344 | 525 | 456 |
| K10, prep and scan | 293 | 80 | 399 | 110 |
| K10, gates and norm | 46 | 44 | 58 | 56 |
| K12 | 103 | 104 | 149 | 149 |
| K02 | 105 | 104 | 138 | 137 |
| K11 | 60 | 60 | 104 | 103 |
| the experts' sum, the router | 49 | 50 | 60 | 63 |
| **First kernel to last** | **1,659** | **1,327** | **2,288** | **1,829** |

Before is 42eaa2d3e4, after #121. The rows add up to 60 to 70 ms more than the last one: in the trace a kernel starts
a little before the one ahead of it has ended.

**As built (the 4-bit artifact, and long contexts).** That table is of the 2.25-bit artifact. With the 4-bit one K08 alone
took 68 % of a pass of 8,191 rows `[MEASURED: nsys]`, because it had no kernel for prefill. With the one it has now, and
K11's scan in tiles, the time to the first token of a cold prompt is, before and after by turns, medians of 5 pairs
`[MEASURED: bench --suite prefill]`:

| Tokens | 2.25-bit, before | after | 4-bit, before | after |
|---|---:|---:|---:|---:|
| 4,096 | 927 ms | 921 ms | 2,079 ms | 991 ms |
| 6,144 | 1,377 ms | 1,357 ms | 3,115 ms | 1,458 ms |
| 8,192 | 1,845 ms | 1,807 ms | 4,209 ms | 1,930 ms |
| 32,768 | 8,330 ms | 7,672 ms | 17,766 ms | 8,148 ms |

The 2.25-bit artifact gains from the scan alone, so it gains mostly at 32K. In the first seconds after the 4-bit artifact
is loaded, prompts are slower with either build; these runs send three prompts of 8,191 tokens first.

---

## 6. Parity

Two different comparisons, never mixed.

### 6.1 Kernel parity — CUDA backend against the reference backend

Same artifact, same inputs, same dtype placement; the reference backend computes in scalar FP32 (FP64 for
long sums). Metrics per output tensor: `rel = ‖y − ref‖₂ / ‖ref‖₂`, cosine similarity, `max_abs`.
Thresholds are **gates chosen by this specification** (they are not measurements), tightened or relaxed
only with a recorded reason.

| Family | Requirement |
|---|---|
| K01 | bit-exact |
| K02 | `rel ≤ 1e-5` before the BF16 store; stored BF16 differs by at most 1 ulp |
| K03, K04 | `rel ≤ 2e-3`, cosine ≥ 0.99999 (FP16 operand conversion, tensor-core summation order). A call that K04's FP8 path takes (`--prefill-fp8`) is held to the same figures against the reference's FP8 arithmetic, **not** against the exact product, from which it is 1.6e-2 to 2.7e-2 away |
| K05 | logits `rel ≤ 1e-5`; ids and grouping identical whenever the reference's 10th/11th key gap exceeds 1e-4 |
| K06, K07, K08 | `rel ≤ 5e-3` — the tolerance the baseline itself uses between its tensor-core and m16 paths (`0.005 · ‖ref‖`, `[WT:w25/check_batch.py]`); K06 against K07 on the same inputs must also meet it |
| K09 | output `rel ≤ 1e-5`; state after 256 steps `rel ≤ 1e-4`; every pitfall of K09 has a dedicated negative test |
| K10 | state and output **bit-identical** to 8,192 repeated K09 steps on the CUDA backend |
| K11 | KV rows and indexer keys bit-exact given bit-equal inputs; selected set identical whenever the reference's threshold gap exceeds 1e-4 |
| K12 | `rel ≤ 1e-4` |
| K13 | full head `rel ≤ 2e-3`; rescored logits bit-identical to the same rows of the full head; screen: the exact argmax is among the candidates on 100% of a 10,000-row calibration set |
| K14 | bit-exact (integer logic and a counter-based generator) |

**Stored BF16 outputs (reading recorded in M1).** Where a tolerance is stated before the BF16 store
(K02, the `out` of K09/K10, `x_ln` of K11, K12), the stored values cannot be held to the same L2 figure:
two FP32 results that agree to 1e-7 may round to neighbouring BF16 numbers, 2⁻⁸ apart, and one such flip
in a 3,072-value row is a stored `rel` of 1e-5 to 1e-3. The harness (`shadow::Check::Stored`) checks what
the pre-store bound implies instead: the part of each difference that one BF16 step cannot explain stays
within the bound as an L2 norm relative to the reference; at most `max(3, 1000 · bound · n)` values
differ at all; and for K02 no value is more than one step away. No threshold in the table changed.
Measured results: [M1_NOTES.md](M1_NOTES.md) §4. The reference computes K11's indexer projection in the
lane order defined under K11, not in FP64.

### 6.2 Model parity — sparkplug exact decode against the baseline

Teacher-forced: the same token sequences are fed to both engines; next-token logits are compared at every
position. Reference logits are dumped from the vLLM baseline (`f3884eb`) by the parity harness
([ROADMAP.md](ROADMAP.md), M1); this needs a GPU slot on Spark A and has not been done.

| Metric | Provisional gate `[GATE, provisional]` |
|---|---|
| Top-1 agreement | ≥ 98.5% of positions |
| KL(baseline ‖ sparkplug), nats | median ≤ 5 × 10⁻³, 99th percentile ≤ 5 × 10⁻² |
| Cosine similarity of logits | median ≥ 0.999 |
| `max_abs` logit difference | reported, not gated (heavy-tailed) |

**Calibration rule.** The baseline disagrees with itself: its prefill and decode paths use different
kernels for the routed experts (tolerance 0.5% per layer) and for GDP. Before the gate is applied, the
harness measures the baseline's *self-noise* `N₀` — the same metrics between baseline logits obtained
through its prefill path and through its token-by-token decode path. The binding threshold for each
metric is the looser of the provisional gate and `1.5 × N₀`. The measured `N₀` and the final thresholds
are recorded in an ADR when M1 closes. Model parity is a diagnostic gate; the binding quality gate is
**quality parity** ([SPEC.md](SPEC.md) §10, G-Q1 and G-Q2).

---

## 7. Lessons carried over from the baseline

| Lesson | Evidence | Where it lands |
|---|---|---|
| Chunking a prompt re-streams 25.4 GB of expert weights per chunk | +3.13 ms per extra chunk per layer `[STUDY §1.4]` | K07: `kChunkRows = 8192`, one chunk per pass |
| Register pressure halves occupancy | m16 kernels at 128/122 registers, two waves `[STUDY §1.2]` | Rule 6; K03, K06 launch bounds |
| Shared-memory weight decode costs two barriers per step | The baseline's W25 path is 1.42× / 1.64× slower than the MXFP4 tensor-core path at M = 4,096 / 8,192 `[STUDY §1.4]` | K04 register-resident dequantisation; K07 "P2" |
| The small-M path matters at c1 | M = 1 runs at 178 GB/s effective against 226 at M = 12 `[STUDY §1.3]` | K06 small-M dispatch |
| The draft head is the largest item of a draft step | 79.6 MB of 160.8 MB `[STUDY §3.1]` | lever L1 (draft-head screen) |
| An extra INT4 copy of the head is not needed for rescoring | 478.2 MB `[STUDY §2.1]` | K13 rescoring from tiles |
| Prefix hits at 1,344-token blocks waste a 672-token recompute on average | `[STUDY §4.3]` | 64-token checkpoint grid, K10 emission |

## 8. Open kernel questions

The questions as the design left them, and what has become of each.

1. Register-file size and SM count are taken from comments and compiled caps, not from the device (rule 6
   depends on them). *Answered:* read from the device, §1.1.
2. Whether `sm_121a` offers a block-scaled FP8/FP4 tensor-core instruction worth using instead of
   FP16-operand `m16n8k16` for K03/K04. The baseline's notes record a direct `mxf4` instruction as exact on
   this device but rejected for repacked weights; unexamined for MXFP8. *Open:* the instructions exist and there is a
   prototype for MXFP4; their rate on the device is not measured ([P1_P2_P3_PREP.md](P1_P2_P3_PREP.md) §2).
3. Effective bandwidth of the K03 launch plan for matrices with few rows (the `ksplit` design). *Answered:* 85 to
   145 GB/s for the small matrices, bounded by the fixed cost of a launch ([M1_NOTES.md](M1_NOTES.md) §3).
4. K10's sequential scan rate. *Answered:* §3, K10.
5. The per-launch cost inside a CUDA Graph (2.5 µs is derived from an eager micro-benchmark of the baseline).
   *Answered:* the graph places a kernel while the one before it ends, and a c1 step idles for about 0.05 ms (§4.1).
6. Top-2,048 selection cost at 524,288 positions. *Answered:* 0.79 ms for the three rows of one stream with `k_dsa_select`, 0.31 ms
   with `k_dsa_select_step`, which steps use now `[MEASURED]` (§3, K11).

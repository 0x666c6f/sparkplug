# M2 implementation notes — on the device

Status of Milestone M2 ([ROADMAP.md](ROADMAP.md) §5: MTP K = 2, the step graph, levers L1–L4, ≥ 110 tok/s)
as implemented and measured on Spark A (DGX Spark, GB10, `sm_121a`, CUDA 13.0.88, 48 SMs, 24 MB L2,
121 GiB unified memory, the GPU dedicated to sparkplug) on 2026-12-21, on `main`. The CPU half of the
milestone is in [M2_CPU_NOTES.md](M2_CPU_NOTES.md), and the step-graph scaffold and levers L1–L4 are in
[M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md). The conventions are those of [M1_NOTES.md](M1_NOTES.md):
every number below was measured on that machine with the code of the commit that carries it, unless it
says otherwise, and every deviation names the code that carries it.

**Status: M2 is not done.** Of its exit gates, G-X1 passes (32 of 32 prompts identical) and G-D2 passes
(89.04 tok/s against 79.74). G-D1 fails: 95.09 tok/s including TTFT against 110, on the baseline's c1
prompt, where the baseline makes 92.94. G-Q1 and G-Q2 have not been run. Levers L1–L3 exist as
kernels with passing device tests and L4 as fused entry points, but the engine's step uses none of them
(§2). On the same code, M1's
gates pass: G-D0 66.07 decode tok/s, G-P1 1.615 s, G-P2 2.226 s. G-D0's bandwidth clause is still not met
for K03 (188.8 GB/s) and K06 (158.7 GB/s). Every gate figure below was measured on 390dc3a.

**Prompts.** Two prompts are used. *The bench prompt* is `bench`'s built-in 38-token prompt (the one
M1 measured). *The baseline's c1 prompt* is what the baseline's own suite sends at concurrency 1:
`prompt(0)` of `/tmp/spark-cu-exploration/stage3-v3/evidence/suite.py:132`. It is an instruction, then
90 JSON rows, then the instruction again: 12,478 bytes, and 4,961 tokens with the template. The warm
passes find 4,928 of those tokens in the prefix cache. This is the prompt of the baseline's 92.94 tok/s
`[STUDY §1.7]`, and it is the prompt G-D1 names ("the baseline's bench prompt", [SPEC.md](SPEC.md) §10).
Pass it with `bench --prompt-file`. The two prompts accept drafts at very different rates: about 1.75
tokens per step for the bench prompt against 2.16 for the c1 prompt. A tok/s figure therefore means
nothing without its prompt.

## 1. Gates

`bench --gate` on 390dc3a, artifact `nemochonk-nano.splug`, residency `device`, step graphs on
(`--precapture default`), the Q2 screen on except where the gate names the full head.

| Gate | Criterion | Measured | Verdict |
|---|---|---|---|
| G-X1 | temperature 0, full head: K = 2 and K = 0 emit identical tokens on 32 prompts × 256 tokens | 32 of 32 identical, 8,192 tokens, 1.959 tokens per step at K = 2 | **pass** |
| G-D1 | c1 ≥ 110 tok/s incl. TTFT: baseline's c1 prompt, temperature 0, K = 2, 256 tokens, seeds 42–46, mean of 5 warm passes (baseline 92.94) | 95.09 tok/s (decode 97.4, TTFT 73.3 ms, 2.16 tokens per step, no step on the host) | **fail** |
| G-D2 | the same at temperature 0.6: ≥ 79.74 tok/s | 89.04 tok/s (decode 91.0, TTFT 73.2 ms, no step on the host) | **pass** |
| G-Q1 | GSM8K-300: McNemar p ≥ 0.05 against the baseline, ≥ 285 correct | not run | owed |
| G-Q2 | `spark-real-bench`: ≥ the baseline's median of three − 2, McNemar p ≥ 0.05 | not run | owed |
| G-D0 (M1) | exact decode (K = 0) at c1 on the bench prompt ≥ 60 decode tok/s; K03, K06, K13 ≥ 200 GB/s in `bench --suite kernels` | 66.07 decode tok/s (65.2 incl. TTFT); K03 188.8, K06 158.7, K13 212.1 GB/s | **pass** on tok/s; the bandwidth clause is not met for K03 and K06 |
| G-P1 (M1) | cold prefill of 5,960 tokens: TTFT ≤ 1.703 s | 1.615 s, median of 4 (1.608–1.617 s), 3,691 tok/s | **pass** |
| G-P2 (M1) | cold prefill of 8,139 tokens: TTFT ≤ 2.325 s | 2.226 s, median of 4 (2.222–2.233 s), 3,657 tok/s | **pass** |

G-D1 and G-D2 ran as `bench --suite decode --mtp-k 2 --warm-passes 5 --prompt-file prompt0.txt`, at
`--temperature 0` and `0.6`. At temperature 0.6 the five seeds accepted 1.85–2.22 tokens per step, so
their tok/s ranged from 81.8 to 96.7. G-X1 ran as `bench --suite exactness`, which runs the full head
whatever the flags say. G-P1 and G-P2 ran as `bench --suite prefill --warm-passes 4`. They are 1.615 s
and 2.226 s, against M1's 1.692–1.698 s and 2.314–2.319 s: about 5% faster on the same protocol. This
work did not set out to change prefill, and nothing measured here says which commit since M1 made the
difference.

## 2. What exists

By the work items of [ROADMAP.md](ROADMAP.md) §5. "Device" means that the item runs on the GB10 in the
engine's step.

| # | Item | State |
|---|---|---|
| 1 | Drafter program | Device (2c31827): the MTP block runs in the step program, and its pairing is measured in §3 |
| 2 | Speculation in the engine | Device: windows of 1 + K rows, verification by equality, commit and rollback; G-X1 passes |
| 3 | Step graph | Device for B = 1: one CUDA graph per `StepShape`, captured on first use and replayed (c3bc99f), launched as a head of 16 calls and the rest (0edd8aa, §5). `--precapture none` runs eagerly. The scaffold's control memory, graph keys and graph table (`sparkplug-cuda/src/step_graph/`) pass their device tests, but the engine does not drive them |
| 3a | Verification graph per draft length | A window of 1 + L rows with L < K has its own `StepShape` and its own capture. That happens when fewer drafts are at hand, or at a request's last tokens. The capture is not a continuation of the K = 2 graph |
| 3b | Graphs per batch size | Not built. B > 1 has not run end to end on the device |
| 4 | Q2 screen in the step, with its audit | Device (f39ed4a, §8) |
| 5 | Host sampler | Host ([M2_CPU_NOTES.md](M2_CPU_NOTES.md)). K14 draws on the device at 0 < T ≤ 1 with `min_p ≥ 0.005` (9a036e7, §4). Logprobs, logit bias, penalties and T > 1 stay on the host |
| 6 | Step trace | `bench --suite kernels` (time and GB/s per family and per weight matrix, `--prompt-file`) and nsys over graph replay (§9). The binary does not report a per-launch cost inside a graph |
| 7 | L1, draft-head screen | Kernel and `tests/m2_l1.rs` pass on the device, but the step does not use them. The draft head runs in full twice a K = 2 step, 383 µs each |
| 8 | L2, sparse-W2 drafter experts | Kernel and `tests/m2_l2.rs` pass, but the step does not use them, and the artifact carries no sparse copy |
| 9 | L3, factor commit | Kernels and `tests/m2_l3.rs` pass, but the step does not use them |
| 10 | L4, launch fusion | The fused entry points exist ([M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md) §6), but the step does not use them |
| 11 | Golden corpus and prompt renderer | Built (98eb5ba) |
| 12 | Chat-completions slice | Built and tested on the reference backend (5ca337c), not measured on the device |
| 13 | Quality runs | Not run |
| 14 | Decode tuning to the gate | §3–§9. G-D2 passes, but G-D1 is at 95.09 against 110 |

## 3. The drafter's pairing, measured

A draft pass `j ≥ 1` pairs the previous pass's output with the embedding of draft `j − 1`
(`MtpPlan`, `sparkplug-models/src/hybrid.rs`). The CPU work paired the output *before* `mtp_norm`.
That was an `[ASSUMPTION]` ([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §4.3), and nothing in the study or the
weight names settles it. On the device both pairings were measured on the real model:

- **18 prompts** (2c31827): the output *after* `mtp_norm` (what the draft head read, just as the first
  pass pairs what the LM head read) was accepted more often at the second position on each of the 18
  prompts. The mean went from 32.5% to 35.3%.
- **The bench prompt**, K = 2, temperature 0, 2 warm passes of 256 tokens (re-checked on the code of
  0df676b's parent, by switching the pairing back):

| Pairing | tok/s incl. TTFT | accepted / drafted, position 1 | position 2 |
|---|---:|---:|---:|
| before `mtp_norm` | 73.2 | 216 / 456 = 47.4% | 93 / 453 = 20.5% |
| after `mtp_norm` (as built) | 76.1 | 228 / 438 = 52.1% | 99 / 435 = 22.8% |

Both pairings emit the same tokens (G-X1); only the steps differ. Read the position-1 difference with
care: it comes from the trajectory, because a draft that is accepted moves where later windows start.
The drafter's first pass reads the same inputs under both pairings.

## 4. The device sampler is exact

K14 draws on the device at `0 < T ≤ 1` (9a036e7). It draws from the screen's candidates or from the full
head's logits, and the first token too. The draw is the host sampler's bit for bit. That is not merely
close: the shadow backend compares `sampled` and the control block byte for byte. Three things make it
exact ([CUDA_KERNELS.md](CUDA_KERNELS.md) K14):

- **One `exp`.** The host, the reference K14 and `k14_sample.cu` all run `numerics::exp64`, a fixed
  sequence of IEEE-754 double operations. The kernel uses explicit `__dmul_rn` / `__dadd_rn` /
  `__dsub_rn` / `__fdiv_rn` / `__fsub_rn`, so nvcc fuses nothing. A library `exp` differs between host
  and device in the last place now and then. `tests/sample.rs` compares 5 million weights bit for bit.
- **One kept set.** `min_p` is a filter on every site. The kernel compacts the kept tokens with an
  atomic counter, then ranks them by (logit descending, id ascending), which is a total order.
- **One order of summation.** One thread adds the kept weights front to back in double precision for
  `top_k`, `top_p` and the inverse-CDF draw. Philox4x32-10 is ported for the variate.

The limits are the same on the reference: `0 < T ≤ 1` and `0.005 ≤ min_p ≤ 1`. A row that keeps more
than `SPK_SV_KEEP_MAX = 2048` tokens takes the greedy token and sets `SCREEN_OVERFLOW`, and the engine
redoes that step on the host.

Measured, bench prompt, 5 warm passes of 256 tokens, T = 0.6 (9a036e7): K = 2 went from 54.7 to
66.7 tok/s including TTFT, and K = 0 from 56.9 to 59.6. No step was sampled on the host. K14 `SAMPLE`
cost 104 µs for one row, 50 µs greedy.

**The greedy pick over full logits** (0df676b). K14's argmax over 262,144 logits ran in one block per
row. The step pays it whenever the head is full (the redo of an overflow, the audit, `--no-head-screen`)
and at the first token. Now `k_pick_parts` cuts every row into at most 64 slices of at least 4,096
logits, fills every SM, and K14 folds the slices in order. The fold is exactly the argmax of the whole
row: the same comparison, ties to the lower id, and `tests/sample.rs` checks it. K14 per K = 2 step went
from 118.8 to 13.1 µs.

## 5. Step graphs, measured

The engine keeps one CUDA graph per `StepShape` it has run, captured the first time that shape runs
(c3bc99f, [ARCHITECTURE.md](ARCHITECTURE.md) §8). A capture costs 2.2–2.5 ms per shape. The bench prompt
uses 1 shape at K = 0 and 3 at K = 2, and the device tests capture 17 graphs per recipe. With three
interleaved rounds of 2 warm passes against eager launches:

| | eager | graphs |
|---|---:|---:|
| K = 0, tok/s incl. TTFT (ITL p50) | 59.5 (16.56 ms) | 60.5 (16.29 ms) |
| K = 2, tok/s incl. TTFT (ITL p50) | 66.8 (25.70 ms) | 67.6 (25.41 ms) |

**A head of 16 calls** (0edd8aa). One graph per step meant that nothing ran on the device until the
whole step had been uploaded and the host had launched it. The trace showed the device idle for a median
274 µs at every step start. A step graph is now captured in two parts: the first 16 kernel calls, then
the rest (`HEAD_PART_CALLS`, `sparkplug-cuda/src/device.rs`). The first part starts while the second is
launched. Median idle at step start went from 274 to 28 µs, and the step from 23.70 to 23.48 ms (nsys,
baseline's c1 prompt, K = 2). After both changes, the device is idle about 0.07 ms of a warm K = 2 step
in total. Uploading graphs ahead of their first launch (`cudaGraphUpload`) was tried and gained nothing.

## 6. Decode windows: the 4-bit and the 8-bit tensor cores

A window of `1 + K` rows must give every row the bits that `k_linear_u4` gives the row alone. Otherwise
K = 2 does not emit K = 0's tokens: the FP16 window path diverged at token 41. `k_linear_u4_rows`
(2c31827) keeps `k_linear_u4`'s arithmetic operation for operation. Its integers first came from the
4-bit integer MMA, which serves one activation row per MMA. On the GB10 that tensor core is slow:
**13.7 ns per warp and MMA with every SM busy, against 1.2 ns for `mma.m16n8k32` (u8 · s8)**. A window
of three rows was bound by it, not by memory. The window kernel now takes the same integers from the
8-bit MMA (81fcfb2):

- the stored codes are spread to a byte each;
- the activations' digit pairs are biased by 8 into signed bytes, two rows per MMA;
- a column of ones gives Σ code, which takes the bias out.

`tests/linear.rs` holds a window's rows to the single-row kernel bit for bit, at every column split of
the model's shapes.

| Window of 3 rows | 4-bit MMA | 8-bit MMA |
|---|---:|---:|
| `[18432 × 3072]` | 194.0 µs (168.7 GB/s) | 157.2 µs (208.3 GB/s) |
| `[12288 × 3072]` | 132.0 µs | 114.6 µs |
| `[4096 × 3072]` | 59.8 µs | 44.0 µs |
| K03 per token at K = 2 | 8.19 ms | 7.06 ms |

Decode on the bench prompt: K = 2 went from 68.1 to 75.1 tok/s and K = 0 from 60.5 to 61.7. The same
commit has K06's line kernel request a warp's first code and scale lines before the block stages the
activations, and each later line while the one before it is consumed. One row of eight routes went from
89.7 to 78.6 µs, and K06 at K = 0 from 149.2 to 160.2 GB/s.

## 7. Expert stages: rounds of equal width, placed on an empty device

Two changes to how the expert stages occupy the device (e8a2f2a). The arithmetic of a route is
unchanged: the shadow figures are unchanged, and G-X1 passes 32 of 32.

- **Rounds.** A stage is a persistent grid that pulls (route, item) pairs, so its last round was
  whatever was left. Three rows of eight routes ran W2 as 480, 480 and 192 blocks, and 192 blocks alone
  do not fill the memory system. A block now computes the number of rounds and the width that spreads
  the items evenly over them (384, 384, 384).

| Call | before | after |
|---|---:|---:|
| 3 rows × 7 routes | 206.0 µs | 187.3 µs |
| 3 rows × 8 routes | 223.7 µs | 210.5 µs |
| 3 rows × 9 routes | 245.4 µs | 232.9 µs |
| 1 row × 10 routes | 101.9 µs | 96.6 µs |

- **Placement.** Programmatic dependent launch places a grid's blocks into the slots that the grid
  before it frees one by one. That helps every other family: without it K03 loses 0.20 ms per K = 2
  step, and K02, K05 and K11 about 0.08 ms each. It hurts the expert stages. W2 wants ten blocks on
  every SM, and placed early, a window whose items fill the grid took 297 µs instead of 262 µs. So
  `k_expert_line` and `k_expert` launch through `spk_launch_alone` (`kernels/common.cuh`), without the
  attribute. That is worth 0.16 ms of a K = 2 step for the K06 line stages and 0.10 ms for the drafter's
  K08 stages. A one-row call takes one round and keeps the attribute (31ab062): placed early it saves
  1.4 µs, which K06's profile at K = 0 sees (157.8 → 161.1 GB/s).

Decode on the bench prompt, temperature 0, three interleaved rounds: K = 2 went from 74.96 to
76.17 tok/s (ITL p50 22.83 → 22.47 ms). K = 0 stayed at 61.58 → 61.57. The mean over the G-X1 prompts at
K = 2 went from 85.3 to 86.4.

## 8. The LM head's Q2 screen on the device

The CUDA backend ran the full INT4 head (465.6 MB) at every step: 2.06 ms of a K = 2 step. K13 now runs
SPEC item 20's screen on the GB10 (f39ed4a, `kernels/k13_screen.cu`). It has four launches,
described in [CUDA_KERNELS.md](CUDA_KERNELS.md) K13 "As built (M2, device)":

1. it computes an approximate logit for every row from the 251.7 MB Q2 copy;
2. it keeps the rows within margin 10 of the best, and those above the 16th block maximum;
3. it sorts them and cuts them to cap 512;
4. it computes the exact INT4 logits of those candidates.

The device computes what the reference computes. `approx` matches bit for bit. The candidate ids and
`ctl` match byte for byte. The candidates' logits are bit for bit those of the device's full head
(`tests/head_screen.rs`).

| Per call, LM head shape | full head | Q2 screen |
|---|---:|---:|
| 1 row (timing aid) | 2.16 ms | 1.21 ms |
| 3 rows (timing aid) | 2.19 ms | 1.25 ms |
| 1 row, `bench --suite kernels`, K = 0, bench prompt | 2,246.8 µs (207.2 GB/s) | 1,186.1 µs (212.2 GB/s) |
| 3 rows, `bench --suite kernels`, K = 2, c1 prompt | — | 1,279.0 µs (196.8 GB/s) |

**Decode, measured.**

- **K = 0, bench prompt** (390dc3a), two interleaved rounds of 3 warm passes, against
  `--no-head-screen`: 61.78 → 65.17 tok/s incl. TTFT, decode 62.58 → 66.07, ITL p50 15.95 → 15.08 ms.
- **K = 2, c1 prompt**, 3 warm passes (f39ed4a): 90.9 → 94.5 tok/s incl. TTFT, decode 93.0 → 96.8,
  ITL p50 23.22 → 22.31 ms.

**Overflow is judged per row.** A row whose candidates exceed `cap` sets `SCREEN_OVERFLOW`, and the
engine then redid the whole step from the full head. On the c1 prompt at K = 2 that happened 3
times a pass (92.4 tok/s). Every one of those overflows was in window row 2 of a step whose commit row was
1. That row emits nothing, so its candidates cannot change a token. `Runner::overflow_is_emitted`
(`engine/step.rs`) redoes a screened step only if a row in `0 ..= commit_row` overflowed. K14 drawing from
candidates cannot overflow its own working set, because `cap ≤ 512 < SPK_SV_KEEP_MAX = 2048`. Test Q-4b
(`sparkplug-models/tests/screen.rs`) holds the rule on the reference backend, with forced overflows:

- an overflow in a row that is not emitted does not redo the step;
- an overflow in an emitted row does redo it;
- in both cases the tokens are the full head's.

Forced to always redo, the test fails (38 fallbacks).

**How many candidates.** At K = 0 on the c1 prompt, the rows within the margin numbered median 8, p90 63
and max 186 per step. None of the 255 steps went over 512.

**The audit.** `--head-audit N` (`SPARKPLUG_HEAD_AUDIT`) runs the full head next to the screen every N
steps and compares the tokens. Run at every step on the c1 prompt and on the bench prompt, it found no
disagreement. `bench --suite parity` compares K13's `approx`, `cand_ids`, `cand_logits` and `ctl`
against the reference backend, and passes (0 failed).

**The reference's Q2 decode** (2307595). Parity runs the reference K13, which decodes the Q2 table at
every launch: 3.2 GB of f32 is more than `Mem::memo` keeps. The decode evaluated
`fp16(code · step + offset)` code by code through the software FP16 routines, at 45 ns a code, which is
about 36 s per screened launch. A row of a 64-column group takes only four values, so they are now
computed once per (row, group) and the codes look them up: 3.1 ns a code, and the same bits. The test
`q2_decode_is_the_expression_of_each_code` covers every FP16 pattern of step and offset. A parity run
with the device screen (6 tokens, K = 2) takes 106.7 s.

## 9. Measured performance

**Where a K = 2 step goes.** nsys over graph replay on the c1 prompt, K = 2, temperature 0, one cold and
one warm pass, 233 steps (f39ed4a). Each kernel is charged the time from the previous kernel's end to its
own end, so overlap under programmatic dependent launch is charged once. 22.88 ms a step; the gate run
measured an ITL p50 of 22.2 ms.

| Kernel | Launches / step | µs / launch | ms / step |
|---|---:|---:|---:|
| `k_linear_u4_rows` (K03, windows of 3 rows) | 124.5 | 64.7 | 8.06 |
| `k_expert_line` (K06, W1 and W2) | 56.0 | 95.8 | 5.37 |
| `k_linear_decode` (K03, MXFP8, one row and windows) | 93.9 | 25.8 | 2.42 |
| `k_head_screen` (K13) | 1.0 | 1,236.7 | 1.24 |
| `k_linear_u4` (the draft head twice, and the drafter's one-row INT4 linears) | 8.4 | 113.7 | 0.96 |
| `k_resid_norm` | 80.9 | 8.5 | 0.69 |
| `k_router_select` | 30.0 | 20.5 | 0.62 |
| `k_expert` (K08, the drafter's MXFP4 experts) | 3.9 | 144.8 | 0.57 |
| `k_gdp_scan` | 32.0 | 15.0 | 0.48 |
| `k_router_gate` | 30.0 | 14.0 | 0.42 |
| `k_embed_gather` (includes the idle start of each step) | 5.0 | 80.0 | 0.40 |
| DSA and SMQA (`k_dsa_*`, `k_smqa_*`) | 60.0 | — | 1.23 |
| `k_expert_reduce` | 30.0 | 7.2 | 0.22 |
| the rest (`k_gdp_prep`, K13's collect, order, post and rescore, K14) | 39.0 | — | 0.23 |

**The kernel profile at HEAD** (390dc3a), `bench --suite kernels`. It syncs after every launch, so every
launch pays its fixed cost. G-D0's bandwidth clause is measured this way.

| Family | K = 0, bench prompt: ms / token | GB/s | K = 2, c1 prompt: ms / token | GB/s |
|---|---:|---:|---:|---:|
| K03 linears | 11.05 | 188.8 | 5.69 | 179.2 |
| K06 routed experts (W25Q2) | 2.57 | 158.7 | 2.60 | 169.4 |
| K08 the drafter's experts (MXFP4) | — | — | 0.27 | 111.7 |
| K13 heads | 1.20 | 212.1 | 0.94 | 200.8 |
| all decode kernels | 17.45 | | 11.38 (24.60 ms / step) | |

In K03 at K = 0, the large matrices meet 200 GB/s: `[18432 × 3072]` reaches 213.8 GB/s and
`[4608 × 3072]` 202.6 GB/s. The small ones keep the family below it: `[3072 × 768]` 133.0,
`[768 × 3072]` 115.3, `[512 × 3072]` 83.6 GB/s. These are calls of 1.6–2.4 MB, where the fixed cost of a
launch dominates. K06 at K = 0 is 91.7 µs a layer for 14.54 MB. At 200 GB/s it would take 72.7 µs.

**K06's shared routes** (390dc3a). A W1 item of a window takes up to three routes of one expert
(`kLineShare`), so that rows of a K = 2 window that chose the same expert stream and decode its lines
once. Each route keeps its own activations, MMAs and sums, in the order the route has alone, so every row
is bit for bit the row alone (`tests/experts.rs`, windows of 2–4 rows). The timing aid shows a gain only
when routes are shared:

| 3 rows × 8 routes, distinct experts | 20 | 18 | 14 | 8 |
|---|---:|---:|---:|---:|
| one route an item | 196.7 µs | 183.1 µs | 173.6 µs | 145.3 µs |
| up to three | 188.2 µs | 176.8 µs | 165.9 µs | 133.1 µs |

With 24 distinct experts, both take 216 µs. Decode, measured:

- **K = 2, c1 prompt**, one binary with the old path switched in: 94.66 → 94.87 tok/s.
- **K = 0, bench prompt**, three interleaved rounds against the build before the commit: 65.41 →
  65.18 tok/s, ITL p50 15.03 → 15.08 ms.

A single-row call does not share. It runs the one-route kernel, at the same grid as before
(576 W1 blocks, 480 W2), but with two code lines in flight. Taking only one line in flight for single
rows, or reading the routes once into registers, gained nothing measurable. The 0.05 ms of the K = 0
step is not explained.

**What G-D1 needs.** The gate run took 255 tokens after the first in 118 steps (2.16 tokens a step), with
a TTFT of 73.3 ms. 110 tok/s including TTFT means 2.327 s for 256 tokens, so 2.254 s for the 118 steps:
19.10 ms a step, against 22.19 ms measured. That is 3.1 ms a step (14%) still to remove. A K = 2 step
streams about 3.63 GB of weights (1,680 MB a token in the profile, 255 tokens in 118 steps). A 19.1 ms
step therefore means about 190 GB/s averaged over the whole step, counting the kernels that stream no
weights. The measured step averages 164 GB/s, and the profile's families run at 112–201 GB/s.

## 10. What is owed, in order

1. **G-D1: 3.1 ms a K = 2 step.** In order of expected gain per unit of work `[ESTIMATE]`:
   - wire L1, the draft-head screen (2 × 383 µs today; SPEC §4.5 estimates −0.32 ms);
   - move K08, the drafter's MXFP4 experts, to a line kernel like K06's (299 µs a pass at 111.7 GB/s;
     about −0.2 ms at K06's bandwidth);
   - give a window of rows the cooperative route select that one row has. `k_router_select` takes
     20.5 µs a launch for three rows against 12.6 µs for one, 0.62 ms a step (about −0.2 ms);
   - wire L2, L3 and L4 (SPEC §4.5: −0.13, −0.19, −0.19 ms);
   - fill the device in K03's small MXFP8 linears: `[512 × 3072]` and `[768 × 3072]` run 8 and 12
     blocks (about −0.1 ms).

   Together that is about 1.3 ms, which would give about 101 tok/s. The remainder must come from
   bandwidth. Under graph replay (f39ed4a), `k_linear_u4_rows` and `k_expert_line` take 13.4 ms of the
   step. They stream about 1.72 GB at 214 GB/s and 0.95 GB at 177 GB/s. At 225 GB/s they would take
   about 1.5 ms less, 1.1 ms of it in K06. If G-D1 still fails after that, the roadmap's decision applies
   (ROADMAP.md §5): L6 or L7, through G-Q1 and G-Q2.
2. **G-D0's bandwidth clause.** K06 is at 158.7 GB/s and K03 at 188.8 GB/s (its small matrices), against
   200. The clause is measured with a sync after every launch, so it charges each launch's fixed cost.
   Under graph replay most of that cost goes away: the K = 0 step is 15.08 ms there (ITL p50), against the
   profile's 17.45 ms. Meeting the clause, or deciding to measure it differently, is owed. That needs a
   decision recorded as an ADR.
3. **G-Q1 and G-Q2**, the quality runs through the server at `--concurrency 1`, K = 2.
4. **Item 3b**: graphs per batch size, and B > 1 end to end on the device.
5. **Q-8**: which acceptance rate judges G-D1. The c1 prompt commits 2.16 tokens a step, and the bench
   prompt about 1.75.

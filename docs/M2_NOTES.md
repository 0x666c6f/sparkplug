# M2 implementation notes — on the device

Status of Milestone M2 ([ROADMAP.md](ROADMAP.md) §5: MTP K = 2, the step graph, levers L1–L4, ≥ 110 tok/s)
as implemented and measured on Spark A (DGX Spark, GB10, `sm_121a`, CUDA 13.0.88, 48 SMs, 24 MB L2,
121 GiB unified memory, the GPU dedicated to sparkplug) on 2026-12-21 and 2026-12-22, on `main`. The CPU
half of the milestone is in [M2_CPU_NOTES.md](M2_CPU_NOTES.md), and the step-graph scaffold and levers L1–L4
are in [M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md). The conventions are those of
[M1_NOTES.md](M1_NOTES.md): every number below was measured on that machine with the code of the commit that
carries it, unless it says otherwise, and every deviation names the code that carries it.

**Status: M2's speed gates pass; G-Q2 is owed.** On 6562d82, at a host load of 1–3:

| Gate | Result |
|---|---|
| G-X1 | passes: 32 of 32 prompts identical |
| G-D1 | passes: 118.2 tok/s including TTFT against 110 (decode 118.6), on the baseline's c1 prompt, where the baseline makes 92.94. A busy host slows it: e9a437f made 112.8 at a load of 4–6 and 105.6 on a fully busy host (§1) |
| G-D2 | passes: 112.9 tok/s against 79.74 |
| G-Q1 | passed on 0c41466: 290 of 300 against the baseline's 289, exact McNemar p = 1.0 (through the server); not repeated since |
| G-Q2 | not run: it needs the baseline's three `spark-real-bench` runs, which do not exist |
| Needle at 32K (SPEC's G-A2, an M3 gate) | passes 3 of 3 |

The step runs levers L1 and L3. Its routed experts run on a second stream beside the mixer
([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §3). L2 and L4 are not in it, for the reasons in §9
("What is left").

M1's gates on the same code: G-D0 passes on tok/s, with 72.4 decode tok/s, but its bandwidth clause is still
not met. G-P1 passes at 1.624 s and G-P2 at 2.235 s, the latter by 4%, which a busy host loses (§1). Since #121
they take 1.35 and 1.84 s, a fifth less than the gates allow (§1, at the end).

Through the server, up to eight decoding slots (sixteen since c533a09) advance in one step program on the
device. On distinct prompts
prod-bench measured, including TTFT, 117.54 tok/s at c1, 250.07 at c4 and 345.65 at c8. On its bench prompt, the
same text in every stream, it was 113.06, 318.71 and 505.06: equal streams choose the same experts, and the
device reads each of them once (§10).

Against eb5799b, in turn on the same calm host, the work of §12–§14 gained 0.8% at c1, 4–5% at c4 and 9–11% at c8 and
c16 on distinct prompts (§14, at the end).

**Prompts.** Two prompts are used. *The bench prompt* is `bench`'s built-in 38-token prompt (the one
M1 measured). *The baseline's c1 prompt* is what the baseline's own suite sends at concurrency 1:
`prompt(0)` of `<baseline-run>/evidence/suite.py:132`. It is an instruction, then
90 JSON rows, then the instruction again: 12,478 bytes, and 4,961 tokens with the template. The warm
passes find 4,960 of those tokens in the prefix cache (4,928 before c4dafdd, §9). This is the prompt of the
baseline's 92.94 tok/s `[STUDY §1.7]`, and it is the prompt G-D1 names ("the baseline's bench prompt", [SPEC.md](SPEC.md) §10).
Pass it with `bench --prompt-file`. The two prompts accept drafts at very different rates: about 1.75
tokens per step for the bench prompt against 2.12 for the c1 prompt (2.16 before the first token was a
step of its own, §9). A tok/s figure therefore means nothing without its prompt. prod-bench (§10) sends a third: *its*
bench prompt, suite prompt 2 of the baseline study's generator, 5,633 prompt tokens, which commits 2.05 tokens a chunk
at c1.

## 1. Gates

`bench --gate` with the release build of 6562d82, artifact `nemochonk-nano.splug`, residency `device`,
step graphs on (`--precapture default`), dual stream on (the default). The Q2 screen and L1 are on,
except where the gate names the full head. The other workers held their builds back during these runs; the
host's load is the one-minute average before and after each run.

| Gate | Criterion | Measured | Load | Verdict |
|---|---|---|---|---|
| G-X1 | temperature 0, full head: K = 2 and K = 0 emit identical tokens on 32 prompts × 256 tokens | 32 of 32 identical, 8,192 tokens, 1.927 tokens per step at K = 2 | 2.2 → 1.4 | **pass** |
| G-D1 | c1 ≥ 110 tok/s incl. TTFT: baseline's c1 prompt, temperature 0, K = 2, 256 tokens, seeds 42–46, mean of 5 warm passes (baseline 92.94) | 118.2 tok/s (118.0–118.3; decode 118.6, TTFT 16.6 ms, 2.12 tokens per step, no step on the host) | 2.9 → 2.9 | **pass** |
| G-D2 | the same at temperature 0.6: ≥ 79.74 tok/s | 112.9 tok/s (decode 113.3, TTFT 16.5 ms, no step on the host) | 2.9 → 2.7 | **pass** |
| G-Q1 | GSM8K-300: McNemar p ≥ 0.05 against the baseline, ≥ 285 correct | on 0c41466, through `sparkplug serve` (§10): 290 of 300 (96.67%), p = 1.0000 against the baseline's 289 (lost 3, gained 4). Not repeated since | — | **pass** |
| G-Q2 | `spark-real-bench`: ≥ the baseline's median of three − 2, McNemar p ≥ 0.05 | not run: the baseline's three runs do not exist (ROADMAP.md §8) | — | owed |
| G-D0 (M1) | exact decode (K = 0) at c1 on the bench prompt ≥ 60 decode tok/s; K03, K06, K13 ≥ 200 GB/s in `bench --suite kernels` | 72.4 decode tok/s (72.4 incl. TTFT); K03 187.7, K06 165.8, K13 221.6 GB/s | 2.7 → 2.6; the profile 1.7 → 1.6 | **pass** on tok/s; the bandwidth clause is not met: only K13 reaches 200 |
| G-P1 (M1) | cold prefill of 5,960 tokens: TTFT ≤ 1.703 s | 1.624 s, median of 4 (1.618–1.630 s) | 2.4 → 2.2 | **pass** |
| G-P2 (M1) | cold prefill of 8,139 tokens: TTFT ≤ 2.325 s | 2.235 s, median of 4 (2.226–2.240 s) | 2.4 → 2.2 | **pass**, by 4% |

**How the gates ran.**

- G-D1 and G-D2 ran as `bench --suite decode --mtp-k 2 --warm-passes 5 --prompt-file prompt0.txt`,
  at `--temperature 0` and `0.6`. At temperature 0.6 the five seeds accepted 1.96–2.14 tokens per step,
  so their tok/s ranged from 109.5 to 119.5.
- G-X1 ran as `bench --suite exactness`, which runs the full head whatever the flags say.
- G-P1 and G-P2 ran as `bench --suite prefill --warm-passes 4`.

**The host's load.** The CPU and the GPU share one memory, so other work on the host slows a run. The verdicts
above hold for the loads beside them, and not for a fully busy host. Figures of different loads do not show what a
change to the code gave: e9a437f made 112.8 tok/s in G-D1 at a load of 4–6, and in turn on one calm host its device
code makes 117.1 and that of 6562d82 118.0 (§14). On earlier commits:

- **At a load of 20–22** (as many runnable tasks as cores) the device code of e9a437f, built from 1582b84, **failed**
  G-D1 with 105.6 tok/s, G-P1 with 1.792 s and G-P2 with 2.440 s. G-D0 passed with 64.8 decode tok/s.
- That is the host and not the code. Under such a load (17–24) the build ran in turn with 537703c, the commit
  this work started from. On G-D1's protocol the medians of nine warm passes were 111.9 against 102.1 tok/s. Cold
  prefill took 1.841 and 1.875 s against 1.908 and 1.923 s for G-P1, and 2.524 and 2.649 s against 2.553 and
  2.624 s for G-P2.
- 12cb969 passed G-D1 (110.6 tok/s at load 6.5 → 7.8), G-D2 (109.3 at load 4.9) and G-D0 (70.9 decode tok/s
  at load 4.2). While compile jobs ran, at load 3.6 → 6.2, it **failed** G-P1 with 1.714 s and G-P2 with
  2.445 s. In turn with it, 537703c needed 1.761 and 1.779 s for G-P1 and 2.307 and 2.463 s for G-P2, against
  1.684 and 1.896 s and 2.320 and 2.592 s.
- On a quiet host (load 1.2–1.5) the prefill of 2762403 took 1.640–1.653 s and 2.261–2.284 s.

The commits from 2762403 to e9a437f do not change what a cold prefill does, apart from its end: since c4dafdd the
prompt's last token is the first decode step (§9). G-P2's margin, 4% on a calm host, does not survive a busy one.

**Cold prefill since #121.** K04, K07 and K10 do less work for a row ([CUDA_KERNELS.md](CUDA_KERNELS.md), at these
kernels and in §5), with the bits they had. `bench --suite prefill`, a process a run, the builds in turn, median and range:

| Load | Build | Passes | SM clock, MHz | 5,960 tokens, gate 1.703 s | 8,139 tokens, gate 2.325 s |
|---|---|---:|---|---|---|
| 2.4–5.7 | 6562d82 | 8 | 2,294, 2,366 | 1.692 s (1.647–1.734) | 2.292 s (2.253–2.353) |
| | 77b4f0eba0 | 4 | 2,366 | 1.662 s (1.653–1.673) | 2.271 s (2.263–2.277) |
| | 42eaa2d3e4 | 4 | 2,359 | 1.673 s (1.671–1.679) | 2.269 s (2.261–2.278) |
| | **#121** | 8 | 2,314, 2,340 | **1.346 s (1.315–1.422)** | **1.839 s (1.816–1.897)** |
| 4.4–11.7 | 77b4f0eba0 | 14 | 2,275–2,372 | 1.681 s (1.657–1.718) | 2.303 s (2.262–2.416) |
| | 42eaa2d3e4 | 11 | 2,099–2,346 | 1.688 s (1.660–1.699) | 2.312 s (2.279–2.667) |
| | **#121** | 14 | 2,314–2,333 | **1.347 s (1.324–1.558)** | **1.840 s (1.827–1.858)** |

- **The code had not become slower.** 6562d82, which passed with 1.624 and 2.235 s, takes as long as `main` does now
  when the two run in turn. Prompts of 12 to 4,096 tokens take 9 to 20 % less time than before as well.
- **The time follows the GPU's clock.** Over 25 runs of four builds with the older kernels (the three of the table and
  48252ffb38), at loads of 2 to 60, a pass of 8,139 tokens took 5.2 to 5.6 billion SM cycles, while the clock was at
  1,970 to 2,370 MHz and the time at 2.27 to 2.66 s. Those kernels need 2,310 MHz to pass the gates, today's 1,840.
- **The clock follows the CPU.** Over 41 runs (all builds, sampled every 25 ms) it falls by about 21 MHz for each CPU core
  in use, from 2,426 MHz for none: a correlation of −0.95. The chip's temperature, 62 to 83 °C, tells next to nothing
  (−0.03). With all 20 cores at work that leaves some 2,010 MHz, and a pass takes about 16% longer than beside four of
  them; the kernels before these had 4 to 5% to spare. The load average says less than the cores in use: it still counts
  what ran a minute ago.
- **Why it does is a conclusion.** A prefill draws 80 to 90 W on a calm host and 50 to 68 W beside a busy CPU, a decode
  step 64 W at 2,480 MHz. That fits one budget for the whole chip, of which NVIDIA gives only the sum
  ([140 W](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)). The driver names no reason for the lower clock.

**Kernel parity on the same code** (`bench --suite parity --residency registered --mtp-k 2 --max-tokens 6`).
Every launch of a K = 2 generation ran on the device and on the reference backend over the same memory:
5,542 comparisons over all fourteen families, K09's factor records and K13's screen among them, and none
failed. The run took 134 s.

## 2. What exists

By the work items of [ROADMAP.md](ROADMAP.md) §5. "Device" means that the item runs on the GB10 in the
engine's step.

| # | Item | State |
|---|---|---|
| 1 | Drafter program | Device (408e7b2): the MTP block runs in the step program, and its pairing is measured in §3 |
| 2 | Speculation in the engine | Device: windows of 1 + K rows, verification by equality, commit and rollback; G-X1 passes |
| 3 | Step graph | Device: one CUDA graph per `StepShape`, captured on first use and replayed (9f6d1cd), launched as a head of 16 calls and the rest (cdba11b, §5). `--precapture none` runs eagerly. A step's MoE blocks and its drafts fork a second stream (dbc4368, 5150fc1, §9); a capture is not cut inside a fork. The scaffold's control memory, graph keys and graph table (`sparkplug-cuda/src/step_graph/`) pass their device tests, but the engine does not drive them |
| 3a | Verification graph per draft length | A window of 1 + L rows with L < K has its own `StepShape` and its own capture. That happens when fewer drafts are at hand, or at a request's last tokens. The capture is not a continuation of the K = 2 graph |
| 3b | Graphs per batch size | Device (3682102 … d97241c, §10): a step program advances up to eight decoding slots (sixteen since c533a09), and every batch size is a shape with its own graph. Programs of up to three slots make K drafts a slot, larger ones one ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)); since 5d4feb6 that is `--k-policy fixed` (§10) |
| 4 | Q2 screen in the step, with its audit | Device (0c38706, §8) |
| 5 | Host sampler | Host ([M2_CPU_NOTES.md](M2_CPU_NOTES.md)). K14 draws on the device at 0 < T ≤ 1 with `min_p ≥ 0.005` (5b86c77, §4). Logprobs, logit bias, penalties and T > 1 stay on the host |
| 6 | Step trace | `bench --suite kernels` (time and GB/s per family and per weight matrix, `--prompt-file`) and nsys over graph replay (§9). The binary does not report a per-launch cost inside a graph |
| 7 | L1, draft-head screen | Device (02f3a8b, §9): the draft head reads through the LM head's Q2 copy gathered at its rows; `--no-draft-screen` turns it off |
| 8 | L2, sparse-W2 drafter experts | Kernel and `tests/m2_l2.rs` pass, but the step does not use them: the artifact carries no sparse copy, and the engine makes none at load |
| 9 | L3, factor commit | Device (411c82a, §9): a flag of K09 that every step program sets. The lever's own entry points are gone |
| 10 | L4, launch fusion | Not in the step. The fused entry points ([M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md) §6) save launcher calls, which a replayed graph does not make; merged kernels were not built (§9, "What is left") |
| 11 | Golden corpus and prompt renderer | Built (9d58300) |
| 12 | Chat-completions slice | Built (c698217); measured on the device through prod-bench: GSM8K, the Needle and the c1/c4/c8 decode sweep (§10) |
| 13 | Quality runs | G-Q1 passes, and so does the Needle at 32K (§10); G-Q2 is owed |
| 14 | Decode tuning to the gate | Done: §3–§9. G-D1 passes with 112.8 tok/s against 110, and G-D2 with 107.9 against 79.74, on e9a437f; §1 has the later 6562d82 |

## 3. The drafter's pairing, measured

A draft pass `j ≥ 1` pairs the previous pass's output with the embedding of draft `j − 1`
(`MtpPlan`, `sparkplug-models/src/hybrid.rs`). The CPU work paired the output *before* `mtp_norm`.
That was an `[ASSUMPTION]` ([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §4, item 3), and nothing in the study or the
weight names settles it. On the device both pairings were measured on the real model:

- **18 prompts** (408e7b2): the output *after* `mtp_norm` (what the draft head read, just as the first
  pass pairs what the LM head read) was accepted more often at the second position on each of the 18
  prompts. The mean went from 32.5% to 35.3%.
- **The bench prompt**, K = 2, temperature 0, 2 warm passes of 256 tokens (re-checked on the code of
  71ae823's parent, by switching the pairing back):

| Pairing | tok/s incl. TTFT | accepted / drafted, position 1 | position 2 |
|---|---:|---:|---:|
| before `mtp_norm` | 73.2 | 216 / 456 = 47.4% | 93 / 453 = 20.5% |
| after `mtp_norm` (as built) | 76.1 | 228 / 438 = 52.1% | 99 / 435 = 22.8% |

Both pairings emit the same tokens (G-X1); only the steps differ. Read the position-1 difference with
care: it comes from the trajectory, because a draft that is accepted moves where later windows start.
The drafter's first pass reads the same inputs under both pairings.

## 4. The device sampler is exact

K14 draws on the device at `0 < T ≤ 1` (5b86c77). It draws from the screen's candidates or from the full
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

Measured, bench prompt, 5 warm passes of 256 tokens, T = 0.6 (5b86c77): K = 2 went from 54.7 to
66.7 tok/s including TTFT, and K = 0 from 56.9 to 59.6. No step was sampled on the host. K14 `SAMPLE`
cost 104 µs for one row, 50 µs greedy.

**The greedy pick over full logits** (71ae823). K14's argmax over 262,144 logits ran in one block per
row. The step pays it whenever the head is full (the redo of an overflow, the audit, `--no-head-screen`)
and at the first token. Now `k_pick_parts` cuts every row into at most 64 slices of at least 4,096
logits, fills every SM, and K14 folds the slices in order. The fold is exactly the argmax of the whole
row: the same comparison, ties to the lower id, and `tests/sample.rs` checks it. K14 per K = 2 step went
from 118.8 to 13.1 µs.

## 5. Step graphs, measured

The engine keeps one CUDA graph per `StepShape` it has run, captured the first time that shape runs
(9f6d1cd, [ARCHITECTURE.md](ARCHITECTURE.md) §9.3). A capture costs 2.2–2.5 ms per shape. The bench prompt
uses 1 shape at K = 0 and 3 at K = 2, and the device tests capture 17 graphs per recipe. With three
interleaved rounds of 2 warm passes against eager launches:

| | eager | graphs |
|---|---:|---:|
| K = 0, tok/s incl. TTFT (ITL p50) | 59.5 (16.56 ms) | 60.5 (16.29 ms) |
| K = 2, tok/s incl. TTFT (ITL p50) | 66.8 (25.70 ms) | 67.6 (25.41 ms) |

**A head of 16 calls** (cdba11b). One graph per step meant that nothing ran on the device until the
whole step had been uploaded and the host had launched it. The trace showed the device idle for a median
274 µs at every step start. A step graph is now captured in two parts: the first 16 kernel calls, then
the rest (`HEAD_PART_CALLS`, `sparkplug-cuda/src/device.rs`). The first part starts while the second is
launched. Median idle at step start went from 274 to 28 µs, and the step from 23.70 to 23.48 ms (nsys,
baseline's c1 prompt, K = 2). After both changes, the device is idle about 0.07 ms of a warm K = 2 step
in total. Uploading graphs ahead of their first launch (`cudaGraphUpload`) was tried and gained nothing.

## 6. Decode windows: the 4-bit and the 8-bit tensor cores

A window of `1 + K` rows must give every row the bits that `k_linear_u4` gives the row alone. Otherwise
K = 2 does not emit K = 0's tokens: the FP16 window path diverged at token 41. `k_linear_u4_rows`
(408e7b2) keeps `k_linear_u4`'s arithmetic operation for operation. Its integers first came from the
4-bit integer MMA, which serves one activation row per MMA. On the GB10 that tensor core is slow:
**13.7 ns per warp and MMA with every SM busy, against 1.2 ns for `mma.m16n8k32` (u8 · s8)**. A window
of three rows was bound by it, not by memory. The window kernel now takes the same integers from the
8-bit MMA (7f745fc):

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

Two changes to how the expert stages occupy the device (aff17de). The arithmetic of a route is
unchanged: the shadow figures are unchanged, and G-X1 passes 32 of 32. Since 2c9914d the blocks of a line
stage take their items from a queue instead of rounds (§9); the stage's width is still the one chosen here.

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
  K08 stages. A one-row call takes one round and keeps the attribute (4ee3d53): placed early it saves
  1.4 µs, which K06's profile at K = 0 sees (157.8 → 161.1 GB/s).

Decode on the bench prompt, temperature 0, three interleaved rounds: K = 2 went from 74.96 to
76.17 tok/s (ITL p50 22.83 → 22.47 ms). K = 0 stayed at 61.58 → 61.57. The mean over the G-X1 prompts at
K = 2 went from 85.3 to 86.4.

## 8. The LM head's Q2 screen on the device

The CUDA backend ran the full INT4 head (465.6 MB) at every step: 2.06 ms of a K = 2 step. K13 now runs
SPEC item 20's screen on the GB10 (0c38706, `kernels/k13_screen.cu`). It has four launches,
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

- **K = 0, bench prompt** (4e4c3c1), two interleaved rounds of 3 warm passes, against
  `--no-head-screen`: 61.78 → 65.17 tok/s incl. TTFT, decode 62.58 → 66.07, ITL p50 15.95 → 15.08 ms.
- **K = 2, c1 prompt**, 3 warm passes (0c38706): 90.9 → 94.5 tok/s incl. TTFT, decode 93.0 → 96.8,
  ITL p50 23.22 → 22.31 ms.

**Overflow is judged per row.** A row whose candidates exceed `cap` sets `SCREEN_OVERFLOW`, and the
engine then redid the whole step from the full head. On the c1 prompt at K = 2 that happened 3
times a pass (92.4 tok/s). Every one of those overflows was in window row 2 of a step whose commit row was
1. That row emits nothing, so its candidates cannot change a token. `Runner::overflow_is_emitted`
(`engine/step.rs`) redoes a screened step only if a row in `0 ..= commit_row` overflowed. A row that
keeps exactly `cap` candidates counts as one that did, whatever the flag says. The flag is one bit for
all rows of a slot, and some of these are there only because another slot of the program has more
drafts: they do not decide which head serves this one (test Q-4c). K14 drawing from candidates cannot
overflow its own working set, because `cap ≤ 512 < SPK_SV_KEEP_MAX = 2048`. Test Q-4b
(`sparkplug-models/tests/screen.rs`) holds the rule on the reference backend, with forced overflows:

- an overflow in a row that is not emitted does not redo the step;
- an overflow in an emitted row does redo it;
- in both cases the tokens are the full head's.

Forced to always redo, the test fails (38 fallbacks).

**How many candidates.** At K = 0 on the c1 prompt, the rows within the margin numbered median 8, p90 63
and max 186 per step. None of the 255 steps went over 512.

**The audit.** `--head-audit N` (`SPARKPLUG_HEAD_AUDIT`) runs the full head next to the screen every N
steps and compares the tokens. Run at every step on the c1 prompt and on the bench prompt, it found no
disagreement. (Since 487c11b every 128th screened step is audited by default; before, none was.)
`bench --suite parity` compares K13's `approx`, `cand_ids`, `cand_logits` and `ctl` against the reference backend, and
passes (0 failed).

**The reference's Q2 decode** (4fcd7b0). Parity runs the reference K13, which decodes the Q2 table at
every launch: 3.2 GB of f32 is more than `Mem::memo` keeps. The decode evaluated
`fp16(code · step + offset)` code by code through the software FP16 routines, at 45 ns a code, which is
about 36 s per screened launch. A row of a 64-column group takes only four values, so they are now
computed once per (row, group) and the codes look them up: 3.1 ns a code, and the same bits. The test
`q2_decode_is_the_expression_of_each_code` covers every FP16 pattern of step and offset. A parity run
with the device screen (6 tokens, K = 2) takes 106.7 s.

## 9. Measured performance

**Where a K = 2 step goes** (919bb23, whose kernels are those of e9a437f; the last two columns are 2762403 and
6562d82). nsys
over graph replay on the c1 prompt, K = 2, temperature 0, one cold and one warm pass, at a host load of
11–16; the table covers the last 121 steps. Each kernel is charged the time from the previous kernel's
end, on either stream, to its own end. Overlap is therefore charged once, to whichever kernel ends last.
Charged, the step is 18.72 ms (19.52 at 2762403). A step is 569 kernels, and the device idles for 0.05 ms
of it. The column of 6562d82 is from a calm host (load 1.6), with a step of 17.98 ms. Most of that difference is the
host's: in turn on one host, ITL p50 went from 18.10 to 17.96 ms (§14).

| Kernel | Launches / step | µs / launch | ms / step | at 2762403 | at 6562d82 |
|---|---:|---:|---:|---:|---:|
| `k_linear_u4_rows` (K03, windows of 3 rows) | 123.0 | 82.1 | 10.10 | 8.00 | 9.58 |
| `k_expert_line` (the stages of K06 and K08) | 60.0 | 43.5 | 2.61 | 4.97 | 2.78 |
| `k_linear_decode` (K03, MXFP8, one row and windows) | 93.9 | 23.2 | 2.18 | 2.04 | 1.98 |
| `k_head_screen` (K13) | 1.0 | 1,275.5 | 1.28 | 1.25 | 1.13 |
| DSA and SMQA (`k_dsa_*`, `k_smqa_*`) | 60.0 | 10.9 | 0.66 | 0.75 | 0.66 |
| L1, the draft-head screen (`k_q2_screen`, `k_q2_select`, `k_pick`) | 6.0 | 78.2 | 0.47 | 0.46 | 0.46 |
| `k_resid_norm` (K02) | 82.9 | 5.3 | 0.44 | 0.47 | 0.45 |
| `k_linear_u4` (the drafter's one-row INT4 linears) | 6.0 | 48.6 | 0.29 | 0.24 | 0.19 |
| `k_gdp_step` (K09; two kernels at 2762403) | 32.0 | 8.0 | 0.26 | 0.92 | 0.32 |
| `k_expert_reduce` | 30.0 | 8.0 | 0.24 | 0.24 | 0.22 |
| `k_linear_u4_batch` and `k_linear_parts` (the drafter's eagle) | 2.0 | 25.0 | 0.05 | — | 0.05 |
| `k_router_gate` and `k_router_select` (K05, beside the mixer) | 60.0 | 0.4 | 0.03 | 0.11 | 0.05 |
| the rest (K13's collect, order and rescore, K14, K01) | 12.0 | — | 0.14 | 0.09 | 0.11 |

Read the K03 row together with the experts': their sum went from 12.97 to 12.71 ms. The mixer lane no longer
waits for the experts at the join. The side lane ends about 11 µs before it in a GDP block with experts, and
about 100 µs before it in an attention block, on average. So most of what was charged to the experts is
charged to the matrices that run beside them.

| Block of the trunk (blocks a step), mean | 537703c | d97241c | 919bb23 |
|---|---:|---:|---:|
| GDP mixer and experts (20) | 466.7 µs | 457.3 µs | 447.1 µs |
| attention mixer and experts (8) | 482.5 µs | 475.3 µs | 462.6 µs |
| GDP mixer and dense MLP (4) | 430.6 µs | 425.0 µs | 420.2 µs |
| GDP mixer alone (8) | 202.1 µs | 183.0 µs | 181.8 µs |

The three profiles were taken hours apart, at different host loads.

**From 108 to 113 tok/s** (a76879b … 919bb23). No change to a kernel below alters a bit of a row's result; the
device tests hold them to that, and G-X1 passes on the whole. c4dafdd is of another kind. It computes the
prompt's last row with the decode kernels instead of the prefill kernels, so a text may differ from the
one an earlier build gave; in return, a repeat of a prompt is now bit for bit its cold run.

Runs were interleaved within a row, on the c1 prompt under the G-D1 protocol unless the row says otherwise.
The rows were measured at different host loads, so they do not add up.

| Commit | Change | tok/s incl. TTFT | ITL p50 |
|---|---|---|---|
| a76879b | Expert lines: two code lines share every MMA | 107.45 → 110.35 and 109.70 | 19.54 → 19.05 and 19.13 ms |
| b8f6e45 | K03 windows: balanced rounds of 24-warp blocks, code lines requested before the wait, no SMs kept free in a fork | → 110.70 | 19.19 → 18.96 ms |
| 43286f5 | K11 and K12: loads in flight instead of chains of round trips | 110.75–111.0 → 112.2–112.35 | 18.93 and 18.95 → 18.70 and 18.69 ms |
| 7b47199 | The shared expert's second matrix runs before the join (K02 `SUM`) | within noise | within noise |
| the four together against 537703c, load 1.6–2.0 | | 107.93 → 112.13 and 112.23 | 19.42 and 19.43 → 18.72 and 18.73 ms |
| c4dafdd | The first token is a decode step, from a checkpoint at the prompt's last token | 111.53 → 113.27; 111.20 → 112.30 | TTFT 73.3 → 16.9 ms |
| 1c58472 | K02: one reduction per block | — | 0.79 → 0.42 ms of the step (nsys, charged) |
| 411c82a | K09 in one kernel, and lever L3; the row is L3 alone, on prod-bench's 5,633-token prompt | 113.00 → 114.80 | 18.74 → 18.45 ms |
| 2c9914d | Expert stages: blocks take their items from a queue; load 12–16 | 112.00 → 114.40 | 18.85 → 18.50 ms |
| 63a3761 | The drafter's eagle in one launch instead of two; load 12–16 | not resolved | 102 → 53 µs of the step (nsys) |
| 919bb23 | K05: loads in flight; load 11–16 | 112.70 → 114.00 | 18.80 → 18.56 ms |

What each kernel does now is in [CUDA_KERNELS.md](CUDA_KERNELS.md), under "As built (M2 …)".

- **TTFT.** The c1 prompt's warm passes used to prefill the 33 tokens behind the 64-token restore grid. The
  state at the prompt's last token is now a checkpoint of its own, off the grid, so a repeat of a prompt
  starts with a decode step, whose sample is the first token
  ([ADR-006](ADRs/ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md)). A pass therefore counts one step more:
  256 tokens in about 121 steps, 2.12 a step, where it was 255 tokens in 118 steps, 2.16 a step.
- **How near this is to the memory.** The weights of a step are 3.55 GB (kernel profile below: K03 2.20,
  K06 0.95, K13 0.34, K08 0.07). At the 233 GB/s that a plain streaming kernel reaches on device memory
  ([M0_NOTES.md](M0_NOTES.md)) they take 15.3 ms, and the step takes 18.7 ms. A GDP block with experts streams
  92 MB of weights in 447 µs, 205 GB/s, 88% of that rate `[ESTIMATE: from the figures named]`.

**The kernel profile** (2762403, on a quiet host), `bench --suite kernels`. It syncs after every launch, so
every launch pays its fixed cost and no two launches overlap. G-D0's bandwidth clause is measured this way.
On e9a437f it ran at a host load of 11–12, which costs every family bandwidth: K03 179.1, K06 159.2 and K13
196.1 GB/s at K = 0; 168.8, 177.6 and 172.7 GB/s at K = 2, with K08 at 176.7 and 24.07 ms a step. On 6562d82, on a
calm host (load 1.6), K03 made 187.7, K06 165.8 and K13 221.6 GB/s at K = 0, 17.12 ms a token; at K = 2 it was 182.1,
191.7 and 201.5 GB/s, with K08 at 191.6 and 22.27 ms a step.

| Family | K = 0, bench prompt: ms / token | GB/s | K = 2, c1 prompt: ms / token | GB/s |
|---|---:|---:|---:|---:|
| K03 linears | 11.14 | 187.3 | 5.73 | 177.9 |
| K06 routed experts (W25Q2) | 2.52 | 161.8 | 2.47 | 178.0 |
| K08 the drafter's experts (MXFP4) | — | — | 0.16 | 188.2 |
| K13 heads | 1.22 | 208.7 | 0.83 | 187.9 |
| all decode kernels | 17.51 | | 11.05 (23.88 ms / step) | |

At 4e4c3c1 the same profile gave K03 188.8, K06 158.7 and K13 212.1 GB/s at K = 0. At K = 2 it gave
K08 111.7 GB/s and 24.60 ms a step. Two of this work's gains cannot show here:

- the load hints do not show in this profile;
- dual stream cannot, because a sync after every launch leaves nothing to overlap.

**K06's shared routes** (4e4c3c1). A W1 item of a window takes up to three routes of one expert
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

**The drafter's share** (2762403):

- In one warm step, the window pass (eagle, KV append and attention for 3 rows) takes about 370 µs.
- Draft 0 takes 554 µs, and draft 1 takes 761 µs.
- The drafter's eagle is `[3072 × 6144]`. Its three rows do not fit one `k_linear_u4_rows<3>` launch:
  the staging is 123.5 KB against the kernel's 96 KB limit. So the window ran it as two rows
  (57 µs) and one row (60 µs), and streamed the matrix twice. Since 63a3761 such a window goes to the
  kernel for the rows of several slots, which streams it once: 53 µs instead of 102 (nsys).

**L1, the draft-head screen, in the step** (02f3a8b). The draft head is the LM head's rows at the
drafter's shortlist. Its Q2 copy is therefore the LM head's copy gathered at those rows, 43 MB:
`layouts::q2_gather_rows` builds it once at start-up instead of searching it again. `mtp_head` launches
K13 tagged `SPK_M2_HEAD_DRAFT`, which the CUDA backend routes to `kernels/l1_draft_screen.cu`. It runs
the screen over the copy, then the exact INT4 logits of at most `cap` candidates, then their argmax. A
draft never changes what is emitted. X-17 checks this on the tiny fixture: every draft-head call is the
screen, K = 2 still emits K = 0's tokens, and the drafts are the full draft head's, draft for draft.
`--no-draft-screen` turns it off.

- Timing aid (`tests/m2_l1.rs`):
  - one row: 226–236 µs a call against 378–399 µs for the full draft head;
  - three rows: 274–291 µs against 394–409 µs.
- G-X1: 32 of 32 identical, 1.959 tokens a step (unchanged).
- G-D1 protocol, one binary against `--no-draft-screen`, 4 interleaved rounds: 94.30 → 95.55 tok/s
  incl. TTFT. Decode went 96.56 → 97.86, and ITL p50 22.37 → 22.07 ms. Both made 2.16 tokens a step.
- `k_q2_screen` on 48 blocks instead of 64 (timing aid, one row): 216.7–229.3 µs against 225.8–235.6 µs.
  That is within noise: the copy already streams at about 205 GB/s. Not kept.

**L2 load hints on the weight streams (G-L2)** (051b4fb). `spk_ld_weight<MODE>`
(`kernels/common.cuh`) loads a weight word in one of four modes:

| Mode | Load |
|---|---|
| 0 | `__ldg` |
| 1 | `L1::no_allocate` with `L2::256B` |
| 2 | mode 1 with an evict-first cache policy (`createpolicy`) |
| 3 | a plain load |

K03's decode kernels and K06's `k_expert_line` default to mode 2. The two Q2 screens keep mode 0 (K13's took
mode 2 later, §14), and
prefill and K08's `k_expert` are unchanged. A family's mode is a build define (`SPK_L2HINT_{K03,K06,K13,L1}`)
for A/B builds. Since 0423966 K05's gate and K12's KV rows have a hint too (`SPK_L2HINT_K05`, `_K12`), which has not
been measured, and `-DSPK_L2_HINTS=0` builds without any. G-D1 protocol:

| Build | Rounds | tok/s incl. TTFT | ITL p50 |
|---|---:|---|---|
| none / mode 1 / mode 2 | 4 | 95.86 / 97.08 / 97.20 | 22.02 / 21.72 / 21.68 ms |
| none / mode 2 | 5 | 95.39 / 96.96 | 22.10 / 21.75 ms |
| K03 = 2 with K06 = 1 | 5 | 96.74 | 21.78 ms |
| mode 2 on K13 and L1 as well | 5 | 96.68 | 21.80 ms |

One family at a time (3 rounds, load 2.3–4.4) was too noisy to separate the two.

**Dual stream** (dbc4368; [ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §3). A MoE block's routed half
reads only the shortcut read, `xb`. So a step forks the runtime after K02 and runs it on a second
stream:

- **side:** K05, `latent_down`, the experts (K06) and `latent_up`;
- **origin:** the mixer, the FFN read and the shared expert's first matrix.

The join comes before the shared expert's second matrix, which adds `latent_up` (since 7b47199 that matrix runs
before the join too, and the next K02 adds `latent_up`). The routed buffers are
separate allocations, and the only control-block word the side writes is K05's route count, an atomic
add. So issue order computes what the device computes.

- **Shim.** A side stream and a pool of fork and join events: `spk_rt_fork`, `spk_rt_lane` and
  `spk_rt_join`. Every launcher launches on `spk_stream(rt)`, and sync, trace and teardown wait on both
  streams. A capture is not cut (`HEAD_PART_CALLS`) inside a fork.
- **Backends.** `Backend::fork/lane/join` default to issue order. `EngineConfig::dual_stream` is on by
  default; `--no-dual-stream` runs one stream.
- **Tests.** X-18 (CPU) checks the lane order and K = 0's tokens. A device test
  (`tests/m2_drafter.rs`) holds the dual-stream program to the one-stream program's tokens and step
  counts: graphs and eager, both recipes, K = 0, 1 and 2, greedy and sampled.

Measured, each change against the previous one:

- **The fork itself**, same binary, 5 interleaved rounds: one stream 97.26 tok/s (ITL p50 21.68 ms),
  dual stream 104.58 (20.11 ms).
- **Priority and SMs** (1a637e5). nsys over 176 warm steps showed the side lane critical in every GDP
  block. Its router started 96 µs after the fork: the origin's `k_linear_u4_rows`, launched early under
  PDL, already held every SM's registers (48 blocks × 1,024 threads at 59 registers). The origin then
  waited 114 µs a block at the join. Two changes followed:
  - The side stream runs at the device's greatest priority (per-node priority in graphs,
    `cudaGraphInstantiateFlagUseNodePriority`).
  - Inside a fork, the origin's `k_linear_u4_rows` launches at most SMs − 4 blocks.

  | Change | Rounds | Result |
  |---|---:|---|
  | priority alone | 3 | 104.87 → 105.77 tok/s; the wait went from 114 to 89 µs |
  | cap at 46 / 44 / 42 blocks | 3 | 106.42 / 106.46 / 106.45 tok/s; 44 chosen; the wait went to 37.5 µs |
  | against dbc4368 | 4 | 104.06 → 106.34 tok/s |

  The cap is gone again (b8f6e45). With 24 warps a block and paired expert lines, the step is shorter when
  the origin's kernel has every SM.
- **The drafter's experts beside its attention** (5150fc1). A draft forks once its input `h` exists:
  - side: the shortcut norm, K05, `latent_down` and K08;
  - origin: the pass's attention (draft j ≥ 1), the FFN read and the shared expert's first matrix.

  `latent_up` and the second matrix follow the join. 4 rounds: 106.34 → 106.64 tok/s. Draft 1 went
  from about 904 to 841 µs. Draft 0 did not move, because both lanes stream weights at once.

G-X1 passes on every one of these builds. G-P1 and G-P2 on dbc4368: 1.618 s and 2.231 s.

**K08 as whole lines** (2762403). `k_expert_line` is generic over the format:

- An MXFP4 code line is 32 words of eight E2M1 codes, so four words make one 32-column group with an
  E8M0 scale: the quad structure of W25.
- Two MMAs walk a word.
- `fp4_pair` makes a byte's FP16 pair with one `__byte_perm` over the eight magnitudes, bit for bit
  `k_expert`'s table.
- A scale line serves sixteen code lines, and W1 skips the W25 rotation.

A window of up to four rows (16 since c533a09) takes the line path when the records are line-aligned and a warp's rows end
on a scale line (`lines_fit<FMT>`); otherwise K08 stays on `k_expert`. Every route keeps its own MMAs and
sums, so a window's row is bit for bit the row alone (`tests/experts.rs`, now at NemoChonk-Nano's
geometry for K08 too).

- Timing aid, one token, ten routes: 185.6 µs a call (180.1 GB/s) against 306.5 µs (109.0 GB/s) on
  `k_expert`.
- G-D1 protocol, 4 rounds: 106.64 → 107.27 tok/s, ITL p50 19.67 → 19.57 ms.
- nsys: draft 0 went from 647 to 554 µs, and draft 1 from 841 to 761 µs. In draft 1 the attention is
  now the longer lane.

**The four builds in one run.** The binaries were built from the working trees that became these
commits; the last has 2762403's CUDA image, byte for byte. 4 interleaved rounds at load 1.3–4.75, 2.16
tokens a step in all:

| Build | tok/s incl. TTFT | ITL p50 |
|---|---:|---:|
| dbc4368 (dual stream) | 104.06 | 20.22 ms |
| 1a637e5 (+ priority and cap) | 106.34 | 19.74 ms |
| 5150fc1 (+ the drafter's fork) | 106.64 | 19.67 ms |
| 2762403 (+ K08 lines) | 107.27 | 19.57 ms |

**Tried and not kept.**

- **A fused K05** (gate and select in one launch, the last block selecting behind a ticket). It was
  slower: 33.2–33.7 µs against 29.7–29.8 µs a three-row call, host-timed.
  - `tests/router.rs` (9dd1f0b) now holds K05 to the reference for windows of 1–8 rows, pruned and
    unpruned, with tied logits.
  - Its timing aid, charged per launch under nsys: one row 8.45 + 13.85 µs, two rows 8.67 + 15.13 µs,
    three rows 12.57 + 16.50 µs (gate + select).
  - Under dual stream the router runs beside the mixer, so a multi-row select has little left to win.
- **Favouring the origin lane inside a fork.** Profiled, the side's queued expert blocks (high
  priority) held draft 1's `k_dsa_append` back for 134 µs. One binary gave each fork a favoured lane
  (4 interleaved rounds, load 2.4–7.8):

  | Favoured lane | tok/s incl. TTFT |
  |---|---:|
  | the side everywhere | 107.38 |
  | the origin in draft 1 | 105.29 |
  | the origin in draft 1 and the trunk's DSA blocks | 106.16 |
  | the origin in the trunk's DSA blocks alone, against the side (load 8–10.5) | rounds 1 and 4: 105.72 and 105.74 against 106.06 and 106.20; rounds 2 and 3 each had one run near 99 |

  The side stays favoured everywhere.

**Tried since and not kept.** Measured on the c1 prompt at K = 2, unless the row says otherwise:

| Change | Result |
|---|---|
| W2 of the expert stages placed early, as a dependent launch | 5% fewer tok/s |
| every block of an expert stage's grid at work, instead of even rounds | 0.8% fewer |
| other orders of the items in the queue | no gain (114.10 against 114.00 tok/s) |
| more pairs of code lines in flight per warp in the expert stages | no gain |
| smaller blocks for `latent_down` | no gain |
| equal priority for both lanes, or the mixer lane first, at 4 and 8 slots | within the noise of ±4% |
| K12 at a higher priority in batches | attention blocks 1,190 → 1,162–1,171 µs, about 0.5% of the step at 8 slots |
| the mixer lane and the expert lane on half the SMs each, at 8 slots | the step went from 62 to 74 ms |

**The margin of G-D1.** 118.2 tok/s (6562d82, load 2.9) is 2.166 s for 256 tokens, and 110 tok/s is 2.327 s. That
leaves 161 ms over about 121 steps, 1.3 ms a step, or 7%. e9a437f had 2.5% at a load of 4–6, and a fully busy
host took more than that (§1).

**What is left** in the c1 step:

- **L4, launch fusion.** It was planned to take 0.19 ms off the step by saving launches at 2.5 µs each. In a
  replayed graph a kernel is placed while the one before it ends, and the device idles for 0.05 ms a step in
  all, so there is nothing of that kind left to save. The fused entry points save launcher calls on the host,
  which a replay does not make. Merging the kernels themselves would help only where a block does not keep
  the memory busy, and the blocks with experts already stream at 88% of its rate. Not built.
- **L2, sparse W2 for the drafter's experts.** It needs a second copy of their weights in the artifact
  (855.6 MB), which the file does not carry. SPEC's estimate is 0.13 ms a step.
- **The mixer lane of the attention blocks.** For the last 100 µs of each of the eight blocks it streams the
  shared expert alone, after the experts' lane has finished. Nothing of it can move to the other lane,
  because every kernel in it reads the result of the one before. What would shorten it is a faster chain of
  small attention kernels.
- **Draft 0's experts beside its attention.** They read one row of the drafter's window pass, the commit
  row, so they wait for the whole pass. Knowing that row before the pass would give about 80 µs, 0.4%
  `[ESTIMATE]`.
- **The dense blocks' second matrix**, `[3072 × 12288]`, runs on FP16 arithmetic, because it has too many
  columns for the integer path: about 12 µs in each of four blocks `[ESTIMATE]`.
- **The number of drafts.** K follows the size of the batch, not a stream's acceptance (ADR-003). Since 5d4feb6 that
  is `--k-policy fixed`; `auto`, the default of `serve`, weighs the acceptance too, and since ba361fc how sure the
  drafter is of each draft.

## 10. Quality, and decode through the server

These runs went through `sparkplug serve` with its defaults: `--max-concurrency 8`, `--mtp-k 2`, dual
stream, one SSE chunk a step. They were measured by `prod-bench` (`tools/prod_bench`, 0c41466): the harness with which
the baseline (vLLM at commit `f3884eb` with W25 routed experts) was studied, rebuilt against any OpenAI-compatible
server. G-Q1 is from 0c41466 and the decode runs are from 6562d82. The Needle ran on both, and on e9a437f.

**G-Q1, GSM8K-300** (server on 0c41466, the code of cdc87c3: before L1, the hints and dual stream).
Temperature 0, `max_tokens` 1,024, concurrency 1, the baseline harness's instruction and extraction.
Paired by idx against the baseline's per-item results:

| Items | Correct | Truncated | No extraction | Errors | Tokens | Wall | Baseline | Lost / gained | Exact McNemar p |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 300 | 290 (96.67%) | 8 | 8 | 0 | 91,525 | 869.3 s (105.3 tok/s) | 289 | 3 (100, 147, 236) / 4 (93, 106, 122, 157) | 1.0000 |

That passes: 290 ≥ 285, and p ≥ 0.05. The run was not repeated on a later commit. Those up to 2762403 are
built not to change what the trunk of this recipe computes:

- the load hints change only how weights are loaded;
- dual stream runs the same launches;
- priority and the grid cap change only which SM runs a tile;
- L1 and K08's lines change only which drafts are proposed;
- G-X1 holds K = 2's tokens to K = 0's on each of them.

The kernel changes after 2762403 keep every row's bits too (§9). c4dafdd does not claim that: the prompt's
last token now goes through the decode kernels. Whether K = 0's tokens themselves are identical across
these commits was not checked. From eb5799b to 6562d82 no text changed: 1,768 texts of the server runs, 128 tokens each
at temperature 0, from seven builds and with 4 to 16 streams, are one text per prompt (eight prompts on eb5799b,
sixteen from 3a718e6 on).

**Needle at 32K** (on 0c41466, e9a437f and 6562d82, with the same answers). This is SPEC's G-A2, an M3 gate; the
first task list of this work called it G-Q2. It passed 3 of 3:

| Depth | Prompt tokens | Expected and returned |
|---|---:|---|
| 0.1 | 31,729 | `b124f029ac77` |
| 0.5 | 31,730 | `319acb94ff18` |
| 0.9 | 31,730 | `e88b231d90ac` |

**G-Q2** as SPEC defines it (`spark-real-bench`, 30 tasks, paired against the baseline's median of three
runs) has not been run. The baseline has never been measured with that harness (ROADMAP.md §8), so the
gate cannot be judged yet.

**Decode, c1 to c16** (server: the release build of 6562d82). prod-bench's decode protocol, which is the study's:

- 256 tokens with `ignore_eos`;
- one warm-up pass and 5 warm passes, seeds 42–46, settings interleaved;
- the bench prompt (suite prompt 2, 5,633 prompt tokens, 99.98% cached in the warm passes) in every
  stream. With `--prompts suite`, stream i sends suite prompt i mod 8, so up to eight streams differ;
- c16 with `--max-concurrency 16`: two step programs of eight streams, in turn. That was the most a program took
  then; since c533a09 sixteen streams share one, which has not been timed.

Every setting was conformant. The load is the host's one-minute average before and after the run:

| Prompt, load | Setting | Decode tok/s, aggregate | tok/s incl. TTFT | Per stream | TTFT p50 / p95 | ITL p50 / p95 / p99 | TPOT | Tokens / chunk |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bench prompt, 2.0 → 2.0 | c1, T = 0 | 114.46 ± 0.23 | 113.06 ± 0.24 | 114.5 | 36.4 / 36.8 ms | 17.99 / 18.63 / 18.86 ms | 8.74 ms | 2.05 |
| | c4, T = 0 | 321.93 ± 0.39 | 318.71 ± 0.38 | 80.5 | 54.8 / 66.1 ms | 20.64 / 21.29 / 21.65 ms | 12.35 ms | 1.66 |
| | c8, T = 0 | 509.69 ± 0.73 | 505.06 ± 0.83 | 63.7 | 55.4 / 82.1 ms | 25.98 / 26.91 / 27.46 ms | 15.61 ms | 1.66 |
| bench prompt, 2.0 → 1.7 | c16, T = 0 | 525.58 ± 1.02 | 523.50 ± 1.25 | 32.8 | 126.6 / 151.5 ms | 50.23 / 51.88 / 53.22 ms | 30.16 ms | 1.66 |
| bench prompt, 1.6 → 1.7 | c1, T = 0.6 | 109.14 ± 1.74 | 107.90 ± 1.70 | 109.1 | 36.1 / 36.3 ms | 18.06 / 18.73 / 19.25 ms | 9.16 ms | 1.96 |
| | c4, T = 0.6 | 317.26 ± 10.28 | 314.05 ± 9.99 | 79.3 | 65.4 / 66.4 ms | 20.75 / 21.54 / 22.03 ms | 12.53 ms | 1.65 |
| | c8, T = 0.6 | 504.48 ± 14.52 | 499.66 ± 14.23 | 63.1 | 80.0 / 83.2 ms | 26.04 / 27.20 / 28.28 ms | 15.77 ms | 1.65 |
| suite prompts, 1.7 → 1.7 | c1, T = 0 | 119.02 ± 0.32 | 117.54 ± 0.31 | 119.0 | 35.3 / 35.8 ms | 17.99 / 18.79 / 19.25 ms | 8.40 ms | 2.13 |
| | c4, T = 0 | 252.03 ± 0.40 | 250.07 ± 0.31 | 63.0 | 59.6 / 69.7 ms | 26.30 / 27.51 / 28.20 ms | 15.39 ms | 1.69 |
| | c8, T = 0 | 347.92 ± 0.32 | 345.65 ± 0.38 | 43.5 | 88.7 / 92.6 ms | 38.29 / 40.20 / 41.22 ms | 22.27 ms | 1.69 |
| suite prompts, each twice, 1.9 → 1.5 | c16, T = 0 | 381.09 ± 21.43 | 380.36 ± 21.35 | 23.8 | 127.6 / 145.1 ms | 70.31 / 77.17 / 79.28 ms | 41.02 ms | 1.69 |
| suite prompts, 1.7 → 1.7 | c1, T = 0.6 | 109.66 ± 4.14 | 108.40 ± 4.04 | 109.7 | 36.0 / 36.6 ms | 17.98 / 18.76 / 19.32 ms | 9.13 ms | 1.96 |
| | c4, T = 0.6 | 249.81 ± 4.76 | 248.02 ± 4.78 | 62.5 | 57.6 / 71.2 ms | 26.26 / 27.39 / 28.10 ms | 15.68 ms | 1.66 |
| | c8, T = 0.6 | 343.92 ± 5.90 | 341.76 ± 5.67 | 43.0 | 87.3 / 92.5 ms | 38.24 / 40.33 / 41.07 ms | 22.64 ms | 1.67 |

The suite prompt of c1 is the baseline's c1 prompt. MTP acceptance at T = 0 was 52.63% at c1 on the bench
prompt and 56.49% on the suite's (two drafts), and 65.8–68.3% at c4 to c16 (one draft).

**The bench prompt says little about c4 and more.** Every stream then sends the same text, with the same seed at
temperature 0.6, so all streams are one text and choose the same experts row by row. Since bbb05c4 the device reads
such an expert once (§13). Eight copies of one prompt make 505.06 tok/s, and eight different prompts 345.65: a mixed
load gets the second. At c16 the suite sends each of its eight prompts twice, and the figure depends on which streams
share a step. With sixteen different prompts it is 366 decode tok/s (§14).

**The same runs on e9a437f** made 105.30, 256.43 and 329.33 tok/s including TTFT at c1, c4 and c8 on the bench prompt,
and 110.23, 224.06 and 290.51 on the suite's, while other workers compiled (load 13–23). The same device code on a
calm host makes 112.11, 283.05 and 376.49, and 116.63, 240.99 and 315.85 (eb5799b, in turn with the c1, c4 and c8 rows
at temperature 0 above). So a busy host cost it 5–13%.

**The 119.02 at c1 is a figure of its day.** Three days later the same commit made 117.85 decode tok/s on the same prompt
(117.15 to 118.10), and the program of that day, in turn with it, 117.70 (117.35 to 117.98): 0.12 ± 0.16 % less over ten
pairs, five with 8 slots and five with 16, with the same steps and the same drafts accepted `[MEASURED: 2026-12-25,
prod-bench decode, artifact of 2.25 bits, K = 2, 5 warm passes a run]`. So a difference of 1 % between two days is no loss.

Before batched steps, 2762403 made 105.32 ± 0.16 decode tok/s at c1, 67.31 at c4 and 67.18 at c8 on a quiet
host (load 1–2; 103.99, 67.31 and 67.24 including TTFT). It ran one step per slot and tick, at K = 0
above two slots.

- **The first token over HTTP.** At c1 the TTFT is about 36 ms, two steps and not one: the first token is
  `[THINK]`, which carries no text, so the first chunk with text follows the second step.
- **prod-bench's own G-D1 row** asks for 110 tok/s including TTFT on *its* prompt, which commits 2.05 tokens
  a chunk against 2.12 on the baseline's c1 prompt, and it counts two steps before the first text. It passes on
  a calm host, with 113.06 here; on e9a437f and a busy host it failed with 105.30. The gate as SPEC defines
  it is the one of §1, on the baseline's c1 prompt; that prompt makes 117.54 through HTTP (the suite's c1).

For context only, the study's vLLM baseline (commit `f3884eb`) made 92.94 / 180.69 / 237.96 tok/s at c1 / c4 / c8.
Its `measure()` differs: stream i sends suite prompt i, without `ignore_eos`, non-streaming, the mean of
two warm passes. So these are not a control; prod-bench's own rule is to measure both sides in one
session.

**How c4 and c8 decode together** (3682102 … d97241c):

- **One program a tick.** The engine puts the decoding slots of a tick into one step program, up to
  `--step-batch` (8), if they can share one: the same sampler site, the same head and room for a window.
  Each batch size has a graph of its own. The weights stream once for all slots.
- **`entry_rows`.** The kernels that touch a slot's state find the slot by entry
  ([CUDA_KERNELS.md](CUDA_KERNELS.md) §1.4). Every row has the bits it has alone (`tests/batch.rs`), so a
  stream's text does not depend on the streams beside it. Checked through HTTP on e9a437f and on 6562d82 with eight
  different prompts of 256 tokens each, at temperature 0 and at 0.6 with a fixed seed: every text is the same
  alone at K = 2, alone at K = 0, among four streams and among eight.
- **K by batch size.** Programs of up to three slots make two drafts a slot, larger ones one
  ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md) has the measurements). At c4 and c8 a chunk carries 1.66
  tokens.
- **Prefill beside decode.** A tick runs one prefill pass, for the prompt that has had the fewest, so a
  running stream waits for one pass at most.
- **Since then** a program takes up to sixteen slots and 32 rows, and `--step-batch` is 16 by default (c533a09). Slots
  that K14 samples and slots that the host samples can share one (37f8d42). `serve` picks K by what a draft costs,
  how often it was right (`--k-policy auto`, 5d4feb6) and how sure the drafter is of it (ba361fc); the rule above is
  `--k-policy fixed`. A prefill pass can hold rows of several prompts (3959f9b). That broke the sentence above on the
  text of a stream until the rows of a prefill stopped depending on the length of the pass: of two cold prompts
  that left 26 rows for their last pass, one could take another text than alone ([CUDA_KERNELS.md](CUDA_KERNELS.md) §1.4).
  [ARCHITECTURE.md](ARCHITECTURE.md) §7.3 describes the tick as it is now.

The aggregate rate with distinct prompts grew in this order (`sparkplug serve`, T = 0, 128 tokens a stream,
decode tok/s, runs at different host loads):

| Step | c4 | c8 |
|---|---:|---:|
| one step per slot, K = 0 above two (2762403, prod-bench) | 67 | 67 |
| step programs over several slots, K03 in chunks, per-slot kernels one after another (910a77c) | 140 | 147 |
| K03 and the head screens in one pass over the weights (234f9ff) | 219 | 270 |
| K09 in one launch a layer (411c82a) | 228 | 285 |
| K05, K11 and K12 in one call (cc72df5) | 234–236 | 288–292 |
| one draft a slot from four slots on (d97241c), queue and router (919bb23) | 240–242 | 311–323 |

**Where a c8 step goes** (919bb23, eight distinct prompts, 40 tokens a stream, 28 steps of eight slots at K = 1;
nsys, charged as in §9). The step is 42.5 ms, 795 kernels, and the device idles for 0.05 ms of it. The last column
is 6562d82, whose step is 35.9 ms (32 steps, load 1.6).

| Kernel | Launches / step | ms / step | at 6562d82 |
|---|---:|---:|---:|
| `k_expert_line` (K06 and K08); now `k_expert_batch_w1` and `_w2` 17.96, the drafter's line kernel 0.94 | 58 | 12.67 | 18.90 |
| `k_linear_u4_batch` (K03, INT4) | 127 | 12.53 | 8.11 |
| `k_gdp_step` (K09) | 32 | 4.47 | 1.56 |
| DSA and SMQA (`k_smqa_tc` 3.66) | 54 | 5.46 | 1.83 |
| `k_head_screen_rows` (K13) | 1 | 2.04 | 1.70 |
| `k_linear_fp16_batch` (K03, MXFP8 and `[3072 × 12288]`) | 87 | 1.93 | 1.98 |
| `k_linear_parts` (K03, the sums of column ranges) | 214 | 1.30 | 0.24 |
| K05 (`k_router_gate_rows` 0.58) | 86 | 0.61 | 0.16 |
| `k_resid_norm` | 78 | 0.53 | 0.39 |
| the rest | 58 | 0.94 | 1.05 |

Experts are the largest part because the slots' rows choose different ones: 16 rows of up to ten routes
stream far more distinct experts than three. That part grows with the batch.

On 6562d82 the experts take less time and are charged more. In the 20 GDP blocks with experts the mixer's lane now
ends about 100 µs before theirs (844 against 948 µs), so what runs beside them is charged to them. Both lanes are busy
together for 23.6 ms of the step, the mixer's alone for 10.0 and the experts' alone for 2.4.

## 11. What is owed, in order

1. **G-Q2**: the baseline's three `spark-real-bench` runs, then sparkplug's run (ROADMAP.md §8).
2. **G-Q1 again.** It passed on 0c41466, and G-X1 holds K = 2 to K = 0 on the code as it is. One commit since
   then changes how a request starts (c4dafdd): the prompt's last token goes through the decode kernels. The
   Needle has passed with it, but GSM8K-300 has not been run since. With batched steps it can run eight
   questions at a time (sixteen since c533a09).
3. **G-D0's bandwidth clause** (§1). It is measured with a sync after every launch, so it charges each
   launch's fixed cost. Meeting the clause, or deciding to measure it differently, needs a decision
   recorded as an ADR.
4. **Q-8**: which acceptance rate judges G-D1. The c1 prompt commits 2.12 tokens a step, the bench
   prompt about 1.75, and prod-bench's bench prompt 2.05 a chunk.
5. **One server process gave wrong text, and the cause is not established.** On 2026-12-22 a server that was
   started while a second one filled the machine's memory gave coherent but different texts in all of its
   streams for as long as it lived. It has not happened in more than 40 starts since. The explanation that
   fits is a bad copy of the weights into device memory, which nothing checked. Now every start compares
   the device copies with the artifact's CRC32C and refuses to serve if a copy stays damaged (12cb969,
   0.16 s a start).
6. **Speed that is left.** A c1 step takes 18.0 ms and a c8 step 35.9; what they move takes 16.3 and 30.9 ms at
   233 GB/s `[ESTIMATE]` (§13, §14). So faster kernels have little left to give, and only fewer bytes a token help.
   For one stream that means more tokens a step, from drafts that cost nothing: windows of up to eight rows take them
   (§12), and `--drafter hybrid` supplies them, but nobody has timed that on the device. For sixteen streams it means
   one program instead of two, so that the weights stream once (built since, c533a09). Smaller things that were seen
   and not built: K09 could
   store its full states less often, about 1% of a c8 step `[ESTIMATE]`; the 16 launches of `k_sample_verify` in a c8
   step, 0.06 ms in all, could be fewer.

## 12. Windows of up to eight rows

A window now has up to eight rows, one token and K = 7 drafts, which is what a control block holds
(`window_ids`, `emit_ids`, `cand_count`). `--mtp-k` takes 0 … 7 and sizes the state ring with it (K + 2
entries). A step program still has at most 24 rows (32 since c533a09). What changed in the kernels is in
[CUDA_KERNELS.md](CUDA_KERNELS.md) under K03, K09, K12 and K13.

**The tokens stay those of K = 0.** `bench --suite exactness` with the full head, 32 prompts × 256 tokens at
temperature 0:

| K | Prompts identical to K = 0 | Tokens a step |
|---:|---:|---:|
| 2 (gate G-X1) | 32 of 32 | 1.927 |
| 7 | 32 of 32 | 2.196 |

The device tests hold each kernel to the same rule: a row of a window of 1 … 8 rows, alone or among the
windows of other slots, has the bits it has in a step of its own (`tests/batch.rs`, `gdp.rs`, `gdp_factor.rs`,
`linear.rs`, `experts.rs`, `head_screen.rs`, `sample.rs`). `tests/m2_drafter.rs` generates with K = 3 … 7 on the
device, greedy and sampled, for both recipes, and runs every launch at K = 7 against the reference backend.

**With the MTP drafter two drafts stay the fastest.** The c1 prompt at temperature 0, one run of 3 warm passes
for each K, host load 3.3–4.0:

| K | tok/s incl. TTFT | ITL p50 | Tokens a step |
|---:|---:|---:|---:|
| 2 | 116.6 | 18.15 ms | 2.12 |
| 3 | 114.8 | 20.89 ms | 2.41 |
| 4 | 111.8 | 23.21 ms | 2.60 |
| 5 | 98.7 | 26.66 ms | 2.63 |
| 7 | 89.5 | 29.87 ms | 2.66 |

A row costs about 2.3 ms of the step, the pass that drafts it included, and the drafter's third and later
drafts are seldom kept. So the default stays at 2. Longer windows pay when the drafts cost nothing and most
of them are right, as when a text copies its context. A drafter that looks the context up came later
(`--drafter hybrid`, [V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.4) and was not measured here.

**Nothing else moved.** eb5799b against this change, runs in turn. c1 is the G-D1 protocol with 3 warm passes
(tok/s including TTFT). The others are decode tok/s through the server on eight different prompts, 128 tokens
a stream at temperature 0. Medians:

| | eb5799b | with windows of eight | Runs, load |
|---|---:|---:|---|
| c1 | 109.7 | 110.5 | 3 each, 19–27 |
| c4 | 240.6 | 239.9 | 4 each, 4–10 |
| c8 | 325.1 | 327.2 | 3 each, 2–5 |
| c16, two programs of eight | 338.0 | 338.3 | 3 each, 2–4 |

K13's full head used to run 5 … 8 rows as a prefill launch, whose sums run in another order. No window had
that many rows before, so no text was affected.

## 13. Several slots: experts read once, and block shapes

A step of eight slots has 16 rows (K = 1), one of four slots 8. By the study's occupancy model 16 rows take 135
routes a block to about 71 different experts. The line kernel worked route by route: it read W2 of an
expert once for each of its routes, and W1 once for every three.

**One read for up to eight routes** (K06, `k06_batch.cu`; the design is in [CUDA_KERNELS.md](CUDA_KERNELS.md)).
A call of 16 rows alone went from 609–635 to 572–573 µs, one of 24 rows from 823–851 to 648–651 µs. A step
of up to four rows keeps the line kernel, whose machine code did not change, and so does the drafter
(MXFP4).

**Every row has the bits it has alone**, at every number of rows from 1 to 24, and since c533a09 the test goes to
32 (`tests/experts.rs`: `h`, `y` and the output, with activations of like size and of sizes from 2^-14 to 2^3).
Three kernels made wrong on purpose fail that test at five rows: the closing sums in another order, the scale fused
into the sum, the rotation's additions in another order.

**In the server and at c1**, 3a718e6 against this change, runs in turn, medians. The rows with streams are
decode tok/s with distinct prompts, 128 tokens a stream, at temperature 0. Up to eight of them are the
suite's; for sixteen, eight more were built by the suite's rule. The c1 row is the G-D1 protocol, tok/s
including TTFT. No kernel that ran there changed.

| | 3a718e6 | experts read once | Runs, load |
|---|---:|---:|---|
| c1, K = 2 (3 rows) | 115.6 | 115.7 | 4 each, 3–4 |
| c4 (8 rows) | 239.3 | 247.1 | 3 each, 9–11 |
| c8 (16 rows) | 318.3 | 337.5 | 3 each, 4–31 |
| c8 with `--mtp-full-batch 8` (24 rows) | 288.4 | 326.5 | 3 each, 9–25 |
| c16, two programs of eight | 306.1 | 345.7 | 3 each, 5–26 |

Two streams that send the same prompt at temperature 0 choose the same experts row by row. With each of
the eight suite prompts sent twice, c16 made 375–382 tok/s in two of the runs. Such a figure says more
about the prompts than about the engine.

**How many blocks an SM gets matters more in the step than alone.** An SM holds five blocks of W1 and two of
W2. Alone, one W2 block is as fast as two (603–611 against 605–620 µs a call at 16 rows). In the step the
mixer's kernels run beside them. With four blocks of W1 and one of W2 a step of 16 rows took 37.6 ms (nsys,
one run each); with five of W1 it took 38.3, with three 40.0, with two 40.7.

**K03 has 16 warps a block for 9 to 16 rows** (`k_linear_u4_batch`; it had 24). A block of 24 warps leaves a
thread 80 registers, and at 16 rows the sums and what is in flight do not fit them. With 16 warps the
in-projection of a GDP block takes 185–190 µs instead of 199–205 at 16 rows. The step at c8 went from 40.9 to
37.7 ms (nsys, one run each, load 19–22). In the server, in turn with the build above, c8 went from 337.5 to
347.1 decode tok/s (medians of three, load 5–22).

The first explanation was another one: that 24 warps fill the registers of an SM, so that nothing of the
experts' lane fits beside them. It was wrong. The build for 16 warps uses 118 to 122 registers a thread and
fills an SM just as well. Held to 80 registers, 16 warps are as slow as 24 alone. At c4 (8 rows) 16 warps
gained nothing (243.1 against 247.1), so up to eight rows it stays at 24.

**The head screen has fewer warps a block** (`k_head_screen_rows`, K13). The shapes for up to 8, 12 and 24 rows
spilled registers. Blocks of 12 warps, 8 at 24 rows, do not. A call alone went from 1,514 to 1,462 µs at 8
rows, from 1,815 to 1,721 at 12 and from 3,615 to 3,264 at 24. The shape for 16 rows, that of c8, was
already the best of those tried. In the server 0.05 to 0.35 ms of a step is within the noise. (Since c533a09 there is
one for 25 to 32 rows as well, of 8 warps. It has not been timed.)

**Where a c8 step goes now** (nsys, the build of this section, 30 steps of eight slots at K = 1, host load 19). The
step takes 37.7 ms, 41.4 before this section. Each kernel is given the time for which it holds its lane, so
the lanes add up to more than the step:

| Kernel | Launches / step | ms / step |
|---|---:|---:|
| `k_expert_batch_w1`, `_w2` (K06) | 56 | 20.40 |
| `k_linear_u4_batch` (K03, INT4) | 126 | 15.61 |
| `k_linear_fp16_batch` (K03) | 87 | 3.61 |
| `k_gdp_step` (K09) | 32 | 3.57 |
| `k_smqa_tc`, `k_smqa_merge` (K12) | 18 | 3.71 |
| `k_head_screen_rows` (K13) | 1 | 1.76 |
| K05 | 85 | 2.15 |
| `k_dsa_scan`, `k_dsa_select` (K11) | 18 | 1.57 |
| `k_linear_parts` | 164 | 0.99 |
| `k_expert_line` (the drafter's) | 2 | 0.95 |

Such a step reads 6.5 GB of weights and moves 0.70 GB of state and keys, 30.9 ms at 233 GB/s `[ESTIMATE]`. So
about 7 ms are lost, and in no one place: about 1.2 in the in-projections, 0.8 in W2 of the experts, 0.7 in the
head's screen, and the rest in the many small kernels. The weights count the experts as they were counted on real
text: the 135 routes of a block's 16 rows go to 75.2 different experts, 58.2 at 12 rows and 44.4 at 9. The model of
the study said 71 at 16 rows, and the first version of this paragraph used it.

## 14. The memory kept busier

What is left of a c1 step is mostly the memory's: on a calm host (nsys, load 5–18) it takes 18.2 ms, and the
3.8 GB it moves take 16.3 ms at 233 GB/s `[ESTIMATE]`. The changes here therefore look for the places where the
memory waits. They were measured on a calm host, with the other lanes' builds held back, because a busy one
hides differences of this size.

**The head screen reads its parameters by the line** (K13; [CUDA_KERNELS.md](CUDA_KERNELS.md)). A call with its
rescore, alone, in turn with 7a314ff, medians of three (load 6–7):

| Rows | 7a314ff | by the line |
|---:|---:|---:|
| 1 | 1,127 µs | 1,064 µs |
| 3 | 1,194 µs | 1,098 µs |
| 8 (the screen alone) | 1,408 µs | 1,281 µs |

At c1 (the G-D1 protocol, four runs each in turn, load 2–6) the median went from 117.4 to 118.1 tok/s including
TTFT, and ITL p50 from 18.02 to 17.94 ms.

**K03 asks for its weights later, but starts asking earlier** (`k_linear_u4_batch`, the INT4 layers of 5 to 24 rows,
since c533a09 to 32). A warp stays four groups ahead of its loads instead of 16 to 23. Alone, that takes 9% off an
in-projection of 16 rows (174.5 → 158.6 µs, launches on twelve copies of the matrix in turn). In the step it first
gained nothing. The old kernel asked for 16 groups before it waited for the norm, and the new one only for the first
four or eight, so what it won at the end it lost at the start. With 16 groups before the wait and four after it,
the time from the end of the norm to the end of the in-projection became (nsys, medians over a step's blocks, two
runs each in turn, load 3–8):

| | before | now |
|---|---:|---:|
| c8 (16 rows), blocks without experts | 169–171 µs | 156–157 µs |
| c8, blocks with experts | 173–174 µs | 166 µs |
| c4 (8 rows), all GDP blocks | 158–160 µs | 148–150 µs |

Through the server, together with the head screen's change, in turn with 7a314ff (three runs each, medians, load
1.6–2.8): c4 253.0 → 256.2 and c8 350.8 → 353.5 decode tok/s. A harness that launches one kernel after the other
has no norm before it and no wait, and could not show the difference.

**In a batch the experts start earlier** (K03, K05, K09; [CUDA_KERNELS.md](CUDA_KERNELS.md) K05). An SM offers its
blocks 65,536 registers, 1,536 threads and 100 KB of shared memory in all, and a block of the mixer's
in-projection takes nearly all of the registers. With one on every SM the router's four short kernels, which lead
to the experts, had to wait for blocks of the in-projection to end. The in-projection now leaves 12 SMs free, no
other kernel is placed on them early only to wait there, and the router's chain has one node less. Three rounds in
turn with 816f28d, load 1–8 (nsys, medians of a run):

| | 816f28d | now |
|---|---:|---:|
| c8 (16 rows): the experts start, in a GDP block | 282–285 µs | 132–133 µs |
| c8: a GDP block with its experts | 977–998 µs | 951–964 µs |
| c8: a step | 36.6–37.2 ms | 35.8–36.2 ms |
| c4 (8 rows): the experts start | 239 µs | 162–164 µs |
| c4: a step | 25.8 ms | 25.1–25.7 ms |

A first version let the last warp of a tile add the sums of the column ranges inside the launch, with a counter per
tile, so that the second grid `k_linear_parts` was not needed at all. It was no faster than not placing that grid
early, and it was not kept. Its stress test also passed with every memory fence taken out: a test on this machine
does not show whether such an ordering is right.

**K11's scan takes 60% of the time** ([CUDA_KERNELS.md](CUDA_KERNELS.md) K11): at c8 68 µs instead of 115 with
nothing beside it, 93 instead of 153 beside the experts, 0.5 ms of a step. At c1 it makes no difference.

Through the server, in turn with 816f28d (three runs each, medians, decode tok/s, load 1.4–4.8):

| | 816f28d | the earlier start | and the scan |
|---|---:|---:|---:|
| c4 | 255.9 | 257.9 | 258.6 |
| c8 | 355.0 | 361.0 | 362.5 |
| c8 with 24 rows (`--mtp-full-batch 8`) | 341.4 | — | 347.8 |
| c16, two programs of eight, 16 distinct prompts | 358.5 | — | 366.1 |

No bit changes with either: the 456 texts of the c4 and c8 runs above, of three builds and at 8, 16 and 24 rows a
step, are one text per prompt. At c1 a window of three rows (K = 2) takes other kernels and stays where it was:
117.80, 117.75 and 117.72 tok/s including TTFT, four runs each. Longer windows gain from the earlier start: 116.5 →
118.5 at K = 4, 96.5 → 98.1 at K = 7.

**K12 in fewer parts was not kept.** `k_smqa_tc` splits a row over 64 blocks, and their partial sums are 1 MB
written and read back for a row, beside the 1.1 MB of KV rows it attends to. With 32 parts a step at c8 took
35.5 ms instead of 35.8, and through the server it was 363.9 against 362.3 tok/s. But the split is the order of a
row's sums, so attention changes in its last bits and with it the text: 7 of 8 prompts got another one. On the
prompt of G-D1 the new text happens to take fewer drafts, 2.04 tokens a step instead of 2.12, and tok/s fell from
118.3 to 114.7 (at K = 4 from 118.7 to 107.5). Less than 1% was not worth other texts. It is also a warning about
step times: two builds with different texts route to different experts, so their steps are not the same work. The
GDP blocks, which have no K12, got 1% shorter as well.

**What was tried without a gain** (nsys, two rounds each): fewer warps or less shared memory for the in-projection
beside the experts; K11 and K12 with fewer registers, so that they fit an SM beside four blocks of W1; at c1
`latent_down` in blocks of four warps, alone and with a smaller in-projection. A block of attention with experts
takes the same time whichever lane ends first: the sum of the work fills it.

**The whole, against the state before.** eb5799b (its device code is that of e9a437f) against 6562d82, in turn on a
calm host (load 1.7–3.0). The first five rows are medians, those of prod-bench means of five warm passes:

| | eb5799b | 6562d82 | |
|---|---:|---:|---:|
| c1, the G-D1 protocol, tok/s incl. TTFT, four runs each | 117.1 | 118.0 | +0.8% |
| c4, distinct prompts, decode tok/s, three runs each | 246.8 | 258.6 | +4.8% |
| c8, the same | 325.8 | 362.3 | +11.2% |
| c8 with 24 rows (`--mtp-full-batch 8`), the same | 305.6 | 347.2 | +13.6% |
| c16, two programs of eight, sixteen distinct prompts, the same | 329.3 | 366.0 | +11.2% |
| prod-bench, distinct prompts, tok/s incl. TTFT: c1 | 116.6 | 117.5 | +0.8% |
| prod-bench, distinct prompts, tok/s incl. TTFT: c4 | 241.0 | 250.1 | +3.8% |
| prod-bench, distinct prompts, tok/s incl. TTFT: c8 | 315.8 | 345.7 | +9.4% |
| prod-bench, one prompt in every stream: c1 | 112.1 | 113.1 | +0.8% |
| prod-bench, one prompt in every stream: c4 | 283.0 | 318.7 | +12.6% |
| prod-bench, one prompt in every stream: c8 | 376.5 | 505.1 | +34.1% |

At c1 the gain is small, because a step was already close to what its bytes take. The rows with one prompt in every
stream show how much the expert kernel saves when all streams choose the same experts, and not what a mixed load gets
(§10). What §12 is for, long windows from a drafter that costs nothing, does not show in this table: the default
drafter is the model's own.

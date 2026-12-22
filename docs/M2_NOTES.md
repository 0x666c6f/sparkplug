# M2 implementation notes — on the device

Status of Milestone M2 ([ROADMAP.md](ROADMAP.md) §5: MTP K = 2, the step graph, levers L1–L4, ≥ 110 tok/s)
as implemented and measured on Spark A (DGX Spark, GB10, `sm_121a`, CUDA 13.0.88, 48 SMs, 24 MB L2,
121 GiB unified memory, the GPU dedicated to sparkplug) on 2026-12-21, on `main`. The CPU half of the
milestone is in [M2_CPU_NOTES.md](M2_CPU_NOTES.md), and the step-graph scaffold and levers L1–L4 are in
[M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md). The conventions are those of [M1_NOTES.md](M1_NOTES.md):
every number below was measured on that machine with the code of the commit that carries it, unless it
says otherwise, and every deviation names the code that carries it.

**Status: M2 is not done.** On a011a9b:

| Gate | Result |
|---|---|
| G-X1 | passes: 32 of 32 prompts identical |
| G-D1 | fails: 108.1 tok/s including TTFT against 110 (decode 111.1), on the baseline's c1 prompt, where the baseline makes 92.94 |
| G-D2 | passes: 101.8 tok/s against 79.74 |
| G-Q1 | passes: 290 of 300 against the baseline's 289, exact McNemar p = 1.0 (through the server, on 4c5d14a) |
| G-Q2 | not run: it needs the baseline's three `spark-real-bench` runs, which do not exist |
| Needle at 32K (SPEC's G-A2, an M3 gate) | passes 3 of 3 |

The step now runs lever L1, and its routed experts run on a second stream beside the mixer
(ADR-013 §3, on `feat/v2-eagle3-dualstream-mxfp4s2`). L2–L4 exist as kernels with passing device tests, but the step does not use them (§2).

On the same code, M1's gates pass: G-D0 at 70.0 decode tok/s, G-P1 at 1.648 s and G-P2 at 2.276 s (§1).
G-P2 has a 2% margin, which a busy host loses. G-D0's bandwidth clause is still not met for K03
(187.3 GB/s) and K06 (161.8 GB/s).

Through the server, prod-bench measured 103.99 tok/s including TTFT at c1 on its bench prompt, and about
67 tok/s aggregate at c4 and c8 (§10).

**Prompts.** Two prompts are used. *The bench prompt* is `bench`'s built-in 38-token prompt (the one
M1 measured). *The baseline's c1 prompt* is what the baseline's own suite sends at concurrency 1:
`prompt(0)` of `/tmp/spark-cu-exploration/stage3-v3/evidence/suite.py:132`. It is an instruction, then
90 JSON rows, then the instruction again: 12,478 bytes, and 4,961 tokens with the template. The warm
passes find 4,928 of those tokens in the prefix cache. This is the prompt of the baseline's 92.94 tok/s
`[STUDY §1.7]`, and it is the prompt G-D1 names ("the baseline's bench prompt", [SPEC.md](SPEC.md) §10).
Pass it with `bench --prompt-file`. The two prompts accept drafts at very different rates: about 1.75
tokens per step for the bench prompt against 2.16 for the c1 prompt. A tok/s figure therefore means
nothing without its prompt. prod-bench (§10) sends a third: *its* bench prompt, suite prompt 2 of the W25
v3 generator, 5,633 prompt tokens, which commits 2.05 tokens a chunk at c1.

## 1. Gates

`bench --gate` with the release build of a011a9b, artifact `nemochonk-nano.splug`, residency `device`,
step graphs on (`--precapture default`), dual stream on (the default). The Q2 screen and L1 are on,
except where the gate names the full head. The host's load was 2.4 at G-D1 and fell to 1.1; other
workers compile on the same CPUs.

| Gate | Criterion | Measured | Verdict |
|---|---|---|---|
| G-X1 | temperature 0, full head: K = 2 and K = 0 emit identical tokens on 32 prompts × 256 tokens | 32 of 32 identical, 8,192 tokens, 1.959 tokens per step at K = 2 | **pass** |
| G-D1 | c1 ≥ 110 tok/s incl. TTFT: baseline's c1 prompt, temperature 0, K = 2, 256 tokens, seeds 42–46, mean of 5 warm passes (baseline 92.94) | 108.1 tok/s (108.0–108.1; decode 111.1, TTFT 73.6 ms, 2.16 tokens per step, no step on the host) | **fail** |
| G-D2 | the same at temperature 0.6: ≥ 79.74 tok/s | 101.8 tok/s (decode 104.4, TTFT 73.4 ms, no step on the host) | **pass** |
| G-Q1 | GSM8K-300: McNemar p ≥ 0.05 against the baseline, ≥ 285 correct | 290 of 300 (96.67%), p = 1.0000 against the baseline's 289 (lost 3, gained 4), through `sparkplug serve` on 4c5d14a (§10) | **pass** |
| G-Q2 | `spark-real-bench`: ≥ the baseline's median of three − 2, McNemar p ≥ 0.05 | not run: the baseline's three runs do not exist (ROADMAP.md §8) | owed |
| G-D0 (M1) | exact decode (K = 0) at c1 on the bench prompt ≥ 60 decode tok/s; K03, K06, K13 ≥ 200 GB/s in `bench --suite kernels` | 70.0 decode tok/s (69.0 incl. TTFT); K03 187.3, K06 161.8, K13 208.7 GB/s | **pass** on tok/s; the bandwidth clause is not met for K03 and K06 |
| G-P1 (M1) | cold prefill of 5,960 tokens: TTFT ≤ 1.703 s | 1.648 s, median of 4 (1.646–1.650 s) | **pass** |
| G-P2 (M1) | cold prefill of 8,139 tokens: TTFT ≤ 2.325 s | 2.276 s, median of 4 (2.274–2.279 s) | **pass**, by 2% |

**How the gates ran.**

- G-D1 and G-D2 ran as `bench --suite decode --mtp-k 2 --warm-passes 5 --prompt-file prompt0.txt`,
  at `--temperature 0` and `0.6`. At temperature 0.6 the five seeds accepted 1.85–2.22 tokens per step,
  so their tok/s ranged from 93.1 to 110.3.
- G-X1 ran as `bench --suite exactness`, which runs the full head whatever the flags say.
- G-P1 and G-P2 ran as `bench --suite prefill --warm-passes 4`.

**The host's load.** A first gate run used a build of the working tree that became a011a9b: the same
CUDA image, byte for byte. It ran at load 4.3–6.8 and gave:

- G-D1 107.5 tok/s, and G-D2 100.8;
- G-P1 1.678 s, and G-P2 2.343 s, which **fails**.

Three prefill runs at load 1.2–1.5 alternated that build with b3b8fd6's:

| Build | G-P1 | G-P2 |
|---|---|---|
| the working tree of a011a9b | 1.640–1.653 s | 2.261–2.284 s |
| b3b8fd6 | 1.629–1.648 s | 2.252–2.279 s |

Both builds drifted up by about 6 ms a run. No commit after b3b8fd6 touches prefill, which never forks.
G-P2's 2% margin does not survive a busy host.

## 2. What exists

By the work items of [ROADMAP.md](ROADMAP.md) §5. "Device" means that the item runs on the GB10 in the
engine's step.

| # | Item | State |
|---|---|---|
| 1 | Drafter program | Device (2c31827): the MTP block runs in the step program, and its pairing is measured in §3 |
| 2 | Speculation in the engine | Device: windows of 1 + K rows, verification by equality, commit and rollback; G-X1 passes |
| 3 | Step graph | Device for B = 1: one CUDA graph per `StepShape`, captured on first use and replayed (c3bc99f), launched as a head of 16 calls and the rest (0edd8aa, §5). `--precapture none` runs eagerly. A step's MoE blocks and its drafts fork a second stream (b3b8fd6, 7a06dff, §9); a capture is not cut inside a fork. The scaffold's control memory, graph keys and graph table (`sparkplug-cuda/src/step_graph/`) pass their device tests, but the engine does not drive them |
| 3a | Verification graph per draft length | A window of 1 + L rows with L < K has its own `StepShape` and its own capture. That happens when fewer drafts are at hand, or at a request's last tokens. The capture is not a continuation of the K = 2 graph |
| 3b | Graphs per batch size | Not built. Through the server, B > 1 runs one B = 1 step per decoding slot a tick, at K = 0 above B = 2 (§10) |
| 4 | Q2 screen in the step, with its audit | Device (f39ed4a, §8) |
| 5 | Host sampler | Host ([M2_CPU_NOTES.md](M2_CPU_NOTES.md)). K14 draws on the device at 0 < T ≤ 1 with `min_p ≥ 0.005` (9a036e7, §4). Logprobs, logit bias, penalties and T > 1 stay on the host |
| 6 | Step trace | `bench --suite kernels` (time and GB/s per family and per weight matrix, `--prompt-file`) and nsys over graph replay (§9). The binary does not report a per-launch cost inside a graph |
| 7 | L1, draft-head screen | Device (c1c672a, §9): the draft head reads through the LM head's Q2 copy gathered at its rows; `--no-draft-screen` turns it off |
| 8 | L2, sparse-W2 drafter experts | Kernel and `tests/m2_l2.rs` pass, but the step does not use them, and the artifact carries no sparse copy |
| 9 | L3, factor commit | Kernels and `tests/m2_l3.rs` pass, but the step does not use them |
| 10 | L4, launch fusion | The fused entry points exist ([M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md) §6), but the step does not use them |
| 11 | Golden corpus and prompt renderer | Built (98eb5ba) |
| 12 | Chat-completions slice | Built (5ca337c); measured on the device through prod-bench: GSM8K, the Needle and the c1/c4/c8 decode sweep (§10) |
| 13 | Quality runs | G-Q1 passes, and so does the Needle at 32K (§10); G-Q2 is owed |
| 14 | Decode tuning to the gate | §3–§9: the load hints (1d0b042), dual stream (b3b8fd6, aa39acc, 7a06dff), K08 as lines (a011a9b). G-D2 passes, but G-D1 is at 108.1 against 110 |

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

**Where a K = 2 step goes** (a011a9b's CUDA image; the binary was built from the working tree that
became a011a9b). nsys over graph replay on the c1 prompt, K = 2,
temperature 0, one cold and one warm pass; the table covers 175 warm steps. Each kernel is charged the
time from the previous kernel's end, on either stream, to its own end. Overlap is therefore charged
once: to whichever kernel ends last. Under dual stream that hides most of the side lane's router.
Charged, the step is 19.52 ms, and the step p50 is also 19.52 ms; the gate run's ITL p50 is 19.49–19.54 ms.
The device idles a median 31 µs a step (p90 40 µs). One 73.5 ms gap, at the boundary between the two
passes, makes the mean span 20.01 ms. At f39ed4a the charged step was 22.88 ms.

| Kernel | Launches / step | µs / launch | ms / step |
|---|---:|---:|---:|
| `k_linear_u4_rows` (K03, windows of 3 rows) | 125.0 | 64.0 | 8.00 |
| `k_expert_line`, K06 (the trunk's W25Q2 experts, W1 and W2) | 56.0 | 82.7 | 4.63 |
| `k_linear_decode` (K03, MXFP8, one row and windows) | 93.9 | 21.7 | 2.04 |
| `k_head_screen` (K13) | 1.0 | 1,249.7 | 1.25 |
| DSA and SMQA (`k_dsa_*`, `k_smqa_*`) | 59.9 | 12.4 | 0.75 |
| `k_gdp_prep` | 32.0 | 22.9 | 0.73 |
| `k_resid_norm` | 82.9 | 5.6 | 0.47 |
| L1, the draft-head screen (`k_q2_screen`, `k_q2_select`, `k_pick`) | 5.9 | 76.7 | 0.46 |
| `k_expert_line`, K08 (the drafter's MXFP4 experts) | 4.0 | 85.0 | 0.34 |
| `k_expert_reduce` | 30.0 | 8.0 | 0.24 |
| `k_linear_u4` (the drafter's one-row INT4 linears) | 5.9 | 39.9 | 0.24 |
| `k_gdp_scan` | 32.0 | 5.9 | 0.19 |
| `k_router_gate` and `k_router_select` (K05, mostly beside the mixer) | 60.0 | 1.9 | 0.11 |
| the rest (K13's collect, order and rescore, K14, K01) | 12.0 | — | 0.09 |

Since f39ed4a the charged step has lost 3.4 ms:

- The router went from 1.04 to 0.11 ms, and K08 from 0.57 to 0.34 ms.
- The draft head went from 0.77 ms (two full calls) to L1's 0.46 ms.
- K06 went from 5.37 to 4.63 ms, and `k_linear_decode` from 2.42 to 2.04 ms.

The sections below give each change with its own measurement.

**The kernel profile** (a011a9b), `bench --suite kernels`. It syncs after every launch, so every launch
pays its fixed cost and no two launches overlap. G-D0's bandwidth clause is measured this way.

| Family | K = 0, bench prompt: ms / token | GB/s | K = 2, c1 prompt: ms / token | GB/s |
|---|---:|---:|---:|---:|
| K03 linears | 11.14 | 187.3 | 5.73 | 177.9 |
| K06 routed experts (W25Q2) | 2.52 | 161.8 | 2.47 | 178.0 |
| K08 the drafter's experts (MXFP4) | — | — | 0.16 | 188.2 |
| K13 heads | 1.22 | 208.7 | 0.83 | 187.9 |
| all decode kernels | 17.51 | | 11.05 (23.88 ms / step) | |

At 390dc3a the same profile gave K03 188.8, K06 158.7 and K13 212.1 GB/s at K = 0. At K = 2 it gave
K08 111.7 GB/s and 24.60 ms a step. Two of this work's gains cannot show here:

- the load hints do not show in this profile;
- dual stream cannot, because a sync after every launch leaves nothing to overlap.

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

**The drafter's share.** On the nsys profile at the top of this section:

- In one warm step, the window pass (eagle, KV append and attention for 3 rows) takes about 370 µs.
- Draft 0 takes 554 µs, and draft 1 takes 761 µs.
- The drafter's eagle is `[3072 × 6144]`. Its three rows do not fit one `k_linear_u4_rows<3>` launch:
  the staging is 123.5 KB against the kernel's 96 KB limit. So the window runs it as two rows
  (57 µs) and one row (60 µs), and streams the matrix twice. That is about 57 µs a step that a
  three-row kernel with less staging would save `[ESTIMATE]`.

**L1, the draft-head screen, in the step** (c1c672a). The draft head is the LM head's rows at the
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

**L2 load hints on the weight streams (G-L2)** (1d0b042). `spk_ld_weight<MODE>`
(`kernels/common.cuh`) loads a weight word in one of four modes:

| Mode | Load |
|---|---|
| 0 | `__ldg` |
| 1 | `L1::no_allocate` with `L2::256B` |
| 2 | mode 1 with an evict-first cache policy (`createpolicy`) |
| 3 | a plain load |

K03's decode kernels and K06's `k_expert_line` default to mode 2. The two Q2 screens keep mode 0, and
prefill and K08's `k_expert` are unchanged. A family's mode is a build define (`SPK_L2HINT_{K03,K06,K13,L1}`)
for A/B builds. G-D1 protocol:

| Build | Rounds | tok/s incl. TTFT | ITL p50 |
|---|---:|---|---|
| none / mode 1 / mode 2 | 4 | 95.86 / 97.08 / 97.20 | 22.02 / 21.72 / 21.68 ms |
| none / mode 2 | 5 | 95.39 / 96.96 | 22.10 / 21.75 ms |
| K03 = 2 with K06 = 1 | 5 | 96.74 | 21.78 ms |
| mode 2 on K13 and L1 as well | 5 | 96.68 | 21.80 ms |

One family at a time (3 rounds, load 2.3–4.4) was too noisy to separate the two.

**Dual stream** (b3b8fd6; ADR-013 §3, on `feat/v2-eagle3-dualstream-mxfp4s2` at 94b5fef, not on `main`). A MoE block's routed half
reads only the shortcut read, `xb`. So a step forks the runtime after K02 and runs it on a second
stream:

- **side:** K05, `latent_down`, the experts (K06) and `latent_up`;
- **origin:** the mixer, the FFN read and the shared expert's first matrix.

The join comes before the shared expert's second matrix, which adds `latent_up`. The routed buffers are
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
- **Priority and SMs** (aa39acc). nsys over 176 warm steps showed the side lane critical in every GDP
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
  | against b3b8fd6 | 4 | 104.06 → 106.34 tok/s |
- **The drafter's experts beside its attention** (7a06dff). A draft forks once its input `h` exists:
  - side: the shortcut norm, K05, `latent_down` and K08;
  - origin: the pass's attention (draft j ≥ 1), the FFN read and the shared expert's first matrix.

  `latent_up` and the second matrix follow the join. 4 rounds: 106.34 → 106.64 tok/s. Draft 1 went
  from about 904 to 841 µs. Draft 0 did not move, because both lanes stream weights at once.

G-X1 passes on every one of these builds. G-P1 and G-P2 on b3b8fd6: 1.618 s and 2.231 s.

**K08 as whole lines** (a011a9b). `k_expert_line` is generic over the format:

- An MXFP4 code line is 32 words of eight E2M1 codes, so four words make one 32-column group with an
  E8M0 scale: the quad structure of W25.
- Two MMAs walk a word.
- `fp4_pair` makes a byte's FP16 pair with one `__byte_perm` over the eight magnitudes, bit for bit
  `k_expert`'s table.
- A scale line serves sixteen code lines, and W1 skips the W25 rotation.

A window of up to four rows takes the line path when the records are line-aligned and a warp's rows end
on a scale line (`lines_fit<FMT>`); otherwise K08 stays on `k_expert`. Every route keeps its own MMAs and
sums, so a window's row is bit for bit the row alone (`tests/experts.rs`, now at NemoChonk-Nano's
geometry for K08 too).

- Timing aid, one token, ten routes: 185.6 µs a call (180.1 GB/s) against 306.5 µs (109.0 GB/s) on
  `k_expert`.
- G-D1 protocol, 4 rounds: 106.64 → 107.27 tok/s, ITL p50 19.67 → 19.57 ms.
- nsys: draft 0 went from 647 to 554 µs, and draft 1 from 841 to 761 µs. In draft 1 the attention is
  now the longer lane.

**The four builds in one run.** The binaries were built from the working trees that became these
commits; the last has a011a9b's CUDA image, byte for byte. 4 interleaved rounds at load 1.3–4.75, 2.16
tokens a step in all:

| Build | tok/s incl. TTFT | ITL p50 |
|---|---:|---:|
| b3b8fd6 (dual stream) | 104.06 | 20.22 ms |
| aa39acc (+ priority and cap) | 106.34 | 19.74 ms |
| 7a06dff (+ the drafter's fork) | 106.64 | 19.67 ms |
| a011a9b (+ K08 lines) | 107.27 | 19.57 ms |

**Tried and not kept.**

- **A fused K05** (gate and select in one launch, the last block selecting behind a ticket). It was
  slower: 33.2–33.7 µs against 29.7–29.8 µs a three-row call, host-timed.
  - `tests/router.rs` (2c62926) now holds K05 to the reference for windows of 1–8 rows, pruned and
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

**What G-D1 needs.** The gate run on a011a9b emitted 255 tokens after the first in 118 steps, 2.16
tokens a step, with a TTFT of 73.6 ms. 110 tok/s including TTFT means 2.327 s for 256 tokens. That
leaves 2.254 s for the 118 steps: 19.10 ms a step, against 19.45 ms measured (decode 111.1 tok/s). That
is 0.35 ms a step, 1.8%. Without TTFT the decode rate is already over 110.

The warm passes prefill 33 tokens. The prefix cache restores to its 64-token grid (ADR-006), which
holds 4,928 of the c1 prompt's 4,961 tokens. prod-bench's bench prompt, 5,633 tokens, leaves 1 token
past the grid, and its TTFT through HTTP is 40.1 ms (§10). That suggests most of the 73.6 ms is the
33-token prefill `[UNVERIFIED: different prompts and paths]`.

## 10. Quality, and decode through the server

All three runs went through `sparkplug serve` on port 8011 with its defaults: `--max-concurrency 8`,
`--mtp-k 2`, dual stream, one SSE chunk a step. They were measured by `prod-bench` (`tools/prod_bench`,
4c5d14a), the W25 v3 harness rebuilt against any OpenAI-compatible server.

**G-Q1, GSM8K-300** (server on 4c5d14a, the code of ba91158: before L1, the hints and dual stream).
Temperature 0, `max_tokens` 1,024, concurrency 1, the baseline harness's instruction and extraction.
Paired by idx against the baseline's per-item results:

| Items | Correct | Truncated | No extraction | Errors | Tokens | Wall | Baseline | Lost / gained | Exact McNemar p |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 300 | 290 (96.67%) | 8 | 8 | 0 | 91,525 | 869.3 s (105.3 tok/s) | 289 | 3 (100, 147, 236) / 4 (93, 106, 122, 157) | 1.0000 |

That passes: 290 ≥ 285, and p ≥ 0.05. The run was not repeated on a011a9b. The later commits are
built not to change what the trunk of this recipe computes:

- the load hints change only how weights are loaded;
- dual stream runs the same launches;
- priority and the grid cap change only which SM runs a tile;
- L1 and K08's lines change only which drafts are proposed;
- G-X1 holds K = 2's tokens to K = 0's on each of them.

Whether K = 0's tokens themselves are identical across these commits was not checked.

**Needle at 32K** (same server). This is SPEC's G-A2, an M3 gate; the task list of this work called it
G-Q2. It passed 3 of 3:

| Depth | Prompt tokens | Expected and returned |
|---|---:|---|
| 0.1 | 31,729 | `b124f029ac77` |
| 0.5 | 31,730 | `319acb94ff18` |
| 0.9 | 31,730 | `e88b231d90ac` |

**G-Q2** as SPEC defines it (`spark-real-bench`, 30 tasks, paired against the baseline's median of three
runs) has not been run. The baseline has never been measured with that harness (ROADMAP.md §8), so the
gate cannot be judged yet.

**Decode, c1, c4 and c8** (server: the release build of a011a9b; host load about 1–2). prod-bench's W25
v3 protocol:

- the bench prompt (suite prompt 2, 5,633 prompt tokens, 99.98% cached in the warm passes);
- 256 tokens with `ignore_eos`;
- one warm-up pass and 5 warm passes, seeds 42–46, settings interleaved.

Every setting was conformant:

| Setting | Decode tok/s, aggregate | tok/s incl. TTFT | Per stream | TTFT p50 / p95 | ITL p50 / p95 / p99 | TPOT | Tokens / chunk |
|---|---:|---:|---:|---:|---:|---:|---:|
| c1, T = 0 | 105.32 ± 0.16 | 103.99 ± 0.13 | 105.3 | 40.1 / 41.8 ms | 19.52 / 20.34 / 20.75 ms | 9.50 ms | 2.05 |
| c4, T = 0 | 67.31 ± 0.16 | 67.31 ± 0.13 | 16.8 | 116.2 / 180.1 ms | 59.40 / 60.16 / 60.82 ms | 59.01 ms | 1.01 |
| c8, T = 0 | 67.18 ± 0.17 | 67.24 ± 0.12 | 8.4 | 218.9 / 341.8 ms | 118.88 / 119.99 / 122.31 ms | 118.26 ms | 1.00 |

At c1 the MTP acceptance was 52.63%, at 2.05 tokens a chunk. An earlier run had the same CUDA image (a
build of the working tree that became a011a9b) at a busier host. It gave 100.48, 65.34 and 65.32 tok/s
incl. TTFT, with a c1 TTFT p50 of 41.5 ms. Above B = 2 the engine runs K = 0 (the MTP
policy, `mtp_k_for_batch`). The CUDA backend has no per-batch-size step graph (item 3b), so a tick runs
one B = 1 step per decoding slot. The aggregate at c4 and c8, about 67 tok/s, is therefore close to
the K = 0 single-stream rate (70.0 decode tok/s in-process, §1).

For context only, the W25 v3 study's vLLM baseline made 92.94 / 180.69 / 237.96 tok/s at c1 / c4 / c8.
Its `measure()` differs: stream i sends suite prompt i, without `ignore_eos`, non-streaming, the mean of
two warm passes. So these are not a control; prod-bench's own rule is to measure both sides in one
session. Batched decode is what c4 and c8 still miss.

## 11. What is owed, in order

1. **G-D1: 0.35 ms a K = 2 step** (§9, "What G-D1 needs"), or a shorter TTFT together with a smaller
   step. In order of expected gain per unit of work `[ESTIMATE]`:
   - **The 64-token restore grid.** The c1 prompt's warm passes prefill 33 tokens past the grid, and
     its TTFT is 73.6 ms. A prompt-end checkpoint off the grid would make the warm TTFT about that of a
     1-token prefill: 40.1 ms through HTTP on prod-bench's prompt. At 19.45 ms a step that alone would
     give about 109.6 tok/s `[ESTIMATE: 256 ÷ (40.1 ms + 118 × 19.45 ms)]`. It changes the state
     pool's 64-token checkpoint grid (ADR-006, `GridBitmap`), so it needs an ADR first.
   - **The drafter's eagle as one three-row launch**: about 57 µs a step (§9). It needs a
     `k_linear_u4_rows<3>` whose staging fits 96 KB at K = 6,144, for example by staging half of K
     at a time.
   - **Bandwidth in the trunk.** `k_linear_u4_rows` (8.00 ms) and K06 (4.63 ms) are 65% of the
     charged step. They share DRAM under dual stream, so a gain in one moves the other. At 225 GB/s, the
     2.67 GB a step they stream would take 11.9 ms against the 12.6 ms charged now: about 0.7 ms
     `[ESTIMATE: f39ed4a's byte counts, 1.72 + 0.95 GB a step]`.
   - **The draft passes' lanes.** In draft 1 the attention lane is now the longer one. Favouring it
     measured worse (§9), so what is left is shortening the attention's chain of small launches.

   L2, L3 and L4 are still not in the step (SPEC §4.5: −0.13, −0.19, −0.19 ms). If G-D1 still fails
   after that, the roadmap's decision applies (ROADMAP.md §5): L6 or L7, through G-Q1 and G-Q2.
2. **Item 3b**: graphs per batch size. Until they exist, c4 and c8 run one B = 1 step per slot, about
   67 tok/s aggregate (§10), against the study's 180.69 and 237.96.
3. **G-Q2**: the baseline's three `spark-real-bench` runs, then sparkplug's run (ROADMAP.md §8).
4. **G-D0's bandwidth clause** (§1). It is measured with a sync after every launch, so it charges each
   launch's fixed cost. Meeting the clause, or deciding to measure it differently, needs a decision
   recorded as an ADR.
5. **Q-8**: which acceptance rate judges G-D1. The c1 prompt commits 2.16 tokens a step, the bench
   prompt about 1.75, and prod-bench's bench prompt 2.05 a chunk.

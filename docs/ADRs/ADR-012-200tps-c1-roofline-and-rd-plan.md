# ADR-012: 200 tok/s at c1 — the GB10 roofline and the R&D plan

**Status:** proposed (2026-12-21). Version 2 research plan, [ROADMAP.md](../ROADMAP.md) §11 track 5. It
orders experiments and sets their gates; it changes no version 1 interface, and nothing in it starts
before the gate named as its prerequisite. Tags as in [GLOSSARY.md](../GLOSSARY.md). Three of them carry
the argument:

- `[ROOFLINE]` — streamed bytes ÷ a bandwidth, and nothing else. An upper bound, not a forecast. New
  with this ADR.
- `[ESTIMATE]` — the step model of [SPEC.md](../SPEC.md) §4.1 (launch cost, and exchanges under TP = 2)
  and, where stated, an acceptance model. A projection.
- `[PUBLISHED: source]` — read from a public document on 2026-12-21, not checked on Spark A.

**No number in this document is a measurement of 200 tok/s.** Every projection is produced by
`python3 -I tools/roofline_200tps.py`, which first reproduces the figures of SPEC.md §4, CUDA_KERNELS.md
§4, [ADR-009](ADR-009-tp2-connectx7-gpu-rdma.md), [ADR-010](ADR-010-exl3-trellis-quantization.md) and
[V2_IDEAS.md](../V2_IDEAS.md) §3.6 and §5.3, and refuses to print if one of them moves. "Table n" below
is that tool's table n; its table 21 lists the figures quoted in prose. The only measurements it holds
are M1's, quoted from [M1_NOTES.md](../M1_NOTES.md). (2026-12-23: of ADR-009 the tool reproduces the figures as first
written, and says so. It holds the 12.31 ms and 174.1 tok/s of the revised ADR-009 too, and makes no table from them.)

**200 tok/s at c1 is adopted as the research target of version 2** (gate G-200), for the model the
brief calls "Mistral 5 Nano 95B-A7B" — NemoChonk-Nano — and for dense models. The roofline says three
things, and the plan follows from them:

1. **One Spark cannot reach it with the drafter the checkpoint ships.** With every byte lever of this
   document at its estimate the best chain is 129–136 tok/s `[ESTIMATE]`; with no residual at all, at the
   measured DRAM bound, 143–150 `[ROOFLINE]`. Bytes are not the missing factor. Tokens per step are.
2. **One Spark needs a drafter that does not exist yet**: one pass per step and a per-position acceptance
   of ≥ 0.84 on lossless levers, ≥ 0.79 with every lossy lever `[ESTIMATE]`. The shipped MTP block
   measures 0.65 and 0.62 in the baseline `[STUDY §3.2]`.
3. **Two Sparks at TP = 2 are on the line with much less**: 179–188 tok/s on lossless levers with the
   shipped drafter, 200 with a drafter 6 to 9 points better, or with the lossy stack `[ESTIMATE]`.

So the plan is: measure the inputs the model guesses (on the CPU, now), take the kernels to the bandwidth
bound (the clause of M1's gate G-D0 that is still open), then test levers in the order of tok/s per unit
of risk, each behind a go/no-go threshold written here before the experiment runs. The plan ends with a
written rule for when one Spark is declared at its limit.

## Context

**Where the engine is** (`main` at `ebdbb79`, 2026-12-21). Exact decode (K = 0, eager, full head) runs
at **60.9 tok/s**: a 16.4 ms step that streams 3,135.3 MB, an effective bandwidth of 190.9 GB/s
`[MEASURED: M1_NOTES.md §1, §3, Spark A]`. Gate G-D0 passes on tok/s; its bandwidth clause — K03, K06
and K13 at ≥ 200 GB/s — is not met: in the kernel profile K03 streams at 188.9 GB/s, K06 at 149.0 and
K13 at 224.0, against a DRAM bound of 233. Cold prefill passes G-P1 and G-P2 at 3,515–3,520 tok/s.

M2 exists in parts, and **no step with K > 0 and no graph replay has been timed on the device**:

- The drafter program, windows of 1 + K rows, verification and the Q2 screen run on the reference
  backend ([M2_CPU_NOTES.md](../M2_CPU_NOTES.md)). The drafter was written from the documents, not
  transcribed from the baseline: its acceptance on the real model is unmeasured, and P-12 and G-X1 are
  owed. Every acceptance figure below is the baseline's.
- The step-graph table, its glue kernels and levers L1–L4 are built and tested one kernel at a time
  ([M2_STEPGRAPH_NOTES.md](../M2_STEPGRAPH_NOTES.md)); the engine does not drive them yet. L4 as built
  fuses launcher calls (396 → 324 in an M1 step), not kernels.
- K is at most 2: `ArchSpec::max_k` follows the four entries of the GDP state ring. A control block
  carries at most 7 drafts.

M2 on the device waits for M1's exit ([ROADMAP.md](../ROADMAP.md), status table). This ADR does not
change that order: it says what is worth building after it.

**Since then** ([M2_NOTES.md](../M2_NOTES.md) §1, §2, §12): M2 runs on the device and passes G-X1 and G-D1, with
118.2 tok/s at K = 2 and 72.4 decode tok/s at K = 0 `[MEASURED]`. The engine replays a CUDA graph for each step
shape, L1 and L3 are in the step and L2 and L4 are not, and `--mtp-k` goes up to 7. "Today" in this document is
2026-12-21.

**2026-12-23:** the TP = 2 figures here, and those that `tools/roofline_200tps.py` checks itself against, follow
ADR-009 as first written: 12.18 ms and 175.9 tok/s for c1 at K = 2. ADR-009 as revised has 12.31 ms and 174.1 tok/s
with the launch order of TP = 1, and 11.68 ms and 183.5 tok/s with a better one `[ESTIMATE]`.

**What is specified.** K = 2 with the MTP block: 4,049.7 MB, 526 launches, 19.31 ms, **111.0 tok/s** at
225 GB/s `[ESTIMATE: SPEC.md §4.3]`; 116.0 with levers L1–L4. [ADR-009](ADR-009-tp2-connectx7-gpu-rdma.md)
projects 175.9 for TP = 2, and [ADR-010](ADR-010-exl3-trellis-quantization.md) 113.2 for routed experts
at `exl3-2.0`. [V2_IDEAS.md](../V2_IDEAS.md) §3.6 stacks the levers that have a document — L6,
`exl3-2.0`, L8 — to 127.5 on one Spark and 197.8 on two. It is a catalog, ranked one idea at a time at
the K = 2 reference point. Three things are in none of these documents: a target that ties the
projections together, the shape of speculation beyond K = 2, and the byte levers of the MoE path that
are not quantization. Dense models appear in V2_IDEAS §5.3 at K = 0 only.

**The identity.** A decode step streams `S` bytes, takes `T` seconds and emits `mean_a` tokens (the one
sampled from the trunk plus the accepted drafts). With the effective bandwidth `BW_eff = S ÷ T` of
[GLOSSARY.md](../GLOSSARY.md):

```
tok/s = mean_a ÷ T = (BW_eff ÷ S) × mean_a            exact, by definition
T     = S ÷ BW + launches × 2.5 µs + x                the step model, SPEC.md §4.1
```

Three quantities, three families of levers, and one coupling:

- `BW_eff` is bounded by the memory system: 233 GB/s measured for device allocations, 225 used for
  planning, 273 the peak that has never been observed. "Zero-bubble" work moves `BW_eff` towards 233. It
  cannot pass it.
- `S` is what byte levers remove.
- `mean_a` is what speculation adds — **and in a MoE model it adds to `S`**: every verified row routes to
  its own experts. In a dense model a row adds no weight bytes. That coupling is why the two runtime
  profiles of [ADR-011](ADR-011-dual-runtime-profiles-moe-dense.md) speculate differently.

**The budget** (table 1). At 200 tok/s a step may stream `BW_eff ÷ 200` bytes per emitted token:

| Effective bandwidth of the whole step | GB/s | MB per emitted token `[ROOFLINE]` |
|---|---:|---:|
| M1 as measured: 3,135.3 MB in 16.42 ms `[MEASURED: M1_NOTES.md §3]` | 190.9 | 954.7 |
| the K = 2 design (4,049.7 MB in 19.31 ms) | 209.7 | 1,048.4 |
| practical bandwidth, no residual | 225.0 | 1,125.0 |
| measured DRAM bound, no residual | 233.0 | 1,165.0 |
| peak, never observed | 273.0 | 1,365.0 |

The K = 2 design spends 1,889.7 MB per emitted token. **A factor of 1.80 is missing**, 1.72 after L1–L4.

## The roofline

Bandwidth is 225 GB/s unless a row says otherwise. Acceptance models: *live* is the baseline's measured
65.01% at the first draft position and 62.14% at the second given the first `[STUDY §3.2]`; *bench* is
the 57.14% of the step model split the same way. Positions beyond the second are assumed to keep the
second's rate `[ASSUMPTION]` — the checkpoint's `mtp.depth` is 3, the baseline runs K = 2, and nobody
has measured a third position. *p* is a constant per-position acceptance.

### 1. Where NemoChonk-Nano stands (table 2)

| Configuration | MB per step (per rank) | Step ms | tok/s | × missing |
|---|---:|---:|---:|---:|
| M1 as measured, K = 0, eager `[MEASURED: M1_NOTES.md §3]` | 3,135.3 | 16.42 | 60.9 | 3.28 |
| K = 0 as specified `[ESTIMATE]` | 3,135.3 | 15.14 | 66.1 | 3.03 |
| K = 2 as specified `[ESTIMATE]` | 4,049.7 | 19.31 | 111.0 | 1.80 |
| K = 2, L1–L4 `[ESTIMATE]` | 3,903.6 | 18.47 | 116.0 | 1.72 |
| K = 2, L1–L4, no residual at 233 GB/s `[ROOFLINE]` | 3,903.6 | 16.75 | 127.9 | 1.56 |
| K = 2, lever stack of V2_IDEAS §3.6 (L1–L4, L6, `exl3-2.0`, L8 at 3.5 bits) `[ESTIMATE]` | 3,530.4 | 16.82 | 127.4 | 1.57 |
| TP = 2, K = 2 as specified `[ESTIMATE]` | 2,147.6 | 12.18 | 175.9 | 1.14 |
| TP = 2, K = 2, L1–L4 `[ESTIMATE]` | 2,074.6 | 11.67 | 183.7 | 1.09 |
| TP = 2, K = 2, lever stack of V2_IDEAS §3.6 `[ESTIMATE]` | 1,888.0 | 10.84 | 197.7 | 1.01 |

V2_IDEAS §3.6 prints 127.5 and 197.8 for its stack; the tool's bytes are 0.9 MB of 3,530 away from its.
If the K = 2 step ran at M1's effective bandwidth it would emit 101.0 tok/s `[ESTIMATE: 4,049.7 MB ÷
190.9 GB/s]`: above the baseline's 92.94 and below G-D1's 110. Every row under the first presupposes
G-D1, and nothing with K > 0 has been timed.

### 2. What a verified row costs (tables 3 and 5)

A window is a draft tree: the last emitted token and N draft tokens, 1 + N rows, the longest path K
drafts long. A chain has N = K. With π(n) the probability that the whole path to node n is accepted,
`mean_a = 1 + Σ π(n)`. Adding a node that costs the step `t(n)` — its streamed bytes ÷ bandwidth, plus
its launches — raises tok/s if and only if

```
π(n) > t(n) ÷ (T ÷ mean_a)          the marginal-row rule
```

— the path probability must exceed the row's time divided by the time the step already spends per
emitted token. The bar rises as the engine gets faster: the K = 2 design spends 8.6 ms per emitted
token, 200 tok/s spends 5 ms, which is 1,125 MB at 225 GB/s. A row that pays at 116 tok/s can cost
tok/s at 200.

| Rows | New routed experts MB | Row MB | π needed at 200 tok/s | with its own MTP pass (125.1 MB) | if 50% co-routed | if 80% co-routed |
|---|---:|---:|---:|---:|---:|---:|
| 1 → 2 | 365.3 | 378.6 | 0.34 | 0.45 | 0.19 | 0.08 |
| 2 → 3 | 333.2 | 346.5 | 0.31 | 0.42 | 0.19 | 0.08 |
| 3 → 4 | 303.9 | 317.2 | 0.28 | 0.39 | 0.19 | 0.08 |
| 8 → 9 | 191.9 | 205.2 | 0.18 | 0.29 | 0.19 | 0.08 |

`[ESTIMATE: one Spark, L1–L4, bytes only; routed experts by the occupancy model of STUDY §2.3,
distinct(M) = 92 × (1 − e^(−8.46 M ÷ 92)), which the study calls its weakest input]`. "Co-routed" is the
share of a row's routes that are already in the window. The shipped drafter's two drafts have π = 0.65
and 0.40 `[STUDY §3.2]`: at 200 tok/s the second would no longer pay for its row and its drafter pass.

Chains with the MTP block run once per draft token:

| K | Rows | Streamed MB | Step ms, one Spark | mean_a needed for 200 | Step ms, TP = 2 | mean_a needed | mean_a delivered: live | bench | p = 0.75 | p = 0.85 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 2,922.6 | 14.02 | 2.80 | 9.04 | 1.81 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 3 | 3,903.6 | 18.47 | 3.69 | 11.67 | 2.33 | 2.05 | 2.14 | 2.31 | 2.57 |
| 3 | 4 | 4,348.8 | 20.50 | 4.10 | 12.88 | 2.58 | 2.31 | 2.41 | 2.73 | 3.19 |
| 4 | 5 | 4,767.4 | 22.41 | 4.48 | 14.04 | 2.81 | 2.46 | 2.58 | 3.05 | 3.71 |
| 6 | 7 | 5,533.5 | 25.91 | 5.18 | 16.19 | 3.24 | 2.62 | 2.75 | 3.47 | 4.53 |
| 8 | 9 | 6,218.4 | 29.05 | 5.81 | 18.16 | 3.63 | 2.68 | 2.82 | 3.70 | 5.12 |

`[ESTIMATE: L1–L4]`. On one Spark the needed mean_a grows faster with K than any chain of the shipped
drafter delivers: its ceiling is 1 + 0.6501 ÷ (1 − 0.6214) = 2.72 tokens per step, and K = 0 already
needs 2.80. The shipped drafter's best chain is K = 3: 112.4 tok/s live against 111.2 at K = 2.

### 3. What 200 tok/s asks of a drafter (tables 7, 9, 11, 12)

Three kinds of drafter, by what a draft token streams:

- **MTP run K times** — a chain; each draft token is one pass of the MTP block, 125.1 MB with levers L1
  and L2 (176.5 MB without). The shipped design, and the cost shape of EAGLE-style drafters.
- **One pass** — one pass of a block of the MTP block's shape over K rows drafts all K tokens: 177.8 MB
  at K = 4, 243.7 at K = 8, 289.9 at K = 11 (table 10; the growth is the drafter's own routed experts).
  The weight-stationary form of drafting, and the cost shape of block-diffusion drafters.
- **Drafts that stream no weights** — prompt or suffix-tree lookup on the CPU.

The per-position acceptance each needs for 200 tok/s at its best K `[ESTIMATE]`:

| Levers | Machines | MTP run K times | one pass | no weights |
|---|---|---:|---:|---:|
| L1–L4 | one Spark | 0.883 (K = 10) | 0.844 (K = 10) | 0.831 (K = 10) |
| L1–L4 | TP = 2 | 0.707 (K = 4) | 0.663 (K = 4) | 0.640 (K = 4) |
| + L6, `exl3-2.0`, L8 at 3.5 bits | one Spark | 0.858 (K = 8) | 0.813 (K = 8) | 0.796 (K = 8) |
| + L6, `exl3-2.0`, L8 at 3.5 bits | TP = 2 | 0.660 (K = 3) | 0.616 (K = 4) | 0.588 (K = 3) |
| + hybrid 1.75 bits, dead units, L2 cache pin | one Spark | 0.842 (K = 7) | 0.794 (K = 8) | 0.775 (K = 7) |
| + hybrid 1.75 bits, dead units, L2 cache pin | TP = 2 | 0.639 (K = 3) | 0.595 (K = 4) | 0.564 (K = 3) |

And what each acceptance model delivers, tok/s at its best K `[ESTIMATE]`:

| Levers | Machines | MTP live | MTP bench | chained p = 0.75 | chained p = 0.85 | one pass p = 0.75 | one pass p = 0.85 |
|---|---|---:|---:|---:|---:|---:|---:|
| L1–L4 | one Spark | 112.4 | 117.8 | 136.1 | 176.4 | 149.2 | **205.5** (K = 11) |
| L1–L4 | TP = 2 | 178.9 | 187.5 | **217.3** (K = 4) | 282.0 | 241.3 | 332.8 |
| + L6, `exl3-2.0`, L8 at 3.5 bits | one Spark | 124.1 | 130.0 | 150.5 | 194.8 | 167.1 | 229.8 |
| + L6, `exl3-2.0`, L8 at 3.5 bits | TP = 2 | 193.4 | **202.6** (K = 3) | 235.3 | 305.3 | 264.2 | 364.1 |
| + hybrid 1.75 bits, dead units, L2 cache pin | one Spark | 129.3 | 135.5 | 157.7 | **205.2** (K = 8) | 176.8 | 245.8 |
| + hybrid 1.75 bits, dead units, L2 cache pin | TP = 2 | 199.7 | 209.2 | 244.3 | 317.8 | 276.2 | 383.8 |

Two qualifications that belong next to the bold figures:

- **A real one-pass drafter is bigger than one block.** The published one has five blocks. At twice the
  bytes the one-Spark figure is 196.4, at three times 188.2 (table 11), and the acceptance 200 tok/s
  needs on lossless levers moves from 0.844 to 0.854 and 0.864 `[ESTIMATE]`.
- **Windows of more than 8 rows need a kernel that does not exist.** A decode kernel holds one 8-row
  activation operand; 9 to 16 rows are two launches, and the weights would be streamed twice. Every
  K ≥ 8 above assumes a two-operand variant that streams them once `[ASSUMPTION]`. Held to K ≤ 7 the
  bold one-Spark figure is 199.5 instead of 205.5; at p = 0.90 it is 234.3 instead of 267.9
  `[ESTIMATE: table 12]`. One operand costs 3% until a drafter passes p = 0.85. (Built since for batches: K03
  streams its weights once for up to 32 rows of several streams, `k03_batch.cu`. A window still has at most 8
  rows, `WindowLimits::MAX_ROWS`.)

**Published anchors**, with the constant p that reproduces each acceptance length (table 17):

| Source `[PUBLISHED]` | Target | Tokens per cycle | ≈ constant p |
|---|---|---:|---:|
| EAGLE-3, arXiv 2503.01840v3, Table 1, T = 0 | Llama-3.1-8B | 6.23 | 0.905 (path of 8) |
| EAGLE-3 with a tree of 60, as rerun in arXiv 2602.06036v1, Table 1 | Qwen3-8B | 3.40 | 0.721 (path of 8) |
| DFlash, arXiv 2602.06036v1, Table 1, mean of seven tasks | Qwen3-8B | 6.49 | 0.860 (block of 16) |
| DFlash, same table, MT-Bench | Qwen3-8B | 4.24 | 0.768 |
| DFlash, same paper, Table 3, LiveCodeBench | Qwen3-Coder-30B-A3B (MoE) | 6.42 | 0.858 |
| SuffixDecoding, arXiv 2411.04975v2 | agentic SQL / SWE-Bench | 6.3 / 7.8 accepted | — |

They are other models, at FP16, on other machines, and the two papers put EAGLE-3 at 6.23 and at 3.40
tokens per cycle on two dense targets of the same size. They show that p = 0.77 to 0.86 has been reached
by a one-pass drafter, including on one MoE target for code. They do not show it for NemoChonk-Nano.

### 4. Byte levers on the MoE path (table 6)

One at a time, on top of L1–L4, one Spark:

| Lever | Δ MB at K = 2 | Δ tok/s | Δ MB at K = 6 | Δ tok/s | Changes emitted tokens |
|---|---:|---:|---:|---:|---|
| Co-routing bound: every row routes like row 0 `[ROOFLINE]` | −698.5 | +20.2% | −1,763.1 | +43.4% | yes |
| Routed experts at trellis 1.5 bits (1.5749 bpw) `[ESTIMATE]` | −329.7 | +8.6% | −649.2 | +12.5% | yes |
| Routed experts hybrid, half the traffic at 1.5 and half at 2.0 bits (1.8249 bpw) `[ESTIMATE]` | −207.6 | +5.3% | −408.8 | +7.5% | yes |
| L6: mean active k 8.46 → 7.0 `[ESTIMATE]` | −168.7 | +4.2% | −281.3 | +5.1% | yes |
| L8 at trellis 3.5 bits: shared experts and dense MLPs `[ESTIMATE]` | −132.1 | +3.3% | −132.1 | +2.3% | yes |
| LM-head screen at half its bytes, exact rescore `[ESTIMATE]` | −125.8 | +3.1% | −125.8 | +2.2% | no, if the screen stays exact |
| Routed experts at trellis 2.0 bits (2.0749 bpw) `[ESTIMATE]` | −85.5 | +2.1% | −168.4 | +3.0% | yes |
| L2 cache holds its whole size in hot bytes `[ROOFLINE]` | −25.2 | +0.6% | −25.2 | +0.4% | no |
| Dead hidden units removed: 1.95% of routed-expert bytes `[ESTIMATE]` | −21.4 | +0.5% | −42.2 | +0.7% | against W25, yes |
| L2 cache holds 75% of its size `[ESTIMATE]` | −18.9 | +0.5% | −18.9 | +0.3% | no |

Three of these need their facts stated.

**Dead hidden units.** A hidden unit of a routed expert is dead when its `w2` column is all zero: it
contributes nothing to the output, so its `w1` row need never be read either. A sample of the checkpoint
— 64 evenly spaced experts in each of the 28 latent MoEs, 1,792 of 14,336 — finds **1,248,176 dead
units when scaled to all experts, 2.126% of 58,720,256, and 93.6% of them in the first eight latent
MoE blocks** (blocks 3, 4, 5, 7, 8, 9, 10 and 12) `[MEASURED: tools/dead_units.py --per-block 64,
2026-12-21, Spark A, checkpoint read-only]`. Block 3 alone has 18.56% of its units dead, up to 3,101 of
4,096 in one expert. No `w1` row is all zero. This confirms the brief's "1.27 M dead neurons, 94% in the
first 8 MoE layers" to within the sample. What it is worth is smaller than the count suggests: removable
in whole tiles (16-row tiles of `w1`, 64-column groups of `w2`, live units permuted first) are 1.954% of
routed-expert bytes — 6.503% in those eight blocks, 0.135% in the other twenty. In W25's rotated basis
a zero column is not a stored zero, so nothing is removable without re-encoding the expert.

**L2 cache.** It holds 25,165,824 bytes `[MEASURED: CUDA_KERNELS.md §1.1]`; a K = 2 step streams 155
times that. Fourteen routed experts fit, or eight router gates of 28. The bound is 0.6% `[ROOFLINE]`.

**The head.** The trunk's head is already two-stage: a Q2 screen over the whole vocabulary, 251.7 MB
once per window whatever its rows, then an exact INT4 rescore of the candidate tiles. Lever L1 gives the
draft head the screen alone. What is left is the screen's own size: removing it entirely would be +6.4%
`[ESTIMATE]`.

### 5. The trunk per block, and 300 µs (tables 18 and 19)

Mean over the 40 blocks, head and drafter excluded:

| Configuration | MB per block | Streaming µs | Launches and exchanges µs | µs per block | GB/s a rank needs for 300 µs with no residual |
|---|---:|---:|---:|---:|---:|
| M1 as measured, K = 0 `[ESTIMATE: (16.42 − 2.08) ms ÷ 40, M1_NOTES.md §3]` | 66.7 | — | — | 359 | — |
| K = 0 as specified, 233 GB/s `[ESTIMATE]` | 66.7 | 286.5 | 29.8 | 316.2 | 222.5 |
| K = 2, L1–L4, 225 GB/s `[ESTIMATE]` | 85.0 | 377.6 | 25.4 | 403.0 | 283.2 |
| K = 2, L1–L4, 233 GB/s `[ESTIMATE]` | 85.0 | 364.6 | 25.4 | 390.0 | 283.2 |
| K = 4, L1–L4, 225 GB/s `[ESTIMATE]` | 100.2 | 445.5 | 25.4 | 470.9 | 334.1 |
| K = 2, every byte lever, 225 GB/s `[ESTIMATE]` | 72.2 | 320.9 | 25.4 | 346.3 | 240.7 |
| K = 2, L1–L4, TP = 2, 225 GB/s `[ESTIMATE]` | 85.0 | 201.1 | 55.6 | 256.6 | 150.8 |
| K = 4, L1–L4, TP = 2, 225 GB/s `[ESTIMATE]` | 100.2 | 236.0 | 59.5 | 295.5 | 177.0 |

**≤ 300 µs per block is a different target in each regime.**

- **K = 0 on one Spark: reachable, and it is the zero-bubble test.** It needs 222.5 GB/s over the trunk
  with nothing left over — 13.5 µs per block for twelve launches at the DRAM bound. Passing it means exact
  decode at ≥ 71 tok/s `[ESTIMATE: 40 × 300 µs + the full head at 233 GB/s]`, against 60.9 measured, which
  is 359 µs per block.
- **K ≥ 2 on one Spark: below the physical floor.** A three-row window streams 85.0 MB per block; 300 µs
  would need 283.2 GB/s, more than the 273 GB/s peak of the memory system. With every byte lever it would
  need 240.7 GB/s, more than has ever been measured. The floor is 364.6 µs at 233 GB/s `[ROOFLINE]`.
- **TP = 2: reachable up to K = 4**, exchanges included.

And 300 µs per block would not be enough by itself: if every block took 300 µs whatever the window, a
K = 2 step would be 14.36 ms and 200 tok/s would still need mean_a = 2.87 `[ESTIMATE: table 19]`; the
shipped drafter delivers 2.05 to 2.14.

### 6. Dense models (tables 15, 16, 17)

A dense model has no routed experts: a verified row adds activations and KV rows, not weight bytes. The
whole model is read by every step, so the roofline is a statement about size:

| mean_a | MB a step may stream at 200 tok/s `[ROOFLINE: 225 GB/s, 330 launches]` | ≈ parameters at 4.625 bpw, no KV rows, no drafter |
|---:|---:|---:|
| 1 | 939.4 | 1.6 × 10⁹ |
| 3 | 3,189.4 | 5.5 × 10⁹ |
| 5 | 5,439.4 | 9.4 × 10⁹ |
| 6.5 | 7,126.9 | 12.3 × 10⁹ |

| Model (INT4-g32, Q2 screen, BF16 KV rows) `[ESTIMATE]` | Context | MB per step | tok/s at K = 0 | mean_a needed: free drafts | chained, K = 8 | one pass, K = 12 | one pass, K = 12, TP = 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B | 5,633 | 4,937.4 | 43.9 | 4.55 | 6.67 | 5.29 | 3.09 |
| Llama-3.1-8B | 32,768 | 8,494.1 | 25.9 | 7.72 | 9.83 | 8.45 | 4.67 |
| Llama-3.3-70B | 5,633 | 41,747.4 | 5.3 | 37.51 | 43.41 | 40.03 | 21.66 |

- A chained drafter pays one of its blocks and one screen of the head per draft token: its bytes grow
  with K, and the needed mean_a grows with them. A one-pass drafter of five blocks pays once.
- With the published acceptance lengths costed on this machine, a model of Llama-3.1-8B's size at 5,633
  tokens of context would run at 186.9 tok/s with a chained drafter of 6.23 tokens per cycle and at 245.5
  with a one-pass drafter of 6.49; at MT-Bench's 4.24, 160.4 `[ESTIMATE: table 17]`.
- KV rows are bytes too: at 32,768 tokens of context the same model needs mean_a = 7.72 before any
  drafter cost. NemoChonk-Nano's DSA mixers read 2,048 selected rows whatever the context; a dense model
  whose mixers read every KV row does not have that property.
- A 70 B dense model is out of reach on any number of Sparks this project considers.

A window's tensor-core work is not the limit up to 16 rows: 16 rows of NemoChonk-Nano are 4.88 ms of
work at the baseline's average prefill rate and 2.23 ms at the 3.5 × 10¹³ MAC/s K04 reaches in
sparkplug's prefill `[MEASURED: M1_NOTES.md §7]`, inside a step of more than 25 ms `[ESTIMATE: table 20]`.
The limit is the kernel: see G-W8 below.

### 7. One Spark's limit, and two Sparks (table 14)

Ceilings: bytes ÷ 233 GB/s, no launch cost, no exchange cost, best K `[ROOFLINE]`:

| Levers | Machines | MTP live | MTP bench | one pass, p = 0.75 | one pass, p = 0.85 |
|---|---|---:|---:|---:|---:|
| L1–L4 | one Spark | 123.5 | 129.4 | 162.2 | 221.4 |
| L1–L4 | TP = 2 | 232.7 | 243.8 | 307.2 | 420.3 |
| + L6, `exl3-2.0`, L8 at 3.5 bits | one Spark | 137.1 | 143.6 | 182.5 | 249.0 |
| + hybrid 1.75 bits, dead units, L2 cache pin | one Spark | 143.4 | 150.2 | 193.8 | 266.9 |
| + hybrid 1.75 bits, dead units, L2 cache pin | TP = 2 | 267.7 | 280.4 | 363.7 | 501.5 |

- **With the shipped drafter one Spark's ceiling is 143–150 tok/s.** Even at the 273 GB/s peak, never
  observed, with no residual and every lossy lever, it is 168–176 `[ROOFLINE: 143.4 and 150.2 × 273 ÷
  233]`. No execution work changes this.
- **TP = 2 with the shipped drafter has a ceiling above 200 on lossless levers** (232.7–243.8) and an
  estimate below it (178.9–187.5). The difference is 2.62 ms of launches and exchanges in a
  12.88 ms step at K = 3; 200 tok/s needs 31% of it removed at bench acceptance, 52% at live
  `[ESTIMATE]`.

### 8. Sensitivity (table 13)

tok/s, K held; every cell `[ESTIMATE]`.

| If… | one Spark, L1–L4, one pass, p = 0.85, K = 11 | TP = 2, L1–L4, MTP bench, K = 3 | TP = 2, V2_IDEAS stack, MTP bench, K = 3 |
|---|---:|---:|---:|
| as modelled | 205.5 | 187.5 | 202.6 |
| streaming and launches together at 190.9 GB/s, the effective bandwidth of M1's exact decode step `[MEASURED]` | 181.4 | 178.4 | 194.6 |
| weight kernels hold 190 GB/s for more than one row, as the FP16 INT4 path measures today | 174.6 | 163.5 | 177.1 |
| conservative bandwidth, 200 GB/s | 183.5 | 170.5 | 184.6 |
| the measured DRAM bound, 233 GB/s | 212.5 | 192.7 | 208.1 |
| a launch costs 5 µs inside the graph | 197.8 | 171.8 | 184.4 |
| rows of a window share no routed expert | 156.1 | 179.0 | 196.1 |
| the drafter streams twice the bytes | 196.4 | 176.1 | 189.3 |
| acceptance 5 points lower at every position | 167.3 | 174.1 | 188.1 |
| an exchange costs 27 µs: three times ADR-009's 8.7 µs, plus its 1 µs of skew | 205.5 | 162.2 | 173.4 |

Each unfavourable row, alone, takes every configuration it applies to under 200 tok/s. The one-Spark
route is most exposed to acceptance and to the occupancy model; the two-Spark route to launch and
exchange cost. The second row applies today's measurement to a whole step: if a K > 0 step streamed no
better than M1's exact decode does, all three configurations would miss the target.

## Considered options

| Option | Why not |
|---|---|
| Keep 110 tok/s (G-D1) as the only target | ADR-009, ADR-010 and V2_IDEAS already project past it; without one roofline every lever is argued alone, and tokens per step, the largest missing factor on one Spark, is argued nowhere |
| Make 200 tok/s a one-Spark gate of a milestone now | it depends on a drafter nobody has trained; a gate that cannot be scheduled is a wish |
| Reach it with byte levers on one Spark | 129–136 tok/s with all of them `[ESTIMATE]`; ceiling 143–150 `[ROOFLINE]` |
| Reach it with a longer chain of the shipped MTP block | its chain delivers at most 2.72 tokens per step; one Spark needs 3.69 at K = 2 and more at every larger K `[ESTIMATE]` |
| Reach it with TP = 2 alone | 179–188 on lossless levers `[ESTIMATE]`: one more thing is needed, and ADR-009's own rule puts all of it after G-D1 |
| Wide draft trees as the speculation shape of both runtime profiles | on the MoE path a row costs 205 to 379 MB and pays only above π = 0.18 to 0.34 `[ESTIMATE]`; a published 60-node tree is 60 rows |
| Spend first on the largest byte bound, co-routing (+20% to +43% `[ROOFLINE]`) | it changes emitted tokens by construction, and the overlap it relies on has never been measured |
| **A staged programme on one roofline: measure the guessed inputs first, each lever behind a threshold fixed in advance, and a written rule for leaving one Spark** | **chosen** |

## Decision details

**The target** `[GATE]`.

| Gate | Passes when |
|---|---|
| **G-200** | decode at c1 ≥ 200 tok/s under G-D1's protocol (the baseline's bench prompt, temperature 0, 256 tokens, seeds 42–46, mean of 5 warm passes, tokens ÷ wall time including TTFT), with the mode tag, the runtime profile, K, the acceptance rate per position and the mean active k reported beside it. A `lossy` result counts only with the class L gates below. The value at temperature 0.6 is reported, not gated |

**Two classes of lever, two sets of quality gates** `[GATE]`. Every experiment below names its class.

*Class X — must not change an emitted token*: window shapes, drafters, lookup drafts, the step graph,
fusion, overlap, L2 cache persistence, an exact screen.

| Gate | Passes when |
|---|---|
| **G-X2** exactness | G-X1 extended: at temperature 0 with the full head, every window shape the configuration can produce (each K, each tree, lookup drafts on and off) emits the tokens of K = 0 on 32 prompts × 256 tokens |
| **G-X3** parity | on those 8,192 positions the mean KL between the next-token distributions of the control and of the lever is ≤ 2 × N₀, where N₀ is the engine's own noise: the same control run through its two kernel paths for one row (4-bit integer and FP16). N₀ is measured once, before the first experiment |
| **G-Q3** tripwire | GSM8K-300 at `max_tokens` 2,048, temperature 0, paired against a same-session control: \|Δ correct\| ≤ 2 and ≤ 6 discordant pairs (the study's rule for a change that verification keeps exact `[STUDY §5, Rank 1]`), every discordant item traced to a first divergence whose top-two logit gap is inside K13's tolerance. Needle at 32K: 3 / 3 |

*Class L — changes emitted tokens*: L6, trellis and hybrid rates, L8, union-aware routing, dead-unit
removal (against the W25 artifact), a screen that is not exact. The `lossy` mode tag stays on every
number.

| Gate | Passes when |
|---|---|
| **G-Q4** divergence | mean KL(control ‖ lever) on the same 8,192 positions, teacher-forced on the control's tokens, full head: ≤ 0.25 × D_W25 for one lever and ≤ 0.50 × D_W25 for the stack that would ship, with top-1 disagreement held to the same fractions. D_W25 = KL(recipe `mxfp4` ‖ recipe `w25-int4-mxfp8`) is the damage the accepted default recipe already does; it is measured once, before the first experiment |
| **G-Q5** accuracy | GSM8K-300 at `max_tokens` 2,048, paired against a same-session control: exact two-sided McNemar p ≥ 0.05, **and** Δ correct ≥ −2, **and** ≥ 285 correct. Track 3's 295 → 292 was a NO-GO and stays one under this rule. Tokens generated are reported beside accuracy |
| **G-A2** | Needle at 32K: 3 / 3 (depths 0.1, 0.5, 0.9) |
| **G-Q2** | `spark-real-bench`, as in [SPEC.md](../SPEC.md) §10, before a lossy lever becomes a default |

The order is the cost order: G-Q4 takes minutes and kills most candidates; G-Q5 takes hours. The
fractions 0.25 and 0.50 are a judgment, fixed here so that they cannot be fitted to a result. No KL has
been measured on Spark A; until N₀ and D_W25 exist, G-X3 and G-Q4 cannot be evaluated and no class L
lever can pass. A lossy lever passes alone first and then again inside the stack.

**A speed claim** counts when the mean is above the control's by more than 2% and by more than 2
standard errors of the difference, five warm passes each (the study's "Win" `[STUDY §5, G4]`).

**The experiment matrix.** GO and NO-GO are thresholds on a measured quantity; between them the result
is recorded and the lever is neither scheduled nor closed.

*Measurements — no engine change.*

| | Hypothesis | Measure, with | GO | NO-GO |
|---|---|---|---|---|
| **E-M1** dead units | 1.27 M dead hidden units, 94% in the first eight latent MoE blocks (the brief) | all 14,336 experts, `tools/dead_units.py --per-block 512` (22.5 GB of reads; when no timed run is on the machine); traffic weighting from E-M3 | removable bytes confirmed ≥ 1.5% of routed-expert bytes → E-B2 rides on the next re-encode | as a format or kernel change of its own at anything < 5% — and the sample says 1.95% |
| **E-M2** lookup replay | on grounded work (code edits, quoting, tool calls) a suffix match predicts the next tokens well enough to pay for rows | emitted-token transcripts replayed through a suffix automaton over prompt and output. At temperature 0 a draft is accepted iff it equals the emitted token, so acceptance is a function of the transcript alone: no model runs. Per match length n: coverage, per-position acceptance, µs per step | projected with the measured figures: ≥ +10% tok/s on the grounded set while proposing only rows that pass the marginal-row rule, and ≤ 50 µs of CPU per step | < +3% on the grounded set |
| **E-M3** route census | (a) distinct routed experts of M consecutive rows follow 92 × (1 − e^(−8.46 M ÷ 92)); (b) a sibling — another candidate at the same position — shares more routes than the next position does | route sets per block, per row, from exact decode with a route log: windows of M = 1…8; siblings at ranks 2…4. Needs forward passes on the CUDA backend: the reference backend takes of the order of 20 s per step on the real artifact `[MEASURED: M1_NOTES.md §4, a shadow run of one 8-row prefill pass and five decode steps in 129 s]` | (a) measured distinct(M) ≤ model + 10% at M = 5 and 8 → chains beyond K = 3 stay costed as here; (b) sibling co-routing ≥ 50% → E-S4 | (a) > model + 25%: every K > 2 figure of this ADR is withdrawn and recomputed; (b) < 50% → trees are closed for the `moe` profile |
| **E-M4** drafter census | later positions keep 62% acceptance; the emitted token is often the drafter's second candidate when it is not the first | acceptance by position for the MTP block chained to six drafts, teacher-forced on exact-decode transcripts; rank histogram (ranks 1…8) of the emitted token per position. Needs the drafter program on the device, chaining six drafts where it chains `max_k` = 2 today, and P-12 first; or the baseline with logging | position 3 ≥ 0.55 → E-S1; rank-2 path probability π₂ known → E-S4 decided by the marginal-row rule | position 3 < 0.45: K stays 2 for the shipped drafter |

*Speculation — class X, after G-D1.*

| | Hypothesis | Measure | GO | NO-GO |
|---|---|---|---|---|
| **E-S1** K = 3 and 4 with the shipped MTP block | +1.1% (one Spark, live) to +1.6% (TP = 2) at K = 3 `[ESTIMATE]`: inside the noise. The study expected +3.0% for the baseline, whose residual is larger `[STUDY §5, Rank 1]` | tok/s by the speed rule; G-X2 at K = 3. Needs a GDP state ring of K + 2 entries (four today, hence `max_k` = 2) and the fast-path graphs of every draft length up to K | K = 3 becomes the default of a machine where it wins by the speed rule | otherwise K = 2 stays. The expected result |
| **E-S2** lookup drafts in the window | E-M2's projection holds in the engine | a window that takes a lookup chain where the match is long enough and MTP drafts elsewhere; tok/s on the grounded set and on the bench prompt | ≥ +10% on the grounded set and ≥ −1% on the bench prompt | < +3% |
| **E-S3** a trained drafter | a one-pass drafter conditioned on trunk features reaches p ≥ 0.84 on this model; a chain-trained MTP block reaches p ≥ 0.71 | **offline first**: per-position acceptance p₁…p_K on held-out transcripts, teacher-forced on the trunk's tokens at temperature 0, then the tool. Features come from the engine at prefill speed: 10⁸ tokens in about 8 hours at the 3,520 tok/s of cold prefill, and 614 GB of disk per dumped sublayer output in FP16 `[ESTIMATE: table 21, from M1_NOTES.md §3]`; the training cost on a GB10 is not known `[ASSUMPTION: days]` | `[ESTIMATE: table 9]` one pass, p ≥ 0.84 through position 10: one Spark, lossless levers. p ≥ 0.80: one Spark with every byte lever. p ≥ 0.66 (one pass) or ≥ 0.71 (chained) through position 4: TP = 2 on lossless levers | less than 5 points above the shipped block at positions 1 to 3: not integrated |
| **E-S4** draft trees on the `moe` profile | a sibling row pays | π₂ from E-M4 and co-routing from E-M3 in the marginal-row rule | co-routing ≥ 80% and π₂ ≥ 0.08, or ≥ 50% and π₂ ≥ 0.19 `[ESTIMATE: table 5]` | anything less. With 65% accepted at the first position, π₂ cannot exceed 0.35 |
| **E-S5** windows of 9 to 16 rows | two activation operands per weight pass stream the weights once | G-W16 | built for the `moe` profile only when a drafter has p ≥ 0.85 (+3% at 0.85, +14% at 0.90 `[ESTIMATE]`); the design point of the `dense` profile | at p < 0.80 it buys nothing (table 12) |

Draft trees need kernel work that chains do not: ancestor masks in K11 and K12 (a row must not see its
sibling's KV row), one parked GDP state per branch in K09 (the state ring has four entries), a scratch
KV region, and a `verify_commit` that walks a tree. None of it is built before E-S4 says GO. Chains need
less: up to K = 7 the ring entries named in E-S1 — the control block of a step already carries seven
drafts — and from K = 8 the second operand of E-S5.

**Built since, on the reference backend only** ([V2_SPEC_TREE.md](../V2_SPEC_TREE.md)): the step of a draft
tree, with the tests a CUDA lowering is held to (§7.5 there), and the drafter of E-S2 in the engine (§7.4).
The tree step turned out to need less than listed above: no mask in K12, which reads only what K11 selects,
and no scratch KV region, since the window's rows fit in the arena past the committed context.

Windows of up to 8 rows run on the device too, over a ring of K + 2 entries (3a718e6), and answered E-S1: K = 2
stays. The verdicts so far, and the higher bars that E-S4 goes by now, are in
[V2_LOOKUP_ACCEPTANCE.md](../V2_LOOKUP_ACCEPTANCE.md) §8. E-M2 says GO for windows of 4 rows or more, though no
grounded transcript has been replayed yet, and E-S2 is still to be run on the device.

*Bytes on the `moe` profile.*

| | Class | Hypothesis | GO | NO-GO |
|---|---|---|---|---|
| **E-B1** union-aware routing | L | rows after the first can be steered to experts already in the window: up to −698.5 MB at K = 2 `[ROOFLINE]`. K06 already reads each distinct expert of a window once; this lever changes *which* experts a row picks, so a row's output depends on its window and G-X2 cannot hold | ≥ 150 MB per step at K = 2 (+4% `[ESTIMATE]`) inside G-Q4, then G-Q5 and G-A2 | G-Q4 fails at the smallest bias that saves 150 MB |
| **E-B2** dead-unit removal | L (procedurally; the result is closer to the checkpoint, not further) | a per-expert permutation, live units first, drops 1.95% of routed-expert bytes: −21.4 MB at K = 2, +0.5% `[ESTIMATE]` | only inside a re-encode that happens anyway (ADR-010's encoder); the K06 variant reads a live-tile count per expert | as work of its own |
| **E-B3** hybrid 1.5 / 2.0-bit routed experts | L | ADR-010's family extended to h = 3 half-bits; blocks chosen by measured sensitivity, most tolerant and busiest first. Half the traffic at 1.5 bits is 1.8249 bpw: −207.6 MB against W25, −122.1 against `exl3-2.0` `[ESTIMATE]`. Its weight SQNR at 1.5 bits is about 8.7 dB `[ESTIMATE: ADR-010 measures 2.9 dB per half bit]`, under the W25 structure's 9.53, so ADR-010's tensor gate G-E1 cannot be the test: G-Q4 is | after ADR-010's G-E0 and a passing `exl3-2.0`: ≥ 7 of 28 blocks at 1.5 bits (≥ 60 MB per step) inside class L | fewer than 7 blocks: `exl3-2.0` stays the floor |
| **E-B4** two-stage LM head | X if the screen stays exact | (a) trunk: a screen at half its bytes (1.25 bpw) with an exact rescore of a wider candidate set, −125.8 MB, +3.1% `[ESTIMATE]`; (b) drafter: a shortlist of 16,384 rows instead of 44,800, −27.3 MB per pass, drafts only | (a) the exact argmax is among the candidates on 100% of 100,000 calibration rows with ≤ 400 candidate tiles per row; (b) the relative loss of mean_a is smaller than the relative gain in bytes | (a) coverage below 100% at 1,000 tiles: an inexact screen is class L and is not pursued for 3% |
| **E-B5** L2 cache persistence | X | `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize)` with an access-policy window on six router gates (18.9 MB) serves them from the L2 cache `[PUBLISHED: CUDA Programming Guide, "L2 Cache Control"]` | step −0.08 ms measured (18.9 MB ÷ 225 GB/s `[ROOFLINE]`) | `persistingL2CacheMaxSize` is 0 on the GB10 `[UNVERIFIED: the shim reads only the L2 size]`; or < 0.04 ms; or any weight kernel slower |

DSA projections, latent projections and router gates keep their formats in every experiment
([ADR-004](ADR-004-w25-int4-mxfp8-quantization-recipe.md); Track 3 is closed).

*Zero-bubble execution — class X.*

| | Hypothesis | GO / gate | NO-GO |
|---|---|---|---|
| **E-Z1** the whole step in one graph, verification and sampling inside | M2's step graph ([ADR-005](ADR-005-two-milestone-m1-m2-mtp-cuda-graph.md)) leaves a residual of ≤ 10% of the step. Its table, control memory and glue kernels exist: between two steps of an unchanged batch the host writes nothing and reads one record per slot ([M2_STEPGRAPH_NOTES.md](../M2_STEPGRAPH_NOTES.md) §2). Owed: the engine driving them, and the first timing of a replay — which is also the first measurement of what a node costs inside a graph | **G-Z1**: at K = 2, step − streamed bytes ÷ 233 GB/s ≤ 10% of the step (the design is 10.0%, 9.3% with L1–L4: 1.72 ms `[ESTIMATE]`). For scale, M1's eager K = 0 step leaves 2.96 ms, 18.1% of the step, where its design has 11.1% `[MEASURED: M1_NOTES.md §3, against table 21]` | — (it is G-D1's own path) |
| **E-Z2** fusion below L4 | L4 as built merges launcher calls and leaves the kernels: the design count goes from 526 calls to 446 (450 in SPEC.md §4.5), and a replayed graph gains nothing until the kernel bodies merge, which M2 owes ([M2_STEPGRAPH_NOTES.md](../M2_STEPGRAPH_NOTES.md) §6). Below that count, each node removed is its fixed cost and nothing else. Eager, an empty kernel costs 2.0 µs queued and the prologue of `k_linear_u4` 4 to 9 µs more; an M1 step is 396 launcher calls and 537 kernels `[MEASURED: M1_NOTES.md §5.2]` | fuse to ≤ 300 if a node costs ≥ 2.5 µs: +2.1%, +4.0% at 5 µs `[ESTIMATE]` | a node costs ≤ 1 µs: +0.8%, not worth a kernel |
| **E-Z3** overlap | the shared-expert, routed-expert and router paths of a MoE block as parallel branches of the graph fill each other's ramps. Programmatic dependent launch already overlaps a kernel's start with its predecessor's end (55.3 → 58.6 tok/s at K = 0). Eager, on two and three streams, the gain was at most 6% of a block and a fork cost 5.5 µs `[MEASURED: M1_NOTES.md §3, §5.2]` | ≥ 10 µs per MoE block: 0.28 ms per step, +1.5% `[ESTIMATE]` | < 4 µs per block: a DRAM-bound sequence does not overlap |
| **E-Z4** ≤ 300 µs per block | where the bytes allow it (§5) | **G-Z2**: mean block time ≤ 300 µs at K = 0 on one Spark — exact decode ≥ 71 tok/s `[ESTIMATE]`, 359 µs today — and at K ≤ 4 under TP = 2. For K = 2 on one Spark the gate is ≤ 390 µs, the design `[ESTIMATE]`; ≤ 375 µs, which is 10 µs of residual per block above the 364.6 µs floor `[ROOFLINE]`, is reported beside it | — |
| **E-W** rows at the bound | weight kernels stream as fast for 8 rows as for one | **G-W8**: K03 and K06 over 8 rows at ≥ 200 GB/s, the bar G-D0 sets for one row. **G-W16**: the same over 16 rows in two operands, weights streamed once. Today one row goes through the 4-bit integer tensor core and more rows through the FP16 path, compute-bound near 190 GB/s `[MEASURED: M1_NOTES.md §5.3]`. The one-row bar is itself open: 188.9 GB/s for K03 and 149.0 for K06 in the kernel profile `[MEASURED: M1_NOTES.md §3]` | below 200 GB/s every figure of this ADR for K > 0 is recomputed at the measured rate: 13% to 15% lower at 190 GB/s `[ESTIMATE]` |

**Since then, in the step on the device** ([M2_NOTES.md](../M2_NOTES.md) §2, §5, §6, §9): the engine captures
graphs of its own and does not drive the parts named in E-Z1. L4 was left out, because the device idles for only
0.05 ms a step in a replay `[MEASURED]`. E-Z3's overlap is in, as a second stream for the routed experts
([ADR-013](ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §3): 97.26 → 104.58 tok/s `[MEASURED]`. A window's INT4
matrices, except the widest, take the 8-bit tensor core and not the FP16 path of E-W: 208.3 GB/s for
`[18432 × 3072]` at three rows `[MEASURED]`.

*Dense models.*

| | Hypothesis | GO | NO-GO |
|---|---|---|---|
| **E-D1** a dense tenant | a dense `ModelArch` of at most 8 × 10⁹ parameters runs the `dense` profile at the K = 0 roofline: 43.9 tok/s for Llama-3.1-8B's shape `[ESTIMATE]` | ≥ 90% of its roofline at K = 0, G-W8 | — |
| **E-D2** long windows on it | K = 6…12 with a one-pass drafter reaches mean_a ≥ 5.29 (constant p ≈ 0.83) `[ESTIMATE]` | 200 tok/s at 5,633 tokens of context | mean_a < 4.55: 200 tok/s is out of reach for that size even with free drafts |

**Order of work.** A phase starts when its prerequisite gate has passed.

| Phase | Prerequisite | Work |
|---|---|---|
| 0 | none: CPU only, no engine change | E-M1, E-M2; the logging E-M3 and E-M4 will need; N₀ and D_W25 specified as harness jobs |
| 1 | M1's exit: G-D0 passes on tok/s, its bandwidth clause and G-N2 are open | E-W (G-W8), E-M3, the one device query of E-B5 |
| 2 | M2: G-X1, G-D1 | E-Z1, E-Z2, E-Z3, E-M4, E-S1; N₀ and D_W25 measured |
| 3 | phase 2 | E-S2 if E-M2 said GO; E-S3 offline; E-B4a; ADR-010's order for `exl3-2.0`, then E-B3 and E-B2 with it |
| 4 | E-S3's offline result | **the rule below**: E-S3 in the engine (and E-S5 at p ≥ 0.85), or ADR-009's gates G-T0…G-T5 |
| 5 | a dense architecture exists | E-D1, E-D2 |

**The rule for one Spark** `[GATE]`. One Spark is declared at its limit for G-200, and the target moves
to TP = 2, when any one of these holds:

1. E-S3's best drafter is below 0.75 through position 4. The best one-Spark projection is then
   176.8 tok/s with every byte lever `[ESTIMATE]` and its ceiling 193.8 `[ROOFLINE]`.
2. After E-Z1 and E-Z2 the effective bandwidth of the K = 2 step is below 190 GB/s — what a bandwidth of
   200 GB/s gives; the design is 211, and M1's eager K = 0 step measures 190.9. A one-pass drafter at
   p = 0.85 then gives at most 183.5 `[ESTIMATE]`.
3. G-W8 fails after one rework. At 190 GB/s the same drafter gives 174.6 `[ESTIMATE]`.
4. The lossy stack fails G-Q4 or G-Q5 and the drafter is below 0.84.

Under TP = 2 `[ESTIMATE]` the target is reached by a drafter at p ≥ 0.71 chained or ≥ 0.66 in one pass
on lossless levers (217.3 at p = 0.75, K = 4). With the shipped drafter it is reached only at bench
acceptance and with lossy levers: 202.6 on the lever stack of V2_IDEAS §3.6 (193.4 at live acceptance),
209.2 with every lever of this document (199.7 live). On lossless levers the shipped drafter needs a
third to a half of the launch and exchange time removed. TP = 2 has its own limit: 232.7–243.8 tok/s
with the shipped drafter on lossless levers `[ROOFLINE]`.

## Consequences

- 200 tok/s has one gate, one protocol and one calculator. A document that quotes a projection towards
  it quotes `tools/roofline_200tps.py`; a change to the step model changes the tool and its self-checks
  first.
- **The main one-Spark track is a drafter, not a kernel.** That is new work outside the engine: a
  feature dump, a trainer and an offline acceptance harness. Its first result is a per-position
  acceptance curve, and that curve decides between one Spark and two before any kernel is written.
  (There is one of each by now, for a chained three-tap drafter: `sparkplug export-taps`,
  `tools/eagle3_hass_train`, and the replay of
  [ADR-013](ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §2.7. Since 2026-12-23 the drafter that this track
  would train is the shipped MTP block, realigned to the served trunk, and no three-tap drafter of my own:
  ADR-013 §12 and [V2_MTP_DRAFTER.md](../V2_MTP_DRAFTER.md).)
- Byte levers are re-ranked by what they are worth. L2 cache persistence and dead-unit removal are
  +0.5% each: a day's experiment and a rider on a re-encode, not projects. Union-aware routing has the
  largest bound and the least evidence, so its first step is a census.
- "≤ 300 µs per block" is a gate at K = 0 and under TP = 2. At K ≥ 2 on one Spark it is below the floor
  of the memory system, and this ADR replaces it there with a residual bar.
- The glossary's K goes up to 7 with one activation operand, which `--mtp-k` allows by now, and to 15 with
  two. A window is described by its longest path K and its node count N, never by "depth".
- Two measurements become prerequisites of every quality decision: N₀ and D_W25.
- Unverified, and each named in an experiment: the occupancy model beyond three rows; acceptance beyond
  the second position; sibling co-routing; the cost of a node inside a graph; multi-row weight kernels
  at the bound; L2 cache persistence on the GB10; the acceptance of sparkplug's own drafter program on
  the real model (P-12); whether any drafter reaches 0.84 on this model. (Measured since: that program's
  acceptance at K = 2, [M2_NOTES.md](../M2_NOTES.md) §3, its tokens per step up to K = 7, §12 there, and the
  experts that up to 16 rows of several streams read, [KERNEL_LAB.md](../KERNEL_LAB.md) §3.4.)

## Adversarial grill-me Q&A

Figures in the answers are the `[ESTIMATE]` and `[ROOFLINE]` projections of the sections above unless
an answer says they were measured.

**1. The engine measures 61 tok/s at K = 0 and has never timed a speculative step. Why write about
200?** Because the levers that reach 200 are not the levers that reach 60 or 110, and they were being
argued one at a time: TP = 2 in ADR-009, trellis rates in ADR-010, a ranked list in V2_IDEAS. The
document costs no engine time: phase 0 is CPU work on transcripts and on the checkpoint, and every later
phase waits for a version 1 gate. What it buys now is the knowledge that the largest missing factor is
tokens per step, before anyone optimises bytes for a year.

**2. Is 200 tok/s on one Spark physically possible for this model?** Yes on paper, and only one way: a
one-pass drafter at p = 0.85 gives 205.5 on lossless levers `[ESTIMATE]`, with a ceiling of 221.4
`[ROOFLINE]`. That is 3% of margin in the estimate and 11% in the bound, on top of an acceptance nobody
has measured on this model, and a drafter of twice the bytes consumes the margin (196.4). With the
shipped drafter the answer is no at any bandwidth the machine has.

**3. EAGLE-3 publishes 6 tokens per cycle and 4× to 5×. Why not adopt it?** Three reasons, all specific
to this machine and model. Its drafter is autoregressive: one drafter pass per level, and on a
bandwidth-bound machine eight levels are 1,000 MB of drafter bytes per step (table 3). Its verification
is a tree of up to 60 nodes; here a verified row costs 205 to 379 MB, nearly all of it routed experts,
and a decode kernel holds 8 rows. And its published acceptance does not travel well: 6.23 tokens per
cycle in its own paper, 3.40 on another dense target of the same size in a later one. What transfers is
the training idea — train the block on its own outputs — and that is E-S3's chained candidate, with
p ≥ 0.71 as its bar under TP = 2.

**4. Why would a tree pay for a dense model and not for this one?** Because of what a row streams. In a
dense model every row reads the same weights, so a row costs KV rows and tensor-core work: wide and long
windows are nearly free up to the operand limit, and the binding cost is the drafter. Here each row adds
its own routed experts. A sibling at the first draft position is accepted with at most the 35% the first
candidate leaves, and needs π ≥ 0.28 unless most of its routes are already in the window. Whether they
are is E-M3(b); until then trees are not scheduled for the `moe` profile.

**5. Co-routing has the largest byte bound, +20% to +43%. Why is it not first?** Because the lossless
part of it is already in the design — K06 reads each distinct expert of a window once — and the rest
changes which experts a row uses. A row's output would then depend on the other rows of its window, so
K > 0 could no longer equal K = 0, and the lever moves the mode from `speculative` to `lossy`. Its bound
also assumes every row can route like the first, which no measurement supports. The census costs days;
the lever would cost a quality campaign.

**6. 1.25 million dead neurons, and the lever is worth half a percent?** They are 2.1% of the hidden
units, and nearly all sit in eight early blocks where up to three quarters of an expert can be dead. A
step reads experts in all 28 latent MoEs, so the saving is 6.5% of the routed-expert bytes of eight
blocks and 0.1% of the other twenty: 21.4 MB of 3,903.6. The count is right and the measurement
reproduces the brief. The arithmetic just does not make it a project.

**7. What about pinning hot routers and experts in the L2 cache?** The L2 cache is 24 MiB and a step
streams 3,900 MB. It holds fourteen routed experts out of the roughly 620 a three-row window reads, or
eight of 28 router gates. The bound is 0.6%. It stays in the matrix because it is one API call and one
bench run, and because the first thing to learn is free: whether the GB10 reports a persisting L2 size
other than zero.

**8. You were asked for "≤ 300 µs per layer". You answer that it is impossible.** For a block, at K ≥ 2,
on one Spark: yes. Three rows stream 85 MB per block, and 300 µs would take 283 GB/s when the memory
system peaks at 273 and measures 233. It is the right gate in two places and the ADR keeps it there:
K = 0 on one Spark, where it means 71 tok/s exact decode and no residual at all, and TP = 2 up to K = 4.
For K = 2 on one Spark the honest bar is the residual: 390 µs is the design, 365 µs is the floor.

**9. The acceptance model is a constant p. Real drafters decay with position.** The thresholds are
therefore written "through position n", and the tool takes a first-position rate and a later-position
rate separately. For the shipped block the measured pair is used and positions beyond the second are
flagged as an assumption that E-M4 replaces. A decaying curve lowers the best K and never raises a
figure in this document; E-S3's GO is evaluated on the measured curve, not on its mean.

**10. The occupancy model is the study's weakest input, and every K above 2 leans on it.** Yes. If the
rows of a window shared no routed expert, the one-Spark headline would be 156.1 instead of 205.5. That
is why E-M3(a) is in phase 1, before any speculation work, and why its NO-GO withdraws every K > 2
figure here. There is a reason to hope the model is not optimistic — it was fitted on consecutive
positions of ordinary text, and a window of accepted drafts is predictable text — but that is a guess,
and the census is what replaces it.

**11. GSM8K-300 cannot see small damage; Track 3 was a three-item difference.** Which is why it is the
second gate and not the first. G-Q4 compares 8,192 next-token distributions against a yardstick the
project already accepted — what W25 costs against MXFP4 — and takes minutes. G-Q5 then adds a paired
test with an absolute floor and a "no worse than −2" rule under which Track 3 stays a NO-GO. Lossy
levers pass alone and again as a stack, because five levers at a quarter of the yardstick each are not
a stack at a quarter.

**12. When do you stop trying on one Spark?** At the first of four measured events, written above: a
drafter below 0.75 through position 4, a K = 2 step below 190 GB/s effective after the graph work,
multi-row kernels that stay near 190 GB/s, or a lossy stack that fails with a drafter below 0.84. Each
is one experiment's result, and each leaves the best one-Spark projection under 200 tok/s — the first
three under 185. The second machine then carries the target, with ADR-009's gates.

**13. Which dense models can run at 200 tok/s here?** At mean_a = 1, about 1.6 × 10⁹ parameters at
4.625 bpw. At the 6.5 tokens per cycle the best published drafters report, about 12 × 10⁹ before KV rows
and drafter bytes; a model of Llama-3.1-8B's size needs 5.29 with a one-pass drafter and 6.67 with a
chained one. So: up to about 8 × 10⁹ parameters with an excellent drafter and a short context, twice
that under TP = 2, and never a 70 × 10⁹ model.

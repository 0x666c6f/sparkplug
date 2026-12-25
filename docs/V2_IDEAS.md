# sparkplug — Version 2 ideas

What could follow version 1, ranked by what it buys on the two DGX Sparks: tok/s first, utility second.
This is a catalog, not a plan. Nothing here is scheduled, nothing changes a version 1 interface, and an
idea that changes model outputs ships only behind the quality gates of [SPEC.md](SPEC.md) §10.
[ROADMAP.md](ROADMAP.md) §10 and §11 name the directions; every track of §11 has a decision record:
[ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md) (TP = 2), [ADR-008](ADRs/ADR-008-ssd-prefix-cache.md)
(SSD prefix cache), [ADR-010](ADRs/ADR-010-exl3-trellis-quantization.md) (trellis recipes),
[ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md) (runtime profiles) and
[ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md) (200 tok/s at c1).

Tags as in [SPEC.md](SPEC.md), plus `[PUBLISHED: source]` for a fact read from a public document and not
checked on Spark A. Vocabulary: [GLOSSARY.md](GLOSSARY.md).

## 1. How to read the numbers

- **Reference point.** c1, K = 2, `speculative`, the 5,633-token bench prompt, practical bandwidth,
  57.14% acceptance rate, no lever: 4,049.7 MB and 526 launches per step, 19.31 ms, **111.0 tok/s**
  ([SPEC.md](SPEC.md) §4.3). A "Δ" is against that point, one idea at a time, unless a row says otherwise.
- **Exchange rates** at that point `[ESTIMATE: step = MB ÷ 225 GB/s + launches × 2.5 µs]`: 100 MB of
  streamed bytes are 0.44 ms and 2.6 tok/s; the 76 launches of lever L4 are 0.19 ms and 1.1 tok/s.
- **Every figure is a bound of the step model** unless it is tagged `[MEASURED]`. M1 as built reaches 92%
  of its own bound: 60.9 of 66.1 tok/s at K = 0 ([M1_NOTES.md](M1_NOTES.md) §3; 52.1, 79%, before its
  performance pass). No idea below outranks closing that gap, and closing it is version 1 work. Since then
  6562d82 has made 72.4 tok/s at K = 0 `[MEASURED: M2_NOTES.md §1, 2026-12-22]`.
- **"Changes output"** is *no* (the same emitted distribution), *tolerance* (the same within the kernel
  tolerances of [CUDA_KERNELS.md](CUDA_KERNELS.md) §6) or *yes*: mode tag `lossy`, and G-Q1 and G-Q2
  before it may be a default.
- The arithmetic behind sections 3 and 4 is pinned by tests: `crates/sparkplug-tp/src/projection.rs` for
  TP = 2, `crates/sparkplug-exl3/src/budget.rs` for the byte budgets. SQNR figures are
  `[MEASURED: cargo bench -p sparkplug-exl3, Spark A, 2026-12-21]` on synthetic tensors.

## 2. The ranking

| # | Idea | tok/s at the reference point | What else it buys | Changes output | Needs first | Where |
|---:|---|---|---|---|---|---|
| 1 | **TP = 2 over ConnectX-7** | 111.0 → **175.9** (+64.9) | c8 `lossless_k0` 308.5 → 504.5; cold prefill × 1.95 | tolerance | G-D1 (passed); Spark B, the link, G-T0 and G-T1 | [ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md), §3.1 |
| 2 | **L6**: mean active k 8.46 → 7.0 | **+4.5** (115.5) | +5.6 under TP = 2 | yes | a G-Q2 result for the baseline; nothing to build | [SPEC.md](SPEC.md) §4.5, §3.2 |
| 3 | **`exl3-2.0`**: routed experts as a 2.0-bit trellis | **+2.2** (113.2) | artifact −2.0 GB; a ladder between W25 and MXFP4 if W25 fails G-Q2 | yes | G-D0 for K06; G-E0, G-E1 | [ADR-010](ADRs/ADR-010-exl3-trellis-quantization.md), §3.3 |
| 4 | **L8 as a trellis ladder**: shared experts and dense MLPs at 4.0 … 3.0 bits | **+1.8 … +5.2** | at 4.0 bits more weight SQNR than INT4-g32 has today | yes | the trellis kernel of #3; an input rotation in K03 | §3.4 |
| 5 | **Coarser indexer**: sketch scan, exact rescore | 0; **+2.9** at 131,072 tokens, **+12.3** at 524,288 | under TP = 2: +7.0 and +28.3 | MTP drafter: no; trunk: yes | recorded indexer keys of a long context | §4 |
| 6 | **Crash-safe SSD prefix cache** | 0 | warm TTFT instead of a cold prefill after a restart: 37 s for a 131,072-token conversation | no | — (built) | §5.1 below, [ADR-008](ADRs/ADR-008-ssd-prefix-cache.md) |
| 7 | **Qwen3-MoE adapter** | a second model: ≈ 92 tok/s `lossless_k0` for Qwen3-30B-A3B | Qwen3-235B-A22B on one Spark at 3.0 bits: ≈ 20 tok/s, ≈ 35 on the pair | — | a dense-attention kernel family; a quantizer without calibration (#3) | §5.2 |
| 8 | **Llama adapter** | a third model: ≈ 44 tok/s for 8 B parameters, ≈ 5 for 70 B | the family most tools assume | — | the attention kernel of #7 | §5.3 |
| 9 | **Vision input** | 0 | images in requests; +3.3 GB resident | no (text requests) | the attention kernel of #7, without the causal mask | §5.4 |
| 10 | **Pre-emption, priorities, more than 16 requests** | 0 at c1 | fairness under load | no | — | [ROADMAP.md](ROADMAP.md) §10, §5.5 |
| — | L7: DSA and latent projections at INT4-g32 | (+4.6) | | yes | **closed**: Spark A Track 3 NO-GO | [SPEC.md](SPEC.md) §4.5, §3.5 |

The order follows one rule: tok/s on NemoChonk-Nano at the gate's operating point, then tok/s where the
gate does not look (long contexts), then what a user of the pair can do that they could not. Where two
ideas are within a few tok/s of each other, the one that needs less built and risks less comes first.

## 3. Throughput on NemoChonk-Nano

### 3.1 TP = 2 over ConnectX-7 (rank 1)

Two ranks run one step; each streams half of nearly every tensor and the halves meet in 111 one-shot
all-reduces inside the step graph. Specified in [ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md); the
transport seam and its verifier are `crates/sparkplug-tp`.

| | TP = 1 | TP = 2 | × |
|---|---:|---:|---:|
| c1, K = 2, `speculative` | 19.31 ms, 111.0 tok/s | 12.18 ms, **175.9 tok/s** | 1.585 |
| c1, K = 0, `lossless_k0` | 15.14 ms, 66.1 tok/s | 9.68 ms, 103.3 tok/s | 1.564 |
| c8, K = 0, `lossless_k0` | 25.93 ms, 308.5 tok/s | 15.86 ms, 504.5 tok/s | 1.635 |
| Cold prefill, G-P1 probe at its gate | 1.703 s | 0.87 s | 1.95 |
| M1 as built, c1, K = 0 | 16.4 ms, 60.9 tok/s | 11.5 ms, 86.8 tok/s | 1.42 |

- It is first because it is worth more than five times everything else on this page stacked (§3.6), and
  because it multiplies what the levers below add: under TP = 2 L6 is worth +5.6 tok/s instead of +4.5,
  `exl3-2.0` +2.8 instead of +2.2 `[ESTIMATE]`.
- It rests on one unmeasured number, the cost of an exchange: 11.9 µs assumed, break-even at 76.2 µs,
  149.6 tok/s at three times the assumed base. G-T0 and G-T1 measure it before anything is built.
- It buys speed, not capacity: both Sparks map the whole artifact, which is what makes the fallback to
  TP = 1 possible.
- The last row is why it waited for G-D1, passed since: a second machine divides only the time a step spends streaming
  at the bound. Its TP = 1 column is measured ([M1_NOTES.md](M1_NOTES.md) §3: 16.4 ms, 12.7 ms of it at
  the bound); TP = 2 is ADR-009's first formula on that step `[ESTIMATE]`.
- **Revised 2026-12-22.** This table, the 175.9 tok/s of §2, the TP = 2 column of §3.6 and every "under TP = 2" on
  this page use ADR-009 as first written, as `tools/roofline_200tps.py` says of its own figures. ADR-009 now
  counts whole lines, what a rank waits for, and two sums behind every latent MoE: c1 `speculative` makes
  174.1 tok/s with the launch order of TP = 1 and 183.5 reordered, c1 `lossless_k0` 103.5 and 109.4, c8 491.5 and
  515.8 `[ESTIMATE]`. On the measured kernel times of today's engine c1 `speculative` goes from 111–117 to
  185–191 tok/s `[ESTIMATE]`. For eight streams two independent engines are nearly as fast (ADR-009, question 7).

### 3.2 L6: fewer routes (rank 2)

Adaptive pruning set so that the mean active k is 7.0 instead of 8.46.

- **Buys** −170 MB per step `[STUDY §1.7, §3.6]`: −0.76 ms, **115.5 tok/s (+4.5)**; 181.6 under TP = 2.
  The occupancy model of [SPEC.md](SPEC.md) §4.2 agrees: 621.0 → 525.7 routed-expert records, −168.7 MB.
- **Costs** nothing to build. The pruning threshold is a router setting, and `lossy` is defined as "a
  router or head setting more aggressive than the defaults".
- **Which setting** is a choice among many that keep 7.0 routes. `sparkplug-prune calibrate` finds the one
  whose route weights diverge least from the unpruned ones, on the recorded routes of a run
  ([V2_DEAD_NEURON_PRUNING.md](V2_DEAD_NEURON_PRUNING.md) §11). The engine does not record routes yet;
  E-M3 needs that too.
- **Risk**: every row loses 1.5 routes on average. The effect on G-Q1 and G-Q2 is not known for this
  recipe; G-Q2 has no baseline result at all, which blocks every `lossy` idea on this page.
- **A second use.** The bytes L6 frees can be spent on precision instead of speed: at 7.0 routes
  `exl3-2.5` experts stream 1,064.6 MB, 34 MB less than W25 does at 8.46, for 111.8 tok/s `[ESTIMATE]`.
  Fewer routes of better experts at today's speed is a quality question nobody has asked yet.

### 3.3 Trellis recipes for routed experts (rank 3)

Specified in [ADR-010](ADRs/ADR-010-exl3-trellis-quantization.md); the quantizer is
`crates/sparkplug-exl3`.

| Routed experts as | Stored bpw | MB per step | tok/s | Under TP = 2 | SQNR, Gaussian source |
|---|---:|---:|---:|---:|---:|
| trellis 1.5 bits (outside ADR-010) | 1.5749 | 769.2 | 120.1 | 187.2 | 8.70 dB |
| `exl3-2.0` | 2.0749 | 1,013.4 | **113.2** | 178.7 | 11.65 dB |
| W25 (code structure, no LDLQ) | 2.2500 | 1,098.9 | 111.0 | 175.9 | 9.53 dB |
| `exl3-2.5` | 2.5749 | 1,257.6 | 107.0 | 171.0 | 14.58 dB |
| `exl3-3.0` | 3.0749 | 1,501.8 | 101.5 | 163.9 | 17.50 dB |
| `exl3-3.5` | 3.5749 | 1,746.0 | 96.6 | 157.3 | 20.39 dB |
| `exl3-4.0` | 4.0749 | 1,990.2 | 92.1 | 151.3 | 23.25 dB |
| MXFP4, round to nearest | 4.2500 | 2,075.7 | 90.6 | 149.3 | 19.06 dB |

- **2.0 bits** is the only rate of the ADR that is faster than W25: +2.2 tok/s, 2.0 GB less artifact,
  and 1.4 to 2.1 dB more weight SQNR than the W25 code structure before LDLQ.
- **The ladder** matters only if W25 fails G-Q2: then 2.5 bits costs 4.0 tok/s where MXFP4 costs 20.4.
- **1.5 bits** is what the prototype can also do (`h` = 3): +9.1 tok/s at 0.8 to 1.5 dB *less* than the
  W25 code structure. It is not in the ADR's family. It becomes interesting only if 2.0 bits passes every
  gate with room and stage 2 (LDLQ around the trellis) exists.
- **Needs**: K06 passing G-D0 with W25 first, a K06 variant at ≥ 200 GB/s (G-E0), and 19–27 hours of
  encoding on one Spark at 14 state bits. This and the encoding times of §5.2 and §6 are those of the encoder
  before 9ee1d4c (2026-12-23); the present one is three to five times as fast (ADR-010, "Encoding cost").

### 3.4 L8 as a ladder (rank 4)

[SPEC.md](SPEC.md) §4.5 has L8 as one step: shared experts and dense MLPs from INT4-g32 to 2.25 bpw,
−298.9 MB, high risk. With a trellis it is a ladder whose top rung loses nothing on weights. These
tensors are 582.0 MB of every step: `moe.shared.w1`/`.w2` of 28 blocks (407.4 MB) and `mlp.w1`/`.w2` of
4 blocks (174.6 MB) `[TOOL]`.

| Shared experts and dense MLPs as | Stored bpw | MB per step | Δ MB | tok/s | Δ | SQNR Gaussian | SQNR expert-like |
|---|---:|---:|---:|---:|---:|---:|---:|
| INT4-g32, the converter's quantizer (today) | 4.6250 | 582.0 | — | 111.0 | — | 22.11 dB | 20.37 dB |
| trellis 4.0 bits | 4.0667 | 511.7 | −70.3 | 112.8 | **+1.8** | 23.25 dB | 22.80 dB |
| trellis 3.5 bits | 3.5667 | 448.8 | −133.2 | 114.5 | **+3.5** | 20.39 dB | 19.99 dB |
| trellis 3.0 bits | 3.0667 | 385.9 | −196.1 | 116.2 | **+5.2** | 17.50 dB | 17.14 dB |
| trellis 2.5 bits | 2.5667 | 323.0 | −259.0 | 118.0 | +7.0 | 14.58 dB | 14.27 dB |
| trellis 2.0 bits | 2.0667 | 260.0 | −321.9 | 119.8 | +8.9 | 11.65 dB | 11.41 dB |
| W25 code structure, no LDLQ (L8 as specified) | 2.2500 | 283.1 | −298.9 | 119.2 | +8.2 | 9.53 dB | 10.04 dB |

Bytes `[ESTIMATE: budget.rs, test "the_l8_ladder"]`; SQNR `[MEASURED: micro-benchmark, section 7;
[256, 768] matrices; INT4-g32 on the matrix as stored, the trellis after the WHT64 input rotation]`.

- **4.0 bits** is the one rung that is smaller than the shipped format *and* better on weights: +1.1 dB
  on a Gaussian source and +2.4 dB on the expert-like one, in 12% fewer bytes. It is the rung to try
  first.
- **3.5 bits** gives back 0.4 to 1.7 dB for 133.2 MB. Below it every half bit costs 2.9 dB.
- **It needs a rotation K03 does not have.** Without the WHT64 input rotation the expert-like matrix
  reaches 9.72 dB at 3.0 bits instead of 17.14. K06 rotates its `[M, 768]` input already; a K03 variant
  would rotate `[M, 3072]`, `[M, 4096]` and `[M, 12288]` rows, which is small next to the weights.
- **Why it is still the riskiest lever.** A given routed expert is read for one row in sixty (8.46 of
  512); a shared expert or a dense MLP is in every row of every step. And all of the above is SQNR on
  synthetic weights, not output error on real ones.
- **Order.** After `exl3-2.0` has a kernel that passes G-E0: the decode path is the same code.

### 3.5 L7: closed

DSA and latent projections at INT4-g32 would be −171.8 MB and +4.6 tok/s. Spark A's Track 3 measured it:
GSM8K at 2,048 tokens went from 295 to 292, NO-GO ([SPEC.md](SPEC.md) §4.5). A trellis does not reopen
it: the format that failed has 22.1 dB of weight SQNR on a Gaussian source and a trellis at 4.0 bits has
23.3 dB (§3.4). One decibel is not a different experiment. Listed so that nobody proposes it a third
time.

### 3.6 What the levers add up to

`[ESTIMATE]`, each row on top of the one above. L1–L4 are version 1 (M2) and change no output. L1 and L3 are in
the engine's step; L2 and L4 are not ([M2_NOTES.md](M2_NOTES.md) §9, "What is left").

| Stack | MB per step | TP = 1 | TP = 2 |
|---|---:|---:|---:|
| Reference point | 4,049.7 | 19.31 ms, 111.0 tok/s | 12.18 ms, 175.9 tok/s |
| L1–L4 (450 launches) | 3,903.7 | 18.47 ms, 116.0 | 11.67 ms, 183.7 |
| + L6 | 3,733.7 | 17.72 ms, 120.9 | 11.29 ms, 189.8 |
| + `exl3-2.0` (525.7 records of 1,631,744 B) | 3,662.6 | 17.40 ms, 123.1 | 11.13 ms, 192.5 |
| + L8 at 4.0 bits | 3,592.4 | 17.09 ms, 125.4 | 10.98 ms, 195.3 |
| + L8 at 3.5 bits instead | 3,529.5 | 16.81 ms, 127.5 | 10.84 ms, 197.8 |

Everything on this page that makes one Spark faster adds 11.5 tok/s to the 116.0 of version 1 with its
own levers; the second Spark adds 67.7. Three `lossy` levers stacked are judged by one run of G-Q1 and
G-Q2 on the stack, not by three runs that each pass at 285 of 300.

## 4. Long contexts: a coarser indexer (rank 5)

**Today.** The indexer scores every earlier position: 132 B per position per DSA mixer, ten scans per
K = 2 step (eight trunk mixers, two draft steps of the MTP block). At the 5,633 tokens of the reference
point this is 7.4 MB ([SPEC.md](SPEC.md) §4.6, R-11).

**Measured since** `[MEASURED]`. The bytes are the smaller part of it. With the kernels there were when this was written, a step
of one stream grew by 3.09 ms from 5,988 to 129,939 tokens, four times what the table below has for the scan. With those a
step has now, which select the same positions, it grows by 1.62, and up to 522,013 tokens by 6.4 instead of 16.4
([CUDA_KERNELS.md](CUDA_KERNELS.md), K11, "the index of a step at long contexts"). A sketch would save bytes of the scan. The
select over all positions would stay, and alone it takes as long as the scan: 93 and 89 µs for three rows at 130,000 positions.

**The idea.** Select in two stages. Keep a 16-byte **sketch** of every indexer key next to it (the signs
of its 128 values are one candidate). Scan the sketches, keep 8,192 candidates per row, rescore those
with their full 132-byte keys, and select the 2,048 exactly among them.

| Context | Scan today | TP = 1 today | Sketch and rescore | TP = 1 | MTP block only | TP = 2 today | TP = 2, scan split by position | TP = 2, sketch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5,633 | 7.4 MB | 19.31 ms, 111.0 | not used | 111.0 | 111.0 | 175.9 | not used | 175.9 |
| 32,768 | 43.3 MB | 19.47 ms, 110.1 | 33.4 MB | 110.2 | 110.2 | 173.7 | not used | 173.9 |
| 131,072 | 173.0 MB | 20.05 ms, 106.9 | 49.1 MB | **109.8** | 107.5 | 165.9 | 169.2 | 172.9 |
| 524,288 | 692.1 MB | 22.36 ms, 95.9 | 112.0 MB | **108.2** | 98.2 | 140.8 | 155.1 | 169.1 |

`[ESTIMATE: per step 10 × positions × 16 B of sketches and (8 × 3 + 2) × 8,192 × 132 B = 28.1 MB of
rescored keys, each row rescoring its own candidates, and 10 more launches; "MTP block only" replaces 2
of the 10 scans]`. All columns in tok/s unless a unit is given.

- **Where it starts to pay**: above 29,100 positions for all ten scans, above 14,200 for the MTP block
  alone. Below that the exact scan is cheaper and stays, so the bench prompt and every existing gate see
  no change. Fewer candidates per row move both numbers down; the recall measurement below sets them.
- **What it costs in memory**: 144 B per token on top of the KV arena's 5,940 (2.4%); 75.5 MB per slot at
  524,288 tokens.
- **Does it change output?** Yes, whenever the sketch misses a position of the true top 2,048. How often
  is `[UNVERIFIED]`, and it is the whole question. It can be answered on a CPU: record the keys, the
  queries and the head weights of a 131,072-token run and compute the recall of each sketch and candidate
  count offline. No kernel is written before that number exists.
- **MTP block first.** Its two scans can use the sketch without changing one emitted token: a missed
  position lowers the acceptance rate, and verification still samples from the trunk. That is +0.6 tok/s
  at 131,072 tokens and +2.3 at 524,288 with no quality gate, and it measures the sketch on live traffic.
- **The trunk needs a gate that looks at long contexts.** GSM8K prompts are short: G-Q1 would pass a
  sketch that is blind beyond 29,100 positions. A gate has to be defined first — recall on recorded keys
  and a retrieval task at 131,072 tokens or more `[GATE: to define]`.
- **An exact variant** exists on paper: per 64 positions, the minimum and maximum of each key value
  (4 B per position) bound every score of the group, and groups below the current threshold are skipped.
  In 128 dimensions such bounds are usually loose. The same recording decides it.
- **Under TP = 2** the scan is read in full by both ranks, so long contexts cost TP = 2 more than TP = 1:
  175.9 tok/s at the bench prompt, 140.8 at 524,288 tokens. Without any sketch the scan can be split by
  position — each rank scans half, the ranks exchange their 2,048 best (position, score) pairs per row
  and merge. That is exact, costs ten more exchanges per step, and pays above 45,000 positions.
- Open kernel question 6 ([CUDA_KERNELS.md](CUDA_KERNELS.md) §8), the cost of selecting among 524,288
  scores, applies to every variant: the first stage still selects among all positions.
- **Selecting every second step only** is another lossy option, and it is not built. StrideKV
  ([arXiv 2612.35527](https://arxiv.org/abs/2612.35527)) selects on every s-th step of a fixed schedule and attends to
  the same entries in between. Its abstract reports, for s = 2, the same top-1 prediction on 99.4 % of the steps and
  scores within 0.60 points on RULER at 128K and 0.34 on LongBench v2 `[REPORTED, four other models]`. In the trunk
  that changes answers, so it would need the same gate as a sketch. In the drafter it cannot change a token: what is
  built there is the reuse of the first pass's selection within a step (`--mtp-reuse-selection`, off by default,
  [P1_P2_P3_PREP.md](P1_P2_P3_PREP.md) §4).

## 5. Reach

### 5.1 Crash-safe SSD prefix cache (rank 6)

[ROADMAP.md](ROADMAP.md) §11 track 2. Built since, as `--ssd-cache DIR`: [ADR-008](ADRs/ADR-008-ssd-prefix-cache.md),
[API_AND_CLI.md](API_AND_CLI.md) §2. No tok/s. After a restart a repeated prompt
costs a warm TTFT — one restore and a tail recompute — instead of a cold prefill: 1.703 s for the
5,960-token probe at its gate, 7.9 s before M1's performance pass (1.624 s on 6562d82,
[M2_NOTES.md](M2_NOTES.md) §1), and 37 s for a 131,072-token conversation at the
gate's 3,500 tok/s `[ESTIMATE]`. It is the first of the utility ideas because it changes every restart of
the model already served, where an adapter adds a model. It composes with ADR-009's prefill split for
the prompts that still miss.

### 5.2 Qwen3-MoE adapter (rank 7)

The first adapter, because it is the same shape of problem: a router, routed experts and a large head.
Qwen3-30B-A3B reads 8 of 128 routed experts per block per token.

| `[PUBLISHED: config.json, huggingface.co, 2026-12-21]` | Qwen3-30B-A3B | Qwen3-235B-A22B |
|---|---:|---:|
| Blocks, width | 48, 2,048 | 94, 4,096 |
| Attention | 32 query heads, 4 KV heads, 128 per head, RoPE | 64, 4, 128, RoPE |
| Routed experts | 128 per block, 8 active, SwiGLU, hidden 768 | 128, 8, SwiGLU, hidden 1,536 |
| Vocabulary, untied head | 151,936 | 151,936 |
| Parameters `[ESTIMATE: from the shapes]` | 30.53 B | 235.09 B |
| KV rows per token, BF16 | 98,304 B | 192,512 B |

**What exists**: K01, K03 and K04 for every projection, K05 with other parameters (top-8 of 128, no
adaptive pruning), K13 (Q2 screen and rescore for any vocabulary), K14, and a `StateGeometry` with
`recurrent_bytes = 0`, under which the prefix cache is plain KV-prefix reuse
([ARCHITECTURE.md](ARCHITECTURE.md) §3.2).

**What does not**:

1. **Dense causal attention with RoPE and several KV heads** — a new kernel family. K12 attends to at
   most 2,048 selected rows of one KV head; NemoChonk-Nano is NoPE.
2. **SwiGLU routed experts at full width**: three matrices of `[768, 2048]`, no latent projections, no
   clamped ReLU². A variant of K06 or K08.
3. **A quantizer that needs no calibration.** The converter imports W25; it has no Hessians and no LDLQ.
   MXFP4 round to nearest and stage 1 of ADR-010's trellis are the two formats that need neither.
4. **No MTP drafter**: K = 0, `lossless_k0` only.
5. A second tokenizer and chat dialect in `sparkplug-server`.

Since then the reference backend has item 1 (K15 and K16, [ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md))
and full-width SwiGLU experts for Qwen4-35B-A3B ([ADR-014](ADRs/ADR-014-muse-qwen4.md)), the converter reads a
`tokenizer.json`, and the server has two more chat formats. The device has none of these kernels, and there is no
Qwen3-MoE adapter.

**What it would run at** `[ESTIMATE: step model at 225 GB/s; attention INT4-g32, Q2 screen, 10 launches
per block assumed; BF16 KV rows, every row read by every step]`:

| c1, K = 0 | Artifact | Weights per step | 5,633 tokens of context | 32,768 tokens | TP = 2 at 5,633 |
|---|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B, routed experts at 4.25 bpw | 16.8 GB | 1,608.8 MB | 10.84 ms, **92.3 tok/s** | 22.69 ms, 44.1 tok/s | ≈ 141 tok/s |
| Qwen3-30B-A3B, routed experts as trellis 3.0 | 12.6 GB | 1,342.6 MB | 9.65 ms, 103.6 tok/s | 21.51 ms, 46.5 tok/s | ≈ 154 tok/s |
| Qwen3-235B-A22B, routed experts at 4.25 bpw | 126.4 GB | 11,708.2 MB | does not fit: a Spark has 130.6 GB in all | | |
| Qwen3-235B-A22B, routed experts as trellis 3.0 | 93.1 GB | 9,623.4 MB | 49.97 ms, **20.0 tok/s** | 73.18 ms, 13.7 tok/s | ≈ 35 tok/s |

- **Dense attention pays for context on this machine.** Every step reads the K and V rows of every
  position: 98,304 B per token for the small model, 553.7 MB at 5,633 tokens (26% of the step) and
  3,221 MB at 32,768 (67%). NemoChonk-Nano reads at most 2,048 rows per DSA mixer, 30.3 MB per step at
  any length. FP8 KV rows would halve the term (104.1 and 64.4 tok/s on the first line) and are `lossy`.
- **The large model is where the pair earns its second machine.** At 3.0 bits it fits one Spark; TP = 2
  as ADR-009 designs it (both ranks map everything, nearly every tensor splits) would take it from 20 to
  about 35 tok/s. At 4.25 bpw it fits neither Spark whole and would need each rank to map only its rank
  view, which ADR-009 rejects for NemoChonk-Nano because it removes the fallback.
- Encoding its 227 B routed-expert weights at 14 state bits is two to three days of one Spark
  `[ESTIMATE: 2.5 × the 19–27 hours of ADR-010]`.

### 5.3 Llama adapter (rank 8)

`[PUBLISHED: config.json of unsloth/Meta-Llama-3.1-8B-Instruct and unsloth/Llama-3.3-70B-Instruct,
huggingface.co, 2026-12-21]`: 32 blocks of width 4,096 and 80 blocks of width 8,192; 8 KV heads; SwiGLU
MLPs of 14,336 and 28,672; vocabulary 128,256; 8.03 B and 70.55 B parameters.

| c1, K = 0, INT4-g32, Q2 screen, BF16 KV rows | Artifact | Weights per step | 5,633 tokens | 32,768 tokens | TP = 2 at 5,633 |
|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B | 5.6 GB | 4,199.1 MB | 22.77 ms, **43.9 tok/s** | 38.58 ms, 25.9 tok/s | ≈ 80 tok/s |
| Llama-3.3-70B | 42.6 GB | 39,901.6 MB | 187.57 ms, **5.3 tok/s** | 227.09 ms, 4.4 tok/s | ≈ 10 tok/s |

`[ESTIMATE: as in §5.2]`

- A dense model streams every weight for every token, so tok/s is the practical bandwidth divided by the
  artifact, nearly. There is no router to exploit; what the engine adds over a general server is the
  format and the step graph. That is why it ranks last among the models.
- It is also where TP = 2 comes closest to × 2, because almost nothing is read by both ranks.
- A trellis at 4.0 bits on its MLPs would be +8% (47.5 tok/s for 8 B) at the weight SQNR of §3.4.
- Beyond §5.2 it needs a tokenizer, a dialect and a SwiGLU epilogue for K03. Since then the reference backend runs
  this family, that epilogue included (`DenseArch`, [ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md)); the
  device does not, and there is no Llama chat dialect.

### 5.4 Vision input (rank 9)

- **Known**: the baseline holds a vision encoder of 3,339.2 MB `[STUDY §2.1]`; the artifact does not
  store it and version 1 is text-only ([SPEC.md](SPEC.md) §7, §11).
- **Buys**: image parts in `/v1/chat/completions`. Decode tok/s does not move: the encoder runs once per
  image during prefill, and the positions it produces are ordinary rows afterwards.
- **Costs**: 3.3 GB more resident at the baseline's precision; a new section kind in the artifact (a
  minor version); an encoder program whose projections and MLPs are K04 and whose attention is dense and
  bidirectional — the kernel family of §5.2 without the causal mask; image decoding and resizing on the
  host; a TTFT that grows by the encoder pass and by the image's positions.
- **The encoder's structure** was unknown when this was written. Since #123
  [P6_PIXTRAL_VISION_SPEC.md](P6_PIXTRAL_VISION_SPEC.md) has it, read from the checkpoint: the blocks, the widths,
  the patch size, the tensors and the preprocessing. A reference of the encoder and of the preprocessing runs on the
  CPU (`sparkplug_core::reference::vision`, `vision_preprocess`), as the oracle the device's encoder is tested against.
- **Built since**, as `serve --vision`: the encoder on the GPU, its weights in the artifact, and pictures in requests
  ([P6_VISION_GPU.md](P6_VISION_GPU.md)).
- It ranks after the adapters because it shares their one missing kernel family and adds no tok/s.

### 5.5 Pre-emption, priorities, more than 16 requests (rank 10)

[ROADMAP.md](ROADMAP.md) §10. The FIFO queue and the slot table are the only ordering in version 1
([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)). Nothing here moves c1, and for total throughput the pair
has a better answer first: TP = 2 at c8 is 504.5 tok/s against 391.0 for two independent engines with
four slots each `[ESTIMATE: ADR-009]`. Not estimated further. As revised, ADR-009 finds those two nearly as fast
with today's step, and for many streams it ships them (question 7).

## 6. Smaller ideas found while specifying tracks 1 and 3

| Idea | What it buys | Why not now |
|---|---|---|
| Both rails carry exchange payload | 2,994,688 B per step in 0.12 ms instead of 0.24: 175.9 → 177.7 tok/s `[ESTIMATE]` | the second rail carries the GDP checkpoint mirror of the fallback; decide after G-T1 |
| GPU-rung doorbell (NCCL's device-side interface) instead of the proxy thread | 18.0 → 16.7 µs per round trip `[PUBLISHED: arXiv 2511.15076, H100, InfiniBand]`; one core back | not known to work on a GB10; a build-time option of the kernel library |
| Indexer scan split by position under TP = 2 | exact; +3.3 tok/s at 131,072 tokens, +14.3 at 524,288 (§4) | pays only above 45,000 positions |
| A device-side Viterbi encoder | a recipe in hours instead of 76–108 hours at 16 state bits `[UNVERIFIED]` | the first artifact is encoded at 14 state bits in a day on the CPU |
| Rate per routed expert by route frequency | bytes per step are weighted by how often an expert is routed, the artifact by nothing: rarely routed experts can keep more bits at no cost in tok/s | needs route statistics from a served workload; the rate per record is in the directory of `TRELLIS_T16` since aff3763 (ADR-010, "The tensor") |
| LDLQ around the trellis (ADR-010's stage 2) | output error instead of weight error; what makes 1.5 bits thinkable | needs a calibration pass only an M2 engine can run |
| A rank maps only its rank view | a model larger than one Spark's memory (§5.2) | removes the fallback to TP = 1; no use for a 31.8 GB artifact |
| FP8 KV rows for dense-attention adapters | half the KV term of §5.2 and §5.3 | `lossy`; no such adapter runs on the device |

## 7. Considered and left out

- **A second cable.** One QSFP cage already presents both rails; owners report that a second cable adds
  nothing `[UNVERIFIED: ADR-009, context]`.
- **TP > 2.** There are two Sparks. The ring all-reduce stays in `crates/sparkplug-tp` for a world this
  project does not plan.
- **Pipeline parallelism** (half the blocks on each Spark): every token still streams every byte once, so
  c1 does not move.
- **Reading EXL3 files.** No published specification exists to read them against (ADR-010).
- **A trellis on DSA or latent projections.** Protected by
  [ADR-004](ADRs/ADR-004-w25-int4-mxfp8-quantization-recipe.md); see §3.5.

## 8. Order of work

1. **Version 1 first.** G-D0, G-D1, G-P1 and G-P2. Every figure above is a multiple of that outcome.
   On 6562d82 the last three pass, and G-D0 on tok/s but not on its bandwidth clause ([M2_NOTES.md](M2_NOTES.md) §1).
2. **Four measurements that need no engine work and decide the most**: the link between the Sparks (G-T0
   and G-T1 decide rank 1); `spark-real-bench` on the baseline (G-Q2 has no baseline result, and every
   `lossy` idea waits for it); G-E1 on a sample of real routed experts with the CPU prototype (decides
   rank 3 before a kernel is written); the indexer keys of one 131,072-token run (decide rank 5).
3. **L6**: one gate run, nothing built.
4. **TP = 2** as ADR-009 orders it.
5. **`exl3-2.0`** as ADR-010 orders it, then the L8 ladder from 4.0 bits downwards.
6. **The coarser indexer**, MTP block first.
7. **Adapters**: Qwen3-MoE, then Llama; vision after their attention kernel exists.

The SSD prefix cache is its own track and depends on none of the above. It is built (§5.1).

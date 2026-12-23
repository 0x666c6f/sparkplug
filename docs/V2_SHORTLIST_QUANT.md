# sparkplug — Version 2: a certified two-stage LM head, and hybrid trellis recipes at 1.75 to 2.0 bits

Two CPU prototypes and what they measure. `crates/sparkplug-shortlist` asks what it costs to make a
two-stage LM head *provably* equal to one exact pass over the vocabulary. `crates/sparkplug-exl3` gains an
optimizer that gives every MoE block, or every routed expert, its own trellis rate under a byte budget.
Nothing here is scheduled, nothing changes a version 1 interface, no kernel exists for either, and every
hit rate below comes from synthetic data. The two designs meet in one place: the trellis code of
[ADR-010](ADRs/ADR-010-exl3-trellis-quantization.md) is also the cheapest screen measured here.

Tags as in [SPEC.md](SPEC.md), with one added for projections and two used in a narrower sense:

- `[ROOFLINE]`: the step model of [SPEC.md](SPEC.md) §4.1 with no measured residual: streamed MB ÷
  bandwidth + 2.5 µs per launch, on one Spark ([GLOSSARY.md](GLOSSARY.md) has the tag without the launches).
  A bound of the model, not of the machine, and no forecast: M1 as built reached 92 % of its own, 60.9 of
  66.1 tok/s at K = 0 ([M1_NOTES.md](M1_NOTES.md) §3), and 6562d82 has made 72.4 since
  ([M2_NOTES.md](M2_NOTES.md) §1).
- `[ESTIMATE]` on a two-Spark figure: the TP = 2 model of
  [ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md), a roofline per rank plus exchanges whose cost
  nobody has measured.
- `[MEASURED: synthetic]`: computed by the benchmarks of §4 on the CPU of Spark A, 2026-12-21, on
  synthetic heads, hidden vectors and tensors. No GPU was used for anything on this page.

Three notes on names, because the task statement behind this work and the repository differ:

- The task names the model "Mistral-5-Nano-95B". The repository calls it **NemoChonk-Nano**
  ([GLOSSARY.md](GLOSSARY.md)); this page does too.
- The task names a vocabulary of "~131k" tokens. The LM head of NemoChonk-Nano has **262,144 vocabulary
  rows** of 3,072 weights ([SPEC.md](SPEC.md) §3.2); 131,072 is its default context limit. Head figures are
  given for both: 262,144 rows is the model, 131,072 rows is the task statement.
- [GLOSSARY.md](GLOSSARY.md) keeps *shortlist* for the fixed token list of the draft head and *draft* for
  a token proposed for a future position, and has no "layer". So stage 1 is the **screen**, the rows of one
  step are the **candidates**, stage 2 is the **rescore**, and rates go to **blocks**. Only the crate's name
  says shortlist. §5 lists the entries this page would add to the glossary.

## 1. Summary

| Built | Where | Checked by |
|---|---|---|
| A two-stage LM head with a certificate: screens with proven radii, exact rescore, proof of the argmax and of the sampled token, full-vocabulary fallback | `crates/sparkplug-shortlist` (new) | 63 unit tests, 4 integration tests, `benches/shortlist.rs` |
| A GB10 estimator for an LM head: FP16, INT8, INT4-g32, today's K13, two-stage | `sparkplug_shortlist::estimator` | tests against [SPEC.md](SPEC.md) §4.2 and §4.3 |
| Hybrid recipes: a quarter-bit ladder from 1.5 bits up, a knapsack allocator with a bound, a step simulation for one and two Sparks | `sparkplug_exl3::recipe`, split records in `matrix.rs`, TP = 2 in `budget.rs` | 65 unit tests, 4 integration tests, `benches/recipes.rs` |

**The two-stage head** (§2).

1. **It is lossless by construction, and that was checked.** Every path returns the token of
   `sparkplug_core::sampler` on the exact logits: a certified step because the certificate is a proof, any
   other step because the full head runs. 34,560 decisions on a head of [131,072, 3,072] and 17,280 on
   [262,144, 3,072], 9,691 of them certified, **0 different from the reference sampler**
   `[MEASURED: synthetic]`. That run predates the integration with main, whose 5b86c77 changed what
   `top_p` is measured against (§2.5); it was not repeated. The certificate follows the new rule, and its
   63 unit and 4 integration tests check it against today's sampler.
2. **One number decides whether a screen certifies**: its relative row error `‖w − q‖ / ‖w‖` against the
   *tolerated error* of the step, `(top logit − best logit left out) / (‖w‖ · gauge)`. For rows of one
   norm that is a difference of two cosines. The rule predicts every cell of the hit-rate table (§2.8).
3. **A proof costs bits.** The radius is a Cauchy–Schwarz bound, about `√3072 ≈ 55` times the error a
   screen really makes. Proving the argmax took 3.5 to 4 bits per weight in peaked and typical contexts,
   5 to 6 in flat ones, and 8 bits or a 32-direction basis plus 5 bits when 95 % of the energy of the
   hidden vector lies where the head reads nothing. Today's 2.5-bit Q2 code certified **no** step.
   Doubling the vocabulary lowers the tolerated error by 4 to 9 % and moves the screens on the edge one
   rung up, or out.
4. **Against an exact FP16 head it pays**: 3.9 to 4.5 times fewer bytes per final hidden vector, and at
   262,144 rows 84.6 → 106.8 to 108.2 tok/s on one Spark `[ROOFLINE]`, with the FP16 token proven, at
   half the bytes of an INT8 pass that proves nothing (§2.9).
5. **Against the head the product has it does not.** The exact head of NemoChonk-Nano is INT4-g32 at
   4.625 bpw. A certified screen of 3.6 to 4 bits saves 56 to 104 MB of that pass (+1.3 to +2.5 tok/s)
   and costs 106 to 155 MB *more* than today's unproven Q2 screen (−2.7 to −3.9 tok/s). The whole head is
   6.3 % of the bytes of a step: with no head at all the step is 117.9 tok/s.
6. **Sampling needs one to two bits more** than the argmax: `min_p` needs the rows left out to be below
   the `min_p` floor, `top_p` a bound of the weight it is measured against, which is the normalizer when
   neither `min_p` nor `top_k` cuts (§2.5, §2.8).
7. **The margin rule of K13 picked no wrong token** on any of the 5,558 synthetic steps it decided. The
   synthetic data does not show K13 to be unsafe; it shows what replacing a tuned margin by a proof would
   cost.
8. **What decides it for the real model is one CPU measurement** (§2.10): the tolerated error on recorded
   final hidden vectors, with and without a small basis. If it is above 0.34, today's Q2 screen plus
   1 MB of radii is already a proof.

**Hybrid recipes** (§3).

1. A 1.75-bit record is `W1` at 1.5 bits and `W2` at 2.0 bits in one record: two half-bit codes of
   ADR-010, no new code, 9.93 dB.
2. **tok/s follows the byte budget, not the recipe**: 116.5 / 114.8 / 113.2 tok/s on one Spark
   `[ROOFLINE]` and 182.8 / 180.8 / 178.7 on two `[ESTIMATE]` at the bytes of 1.75 / 1.875 / 2.0 bits,
   against 111.0 and 175.9 for W25.
3. **Uneven rates buy little unless sensitivities spread widely.** With early blocks weighing 4 : 1 the
   hybrid gains 0.08 dB of weighted SQNR over `exl3-2.0` at its bytes, where the bound for that spread
   is 0.24 dB, and up to 0.41 dB over a quarter-bit record. A quarter bit of budget is worth 1.7 dB. A
   spread of 100 : 1 would make the gain 1.4 dB.
4. Sensitivities and route statistics are assumptions. The allocator takes a table per block the day a
   calibration pass produces one.

## 2. A certified two-stage LM head

**Today.** K13 ([CUDA_KERNELS.md](CUDA_KERNELS.md)) scores all 262,144 rows with a 2.5-bit Q2 screen
(251.7 MB), takes the 16 best scores and every score within a margin of 10.0 of the best as candidates,
and rescores those from their INT4-g32 tiles (3.4 MB working figure). More than 512 candidates overflow to
the full INT4-g32 head (465.6 MB). The screen "is an approximation by design; its safety comes from the
rescore margin, not from its own accuracy" ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.7), and its test is
empirical: the exact argmax among the candidates on 100 % of a 10,000-row calibration set, and the audit
P-13.

**The question.** What does it take to replace "margin 10 was enough on the calibration set" by "this
token is the token of the full head", step by step, at run time? The answer has two parts: a design that
makes the claim true whatever the data (§2.1 to §2.6), and a measurement of how often the cheap path
proves itself (§2.7 to §2.9), which depends entirely on the data.

### 2.1 The screen

A screen ([`screen.rs`](../crates/sparkplug-shortlist/src/screen.rs)) returns, for one final hidden vector
`h` and every vocabulary row `i`, a score and a radius with `|S_i − score_i| ≤ radius_i`, where `S_i` is
the exact sum of §2.3. Nothing else is asked of it. Five are built:

| Screen | Stores per row | Score | Bits per weight at 3,072 |
|---|---|---|---|
| `QuantizedScreen::uniform` | `b`-bit codes, one FP16 unit, one radius | `unit · (codes · h)` | `b` + 0.016 |
| `QuantizedScreen::q2_g64` | the Q2 code of K13: 2-bit codes, FP16 step and offset per 64 columns; one radius | `q · h` | 2.510 |
| `trellis::trellis_screen` | the trellis code of ADR-010 at a half-bit rate; one radius | `q · h` | rate + 0.078 |
| `LowRankScreen` | FP16 coordinates in a basis of `r` directions, optional `b`-bit codes of the rest, four radii; the basis once | `â · c + unit · (codes · r)` | `b` + 0.221 at rank 32 |
| `ExactRows` | the row as the exact head has it | the exact sum | 16, or 4.625 |

`TieredScreen` puts one screen on each range of rows. With token ids in frequency order that is a
frequency-tiered screen: exact rows for a hot tier, more bits for the frequent rows, fewer for the tail.

### 2.2 Radii and gauges

A radius is a product of two norms. The **stored radius** is a norm of what the screen leaves out of a
row, computed once when the screen is built, 4 bytes per row. The **gauge** is a norm of the hidden vector,
computed once per step. Cauchy–Schwarz gives the bound.

- Quantized codes, Q2, trellis: `|w·h − q·h| ≤ ‖w − q‖ · ‖h‖`. One radius, one gauge.
- Low rank plus rest: with a basis `P`, `c = P h` and `r = h − Pᵀc`,
  `w·h − score = (P w − â)·c + (w − Pᵀâ − q)·r + â·(P r)`. The identity holds for any `P`, orthonormal or
  not, because `h = Pᵀc + r` by construction. Four radii bound the three terms and the rounding; their
  gauges are `‖c‖`, `‖r‖`, `‖P r‖` and `‖h‖ + ‖c‖`. The term that matters is the second: **the codes of
  the rest are gauged by the norm of the hidden vector outside the basis**. A basis that holds a share
  `a` of the energy of `h` shrinks that radius by `√(1 − a)`. `Basis::calibrate` finds such directions
  from recorded hidden vectors by block power iteration. The `rank` it is asked for is the most it returns: where
  the vectors span fewer directions, the first round drops what none of them has, and the basis has fewer. One
  recorded vector gives a basis of rank 1, whatever was asked for. Read the rank from the basis (`Basis::rank`).
- Exact rows: radius 0.

The bound is loose by design. The error a quantized row really makes on a hidden vector that is not
aligned with it is about `‖w − q‖ · ‖h‖ / √dim`: the radius is `√3072 ≈ 55` times larger. That factor is
the price of a proof, and it is why a certified screen needs more bits than a tuned one.

**The joint radius.** The radii bound the rows one by one: any row may be off by its whole radius. All rows
at once cannot be, for `‖(W − Q) h‖₂ ≤ σ(W − Q) · ‖h‖`, with the largest singular value in place of the norm
of a row. That is one more number per screen, made from the head by `with_joint_radius` at the price of
`V · dim² / 2` multiply-adds, once, and it adds no byte to a step. The low-rank screen has one per term, with
the gauges above, and tiers add theirs in squares. For random errors it is a budget that pays the whole
radius of about `(1 + √(V / dim))² ≈ 57` of 131,072 rows `[ESTIMATE]`. It does nothing for the argmax, where
one wrong row is enough. It is for sums over the rows left out (§2.5).

The number has to be proven like any other. Power iteration approaches `σ` from below, so it proves nothing.
[`spectral.rs`](../crates/sparkplug-shortlist/src/spectral.rs) tests bounds instead: if `μ·I − EᵀE` has a
Cholesky factorization, no singular value of `E` is above `√μ`, but for a rounding error with a bound of its
own.

### 2.3 The arithmetic

[`fp.rs`](../crates/sparkplug-shortlist/src/fp.rs). A logit is `(S as f32)`, where `S` is a dot product in
`f64` with a fixed order of additions: the same inputs give the same bits in the full pass and in the
rescore, so "exact" means bit for bit. Products of two `f32` values are exact in `f64`; the additions cost
less than `n · 2⁻⁵³` of `‖w‖·‖h‖`. Every bound adds a slack of `2⁻³⁰` of the norm products, which covers
vectors up to 2²⁰ long with a margin of four. Norms are rounded up, stored radii are rounded up to the
next `f32`, every comparison of the certificate is guarded by the same slack, and a bound cast to `f32`
stays a bound because rounding to nearest is monotone. The squares of singles stay within the range of a
double. Those of a basis or a matrix of doubles may not, and then norms and singular values are taken at
another scale, a power of two, so that no digit changes.

### 2.4 Candidates and the argmax

[`verify.rs`](../crates/sparkplug-shortlist/src/verify.rs). The candidates are the `M` rows with the
highest **upper bounds** `score + radius`, with `M` from a ladder: 256, then 1,024, then 4,096. `θ`, the
highest upper bound left out, is above every exact logit left out. The candidates are rescored exactly. A
candidate whose logit is above `θ` is **safe**: no row left out can be ranked before it, so the safe
candidates are the first entries of the order the reference sampler sorts the whole vocabulary into.

- **Temperature 0**: one safe candidate proves the argmax, ties included (`Proof::Top1`).
- No safe candidate: the next rung adds candidates and tries again. After the last rung the full head
  runs.

Two counts describe a step, and the difference between them is the main thing this prototype learned:

| | Definition | Slack | Known |
|---|---|---|---|
| `Screened::needed()` | rows whose upper bound reaches the best *lower* bound | two radii | from the screen alone |
| `Screened::enough(top)` | rows whose upper bound reaches the best *exact* logit | one radius | once the top row is rescored |

The certificate holds at `M` candidates **if and only if** `enough ≤ M`; an integration test checks the
equivalence rung by rung. Because a screen's real error is a 55th of its radius, the upper bound of a row
is its logit plus one radius, and the top logit has to clear the rows left out by *one* radius. `needed`
asks for two. With 4-bit codes on peaked contexts the medians are **174 against 130,854** of 131,072
rows `[MEASURED: synthetic]`: a head that chose its candidate count from the screen alone would rescore
the whole vocabulary on steps a ladder of 256 certifies.

**The sizing rule.** A screen of relative row error `η = ‖w − q‖ / ‖w‖` certifies with `M` candidates when

```text
η  <  tolerated error  =  (z_top − z_(M+1)) / (‖w‖ · gauge)
```

`z_(M+1)` being the best logit left out. For rows of one norm and a quantized screen (gauge `‖h‖`) the
right side is `cos(h, w_top) − cos(h, w_(M+1))`: the hidden vector has to stand closer to the row of its
token than to the `(M+1)`-th row by more than the screen's relative error. If the other logits are
Gaussian with standard deviation `σ` and the top logit is `t·σ` above their mean, the right side is
`(t − b) / (√dim · g)`, `b` the level `M` of the rows exceed and `g` the gauge over `σ·√dim / ‖w‖`
(`estimator::largest_relative_error`):

| Top logit 9 σ, 1,024 candidates | Tolerated error | Fits |
|---|---:|---|
| 131,072 rows, no preferred direction | 0.1188 | 4-bit codes (0.107), not 3-bit (0.193) |
| 262,144 rows | 0.1144 | the same |
| 131,072 rows, 4,096 candidates | 0.1288 | the same: a longer ladder buys little |
| 95 % of `‖h‖²` where the rows read nothing, quantized screen | 0.0266 | 7 bits, not 6 |
| the same with a basis that holds that 95 % | 0.1188 | 4-bit codes of the rest |

**A probe in front of the ladder.** K13 has no ladder; it has a floor of 16, a threshold and a cap. The same
proof fits that shape, and since 2d0ecb0 (2026-12-23) the crate has it: `TwoStageHead::with_probe(rows)`, with
`TwoStageHead::PROBE` = 16 for the floor of K13, and no probe by default. The rows with the best scores are
rescored first, and the best exact logit `z_b` among them is the threshold: every row with
`upper bound ≥ z_b` is a candidate too. At temperature 0 these prove the argmax. If the top row is in the
probe, they are the `enough` rows any proof needs and the rest of the probe. If it is not, `z_b` is lower and
they are more, but prove as much. If they do not fit the last rung, no rung is tried and the full head runs.
Above temperature 0 the ladder goes on from there, no further than the rows `min_p` and `top_k` can keep.

On synthetic contexts at 2,048 rows, with rungs of 64 and 512, a step at temperature 0 rescores 3.5 times
fewer rows behind a probe than by the ladder alone, and a sampler 2.1 times fewer, with as many full passes
(2d0ecb0; two unit tests hold the first above 3 and the second above 2). The tables of §2.8 and §2.9 are of
the ladder alone.

A kernel of that shape is not built. The screen kernel needs one more multiply-add per row and 4 bytes of
radius per row (1.0 MB for 262,144 rows).

### 2.5 Sampling

At a temperature above 0 the reference sampler turns logits into weights `exp((z − z_top) / T)` (with
`numerics::exp64`, the bits K14 has on the device), keeps by `min_p`, sorts what it kept, cuts by `top_k`
and `top_p`, and draws by inverse CDF from a seeded uniform. The rows left out enter its decisions in one
way only: through `W₁`, the weight `min_p` and `top_k` keep, which `top_p` is measured against (as main
has it since 5b86c77; before, `top_p` was measured against the whole vocabulary). Where neither cuts,
`W₁` is the normalizer `Z`, the sum of the weights of the whole vocabulary, and the intervals of the rows
left out bound it: `Z ∈ [rescored + Σ exp(lower), rescored + Σ exp(upper)]`. Where their cut lies among
the safe candidates, `W₁` is the weight of the safe candidates up to it, and the rows left out do not
enter at all.

A screen with a joint radius `J` (§2.2) gives a second bound of what the rows left out weigh, and the
certificate takes the tighter one at either end
([`tail.rs`](../crates/sparkplug-shortlist/src/tail.rs)). The errors `x_i` of their scores satisfy
`Σ x_i² ≤ J²` besides `|x_i| ≤ radius_i`. From above, `eᵗ ≤ 1 + t + φ·t²` for every error `t = x_i / T` within
its radius, and a price for the budget `J²` splits the sum into its rows; every price gives a bound, and a
bisection finds a good one. From below, with the weights `ω` at the scores and their sum `A`, the rows weigh
at least `A · exp(−(J / T) · ‖ω‖ / A)`, by Jensen's inequality and Cauchy–Schwarz.

- `min_p` does not involve `Z`: a row is kept when its weight is at least `min_p`. The cut is proven when
  it falls inside the safe candidates, or when `θ` itself is below the floor. That asks for the argmax
  condition with the gap shortened by `T · ln(1 / min_p)`: 3.9 logits at `min_p` 0.02, 5.3 at the 0.005 of
  K13's eligibility rule.
- `top_k` is a count.
- `top_p` cuts where the cumulative weight reaches `top_p · W₁`. The kept count is monotone in `W₁`, so
  the two ends of its bound bracket it.
- The draw is monotone in the kept weight, so the two ends bracket the drawn index too.

If the kept count is one number and lies within the safe candidates, the kept set is proven and with it
the token for any seed (`Proof::Set`). If only the drawn token is the same at both ends, that token is
proven for this seed and position (`Proof::Draw`). Otherwise the next rung, then the full head. A decision
returns at the first rung with any proof, so a `Draw` at 256 candidates is not traded for a `Set` that
1,024 might give. A decision also carries bounds of the token's log-probability and of the kept count.

### 2.6 The fallback, and what "lossless" rests on

When no rung certifies, `sample_logits` runs on the exact logits of every row. So the claim "the token is
the token of the full head" has two legs: a proof (§2.4, §2.5) on certified steps, and identity on the
others. The certificate only decides how many bytes a step costs.

The proof is of the head the screen was built from, so the crate ties the two together. An `ExactHead` has a
digest of its rows; a screen remembers that of the rows it was built from, and a screened step that of its
head. `TwoStageHead::new` refuses a screen of other rows, tiers in another order included
(`Screen::check_source`), `with_joint_radius` another head, and `decide` a step that was screened for another
head. A step of another screen of the same head will do: a bound is a bound. A screen that does not remember
its rows, the default of the trait, is taken at its word.

What checks it:

- **Unit tests** (63): the dot product and the rounding directions; norms, bases and singular values at every
  scale a double has; every screen's bound on every row, including a basis that is not orthonormal; the joint
  radius against the hidden vector that is worst for all rows together, and the bound it gives of the rows
  left out against errors chosen to move their weight as far as both radii allow; the Q2 code against the
  figures of its format; the certificate against the reference sampler on small heads, by the ladder alone and
  behind a probe, with ties, a vocabulary smaller than a rung, rows whose bound is not a number (candidates
  before any other) and a step screened for a shorter ladder (refused); screens, tiers and steps of other rows
  (refused).
- **A negative control** among them: a hidden vector built along the quantization error of one row, so
  that the row with the highest logit has one of the lowest scores. The certified head returns it. The
  margin rule on the same scores returns another token, and so does a certificate fed radii fifty times
  too small: the proof is exactly as good as the radii. A joint radius a hundred times too small proves
  draws that are not the sampler's, and a screen that does not tell that it is of another head proves wrong
  tokens, on 30 of 60 steps (2d0ecb0).
- **`tests/lossless.rs`** (4): 14 screens × 6 regimes × 5 contexts × 8 requests on a head of [2,048, 512], by
  the ladder alone and behind a probe: every interval holds its logit, `enough ≤ needed`, the token and the
  bounds of log-probability and kept count agree with the sampler (`sample_logits`, and `kept_candidates` with
  its cuts), an exact screen certifies every step, a basis alone none. The first rung that holds `enough`
  candidates is the rung that certifies, exactly. At the model's dimension (3,072) one radius decides: 4-bit
  codes certify every peaked step at 256 candidates and 3-bit codes none. The fourth test draws 2,000 small
  heads no model would have, each with a screen of any kind but the trellis and ten requests from the ends of
  their ranges, by a ladder alone and behind a probe. `SHORTLIST_CASES` asks for more: 100,000 gave no wrong
  token and no false bound (2d0ecb0).
- **The benchmark** compares every decision with the reference sampler on the full exact logits and
  prints the count that differ: 0 of 34,560 at 131,072 rows (6,697 certified), 0 of 17,280 at 262,144
  rows (2,994 certified), measured before the `top_p` rule of §2.5 changed and not repeated since.

What it does not cover: logprobs of other tokens, logit bias and penalties (K13 sends those requests to the
full head too), and the rounding of a GPU kernel, which has to be bounded and added to the radius
(§2.10).

### 2.7 Synthetic contexts

[`synth.rs`](../crates/sparkplug-shortlist/src/synth.rs). Everything in this section is an
`[ASSUMPTION]` about a model nobody has measured for this purpose.

- **Head.** Token ids are frequency ranks of a Zipfian unigram law, `f(i) ∝ 1 / (i + 1)`. A row is an
  isotropic Gaussian vector of norm about 1, orthogonal to a 16-dimensional *blind* subspace, plus a
  log-frequency prior along the first blind direction.
- **Context.** A final hidden vector is the shortest vector that gives `n` tokens, drawn from the unigram
  law, the logits `peak − s · ln k` for `k = 1 … n`, so that their probabilities fall as `k^(−s)`: a
  Zipfian next-token distribution. Isotropic noise brings the other logits to a standard deviation of 2.
  An **anisotropic** context adds a component in the blind subspace about four times as long as the
  rest: 95 % of `‖h‖²` where the rows read nothing but the prior. It stands for a common direction and a
  few high-variance ones; whether the final hidden vectors of NemoChonk-Nano have them is `[UNVERIFIED]`.

| Regime | `s`, `n`, peak | `‖h‖` | Share of `‖h‖²` blind | cos(h, top row) | p(top) at T = 1 | Top logit above the mean of the others | Top logit minus the 257th / 1,025th / 4,097th | Tolerated error at 1,024: quantized | with the rank-32 basis |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| peaked, isotropic | 4, 16, 18 | 110.6 | 0.005 | 0.163 | 0.912 | 9.0 σ | 12.2 / 13.2 / 14.3 | 0.1194 | 0.1201 |
| typical, isotropic | 2, 64, 18 | 110.5 | 0.011 | 0.163 | 0.608 | 9.1 σ | 12.1 / 13.1 / 14.3 | 0.1192 | 0.1204 |
| flat, isotropic | 1.2, 256, 14 | 142.1 | 0.036 | 0.099 | 0.152 | 5.6 σ | 6.0 / 7.6 / 9.2 | 0.0539 | 0.0552 |
| peaked, anisotropic | 4, 16, 18 | 479.2 | 0.946 | 0.038 | 0.860 | 7.9 σ | 10.4 / 11.9 / 13.4 | 0.0250 | 0.0983 |
| typical, anisotropic | 2, 64, 18 | 481.6 | 0.947 | 0.038 | 0.589 | 8.0 σ | 10.2 / 11.8 / 13.4 | 0.0248 | 0.0986 |
| flat, anisotropic | 1.2, 256, 14 | 484.4 | 0.949 | 0.029 | 0.145 | 6.2 σ | 5.9 / 7.7 / 9.4 | 0.0160 | 0.0645 |

`[MEASURED: synthetic]` means over 64 contexts, head [131,072, 3,072]. The Gaussian model of §2.4 gives
0.1192, 0.1194, 0.0555, 0.0231, 0.0230 and 0.0155 for the quantized column. The basis was calibrated on 96
anisotropic contexts no regime measures; it holds 93.5 to 93.8 % of the energy of the anisotropic hidden
vectors above.

Two things about these regimes matter when reading the results. The peaked and typical ones resemble what
K13 is tuned for: its margin rule picks 74 and 129 candidates there with the Q2 code, the order of its
working figure of 40 candidate tiles. The flat ones do not: more than 4,096 rows lie within 10 logits of
the top, so the margin rule overflows on every flat step whatever the screen. And anisotropy has two
readings. Here the blind energy adds nothing to the spread of the logits, so a quantized screen loses a
factor `√(1 − a)` and a basis wins it back. If the rows of a real head do read the strong directions, a
basis *gains* that factor on an isotropic baseline instead. Which one NemoChonk-Nano is: `[UNVERIFIED]`.

### 2.8 Hit rates and bytes

`[MEASURED: synthetic]` for the whole section: head [131,072, 3,072], 64 contexts per regime, trellis
encoder at `L` = 12, 11 min 54 s on 20 cores. The run at 262,144 rows follows the tables.

**The screens.** MB is what one step streams for 131,072 rows; radii and scales are included.

| Screen | Stored bpw | MB per step | Relative row error | SQNR dB |
|---|---:|---:|---:|---:|
| Q2 g64 (the code of K13) | 2.510 | 126.4 | 0.3375 | 9.44 |
| uniform 2-bit | 2.016 | 101.4 | 0.3447 | 9.25 |
| trellis 2.0-bit | 2.078 | 104.6 | 0.2699 | 11.38 |
| uniform 3-bit | 3.016 | 151.8 | 0.1934 | 14.27 |
| trellis 3.0-bit | 3.078 | 154.9 | 0.1401 | 17.07 |
| trellis 3.5-bit | 3.578 | 180.1 | 0.1018 | 19.85 |
| uniform 4-bit | 4.016 | 202.1 | 0.1074 | 19.38 |
| trellis 4.0-bit | 4.078 | 205.3 | 0.0743 | 22.58 |
| uniform 5-bit | 5.016 | 252.4 | 0.0608 | 24.32 |
| uniform 6-bit | 6.016 | 302.8 | 0.0325 | 29.77 |
| uniform 8-bit | 8.016 | 403.4 | 0.0088 | 41.08 |
| rank 32 exact, no rest | 0.216 | 10.9 | — | — |
| rank 32 exact + 4-bit / 5-bit / 6-bit rest | 4.221 / 5.221 / 6.221 | 212.5 / 262.8 / 313.1 | — | — |
| tiers A: 4,096 exact rows, 28,672 at 5 bits, 98,304 at 4 bits | 4.609 | 232.0 | — | — |
| tiers B: rank 32 + rest of 6 bits (4,096 rows), 5 bits (28,672), 4 bits (98,304) | 4.518 | 227.4 | — | — |

The trellis encoder took 72 to 106 s per screen on 20 cores at `L` = 12; every other screen under 1 s,
the Q2 code 10 s. (2026-12-23: that was the encoder before 9ee1d4c. The present one writes the same bit streams
and is three to five times as fast at 14 and 16 state bits, [ADR-010](ADRs/ADR-010-exl3-trellis-quantization.md),
"Encoding cost".)

**Temperature 0.** Share of steps certified with 256 / by 1,024 / by 4,096 candidates, in percent. One
number means all three.

| Screen | peaked, iso | typical, iso | flat, iso | peaked, aniso | typical, aniso | flat, aniso |
|---|---|---|---|---|---|---|
| Q2 g64; uniform 2-bit, 3-bit; trellis 2.0, 3.0; rank 32 with no rest or a 3-bit rest | 0 | 0 | 0 | 0 | 0 | 0 |
| trellis 3.5-bit | **100** | **100** | 0 | 0 | 0 | 0 |
| uniform 4-bit | **100** | **100** | 0 | 0 | 0 | 0 |
| trellis 4.0-bit | 100 | 100 | 0 | 0 | 0 | 0 |
| tiers A | 100 | 100 | 0 | 0 | 0 | 0 |
| uniform 5-bit | 100 | 100 | 0 / 0 / 100 | 0 | 0 | 0 |
| uniform 6-bit | 100 | 100 | **100** | 0 / 0 / 1.6 | 0 / 0 / 1.6 | 0 |
| uniform 8-bit | 100 | 100 | 100 | 100 | 100 | 100 |
| rank 32 + 4-bit rest | 100 | 100 | 0 | 0 / 0 / 82.8 | 0 / 0 / 84.4 | 0 |
| tiers B | 100 | 100 | 0 | 3.1 / 84.4 / **100** | 4.7 / 85.9 / **100** | 0 |
| rank 32 + 5-bit rest | 100 | 100 | 0 / 0 / 100 | **100** | **100** | 0 / 92.2 / 100 |
| rank 32 + 6-bit rest | 100 | 100 | 100 | 100 | 100 | **100** |

Every cell follows from the sizing rule. Peaked, isotropic: the tolerated error is 0.110 / 0.119 / 0.129
at the three rungs, so 0.107 (4 bits) and 0.102 (trellis 3.5) pass at the first and 0.140 (trellis 3.0)
fails at the last, with 13,233 rows still reaching the top. Flat, isotropic: 0.042 / 0.054 / 0.065, so
0.061 (5 bits) passes only at 4,096. Anisotropic: 0.022 / 0.025 / 0.028 for a quantized screen, which
only 8 bits meet, and 0.085 / 0.097 / 0.110 with the basis, where a 4-bit rest at 0.107 is on the edge
and a 5-bit rest is not.

What the other screens show:

- **The Q2 code and every 2-bit code certify nothing**, anywhere: the radius of the Q2 code is 37 logits
  or more where the gap is 13 or less. Every one of its 131,072 upper bounds reaches the top logit.
- **A basis alone is not a screen.** At 0.216 bpw it knows the part of a row the hidden vector is long
  in, and in these contexts that part says nothing about which token wins. It is a way to shrink the
  gauge of a quantized rest.
- **Frequency tiers pay only where frequency decides the competition.** The certificate depends on the
  radii of the rows that are *not* the answer, and those are the mass of the vocabulary. Tiers A cost
  0.6 bpw more than 4-bit codes and certify the same steps. Tiers B are the cheapest certified head of
  the peaked and typical anisotropic regimes, where the prior lifts frequent tokens into the competition:
  0.3 bpw over a 4-bit rest buys the last 16 % of the steps, 0.7 bpw under a 5-bit rest.
- **The trellis is the cheapest screen where a quantized screen works**: 3.5 bits do what 4 uniform
  bits do, 22 MB per step lower at 131,072 rows.

**Bytes.** Total MB per final hidden vector (screen, rescored rows at FP16, full pass where no rung
certified) and how many times fewer that is than an FP16 pass over 131,072 rows (805.3 MB).

| Screen | peaked and typical, iso | flat, iso | peaked / typical, aniso | flat, aniso |
|---|---|---|---|---|
| trellis 3.5-bit | **181.7 (4.43×)** | 1,010.6 (0.80×) | 1,010.6 (0.80×) | 1,010.6 (0.80×) |
| uniform 4-bit | 203.7 (3.95×) | 1,032.6 (0.78×) | 1,032.6 (0.78×) | 1,032.6 (0.78×) |
| trellis 4.0-bit | 206.8 (3.89×) | 1,035.7 (0.78×) | 1,035.7 (0.78×) | 1,035.7 (0.78×) |
| rank 32 + 4-bit rest | 214.0 (3.76×) | 1,042.9 (0.77×) | 376.0 (2.14×) / 363.5 (2.22×) | 1,042.9 (0.77×) |
| tiers B | 229.0 (3.52×) | 1,057.9 (0.76×) | **236.5 / 236.1 (3.41×)** | 1,057.9 (0.76×) |
| uniform 5-bit | 254.0 (3.17×) | **277.6 (2.90×)** | 1,082.9 (0.74×) | 1,082.9 (0.74×) |
| rank 32 + 5-bit rest | 264.4 (3.05×) | 288.0 (2.80×) | 264.4 (3.05×) | **270.6 (2.98×)** |
| uniform 6-bit | 304.3 (2.65×) | 304.3 (2.65×) | 1,120.7 (0.72×) | 1,133.2 (0.71×) |
| rank 32 + 6-bit rest | 314.7 (2.56×) | 314.7 (2.56×) | 314.7 (2.56×) | 314.7 (2.56×) |
| uniform 8-bit | 405.0 (1.99×) | 405.0 (1.99×) | 405.0 (1.99×) | 405.0 (1.99×) |
| Q2 g64 | 956.8 (0.84×) | 956.8 (0.84×) | 956.8 (0.84×) | 956.8 (0.84×) |

- **A screen that fails is dearer than no screen**: it streams itself, the last rung and the full pass
  (behind the probe of §2.4 it is 16 rows and not the last rung, where no rung can prove the argmax).
  A two-stage head needs a screen sized for the hard contexts of its traffic, or a cheap way to know in
  advance that a step is hard.
- **The rescore is 1 % of the bytes if it reads rows, and not if it reads tiles.** 256 candidates are
  1.6 MB by row. They lie in 236 to 249 distinct 16-row tiles, 24 MB if a candidate costs its tile as in
  `head_int4_rescore`: 3.55× instead of 3.95× for 4-bit codes. At 4,096 candidates the tiles are 39 % of
  the vocabulary and the last rung is worth 1.42× instead of 2.90×. A certified head wants a row gather,
  or a screen that certifies by 1,024.
- **Eight bits certify every regime** at the bytes of an INT8 pass (405.0 against 402.9 MB), with the
  FP16 token instead of an INT8 approximation of it.

**At 262,144 rows**, the vocabulary of the model: 32 contexts per regime, 18 min 20 s. Twice the rows put
more of them near the top. The gaps shrink by 0.2 to 0.8 logits and the tolerated error by 4 to 9 %:
0.115 instead of 0.119 for the peaked regime at 1,024 candidates, 0.050 instead of 0.054 for the flat
one, 0.023 instead of 0.025 for the anisotropic ones. Of the 108 cells of the hit-rate table 93 do not
change. The 15 that do are the screens that stood on the edge:

| Screen | Regime | 131,072 rows | 262,144 rows |
|---|---|---|---|
| uniform 4-bit | peaked and typical, iso | 100 | 0 / 100 / 100 |
| rank 32 + 4-bit rest | peaked; typical, iso | 100 | 9.4 / 100 / 100; 3.1 / 100 / 100 |
| tiers A | peaked; typical, iso | 100 | 87.5 / 100 / 100; 90.6 / 100 / 100 |
| uniform 5-bit | flat, iso | 0 / 0 / 100 | 0 / 0 / 25.0 |
| rank 32 + 5-bit rest | flat, iso | 0 / 0 / 100 | 0 / 0 / 84.4 |
| uniform 6-bit | peaked and typical, aniso | 0 / 0 / 1.6 | 0 |
| rank 32 + 4-bit rest | peaked; typical, aniso | 0 / 0 / 82.8; 0 / 0 / 84.4 | 0 / 0 / 12.5 |
| tiers B | peaked; typical, aniso | 3.1 / 84.4 / 100; 4.7 / 85.9 / 100 | 0 / 43.8 / 93.8; 3.1 / 50.0 / 96.9 |
| rank 32 + 5-bit rest | flat, aniso | 0 / 92.2 / 100 | 0 / 6.2 / 100 |

The trellis at 3.5 bits still certifies every peaked and typical step with 256 candidates (107 and 154
would do at the median): 361.8 MB per final hidden vector against 1,610.6 for the FP16 pass, 4.45×.
4-bit codes need the second rung (332 and 364 at the median): 410.5 MB, 3.92×. In the peaked and typical
anisotropic regimes the cheapest head that certifies every step is now the basis with a 5-bit rest
(526.8 MB, 3.06×); tiers B leave 3 to 6 % of the steps to the full pass (571.2 and 519.6 MB). The flat
isotropic regime now needs 6 bits. The flat anisotropic one still certifies with the basis and a 5-bit
rest, but only at 4,096 candidates.

**Sampling.** Share of steps with the kept set proven / only the drawn token proven / decided by the full
pass, in percent, at 131,072 rows.

| Request | Screen | peaked, iso | typical, iso | flat, iso | peaked, aniso | typical, aniso | flat, aniso |
|---|---|---|---|---|---|---|---|
| T = 1, `min_p` 0.02 | uniform 4-bit | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| | trellis 4.0-bit | 100 / 0 / 0 | 98 / 2 / 0 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| | uniform 5-bit | 100 / 0 / 0 | 100 / 0 / 0 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| | uniform 6-bit | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| | rank 32 + 5-bit rest | 100 / 0 / 0 | 100 / 0 / 0 | 0 / 0 / 100 | 98 / 2 / 0 | 98 / 2 / 0 | 0 / 0 / 100 |
| | rank 32 + 6-bit rest | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 98 / 2 / 0 |
| | uniform 8-bit | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 |
| T = 0.7, `top_k` 40, `top_p` 0.95 | uniform 4-bit | 0 / 36 / 64 | 0 / 36 / 64 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| | trellis 4.0-bit | 0 / 97 / 3 | 0 / 92 / 8 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| | uniform 5-bit | 0 / 97 / 3 | 0 / 92 / 8 | 0 / 3 / 97 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| | uniform 6-bit | 100 / 0 / 0 | 100 / 0 / 0 | 59 / 41 / 0 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| | rank 32 + 5-bit rest | 0 / 97 / 3 | 0 / 92 / 8 | 0 / 5 / 95 | 0 / 97 / 3 | 0 / 92 / 8 | 0 / 23 / 77 |
| | rank 32 + 6-bit rest | 100 / 0 / 0 | 100 / 0 / 0 | 50 / 50 / 0 | 5 / 95 / 0 | 3 / 97 / 0 | 23 / 77 / 0 |
| | uniform 8-bit | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 | 5 / 95 / 0 | 2 / 97 / 2 | 42 / 58 / 0 |
| T = 1, `top_p` 0.9 | uniform 5-bit | 0 / 12 / 88 | 0 / 11 / 89 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| | uniform 6-bit | 0 / 83 / 17 | 0 / 58 / 42 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| | rank 32 + 6-bit rest | 0 / 83 / 17 | 0 / 61 / 39 | 0 / 0 / 100 | 0 / 56 / 44 | 0 / 42 / 58 | 0 / 3 / 97 |
| | uniform 8-bit | 3 / 97 / 0 | 5 / 95 / 0 | 0 / 9 / 91 | 0 / 50 / 50 | 0 / 36 / 64 | 0 / 2 / 98 |
| T = 1, nothing cut | uniform 6-bit | 0 / 73 / 27 | 0 / 53 / 47 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| | uniform 8-bit | 0 / 94 / 6 | 0 / 84 / 16 | 0 / 9 / 91 | 0 / 45 / 55 | 0 / 31 / 69 | 0 / 2 / 98 |

The rows of T = 0.7, `top_k` 40, `top_p` 0.95 were measured when `top_p` was measured against the whole
vocabulary, and have not been measured again since the rule changed (§2.5): `top_p` now cuts against the
weight of the 40 tokens `top_k` keeps, which the rows left out do not enter when those 40 are all safe
candidates. The other three requests do not depend on the change: `min_p` 0.02 has no `top_p` to cut,
and with `top_p` alone or nothing cut the weight it is measured against is still `Z`.

- `min_p` is the cheap case, at most one bit over the argmax: the kept set is a statement about logit
  differences, and no normalizer is involved. It is also the case K13 admits (`min_p ≥ 0.005`).
- With `top_k` and a temperature below 1 the kept set is proven at 6 bits; one bit less proves the draw
  (under the earlier `top_p` rule, as measured above).
- `top_p` at temperature 1 is the hard case. In a peaked context the rows outside the targets weigh about
  1.5 % of the top token together (131,072 logits of σ 2, 18 below the top), but their bound is that
  weight times `exp(±radius)`: a factor of 36 either way at 6 bits. The drawn token is still proven on
  most peaked steps, because most draws land on tokens the uncertainty does not reach; the nucleus itself
  is proven almost never, even at 8 bits. These are the rates of the radii alone: the benchmark builds its
  screens without the joint radius, which is for this case (§2.5).
- At 262,144 rows the pattern is the same and the rates are lower: 6 bits prove the draw of `top_p` 0.9
  on 59 % and 38 % of the peaked and typical steps instead of 83 % and 58 %.

**The margin rule of K13 on the same scores**: margin 10, floor 16, cap 512, temperature 0, no
certificate. Overflows to the full head / wrong tokens among the steps it decided / their mean
candidates, at 131,072 rows.

| Screen | peaked, iso | typical, iso | flat, iso | peaked, aniso | typical, aniso | flat, aniso |
|---|---|---|---|---|---|---|
| Q2 g64 (the code of K13) | 0 % / 0 of 64 / 74 | 0 % / 0 of 64 / 129 | 100 % | 89 % / 0 of 7 / 148 | 77 % / 0 of 15 / 298 | 98 % / 0 of 1 / 413 |
| uniform 2-bit | 9 % / 0 of 58 / 178 | 8 % / 0 of 59 / 215 | 100 % | 97 % / 0 of 2 / 228 | 86 % / 0 of 9 / 336 | 98 % / 0 of 1 / 496 |
| trellis 2.0-bit | 0 % / 0 of 64 / 51 | 0 % / 0 of 64 / 99 | 100 % | 70 % / 0 of 19 / 245 | 58 % / 0 of 27 / 264 | 98 % / 0 of 1 / 394 |
| uniform 4-bit | 0 % / 0 of 64 / 19 | 0 % / 0 of 64 / 70 | 100 % | 27 % / 0 of 47 / 233 | 25 % / 0 of 48 / 272 | 100 % |
| rank 32 + 4-bit rest | 0 % / 0 of 64 / 19 | 0 % / 0 of 64 / 70 | 100 % | 0 % / 0 of 64 / 206 | 0 % / 0 of 64 / 252 | 100 % |
| uniform 8-bit | 0 % / 0 of 64 / 16 | 0 % / 0 of 64 / 68 | 100 % | 0 % / 0 of 64 / 168 | 0 % / 0 of 64 / 217 | 100 % |

No wrong token in any cell, for any of the 18 screens: 0 of the 3,816 steps the rule decided at 131,072
rows, 0 of 1,742 at 262,144, where the Q2 code picks 133 and 164 candidates and overflows on 84 to 100 %
of the anisotropic steps. That is what a random-error model predicts `[ESTIMATE]`: the Q2 code's score
error has a standard deviation of `0.3375 · ‖h‖ / √3072`, 0.7 logits in the isotropic regimes and 2.9 in
the anisotropic ones, and a wrong token needs an error difference of 10 plus the true gap. The margin
fails safe: where errors grow, the candidate count grows first and the step overflows. What the rule
cannot exclude is a hidden vector aligned with the error of one row, the case of the negative control of
§2.6, and that is exactly what the radius bounds. The same table shows the trellis at 2.0 bits doing the
Q2 code's work with fewer candidates and fewer overflows at 0.43 bpw less.

### 2.9 The head on the GB10

[`estimator.rs`](../crates/sparkplug-shortlist/src/estimator.rs) prices a head alone, MB and ms per step,
and inside the c1, K = 2 step of [SPEC.md](SPEC.md) §4.2 (4,049.7 MB, 526 launches, 2.143 tokens), whose
other 3,794.6 MB do not depend on the vocabulary. A step has three final hidden vectors. The screen
streams once for all three, each has its own candidates, and one full pass serves all three and runs when
any of them needs it. Two-stage rows take hit rate and rescored rows from §2.8, so they hold for the
synthetic regime they name `[ASSUMPTION]`. "Worst step" is a step whose certificate fails.

**131,072 vocabulary rows** (the task statement; "if the model had half its vocabulary").

| Head | Contexts | Token equal to | MB per step | ms at 225 GB/s | at 273 | Worst step ms | tok/s, 1 Spark at 225 `[ROOFLINE]` | at 273 `[ROOFLINE]` | 2 Sparks, TP = 2, at 225 `[ESTIMATE]` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| FP16, full pass | any | FP16 | 805.3 | 3.582 | 2.952 | 3.584 | 98.5 | 118.0 | 159.9 |
| INT8, full pass | any | INT8 | 402.9 | 1.793 | 1.478 | 1.796 | 107.3 | 128.4 | 171.3 |
| INT4-g32, full pass | any | INT4-g32 | 232.8 | 1.037 | 0.855 | 1.040 | 111.5 | 133.4 | 176.7 |
| Q2 screen + INT4 rescore, margin 10 (today) | any | INT4-g32, not proven | 129.2 | 0.579 | 0.478 | 1.616 | 114.3 | 136.6 | 180.1 |
| trellis 3.5-bit + rescore | peaked and typical, iso | FP16, proven | 184.8 | 0.826 | 0.682 | 4.723 | **112.8** | 134.8 | 178.2 |
| uniform 4-bit + rescore | peaked and typical, iso | FP16, proven | 206.8 | 0.924 | 0.763 | 4.820 | 112.2 | 134.2 | 177.5 |
| uniform 4-bit + rescore | peaked and typical, iso | INT4-g32, proven | 203.5 | 0.909 | 0.750 | 2.037 | 112.3 | 134.3 | 177.6 |
| uniform 6-bit + rescore | flat, iso | FP16, proven | 307.5 | 1.372 | 1.131 | 5.268 | 109.6 | 131.1 | 174.3 |
| tiers B + rescore | peaked and typical, aniso | FP16, proven | 254.1 | 1.134 | 0.936 | 4.933 | 111.0 | 132.7 | 176.0 |
| rank 32 + 5-bit rest + rescore | flat, aniso | FP16, proven | 286.1 | 1.277 | 1.053 | 5.090 | 110.2 | 131.8 | 174.9 |
| uniform 8-bit + rescore | every regime | FP16, proven | 408.2 | 1.819 | 1.500 | 5.715 | 107.2 | 128.2 | 171.1 |

**262,144 vocabulary rows** (NemoChonk-Nano). Hit rates measured at 262,144 rows.

| Head | Contexts | Token equal to | MB per step | ms at 225 GB/s | at 273 | Worst step ms | tok/s, 1 Spark at 225 `[ROOFLINE]` | at 273 `[ROOFLINE]` | 2 Sparks, TP = 2, at 225 `[ESTIMATE]` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| FP16, full pass | any | FP16 | 1,610.6 | 7.161 | 5.902 | 7.163 | 84.6 | 101.5 | 141.1 |
| INT8, full pass | any | INT8 | 805.8 | 3.584 | 2.954 | 3.586 | 98.5 | 118.0 | 159.9 |
| INT4-g32, full pass | any | INT4-g32 | 465.6 | 2.072 | 1.708 | 2.074 | 105.8 | 126.7 | 169.5 |
| Q2 screen + INT4 rescore, margin 10 (today) | any | INT4-g32, not proven | 255.1 | 1.139 | 0.939 | 3.210 | **111.0** | 132.7 | 175.9 |
| trellis 3.5-bit + rescore | peaked and typical, iso | FP16, proven | 364.9 | 1.627 | 1.342 | 9.102 | **108.2** | 129.5 | 172.5 |
| trellis 3.5-bit + rescore | peaked and typical, iso | INT4-g32, proven | 361.5 | 1.612 | 1.329 | 3.775 | 108.3 | 129.6 | 172.6 |
| uniform 4-bit + rescore | peaked and typical, iso | FP16, proven | 423.1 | 1.885 | 1.555 | 9.298 | 106.8 | 127.8 | 170.7 |
| uniform 4-bit + rescore | peaked and typical, iso | INT4-g32, proven | 409.7 | 1.826 | 1.506 | 3.970 | 107.1 | 128.2 | 171.1 |
| uniform 6-bit + rescore | flat, iso | FP16, proven | 610.3 | 2.717 | 2.240 | 10.193 | 102.6 | 122.8 | 165.2 |
| rank 32 + 5-bit rest + rescore | peaked and typical, aniso | FP16, proven | 529.9 | 2.360 | 1.946 | 9.836 | 104.4 | 124.9 | 167.5 |
| tiers B + rescore, a full pass on 13.4 % of the steps | peaked and typical, aniso | FP16, proven | 718.4 | 3.198 | 2.637 | 9.520 | 100.3 | 120.1 | 162.2 |
| rank 32 + 5-bit rest + rescore | flat, aniso | FP16, proven | 597.2 | 2.659 | 2.192 | 9.836 | 102.9 | 123.1 | 165.6 |
| uniform 8-bit + rescore | every regime | FP16, proven | 811.6 | 3.612 | 2.978 | 11.087 | 98.4 | 117.8 | 159.7 |

How to read it:

- **FP16 against INT8 against two stages.** If the exact head is FP16, a full pass costs 7.2 ms per step,
  where today's whole step is 19.3 ms, and the step falls to 84.6 tok/s. An INT8 pass halves that and
  changes the logits. A certified two-stage head costs a quarter of the FP16 bytes on peaked and typical
  contexts and returns the FP16 token: 108.2 tok/s on one Spark, 172.5 on two. With 8 bits it costs what
  INT8 costs and is exact on every regime measured.
- **Against INT4-g32 the screen has no room.** A full INT4-g32 pass is 4.625 bpw; a screen that proves
  anything is 3.6 to 4 bpw. The best certified row saves 104 MB of the INT4-g32 pass, +2.5 tok/s.
- **Against today it loses 2.7 to 3.9 tok/s**, because today's screen is 2.5 bpw and proves nothing. That
  is the price of the proof at the reference point, on contexts as kind as the peaked ones.
- **A step that falls back on one hidden vector in twenty is already dear**: tiers B certify 94 to 97 %
  of the anisotropic hidden vectors, a step has three, 13.4 % of the steps run the full pass, and the
  head costs 718 MB where the 5-bit rest that never falls back costs 530.
- **The worst step is worse than no screen**: 9.1 to 11.1 ms against 7.2 for the FP16 pass. A head whose
  hit rate is not near 100 % has a latency tail the mean hides.
- Under TP = 2 each rank screens half of the vocabulary ([ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md));
  `θ` is then a property of both halves, which the merge of candidates ADR-009 already has can carry.

### 2.10 Limits, and the measurement that decides

- **Every hit rate is synthetic.** The tolerated error of a real step depends on how far the final hidden
  vector stands from the rows that lose, relative to its length, and on how much of that length a few
  directions hold. §2.7 assumes both.
- **The measurement.** Record final hidden vectors of the engine on real prompts. On the CPU, with the
  INT4-g32 rows as the exact head, compute for each the tolerated error at 256, 1,024 and 4,096
  candidates, with no basis and with a calibrated basis of rank 8 to 64; and `enough` under the real Q2
  screen (`QuantizedScreen::q2_g64`, or `from_decoded` on the artifact's own Q2 plane), counted by
  `Tally`. A day of work, no GPU. Three outcomes:
  - tolerated error above 0.34 on most steps: K13's screen as stored, plus 1.0 MB of radii, one
    multiply-add per row and the rule of §2.4 in place of the margin, is a proof. P-13 would be a property
    of the design instead of an audit.
  - between 0.10 and 0.34: a trellis screen certifies at bytes close to today's (relative row error 0.27
    at 2.0 bits, 0.14 at 3.0, 0.10 at 3.5; 2.1 to 3.6 bpw against 2.5).
  - below 0.10: the screen needs 4 bits or more, and a proof saves at most a tenth of the INT4-g32 pass.
    K13 keeps its margin, and this crate remains the tool that says how far from a proof it is.
- **The reference is INT4-g32, not FP16.** The byte reductions of §2.8 are against FP16 because the task
  asked for that comparison. The product's exact head is already quantized, which is why finding 5 of §1
  is the operative one.
- **No kernel.** The screen kernel would compute `score + radius · gauge` per row and count or select by
  it; the rescore must stay bit-identical to the full head, which K13 already requires. A GPU kernel adds
  its own rounding to the radius: at most `3,072 · 2⁻²⁴ ≈ 1.8e-4` of `‖q‖·‖h‖` for FP32 accumulation,
  small against the radii above, but it has to be derived for the kernel as written.
- **Frequency tiers need frequency order.** `TieredScreen` takes ranges of rows. A real vocabulary is not
  sorted by frequency, so tiers mean a row permutation in the artifact or a tier per tile.
- **Built, and not in the tables above**: two things that came after the measurements. The probe (§2.4):
  section 7 of the benchmark compares it with the ladder alone. And the joint radius (§2.2, §2.5). A unit
  test holds it to its purpose on a head of [2,048, 512]: in peaked and typical contexts with the
  tail of 131,072 rows, fewer than two thirds as many steps need the full pass, and none needs it that did
  not before. On the isotropic contexts and the requests of §2.8 at 131,072 rows and 6 bits, the peaked and
  typical steps that need the full pass go from 17 and 42 % to none at `top_p` 0.9, and from 27 and 47 % to 3
  and 5 % where nothing is cut. Flat contexts gain little: 84 and 88 % still need it. No token differed from
  the reference sampler (9e005bc: synthetic, 64 contexts per regime, by a program outside the repository).
- **Not built**: a trellis rest beside a basis (4.3 bpw where the 5-bit rest needs 5.2 `[ESTIMATE]`).

## 3. Hybrid recipes at 1.75 to 2.0 bits

[ADR-010](ADRs/ADR-010-exl3-trellis-quantization.md) gives every routed expert of an artifact one
half-bit rate. A hybrid recipe spends the same bytes unevenly: more where an error is assumed to cost
most, 1.75 to 2.0 bits on the deep blocks. [`recipe.rs`](../crates/sparkplug-exl3/src/recipe.rs) states
that as a knapsack and solves it; `budget.rs` and `metrics.rs` price and measure it.

**Only `moe.experts` gets a rate.** Attention, latent projections, router gates, shared experts, dense
MLPs, the drafter and both heads keep the formats of ADR-004 and enter as one fixed term: 2,950.8 MB of
the 4,049.7 MB a step streams. The trunk a recipe must not touch is 73 % of the step; the routed experts
are the other 1,098.9 MB.

### 3.1 The ladder

A routed expert is two matrices of equal size. A **split record** stores `W1` at one half-bit rate and
`W2` at the next (`TrellisExpert::quantize_split`), which gives quarter-bit steps of the mean rate from
the codes ADR-010 already has:

| Record | `W1` + `W2` bits | Bytes | Stored bpw | SQNR dB (Gaussian, `L` = 16) | Measured on an expert-like tensor, `L` = 12 |
|---|---|---:|---:|---:|---:|
| trellis 1.5 | 1.5 + 1.5 | 1,238,528 | 1.5749 | 8.70 | 8.29 |
| **trellis 1.75** | 1.5 + 2.0 | 1,435,136 | 1.8249 | 9.93 | 9.48 |
| trellis 2.0 | 2.0 + 2.0 | 1,631,744 | 2.0749 | 11.65 | 11.13 |
| trellis 2.25 | 2.0 + 2.5 | 1,828,352 | 2.3249 | 12.87 | 12.29 |
| trellis 2.5 | 2.5 + 2.5 | 2,024,960 | 2.5749 | 14.58 | 13.88 |
| trellis 2.75 | 2.5 + 3.0 | 2,221,568 | 2.8249 | 15.80 | 15.08 |
| trellis 3.0 | 3.0 + 3.0 | 2,418,176 | 3.0749 | 17.50 | 16.76 |
| W25, no LDLQ | | 1,769,472 | 2.2500 | 9.53 | |
| MXFP4 | | 3,342,336 | 4.2500 | 19.06 | |

A record is `196,608 · (h1 + h2) + 58,880` bytes for half-bit rates `h1` and `h2`. The error of a split
record is the mean of the errors of its halves. `W2` takes the higher rate because it is the matrix the
W25 artifact reproduces worse (`w2_mean_cos` 0.97841 against 0.99125, ADR-010 G-E1). The last column is
`recipe::measured_ladder` on a [64, 768] tensor in the WHT64 basis `[MEASURED: synthetic]`: 0.4 to 0.8 dB
under the table at every rate. The recipe at the bytes of 2.0 bits is the same on the measured ladder as
on the table (§3.4).

Two things the 1.75 rung needs that ADR-010 did not have: the rate `h` = 3, which the crate measures
(8.70 dB) but the ADR's family `h ∈ {4 … 8}` leaves out, and a record header that names two rates. The
second is there since aff3763: the directory of the tensor `TRELLIS_T16` names the rates of `W1` and `W2`
for every record, `h` = 3 included (ADR-010, "The tensor").

### 3.2 The allocation

Every **unit** picks one record of the ladder. A unit is a MoE block (28 of them, `Granularity::Block`) or
a single routed expert (14,336, `Granularity::Expert`).

- **Cost**: what the unit adds to the budget. For the budget tok/s follows, the MB a step streams: the
  probability that a step streams the expert times its record. Or the bytes of the artifact
  (`solve_artifact`), the budget of pinned memory.
- **Damage**: sensitivity of the block × how often the expert is used (to a chosen power) × the relative
  squared weight error of the record.
- **Constraint**: costs sum to at most the budget. A floor is a ladder that starts higher.

`recipe::allocate` solves this multiple-choice knapsack: every unit starts at its cheapest record, the
steps along the lower convex hull of each unit's (cost, damage) choices are taken in the order of damage
removed per byte, and a last pass moves single units to any better record that still fits. The damage of
the fractional relaxation comes back with the result, and no assignment within the budget can beat it. In
every row below but one the result equals that bound to three decimals. The one is the first of §3.5, 10.313 dB
against a bound of 10.357: whole blocks leave 2.6 MB of its budget unspent. A test compares the allocator with
exhaustive enumeration on small instances.

### 3.3 Sensitivities, and what uneven rates can gain

How much an error in block `b` matters is not known. `Sensitivity` offers a flat weighting, a linear one
(`1 + gain · (1 − b/39)^power`), a geometric one, and a table per block for the day a calibration pass
measures the rise of the loss per unit of error. The figures here use the linear weighting with block 0
at 4 and block 39 at 1 `[ASSUMPTION]`: an early error is carried through every later block.

One bound frames everything after it. If every bit removes the same share of the error (the trellis
removes 5.7 to 5.9 dB per bit) and rates are unconstrained, the most uneven rates can gain over one rate
at the same bytes is **the arithmetic mean of the block weights over their geometric mean**
(`Sensitivity::ideal_gain_db`). The spread of the weights decides, and nothing else:

| Sensitivity | Block 3 : block 37 | Bound dB | Floor 1.5: blocks by rate | Gain dB | Floor 1.75: blocks by rate | Gain dB |
|---|---:|---:|---|---:|---|---:|
| flat | 1.0 | 0.000 | 28 × 2 | +0.000 | 28 × 2 | +0.000 |
| linear 4 : 1 (used below) | 3.3 | 0.240 | 5 × 1.5, 18 × 2, 5 × 2.5 | +0.141 | 6 × 1.75, 19 × 2, 3 × 2.5 | +0.083 |
| linear 31 : 1 | 11.3 | 0.742 | 9 × 1.5, 10 × 2, 9 × 2.5 | +0.552 | 10 × 1.75, 13 × 2, 5 × 2.5 | +0.321 |
| geometric 10 : 1 | 7.4 | 0.754 | 9 × 1.5, 10 × 2, 9 × 2.5 | +0.659 | 13 × 1.75, 8 × 2, 1 × 2.25, 6 × 2.5 | +0.464 |
| geometric 100 : 1 | 55.4 | 2.760 | 14 × 1.5, 5 × 2, 4 × 2.5, 5 × 3 | +2.141 | 17 × 1.75, 4 × 2, 1 × 2.25, 4 × 2.5, 2 × 3 | +1.448 |

At the bytes of 2.0 bits, block units, uniform routes. A floor of 1.75 bits costs 30 to 42 % of the gain
a floor of 1.5 leaves: the lower end of the range this work was asked to cover is itself a binding
constraint.

### 3.4 Recipes by budget

Floor 1.75 bits, block units, uniform routes, linear 4 : 1. "One rate" is the best a recipe without
choice does at those bytes: the two neighbouring records mixed in every block alike.

| Bytes of | MB of routed experts per step | MoE blocks by rate | Weighted SQNR dB | One rate dB | Gain dB | Artifact GB | tok/s, 1 Spark at 225 `[ROOFLINE]` | 2 Sparks at 225 `[ESTIMATE]` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1.75 bits | 891.3 | 28 × 1.75 | 9.929 | 9.929 | +0.000 | 27.00 | 116.5 | 182.8 |
| 1.8125 bits | 921.8 | 21 × 1.75, 7 × 2 | 10.461 | 10.300 | +0.162 | 27.71 | 115.7 | 181.8 |
| **1.875 bits** | 952.3 | 14 × 1.75, 14 × 2 | 10.943 | 10.705 | +0.238 | 28.41 | **114.8** | **180.8** |
| 1.9375 bits | 982.9 | 8 × 1.75, 19 × 2, 1 × 2.25 | 11.351 | 11.152 | +0.199 | 29.12 | 114.0 | 179.7 |
| **2.0 bits** | 1,013.4 | 6 × 1.75, 19 × 2, 3 × 2.5 | 11.733 | 11.650 | +0.083 | 29.82 | **113.2** | **178.7** |
| 2.125 bits | 1,074.4 | 4 × 1.75, 15 × 2, 9 × 2.5 | 12.508 | 12.218 | +0.290 | 31.23 | 111.6 | 176.7 |
| 2.25 bits | 1,135.5 | 2 × 1.75, 11 × 2, 15 × 2.5 | 13.280 | 12.872 | +0.408 | 32.64 | 110.0 | 174.8 |
| W25 (reference) | 1,098.9 | 28 × W25 | 9.53 | | | 31.79 | 111.0 | 175.9 |

Where the rates go: at the bytes of 2.0 bits, blocks 3, 4 and 5 take 2.5 bits (44.91 MB per step each),
blocks 7 to 29 take 2.0 (36.19), and blocks 30, 32, 33, 34, 36 and 37 take 1.75 (31.83). At the bytes of
1.875 bits the first 14 MoE blocks (3 to 19) take 2.0 and the last 14 (20 to 37) take 1.75.

For reference, one rate everywhere: trellis 1.5 gives 120.1 / 187.2 tok/s, 1.75 gives 116.5 / 182.8, 2.0
gives 113.2 / 178.7, 2.5 gives 107.0 / 171.0, 3.0 gives 101.5 / 163.9, MXFP4 90.6 / 149.3; at 273 GB/s
the one-Spark figures are 143.4, 139.3, 135.3, 128.1, 121.6 and 108.6, and 132.7 for W25.

- **The budget sets the speed, the recipe sets what the bytes buy.** Every recipe at one budget streams
  the same MB and has the same tok/s. Each quarter bit of budget is 122 MB per step: 3.3 tok/s on one
  Spark, 4.1 on two, and 1.7 dB of SQNR.
- **A hybrid at the bytes of 1.875 bits** is the point this range offers that ADR-010 does not: +3.8 tok/s
  on one Spark and +4.9 on two over W25, 3.4 GB less artifact, and a code-structure SQNR 1.4 dB above
  W25's, before LDLQ on either side. Whether that survives G-E1 and G-Q2 is ADR-010's question, unchanged.
- **At the bytes of 2.0 bits the hybrid is worth 0.08 dB** over `exl3-2.0` itself. It is not worth a
  second record size in the artifact unless a calibration pass finds sensitivities far more spread than
  4 : 1.
- **Gains above the bound of §3.3 are not a contradiction.** The bound compares with a code of that
  rate. Between the half-bit rates the one-rate baseline is itself a mix of two rates inside every
  routed expert, and a mix is worse than a code of its mean rate would be: the 2.25-bit record has
  12.87 dB where the midpoint of 11.65 and 14.58 is 13.12. A hybrid mixes the same two rates across
  blocks instead and puts the higher one where it weighs most.

### 3.5 Units and budgets

With routes that are not uniform (Zipf of exponent 1 over the routed experts of a block `[ASSUMPTION]`), a
rate per routed expert becomes a different instrument depending on the budget:

| Units | Budget | Usage exponent | MB of routed experts per step | Artifact GB | Weighted SQNR dB | Bits of the 64 most routed | of the 64 rarest | tok/s, 1 Spark `[ROOFLINE]` | 2 Sparks `[ESTIMATE]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Block | step, bytes of 1.80 bits | 1 | 913.1 | 27.51 | 10.313 | 1.795 | 1.795 | 115.9 | 182.1 |
| Expert | step, bytes of 1.80 bits | 1 | 915.7 | 27.56 | 10.357 | 1.801 | 1.799 | 115.8 | 182.0 |
| Expert | step, bytes of 1.80 bits | 0.5 | 915.7 | 28.44 | 10.565 | 1.750 | 2.023 | 115.8 | 182.0 |
| Expert | step, bytes of 1.80 bits | 0 | 915.7 | 28.72 | 10.901 | 1.750 | 2.186 | 115.8 | 182.0 |
| Expert | artifact of 2.0 bits | 1 | 1,268.2 | 29.82 | 13.348 | 2.986 | 1.750 | 106.8 | 170.7 |
| Expert | artifact of 2.0 bits | 0.5 | 1,154.1 | 29.82 | 12.118 | 2.525 | 1.816 | 109.6 | 174.2 |

- **Under a step budget, per-expert rates gain nothing when an error counts as often as it is streamed**
  (usage exponent 1): cost and damage of an expert both scale with its step probability, the ratio does
  not depend on it, and the best rate of an expert depends on its block alone. The second row differs
  from the first only because 14,336 units fill the budget more finely.
- **If a rarely routed expert matters more than its use** (exponent below 1), the rare experts take the
  bits: they are cheap in step bytes. The artifact grows by up to 1.2 GB at the same step.
- **Under an artifact budget it is the reverse**: a record costs its bytes whether or not a step streams
  it, so the bits go to the experts routed most, and the step streams *more* than one rate with the same
  artifact: 106.8 tok/s instead of 113.2. An artifact budget is a memory instrument, not a speed one.

### 3.6 Steps are not their mean

`recipe::sample_steps` draws every routed expert of every MoE block with its step probability, 2,000
steps, for the hybrid at the bytes of 1.875 bits:

| Routes | Expected MB | Mean | p50 | p95 | Max | tok/s at the mean `[ROOFLINE]` | at p95 `[ROOFLINE]` | 2 Sparks at p95 `[ESTIMATE]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 952.3 | 952.9 | 952.3 | 1,015.1 | 1,091.5 | 114.8 | 113.1 | 178.7 |
| Zipf, exponent 1 | 952.3 | 952.1 | 952.2 | 1,011.4 | 1,117.7 | 114.8 | 113.2 | 178.8 |

The p95 step streams 63 MB more than the mean, 1.7 tok/s. The independence of the draws is an assumption;
real routes within a context are correlated and the spread is probably wider.

### 3.7 Limits

- **Sensitivities are assumed.** The linear 4 : 1 weighting stands in for a calibration pass that does
  not exist. §3.3 is the reason this matters less than it seems for the speed and more than it seems for
  the recipe: the budget fixes tok/s, and only a spread beyond 10 : 1 makes the recipe worth its
  complexity.
- **SQNR is not quality.** A weighted weight-error is a proxy. ADR-010's gates G-E1, G-Q1 and G-Q2 decide,
  per recipe, and a hybrid adds recipes to gate.
- **Routes are assumed**: 22.18 distinct routed experts per MoE block and step from
  [SPEC.md](SPEC.md) §4.2, uniform or Zipf within a block.
- **`h` = 3 is not in ADR-010's family**; split records are in its tensor since aff3763. Both are measured
  by the prototype; neither has a kernel, and G-E0 (decode at ≥ 200 GB/s) has to hold for a kernel that
  switches rate between `W1` and `W2`.
- **Projections are bounds.** `[ROOFLINE]` figures assume the streaming bound; `[ESTIMATE]` figures add
  ADR-009's assumed exchange cost.

## 4. Reproduce

Everything runs on the CPU. No command below touches a GPU.

```text
cargo test  -p sparkplug-exl3 -p sparkplug-shortlist
cargo clippy -p sparkplug-exl3 -p sparkplug-shortlist --all-targets -- -D warnings
cargo fmt --all -- --check

cargo bench -p sparkplug-exl3 --bench recipes                      # §3, 3 s
SHORTLIST_CONTEXTS=64 SHORTLIST_TRELLIS_L=12 \
  cargo bench -p sparkplug-shortlist --bench shortlist             # §2.7 to §2.9, 131,072 rows, 12 min, 18 GB
SHORTLIST_VOCAB=262144 SHORTLIST_CONTEXTS=32 SHORTLIST_TRELLIS_L=12 \
  cargo bench -p sparkplug-shortlist --bench shortlist             # 262,144 rows, 18 min, about 30 GB
```

`SHORTLIST_VOCAB`, `SHORTLIST_DIM`, `SHORTLIST_CONTEXTS` and `SHORTLIST_TRELLIS_L` (0 leaves the trellis
screens out) size the head benchmark; its defaults are 131,072 rows, 32 contexts and `L` = 10. Both
benchmarks print markdown tables; the figures above are those tables, with seeds fixed in the code. Section 7
of the head benchmark, the probe of §2.4, is newer than they are. `SHORTLIST_CASES` is the number of small
heads the property test of §2.6 draws, 2,000 by default.

| Check | Result on 2026-12-21 |
|---|---|
| `cargo test -p sparkplug-exl3 -p sparkplug-shortlist` | 81 passed, 0 failed: `sparkplug-exl3` 45; `sparkplug-shortlist` 33 unit tests and 3 in `tests/lossless.rs` |
| `cargo clippy … --all-targets -- -D warnings` | clean |
| `cargo fmt --all -- --check` | clean |
| Decisions that differ from the reference sampler, 131,072 rows, 64 contexts per regime | 0 of 34,560 |
| The same at 262,144 rows, 32 contexts per regime | 0 of 17,280 |

**2026-12-23:** the first command now has 201 tests: 114 unit and 13 integration tests in `sparkplug-exl3`, 70 and
4 in `sparkplug-shortlist`.

## 5. Proposed glossary entries

[GLOSSARY.md](GLOSSARY.md) is not edited by this work. If either prototype moves on, these are the terms
it would need:

| Term | Meaning |
|---|---|
| **Radius** | A bound of `\|exact logit − screen score\|` for one vocabulary row and one final hidden vector: stored norms of what the screen leaves out of the row, times gauges. |
| **Gauge** | A norm of the final hidden vector a radius is multiplied by, computed once per step: `‖h‖`, or the norm of `h` outside a basis. |
| **Joint radius** | A bound of the Euclidean norm of `exact logit − screen score` over all vocabulary rows together: the largest singular value of what the screen leaves out of the head, times a gauge. |
| **Certificate** | The proof that a step's token is the token of the full head: at temperature 0 a rescored candidate above every upper bound left out; when sampling, the same with a bound of the weight `top_p` is measured against (the normalizer when neither `min_p` nor `top_k` cuts). |
| **Certified step** | A step whose certificate held. Its opposite is a step decided by the full pass. |
| **Hit rate** | The share of steps that are certified. |
| **Tolerated error** | `(top logit − best logit left out) / (‖w‖ · gauge)`: the relative row error below which a screen certifies a step. |
| **Probe** | The rows with the best screen scores, rescored before all others. The best exact logit among them is the threshold that makes other rows candidates. |
| **Hybrid recipe** | A recipe that stores the routed experts of different MoE blocks, or different routed experts, at different trellis rates under one byte budget. |
| **Split record** | A routed-expert record with `W1` and `W2` at two half-bit rates. |
| `[ROOFLINE]` | A projection that is the step model of SPEC.md §4.1 and nothing else. The glossary has the tag, for streamed bytes ÷ bandwidth without the launches. |

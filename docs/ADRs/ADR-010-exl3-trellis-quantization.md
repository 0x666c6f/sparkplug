# ADR-010: Optional EXL3-style trellis recipes for routed experts, in half-bit steps

**Status:** proposed (2026-12-21). Version 2, [ROADMAP.md](../ROADMAP.md) §11 track 3. Optional and
`lossy`: a recipe of this family ships only behind G-Q1 and G-Q2. No version 1 interface changes.
Tags as in [SPEC.md](../SPEC.md), plus `[PUBLISHED: source]`: read from a public document, not checked
on Spark A.

A family of optional recipes, `exl3-2.0` … `exl3-4.0`, stores each routed expert as **trellis
sequences**: the 256 weights of a 16×16 sub-tile are one circular bit stream, and weight `i` is the value
a three-instruction hash (`3INST`) gives to the 16-bit window that starts at bit `(i · h) >> 1`, times an
FP16 sub-tile scale and an FP16 row scale. `h` is the rate in **half-bits per weight**: `h` = 4, 5, 6, 7,
8 is 2.0, 2.5, 3.0, 3.5 and 4.0 bits, stored as 2.07 to 4.07 bpw with the scales. This is the bitshift
trellis of QTIP `[PUBLISHED: arXiv 2406.11235]`, the family of codes EXL3 is reported to come from, with
one extension: for odd `h` the window moves by ⌊h/2⌋ and ⌈h/2⌉ bits in turn. Decoding stays one window
read and one hash per weight, with no dependence between weights. Only `moe.experts` changes; attention,
latent projections, router gates, shared experts, dense MLPs and both heads keep the formats of
[ADR-004](ADR-004-w25-int4-mxfp8-quantization-recipe.md).

The one rate that can make this model faster is **2.0 bits**: 85.5 MB fewer per step than W25
(111.0 → 113.2 tok/s `[ESTIMATE]`) at a weight SQNR 1.4 to 2.1 dB above the W25 code structure
`[MEASURED: synthetic]`. It is the first and, for this model, possibly the only experiment. The rates
above it are a ladder between W25 and MXFP4 for a quality gate W25 might fail.

The quantizer, the decoder, the tensor format and the measurements below exist as
`crates/sparkplug-exl3` (CPU only); nothing in the engine depends on that crate.

## Context

Routed experts are 25.4 GB of the 31.8 GB artifact and 1,098.9 of the 4,049.7 MB a K = 2 step streams
([SPEC.md](../SPEC.md) §4.2). Two formats exist for them:

| | bpw | MB per step | tok/s at 225 GB/s | GSM8K-300 | Source |
|---|---:|---:|---:|---:|---|
| `W25Q2`: 2-bit Lloyd–Max codes, FP16 scale per 64 weights, WHT64 rotation, LDLQ | 2.25 | 1,098.9 | 111.0 | 289 | `[TOOL]`, `[STUDY §2.5]` |
| `MXFP4`: the checkpoint's native format | 4.25 | 2,075.7 | 90.6 | 291 | `[TOOL]`, `[STUDY §2.5]` |

There is nothing between them, and nothing below W25. At its stored 2.25 bpw the W25 code structure is
4.0 dB from the rate-distortion bound of a Gaussian source; a trellis code with 2¹⁶ states is 0.4 dB
from it, 0.8 dB with its scales counted `[MEASURED: micro-benchmark, below]`. That gap can be spent as
fewer bytes at the same error, or as less error at the same bytes. (Since then there is `MXFP4_S2`, format 22:
the codes of `MXFP4` with packed scales, of which a kernel streams 4.07 bpw when no row falls back,
[WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §6.)

**What is known about EXL3 itself.** ExLlamaV3's own documentation says a full description of the format
is still to come and refers to its code `[UNVERIFIED: github.com/turboderp-org/exllamav3, doc/exl3.md as
reported by a search on 2026-12-21; the file could not be fetched]`. Published EXL3 files name codebooks
`mcg` and `mul1` `[UNVERIFIED: quantization_config.json of EXL3 repositories on huggingface.co]`. This
ADR therefore specifies its own format from the QTIP paper, which is public and reproducible, and claims
**no compatibility with EXL3 files**. "EXL3-style" means the same family of codes.

**The prototype reproduces the paper** `[MEASURED: cargo bench -p sparkplug-exl3, Spark A, 2026-12-21;
unit Gaussian, sequences of 256, tail-biting, 196,608 weights]`:

| Code | State bits | Bits | Relative MSE here | QTIP `[PUBLISHED: arXiv 2406.11235v4]` |
|---|---:|---:|---:|---|
| 3INST | 12 | 2 / 3 / 4 | 0.0727 / 0.0196 / 0.0055 | 0.0733 / 0.0198 / 0.0055 (Table 2) |
| 3INST | 16 | 2 | 0.0683 | 0.069 (Table 1) |
| 1MAD | 16 | 2 | 0.0686 | 0.069 (Table 1) |

## Considered options

| Option | Why not |
|---|---|
| **Bitshift trellis, 16 state bits, one sequence per sub-tile, 3INST, window offset `(i · h) >> 1`, row and sub-tile FP16 scales, W25's input rotation** | **chosen** |
| Whole-bit trellis rates only, fractional averages by mixing rates between tensors | at the bytes of 2.5 bits a mix of 2 and 3 is 0.93 dB worse, at 3.5 bits 0.91 dB worse `[MEASURED]`: distortion is convex in the rate |
| Vector trellis (two weights per state, QTIP's HYB code) | half-bit rates come for free, but the code needs a 512-entry table per kernel block; kept as the fallback if the hash fails G-E0 |
| More scalar codes in the W25 structure (3, 5, 8 levels) | the structure is 4.0 dB from the bound at 2 bits; a scalar code cannot close it at any level count |
| Lattice vector quantization (QuIP#'s E8P) | relative MSE 0.089 at 2 bits against 0.069 `[PUBLISHED: QTIP Table 1; not reproduced here]` |
| Entropy-coded scalar codes | variable-length bit streams: a warp cannot find weight `i` without decoding its predecessors |
| Import EXL3 files | no published specification to import against |
| Apply the trellis to attention or latent projections | their precision is protected by [ADR-004](ADR-004-w25-int4-mxfp8-quantization-recipe.md): Spark A's Track 3 (DSA and latent projections at INT4-g32) ended in NO-GO |
| Apply it to shared experts and dense MLPs in the same step | that is lever L8: another kernel family (K03 does not rotate its input) and its own quality risk; ranked in [V2_IDEAS.md](../V2_IDEAS.md) |

## Decision details

**The code.**

- State width `L` = 16, sequence length 256, rate `h` ∈ {4, 5, 6, 7, 8} half-bits per weight. A bit
  stream has `128 · h` bits: **64, 80, 96, 112 or 128 bytes** per sub-tile.
- Weight `i` owns the bits `[(i · h) >> 1, (i · h) >> 1 + 16)` of the bit stream, least significant bit
  first, **wrapping at the end**: the bit stream is tail-biting, so no bits are spent on a start state.
- Its value is `3INST(state)`: `x = state · 89226354 + 64248484` (mod 2³²), `y = (x & 0x8FFF8FFF) xor
  0x3B603B60`, value = `FP16(low half of y) + FP16(high half of y)`. No table. The four golden values
  of the test `the_codes_are_pinned` define it. (2026-12-23: `tests/reference_bit_streams.rs` holds every state of
  both codes as well, `the_codes_are_pinned_state_by_state`.)
- Decoded weight = `3INST(state) · sub_scale · row_scale`, the two scales FP16, in that order, in FP32.
- `L` and the code are fields of a record's directory entry (below), so an artifact encoded at `L` = 14 is
  valid.

**The layout.**

- A sequence is a sub-tile; position `8 · ℓ + e` is element `e` of lane `ℓ` of the A-operand fragment
  ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §6.2). A lane's eight windows start at bit `4 · ℓ · h` and span at
  most 44 bits. A device loads aligned words only: **two 32-bit words** hold them, but at 3.5 bits lanes 1, 9,
  17 and 25 need a third. Lane 31 reads on into the start of its bit stream. `lane.rs` is this decode.
- The A operand of the tensor cores is FP16, and 42% of the values of 3INST are not FP16 numbers. Rounding
  them is noise 72.8 dB below the code `[MEASURED: test]`, which itself has 23.3 dB at 4.0 bits.
- Record: `[W1 bit streams | W1 sub-tile scales | W1 row scales | W2 bit streams | W2 sub-tile scales |
  W2 row scales]` = 196,608·h + 24,576 + 8,192 + 196,608·h + 24,576 + 1,536 = **393,216·h + 58,880 B**.
  Every plane is whole 128-byte lines; a 16-row tile of W1 is `6 · h` lines.
- The scales cost 0.0749 bpw (W25's cost 0.25).
- The weights are stored in W25's rotated basis (`H(sign ⊙ x) / 8` on groups of 64 input columns, the
  same sign mask), so the activation side of K06 does not change.

**The tensor.** `TRELLIS_T16`, one tensor per MoE block: `[directory | record 0 | … | record E − 1]`
(`tensor.rs`). The proposed format id is 26, a minor version of `.splug` as
[WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §3 allows; `TensorFormat` lists it with the first kernel that reads it.

- The directory has 8 bytes per record, padded to a line: 4,096 B for 512 routed experts.

  | Offset | Type | Field |
  |---:|---|---|
  | 0 | u32 | first 128-byte line of the record, from the start of the tensor |
  | 4, 5 | u8, u8 | `h` of W1, `h` of W2 |
  | 6 | u8 | `L` |
  | 7 | u8 | code: 1 = 3INST, 2 = 1MAD |

- **Rates belong to a record**, so that one tensor can hold the hybrid recipes of
  [V2_SHORTLIST_QUANT.md](../V2_SHORTLIST_QUANT.md) §3, down to a rate per routed expert and per matrix.
- Records are contiguous and in the order of the experts. Their places follow from the rates alone: an encoder
  writes them in any order, and a record encoded again at a wider `L` replaces the old one in place.
- Descriptor: `shape` = [E, n_mid, k_lat], `group` = 16, `aux` = the sign mask of the rotation, as in `W25Q2`.
  `stride_bytes` and `sub_offsets` are 0: records of one tensor differ in size. Rule 5 of the reader
  ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §9) does not apply to this format.
- A reader refuses a descriptor or a directory that is not the one these rates give, a scale that is negative
  or not finite, and padding that is not zero. Every bit stream decodes, so a damaged one is found by the
  checksum of the tensor and by nothing else.

**The encoder.**

- Per sequence: normalise by row scale and sub-tile rms, Viterbi over 2¹⁶ states, least-squares gain of
  the chosen path into the sub-tile scale. A Viterbi step costs 2¹⁶ operations at every rate, because the
  2^shift states that share their low bits share their predecessors.
- Tail-biting by two passes (QTIP Algorithm 4): an open pass over the sequence rotated by 128 picks the
  bits the last and the first window share; a second pass holds them fixed.
- Ties go to the lowest state; the result does not depend on the thread count `[MEASURED: test]`.
- **Stage 1 has no Hessians**: it rounds to the nearest codeword sequence in the rotated basis. Stage 2
  puts the trellis inside LDLQ, 16 columns at a time — one sub-tile wide — and needs a calibration pass
  that only an M2 engine can run. Stage 2 starts only if stage 1 fails a gate by little.

**Byte budget** `[ESTIMATE: crates/sparkplug-exl3/src/budget.rs, pinned by its tests; the step model of
SPEC.md §4 with the routed-expert term replaced]`. 273 GB/s is the peak of the memory system and has
never been observed on the device; 233 GB/s has. The artifact sizes leave out the padding of each `EXPERTS`
section to 2 MiB: 1.31 MB at every rate, and the directory fits into it.

| Recipe | Stored bpw | Record B | Artifact GB | MB per step | Step at 225 GB/s | tok/s | Step at 273 GB/s | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `w25-int4-mxfp8` | 2.2500 | 1,769,472 | 31.79 | 1,098.9 | 19.31 ms | 111.0 | 16.15 ms | 132.7 |
| `exl3-2.0` | 2.0749 | 1,631,744 | 29.82 | 1,013.4 | 18.93 ms | **113.2** | 15.84 ms | 135.3 |
| `exl3-2.5` | 2.5749 | 2,024,960 | 35.46 | 1,257.6 | 20.02 ms | 107.0 | 16.73 ms | 128.1 |
| `exl3-3.0` | 3.0749 | 2,418,176 | 41.09 | 1,501.8 | 21.10 ms | 101.5 | 17.62 ms | 121.6 |
| `exl3-3.5` | 3.5749 | 2,811,392 | 46.73 | 1,746.0 | 22.19 ms | 96.6 | 18.52 ms | 115.7 |
| `exl3-4.0` | 4.0749 | 3,204,608 | 52.37 | 1,990.2 | 23.27 ms | 92.1 | 19.41 ms | 110.4 |
| `mxfp4` | 4.2500 | 3,342,336 | 54.34 | 2,075.7 | 23.66 ms | 90.6 | 19.73 ms | 108.6 |

Each half bit is 244.2 MB per step: 1.09 ms at 225 GB/s, 0.89 ms at 273 GB/s, 4.5 to 6.2 tok/s.

**SQNR against the bytes** `[MEASURED: cargo bench -p sparkplug-exl3, L = 16, 196,608 weights per cell]`.
"Gaussian" is an independent unit Gaussian source. "Expert-like" is a synthetic `[256, 768]` matrix with
log-normal row and column norms (σ 0.35) and one weight in 200 scaled by 8, after the input rotation —
an `[ASSUMPTION]` about what an expert looks like, not a measurement of one.

| Code | Stored bpw | MB per step | SQNR Gaussian | Below the bound at the stored bpw | SQNR expert-like |
|---|---:|---:|---:|---:|---:|
| W25 structure, round to nearest, no LDLQ | 2.2500 | 1,098.9 | 9.53 dB | 4.02 dB | 10.04 dB |
| trellis 2.0 | 2.0749 | 1,013.4 | **11.65 dB** | 0.84 dB | 11.41 dB |
| trellis 2.5 | 2.5749 | 1,257.6 | 14.58 dB | 0.92 dB | 14.27 dB |
| trellis 3.0 | 3.0749 | 1,501.8 | 17.50 dB | 1.01 dB | 17.14 dB |
| trellis 3.5 | 3.5749 | 1,746.0 | 20.39 dB | 1.13 dB | 19.99 dB |
| trellis 4.0 | 4.0749 | 1,990.2 | 23.25 dB | 1.28 dB | 22.80 dB |
| MXFP4, round to nearest | 4.2500 | 2,075.7 | 19.06 dB | 6.52 dB | 19.15 dB |

- A half bit is worth 2.9 dB; the trellis at 3.5 bits is past MXFP4 with 329.7 MB fewer per step.
- The input rotation is what makes a Gaussian code fit: at 3.0 bits the expert-like matrix reaches
  9.72 dB without it and 17.14 dB with it `[MEASURED]`.
- Three limits of these figures. They measure error on weights, not on outputs. The shipped W25 has
  LDLQ, which the baseline row does not. And the source is synthetic.

**Encoding cost** `[MEASURED: one core of Spark A, unit Gaussian, 16,384 weights]`:

| State bits | SQNR at 2.0 / 2.5 / 4.0 bits | µs per weight | One expert | All 14,336 experts |
|---:|---|---:|---:|---:|
| 12 | 11.38 / 14.22 / 22.56 dB | 2.52 | 0.26 core-minutes | 63 core-hours |
| 14 | 11.55 / 14.47 / 23.04 dB | 9.82 | 1.03 core-minutes | 246 core-hours |
| 16 | 11.64 / 14.57 / 23.26 dB | 39.94 | 4.19 core-minutes | 1,001 core-hours |

A second run measured 2.59, 10.19 and 41.06 µs per weight: the figures hold to about 3%. On the 20 cores
of one Spark, shared with other jobs during both runs, the benchmark encodes 393,216 weights in 1.2–1.7 s
at `L` = 16: 76–108 hours for one recipe, 19–27 hours at `L` = 14 `[ESTIMATE: 90,194,313,216 weights at
the measured rate]`. Decoding costs 1.24 ns per weight on one core with a table; on the device it is the
hash.

**Since 9ee1d4c (2026-12-23) the encoder is three to five times as fast and writes the same bit streams.** At 1.5
to 4.0 bits a fast core takes 9.9 to 12.8 µs per weight at `L` = 16, where it took 38.6 to 52.0, and 2.2 to 2.7 at
`L` = 14, where it took 9.4 to 13.1 `[MEASURED: one thread, crates/sparkplug-exl3/src/viterbi.rs]`. The table above
and every other encoding time on this page are those of the old encoder.

**Gates** `[GATE]`. A recipe of this family is released only when all four pass.

| Gate | Passes when |
|---|---|
| **G-E0** decode | a K06 variant for the format streams the routed experts of a step at ≥ 200 GB/s, the bar G-D0 sets for K06, on synthetic records (`synth::trellis_expert`), before any quality run |
| **G-E1** tensors | on real experts, the stored `w1_mean_cos` and `w2_mean_cos` of every MoE block are ≥ those of the W25 artifact (0.99125 and 0.97841 for sublayer 5) |
| **G-Q1** | GSM8K-300 paired against the baseline: McNemar p ≥ 0.05 and ≥ 285 correct ([SPEC.md](../SPEC.md) §10) |
| **G-Q2** | `spark-real-bench` ≥ the baseline's median − 2, McNemar p ≥ 0.05 |

**Order of work.** `exl3-2.0` at `L` = 14, stage 1 (a day of CPU). G-E0, then G-E1, then G-Q1 and G-Q2.
If it passes, re-encode at `L` = 16. If it fails G-E1 or G-Q1 by little, stage 2. If W25 itself fails
G-Q2 — no result exists yet — walk the ladder upwards from 2.5 and stop at the first rate that passes.
Nothing else in this family is built without one of those two reasons.

## Consequences

- One more format and one more K06 variant, both reached only through a recipe; a W25 artifact and a W25
  engine are untouched.
- An artifact per rate: 29.8 to 52.4 GB. The telemetry tag is `lossy` with the recipe name.
- Conversion becomes a job of hours to days instead of an import. A device encoder is the obvious next
  step and is not needed for the first experiment.
- The ladder gives G-Q2 a cheaper answer than MXFP4: 2.5 bits costs 4.0 tok/s against W25, MXFP4 costs
  20.4.
- `crates/sparkplug-exl3` is the reference: a device encoder is correct when it reproduces its bit streams
  (`tests/reference_bit_streams.rs` pins eight and a record), a device kernel when it reproduces its decoded
  values, rounded to FP16 where the tensor cores take them. (2026-12-23: the file also pins both codes state by
  state, every rate from 1.0 to 8.0 bits with both codes, both ways to close a trellis, and a whole tensor with
  its directory and its decoded weights.)
- Unverified: everything about real experts (their statistics after rotation, the effect of dropping the
  per-64 scales, output error without LDLQ) and the decode rate of the hash on a GB10.

## Adversarial grill-me Q&A

**1. W25 passes G-Q1 at 2.25 bpw. Every rate from 2.5 up makes the engine slower. Why build this?** For
one rate and one risk. The rate is 2.0 bits: the only point of the table above W25's 111.0 tok/s, and it
has more SQNR than the W25 code structure, not less. The risk is G-Q2: `spark-real-bench` has no result
for the baseline, and if W25 fails it the only alternative today is MXFP4 at 90.6 tok/s. The ladder puts
107.0, 101.5 and 96.6 tok/s in between. If 2.0 bits fails and W25 passes G-Q2, this ADR is shelved for
this model, not escalated.

**2. SQNR on synthetic Gaussians is not model quality.** Correct, and the ADR decides nothing on it. The
table answers one question: is the code what the paper says it is? It is, at five points. Whether
11.41 dB without LDLQ beats W25 with LDLQ on real experts is G-E1, measured with the quality figures the
artifact already stores; whether the model notices is G-Q1 and G-Q2. The synthetic expert is labelled an
assumption in the table for that reason.

**3. K06 misses its bandwidth gate today: 140 of 200 GB/s. A trellis decode does more work per weight.
Can a GB10 do it at all?** Unknown, and it is the first gate, G-E0, because it is the cheapest way to
kill the idea. A step decodes 3.9 × 10⁹ expert weights. W25 spends a shift, a mask and a four-entry
select on each; the trellis spends a shift, a mask, a multiply-add, an and, an xor, two FP16 conversions
and an add. At 2.0 bits the bytes per weight fall by 8% and the instructions per weight roughly triple.
[M1_NOTES.md](../M1_NOTES.md) already finds a compute-bound part in K06. (On 6562d82 K06 makes 165.8 GB/s and
still misses the gate: [M2_NOTES.md](../M2_NOTES.md) §1.) So: no trellis kernel before K06
passes G-D0 with W25, and no quality run before the trellis kernel streams at the same 200 GB/s. If the
hash is too slow, the table-based code is the fallback; if that is too slow, 2.0 bits is dead and the
ladder is only a quality tool.

**4. Viterbi over 65,536 states for 90 billion weights. How long?** 1,001 core-hours per recipe at
`L` = 16, measured: 39.94 µs per weight on one core, 76–108 hours on one Spark. At `L` = 14 it is a
quarter of that for 0.09–0.22 dB. The first artifact is therefore `L` = 14, in about a day, and `L` = 16
is spent only on a rate that passed its gates. The cost is independent of the rate.

**5. Half-bit rates: one code, or two codes glued together?** One. The window of weight `i` starts at
`(i · h) >> 1`; for odd `h` the shift alternates and the trellis is time-varying, nothing more. The
encoder is exact for it: against an enumeration of all 2²⁴ bit streams at 1.5 bits the Viterbi result is the
optimum `[MEASURED: test "half_bit_rate_is_the_optimum_over_all_streams"]`. The decoder does not know the
difference. Against mixing whole-bit codes at the same bytes it gains 0.93 dB at 2.5 bits and 0.91 dB at
3.5 `[MEASURED]`.

**6. Why 3INST, and is this really what EXL3 does?** 3INST because it needs no table and measures the
same as 1MAD (0.0683 against 0.0686 at 2 bits) and as the paper. Whether EXL3 uses it is not known here:
its format has no published description, and the names in its files are `mcg` and `mul1`. The ADR does
not need the answer, because it does not read EXL3 files. If a specification appears and its code is
better, the code is a field of a record's directory entry.

**7. You keep W25's rotation and drop its scale per 64 weights. On what evidence?** On synthetic
evidence only, and the two are not equally safe. The rotation is kept because K06 already rotates its
input and the measurement is unambiguous (9.72 → 17.14 dB). The scales are a bet: a row scale and a
sub-tile scale cost 0.075 bpw against 0.25, and the expert-like matrix loses 0.24–0.45 dB against the
Gaussian one. If real experts lose more, G-E1 shows it, and the scale planes are separate planes that can
be changed without touching the bit streams.

**8. What exactly stays protected, and why stop at the routed experts?** Everything
[ADR-004](ADR-004-w25-int4-mxfp8-quantization-recipe.md) leaves alone, and above all the two it protects:
the DSA projections and the latent projections. Spark A's Track 3 moved those to INT4-g32 and went from
295 to 292 on GSM8K at 2,048 tokens: NO-GO, closed. Shared experts and dense MLPs (lever L8, −298.9 MB at
2.25 bpw, high risk) are not part of this ADR either, but the prototype measured them: on synthetic
tensors a trellis at 4.0 bits has more weight SQNR than their INT4-g32 (23.25 against 22.11 dB) in 12%
fewer bytes, and each half bit below it is a gentler L8 than 2.25 bpw `[MEASURED: micro-benchmark,
section 7]`. That ladder is ranked in [V2_IDEAS.md](../V2_IDEAS.md).

**9. G-Q1 is 300 items. Can it tell 2.0 bits from 2.25 at all?** Barely: the gate passes at 285 of 300
with the baseline at 289, so it catches a clear regression and nothing subtle. That is why it is third in
line. G-E1 compares every block against W25 on the tensors themselves and costs minutes; G-Q2 adds 30
long tasks; and the run reports emitted tokens and GSM8K at 2,048 tokens next to the gate, as the study
did. A rate that passes G-Q1 while failing G-E1 does not ship.

**10. What does this cost if it is never used?** A crate nothing in the engine depends on, a format id and this
document. No kernel is written before G-D0 passes, no artifact before G-E0. The prototype stays useful as
the oracle either way: its tests pin the code, the byte budget and the published figures.

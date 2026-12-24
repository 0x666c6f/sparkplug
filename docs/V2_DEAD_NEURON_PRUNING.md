# sparkplug — V2: lossless dead-neuron pruning

Some hidden units of the routed experts of NemoChonk-Nano never reach the output: their `down_proj`
column is exactly zero in the checkpoint. A kernel that visits such an expert still streams the unit's
`up_proj` row, computes its activation and multiplies it by zeros. This document specifies how those
units are found, how an expert is stored without them, why the pruned expert computes bit for bit what
the unpruned one computes, and what the removed bytes are worth on a GB10.

It is implemented by `crates/sparkplug-prune`: a library and a CLI, CPU only, standalone. It is a
version 2 direction ([V2_IDEAS.md](V2_IDEAS.md)): no version 1 interface changes, nothing in the engine
reads a prune pack yet, and no kernel exists for compact records. The crate depends on no other
sparkplug crate; its tests hold it against `sparkplug-format` and `sparkplug-core` (§9).

§11 is about the lever beside this one, L6: a row that reads fewer experts, instead of smaller ones. It
is not lossless, and the crate finds the setting that loses least.

§12 is about units that are zero for one input only, and why their weights cannot be left unread without
changing answers.

Tags as in [SPEC.md](SPEC.md), plus `[ROOFLINE]` and `[ESTIMATE]` for projections, defined in §6.1.
Byte counts without a tag are exact arithmetic on the layouts of §3 and §5, pinned by tests.

## 1. Summary

**What the checkpoint holds** `[MEASURED: sparkplug-prune analyze --per-layer 64 on [CKPT], Spark A,
2026-12-21]`, 64 of the 512 experts of each of the 29 expert layers, counts scaled by 8:

- **1,248,176 dead hidden units in the 28 routed layers**, 2.126% of their 58,720,256 units (156,022
  counted in 1,792 experts), and 3,344 in the MTP drafter (0.159%). The brief speaks of about 1.27 M; a
  full census settles the count (§8.3).
- **93.6% of them sit in the first eight routed blocks** (3, 4, 5, 7, 8, 9, 10, 12). Block 3 alone holds
  31% of them: 18.56% of its units, up to 3,101 of 4,096 in one expert.
- **They are scattered.** No scale group of 32 units and no block of 64 units is entirely dead: 0 of
  237,568 groups, 0 of 118,784 blocks.
- **They are output-dead only.** In a second sample (4 experts per layer, 116 experts, 9,797 dead units)
  not one `up_proj` row is zero. The engine computes these activations today and multiplies them by zero.
- No stored weight is Inf or NaN.

**What removing them is worth** at c1, K = 2 (§6). Bytes per step are `[ESTIMATE]` (uniform routing
inside a layer); tok/s are `[ESTIMATE]` at 225 GB/s, 57.14% acceptance, x = 0.

| Artifact | What is removed | Bit-exact against the artifact | MB per step, routed + drafter | Share of the step | tok/s |
|---|---|---|---:|---:|---|
| default recipe, routed experts `W25Q2` | whole dead 64-blocks of the routed experts; dead units of the `MXFP4` drafter | **yes** | 0 + 0.10 | 0.002% | 110.95 → 110.95 |
| default recipe | the same, plus the `up_proj` rows of the units that are dead in the checkpoint | **no** (§6.4) | 11.35 + 0.10 | 0.283% | 110.95 → 111.24 |
| recipe `mxfp4`, routed experts `MXFP4` | row and column of every dead unit | **yes** | 42.41 + 0.10 | 0.846% | 90.58 → 91.31 |

The checkpoint was read, not a W25 artifact. The zero of the first row is inferred: a W25 block has zero
scales only if all 64 of its units are dead in the checkpoint, and no sampled block is. The `MXFP4`
records of both recipes are the checkpoint's bytes ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.6), so the
other figures are those of the artifact.

**Since 2026-12-24 the row of recipe `mxfp4` is an upper bound.** It counts every byte of an expert, and a step no longer
reads them all: about nine in ten of the activations between the two matrices are zero, and the columns of `down_proj`
behind them are skipped, dead or not ([CUDA_KERNELS.md](CUDA_KERNELS.md) K08). The recipe runs at 106.9 tok/s at c1, K = 2
`[MEASURED: CUDA_KERNELS.md K08]`, not at the 90.58 of the table, and pruning has less left to save than the 42.41 MB. What
it would save now has not been worked out.

**Reading.** Lossless dead-neuron pruning is real, exact and cheap to carry, and it is small. 200 tok/s
at this operating point needs the step to shed 1.5 to 1.9 GB of its 4,049.7 MB (§6.5); pruning sheds
0.1 MB of them losslessly on the default recipe, because W25 stores every 64-unit block in a rotated
basis from which a single unit cannot be removed (§2.3). It is a rider for a change that re-encodes the
experts anyway, not a lever of its own (§10).

**What is delivered.**

| Piece | Where | What it does |
|---|---|---|
| Analyzer | `analyze.rs`, `codec.rs` | exactly-zero and epsilon-dead `down_proj` columns, zero `up_proj` / `gate_proj` companion rows, per expert and per layer; bytes removed per payload kind and granularity |
| Compact record | `payload.rs`, `plan.rs`, `repack.rs` | the layout of an expert without its dead units, for `W25Q2`, `MXFP4`, `INT4G32_T16` and raw FP16 / BF16 / F32; codes and scales are copied, never recomputed |
| Prune pack | `mask.rs`, `mmap.rs` | bitmasks, active-index tables and optionally the compact records of a whole model, in one checksummed blob laid out like a `.splug` file |
| Evaluator | `eval.rs`, `numerics.rs` | the CPU reference of an expert and of a routed layer in three forms (reference, masked, pruned) and their bit-level comparison |
| Pipeline | `pipeline.rs`, `policy.rs`, `source.rs`, `safetensors.rs`, `splug.rs` | SafeTensors checkpoints and `.splug` artifacts as sources; which experts are worth pruning; repack, verify, prove |
| Projections | `savings.rs` | the step model of [SPEC.md](SPEC.md) §4.1 applied to the bytes removed |
| Route calibration | `routes.rs` | lever L6: the router's pruning replayed on recorded routes, and the thresholds that keep fewer of them at the least divergence (§11) |
| CLI | `main.rs` | `analyze`, `repack`, `verify`, `prove`, `inspect`, `project`, `calibrate`, `fixture`, `selftest` (§8) |

## 2. Dead units

### 2.1 Definitions

An expert is a feed-forward block over a hidden axis of `hidden` units:

```
up_proj   [hidden, d_in]     rows are hidden units       (the checkpoint's w1)
gate_proj [hidden, d_in]     rows are hidden units       (gated FFNs only)
down_proj [d_out, hidden]    columns are hidden units    (the checkpoint's w2)

routed expert:  h = clamped_relu2(up_proj · x, 16) · 0.25      y = (down_proj · T(h)) · route_weight · 4
gated FFN:      h = silu(gate_proj · x) ⊙ (up_proj · x)        y = (down_proj · h) · route_weight
```

`T` is what the payload kind does between the activation and `down_proj`: the WHT64 rotation of each
64-unit block for `W25Q2` ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.5), then rounding to FP16 for every
routed expert. Hidden unit `j` is row `j` of `up_proj` (and of `gate_proj`) and column `j` of `down_proj`.

- A unit is **dead** when every stored weight of its `down_proj` column is exactly zero (§2.2). It is
  **live** otherwise. This is the only criterion that makes pruning lossless: whatever the unit's
  activation, as long as it is finite, its contribution to every output is `±0`.
- **In a gated expert, a unit with an Inf or NaN in its `up_proj` or `gate_proj` row stays**, whatever its
  column: nothing clamps its activation (§4.5). `analyze` goes by the column alone and counts such a unit.
- A unit is **epsilon-dead** when no weight of its column exceeds ε in magnitude. ε is finite and not
  negative. A column with an Inf or NaN is never epsilon-dead, and ε = 0 is the exact criterion. For ε > 0
  this is a lossy criterion: such a pack is not flagged lossless and `repack` refuses it without
  `--allow-lossy`.
- **Companion rows.** A zero `up_proj` or `gate_proj` row is counted (`analyze --companions`) and never
  used as a criterion. The count answers one question: whether dead units cost compute today. A dead
  unit with a non-zero row is evaluated by every kernel that visits the expert.

### 2.2 What "exactly zero" means for each payload kind

| Kind | A stored weight is exactly zero when | It is non-finite when |
|---|---|---|
| raw FP16 / BF16 / F32 | its magnitude bits are zero (`+0` or `−0`) | its exponent is all ones |
| `MXFP4` | its E2M1 nibble is `0x0` or `0x8` and its group scale is not `0xFF` | its group scale is `0xFF` (NaN), or the product of the two is beyond FP32 (2^126 × 4 and 2^127 × 2 are) |
| `W25Q2` | its group's FP16 scale is `±0`: no codebook entry is zero | its group scale is Inf or NaN |
| `INT4G32_T16` | its code equals its group's zero point and the group scale is finite | its group scale is Inf or NaN |

A column that holds a non-finite weight is never zero and is never dropped (§4.5). For `MXFP4` that is a matter of
the code and the scale together: under the scale 2^125 every code is a number of FP32, under 2^126 the codes for 4
and 6 are Inf, and under 2^127 those for 2 and more.

### 2.3 Granules

Four numbers per kind say what can be removed together. They are stored in every layer entry (§5.3).

| Kind (`payload_kind`) | Scale group `G` | Column granule `C` | Row granule | Unit granule |
|---|---:|---:|---:|---:|
| `RAW_BF16` (1), `RAW_F32` (2), raw FP16 (`0x8001`) | 1 | 1 | 1 | 1 |
| `MXFP4` (19) | 32 | 1 | 1 | 1 |
| `INT4G32_T16` (16) | 32 | 32 | 16 | 1 |
| `W25Q2` (18) | 64 | 64 | 1 | 64 |

- **Scale group**: hidden units whose `down_proj` weights share one scale (and one zero point for INT4).
  A stored column keeps the scale of the group it was quantized in, so a group's scales stay for as long
  as one of its units is live.
- **Column granule**: `down_proj` columns whose codes are stored or dropped together. One for the kinds
  that store a column's codes independently of its neighbours: the raw kinds, and `MXFP4`, whose E2M1
  nibbles share nothing but a scale. A whole group for INT4, whose 16 × 16 tensor-core fragments cannot
  lose a column, and for W25.
- **Row granule**: `up_proj` rows stored together. INT4 stores 16-row tiles; a compact matrix keeps its
  live rows in order and pads the last tile with zero rows.
- **Unit granule**: hidden units that `T` mixes. The WHT64 rotation makes every stored W25 column a mix
  of the 64 units of its block, so a W25 unit is removable only together with its whole block, and only
  when all 64 stored columns are zero. **The lossless mask of a W25 expert is closed over 64-unit
  blocks.**

`MXFP8_T16` is not an expert format in either recipe ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §4.3) and is
not a payload kind of this crate. Raw FP16 is not a `.splug` 1.0 format, hence its value above `0x8000`.

### 2.4 The reference checkpoint

`[MEASURED: sparkplug-prune analyze --per-layer 64 on [CKPT], Spark A, 2026-12-21]`. Experts 4, 12, 20,
… of each layer, the ids `tools/dead_units.py` reads; 3,101.7 MB of `w2` payload; dead units scaled
by 8. The last two columns are the share of the layer's stored bytes that the default policy (§7)
removes, net of the index a kernel must read: as `MXFP4`, which is what the checkpoint stores and what
the scan proves, and as `W25Q2` with the same masks, where only rows can go (§6.4).

| Block | Checkpoint prefix | Dead units | Share of units | Min / median / max per expert | Experts pruned, of 64 | Net, as `MXFP4` | Net, as `W25Q2`, rows only |
|---:|---|---:|---:|---|---:|---:|---:|
| 3 | `layers.5` | 389,200 | 18.559% | 271 / 711 / 3101 | 64 | 17.971% | 9.209% |
| 4 | `layers.7` | 108,432 | 5.170% | 47 / 153 / 3020 | 64 | 4.976% | 2.515% |
| 5 | `layers.9` | 176,688 | 8.425% | 48 / 329 / 2095 | 64 | 8.134% | 4.142% |
| 7 | `layers.12` | 195,792 | 9.336% | 36 / 316 / 1462 | 64 | 9.020% | 4.598% |
| 8 | `layers.14` | 64,824 | 3.091% | 14 / 110 / 362 | 64 | 2.958% | 1.475% |
| 9 | `layers.16` | 41,512 | 1.979% | 0 / 57 / 336 | 61 | 1.880% | 0.923% |
| 10 | `layers.18` | 145,008 | 6.915% | 0 / 240 / 1187 | 63 | 6.670% | 3.389% |
| 12 | `layers.21` | 46,240 | 2.205% | 0 / 27 / 2024 | 55 | 2.103% | 1.045% |
| 13 | `layers.23` | 8,856 | 0.422% | 0 / 12 / 150 | 56 | 0.372% | 0.153% |
| 14 | `layers.25` | 17,696 | 0.844% | 0 / 26 / 197 | 62 | 0.779% | 0.358% |
| 15 | `layers.27` | 1,864 | 0.089% | 0 / 1 / 46 | 25 | 0.066% | 0.024% |
| 17 | `layers.30` | 2,024 | 0.097% | 0 / 0 / 98 | 18 | 0.079% | 0.031% |
| 18 | `layers.32` | 8,712 | 0.415% | 0 / 0 / 855 | 12 | 0.393% | 0.195% |
| 19 | `layers.34` | 3,896 | 0.186% | 0 / 0 / 170 | 21 | 0.163% | 0.072% |
| 20 | `layers.36` | 24,808 | 1.183% | 0 / 0 / 2046 | 10 | 1.140% | 0.581% |
| 22 | `layers.39` | 6,152 | 0.293% | 0 / 0 / 696 | 15 | 0.273% | 0.134% |
| 23 | `layers.41` | 624 | 0.030% | 0 / 0 / 40 | 8 | 0.021% | 0.007% |
| 24 | `layers.43` | 304 | 0.014% | 0 / 0 / 16 | 5 | 0.008% | 0.002% |
| 25 | `layers.45` | 168 | 0.008% | 0 / 0 / 3 | 4 | 0.001% | 0.000% |
| 27 | `layers.48` | 280 | 0.013% | 0 / 0 / 12 | 7 | 0.007% | 0.001% |
| 28 | `layers.50` | 1,528 | 0.073% | 0 / 0 / 150 | 7 | 0.065% | 0.029% |
| 29 | `layers.52` | 192 | 0.009% | 0 / 0 / 13 | 3 | 0.005% | 0.001% |
| 30 | `layers.54` | 344 | 0.016% | 0 / 0 / 13 | 5 | 0.010% | 0.002% |
| 32 | `layers.57` | 160 | 0.008% | 0 / 0 / 5 | 5 | 0.002% | 0.000% |
| 33 | `layers.59` | 216 | 0.010% | 0 / 0 / 15 | 5 | 0.006% | 0.002% |
| 34 | `layers.61` | 1,952 | 0.093% | 0 / 0 / 176 | 11 | 0.082% | 0.037% |
| 36 | `layers.64` | 424 | 0.020% | 0 / 0 / 13 | 11 | 0.011% | 0.002% |
| 37 | `layers.66` | 280 | 0.013% | 0 / 0 / 12 | 3 | 0.008% | 0.002% |
| 40 | `mtp_layers.0` (drafter) | 3,344 | 0.159% | 0 / 0 / 384 | 7 | 0.147% | 0.073% |
| | **28 routed layers** | **1,248,176** | **2.126%** | | 792 of 1,792 | **2.043%** | **1.033%** |

916 of the 1,792 sampled routed experts hold at least one dead unit; 792 are worth pruning as `MXFP4`,
and they hold 155,898 of the 156,022 dead units counted. Stored bytes, scaled to all 14,336 routed
experts: 978.9 MB of 47,915.7 MB as `MXFP4` (986.2 MB of records less 7.3 MB of index), 262.1 MB of
25,367.2 MB as `W25Q2` rows. At aligned granularity (§7) nothing is removed in either kind, because no
group is entirely dead.

The counts reproduce `tools/dead_units.py` and
[ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md) on the same expert ids: 1,248,176 units, 18.56%
in block 3, 93.6% in the first eight blocks, a maximum of 3,101.

## 3. The compact record

A compact record is an expert record without its dead units. It is made by copying: no code and no scale
is recomputed, so every stored value decodes to exactly what it decoded to in the dense record.

### 3.1 Three rules

All three keep stored order. `G` and `C` are the granules of §2.3.

1. **Rows.** Row `r` of the compact `up_proj` (and `gate_proj`) is the `r`-th live unit.
2. **Scale groups.** A scale group of `down_proj` is stored if and only if at least one of its units is
   live. Its scales (and zero points) are copied.
3. **Columns.** Where `C = 1` (raw kinds, `MXFP4`) the compact `down_proj` holds the columns of the live
   units and nothing else: compact column `r` is compact row `r`. Where `C = G` (INT4, W25) it holds
   every column of the stored groups in place: a dead unit of a stored group keeps its column, and the
   activation fed to that column is `+0`.

The layout is therefore a function of two counts, `n_live` (stored rows) and `n_groups` (stored scale
groups), with `n_groups ≤ n_live ≤ G · n_groups`:

```
n_cols = n_live           if C = 1
n_cols = G · n_groups     otherwise
```

### 3.2 Plane arithmetic

A record is a sequence of planes: `up` codes, `up` scales, then `gate` codes and scales if the expert is
gated, then `down` codes, `down` scales. `up` and `gate` are `[n_live, d_in]` with `d_in ÷ G` scale
groups per row; `down` is `[d_out, n_cols]` with `n_groups` scale groups per row.

| Kind | Codes of a `[rows, cols]` matrix | Scales, `groups` per row |
|---|---|---|
| raw FP16, BF16 | `rows · cols · 2` B, row-major | none |
| raw F32 | `rows · cols · 4` B, row-major | none |
| `MXFP4` | `rows · ceil(cols ÷ 2)` B; column `c` is the low nibble of byte `c ÷ 2` when `c` is even, the high nibble when odd; the last nibble of a row with an odd number of columns is zero | `rows · groups` B, E8M0 |
| `W25Q2` | `rows · cols ÷ 4` B, 16 B per 64 columns ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.5) | `rows · groups · 2` B, FP16 |
| `INT4G32_T16` | `ceil(rows ÷ 16) · ceil128((cols ÷ 32) · 296)` B: 16-row tiles holding codes, scales and zero points ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.3) | inside the tile |

- **Compact records**: every plane starts on a 128-byte boundary. A plane's bytes are followed by zeros
  up to the next multiple of 128, and the record size is a multiple of 128.
- **Dense records** of `W25Q2` and `MXFP4` are the `.splug` records `[W1 codes | S1 | W2 codes | S2]`,
  planes back to back, byte for byte ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.5, §6.6). At the reference
  shape every plane is already a multiple of 128 B, so the compact layout of an unpruned expert *is* the
  `.splug` record. Dense records of the other kinds use the padded layout.
- In a compact `MXFP4` `down_proj`, compact column `r` holds the nibbles that the column of the `r`-th
  live unit held, and its scale is the byte of its unit's group: `S2[n, group]`, with the group found as
  in §5.6. A stored group has between 1 and 32 columns.

### 3.3 Sizes at the reference shape

`hidden` 4,096, `d_in` 768, `d_out` 768 ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.5, §6.6).

| Kind | Dense record | Per hidden unit | A dead unit removes | A dead scale group removes in addition |
|---|---:|---:|---|---|
| `MXFP4` | 3,342,336 B | 816 B | 792 B: its row (384 + 24) and its column (384) | 768 B: its `S2` scales |
| `W25Q2` | 1,769,472 B | 432 B | nothing on its own (§2.3) | 27,648 B per dead 64-block: 64 rows of 216 B, 12,288 B of codes, 1,536 B of scales |
| `INT4G32_T16` | 3,653,632 B | 892 B | its row, 7,168 B for every 16 dead rows | 296 B in each of the 48 `down_proj` tiles, before the tile is padded to 128 B |
| raw FP16 / BF16 | 12,582,912 B | 3,072 B | 3,072 B: row 1,536, column 1,536 | — |

Padding rounds these down: by less than 128 B per plane, and per tile for INT4. Two records pinned by
`tests/parity.rs`:

- `MXFP4`, 743 dead units of which one whole group: 3,353 rows, 3,353 columns, 127 groups.
  `up` 1,287,552 + 80,512 B, `down` 1,287,936 + 97,536 B: **2,753,536 B** of 3,342,336.
- `W25Q2`, three dead blocks: 3,904 rows, 3,904 columns, 61 groups.
  `up` 749,568 + 93,696 B, `down` 749,568 + 93,696 B: **1,686,528 B** of 1,769,472.

### 3.4 Aligned and ragged records

A compact record is **aligned** when no stored scale group has lost a unit: `n_live = G · n_groups`. It
is then an ordinary record of `n_live` hidden units: compact row `r` feeds compact column `r`, every
group is whole, and a kernel needs the two counts and nothing else. Raw kinds are always aligned
(`G = 1`), and so is every lossless W25 plan.

Otherwise the record is **ragged**, and a kernel needs the expert's mask words and active-index table
(§5.5) on every visit:

- `MXFP4`: rows and columns still coincide, but groups have between 1 and 32 columns. The index says
  where each group's columns begin.
- INT4, and W25 under a lossy mask: every column of a stored group is present, so the activations of the
  live rows are scattered to their columns and the columns of dead units are fed `+0`.

## 4. Parity

**Claim.** If a mask is lossless for a record (§4.4) and the activations are finite, the pruned expert
computes the same bits as the unpruned one: every output of every expert, and every sum of routed
experts. A NaN equals a NaN; `+0` does not equal `−0`.

### 4.1 Three evaluators

`eval.rs` evaluates an expert in three forms, and the claim is two links between them.

- **reference** — the dense record, every hidden unit computed. A transcription of the engine's CPU
  reference for routed experts (`sparkplug-core`, kernels K06 and K08), held against it by
  `tests/conformance.rs`.
- **masked** — the dense record, with the activation of every dead unit replaced by `+0` before `T`.
- **pruned** — the compact record, addressed only through what a prune pack stores for it: the record,
  the mask words and the active-index table. Activations of the stored rows are placed in the stored
  column space, then the same `T` and the same `down_proj` accumulation run over the stored columns.

`pruned ≡ masked` is a property of the repacker and holds for every mask. `masked ≡ reference` is a
property of the weights and holds when the mask is lossless.

### 4.2 The canonical order

```
dot(w, x):      acc ← +0.0;  for c = 0, 1, …:  acc ← acc + w[c] · x[c]
INT4 row:       total ← +0.0;  for each group g:  acc ← +0.0;  for c in g:  acc ← acc + q[c] · x[c]
                                                   total ← total + scale[g] · acc
slot sum:       y ← +0.0;  for each routed slot in order:  y ← y + slot
```

binary32, round to nearest even, multiply and add as separate operations. Four facts of IEEE 754
arithmetic carry the proof:

- **Z1.** `a + (±0) = a`, bit for bit, for every `a` that is not `−0`. A NaN stays a NaN.
- **Z2.** `(+0) + (±0) = +0`.
- **Z3.** A sum is `−0` only when both operands are `−0`. An accumulator that starts at `+0` is therefore
  never `−0`.
- **Z4.** `(±0) · b = ±0` for every finite `b`. `(±0) · Inf` is NaN.

**Lemma.** In a canonical sum, inserting or deleting terms that are exactly `±0`, anywhere, changes no
bit of the result. By Z3 the accumulator is never `−0`, so by Z1 and Z2 each such term leaves it
unchanged, and the remaining terms meet the same accumulator in the same order.

### 4.3 pruned ≡ masked, for every mask

Take any mask whose dropped `down_proj` columns hold no non-finite weight.

1. **Activations.** The stored rows of `up_proj` and `gate_proj` are byte copies, with their scales, of
   the rows of the live units. Each decodes to the same values and meets the same `x` in the same order:
   the activation of every live unit is the same bits in both evaluators.
2. **Hidden transform.** `T` acts inside blocks of the unit granule. For W25 a stored group is a whole
   64-unit block; in both evaluators it holds the activations of its live units and `+0` for its dead
   ones, so the rotation and the rounding see the same 64 values. For every other kind `T` is the
   identity or acts on one value at a time.
3. **Accumulation.** The stored columns are byte copies with their scales, and they are met in the same
   relative order. What the masked evaluator has in addition are the terms of the dropped columns. Each
   is `w · t` with `w` finite and `t = ±0`: `t` is `+0`, or the rotation of an all-`+0` block. By Z4 it
   is `±0`, and by the lemma it changes nothing. For INT4 a dropped group contributes `scale · (+0)` with
   a finite scale, again `±0`.
4. **Slot sum.** Equal slot outputs summed in the same order are equal. An expert with no live unit
   outputs `+0` times its route weight in both.

The one condition, finite dropped weights, is enforced by the repacker: `repack::check_droppable` refuses
to drop a column that holds an Inf or a NaN, whatever the mask says. In the dense record such a weight
turns the `+0` it is fed into a NaN; dropping the column would silently remove that NaN.

### 4.4 masked ≡ reference, when the mask is lossless

A mask is **lossless** for a record when every unit it drops has an exactly-zero `down_proj` column and,
in a gated expert, no Inf or NaN in its rows, and, where the unit granule is 64, units are dropped only as
whole blocks whose 64 stored columns are all zero (`repack::check_lossless`).

The two evaluators then differ only in the terms of the dropped units. In the reference a term is
`(±0) · t` with `t` the transformed activation; in the masked evaluator it is `(±0) · (±0)`. If `t` is
finite both are `±0` by Z4, and by the lemma neither changes the sum.

For W25 the condition must cover the block: the stored column `c` of a block multiplies a mix of the
block's 64 activations, so zeroing one activation changes what all 64 columns see, and nothing is
lossless unless all 64 columns are zero. No stored W25 weight is zero by its code, only by a zero scale.

### 4.5 Preconditions

| Precondition | Why | What happens without it |
|---|---|---|
| Accumulators start at `+0`; surviving terms keep their relative order | Z3 and the lemma | From a `−0` start, a sum of `−0` terms is `−0` and deleting a `+0` term among them flips its sign. The values stay equal. |
| Round to nearest | Z3 | Rounding toward −∞ makes `x + (−x) = −0`. |
| Activations of dropped units are finite | Z4 | `0 · Inf = NaN` in the dense record and no NaN in the pruned one. |
| No Inf or NaN in the rows of a dropped gated unit | its activation is not finite for any input | The repacker keeps the unit; `check_lossless` refuses a mask that drops it. |
| Dropped weights are finite | Z4 | The repacker refuses (§4.3). |
| W25 units go as whole zero blocks | §4.4 | `check_lossless` refuses; the mask is lossy. |

- **The routed experts need no condition on their input.** The clamped ReLU² is finite for every input
  bit pattern, NaN and Inf included (`tests/parity.rs` runs all classes of them), and for every row. A
  SwiGLU expert can overflow, also with finite rows: for an input that drives a dead unit's activation to
  Inf, the *dense* record outputs NaN and the pruned one does not. The pruned expert is then still exactly
  the masked one.
- **`Iterator::sum`.** The engine's CPU reference K06 sums with Rust's `Iterator::sum`, which starts at
  `−0.0`. Against it the canonical order gives equal values and differs at most in the sign of a dot
  product that is exactly zero; `tests/conformance.rs` pins both statements and finds no such case on
  live experts.
- **Kernel reduction order.** The proof needs the surviving terms summed in the same order on both
  sides. A kernel whose reduction tree depends on where a column sits (fixed-shape trees over
  tensor-core fragments, lane-wise partial sums) associates the surviving terms of a compact record
  differently from those of the dense one. Its outputs then agree with the dense kernel's within the
  rounding of the reduction — the kernel tolerances of [CUDA_KERNELS.md](CUDA_KERNELS.md) §6 — not bit
  for bit. The 0-ULP guarantee is that of the CPU reference order; a kernel for compact records would be
  validated against the CPU pruned evaluator, as K06 is validated against the CPU reference today.
- **Fused multiply-add** does not break the lemma: `fma(w, t, acc)` with `w · t = ±0` is `acc + (±0)`.
  Both sides must contract the same way.

### 4.6 What is checked, and when

| When | Check |
|---|---|
| `repack --masks-from`, before the first expert is read | the mask pack has every layer that is repacked, with as many experts and units as the source. |
| `repack`, every expert | `check_lossless` against the dense record. One failure is an error, or with `--allow-lossy` clears the pack's `LOSSLESS` flag. |
| `repack`, every expert | `check_droppable`, with or without records. |
| `repack`, `verify --source`, `prove` | sampled experts evaluated on random inputs: pruned against masked, pruned against reference, and slot sums of several routed experts. A pack flagged lossless must be bit-exact in all three; any pack must be bit-exact in the first. |
| `verify --source`, every expert read | `source_crc32c`: the pack was made from this record. |

On the reference checkpoint `[MEASURED: sparkplug-prune prove --per-layer 4, Spark A, 2026-12-21]`: 116
experts of 29 layers pruned in memory, 49 of them with dead units, 387,710,976 → 379,969,920 B of
records (1.997% removed). Pruned against masked, pruned against the unpruned reference (356,352
outputs) and routed slot sums (89,088 outputs): bit-exact, 0 ULP.

## 5. The prune pack

A prune pack (`SPPRMASK`) holds the live masks, the active-index tables and, optionally, the compact
records of every expert of a model. It follows the conventions of `.splug`
([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §1–§3): little-endian, a 256-byte header at offset 0 whose common
fields sit at the offsets `.splug` uses, zero-filled padding, the same three alignments, CRC32C on
everything small and BLAKE3 on everything large, a 64-byte footer, the header written last.

Every offset is relative to the start of the blob. A pack can be a file of its own or a section of a
`.splug` artifact (§5.9).

### 5.1 Layout

```
offset 0
┌──────────────────────────────────────────────────────────────┐
│ PackHeader (256 B) + zero padding to 4 KiB                   │
├──────────────────────────────────────────────────────────────┤
│ layer table    layer_count × 128 B           (4 KiB aligned) │
│ expert table   expert_count × 32 B           (4 KiB aligned) │  index region
│ per layer: mask plane, then index-table plane                │  [4096, index_end)
│                fixed stride per expert  (each 4 KiB aligned) │
├────────── records_offset (2 MiB aligned, optional) ──────────┤
│ per layer (2 MiB aligned): compact expert records,           │  records region
│                each on an align_record boundary              │  [records_offset, records_end)
├────────────── footer_offset (4 KiB aligned) ─────────────────┤
│ PackFooter (64 B) + zero padding to 4 KiB                    │
└──────────────────────────────────────────────────────────────┘
file_bytes
```

The placement is canonical: a function of the layer list and of the record sizes, with no slack. A
reader recomputes it and refuses a pack that is laid out any other way.

```
layer_table_offset  = 4096
expert_table_offset = ceil4096(4096 + layer_count · 128)
planes_offset       = ceil4096(expert_table_offset + expert_count · 32)
pos = planes_offset;  for each layer, in table order:
    mask_offset = pos
    ait_offset  = ceil4096(mask_offset + n_experts · mask_stride)
    pos         = ceil4096(ait_offset  + n_experts · ait_stride)
index_end           = pos

with records:
    pos = index_end;  for each layer, in table order:
        layer.records_offset = pos = ceil2M(pos)
        for each expert:  record at  pos = ceil(pos, align_record);  pos += record_bytes
        layer.records_bytes = pos − layer.records_offset
    records_offset = ceil2M(index_end);  records_end = pos
footer_offset       = ceil4096(records_end)     with records
                    = index_end                 without
file_bytes          = footer_offset + 4096
```

Everything a kernel needs for expert `e` of a layer is arithmetic on the layer entry: its mask words at
`mask_offset + e · mask_stride`, its index table at `ait_offset + e · ait_stride`, its record through
expert-table entry `first_expert + e`. Nothing is parsed.

- A mapping of a pack file at a 2 MiB-aligned address puts every table and plane on a 4 KiB boundary,
  every layer's records on a 2 MiB boundary, and every mask row, index-table row, record and plane of a
  record on a 128-byte boundary. `mmap::MappedPack` maps `MAP_SHARED | PROT_READ` at such an address, as
  the engine maps a `.splug` ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.4).
- The masks and index tables of the whole reference model, 29 layers of 512 experts of 4,096 units, are
  a pack of **17,592,320 B**: `planes_offset` 483,328, then 262,144 B of masks and 327,680 B of index
  tables per layer.
- A pack with records pays up to 2 MiB of padding per layer, as `.splug` sections do.

### 5.2 PackHeader — 256 bytes at offset 0

| Offset | Size | Field | `.splug` field at the same offset |
|---:|---:|---|---|
| 0 | 8 | `magic` = `"SPPRMASK"` | `magic` |
| 8 | 4 | `version_major` = 1 | `version_major` |
| 12 | 4 | `version_minor` = 0 | `version_minor` |
| 16 | 4 | `header_bytes` = 256 | `header_bytes` |
| 20 | 4 | `endian_tag` = `0x01020304` | `endian_tag` |
| 24 | 8 | `file_bytes` | `file_bytes` |
| 32 | 8 | `flags`: bit 0 `HAS_RECORDS`, bit 1 `LOSSLESS` | `flags` |
| 40 | 4 | `criterion`: 1 exact zero, 2 epsilon, 3 external | |
| 44 | 4 | `epsilon` (binary32, finite, not negative; 0 for criterion 1) | |
| 48 | 8 | `layer_table_offset` = 4096 | `section_table_offset` |
| 56 | 4 | `layer_count` | `section_count` |
| 60 | 4 | `layer_entry_bytes` = 128 | `section_entry_bytes` |
| 64 | 8 | `expert_table_offset` | `tensor_table_offset` |
| 72 | 4 | `expert_count` | `tensor_count` |
| 76 | 4 | `expert_entry_bytes` = 32 | `tensor_desc_bytes` |
| 80 | 8 | `planes_offset` | |
| 88 | 8 | `index_end` | |
| 96 | 8 | `records_offset` (0 without records) | `payload_offset` |
| 104 | 8 | `records_end` (0 without records) | |
| 112 | 4 | `align_tile` = 128 | `align_tile` |
| 116 | 4 | `align_tensor` = 4096 | `align_tensor` |
| 120 | 4 | `align_section` = 2097152 | `align_section` |
| 124 | 4 | `checksum_kind` = 3 (CRC32C and BLAKE3) | `checksum_kind` |
| 128 | 32 | `index_blake3` over `[4096, index_end)` | `index_blake3` |
| 160 | 32 | `records_blake3` over `[records_offset, records_end)` | `payload_blake3` |
| 192 | 16 | `source_id`: what the masks were computed from; zero when unknown | `uuid` |
| 208 | 8 | `total_units`: hidden units over every expert | |
| 216 | 8 | `footer_offset` | `footer_offset` |
| 224 | 8 | `live_units` | |
| 232 | 4 | `layer_table_crc32c` | |
| 236 | 4 | `expert_table_crc32c` | |
| 240 | 4 | `align_record`: a power of two from 128 to 2,097,152; 128 by default | |
| 244 | 8 | reserved, zero | |
| 252 | 4 | `header_crc32c` over `[0, 252)` | `header_crc32c` |

- `LOSSLESS` is set by the repacker when every mask of the pack passed `check_lossless` against the
  record it was applied to. A reader that needs the guarantee of §4 requires the flag.
- `criterion` 3 marks masks taken from another pack (`repack --masks-from`): for example masks computed
  on the checkpoint and applied to an artifact that stores the same experts in another kind.
- `source_id` is the first 16 bytes of the BLAKE3 of the SafeTensors shard headers, in file-name order,
  or the `uuid` of a `.splug` artifact.
- Without records, `records_blake3` is the BLAKE3 of the empty string.

### 5.3 LayerEntry — 128 bytes

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | `layer_id`: block index; 40 for the MTP block, as `TensorDesc.layer` |
| 4 | 4 | `payload_kind` (§2.3) |
| 8 | 4 | `n_experts` |
| 12 | 4 | `hidden` |
| 16 | 4 | `d_in` |
| 20 | 4 | `d_out` |
| 24 | 4 | `flags`: bit 0 gated |
| 28 | 4 | `first_expert`: index of the layer's first entry in the expert table |
| 32 | 4 | `row_granule` |
| 36 | 4 | `group_granule` |
| 40 | 4 | `mask_stride` = `ceil128(ceil(hidden ÷ 64) · 8)` |
| 44 | 4 | `ait_stride` = `ceil128((ceil(hidden ÷ 64) + 1) · 8)` |
| 48 | 8 | `mask_offset` |
| 56 | 8 | `ait_offset` |
| 64 | 8 | `records_offset` (0 without records) |
| 72 | 8 | `records_bytes` |
| 80 | 8 | `dense_record_bytes`: size of one unpruned record |
| 88 | 8 | `live_units` over the layer |
| 96 | 4 | `mask_crc32c` over `n_experts · mask_stride` bytes |
| 100 | 4 | `ait_crc32c` over `n_experts · ait_stride` bytes |
| 104 | 8 | `aux`: the WHT64 sign mask for `W25Q2`, else 0 |
| 112 | 4 | `col_granule` |
| 116 | 12 | reserved, zero |

The granules repeat what `payload_kind` implies, so that a kernel reads them and a reader checks them.
At the reference shape `mask_stride` is 512 and `ait_stride` 640.

A pack is addressed by `(layer_id, expert)`: no two layer entries carry the same `layer_id`. The writer
refuses such a list of layers and `parse` refuses such a pack.

### 5.4 ExpertEntry — 32 bytes

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | `record_offset`, relative to the layer's `records_offset` |
| 8 | 4 | `record_bytes` (0 without records, and for an expert with no live unit) |
| 12 | 4 | `n_live`: stored `up_proj` rows |
| 16 | 4 | `n_groups`: stored `down_proj` scale groups |
| 20 | 4 | `flags` |
| 24 | 4 | `record_crc32c` of the stored record |
| 28 | 4 | `source_crc32c` of the dense record the mask was computed from; 0 if unknown |

The flags follow from the counts, and a reader checks that they do:

| Bit | Name | Set when | Meaning |
|---:|---|---|---|
| 0 | `DENSE` | `n_live = hidden` | no unit is dead; the record is the unpruned record |
| 1 | `EMPTY` | `n_live = 0` | no unit is live; the record is empty and the expert outputs `+0` |
| 2 | `ALIGNED` | `n_live = group_granule · n_groups` | §3.4: a kernel needs neither the mask nor the index table |

A stored record always has the compact layout of §3.2 for its `(n_live, n_groups)`, and its size is the
size that layout implies.

### 5.5 Mask words and active-index table

With `blocks = ceil(hidden ÷ 64)`:

- **Mask row**, `mask_stride` bytes: `blocks` little-endian `u64` words. Bit `i` of word `b` is hidden
  unit `64 · b + i`; it is set when the unit is live. Bits at or beyond `hidden` are clear.
- **Index-table row**, `ait_stride` bytes: `blocks + 1` entries `{u32 row_base, u32 group_base}`. Entry
  `b` holds what precedes block `b` in the compact record: the live units before it, and the stored
  scale groups before it. The last entry holds the totals, `(n_live, n_groups)`.

Both rows are zero-padded to their stride. The index table is redundant with the mask: it is its prefix
sum, and a reader verifies that it is. It exists so that a kernel finds any unit with one 8-byte load
and one population count, without scanning the mask.

A mask word of a W25 block under a lossless mask is all ones or all zeros.

### 5.6 Locating a unit

For hidden unit `u = 64 · b + i`, with `w` the mask word of block `b`, `(row_base, group_base)` its
index-table entry, and `G`, `C` the granules of the layer:

```
below  = popcount(w & ((1 << i) − 1))
row    = row_base + below                         if bit i of w is set; else the unit has no row
k      = i ÷ G                                    the unit's scale group inside the block
bits(j) = (w >> (j · G)) & ((1 << G) − 1)         all 64 bits when G = 64
if bits(k) = 0: the group is not stored; the unit has no column
group  = group_base + |{ j < k : bits(j) ≠ 0 }|   G = 1: group_base + below
col    = row                                      if C = 1 (a dead unit has no column)
col    = G · group + (i mod G)                    otherwise
```

`plan::locate` is this arithmetic; `tests/mask_codec.rs` holds a second implementation written from this
section against it and against the stored records.

### 5.7 PackFooter — 64 bytes at `footer_offset`

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | `magic_end` = `"SPPRMEND"` |
| 8 | 8 | `file_bytes` (copy) |
| 16 | 4 | `header_crc32c` (copy) |
| 20 | 4 | `footer_crc32c` over footer bytes `[0, 20)` |
| 24 | 32 | `records_blake3` (copy) |
| 56 | 8 | reserved, zero |

The footer sits in its own zero-padded 4 KiB page: `file_bytes = footer_offset + 4096`. It has the field
layout of the `.splug` footer ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §3.4) and detects truncation with
one read.

### 5.8 Checksums and verification

| Region | Checksum | Checked by |
|---|---|---|
| header `[0, 252)` | CRC32C at 252 | `PackView::parse` |
| footer `[0, 20)` | CRC32C at 20 | `parse` |
| layer table | CRC32C in the header | `parse` |
| expert table | CRC32C in the header | `parse` |
| mask plane, index-table plane of each layer | CRC32C in the layer entry | `verify_index` |
| index region `[4096, index_end)` | BLAKE3 in the header | `verify_index` |
| each record | CRC32C in its expert entry | `verify_records` |
| records region, alignment gaps included | BLAKE3 in the header and the footer | `verify_records` |

A conforming reader, in order:

1. `parse`: magic, endian tag, major version, entry sizes, alignment constants, `checksum_kind`,
   `align_record`, no unknown flag, a criterion consistent with its epsilon, zero reserved bytes, the
   header CRC; `file_bytes` equal to the length of the blob; the footer and its agreement with the
   header; the two table CRCs; the granules and `dense_record_bytes` of every layer entry; layer ids
   that all differ; the canonical placement of the tables, the planes, the records region and the footer
   (§5.1), none of them ending beyond the blob; no layer with more live units than units; unit totals
   equal to the sums over the layer table.
2. `verify_index`: the index BLAKE3 and the plane CRCs; all padding zero; for every expert, an index
   table that is the prefix sum of its mask, an entry whose counts and flags follow from its mask, and a
   record that lies where §5.1 puts it with the size its mask implies; the live units and record bytes of
   every layer.
3. `verify_records`: the records BLAKE3, every record CRC, and zero bytes everywhere between records.

`parse` hashes nothing large and is what a loader runs at start-up; the other two are the offline
verifier's (`sparkplug-prune verify`).

Every field of a pack is input, whatever its checksums say. An offset or a count is checked against the
length of the blob before it enters a sum or a product, so a value near 2^64 is refused, not wrapped. An
index is bounded before it is used: `locate` saturates and never panics on corrupt tables. Two
properties follow, and `tests/mask_codec.rs` holds both on packs damaged at random and resealed with
every checksum recomputed:

- a pack that parses can be walked, located in, described and, where a record decodes, evaluated without
  a panic, whether or not it verifies;
- a pack that verifies hands out every expert, and every record of it decodes and evaluates.

**Writing.** `PackWriter` streams records as they arrive, then writes the index region and the footer,
syncs, and writes the header last. `PackFile` writes under a temporary name and renames after a final
sync: a pack exists under its name only once it is complete and durable. The temporary file is always a
new one, never what a link leads to or what another pack is written to. A pack takes the place of an earlier
pack or of an empty file. Anything else under that name is refused, before the first expert is read and
again before the rename. The bytes are a function of the source and the options alone: no timestamp, and
the same bytes for any number of threads.

### 5.9 As a section of a `.splug` artifact

Not applied: this is a proposal, and it changes nothing in `sparkplug-format`.

- A masks-only pack is embedded as one section, 2 MiB-aligned like every section. Its internal offsets
  are relative to its start, so its alignments hold wherever the section starts.
- The expert tensors of a pruned layer keep their `TensorDesc`. Records are no longer `stride_bytes`
  apart: expert `e` starts at the pack's `record_offset`, which the expert table gives. Dense experts
  keep their bytes.
- It needs a section kind and a minor version of the format. Until a kernel reads compact records there
  is nothing to version.

## 6. GB10 byte-savings math

### 6.1 Labels

Nothing in this section is a measurement of speed. Every figure carries one of two labels:

- **`[ROOFLINE]`** — streamed bytes ÷ a bandwidth, and nothing else. An upper bound on throughput, not a
  forecast.
- **`[ESTIMATE]`** — the step model of [SPEC.md](SPEC.md) §4.1: `step = streamed bytes ÷ bandwidth +
  launches × 2.5 µs + x` with `x = 0`, and `tok/s = tokens per step ÷ step`.

Bytes per step are themselves an `[ESTIMATE]`: they assume that the experts of a layer are visited
uniformly, which no route census has confirmed.

Bandwidths: 273 GB/s is the peak of the GB10 and has never been observed as a sustained rate; 233 GB/s
is the DRAM bound measured on Spark A ([M1_NOTES.md](M1_NOTES.md)); 225 GB/s is what the step model
plans with ([SPEC.md](SPEC.md) §4.3).

### 6.2 Bytes per visit

A visit of expert `e` streams its record, and, if the record is ragged, its mask row and index-table row.

```
saved(e) = dense_record_bytes − compact_record_bytes(n_live, n_groups) − index_bytes(e)
index_bytes(e) = 0                            aligned or dense
               = mask_stride + ait_stride     ragged: 512 + 640 = 1,152 B at the reference shape
```

The policy (§7) leaves an expert dense when `saved(e)` would not be positive. Per layer,
`s̄ = mean over experts of saved(e)`. On the reference checkpoint (§2.4), as `MXFP4`: 600,638 B per visit
in block 3 (17.97% of a record), 4,918 B in the drafter.

### 6.3 Bytes per step

Reference point: c1, K = 2, 4,049.7 MB and 526 launches per step, 2.143 tokens per step
([SPEC.md](SPEC.md) §4.2, §4.3).

```
routed layers:   distinct experts per layer per step = 92 · (1 − e^(−8.46 · 3 ÷ 92)) = 22.18
                 saved per step = Σ over the 28 layers of 22.18 · s̄(layer)
drafter:         2 draft steps × 10 routes = 20 visits;  saved per step = 20 · s̄(drafter)
```

`[ESTIMATE]`, from the sampled census of §2.4:

| | Default recipe, lossless | Default recipe, checkpoint masks on W25 rows | Recipe `mxfp4` |
|---|---:|---:|---:|
| Routed experts streamed | 1,098.9 MB | 1,098.9 MB | 2,075.7 MB |
| Routed experts saved | 0 | 11.35 MB (1.033%) | 42.41 MB (2.043%) |
| Drafter experts streamed | 66.8 MB | 66.8 MB | 66.8 MB |
| Drafter experts saved | 0.10 MB (0.147%) | 0.10 MB | 0.10 MB |
| Step before | 4,049.7 MB | 4,049.7 MB | 5,026.5 MB |
| Step after | 4,049.6 MB | 4,038.3 MB | 4,984.0 MB |
| Share of the step | 0.002% | 0.283% | 0.846% |

The step of recipe `mxfp4` is the reference step with its routed experts replaced:
4,049.7 − 1,098.9 + 2,075.7 MB.

The saving is front-loaded: the first eight routed blocks hold 93.6% of the dead units, so 8 of the 28
routed layers carry nearly all of it.

### 6.4 Time and throughput

Exchange rate at the reference point `[ESTIMATE]`: 100 MB per step are 0.444 ms and 2.61 tok/s at
225 GB/s; 0.366 ms and 3.08 tok/s at 273 GB/s.

**Default recipe, lossless.** 0.10 MB per step: 0.0004 ms `[ROOFLINE]`, +0.003 tok/s `[ESTIMATE]` at
225 GB/s. Nothing.

**Default recipe, checkpoint masks applied to the W25 rows.** 11.45 MB per step.

| Bandwidth | Streaming `[ROOFLINE]` | Ceiling, tok/s `[ROOFLINE]` | Step `[ESTIMATE]` | tok/s `[ESTIMATE]` |
|---|---|---|---|---|
| 273 GB/s (peak) | 14.834 → 14.792 ms | 144.5 → 144.9 | 16.149 → 16.107 ms | 132.69 → 133.03 (+0.26%) |
| 233 GB/s (measured) | 17.381 → 17.332 ms | 123.3 → 123.6 | 18.696 → 18.647 ms | 114.61 → 114.92 (+0.26%) |
| 225 GB/s (planning) | 17.999 → 17.948 ms | 119.1 → 119.4 | 19.314 → 19.263 ms | 110.95 → 111.24 (+0.26%) |

This row is **not lossless against the artifact**. A unit that is dead in the checkpoint is not dead in
the W25 record: the 64 stored columns of its block are a quantized mix, and the codebook has no zero.
Dropping the unit's `up_proj` row removes 216 B and a pure quantization-error term from the output. That
moves the expert towards the checkpoint, and it is a change of what the artifact computes: the pack is
written with criterion 3, without the `LOSSLESS` flag, only under `--allow-lossy`, and making it a
default is a decision for the quality gates of [SPEC.md](SPEC.md) §10. No quality figure exists for it.

**Recipe `mxfp4`.** 42.50 MB per step, bit-exact.

| Bandwidth | Streaming `[ROOFLINE]` | Ceiling, tok/s `[ROOFLINE]` | Step `[ESTIMATE]` | tok/s `[ESTIMATE]` |
|---|---|---|---|---|
| 273 GB/s (peak) | 18.412 → 18.257 ms | 116.4 → 117.4 | 19.727 → 19.572 ms | 108.62 → 109.49 (+0.80%) |
| 233 GB/s (measured) | 21.573 → 21.391 ms | 99.3 → 100.2 | 22.888 → 22.706 ms | 93.62 → 94.37 (+0.80%) |
| 225 GB/s (planning) | 22.340 → 22.151 ms | 95.9 → 96.7 | 23.655 → 23.466 ms | 90.58 → 91.31 (+0.81%) |

These rows are for kernels that read whole experts, as they did until 2026-12-24 (see the note under the table at the top).

The step model counts bytes. A pruned expert also skips the dot products of its dead rows, 2.1% of the
rows of the routed experts; that work is part of `x` and no figure is claimed for it.

Stored bytes, which are what the page cache and the artifact hold: 978.9 MB of 47,915.7 MB for the
routed experts of recipe `mxfp4`, 2.5 MB of the drafter's 1,711.3 MB in either recipe.

### 6.5 Against 200 tok/s

`[ESTIMATE]`. At 2.143 tokens per step, 200 tok/s is a step of 10.714 ms. With 526 launches and x = 0
that leaves 9.399 ms of streaming: 2,114.8 MB at 225 GB/s, 2,565.9 MB at 273 GB/s. The step streams
4,049.7 MB today, so it must shed **1,934.9 MB at 225 GB/s, 1,483.8 MB at 273 GB/s**.

| | MB per step | Share of the 1,934.9 MB |
|---|---:|---:|
| Lossless pruning, default recipe | 0.10 | 0.005% |
| Checkpoint masks on W25 rows (changes output) | 11.45 | 0.59% |
| ADR-012 E-B2: re-encode, live units first, whole tiles | 21.4 | 1.1% |

Recipe `mxfp4` removes more bytes (42.50 MB) from a step that is 976.8 MB longer to begin with. Dead
neurons are at most about one hundredth of the distance, whichever way they are removed.

## 7. Policy

`policy.rs` decides, per expert, what to do with the units a criterion calls dead.

- **Granularity `unit`** (default): every dead unit loses its row and, where `C = 1`, its column; a
  scale group goes when all of its units are dead. Removes the most; the record may be ragged.
- **Granularity `aligned`**: only whole dead scale groups go, rows and columns together. The record is
  always aligned: one number per expert, no index on the hot path.
- **Pricing.** An expert is pruned only if a visit then streams at least `min_gain` bytes fewer (1 by
  default), index included; otherwise it is stored dense. At `unit` granularity the aligned plan is
  priced too and wins unless the unit plan streams strictly fewer bytes.
- **Census** (`repack --masks-only --census`): every dead unit is recorded, unpriced. This is for masks
  that another repack takes over with `--masks-from` and prices again in its own payload kind.

On the reference checkpoint as `MXFP4`, two dead units pay for the index: 1,536 B of record against
1,152 B of index. A single one does not: after padding it removes 384 B. That is why 792 of the 916
sampled experts with dead units are pruned: the other 124 hold one dead unit each.

## 8. The tool

`cargo run --release -p sparkplug-prune -- <command>`. CPU only; sources are opened read-only. Exit
status 0 on success, 1 on an error, 2 on a parity failure, a calibration target out of reach or a usage
error.

### 8.1 Commands

| Command | What it does |
|---|---|
| `analyze <source> [--per-layer N] [--epsilon E] [--companions] [--target KIND,…] [--layers ID,…] [--threads N] [--json FILE]` | the census of §2.4 and the projections of §6 |
| `repack <source> -o <pack> [--masks-only] [--granularity unit\|aligned] [--min-gain B] [--census] [--epsilon E] [--masks-from PACK] [--allow-lossy] [--align-record B] [--verify N]` | writes a prune pack, then evaluates `N` experts per layer against the source (2 by default) |
| `verify <pack> [--source PATH] [--per-layer N] [--inputs N] [--routes N] [--index-only]` | §5.8, and with a source the parity check of §4.6 |
| `prove <source> [--per-layer N] [--inputs N] [--routes N] [--granularity …] [--min-gain B]` | prunes sampled experts in memory and checks parity; writes nothing |
| `inspect <pack> [--expert LAYER:EXPERT]` | header, layers, and one expert's entry, mask words and index table |
| `project (--saved-mb MB \| --routed-share PERCENT \| --mean-active K) [--step-mb MB]` | the tables of §6.4 for a number of bytes, or for fewer routes a row |
| `calibrate <trace> [--target-k K] [--max-kl NATS] [--setting MIN_K:CUM_MASS] [--unpruned-blocks ID,…] [--pack PACK] [--json FILE]` | the router thresholds of §11 for a trace of routes, beside the engine's default |
| `fixture <dir> [--kind K] [--layers N] [--experts N] [--hidden N] [--d-in N] [--d-out N] [--gated] [--mtp] [--dead SHARE] [--routes FILE]` | a synthetic SafeTensors checkpoint with planted dead units, and a synthetic trace of routes |
| `selftest [--reference-shape]` | 40 synthetic cases: every payload kind, gated and not, both granularities, with and without records, through analyze, repack and verify |

Every command takes `--help`; the options that only size a run (`--threads`, `--seed`, `--layers ID,…`)
are in this table for `analyze` alone. `repack -o`, `analyze --json` and `calibrate --json` refuse a file
that the command reads, whatever name leads to it (exit status 1). `fixture` writes over no shard that is
there already. A kind of `--target` that cannot hold a layer's experts, such as `w25` for gated ones, is not
priced for it.

A run that would do less than it was asked for is an error too (exit status 1): an id in `--layers` that
the source does not have, a parity check with `--inputs 0`, `analyze --per-layer 0`. (For `verify` and
`prove`, `--per-layer 0` is every expert.) So is a number that means nothing: `--threads 0`, an `--epsilon`
below 0 or not finite, `--dead` outside 0 to 1, `--routed-share` outside 0 to 100, a `--step-mb` that is not
finite and above 0.

### 8.2 Sources

| Source | Recognised as | Kinds |
|---|---|---|
| SafeTensors directory or shard | `<prefix>.experts.<e>.{w1,w2}.weight` with `weight_scale`, `U8` | `MXFP4`, as the reference checkpoint packs it |
| | `<prefix>.experts.<e>.{up_proj,down_proj,gate_proj}.weight`, or float `w1`, `w2` (`w3`) | raw FP16, BF16, F32 |
| `.splug` artifact | tensors of role `MOE_EXPERTS` | `W25Q2`, `MXFP4` |

`layers.<s>` prefixes are mapped to block indices through `hybrid_layer_pattern` of `params.json`;
`mtp_layers.0` follows the last block (40 for the reference model).

A prefix that is not a plain `layers.<s>`, such as `model.layers.<n>.mlp`, belongs to the stack of blocks that its
name has before the first number, and that number counts: block 10 comes after block 2, whatever the order of the
texts. Each such stack follows the last block of the one before it, in the order of their names, and the stacks
whose name begins with `mtp` come last. A prefix without a number is a stack of its own.

A `params.json` that is there has to be readable: if it is no JSON, or its pattern no string, the
checkpoint is refused. Without the file, or without a pattern in it, layers go by the number in their name.

A source never yields two layers with one id. Two prefixes that map to one block, a sublayer number the
pattern does not reach that falls on another layer's id, and two `MOE_EXPERTS` tensors of one layer are
refused with the two names, not guessed at. So is an expert that is there under two spellings of its number.

A directory that holds its weights twice, in shards whose names begin with `consolidated` and in shards whose names
begin with `model`, is read from the consolidated ones alone, as the converter reads it. The line that describes
the source says how many `model*.safetensors` were left aside. They are files of the checkpoint all the same: no
command writes over them.

A SafeTensors header is refused if a name is in it twice, be it a tensor or one of its fields, since a JSON reader
keeps the last of the two without a word; if two tensors overlap; and if it is longer than 256 MiB, which is the
converter's limit. A shard or an artifact that ends before its header is too short; one that cannot be read is an
I/O error.

What a reader cannot take for one of the records above it leaves out, layer by layer. The line that
describes the source names the first such layer with the reason, and counts the others:

- a SafeTensors layer whose experts have another dtype or a tensor that the record has no place for (a gate
  beside packed weights, a bias, a zero point), differ in kind or shape, or are not numbered from 0 without a
  gap. It keeps its id, so the other layers have the same ones with it and without;
- a `.splug` tensor of another format, or one whose size, stride, plane offsets or `aux` (the sign mask) are
  not those of its record.

A source with no layer left is an error. Before it trusts a table of a `.splug`, the reader checks the CRC of
the header, the footer and `index_blake3` ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §9, rules 1 and 2). It does
not hash the payload.

### 8.3 On the reference checkpoint

```
# the sampled census of §2.4: 3.1 GB of reads
sparkplug-prune analyze <[CKPT]> --per-layer 64 --target w25 --threads 2 --json census.json

# the proof of §4.6 on 4 experts per layer: 0.4 GB of reads, nothing written
sparkplug-prune prove <[CKPT]> --per-layer 4 --threads 2

# masks of the checkpoint, to hand to a repack of an artifact: reads every record, 49.6 GB
sparkplug-prune repack <[CKPT]> -o masks.sppr --masks-only --census
sparkplug-prune repack model.splug -o model.sppr --masks-from masks.sppr --allow-lossy
```

The full census, without `--per-layer`, reads the `w2` tensors of all 14,848 experts: 24.8 GB. Neither
it nor a full repack has been run on the reference checkpoint. Both belong in a window with no timed run
on the machine, as ADR-012 asks of its E-M1.

A repack scans each record once. On one thread, 16 experts of the reference shape take 181 ms as BF16 and
50 ms as `MXFP4`, and 18 ms for the masks alone of the BF16 ones (from the message of commit fbe29f3).

## 9. Evidence

`cargo test -p sparkplug-prune`: 144 unit tests and five integration suites, 193 tests in all.

| Suite | Tests | What it pins |
|---|---:|---|
| `tests/conformance.rs` | 13 | The crate against the engine and the format crate, which it uses only here. Numerics bit for bit over all 65,536 FP16 and BF16 patterns; the header and footer field offsets against `sparkplug_format`; W25 and MXFP4 records against `sparkplug_core`'s decoders; INT4 tiles against the format crate's quantizer; the reference evaluator against a transcription of K06; both readers against artifacts and checkpoints the format crate writes; the artifact reader against the format crate's on damaged ones: a flipped bit in the header, the footer or the index is refused by both, and an expert tensor that a faulty converter wrote is left out; an artifact with planted dead units repacked and proved end to end. The routes that stay (§11.1) against the K05 reference, bit for bit, also at thresholds that are the share before a route to the last bit; the default thresholds, and which are `lossy`, against the engine's. |
| `tests/parity.rs` | 13 | §4 as tests: every kind, shape, granularity and policy; every mask against the masked reference; the W25 whole-block rule; epsilon masks; every class of input bit pattern through the clamped activation; the SwiGLU overflow case; non-finite weights; routed slot sums; the two records of §3.3 at the reference shape; the byte counts of §3.3 and §7, as layouts and as policy decisions; packs of an 8-layer model of every kind; the routes of calibrated thresholds over its compact records, with the bytes that they read counted by hand. |
| `tests/mask_codec.rs` | 9 | §5 as bytes: a second reader written from this document reads every live row and stored column of a pack; alignment under a mapping; determinism and relocation; damage, crafted fields and random resealed damage (below); a description that trusts no flag; the 17,592,320 B of §5.1. |
| `tests/cli.rs` | 9 | The binary: a checkpoint through every command, masks travelling between packs, exit codes, runs over less than was asked for, and the labelled projections of §6 reproducing 110.95 and 132.69 tok/s; a trace calibrated and its setting scored again, traces that are refused, and the figures of §11.3; a standard output that cannot be written is an error with exit status 1 and no panic, the file of `--json` or `-o` is there all the same, and a reader that has left is no error. |
| `tests/outputs.rs` | 5 | What may be at the place of an output: no command writes over a file that it reads, be it named by a detour, a symlink or a hard link; a pack takes the place of an earlier pack or of an empty file and of nothing else; a fixture takes the place of no shard, and its own trace (`--routes`) not that of the shard it has just written; a refusal comes before the first expert is read and leaves the directory as it was, byte for byte. |

- **Damage.** Every one of the 262,144 single-bit flips of an 8-page masks-only pack is rejected, as are
  random flips and truncations of packs with records, and 21 packs tampered with and resealed with all
  their checksums recomputed.
- **Hostile input.** Offsets, counts, live units and a record offset set near 2^64 are refused by a
  comparison, with valid checksums around them. 22,300 packs with one to three random edits of a field,
  a mask word, an index entry or a record byte are resealed, then read in full whether they verify or
  not: no reader panics, 53% of them parse, and the 12% that verify decode and evaluate every expert.
  Crafted cases hold the two source readers to the same rule: an expert count whose bytes wrap 64 bits,
  a sublayer number of 2^32 − 1 in a tensor name, two layers under one id. The unit tests of the SafeTensors
  reader add a header with a name in it twice, tensors that overlap, and a header length above the limit in a file
  that has no bytes on the disk.
- **Mutation checks.** Three deliberate bugs were planted and removed: an accumulator starting at `−0.0`,
  a pruned evaluator scattering to the wrong column, and a nibble-parity error in the MXFP4 column move.
  Each failed the suite. The third escaped one end-to-end test whose planted sets had an even number of
  units; that test now plants odd-sized sets. Of 29 bugs planted in §11, from the order of an FP32 sum to
  a wrong exit status, one got past the tests at first: a median for the 99th percentile. The replay is
  now held to that definition too. The unit tests also compare the search with all 60,000 pairs of
  thresholds on each of 12 traces. Of 50 bugs planted in the scans, the repacker, the readers and the pack
  writer when they were last changed (fbe29f3), the tests catch every one.
- **Defects found on the way.** Four by reading the readers as an adversary would: a rounding of
  `records_end` that wrapped, a layer entry with more live units than units, an expert count times a
  record stride that wrapped, a sublayer number that wrapped a layer id. One by the random damage:
  `inspect` counted an expert flagged both dense and empty twice and subtracted past zero. One more since: a
  unit of a gated expert with an Inf or NaN in a row was dropped, and the pack was flagged lossless (§4.5).
  Each fix was reverted once to watch its test fail. And one in 12f5abd: an `MXFP4` weight whose code and scale
  give Inf in FP32 did not count as non-finite, only the NaN scale did, so the check before a drop let its column
  go (§2.2). In the same commit: layers with names beyond `layers.<n>` got their ids in the order of the texts, a
  release in two layouts was read as one with twice the experts, and `verify --source` refused a pack whose
  `source_crc32c` is 0, which means that it is not known (§5.4).
- **The reference checkpoint.** §2.4 reproduces an independent tool on the same expert ids; §4.6 is the
  bit-exact proof on 116 of its experts.

Not covered: no GPU kernel reads a compact record, so nothing here is a measured speed.

## 10. Limits and what would follow

- **The gain is small on the default recipe, and that is structural.** W25 mixes each block of 64 hidden
  units; the dead units are scattered one by one; no block is entirely dead. Nothing short of a re-encode
  changes that.
- **A re-encode is where this belongs.** ADR-012's E-B2 permutes the live units of each expert first and
  quantizes again, so that dead units fill whole trailing blocks. Those blocks then have zero scales,
  `analyze` finds them as dead 64-blocks, and `repack --granularity aligned` removes them with no index
  on the hot path and with the guarantee of §4 against the new artifact. The new artifact itself is a
  different quantization and goes through the quality gates.
- **No kernel.** A compact `MXFP4` expert needs a K08 variant that takes `n_live` and, for a ragged
  record, per-group column counts from the mask. Its tolerance against the dense kernel is that of its
  reduction order (§4.5).
- **Uniform routing** is assumed inside a layer (§6.1). A route census (ADR-012 E-M3) replaces the
  assumption with traffic weights. `calibrate --pack` counts by the routes of a trace already (§11.2).
- **Sampled.** The census reads 64 of 512 experts per layer; the companion-row statement rests on 4 per
  layer.
- **Shared experts and dense MLPs** are FFNs too, stored as `INT4G32_T16`. The INT4 codec, evaluator and
  pack are complete and tested on fixtures, but neither source reader assembles those tensors into
  expert records, and their dead units have not been counted.
- **Epsilon pruning** is implemented and labelled lossy. No quality figure exists for any ε.

## 11. Fewer routes: lever L6

A record without its dead units is smaller, and the output is the same. With L6
([V2_IDEAS.md](V2_IDEAS.md) §3.2) a row reads fewer records, and the output changes: the row goes without
the experts it weighs least. The engine can do that today. Two thresholds of its router decide how many
routes stay. Many pairs of the two keep 7.0 on average, and they do not all lose the same. `calibrate`
finds the pair that loses least, by replaying the pruning on routes that were recorded.

### 11.1 The rule and the trace

K05 ([CUDA_KERNELS.md](CUDA_KERNELS.md)) chooses ten experts for a row. By falling weight, and of equal
weights the lower expert first, number `i` (from 0) of them stays if

```
i < min_k   or   weight of those before it ÷ weight of all ten < cum_mass
```

The weights that stay are rescaled to the old sum. The defaults are `--router-min-k 6` and
`--router-cum-mass 0.90`, and less of either is `lossy`. Block 27 is not pruned, and neither is the
drafter. `routes.rs` computes this in FP32 and in K05's order; a test holds it against the engine's CPU
reference bit for bit.

A trace has a line of JSON for every window and block, with a list for each row of the window:

```
{"block": 3, "experts": [[17, 3, …], …], "weights": [[0.93, 0.41, …], …]}
```

- **All routes that the router chose, before it pruned any.** The weights are σ of its logits. Only their
  ratios count, so the weights that K05 hands on where it does not prune are as good.
- **Block 27 belongs in it, the drafter's block does not**: so do `router_routes_total` and
  `router_rows_total` of `/metrics` count, whose ratio is the mean active k.
- Other members are skipped. [V2_SPEC_TREE.md](V2_SPEC_TREE.md) §7.8 reads the experts that are left
  after pruning, as `chain`; one log can have both.

**sparkplug writes no such log yet.** The routes are on the device, and E-M3 of
[ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md) needs a log of them too. Until there is one,
there are only synthetic traces (`fixture --routes`). They resemble no model, so this document
recommends no setting.

### 11.2 The search

What a row loses is the divergence of its route weights after pruning from those before, in nats:
`KL(kept ‖ all) = −ln(share of the weight that stays)`. A setting has the mean over all rows.

- `--target-k K` asks for the thresholds that come down to a mean active k of `K` with the least KL. It is
  7 if no goal is given. `--max-kl NATS` caps the KL. Alone, it asks for the fewest routes within the cap.
  With both, the cap holds, and exit status 2 says that it kept the target out of reach.
- Every pair is considered: `min_k` from 1 to all routes, `cum_mass` with four decimals. A higher
  `cum_mass` keeps no fewer routes and diverges no more, so a bisection finds the best for each `min_k`.
  The output lists them.
- The setting is shown beside the default on the same trace: mean active k, KL and its 99th percentile,
  the weight dropped, and the distinct experts that a window reads. With `--pack` also their bytes, dense
  and as the pack stores them: those of the experts that the rows asked for, where §6.3 has to assume
  uniform routing.

### 11.3 What it is worth

`[ESTIMATE]`, c1, K = 2, by the occupancy model of §6.3 (`project --mean-active 7`): 621.0 → 525.7
routed-expert records, −168.7 MB per step, 4.2% of it.

| Bandwidth | Step | tok/s |
|---|---|---|
| 273 GB/s (peak) | 16.149 → 15.531 ms | 132.69 → 137.97 (+3.98%) |
| 233 GB/s (measured) | 18.696 → 17.972 ms | 114.61 → 119.23 (+4.03%) |
| 225 GB/s (planning) | 19.314 → 18.564 ms | 110.95 → 115.43 (+4.04%) |

For a trace of 28 blocks with ten routes a row, `calibrate` prints these tables for the mean active k that
the default and the setting have on it.

### 11.4 How far it goes

- **The KL is that of route weights, not of tokens.** It says which setting to try first. Whether that one
  may be used is for ADR-012's gates on class L, the levers that change tokens: G-Q4, G-Q5, G-A2 and G-Q2.
- **The routes are the recorded ones.** An engine that prunes more computes other activations, and its
  later routers see those. What a setting really keeps, `/metrics` says.
- **A setting fits its trace.** Calibrate on some texts and score on others with `--setting`.
- **Look at the default first.** On a trace of the reference model it has to keep about 8.46 routes
  `[STUDY §3.6]`. If it does not, the trace is not what the engine prunes.

```
sparkplug-prune calibrate routes.jsonl --pack model.sppr --json l6.json
sparkplug-prune calibrate others.jsonl --setting 4:0.8123
```

## 12. Units that are zero for one input: `up_proj` in bit planes

Besides the dead units of §2, most units are zero for the input at hand: `relu²` makes 87.7% of an
expert's activations zero in a decode step of one row. Their `up_proj` rows are read to find that out.
The bit-plane layout of spark.cu v10 (MIT, `src/kernels_bitplane_w1_v10.cuh`) aims at these bytes: it
reads the high bits of a row's codes, bounds what the low bits can add, and leaves them out where the sum
cannot become positive. With the factor c = 1 on that bound the result is proven; with c < 1 it is a
guess. I measured how far the proven form goes on the `MXFP4` experts. **It does not pay, and I wrote no
kernel.**

**How.** `[MEASURED-CPU]`: activations and routes recorded from the running engine, eight texts (code and
prose), prefill and decode, 48,292 expert visits of one row (198 million units) in all 28 routed blocks,
against the weights of the 4-bit artifact. Zero means that the FP16 activation is zero, which it is up to
a sum of 3.45e-4. In all 3.8 million values that I compared, the recomputed activations agree with the
device's on which units are zero, and none that the bound called zero was non-zero. The same holds for the
sharper bounds below on 2.75 million units.

One row of a decode step; the share of `up_proj` counts codes and scales, 408 bytes a row:

| High plane | Units proven zero | `up_proj` not read, 32-byte sectors | 128-byte lines |
|---|---:|---:|---:|
| sign and two bits | 1.22% | 0.29% | 0.04% |
| sign and one bit (spark.cu's split) | 1.12% | 0.53% | 0.37% |
| sign | 1.06% | 0.75% | 0.53% |

- **What is proven is already known.** 1.64% of the units visited are dead units of §2. Beside them the
  planes prove 0.001% or less. A list of the dead units leaves out 1.55% of `up_proj` and needs no plane.
- **More rows do not change it.** For steps of 2, 3, 4 and 8 rows the best split saves 0.73% to 0.86%. That
  it can be more than at one row is the mix of blocks: rows share fewer experts in the first blocks, where
  the dead units are.
- **A sharper bound does not help.** With c = 1 the interval is the tightest bound that the high plane
  allows. Norms or sums of the low plane, stored by row or by block of 32 columns, prove at most 1.33% of
  the units, and none saves more than the plain interval once its own bytes count.
- **No order of reading helps enough.** In a sample of 672 visits, a reader that knew beforehand the best
  pieces of the planes, four bytes each, would still have to read 91.8% of `up_proj` to prove every zero,
  with the dead units left out.
- **The reason is the slack.** To leave 12% of `up_proj` unread, c would have to fall to 0.19 (sign and
  two bits), 0.10 (sign and one bit) or 0.06 (sign), where nothing is proven any more.
- **c = 0.45 is no way out here.** With the sign and two bits it drops 5.9% of the units, none of them
  wrongly in 198 million, and saves 1.4% of `up_proj`. With the sign and one bit it drops 813 units of
  the 198 million. I applied the rule to these weights and inputs; I did not run spark.cu.

**Rounding.** The kernel sums in FP32. Its error and that of the bound together are at most 8.3e-6 of the
sum of the largest possible terms, so c = 1.00005 covers both. That margin is not what makes the bound
fail.

**What it would be worth** `[ESTIMATE]`, c1, K = 2, at 206 GB/s and a step of 18.7 ms: 0.86% of the 864
MB of `up_proj` is 0.04 ms, 0.2% of the step, before the cost of a second pass over the rows. The dead
units' rows are 0.08 ms, 0.4%.

# MUSE-W7: Muse-Glimmer-1.5-30B from Meta's INT4 release, with Meta's DFlash-2 drafter

**Status:** 2026-12-22. `sparkplug convert` takes the INT4 release of Muse-Glimmer and keeps every code of it. The dense
program runs from that artifact, and with Meta's drafter in it a step proposes up to 7 tokens for the next step. On the
reference backend both are held bit for bit to scalar references, and those to the code the models were released with
(§7). §3 and §5 say what a device has to do.

**What this does not show.** No kernel of this document has run on a GPU, and none is written. No released weight was
read: names, types, shapes and the formula come from the public headers and JSON files of the releases, and all tests
run on small checkpoints with random weights. So nothing here says how well the model answers, or how many of the
drafts are kept.

Tags: `[MEASURED-CPU]` is the CPU of a GB10; `[MEASURED: file]` is a measurement of the GB10 that the file describes;
`[ROOFLINE]` is bytes ÷ 233 GB/s with no launch term; `[ESTIMATE: how]`; `[TEST]` is asserted by a test of this repository;
`[HF]` is read from a public file of a release. Byte counts without a tag are sums over shapes, and the tests of §7 assert the
totals. Paths that begin with `core/` or `models/` are in `crates/sparkplug-core` and `crates/sparkplug-models`.

## 1. The releases, and what an artifact takes from them

| `meta-models/…` `[HF]` | Tensors | Bytes | Taken |
|---|---:|---:|---|
| `Muse-Glimmer-1.5-30B-INT4`, shards 1 to 3: the language model | 1,463 | 14,364,686,336 | all |
| … shard 4: the vision tower | 1,309 | 1,655,198,720 | left out by name |
| `Muse-Glimmer-1.5-30B-INT4-assistant`: the drafter | 153 | 1,750,399,488 | all, with `--drafter` |
| `Muse-Glimmer-1.5-30B`: the model in BF16 | | | nothing: refused |

The model was trained with these 4-bit weights. The release says of them: "Read the packed codes with the gs=256 scales
and offsets directly; this reproduces the trained weights exactly." It also says what sparkplug's `int4` recipe would do:
"Re-quantizing at a smaller group size from dequantized weights … re-rounds the trained grid and costs about +3.1% to
+3.7% perplexity" (`qat_quantization_spec.json`). So:

- **The recipe `packed-int4` (id 6) is the release.** The converter moves codes, scales and offsets into another order
  (§2) and changes none. Every other tensor keeps its values too, the weights of the norms included (§3.7), so the converter
  counts all tensors of the artifact as lossless `[TEST]`. It is the default for this checkpoint.
- **The recipe `int4` is retired for Muse.** Converting the BF16 checkpoint is refused, with the name of the release to
  use instead. An `int4` artifact that exists still opens.
- `convert --verify` reads the finished artifact, puts every code, scale and offset back where the release has it, and
  compares. Of a drafter whose checkpoint it is not given it checks what a file can be checked for by itself.

| The artifact | Tensors | Bytes |
|---|---:|---:|
| Model `[TEST]` | 368 | 14,369,536,000 |
| … of which a step reads `[TEST]` | 366 | 13,671,257,600 |
| Drafter `[TEST]` | 50 | 1,750,402,048 |

A step of the `int4` artifact read 15,328,042,496 B. The release's format is 10.8% smaller, because a scale and an offset
serve 256 columns and not 32: 58.7 ms instead of 65.8, **17.0 steps per second instead of 15.2** `[ROOFLINE]`.

## 2. The format `PACKED_INT4G256`

### 2.1 What the release has

A quantized module `m` with `n` rows and `k` columns is three tensors in the place of `m.weight` `[HF]`:

```
m.weight_packed   U8   [n, k/2]      two codes to a byte, the even column in the low half
m.weight_scale    F16  [n, k/256]
m.weight_offset   F16  [n, k/256]    not a whole number in general

weight = bf16((code + offset) · scale)         sum and product in FP32, each rounded; then to BF16, ties to even
```

The last line is `dequant` of `packed_quant_config.json`, which the converter compares letter by letter: codes that make
their weights by another formula would convert to an artifact that is whole in every checksum and another model.

A **run** is 256 columns of one row. It holds at most 16 different weights.

### 2.2 A matrix: tiles of 16 rows

`TensorFormat` 24, `tile_rows` 16, `group` 256. With `runs = k / 256`, a tile is

```
[codes  runs · 2,048 B | scales  FP16 [runs, 16] | offsets  FP16 [runs, 16] | zeros to a multiple of 128 B]
stride_bytes = ⌈runs · 2,112 / 128⌉ · 128            sub_offsets = [0, runs · 2,048, runs · 2,080, 0]
```

The codes are in the lane order of `INT4G32_T16`: 128 bytes hold 16 rows by 16 columns, and lane `l` of a warp finds in
word `l` the eight codes of its `m16n8k16` A fragment. With `g = l / 4` and `t = l mod 4`:

| Nibble of the word | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Row of the tile | g | g | g + 8 | g + 8 | g | g | g + 8 | g + 8 |
| Column of the 16 | 2t | 2t + 1 | 2t | 2t + 1 | 8 + 2t | 9 + 2t | 8 + 2t | 9 + 2t |
| Register of the fragment | a0 low | a0 high | a1 low | a1 high | a2 low | a2 high | a3 low | a3 high |

A line of scales has those of four runs, `[4, 16]`. **The offsets need not begin on a line:** 26 runs make 6½ lines of
scales. The 16 offsets of run `r` stand in the line that begins at `(runs · 2,080 + 32 r) / 128 · 128`.

### 2.3 A table: rows of their own

The embeddings are looked up by the row, so `tile_rows` is 1 and a row is

```
[codes  k/2 B, in the release's order | scales  FP16 [runs] | offsets  FP16 [runs] | factor  FP32 | zeros to 128 B]
stride_bytes = ⌈(k/2 + 4 runs + 4) / 128⌉ · 128      sub_offsets = [0, k/2, k/2 + 2 runs, k/2 + 4 runs]
```

For `k` = 6,656 that is 3,456 B, 27 lines, and the last line has all scales, all offsets and the factor. The factor is
`1 / √(mean(w²) + 10⁻⁵)` of the row, computed in FP64 and rounded once: Muse divides an embedding by its RMS when it looks
it up. The drafter takes the same rows without the factor.

### 2.4 Golden vectors

The release's own expression, run by PyTorch on these bits `[MEASURED-CPU]` and asserted in `core/src/layouts/packed_int4.rs`:

| Offset | Scale | BF16 weights of the codes 0 to 15 |
|---|---|---|
| `c78d` | `1a3f` | `bcbd bca4 bc8b bc63 bc31 bbff bb9b badc 3ab4 3b91 3bf5 3c2c 3c5e 3c88 3ca1 3cba` |
| `c5c1` | `1097` | `bb53 bb2f bb0a baca ba81 b9dd 3911 3a37 3aa5 3aee 3b1c 3b41 3b65 3b85 3b97 3baa` |
| `3555` | `0123` | `36c2 37c2 382a 3872 389e 38c2 38e6 3905 3918 392a 393c 394e 3960 3972 3982 398b` |
| `ca6b` | `2e11` | `bf9c bf90 bf83 bf6f bf56 bf3e bf26 bf0e beeb beba be8a be32 bda2 3c7f 3de2 3e52` |

The third scale is an FP16 subnormal. The fixtures have many of them on purpose, so a kernel that flushes them fails its
tests. PTX `cvt` keeps them unless it is told `.ftz`. No weight is subnormal in BF16: the smallest that the format can say
is 2⁻⁴⁸.

### 2.5 What is refused

A tensor that is missing, has another type or shape, or holds a scale, an offset or a BF16 value that is not finite: by
its name, before anything is published `[TEST]`. So are another formula, another order of nibbles, another group size,
and any tensor of the checkpoint that the converter does not know. A scale that is not positive is not refused: the
formula has a meaning for it. `--verify` names a tensor that a finished artifact lacks, the drafter's included, and needs no
checkpoint for that `[TEST]`.

## 3. Kernels for the codes

`launch` takes these matrices in the calls that exist, with `w.format = 24`: K03 `linear_decode`, K04 `linear_prefill`,
K13 `head_screen` with `SPK_HEAD_FULL`. A backend says that it can with `supports_v3(LinearPacked)` and
`supports_v3(HeadPacked)`; the program asks before its first launch. K01 has a call of its own (§3.6), and so has K02 for the
norms of the layers (§3.7). The structs are in `core/src/backend_v3/muse.rs`, the reference kernels in
`core/src/reference/{common.rs, v3/packed.rs}`.

### 3.1 What a kernel has to give

```
y[n] = Σ_c  bf16((code[n][c] + offset) · scale) · x[c]
```

A product of two BF16 values is exact in FP32, so the only freedom is the order of the additions. **K03's general bound
does not protect this format:**

| How far from the reference, `‖y − ref‖ / ‖ref‖` before the store `[MEASURED-CPU: random weights]` | |
|---|---|
| Two correct kernels that add in different orders, `K` from 4,096 to 33,280 | 0.7 to 2.6 · 10⁻⁶ |
| A kernel that skips the rounding to BF16 and folds the offset, `scale · (Σ code·x + offset · Σ x)` | 1.7 to 4.8 · 10⁻³ |
| K03's bound (CUDA_KERNELS §6.1) | 2 · 10⁻³ |

The folded form is what the integer path of `INT4G32_T16` computes. Here it is another model: the rounding moves 99% of
the weights, by up to 0.4%, and the test of K03 would let it pass. **So the bound for this format is `rel ≤ 1e-5` before
the store, for K03, K04 and K13.** The stored BF16 values are then equal but for a few in a thousand, which lie one apart.
K01 is bit-exact.

The other rules are K03's: a row's bits must not depend on how many rows there are or where it stands among them; whole
lines only; at most 64 registers a thread, so that an SM holds 1,024 threads; no allocation, so that a graph can record it.

### 3.2 The decode

FP16 will not do: a weight of 8 significant bits fits, its exponent may not. The BF16 tensor core takes weights and
activations as they are, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, as K04 does.

A lane has two rows of the tile, `g` and `g + 8`. **Once per run** it makes their 16 weights each, by the formula, and
keeps the low bytes apart from the high bytes: 8 registers a row. **Once per line** it looks up its eight codes in them.

```c++
/* prmt(a, b, c): PTX `prmt.b32`, written as inline assembly: `__byte_perm` does not document the selector's top bit.
 * pick(a, b, m): `lop3.b32` with the table 0xD8, which is `m ? b : a`, bit by bit. */
struct Planes { uint32_t lo[4], hi[4]; };

void planes(Planes& p, float offset, float scale) {                   /* 48 operations for a row */
  auto w = [&](int code) { return __fmul_rn(__fadd_rn((float)code, offset), scale); };   /* no fused operation */
  for (int j = 0; j < 4; j++) {
    const uint32_t a = bf16x2(w(4*j + 1), w(4*j)), b = bf16x2(w(4*j + 3), w(4*j + 2));   /* `cvt.rn.bf16x2.f32 d, high, low` */
    p.lo[j] = prmt(a, b, 0x6420);
    p.hi[j] = prmt(a, b, 0x7531);
  }
}

void row(uint32_t& left, uint32_t& right, const Planes& p, uint32_t s, uint32_t m) {
  const uint32_t l = pick(prmt(p.lo[0], p.lo[1], s), prmt(p.lo[2], p.lo[3], s), m);
  const uint32_t h = pick(prmt(p.hi[0], p.hi[1], s), prmt(p.hi[2], p.hi[3], s), m);
  left  = prmt(l, h, 0x5140);
  right = prmt(l, h, 0x7362);
}

void fragment(uint32_t a[4], uint32_t w, const Planes& g, const Planes& g8) {            /* 22 operations for a line */
  const uint32_t sel = w & 0x77777777u, up = w << 4;
  row(a[0], a[2], g,  prmt(sel, 0u, 0x4420), prmt(up, w, 0xEAC8));    /* the mask: ff where a code is 8 or more */
  row(a[1], a[3], g8, prmt(sel, 0u, 0x4431), prmt(up, w, 0xFBD9));
}
```

**Vector.** Lane 5 (rows 1 and 9, columns 2, 3, 10, 11), word `87654321`, the first offset and scale of §2.4 for row 1 and
the second for row 9: `a = { bc8bbca4, ba81baca, bb9bbbff, 3aa53a37 }`. The test
`the_decode_of_the_kernel_specification_is_the_formula` runs this sequence, with `prmt` as the PTX manual defines it, over
every code in every place, and compares it with the formula `[TEST]`.

**What a line costs** `[MEASURED-COMPILE: nvcc 13.0, sm_121a]`: 57 instructions. A prototype of a window kernel around this decode
has 48 in its loop over the lines, of which 22 are the fragment and the rest are two loads, one tensor-core operation for up
to 8 rows, and the loop. Where a run begins, every 16 lines, 133 more make the tables, and 6 more in every 8 lines ask L2 for the
lines ahead. In blocks of 32 warps, which leave a thread 64 registers, nothing is spilled. At 233 GB/s the device has some 260
issue slots per line (48 SMs, 4 schedulers, 2.5 GHz), and the tensor core would be 6% busy at the 61 T MAC/s it gives
`[MEASURED: M1_NOTES §7]`. K06, which is bound by instructions, needs 141 per line `[MEASURED: M1_NOTES §5.2]`. So this format
should stream at the speed of the memory, **and a pass of 8 rows should cost what a pass of one costs** (G-MG4). The
prototype was compiled for these counts. It has never run, and is not in this repository.

### 3.3 K03, windows of 1 to 8 rows

`k03_batch.cu` on `main` has the frame: a block owns tiles and column ranges, stages the activations of its own columns,
leaves `[range][row][n]` partial sums, and `k_linear_parts` adds the ranges in order and applies the epilogue. What
`k_linear_fp16_batch` would need as a third format:

- the activations as they are, in BF16, and no table and no `Σx` in shared memory;
- the tables of §3.2 in registers, made anew where a run begins and where a range begins inside one. They outlive the change from
  one window of columns to the next;
- 64 words of scratch per warp: the line of scales and the line of offsets it is in. With 26, 78 or 130 runs, so in every
  matrix but `attn.o_proj`, the offsets begin in the middle of a line, so the two lines change at different runs;
- one chain of additions over a whole range: a run's scale is in the weights already.

The window kernel (`k_linear_decode`) does not carry over: it stages all `K` activations of all rows in every block. At 8
rows that is 106,496 B for `K` = 6,656 and 319,488 B for `K` = 19,968, over the 98,304 B a block may take.

A plan that fits, as a starting point `[ESTIMATE: plan_units of k03_batch.cu for 48 blocks of at most 32 warps; not tuned]`. **At 64
registers a thread the device holds 1,536 warps, 32 on each SM,** and not the 2,304 that K03 has for one row of `INT4G32_T16`. One
block takes the whole SM: 1,024 threads are also the most that a block can have. The ranges are `u4_ksplit` with 1,536 in the
place of 2,304, that is the largest of 12, 8, 6, 4, 3 and 2 with which every range of every tile has a warp of its own, or else 1.
They are a function of the matrix alone, and cut as `k03_batch.cu` cuts them, in groups of 32 columns,
`[r · G / ranges, (r + 1) · G / ranges)`. A block whose columns do not fit its shared memory at once takes them in two windows.

| Matrix | N | K | Tiles | Ranges | Grid | Warps a block | Rounds, windows | Shared memory at 8 rows | Bytes | `[ROOFLINE]` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `attn.qkv`, tiles 0 to 287 | 4,608 | 6,656 | 288 | 4 | (24, 2) | 24 | 1, 1 | 59,392 | 15,814,656 | 67.9 µs |
| … its gate, tiles 288 to 543 | 4,096 | 6,656 | 256 | 6 | (16, 3) | 32 | 1, 1 | 44,032 | 14,057,472 | 60.3 µs |
| `attn.o_proj` | 6,656 | 4,096 | 416 | 3 | (16, 3) | 26 | 1, 1 | 28,672 | 14,057,472 | 60.3 µs |
| `mlp.w1`, `mlp.w3`, each | 19,968 | 6,656 | 1,248 | 1 | (48, 1) | 26 | 1, 2 | 59,904 | 68,530,176 | 294.1 µs |
| `mlp.w2` | 6,656 | 19,968 | 416 | 3 | (16, 3) | 26 | 1, 2 | 59,904 | 68,530,176 | 294.1 µs |
| the head (K13) | 202,048 | 6,656 | 12,628 | 1 | (47, 1) | 30 | 9, 2 | 60,928 | 693,428,736 | 2,976 µs |

- **These are 1,152 to 1,536 warps, and it takes some 1,500 to 2,300 to reach 233 GB/s** (M1_NOTES §5.2). So a warp has to ask L2
  for its lines ahead, as `k_linear_u4_batch` does with 1,152.
- **With one range there is nothing to add up.** The warp applies the epilogue itself, and the launch needs neither scratch nor
  `k_linear_parts`. For the head it has to be so: its sums are 6.5 MB at 8 rows, and `SPK_LINEAR_PARTS_BYTES` is 4.7 MB.

A layer reads 249,520,128 B in six launches, and a step 312 of them and the head.

### 3.4 K04, the rows of a prompt

A `GemmTile` for this format hands `k_linear_gemm` its two A fragments per 32 columns from §3.2, and `sl = sh = 1`. A token
of a prompt is 25,163,726,848 multiply-adds in the 52 layers: 0.72 ms at the 35 T MAC/s that K04 reaches, 0.41 at the
tensor core's 61 `[ESTIMATE: from M1_NOTES §7]`.

The blocks of 2,048 rows were chosen for activations that stay in the 24 MiB of L2, at `K` = 3,072. Here that is 1,024
rows for `K` = 6,656 (13.6 MB) and 512 for `mlp.w2` (20.4 MB).

### 3.5 K13, the head and the softcap

`logits = 20 · tanh(z · 0.19612 / 20)`, in FP32 and in this order: `cap * tanhf(z * multiplier / cap)`. A `z` that is not finite
stays what it is, and K13 has set `CTL_NUMERIC_FAULT` by then. The program launches K13 and then `softcap` (`SpkHeadV3Args`
with `head.dev = 0`) in place. Built into K13, after the check, it saves a pass over 1.6 MB a row. Bound: `rel ≤ 1e-6` for
the same `z`.

The drafter's use of the head has no softcap and no control block (`ctl = 0`).

### 3.6 K01 `embed_packed`

`SpkEmbedPackedArgs`, 136 B: `table` (§2.3), `ctl`, `ids`, `streams`, then `rows, branches, normed, fill_from, fill, reserved`.

```
id   = r < fill_from or fill_from = 0 ?  ids[r] (ctl->window_ids[r] when ids is NULL)  :  fill
w[c] = bf16((code[c] + offset[c / 256]) · scale[c / 256])
out  = normed ?  bf16(w · factor), the product rounded to FP32 first  :  w              into streams[r][b] for every branch b
```

| Use | `rows` | `branches` | `normed` | `ids` | `fill_from`, `fill` |
|---|---|---|---|---|---|
| Model, a step | 1 + K | 3 | 1 | NULL | 0, – |
| Model, a pass | its tokens | 3 | 1 | the id buffer | 0, – |
| Drafter, a block | 1 + n | 1 | 0 | NULL | 1, 201818 |

27 lines a row, and nothing but the last one has to be shared between lanes. **Bit-exact.** An id outside of the table is
an error of the caller; the reference refuses it.

### 3.7 The other five operations of the model

The first is K02 with the weights that the release has. The other four are ADR-014's (§5.1), and Muse needs them with any
weights. These are their numbers and their order of operations. All sums are FP32, all rows are BF16 between launches.

| Operation | Computes | Arguments for the release |
|---|---|---|
| K02 `centered_norm` | `f = 1 + w`, rounded to FP32 and no further; then K02 as it is, with `f` for its weight: `x · (1 / √(Σx² / 6,656 + ε)) · f` | `SpkResidNormArgs` as in the C ABI, `weight_a` = `w` in BF16; `ops` = `PLAIN`, `READ_A`, or `READ_A \| WRITE` |
| K15 `qk_norm` | `s = (1 / √(Σx² / 128 + ε)) · scale`, then `x · s`, per head, in place | `SpkQkvArgs`, `ops = NORM`: 32 q heads with scale 3.87, 2 k heads with scale 1, ε = 10⁻⁵, `stride` 4,608 |
| K16 `attend_window` | `z_p = (q · k_p) · (1 / √128)` for `p` from `max(0, P − 2,047)` to `P`; `e_p = exp(z_p − max z)`; `Σ (e_p / Σe) · v_p`, `p` ascending | `SpkAttendV3Args`, `window` 2,048, in the 39 layers with `l mod 4 ≠ 3`; the other 13 are K16 itself |
| K03 `linear_gate` | `y = add · (1 / (1 + exp(−W·x)))`, with `W·x` in FP32 | `SpkLinearV3Args`, epilogue 4: `w` = tiles 288 to 543 of `attn.qkv`, `x` = its input, `y = add` = the attention's output |
| K13 `softcap` | §3.5 | 0.19612, 20 |

Bounds: `rel ≤ 1e-5` before the store for the first three, as K02 and K16; `linear_gate` as §3.1.

**`centered_norm` is K02 and one addition:** in `resid_store` of `k02_resid_norm.cu`, `__fadd_rn(1.0f, bf16_half(weight[n], i))`
in the place of the weight. In the C ABI a bit of `ops` can ask for it: 128 is the first that is free, after `SPK_RN_TAP`. The
four norms of a layer need it: the release has their weights around zero, and its code adds the one in FP32. For K02 as it is,
the artifact would hold `bf16(1 + w)`, which is up to 2⁻⁸ off. In the released code, run in FP32 with random weights (12 layers
of 1,024), that alone moves the scores by 8.6 to 10.3% of their spread, a KL divergence of 0.03 to 0.04 `[MEASURED-CPU]`. The
final norm, the drafter's norms and a write without a norm are K02 as it is.

K15 rotates with `θ = position · inv_freq[i]` in FP32 and the sine and cosine of that FP32 value, correctly rounded; `ROPE_INV_FREQ`
has a second row of zeros, which the 13 layers without positions take. The two norms after a sublayer have ε = 10⁻⁸ and all
others 10⁻⁵, and K03 runs with `SWIGLU_BF16` in `mlp.w3`.

### 3.8 A step, launch by launch

For `M` rows; `x`, `xn`, `qkv`, `attn`, `gate`, `mlp_h`, `post` are scratch rows, `streams` is K02's wide residual, of which Muse uses
stream 0:

| | Launch | Reads → writes |
|---:|---|---|
| 1 | K01 `embed_packed` | ids → `streams` |
| 2 | K02 `centered_norm`, stream | adds `post` of the layer before; `rms(h) · (1 + attn_norm[0])` → `xn` |
| | K19 `copy_rows`, when that layer is a tap (§4) | `streams` → the drafter's taps |
| 3 | K03 | `xn` · `attn.qkv[0:288]` → `qkv` |
| 4 | K15 `qk_norm` | `qkv` in place |
| 5 | K15 | rotates q and k; K, V → arena |
| 6 | K16 `attend_window`, or K16 | `qkv`, arena → `attn` |
| 7 | K03 `linear_gate` | `xn` · `attn.qkv[288:544]`, `attn` → `attn` |
| 8 | K03 | `attn` · `attn.o_proj` → `x` |
| 9 | K02 `centered_norm`, plain, ε 10⁻⁸ | `rms(x) · (1 + attn_norm[1])` → `post` |
| 10 | K02 `centered_norm`, stream | adds `post`; `rms(h) · (1 + ffn_norm[0])` → `xn` |
| 11 | K03 | `xn` · `mlp.w1` → `gate` |
| 12 | K03 `SWIGLU` | `xn` · `mlp.w3`, `gate` → `mlp_h` |
| 13 | K03 | `mlp_h` · `mlp.w2` → `x` |
| 14 | K02 `centered_norm`, plain, ε 10⁻⁸ | `rms(x) · (1 + ffn_norm[1])` → `post` |
| | after 52 layers of 2 to 14: K02 stream (adds `post`), K02 stream (`final_norm` → `fin`), K13, `softcap`, K14 | |

682 launches, and 208 of `k_linear_parts` for the four matrices of a layer that have ranges. With 2.5 µs for each (CUDA_KERNELS
§1.3) a step takes 60.9 ms, **16.4 steps per second** `[ESTIMATE: bytes ÷ 233 GB/s + 2.5 µs × launches]`. No kernel gets all of
the 233: K03 reads its largest matrix so far, 32.7 MB, at 202 GB/s (CUDA_KERNELS, K03). At that rate a step takes 69.9 ms, 14.3
steps per second. The K and V that the attention reads come on top: 82 MB in the sliding layers once the window is full, and
13,312 B per token of context in the others: 0.8% of the matrices' bytes at 2,048 tokens, 13% at 131,072.

## 4. The drafter

### 4.1 What it computes

DFlash-2 is a transformer of 5 layers that fills in a block of tokens at once, a mask in the place of each token to come. It
sees the text through what the model made of it: the outputs of the model's layers 1, 13, 25, 37 and 49, its **taps**. It
has no embeddings, no head and no frequencies of its own; they are the model's. Widths as the model's, but 8 KV heads.
`rms(x)` has ε = 10⁻⁵ throughout.

```
For every token that the model reads:
  c = rms(W_tap · [tap₁ ‖ tap₁₃ ‖ tap₂₅ ‖ tap₃₇ ‖ tap₄₉]) · w_c                      the row of the context
  in every layer:  K, V of the token's position = rotate(rms(W_k c) · w_k), W_v c

For a block at the position P after them, rows 0 … n:
  h[0] = embed[last token];  h[r] = embed[201818]                                     not divided by their RMS
  in every layer, twice: once around f = attention, once around f = SwiGLU
    x = rms(h) · w                      κ = W_κ · x                                   a row's own kernels, 2 × [2 taps, 416 groups]
    x = conv(x, κ[0], B[0])             y = f(x)             h = h + conv(y, κ[1], B[1])
  z[r − 1] = W_head · (rms(h[r]) · w_h)      for r = 1 … n, no softcap
  draft r = the best token by z[r − 1] and the selector, given draft r − 1

conv(x, κ, B)[r][i] = Σ_t (B[t][i] + κ[r][t][i / 16]) · x[r − t][i]                    t = 0, 1; nothing before row 0
attention: q, k, v from the convolved x, q and k normalised with a weight and rotated; a row sees every row of the block and
           the context less than 2,048 positions before its own
selector:  z[c] + Σ_i before[last][i] · (W_s · out)[i] · after[c][i]                   over the 16 largest z; rank 256
```

A token's K and V are made from the context `c` once the model has read it. While it is a row of a block, the block's own `x`
stand in its place.

### 4.2 In the artifact

Section MTP, 50 tensors; layer `52 + j` is the drafter's layer `j`. The parameters have an object `drafter`, which a runtime
reads whole or refuses.

| Tensor | Role | Format | Shape |
|---|---|---|---|
| `dflash.tap_proj` | `0xC0` | packed INT4 | [6,656, 33,280] |
| `dflash.norms` | `0xC1` | BF16 | [2, 6,656]: `w_c`, `w_h` |
| `dflash.{j}.attn.qkv` | `0xC2` | packed INT4 | [6,144, 6,656]: 4,096 rows of q, 1,024 of k, 1,024 of v |
| `dflash.{j}.attn.qk_norm` | `0xC3` | FP32 | [2, 128] |
| `dflash.{j}.attn.o_proj` | `0xC4` | packed INT4 | [6,656, 4,096] |
| `dflash.{j}.norms` | `0xC5` | BF16 | [2, 6,656]: attention, MLP |
| `dflash.{j}.mlp.{w1, w3, w2}` | `0xC6` to `0xC8` | packed INT4 | as the model's |
| `dflash.{j}.conv.base` | `0xC9` | BF16 | [2, 2, 2, 6,656]: attention, MLP; before, after; tap |
| `dflash.{j}.conv.kernels` | `0xCA` | BF16 | [3,328, 6,656]: `W_κ`, the attention's 1,664 rows, then the MLP's |
| `dflash.select.hidden` | `0xCB` | BF16 | [256, 6,656] |
| `dflash.select.{before, after}` | `0xCC`, `0xCD` | BF16 | [202,048, 256] |

**Its K and V stand behind the model's in the rows of the slot's arena.** A row is 73,728 B: 52 layers of 1,024 B, then 5 of
4,096. K15 and K16 find a layer by counting layers of its own size, so the model's launches say `layers = 72` and the
drafter's `layers = 18`, `layer = 13 + j`. A slot that is copied, resumed or rolled back has both.

The rows of a position follow from the tokens up to it. With NemoChonk's MTP drafter they need the token after it too, so the
engine starts a request with drafts one token before the place where its prompt parts from another text. For Muse that is one
row read again, and changes nothing in the text. Over a ring, where a prefix starts at a copy (§6.2), it is 64 rows if the two
texts part right at one.

### 4.3 In a step

The host writes nothing between the model's part and the drafter's, so a graph can hold all of it:

1. **The model** reads the last token and `K` drafts as rows at `position … position + K`; `copy_rows` takes the taps.
2. **`track`:** `W_tap`, K02, then per layer K03 on the K and V rows alone (tiles 256 to 383 of `attn.qkv`) and K15. 12 launches.
   It writes the K and V of all `1 + K` rows. Those of refused drafts stand after the text, and the next step writes over
   them.
3. **K14** samples a token for each row, keeps a draft if it is that token, moves `ctl->position` and puts the last token into
   `ctl->window_ids[0]`.
4. **`draft`:** 80 launches, `from_ctl = 1`: the block stands at the new position. `select_drafts` writes
   `ctl->window_ids[1 … K]`, which are the next step's rows.

A draft is kept only if it is the token sampled for its row, at every temperature. **So the text is the same with the drafter
and without, whatever it says** `[TEST]`. A pass of a prompt does 1 and 2. The engine leaves the prompt's last token to a step,
which does all four with `K` = 0.

### 4.4 Where this differs from the released code

- **Blocks of 8 rows at most, 7 drafts; the drafter was trained on 16.** A step has room for 8 (`SpkStepCtl::window_ids`, K14).
  The released code uses shorter blocks too, at the end of a text. What this costs in acceptance is to be measured (§4.6).
- **Drafts are greedy.** At a temperature the released code draws its drafts and accepts by comparing probabilities. Both ways
  leave the model's distribution as it is; sparkplug's needs no probabilities of the drafter, and keeps fewer drafts.
- **Rounding.** FP32 inside of a launch and BF16 between launches, where the released code in BF16 rounds after each operation.
- The last windows of a text are one draft shorter.

### 4.5 What it costs

| A pass of the drafter reads | Bytes |
|---|---:|
| `draft`: packed matrices | 1,203,671,040 |
| … the head | 693,428,736 |
| … `W_κ` and the base kernels, BF16 | 222,044,160 |
| … norms and the selector's projection | 3,559,424 |
| `track`: `W_tap`, and 5 times the rows of K and V | 149,379,072 |
| **Together** `[TEST]` | **2,272,082,432** |

That is 16.6% of a step's bytes, 9.8 ms `[ROOFLINE]`. **The drafter pays from 0.17 accepted drafts per step on**, and the number
of drafts hardly matters for its cost: the matrices are read once for the block. With `a` accepted drafts per step:

| `a` | none, no drafter | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tokens per second `[ROOFLINE]` | 17.0 | 14.6 | 29.2 | 43.8 | 58.5 | 73.1 | 87.7 |

Which column is true nobody knows before the released weights run. With 2.5 µs for each of the 779 launches and the
229 of `k_linear_parts` (§3.3, §5.4), a step takes 71.0 ms instead of 68.4.

For a prompt it is 289,669,120 multiply-adds per token, 1.2% of the model's, and scratch for the taps: 66,560 B a row,
68 MB for a pass of 1,024 tokens. Together with §3.4 that speaks for passes of 1,024, not 8,192.

### 4.6 Measuring the acceptance

- **Ask for `K` = 7,** with `--mtp-k 7 --k-policy fixed` (§9, 4). The default is 2 at most. Several streams get all 7 each: a
  fixed `K` is cut by the slots of a step program, and a dense program has one.
- **Read `Timings.mean_a`,** the drafts kept per step plus one, or count the tokens of each `Event::Tokens`. The acceptance
  by position is `sparkplug_mtp_accepted_total` over `sparkplug_mtp_drafted_total` on `/metrics`.
- **Three runs on the released weights,** the same prompts in each, greedy: (a) this engine at `K` = 7; (b) the released code
  (`z-lab/dflash`) with `block_size` 8; (c) the released code with 16. (a) against (b) shows whether this port drafts as well
  as the original. (b) against (c) shows what the shorter block costs, and so whether longer steps are worth building
  (ADR-011 plans windows of 16).
- Then with the release's own sampling, temperature 1.0, `top_p` 0.95, `top_k` 64 `[HF]`. **K14 samples on the device only with a
  `min_p` of 0.005 or more.** Without one the host samples every step, and the graph is cut in two.

## 5. Kernels for the drafter

All rows are BF16. Structs in `core/src/backend_v3/muse.rs`, reference kernels in `core/src/reference/v3/{dflash,qkv}.rs`, small vectors in
`core/src/reference/v3/tests/muse.rs`.

### 5.1 K19 `copy_rows`

`SpkCopyRowsArgs`, 32 B: `src, dst, rows, width, src_stride, dst_stride`, the last three in elements. For tap `i`: `src` = `streams`,
`dst` = the taps + 13,312 `i` bytes, `width` 6,656, strides 19,968 and 33,280. Bit-exact; the elements after `width` stay.
A second output of the K02 launch before it would save the launch.

### 5.2 K15 `qkv_append`

`SpkQkvArgs`, 128 B, `ops` = NORM | ROTATE | APPEND = 7, per head and in this order, with no rounding to BF16 in between:

```
s = 1 / √(Σx² / 128 + 10⁻⁵);   x = x · s · weight[i]         q heads with q_weight, k heads with k_weight = q_weight + 512 B
θ = position · inv_freq[i];    (x[i], x[i + 64]) = (x[i] cos θ − x[i + 64] sin θ,  x[i + 64] cos θ + x[i] sin θ)
q and k back into the rows as BF16; K, V as BF16 at  kv_rows[0] + position · 73,728 + (13 + j) · 4,096  (V 2,048 B later)
```

| | `q_heads` | `stride` | rows at |
|---|---:|---:|---|
| `track` | 0 | 2,048 | a step: `ctl->position` as K14 finds it; a pass: `start_position` |
| `draft` | 32 | 6,144 | `ctl->position` as K14 leaves it |

`q_scale` is 1, `kv_heads` 8, `inv_freq` the model's first row. Bound: `rel ≤ 1e-5` before the store.

### 5.3 K16 `attend_block`

`SpkAttendBlockArgs`, 104 B: `at, q, out, stride, window, layer, layers, q_heads, kv_heads, head_dim, reserved`. It is `attend_window` with one
difference: **the last position is the end of the block for every row,** `base + rows − 1`, and not the row's own. The first is
`max(0, base + r − 2,047)`. One kernel with a flag can be both.

q head `h` reads KV head `h / 4`. At a full window a launch reads 2,055 rows of 4,096 B, 8.4 MB; the five together 42 MB, 2% of
the drafter's pass. Bound as K16.

### 5.4 K03 for `W_κ`, `W_s` and the packed matrices

`W_κ` is `RAW_BF16`, `N` = 1,664, `K` = 6,656, 22,151,168 B, ten launches a pass; `W_s` is `RAW_BF16`, 256 by 6,656. K03 has the
format. The packed matrices are §3.3's, with two more shapes:

| Matrix | N | K | Tiles | Ranges | Grid | Warps a block | Rounds, windows | Shared memory at 8 rows | Bytes |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `tap_proj` | 6,656 | 33,280 | 416 | 3 | (16, 3) | 26 | 1, 2 | 95,744 | 114,216,960 |
| `attn.qkv` | 6,144 | 6,656 | 384 | 4 | (24, 2) | 32 | 1, 1 | 61,440 | 21,086,208 |
| … its rows of K and V, tiles 256 to 383 | 2,048 | 6,656 | 128 | 12 | (16, 3) | 32 | 1, 1 | 45,056 | 7,028,736 |

### 5.5 K19 `grouped_conv`

`SpkGroupedConvArgs`, 64 B: `x, dynamic, base, add, out, rows, taps, d_model, groups, dyn_stride, reserved`. For element `i` of row `r`, with
`g = i / 16`, in FP32 and in this order:

```
y = 0
y = y + base[0][i] · x[r][i];      y = y + dynamic[r][g]       · x[r][i]
y = y + base[1][i] · x[r − 1][i];  y = y + dynamic[r][416 + g] · x[r − 1][i]        if r > 0
out[r][i] = bf16(y + add[r][i])                                                    add NULL: y alone
```

**Bit-exact:** the products are exact in FP32, so a fused multiply-add gives the same bits as a product and a sum.

| | `x` | `dynamic` | `base` | `add`, `out` |
|---|---|---|---|---|
| Before a sublayer | `xn` | `kernels` | `conv.base` + `(2 half)` · 26,624 B | NULL, `conv` |
| After it | `out` | `kernels` + 1,664 B | `conv.base` + `(2 half + 1)` · 26,624 B | `h`, `h` |

`half` is 0 around the attention and 1 around the MLP; `dyn_stride` 1,664, `taps` 2, `groups` 416. `out` may be `add`, not `x`. Rows of
`x` are read by the row after them, so a kernel that works in place on `x` would be wrong.

**Vector** (`a_grouped_convolution_by_hand`): 3 rows of 4 elements, 2 taps, 2 groups, `dyn_stride` 5.
`x` = 1 2 3 4 | 10 20 30 40 | 5 6 7 8; `base` = 1 1 1 2 | ½ 0 0 −1; `dynamic` = 0 1 9 9 · | −1 0 2 1 · | 0 0 0 ¼ ·.
`out` = 1 2 6 12 | 2½ 4 33 80 | 10 6 14½ −14.

### 5.6 K19 `select_drafts`

`SpkSelectDraftsArgs`, 56 B: `ctl, logits, hidden, before, after, rows, vocab, rank, top_k`. For the rows `r = 0 … n − 1`, one after the other:

```
C     = the 16 tokens of the largest logits[r]; of equal ones the lower ids
last  = ctl->window_ids[r]
score = logits[r][c] + Σ_i before[last][i] · hidden[r][i] · after[c][i]       i ascending from 0, FP32; the sum first, then the logit
ctl->window_ids[r + 1] = the c of the largest score; of equal ones the lower id
```

**Bit-exact:** the product of three BF16 values has at most 24 significant bits and is exact in FP32. The order of logits is
that of `bits ^ ((bits >> 31) & 0x7FFFFFFF)` as signed integers, which is `f32::total_cmp`: it puts −0 below +0 and a NaN above
all. If a score is a NaN, any candidate will do: the draft will be refused.

The 16 best of each row need no order among the rows: 5.7 MB of logits, in slices as K14 reads them. Then comes a chain of
7 dependent steps of 16 candidates by 256 products. All that it can need is known before it starts: the `after` rows of
the 112 candidates, 512 B each, and their `before` rows, so one block can fetch them ahead.

**Vector** (`a_draft_depends_on_the_draft_before_it`): 5 tokens, rank 2, `top_k` 2, `window_ids[0]` = 4.
`logits` = 0 3 2 1 −5 | 4 0 0 3½ 3 | 1 1 0 1 ½; `hidden` = 1 0 | 1 1 | 0 0; `before` = 0 0 | 0 0 | 1 2 | 0 0 | 2 0;
`after` = −1 0 | 0 9 | 1 0 | 8 ¼ | 100 100. The drafts are 2, 3, 0.

## 6. A ring for the K and V of the layers with a window

39 of the 52 layers, and all five of the drafter's, look back over 2,048 positions and no further. The arena of a slot keeps
their K and V for the whole text all the same. `DenseArch::with_kv_ring(W)` gives them a ring of `W` rows, and leaves only the 13
layers that see everything in the arena (`models/src/dense/kv.rs`). It is off, and nothing but the tests asks for it yet.

### 6.1 Where a row stands

| Position `p` | Bytes of a row | `layers`, `layer` of the launches |
|---|---:|---|
| Without a ring: row `p` of the arena | 53,248 | 52, `l` |
| … with the drafter behind the model | 73,728 | 72, `l`; the drafter's 18, `13 + j` |
| With one: row `p` of the arena, the layers `l mod 4 = 3` | 13,312 | 13, `⌊l / 4⌋` |
| … and row `p mod W` of the ring, the others | 39,936 | 39, `l − ⌊l / 4⌋` |
| … with the drafter behind them | 61,440 | 60, `l − ⌊l / 4⌋`; the drafter's 15, `10 + j` |

**`W` has to be 2,047 more than the longest launch has rows:** 3,071 for passes of 1,024 tokens. That holds for every launch,
since a long one has put its rows over some that a short one after it might have looked back to. `bind` refuses a shorter ring.

| A slot of | 131,072 tokens `[TEST]` | 524,288, the most the engine serves |
|---|---:|---:|
| Arena alone; with the drafter | 6.98 GB; 9.66 GB | 27.9 GB; 38.7 GB |
| `W` = 3,072; with the drafter | 1.87 GB; 1.93 GB | 7.1 GB; 7.2 GB |

ADR-014 §2.3 had 1.83 GB, for a ring of 2,048 rows, which has no room for the pass.

### 6.2 What it means for the prefix cache

To the pool the ring is what the recurrent state of the hybrids is: `recurrent_bytes = W ·` a row, in a ring of one entry.

- **A prefix no longer resumes at any token.** An arena can be cut back to any position. A ring has lost what a position far
  back needs, so a prefix resumes where a copy of the ring was kept, and the pool keeps copies at multiples of 64 only: the last
  two of a slot, the last one before the end of a prompt and of an answer for its last 8 requests, the one where a prompt left
  the text of another slot, and every 4,096 tokens (`core/src/state.rs`). The next turn of a chat reads up to 63 tokens again.
  The second conversation with a long system prompt starts cold, and leaves the copy from which the third one goes on. If the
  first is still being read, the second waits, and goes on from the copy that the first leaves for it.
- **The copies take memory: each is a whole ring,** 122.7 MB, or 188.7 MB with the drafter. The pool allocates as many as fit into
  `--checkpoint-budget`, and five more for its own work. With the default of 4 GiB that is 4.9 GB, whatever the slots:

  | Slots of 131,072 tokens, all told | 1 | 4 | 8 |
  |---|---:|---:|---:|
  | Arena alone | 7.0 GB | 27.9 GB | 55.8 GB |
  | Ring, 4 GiB: 35 copies | 6.8 GB | 12.4 GB | 19.8 GB |
  | Ring, 1 GiB: 8 copies | 3.5 GB | 9.1 GB | 16.5 GB |

  **For one slot the ring saves nothing with the default budget.** It is worth its restrictions for several slots of long texts.
- **A copy takes time:** 1.1 ms, or 1.6 ms with the drafter `[ROOFLINE: read and written]`, once in 64 tokens of an answer and up to
  four times in a pass.
- **Refused drafts cost nothing.** Their rows stand after the text, and what they have replaced nobody looks back to.
- One copy after a pass serves every grid position in the pass: rows that came after the position are written over when the
  text goes on. So the copies of a pass are all alike.

### 6.3 The launches

`SpkInRing<A>` is the argument struct `A` with `ring_rows` and `reserved` behind it: 136 B for K15 `qkv_in_ring`, 144 B for K16
`window_in_ring`, 112 B for K16 `block_in_ring`. They compute what §3.7, §5.2 and §5.3 say, to the same bounds. Only the address is another:

```
ring  = SpkSlotView::ring                             entry 0, whatever ctl->ring_base says
K, V  at  ring + (p mod W) · row + layer · layer_bytes
```

- The model's 39 layers launch `qk_norm` and then `qkv_in_ring` with `ops` = ROTATE | APPEND = 6, so that BF16 is rounded to where it is
  without a ring. The drafter's launch has `ops` = 7 as in §5.2.
- The positions of a window are one run of rows or two: `first mod W` to `W`, and 0 to the rest. No line has rows of two positions.
- **K19 `keep_ring`** takes `SpkRowsAt`: for each bit `i` that is set in the 128 at `checkpoint_bitmap`, in ascending order, it copies the
  `recurrent_bytes` of the ring to the next record at `checkpoint_out`. It is the last launch of a pass that writes K or V, the
  drafter's included. A plain copy will do.
- Draft trees and the moves that commit them have no ring: `emit_window` and `emit_kv_moves` refuse.

**The engine takes it with one entry.** For a state per row it wants two entries more than a window has drafts. Here a row's
place follows from its position, and `ModelArch::state_by_position` says so. The tests run whole requests over a ring: side by
side, with drafts, from one turn to the next, and from a copy into another slot (`models/tests/muse_ring.rs`). No flag asks for
the ring yet (§9, 6).

## 7. What was checked

On the reference backend, with small checkpoints of random weights in the releases' own layout, and with a layer or two as
wide as the released ones `[MEASURED-CPU]`. "Equal" means every bit.

| What | Against | Result |
|---|---|---|
| Codes, scales and offsets of an artifact, put back where the release has them, and the weights of its norms | the release | equal |
| The weights they stand for | a checkpoint in BF16, made with the formula | equal |
| The program's scores: passes of any length, single rows, windows, one and four requests at a time | a scalar model that reads the BF16 checkpoint | equal |
| … that model, with FP32 rows | transformers | at most 3.2 · 10⁻⁵ on scores within ±20 |
| The drafter's scores, drafts, K and V: blocks of 1 to 7 drafts, after prompts and after windows of which all, some or no drafts were kept | a scalar drafter that reads the BF16 checkpoint | equal |
| … that drafter, with FP32 rows | the released code (`z-lab/dflash`, `1a3834c3`) | the same drafts in the same steps; at most 2.0 · 10⁻⁶ on a row, 7.4 · 10⁻⁵ on a score |
| A text with drafts: greedy, drawn by K14, drawn by the host | the same text without | the same tokens |
| A slot with a ring of 27 to 64 rows, texts of 160 tokens and more | a slot without | equal |
| The decode of §3.2, every code in every place | the formula | equal |

The fixtures' drafters are random too. They are right as often as the fixture lets model and drafter agree, and with the
number of right drafts the number of programs falls that 50 tokens take, the first token's included:

| `K` | 1 | 3 | 7 | 12, which is 7 |
|---|---:|---:|---:|---:|
| A drafter that never has the model's favourite; greedy, or at temperature 0.8 drawn by K14 with `min_p` 0.01 | 50 | 50 | 50 | 50 |
| … at temperature 0.8, drawn by the host without `min_p`, which now and then draws a draft by chance | 49 | 50 | 49 | 49 |
| One that often has it; greedy | 26 | 14 | 10 | 10 |
| … at temperature 0.8, drawn by K14 with `min_p` 0.01 | 35 | 30 | 29 | 29 |
| … at temperature 0.8, drawn by the host without `min_p` | 31 | 24 | 24 | 24 |
| One that always has it, and the model draws nothing else | 26 | 14 | 8 | 8 |

| Crate | Its tests for this document |
|---|---|
| `sparkplug-format` | `tests/{muse_packed,wide}.rs`, `src/formats/packed_int4.rs`, `src/convert/{muse_packed,dflash}.rs` |
| `sparkplug-core` | `src/layouts/packed_int4.rs`, `src/backend_v3/muse.rs`, `src/reference/v3/tests/muse.rs` |
| `sparkplug-models` | `tests/{muse_program,dflash,muse_ring}.rs`, `src/dflash.rs`, `src/dense/kv.rs` |

## 8. What is left for a device

### 8.1 The order

| | Kernels | What runs then |
|---|---|---|
| 1 | The decode (§3.2) in K03 and K13, `embed_packed`, and the five operations of §3.7 | The model. Until step 2, K04 can be K03 over 8 rows at a time: right, and slow |
| 2 | K04 for the codes (§3.4) | Prompts at the speed of the tensor cores |
| 3 | K19 `copy_rows`, `grouped_conv`, `select_drafts`, K15 `qkv_append`, K16 `attend_block`, and K03 for the shapes of §5.4 | The drafter |
| 4 | The three launches of §6.3 | Several long texts at a time |

A backend offers an operation by `supports_v3` and takes it in `launch_v3`. The program asks for all it needs before its
first launch, and the refusal names what is missing. An artifact that was converted without `--drafter` needs nothing of
step 3.

### 8.2 The gates

- **G-MG2, CPU: the released checkpoints convert, and `convert --verify` holds.** It needs the weights, which this work did not
  have. 16.1 GB for the two parts without the vision tower.
- **G-MG3: each kernel against `reference::v3`,** on inputs like those of the tests in §7 and at the released widths. Bit for bit:
  `embed_packed`, `copy_rows`, `grouped_conv`, `select_drafts`, `keep_ring`. `rel ≤ 1e-6`: `softcap`. `rel ≤ 1e-5`: the rest.
- **G-X1, a text is the same with drafts and without, holds on a device as it does here.** The suites of whole programs also ask
  for the reference's bits, which sums in another order do not give. A device is held to scores within a bound, and to the
  token where the best two scores are further apart than that, as in `models/tests/muse.rs`.
- **G-MG4: a pass of 8 rows takes at most 10% longer than a pass of one.** With 7 drafts every step has 8 rows, so this decides what
  the drafter is worth: what a step gets longer by comes off every number in §4.5.

### 8.3 What could be saved

Nothing of this is needed for a gate.

| Change | Saves |
|---|---|
| K02 with one stream. It reads and writes three, and for Muse two of them are zeros | 5.7 GB of memory traffic in a pass of 1,024 rows, 24 ms; at 8 rows it stays in the caches `[ESTIMATE: 104 launches × 53,248 B a row ÷ 233 GB/s]` |
| `qk_norm`, rotation and append in one launch of K15, as the drafter has them | 52 launches, 130 µs a step. One rounding to BF16 goes with it, so the reference program has to change too |
| The taps as a second output of K02; the softcap in K13 | 6 launches, 15 µs |
| Copies of a ring without the rows that nobody looks back to: 2,047 of 3,072 are needed | A third of the copies' memory; the pool would have to know |

## 9. Open issues and decisions

1. **INT4 or NVFP4 on a GB10: to be decided.** Meta publishes the model in both. Its card names the NVFP4 release for "NVIDIA
   Blackwell GPUs (native NVFP4 Tensor Cores)" and the INT4 release for hardware with INT8 operations, and expects a smaller
   loss from NVFP4: "1.3% average accuracy loss vs 2.0% for int4". GB10 is a Blackwell. sparkplug takes the INT4 release, whose
   files are the smaller ones: 16.0 GB and 1.75 for the drafter, against 17.4 and 1.9 `[HF]`. The program, the drafter and the
   ring do not depend on the choice; NVFP4 would need a reader, and K01, K03, K04 and K13 for one more format.
2. **Activations, K and V are BF16 here.** The model was trained with INT8 activations and, in the 13 layers without a window, with K
   and V in 4 bits. The card allows BF16 activations, and Meta's guide keeps K and V in 16 bits unless told otherwise `[HF]`.
   In 4 bits those 13 layers would take 4,160 B a token instead of 13,312: 0.55 GB instead of 1.74 at 131,072 tokens. No
   operation does that yet.
3. **Nobody knows how many drafts will be kept** before the released weights run, nor what blocks of 8 cost against the 16 rows the
   drafter was trained with (§4.6).
4. **Seven drafts have to be asked for,** with `--mtp-k 7 --k-policy fixed`: `auto` prices drafts by the steps of NemoChonk-Nano,
   which are a quarter as long and get longer with every draft. Once Muse has been timed on the device, its own figures in
   `--step-costs` do as well. A request's `x_mtp_k` takes no more than 2.
5. **A text that was read without drafts has no K and V for the drafter.** A later request with drafts reads that text again and
   makes them `[TEST]`. If this turns out to matter, passes can always do `track`, for 1.2% more work.
6. **The ring has no switch.** It needs a rule or a flag for when. With the default of 4 GiB for copies one slot saves nothing
   (§6.2), and with `--max-prefill-rows` at its default of 8,192 the ring is more than three times as long as for passes of
   1,024.
7. **Muse's own sampling goes to the host.** Its settings are temperature 1.0, `top_p` 0.95 and `top_k` 64 without a `min_p` `[HF]`, and
   K14 draws on the device from a `min_p` of 0.005 on. So the scores of up to 8 rows come to the host in every step, and the
   step is two graphs.
8. **`<|eot|>`** (200008) ends a turn and is the second of the model's two end tokens. The server stops at both. The engine by
   itself stops at the first, so a program that uses it without the server has to name the other in `stop_token_ids`.

## 10. Running it

```sh
R=Muse-Glimmer-1.5-30B-INT4
sparkplug convert --from-safetensors $R --drafter $R-assistant -o muse-glimmer.splug
sparkplug convert --verify muse-glimmer.splug --from-safetensors $R --drafter $R-assistant
sparkplug serve muse-glimmer.splug --backend reference --mtp-k 7 --k-policy fixed --max-prefill-rows 1024
```

For the released model the reference backend is an oracle for a few tokens and not a server: it reads the 27 billion codes
of a step one by one.

```sh
cargo test --locked -p sparkplug-format --test muse_packed
cargo test --locked -p sparkplug-models --test muse_program --test dflash --test muse_ring
# A release of random weights, and its drafter:
cargo run -p sparkplug-format --example fixture_checkpoint -- muse-int4 7 DIR
cargo run -p sparkplug-format --example fixture_checkpoint -- dflash 7 DIR
```

`crates/sparkplug-models/tests/data/dflash2_ref.py` says how the released code's numbers were made.

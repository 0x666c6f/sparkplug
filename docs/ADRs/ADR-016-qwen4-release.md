# ADR-016: Which release of Qwen4-35B-A3B to run, and what of it is kept

**Status:** proposed (2026-12-22). It belongs to [ADR-014](ADR-014-muse-qwen4.md), which has the model, the
artifact and the kernels. Qwen4-35B-A3B is released three times: by Qwen in BF16 and in FP8, and by NVIDIA in NVFP4.
This ADR says which of them sparkplug runs, what it does with NVIDIA's scales for activations, and what each costs
in bytes, memory and disk.

**Nobody here has the weights.** Names, types, shapes and sizes are those of the released files' headers. That the
weights are read rightly is shown on small checkpoints in the same form, and on random ones as wide as the released
model. No speed below was measured on a GPU. Tags as in [SPEC.md](../SPEC.md), plus:

| Tag | Meaning |
|---|---|
| `[HF]` | read from the configuration, the index and the SafeTensors headers of `Qwen/Qwen4-35B-A3B` (`c93e56b8`), `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a85`) and `nvidia/Qwen4-35B-A3B-NVFP4` (`00b1f612`) |
| `[CARD]` | said by NVIDIA's model card at that revision, and not checked here |
| `[SRC]` | read from the source of ModelOpt (`29d505ac`), vLLM (`e5888557`), SGLang (`89884902`) or transformers (`0012fdd5`) |
| `[TEST]` | asserted by a test of this repository: `tests/{qwen4,nvfp4}.rs` of `sparkplug-format`, `tests/{qwen4,qwen4_program}.rs` of `sparkplug-models` |

**Decisions in one paragraph each.**

1. **Both quantized releases run, each in the codes it was released in.** Qwen's FP8 becomes the recipe `fp8` and
   NVIDIA's NVFP4 the recipe `nvfp4`. Neither artifact holds a weight that was quantized here. The BF16 release is
   read, and refused by the converter: it does not fit beside anything else, and to make it fit would be a
   quantization of sparkplug's own.
2. **On one Spark, take NVIDIA's NVFP4 first.** It is 8% faster, it needs 13.3 GB less memory, and a draft pays from an
   acceptance of 0.18 on instead of 0.24 `[ESTIMATE: the step model of ADR-014 §4.6]`. NVIDIA measured no loss against
   BF16 `[CARD]`. Three gates can overturn this (§6). `fp8` stays: its answers can be held to transformers' and it is
   what to compare with.
3. **Activations are not quantized.** NVIDIA's release has a scale for the input of every expert matrix. The artifact
   keeps it, and no kernel applies it. It would save no byte of a step, and it is a loss of precision that the weights
   do not need (§4).
4. **What NVIDIA left in BF16 stays in BF16**, the draft layer's experts included. They cost 25 MB more per drafted
   token than FP8 ones. Making NVFP4 of them would be a new quantization.

## 1. The three releases

| `[HF]` | BF16 | FP8 | NVFP4 |
|---|---|---|---|
| Repository | `Qwen/Qwen4-35B-A3B` | `Qwen/Qwen4-35B-A3B-FP8` | `nvidia/Qwen4-35B-A3B-NVFP4` |
| Tensors of the text model | 1,133 | 64,028 | 123,934 |
| … in bytes | 112,753,381,400 | 59,263,422,490 | 45,968,052,252 |
| Experts of the 40 blocks | BF16, a tensor for all 256 of a block (2026-12-23: two, `gate_up_proj` and `down_proj`) | FP8 E4M3, an FP32 scale per 128 × 128 | FP4 E2M1, an E4M3 scale per 16 columns, an FP32 scale per matrix |
| Experts of the draft layer | BF16 | FP8 | **BF16** |
| N-gram table, 20,480,458,752 values | BF16 | FP8 E4M3, one scale | FP8 E4M3, one scale |
| Everything else | BF16 | BF16 | BF16 |
| Scales for activations | none | none: the engine scales as it goes | an FP32 per expert matrix, 30,720 in all |
| Vision tower, not read | 333 tensors, 893,142,496 B | the same | the same |

The three hold one model: their parameters are equal, and so are the names and shapes of everything that is not
quantized `[TEST]`. NVIDIA's is Qwen's BF16 release with the experts and the table converted by ModelOpt.

## 2. What is in NVIDIA's release

`config.json` declares `quant_method: modelopt` and `quant_algo: MIXED_PRECISION`, and lists 41 modules: the experts
of each of the 40 blocks in NVFP4 with groups of 16, and the n-gram table in FP8. The reader wants exactly this list.
Another algorithm, another group size, a block that is missing or a module too many is refused by its name
`[TEST: the_release_declares_its_form]`.

An expert is three matrices, `gate_proj` and `up_proj` of 512 × 2,048 and `down_proj` of 2,048 × 512, and each has
four tensors:

| Tensor | Type | Shape, gate and up | Shape, down |
|---|---|---|---|
| `weight` | U8, two codes a byte | [512, 1,024] | [2,048, 256] |
| `weight_scale` | F8_E4M3 | [512, 128] | [2,048, 32] |
| `weight_scale_2` | F32 | [] | [] |
| `input_scale` | F32 | [] | [] |

`w[r, c] = e2m1(code) · (e4m3(weight_scale[r, c / 16]) · weight_scale_2)`, the product in parentheses first, in FP32.
That is what ModelOpt computes, and the tests hold sparkplug's result to its steps bit for bit
`[TEST: a_code_says_what_modelopt_reads_in_it]`.

**Which half of a byte comes first** is said by no header. ModelOpt packs the odd column into the high half, and vLLM
unpacks the low half first `[SRC]`; so an even column is the low half. If that were wrong, every pair of columns would
be swapped, and the model would write nonsense at the right speed. The released files can settle it: the same expert in
FP8 comes from the same BF16 weights, so only the right order correlates with it. The tool is there,
`the_released_codes` in `tests/nvfp4.rs`, and is held to small checkpoints whose order is known `[TEST]`. **It has not
seen the released files.** It needs one shard of each release (G-QW8).

## 3. What the artifact keeps

- **An expert is one record**, format `NVFP4`: its codes and scales as released, the two input projections one after
  the other, and at the end `weight_scale_2` and `input_scale` of the three matrices. 1,769,496 B, padded to 1,773,568
  ([ADR-014](ADR-014-muse-qwen4.md) §4.4). Every byte of the twelve tensors is in it
  `[TEST: a_record_keeps_what_the_release_has]`.
- **Gate and up projection keep a scale each.** vLLM's kernels take one for both, the gate's, and warn if the two
  differ; SGLang keeps them apart `[SRC]`. The record has both, so it is right either way.
- **Everything else is as in `fp8`**, byte for byte, since both releases have it in the same types. The program is the
  same one; one launch, `experts`, reads another format.
- **A scale that is no scale is refused:** `weight_scale_2` and `input_scale` have to be positive and finite, and an
  E4M3 scale a number `[TEST: a_damaged_expert_is_refused]`.

**The program on it is the reference model on the weights these codes stand for**, bit for bit: streams, scores, n-gram
rows, groups and drafts, on the fixture and at the released widths `[TEST]`. transformers cannot be asked: ModelOpt's
format is not among those it reads `[SRC: quantizers/auto.py]`.

## 4. Activations stay in BF16

The release is W4A4: weights in FP4 and activations too. An engine that follows it rounds the input of each expert
matrix, 2,048 values before the input projections and 512 before the output one, to E2M1. Every 16 values get a scale
that is computed on the spot, and `input_scale` is the static scale above those `[SRC]`.

| | Activations of the routed experts |
|---|---|
| vLLM, TRT-LLM and CUTLASS backends | E2M1, scaled by `input_scale` |
| vLLM, Marlin and Humming backends | not quantized; the scales are loaded and set aside |
| SGLang, `w4a4` | E2M1, scaled by `input_scale` |
| SGLang, `w4a16`, and Marlin | not quantized; `input_scale` is read and dropped |
| **sparkplug** | **not quantized; `input_scale` is in the artifact and unused** |

`[SRC]` for the first four rows. sparkplug does what the weight-only backends of both engines do.

**Why not W4A4.** It is there to reach an instruction: Blackwell's tensor core multiplies FP4 matrices only if both
sides are FP4. Where a large batch waits for arithmetic, that is a gain. A Spark that decodes one text waits for its
memory. The routed experts of a token are 1.0 · 10⁹ multiply-adds: 0.12 ms even at the 8.2 · 10¹² a second that FP32
arithmetic reaches on the GB10 `[MEASURED: CUDA_KERNELS.md on main, 6562d82]`, against 2.5 ms for reading them
`[ESTIMATE: 566 MB at 225 GB/s]`. FP4 activations would shorten the shorter of the two.

**What it means for the answers.** They are not vLLM's, token for token: its W4A4 kernels round what sparkplug's
do not. sparkplug runs the same model with less rounding, so its answers should be nearer to BF16. That is an argument
and not a measurement `[UNVERIFIED]`. NVIDIA's scores were measured with W4A4, on four GB300 `[CARD]`, and G-QW9 asks for
sparkplug's.

**Why the scales are kept all the same.** They are 122,880 bytes. A prompt pass on a device may one day be bound by
arithmetic, and then whoever wants W4A4 there finds what the release says instead of converting again.

## 5. What each costs

### 5.1 Bytes a token

K = 0, 32,768 tokens of context ([ADR-014](ADR-014-muse-qwen4.md) §4.6 has the parts):

| | `fp8` | `nvfp4` | |
|---|---:|---:|---|
| 320 routed experts (MB) | 1,006.9 | 566.2 | `[TEST]` |
| All other weights (MB) | 4,635.0 | 4,635.0 | `[TEST]` |
| States, windows, KV rows, keys (MB) | 192.1 | 192.1 | `[ESTIMATE: ADR-014 §4.6]` |
| **Streamed (MB)** | **5,833.9** | **5,393.3** | `[ESTIMATE: the sum]` |
| A step | 27.3 ms, 37 tok/s | 25.4 ms, 39 tok/s | `[ESTIMATE: 225 GB/s and 561 launches of 2.5 µs]` |
| At 233 GB/s and no fixed cost | 40 tok/s | 43 tok/s | `[ROOFLINE]` |

**NVFP4 halves the experts and shortens the step by 7%.** 4.6 GB of BF16 are the same in both, and they are what makes
this model slow in either released form.

### 5.2 Drafts of the model's own

The draft layer runs in the program, one or two drafts a step ([ADR-014](ADR-014-muse-qwen4.md) §3.8). Drafting from
a list of 44,800 tokens `[ESTIMATE: the same step model, no expert shared between the rows of a window]`:

| | `fp8` | `nvfp4` |
|---|---:|---:|
| A step with one draft | 33.8 ms, 24% longer | 30.0 ms, 18% longer |
| It pays above an acceptance of | 0.24 | 0.18 |
| tok/s at an acceptance of 0.5; of 0.7 | 44; 50 | 50; 57 |
| A step with two drafts | 40.3 ms, 47% longer | 34.6 ms, 36% longer |
| It beats one draft when each is accepted above | 0.54 | 0.48 |
| tok/s when each is accepted with 0.5; 0.7 | 43; 54 | 51; 63 |

A verified row costs its own experts, and those are what NVFP4 halves: **the smaller experts are worth more with drafts
(13 to 16%) than without (8%).** The draft layer's own experts are 50.3 MB a draft in NVIDIA's BF16 and 25.2 MB in
Qwen's FP8, which gives back 0.1 ms of it. The acceptance is not known (G-QW6 of ADR-014). NVIDIA's evaluation ran
without drafts `[CARD]`.

### 5.3 Memory

| | `fp8` | `nvfp4` |
|---|---:|---:|
| Tensors of the artifact (B) `[TEST]` | 59,299,816,192 | 46,011,212,544 |
| … of these the n-gram table, which stays in the file's mapping | 20,480,458,752 | 20,480,458,752 |
| **What has to be resident** | **38.8 GB** | **25.5 GB** |
| A slot of 32,768 tokens; with the draft layer | 0.69 GB; 0.76 GB | the same |
| A slot of 262,144 tokens; with the draft layer | 5.54 GB; 6.09 GB | the same |
| Ring of a slot: no drafts; one; two | 0.13; 0.19; 0.32 GB | the same |

The table's pages come into the page cache as tokens ask for them, up to its 20.5 GB, and the system may take them back.
**Leave it that room.** At p99 a token's 16 rows are there within 0.17 ms from memory. From the SSD they took 0.33 ms in
a second when nobody else used it, and 9 to 256 ms beside other programs' builds `[MEASURED-CPU]`. Block 0, behind which
they are due, takes 0.5 to 0.6 ms ([ADR-014](ADR-014-muse-qwen4.md) §4.5). BF16 would leave 15 GB of 128 for
everything else.

### 5.4 Disk

| | `fp8` | `nvfp4` |
|---|---:|---:|
| The release's weights (B) `[HF]` | 60,156,564,986 | 46,861,194,748 |
| The artifact (B), and some MB of header and tokenizer | 59,299,816,192 | 46,011,212,544 |
| **Both at once, while it is converted and verified** | **119.5 GB** | **92.9 GB** |

`--verify` with the checkpoint reads both again. After it the release can go: the artifact holds everything but the
vision tower.

## 6. What would overturn it

These continue the gates of [ADR-014](ADR-014-muse-qwen4.md) §6. **G-QW7** is there: the release converts, and
`--verify` holds the artifact to it.

| Gate | Where | Passes when | If not |
|---|---|---|---|
| G-QW8 | CPU | `the_released_codes` on one shard of each release: every matrix it compares correlates in the order of §2, and in no other | the reader is wrong, and nothing of `nvfp4` holds until it is right |
| G-QW9 | GPU | the harnesses of G-Q1 and G-Q2 ([SPEC.md](../SPEC.md) §10), `nvfp4` paired with `fp8`: McNemar p ≥ 0.05 on both, or `nvfp4` the better one | `fp8` comes first, and what W4A4 answers on the same questions says whether activations or weights are to blame |
| G-QW10 | GPU | K18 `experts` streams `nvfp4` at more than 127 GB/s where it streams `fp8` at 225 | the arithmetic of unpacking eats what the bytes save, and `fp8` is as fast without drafts |

The third is not a formality. NemoChonk-Nano's expert kernels stream at 166 GB/s over `W25Q2` records (K06, K = 0) and
at 192 GB/s over `MXFP4` ones (K08, K = 2) `[MEASURED: M2_NOTES.md §9 on main (9563432), build 6562d82, Spark A]`. NVFP4
has more to do for a byte than `MXFP4`: a scale is no power of two, and an MMA takes two of them
([ADR-014](ADR-014-muse-qwen4.md) §11.5).

## 7. Considered options

| Option | Why not |
|---|---|
| **Both quantized releases, each in its own codes** | **chosen** |
| FP8 alone | what ADR-014 had. 13.3 GB more memory, a slower step, and a row more costs 1,007 MB instead of 566 |
| NVFP4 alone | nothing to compare with: transformers reads the FP8 release, and not this one |
| NVFP4 converted to `MXFP4`, which K06 has a kernel for (2026-12-23: it is K08 that reads `MXFP4`) | another model: a scale of four significant bits over 16 columns does not fit a power of two over 32 |
| … or decoded to FP8 or BF16 | the values fit, and the bytes, which are the point, are lost |
| NVFP4 made of the draft layer's experts as well | a quantization nobody released, to save 36 MB a draft |
| W4A4, as the release declares it | §4: no byte saved, precision lost |
| Dropping `input_scale` | saves 120 KB of 46 GB, and then the artifact no longer has what the release has |
| INT4 for the BF16 matrices | `int4-fp8` of ADR-014: twice as fast `[ESTIMATE: ADR-014 §4.6]`, and a quantization of sparkplug's own. G-QW4 decides; the same could be done to `nvfp4` |

## 8. Consequences

- **The recipe follows the checkpoint.** `sparkplug convert` finds the form in `config.json` and chooses `fp8` or
  `nvfp4`; asking for the other one is refused, because it would be a new quantization.
- **`sparkplug convert` writes an `nvfp4` artifact, and the program runs it** `[TEST]`.
- **One kernel more to write**: `experts` over NVFP4 records. ADR-014 §11.5 specifies it beside the one for FP8. The
  other 521 launches of a token do not know which release they run.
- Answers differ between `fp8` and `nvfp4`, as two quantizations of one model do. A prefix cache or a checkpoint of one
  is of no use to the other.
- `[UNVERIFIED]`: every speed; the order of the codes in the released files; what FP4 weights with BF16 activations
  score; the acceptance of the drafts.

## 9. Adversarial Q&A

**1. You recommend a release whose bytes you have never seen.** Yes, and three gates say what has to be seen first. What
is known without them is not little: every name, type, shape and size of the 124,267 tensors, the source of the tool
that wrote them, and that two engines read them the way sparkplug does.

**2. Eight percent. Is that worth a second format?** Without drafts, hardly. The reasons are the 13.3 GB, which are
two slots of 262,144 tokens, and drafts, which double the bytes that NVFP4 halves.

**3. NVIDIA's scores are at or above BF16's. Do they hold for you?** They are for W4A4 on vLLM. The weights here are
the same and the activations are rounded less, so there is no reason to expect worse. No reason is not a measurement:
G-QW9.

**4. vLLM uses one `weight_scale_2` for gate and up, and you use two. Who is right?** If ModelOpt wrote equal ones, as
vLLM expects, both are. If it did not, the codes of the up projection were made with its own scale, and only that one
gives the weights back.

**5. Why not wait for the weights before writing any of this?** Because the format, the reader, the record and the
program can be wrong in ways a small checkpoint shows, and a download of 47 GB cannot be debugged token by token.

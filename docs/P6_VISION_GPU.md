# P6 — the image encoder on the GPU

Status: **the encoder runs on the device and is checked on the published weights. Nothing in the engine calls it yet.**
[§6](#6-what-is-left-before-a-user-can-send-a-picture) is the design of what is left; there is no code for it.
The contract is [P6_PIXTRAL_VISION_SPEC.md](P6_PIXTRAL_VISION_SPEC.md) (tensors, forward pass, preprocessing), the oracle
`sparkplug_core::reference::vision`. Machine: DGX Spark (GB10). Tags: `[MEASURED]` on the device, `[MEASURED-CPU]`,
`[ESTIMATE]`.

## 1. What it is

`sparkplug_cuda::vision::VisionEncoder`: `open` allocates the weights, a table of angles and the scratch of one picture;
`encode` takes the pixels of [spec §4](P6_PIXTRAL_VISION_SPEC.md#4-preprocessing) and leaves the rows of the image tokens,
`[tokens, 3072]` in FP32, on the device; `close` gives the memory back. A pass is 278 launches of four kernels:

| Launches | What | Kernel |
|---:|---|---|
| 1 + 1 | the patches as rows; the patch convolution as a product with them | unfold, linear |
| 1 | `ln_pre` | norm |
| 30 × 9 | norm, q, k, v, attention, `wo` onto the residual, norm, the gated product, `w2` onto the residual | norm, linear, attend |
| 1 + 1 + 1 | the norm before the projector, the merger's 2 by 2 cells as rows, the merger's product | norm, unfold, linear |
| 2 | the adapter | linear |

A request without a picture pays nothing: no kernel of the text model changed, none of its launchers calls one of these,
and nothing is allocated before somebody calls `open`. CUDA loads a kernel's code when it is first launched.

## 2. The kernels

`crates/sparkplug-cuda/kernels/vision.cu`, interface `include/sparkplug_vision.h`.

**Numbers.** Activations are FP32 from the pixels to the result, weights are the published BF16, widened exactly. That is
what the measurements of [spec §8.2](P6_PIXTRAL_VISION_SPEC.md#82-precision) leave: FP16 overflows in block 30, and BF16
between the steps moves the result by 5e-2 to 1.5e-1, which no test could tell from a defect. The tensor cores take
16-bit operands, so the products run on the FP32 units.

**None of the text model's kernels could be used again.** K02 (norm), K03 and K04 (products) round activations to BF16 or
FP16 on their way in or out, K12 attends over stored FP8 rows, and the model has no positional encoding. What is used
again: the launch and copy helpers of `common.cuh`, the runtime with its memory and its stream, and the reference's own
`patch_grid` and `rope_2d_angle`. The angles are computed on the host by that function, so a device's sine cannot differ
from it.

| Kernel | Work | How |
|---|---|---|
| `k_vis_linear` | every product with a weight, with what follows it: the residual add, RoPE, the gate `silu(h·w1ᵀ) · (h·w3ᵀ)`, GELU | 128 rows by 128 weight rows a block, 8 by 8 to a thread; sums stay in registers over the whole width; two shared buffers of 32 inputs take turns |
| `k_vis_attend` | attention of every patch over every patch, one head a block | 128 queries, 64 keys at a time; the softmax runs with the largest score so far, so no score outlives its tile |
| `k_vis_norm` | RMSNorm | a block a row |
| `k_vis_unfold` | the gathers before the convolution and the merger | |

- **One picture a pass.** A batch would need the block mask of [spec §3](P6_PIXTRAL_VISION_SPEC.md#3-forward-pass), would
  cost the sum of its pictures, and would need the scratch of all of them.
- **The same bits every time.** The order of every sum is fixed by the shapes, not by the grid or by which block ends first.
- **Shared memory decides the speed.** In my first version a weight row lay behind the other, so the 16 threads that read
  weights with one instruction were 512 bytes apart, in one bank. With the thread's tile as the inner index the product is
  twice as fast. The attention had the same defect and too few threads.

Multiply-adds a second (T/s is 10¹² of them) on the idle device, each kernel alone, median of 12 calls `[MEASURED]`. A
loop of nothing but FP32 multiply-adds reaches 14.7 T/s there.

| | 1,444 patches | 4,144 patches |
|---|---:|---:|
| Product 2048 → 2048 | 6.5 T/s | 6.9 T/s |
| Product 6144 → 2048 | 7.1 T/s | 7.5 T/s |
| Attention | 4.6 T/s, 1.86 ms | 5.2 T/s, 13.5 ms |

The products reach about half of what the units can do. I do not know what holds them there: a tile of 8 by 16 and another
order of the attention's inputs gained nothing. Splitting a value into two 16-bit parts for the tensor cores was not tried.

## 3. Memory

| | Bytes | |
|---|---:|---|
| Weights | 3,339,247,616 | as published, and 16,384 more: a row of the convolution has 588 inputs, the kernel takes multiples of 8 |
| Angles | 56,320 | cosine and sine for 110 positions and 64 frequencies |
| Scratch, 1540 × 1540 (12,100 patches) | 495,616,000 | 5 values of FP32 for every patch and dimension |
| **Together** | **3,834,919,936** | 3.57 GiB |
| Scratch, 1036 × 1036 (5,476 patches) | 224,296,960 | |
| Scratch, 532 × 532 (1,444 patches) | 59,146,240 | |

`VisionMemory::of` gives these numbers before anything is allocated, and `open` allocates exactly that. The scratch is
three regions used again from step to step (the table in `src/vision.rs`): the residual, one normed copy, and one that is
q, k and v in one half of a block and the gated values in the other. The spec had estimated up to 1 GiB.

## 4. What was checked

**On the published weights**, every saved picture against the published code (`mistral_inference`) in FP64, with
`examples/vision_encoder.rs`. The gate was a relative L2 of 5e-4 at the adapter, no value that is not finite at any stage,
and the same bits from a second pass.

| Picture | Patches | Adapter, relative L2 `[MEASURED]` | Largest difference of one value | Second pass |
|---|---:|---:|---:|---|
| chart_sales | 1,320 | 7.45e-5 | 3.18e-4 | same bits |
| photo_astronaut | 1,444 | 2.24e-5 | 1.06e-4 | same bits |
| photo_cat | 748 | 1.14e-5 | 5.15e-5 | same bits |
| screenshot_text | 1,380 | **1.13e-4** | 3.68e-4 | same bits |
| small_eye | 4 | 2.45e-6 | 1.28e-6 | same bits |
| tall_earth | 440 | 1.47e-5 | 5.64e-5 | same bits |
| wide_earth | 660 | 1.02e-5 | 3.64e-5 | same bits |

All pass, the worst at less than a quarter of the gate, and every value of every stage is finite. For comparison: the
published code run in FP32 is up to 6.1e-5 from itself in FP64 ([spec §5.2](P6_PIXTRAL_VISION_SPEC.md#52-on-the-published-weights)).

A photograph at the full 1540 × 1540 (12,100 patches) also gives finite values at every stage and the same bits twice
`[MEASURED]`. It is held against nothing: no saved result of that size exists, since the reference would need hours for it.

**On small seeded inputs**, in the repository:

- `tests/vision.rs` (needs the device): every kernel against the reference's arithmetic, with every epilogue, at row counts
  on both sides of a block's edge; attention for 12,100 patches; whole passes; every result twice, bit for bit; and nothing
  written behind a result.
- `tests/vision_program.rs` (no device): the program of launches on the reference backend gives the bits of
  `encode_images_traced` at every stage.
- `tests/launchers.rs`: what the launchers refuse.

## 5. Time

One picture, width by height, from the pixels on the host to the end of the last kernel, with nothing else on the device.
Median of 3 passes after one that is not counted `[MEASURED]`:

| Picture | Patches | Image tokens | Time | Range | A block of the 30 |
|---|---:|---:|---:|---:|---:|
| 28 × 28 | 4 | 1 | 67.0 ms | 66.7–67.0 | 2.2 ms |
| 252 × 252 | 324 | 81 | 127.4 ms | 125.2–127.6 | 4.2 ms |
| 532 × 532 | 1,444 | 361 | 446.2 ms | 443.0–451.9 | 15 ms |
| 1036 × 784 | 4,144 | 1,036 | 1.52 s | 1.50–1.59 | 51 ms |
| 1036 × 1036 | 5,476 | 1,369 | 2.19 s | 2.19–2.19 | 73 ms |
| 1540 × 868 | 6,820 | 1,705 | 2.97 s | 2.97–2.98 | 99 ms |
| 1540 × 1540 | 12,100 | 3,025 | 6.80 s | 6.78–6.81 | 227 ms |

The last column is the time divided by 30. The smallest pictures pay for reading 3.3 GB of weights; from about 1,400
patches on, a pass runs at 5.6 to 5.9 T multiply-adds a second. The products grow with the patches and the attention with
their square: it is a tenth of the work at 532 × 532 and nearly half at 1540 × 1540. Reading the weights into the device
takes 2.6 to 2.7 s, once `[MEASURED]`.

**The largest pictures are slow for somebody who waits for the first token.** A cap on the size (6.4) is the cheap answer:
half the side is a quarter of the tokens and, from 1540 to 784 pixels, about a sixth of the time `[ESTIMATE]`.

```
vision_encoder --weights <DIR> --time 532x532,1036x1036,1540x1540 --runs 3
```

## 6. What is left before a user can send a picture

In the order I would build it. Decoding a file and the API are in
[spec §9](P6_PIXTRAL_VISION_SPEC.md#9-api-surface-proposal-unchanged-from-the-first-draft) and §11.2 and are not repeated.

### 6.1 Where the image tokens go in a prompt

This was open in the spec. I ran the tokenizer of version 15 in `mistral_common` (commit `4d291430`) on eight
conversations, with a synthetic vocabulary, since only the places matter `[MEASURED-CPU]`:

| Content of the user's message | Between `[INST]` and `[/INST]` |
|---|---|
| picture, text | picture, text |
| **text, picture** | **picture, text** |
| text, text, picture | picture, text, text |
| text, picture, text | as given |
| picture, picture, text | as given |
| text, picture, picture | as given |

- The parts keep their order, with **one exception**: if the last part is a picture and all others are text, the picture
  goes first (`_maybe_put_image_first`).
- Nothing stands between two pictures, or between a picture and a text. Each picture is the run of
  [spec §4.3](P6_PIXTRAL_VISION_SPEC.md#43-tokens), which ends with `[IMG_END]`.
- The rule holds for each message of the conversation, not only for the last.
- Before that, the library merges neighbouring messages of the user, and neighbouring texts, with a separator between them.
  Goldens have to be made through that step too, and with the model's own `tekken.json`.

For Sparkplug: `Rendered` gets a third `Segment`, a picture with its token counts, which expands to its run. The exception
is applied by the template, not by the API. The length is known from the picture's size, so admission counts it before
the encoder has run.

### 6.2 The rows into the prompt

After K01 has looked up a window of the prompt, one more launch writes the encoder's rows over those of the `[IMG]` tokens
in that window, rounded to BF16, which is what K01 writes. It is made only for a window that has a picture; K01 does not
change. The rows are needed until the prefill has passed the picture, and the scratch belongs to the next picture by then:
they are copied to a buffer of their own, 6,144 bytes a token in BF16, 18,585,600 bytes for the largest picture.

Open: **what the MTP drafter reads at these positions.** Its row at a position is made with the embedding of the next
token. Whether that should be the table's row for `[IMG]` or the picture's row, I do not know. A wrong choice costs
accepted drafts, not correct tokens: the model checks every draft.

### 6.3 The prefix cache has to know which picture

**This one gives wrong answers silently if it is forgotten.** The slots, the prefix tree, the RAM tier and the SSD cache
compare token ids. Every picture of the same size has the same ids, `[IMG]` repeated, so a prompt with a second picture
would be given the state of the first.

- Every picture gets an identity: SHA-256 over its preprocessed size and pixels.
- In the engine the history of a slot holds, in place of each `[IMG]`, a number above the vocabulary that stands for that
  digest. A table in the engine gives numbers out, one for each digest, so two pictures cannot share one. The comparisons
  (`common_prefix`, the tree's strips) then need no change. The ids that go to K01 stay `[IMG]`.
- `[IMG_BREAK]` and `[IMG_END]` keep their ids: they lie behind at least one `[IMG]` of their picture.
- Those numbers mean nothing in another process. The key of an SSD strip (`child_key`) therefore takes the digest itself
  for a strip with a picture, under another tag, so that keys of today's text strips do not change.
- The test that matters: two prompts that differ in one picture only, one after the other in the same slot, with the
  answers compared with those of a fresh engine.

### 6.4 The weights in the artifact

- A section of its own, `Vision` (kind 22), with the 276 tensors under their published names, BF16, bytes unchanged:
  3,339,231,232 bytes. `convert` writes it only when asked to, so today's artifacts keep their hashes.
- It goes **behind** the last section that a text server reads, beside the n-gram table. The loader maps, populates and
  registers one range up to the last section served; a text server's range then does not grow.
- By the version rules a reader ignores sections it does not know, so an older server serves such a file as a text model.
  The spec proposed that it refuse the `HAS_VISION` flag; I see no reason to, since its answers to texts are right.
- `serve` gets an option for vision, off by default. With it the plan of memory counts `VisionMemory::of(cfg, max_patches)`
  and the buffers of 6.2 before the KV pool is sized, and prints them. A cap on a picture's size (`max_patches`) caps the
  scratch.
- `open` copies the tensors to the device. Reading them in place from the registered file would save 3.34 GB; whether it
  costs time has not been measured.

The alternative is a second file beside the artifact. It would spare those who have a converted model a new conversion,
but the two files have to be matched, checked and shipped together. I would take the section.

### 6.5 A picture that was seen before

A conversation sends its pictures again with every turn. Three things can answer, from the cheapest on:

1. **The prefix cache** (6.3). If the restored prefix ends behind the picture, neither its rows nor the encoder are needed.
   This is the usual case of a next turn, so the lookup comes first and the encoder runs only for pictures that lie
   beyond the restore point, at least in part.
2. **Rows that were kept**, by the picture's digest, in host memory: a new prompt with a picture already encoded, or a
   prefix that was evicted. 18.6 MB for the largest picture, so 1 GiB holds 57 of them. Least recently used goes first; the
   budget is an option and 0 turns it off. BF16 is enough, since that is what the prompt takes.
3. **The encoder.**

The digest is over pixels, not over the file: the same file sent twice is decoded twice, but two encodings of one picture
that decode alike are found. A second index by the file's bytes can save the decoding if it shows in a profile.

Kept rows have to be bit-equal to fresh ones, or an answer would depend on what the cache holds. They are, because the
encoder gives the same bits every time.

### 6.6 Beside text that is being decoded

A pass is long beside a decode step, 18.7 ms for one stream ([M2_NOTES.md](M2_NOTES.md)), and a kernel that runs cannot be
interrupted. A whole pass between two steps would stop every stream for its full time (§5). It need not be whole:

- **A pass can stop behind any of its 278 launches.** `program` is a list, and what one launch leaves for the next lies in
  the scratch. The engine keeps the list and a position in it. The bits do not depend on where it stops.
- **One tick, one budget.** A prompt that is read while others decode already stops them for a pass of
  `--interleaved-prefill-rows`, about 0.4 s for the default 1,024 rows `[ESTIMATE]`. The launches of the encoder take the
  place of that pass, never a turn beside it, so the longest gap of a stream stays what it is today. While nobody decodes,
  the encoder runs to its end.
- **What a launch costs is known before it runs**: its multiply-adds, from the shapes, over the rate in §2. The engine
  takes launches from the list until the tick's budget is spent.
- **The largest unit is one attention.** Its work grows with the square of the patches: 13.5 ms at 4,144 (§2), and by that
  rate about 115 ms at 12,100, where the gated product takes about 40 ms `[ESTIMATE]`. Heads are independent, so the
  launcher could take a range of them if a smaller budget is wanted; today it takes all.
- **One picture at a time.** The scratch holds one. Pictures wait in the order of their requests, and a prompt with
  several pictures is encoded picture by picture. Between two blocks only the residual is alive, 8,192 bytes a patch; that
  would allow a small picture to pass a large one, if it is ever worth it.
- **Before the prefill of its request, not of others.** A request waits for its pictures in a phase of its own ahead of
  `Prefilling`. It holds its slot, since the lookup of 6.5 has pinned the prefix. Others are read and decode meanwhile.
- **Cancelling** drops the list; what was enqueued ends within the tick. A value that is not finite ends the one request
  (`numeric_fault`), as it does for text; the check is one launch over the adapter's rows and has to be written.

A second stream on the device, beside the decode steps, would need no cutting. But the kernels of both would share the
SMs and the memory, so every step would take longer by an amount nobody controls, and the step's graph was timed alone. I
would not start there.

### 6.7 Order of work

1. The section in the converter and the reader (6.4); then `open` can take its tensors from the artifact.
2. Identity of pictures in the prefix cache (6.3), with tests on the reference backend. It needs no encoder and must be
   there before the first picture is.
3. The rows into the prompt (6.2) and the passes in parts (6.6), first with one request at a time.
4. Template, decoder and API (6.1, spec §9), with goldens of `mistral_common`.
5. Kept rows (6.5).
6. The quality gate: answers about pictures against the published stack. Nothing here says yet that the text model
   answers well about a picture; only that the rows it would be given are right.

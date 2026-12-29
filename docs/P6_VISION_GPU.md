# P6 — the image encoder on the GPU

Status: **`serve --vision` answers questions about pictures.** The encoder runs on the device and is checked on the
published weights (§1 to §5); [§6](#6-a-picture-in-a-prompt) is how a picture gets into a prompt. It is off by default.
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

A server without `--vision` pays nothing: no kernel of the text model changed, none of its launchers calls one of these,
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
| `k_vis_attend` | attention of every patch over every patch, one head a block | 128 queries stay in shared memory as the block visits 64 keys at a time. Groups of eight lanes track the running softmax in registers and share weights by warp shuffle |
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

## 6. A picture in a prompt

What a user can send, the limits and the errors are in [API_AND_CLI.md](API_AND_CLI.md) §6.16. This is how it works inside.
A server without `--vision` runs none of it.

```
request ─ template.rs: [IMG] runs ─ pictures.rs: decode, scale ─ GenerateRequest { prompt, pictures }
engine  ─ mark the prompt (6.3) ─ prefix cache: what is left to read? ─ encoder, in turns (6.6) ─ rows to BF16
        ─ prefill pass: K01, then the picture's rows over those of [IMG] (6.2)
```

### 6.1 Where the image tokens go in a prompt

I ran the tokenizer of version 15 in `mistral_common` (commit `4d291430`) on eight conversations, with a synthetic
vocabulary, since only the places matter `[MEASURED-CPU]`:

| Content of the user's message | Between `[INST]` and `[/INST]` |
|---|---|
| picture, text | picture, text |
| **text, picture** | **picture, text** |
| text, text, picture | picture, text, text |
| text, picture, text | as given |
| picture, picture, text | as given |
| text, picture, picture | as given |

- The parts keep their order, with **one exception**: if the last part is a picture and all others are text, the picture
  goes first (`_maybe_put_image_first`; `picture_first` in `template/mod.rs`).
- Nothing stands between two pictures, or between a picture and a text. Each picture is the run of
  [spec §4.3](P6_PIXTRAL_VISION_SPEC.md#43-tokens), which ends with `[IMG_END]`.
- The rule holds for each message of the conversation, not only for the last.
- Before that, neighbouring messages of the user are merged, and neighbouring texts, with a separator between them.
- **The result of a tool may have pictures as well.** Version 15 takes them there (`_validate_tool_content_chunks`
  lets every kind of part through), and `encode_tool_message` lays the parts of each result out as those of a user's
  message, between `[TOOL_RESULTS]` and `[/TOOL_RESULTS]`, with the same exception. Results are put in the order of
  the calls, and each takes its pictures with it.

`tests/golden/ttok/pictures.jsonl` has 34 conversations with the token ids of the same tokenizer, pictures of many
sizes and ten with results of tools among them, and the server's template has to give the same ones.

`Rendered` has a segment for a picture, with its token counts, which expands to its run. The length is known from the
picture's size, so the context limit counts it before the encoder has run.

### 6.2 The rows into the prompt

After K01 has looked up the tokens of a prefill pass, one more launch for each row of a picture in that pass writes the
encoder's rows over those of its `[IMG]` tokens. That launch is K01 again: it gathers the numbers 0, 1, 2, … from the
picture's rows, which are a table in BF16 like any other, so there is no new kernel. A pass without a picture has no
launch more. The rows wait in a buffer of their own, 6,144 bytes a token, because the encoder's scratch belongs to the
next picture by then.

The encoder's FP32 result is rounded to BF16 on the host. That is also where a value that is not finite is found: it ends
the one request with `numeric_fault`, and none of it has reached the slot.

**What the MTP drafter reads at these positions.** Its row at a position is made with the embedding of the next token.
It gets the picture's row there, as the trunk does, by the same launch. The model's makers do not say which one it was
trained with.
The other choice would be the row that the embedding table has for `[IMG]`. I measured both on eight pictures, with 300 tokens
of answer at most, two drafts a step, and the two choices by turns `[MEASURED]`: of the drafts of one round, 1,140 of 2,213
were accepted with the picture's rows (51.5 %), and 1,130 of 2,233 with the table's (50.6 %). No picture was worse with its
own rows, four were better and four the same. The texts were the same in all 16 comparisons, as they have to be: the
drafter decides how fast an answer comes, not what it says.

### 6.3 The prefix cache knows which picture it is

Every picture of a size has the same token ids, so a prompt with a second picture would be given the state of the first,
and the answer would be wrong without a sign of it.

- A picture is known by its **digest**: BLAKE3 over its size and its pixels as the encoder reads them
  (`PictureInput::new` makes it, so it cannot be that of other pixels).
- In the engine a prompt has a **mark** in place of each `[IMG]`: a number with bit 30 set, above every vocabulary, one for
  each digest and never given twice. A request cannot bring one, since ids outside the vocabulary are refused.
  The slots, the prefix tree and the RAM tier compare histories, and need no change. What goes to the device and to the
  host drafter is `[IMG]` again.
- `[IMG_BREAK]` and `[IMG_END]` keep their ids: they lie behind at least one `[IMG]` of their picture.
- A mark means nothing in another process. On the SSD the key of a strip with a position of a picture is a link of
  another kind, with the digests ([ADR-008](ADRs/ADR-008-ssd-prefix-cache.md)). The key of a strip of text is what it was.
- An engine keeps the numbers of 65,536 pictures. One that has lost its number gets a new one: that costs a computation,
  not a wrong answer.

`crates/sparkplug-ssd-cache/tests/pictures.rs` holds this on the real engine with the reference backend: prompts that
differ in one picture only, one after the other in one slot, over the prefix tree, from the RAM tier, at the same time,
and from the drive after a restart in which the pictures come in another order. Every answer has to have the tokens and the
bits of the log-probabilities of an engine that has served nothing else.
The tests see what they are for `[MEASURED-CPU]`: with one mark for all pictures six of the first eight fail, over the slots, the
tree, the RAM tier and the drive, and with the digests left out of the keys of the drive only the one after a restart does.

### 6.4 The weights in the artifact

- A section of its own, `VISION` (kind 22), with the 276 tensors under their published names, BF16, bytes unchanged:
  3,339,231,232 bytes ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §4.7). `convert` writes it with `--vision`, or adds it to an
  artifact with `--base FILE --vision-from DIR`. An artifact without it has the bytes it always had.
- It lies behind the last section that a text server reads. The loader maps, populates and registers one range up to
  the last section served, so a text server's range does not grow.
- An older server serves such a file as a text model: by the version rules a reader ignores sections it does not know.
- `serve --vision` opens the encoder from the artifact, each tensor against its checksum. The plan of memory counts
  `VisionMemory::of(cfg, max_patches)`, the buffer of 6.2 and the budgets of 6.5 and 6.8 as its part `vision` before the KV
  pool is sized.
  `--vision-max-pixels` caps `max_patches`, and with it the scratch and the time of the largest picture.
- `open` copies the tensors to the device. Reading them in place from the registered file would save 3.34 GB; whether it
  costs time has not been measured.

### 6.5 A picture that was seen before

A conversation sends its pictures again with every turn. If the restored prefix ends behind the picture, neither its rows
nor the encoder are needed: the lookup comes first, and only pictures beyond the restore point are encoded, at least in
part. That is the usual case of a next turn.

A prefix begins again on the grid of the checkpoints, every 64 positions, or at the end of a prompt that was read. So a
new question about a picture finds its state if at least 64 tokens behind the picture are the same as before. A question
right behind it begins inside the picture's last rows, and a prompt that begins otherwise needs all of them. For these the
encoder's rows are kept (`engine/picture_cache.rs`).

- **The key** is all that decides the rows: the digest of 6.3, over the pixels after scaling and their size, the size
  once more by itself, and a digest of the encoder: the description of the model and the checksum of each of the
  encoder's tensors. How a picture is scaled needs no place in it, since the pixels are those the encoder reads.
- **Host memory, not device memory.** On this machine both are the same DRAM, so neither is a shorter way to the GPU.
  The prefill pass reads the rows from the one buffer of 6.2, and a hit copies them there, 8.4 MB for a picture of the
  default size. Device memory would save that copy, but it would have to be allocated at the start, or in the middle
  of a request where it can fail, and a row could only be dropped once no pass in flight reads it. A vector in the
  host's memory comes with its picture and goes when it is pushed out.
- **Nothing that is being read is freed.** No kernel reads what is kept. The buffer of 6.2 is filled again only when
  the prompt it is for has read all of it, or is gone. An entry that is pushed out while it is copied lives until the
  copy is made.
- **The budget** is `--vision-cache-budget`, 256 MiB unless said otherwise. A picture of the default size has 1,369
  rows of 6,144 bytes, 8,411,136 in all, so that is 31 pictures. Of the largest pictures, 18,585,600 bytes each, it is
  14. The least recently used goes first, and a picture that is larger than the whole budget is not kept.
- **A picture used once** leaves the rows that prompts still need in place. A conversation that is read anew needs its pictures
  in the order they were used in. If each new one pushed out the oldest, that would always be the one needed next: of ten
  pictures with room for six, all ten would be encoded again. Now it is four `[MEASURED-CPU]`.
- **A repeated picture** can normally displace any other. With `--vision-cache-next-use`, the engine protects the rows
  needed before its next use in this prompt and all unread pictures of other cache readers. It still evicts the least
  recently used of the rest first. If that leaves too little room, the prompt gets the new rows without caching them.
  This can cost another encoding later, especially with concurrent requests or pictures of different sizes.
- **Two requests with the same new picture** can share an encoding if the rows fit and are kept. A picture
  that is kept passes one that the encoder is at, since it needs no encoder. A new picture is not passed for ever: the
  encoder begins with it beside the first picture that was kept.
- A numeric fault of any request empties this cache. Nobody knows where such a value came from, and the rows of a
  picture that the request has read may be the place.
- `CachePolicy` holds for the rows too. `Bypass` neither looks up nor keeps, so a cold start is one for its pictures
  as well; `UseOnly` looks up and keeps nothing.

The rows are those the encoder makes, bit for bit, because it gives the same bits every time.
`crates/sparkplug-models/tests/pictures.rs` and `crates/sparkplug-ssd-cache/tests/pictures.rs` compare every answer with
that of an engine that has served nothing else, tokens and bits of the log-probabilities.
They see what they are for `[MEASURED-CPU]`: with the pixels left out of the key 7 of the 10 tests over the tiers fail, with
other tokens, and 4 of the 13 over the engine. The buffer filled again while a prompt reads it fails two, and a fault that
does not empty the cache, `Bypass` that looks up, and a new picture that waits for all that are kept one each. The same
build with nothing taken out passes all 23.

### 6.6 Beside text that is being decoded

A pass of the encoder is long beside a decode step, and a kernel that runs cannot be interrupted. So it stops
between its 278 launches: `VisionPass` is the list of them and a position in it, and what one launch leaves for the next
lies in the scratch. The bits do not depend on where it stops.

- **A turn of the encoder takes the place of a prefill pass, never beside it.** While others decode, a prompt that is
  read stops them for a pass of `--interleaved-prefill-rows`. The encoder gets that turn instead, with a budget of
  as many rows, and if prompts wait as well the two take turns. While nobody decodes, it has the budget of a full pass.
- **What a launch costs is known before it runs** (`VisionCall::nanos`): its multiply-adds, from the shapes, over the rate in
  §2. Launches are taken from the list until the budget is spent, and one at least.
  The budget is 150 µs for each row of the pass whose place it takes, 154 ms for 1,024 rows. A pass of 1,024 rows takes
  about twice that (6.7), so there is room for a faster prefill and for an estimate that is wrong. Measured with nothing
  else on the device, four passes each `[MEASURED]`:

  | Picture | Turns | Median | Longest | All turns | In one piece |
  |---|---:|---:|---:|---:|---:|
  | 532 × 532 | 4 | 136 ms | 138 ms | 452 ms | 476 ms |
  | 1036 × 784 | 12 | 134 ms | 146 ms | 1.51 s | 1.52 s |
  | 1036 × 1036 | 16 | 143 ms | 151 ms | 2.17 s | 2.16 s |
- **One picture at a time.** The scratch holds one. Requests take turns, a picture each, so that one with a single picture
  does not wait for all of a long conversation.
- A request holds its slot while it waits, since the lookup has pinned its prefix. The text in front of a picture is read
  meanwhile if it is long enough to be worth a pass; a few rows wait and go with the picture.
- **Cancelling** drops the list; what was enqueued has ended by then.

### 6.7 With the real model

`serve --vision` over the 2.25-bit artifact with the encoder's section, on the DGX Spark, greedy, `reasoning_effort` low.

**Questions** `[MEASURED]`: 24 about 12 pictures, nine drawn for such questions and three photographs, with a pattern for the
right answer written down before the first run: units, months and values of two charts, text, a count and the selected file
in a screenshot, shapes and their colours, a receipt, a clock, two words, an astronaut, a cat, the Earth. 23 answers matched
their pattern. The 24th was right too, by reading it: it began with "Two", and the pattern had a small letter. Clear pictures
and so few questions say that the rows are in the right place. They do not say how well the model sees.

**One picture for another** `[MEASURED]`: two pictures of one size with the same question, five requests in turn in one server.
Each answer had the tokens and every log-probability of the same request without a cache. Then with one slot, two
pictures in front of the same 500 words, a RAM tier and an SSD cache: all but the first request for each picture took 736 of
their 737 tokens from the RAM tier, and after a restart, without that tier, one picture came from the drive and the other,
which had not been saved, was read again. Every answer was again that of a request without a cache.

**A picture whose rows were kept** (6.5) `[MEASURED]`: 21 requests, three questions about each of five pictures and
about two of these together in both orders, with answers of up to 100 tokens. Each had the tokens and every
log-probability of the same request without a cache, those of the five most likely tokens at each place included. For
16 of the 21 the encoder did not run at all: they had 1,483 of the 1,980 tokens compared. Two requests at once with
one new picture had it encoded once. Ten of the later questions were then asked of another process, a program from before
rows were kept, each from nothing: the same 895 tokens and log-probabilities.

**Without `--vision`** `[MEASURED]`: 20 text prompts with answers of up to 256 tokens, from this program and from the one
before rows were kept: the same 4,930 tokens and log-probabilities.

**A picture in the result of a tool** `[MEASURED]`: six questions about a file that a tool has read, each over
`/v1/messages` and over `/v1/responses`, with a pattern for the right answer written down before the first run. All 12
answers matched it.

**The longest wait between two parts of a stream's text** `[MEASURED]`, three runs each, while another request arrives:

| Beside the stream | Longest wait, ms | The next ones, ms |
|---|---|---|
| Nothing | 23.0, 22.5, 22.7 | 22 |
| A prompt of 7,700 tokens | 328.9, 326.9, 326.4 | 293 to 329, one for each pass of 1,024 rows |
| A picture of 1,369 tokens, the largest at the default | 282.3, 286.7, 281.5 | 163 to 171, one for each turn of the encoder |

The longest wait beside a picture is that of the prompt pass that reads its rows. The request with the picture had its first
token after 3.1 s beside the stream; the prompt of 7,700 tokens after 2.5 s.

**The first token** of "What is it?" with nothing else on the machine, five requests each, by turns, nothing from the
cache `[MEASURED]`. The file is decoded, scaled and encoded in this time, and the prompt is read:

| With the question | Image tokens, the breaks included | Milliseconds |
|---|---:|---:|
| No picture | 0 | 66 to 67 |
| A word in a PNG, 420 × 140 pixels | 80 | 241 to 245 |
| A chart in a PNG, 600 × 400 pixels | 345 | 643 to 649 |
| A photograph as JPEG, 3,000 × 3,002 pixels, scaled down to the default size | 1,406 | 2,884 to 2,933 |

**Another question about the same picture**, 20 for each after a first one, with other words right behind the picture
every time and nothing else on the GPU `[MEASURED]`. Milliseconds to the first token, the median and the range. The prefix
cache had all but the last tokens of the picture either way, which is why it alone does not help:

| | Image tokens | `--vision-cache-budget 0`: encoded again | The default: rows kept |
|---|---:|---:|---:|
| The word | 80 | 215 (213 to 218) | 86 (85 to 88) |
| The chart | 345 | 527 (516 to 615) | 95 (93 to 99) |
| The photograph | 1,406 | 2,384 (2,339 to 2,641) | 139 (137 to 171) |

A short question without a picture took 65 to 71 ms in the same runs. What the rest goes to has not been
measured apart: the file is decoded and scaled again for its digest, the rows are copied, and the prompt is longer. Since
these runs the server knows a file that comes again (6.8) and does not decode it. I have not measured the first token again.

### 6.8 How many pictures a request may bring

At first it was 8, counted over the whole conversation. A client sends that with every turn, so a session of an agent was
refused from its ninth picture on. This is what the 8 stood for, and what does it now:

| What | How much | Its limit |
|---|---|---|
| time of the encoder, for the request and in front of others | 2.17 s a picture of the default size `[MEASURED]` (6.6) | `--vision-max-new-pictures`, 100: only pictures that it has to read. Requests take turns |
| time of a core to decode, scale and digest a file | 32.5 ms for 1,036 × 1,036 pixels, 104 ms for the largest that is taken, 4,096 × 4,096 `[MEASURED-CPU]` | the same, before one is decoded: a file that the server has seen is known by a digest of its base64, which takes 0.7 ms |
| host memory of the pictures of requests | 12 bytes a pixel after scaling, 12.9 MB for the default size | `--vision-request-budget`, 512 MiB for all requests together, which the plan of memory counts |
| size of a request | the files in base64 | `--max-body-bytes` |
| positions, and with them KV rows | 1,406 for the default size | the context |

The memory of the encoder does not depend on the number: it has room for one picture.

- **Two places count new pictures.** The server does before it decodes one: files that it has not seen. The engine does when
  it knows which prefix it can restore: pictures behind that whose rows are not kept. The second is what the encoder has to
  read, and the first keeps a request from costing minutes of a core before anybody knows.
- **The default of 100** is more than the 93 pictures of the default size that a context of 131,072 tokens has room for. So
  a conversation with such pictures goes on also where all of its state was lost.
- **Pixels stay in the file** until the encoder wants them (`PictureInput::in_file`). A request has the pixels of its new
  pictures, which the encoder is about to read, as long as they take no more than half of the budget, and the files of the
  others. A picture that is read from its file is held against its digest, so no other pixels can take its place.

The tests grow a conversation of the toy model to 40 pictures, one a turn, over the three endpoints
(`crates/sparkplug-server/tests/pictures.rs`): the encoder reads one picture a turn, with room for all rows, for three and
for none `[MEASURED-CPU]`. A conversation whose state is gone and whose 20 pictures have room for the rows of 12 has 8
encoded again.

**With the real model** `[MEASURED]`: a conversation over `/v1/chat/completions` with the 2.25-bit artifact, greedy, 12 turns, and
with each a new picture of 672 × 672 pixels, a shape in one colour, and the question which. Twice, each time in a server just
started, with nothing else on the GPU. All 24 answers were right, the encoder read one picture a turn, and the prefix cache had
all but one of the tokens of the turn before. Milliseconds to the first token:

| Turn | Tokens of the prompt | From the prefix cache | First run | Second run |
|---:|---:|---:|---:|---:|
| 1 | 641 | 0 | 955 | 951 |
| 2 | 1,272 | 640 | 942 | 944 |
| 8 | 5,058 | 4,426 | 921 | 923 |
| 9 | 5,689 | 5,057 | 942 | 945 |
| 12 | 7,582 | 6,950 | 937 | 930 |

The other turns took 925 to 959, but for the fourth of the second run, 1,051. So the pictures of earlier turns add nothing that
shows. Clear shapes say that each picture is where it belongs, and nothing about how well the model sees.

## 7. What is not known, and not built

- There is no published figure for how well this model answers questions about pictures, and none is claimed here.
- More file formats, and several pictures in the encoder at once.
- The orientation that a camera writes into a JPEG file is not applied: such a picture is seen as it is stored.

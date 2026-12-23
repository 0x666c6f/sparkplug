# P6 — Pixtral vision: the verified contract and the CPU reference

Status: **specification and CPU reference** (IH-260). Branch `feat/vision-reference` off `main@f061b520b8`.
There is no converter change, no server change and no device code: [§11](#11-next-stages) lists them.
Priority: **below the c1 text north star**. Nothing here touches the text decode path ([§12](#12-impact-on-the-text-path)).
Model rule: only checkpoints as their makers published them. The vision weights are unquantized BF16 and stay so.

This document replaces the first draft, which assumed Pixtral-12B (24 layers of width 1,024, patches of 16, a
bicubic resize). The checkpoint Sparkplug serves has a different encoder; every number below is read from it.

## 0. Sources and tags

| Tag | What it means | Revision |
|---|---|---|
| `[HF]` | Files of `mistralai/NemoChonk-Nano-95B-A7B-Preview` on Hugging Face: `params.json`, `consolidated.safetensors.index.json` and the SafeTensors header of `consolidated-00003-of-00004.safetensors`. The repository has no `config.json`. I read all three again for this document | `001e8a39c5a0559a4da5683056bcc5547f0a2a18` (last modified 2026-12-21T09:41:08Z) |
| `[MC]` | `mistralai/mistral-common`, `src/mistral_common/tokens/tokenizers/image.py` | `4d2914305baa80db060b6d294b3799363c1f8341` (2026-12-22; the latest release is v1.13.1) |
| `[MI]` | `mistralai/mistral-inference`, `src/mistral_inference/{vision_encoder,rope,transformer_layers,transformer}.py` | `9eaeb91c17450e09021b6065a1d5cc69876507c8` (2026-06-16, the archive notice; `vision_encoder.py` last changed in `5bcb7596`, 2025-03-20) |
| `[VLLM]` | `vllm-project/vllm`, `vllm/model_executor/models/pixtral.py` | `ac1fe1498142dc2fd0e268b4fc8687f24f314414` |
| `[TF]` | `huggingface/transformers`, `src/transformers/models/mistral3/{modeling,configuration}_mistral3.py` | `fe275240f1d891e3411c1d688cfeb14dab5f3a6e` |
| `[ENGINE]` | The engine `NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark`, `include/nc_vision.h` and `src/kernels/vision_kernels.cu`, as this lane's brief reports them. I did not read these two files | `771f3318552337db2d72003996c1f6b4ac14e70e` |
| `[REPO]` | Read in this tree | `main@f061b520b8` |
| `[MEASURED]` | Run here, on the CPU | this branch |
| `[ESTIMATE]` | Computed from a model, not measured | |
| `[REPORTED]` | Public material that I did not check against a file | |
| `[UNKNOWN]` | No source settles it | |

Two things in the sources do not agree with what this lane was handed, and one does not agree with itself:

1. **The revision of `mistral-inference`.** The brief names `9eaeb91c17450e09021b6d294b3799363c1f8341`. GitHub has no
   such commit: its tail is the tail of the `mistral-common` revision. The head of the repository, which starts with
   the same 17 digits, is `9eaeb91c17450e09021b6065a1d5cc69876507c8`, and that is the one I read.
2. **Which GELU the adapter uses.** `params.json` says `"projector_gelu_tanh_approximate": true` `[HF]`, and
   `[ENGINE]` computes the tanh approximation. None of the three public runtimes reads that field at the revisions
   above: `[MI]` and `[VLLM]` build the adapter with `nn.GELU()`, `[TF]` with `projector_hidden_act = "gelu"`, and
   both are the exact GELU (erf). The two differ by up to 4.73e-4 per value `[MEASURED]`. Which one the checkpoint
   was trained with is `[UNKNOWN]`. The reference implements both behind the field of `params.json`, with the tanh
   approximation as the default for this checkpoint ([§3](#3-forward-pass), step 6; [§13](#13-open-questions)).
3. **Epsilon.** `[MI]` and `[VLLM]` write `eps=1e-5` into every RMSNorm of the encoder and into the norm before the
   merger; `[TF]` takes `text_config.rms_norm_eps` for that norm. `norm_eps` of this checkpoint is `1e-05` `[HF]`, so
   all of them compute the same.

## 1. The encoder of the served checkpoint

The `vision_encoder` block of `params.json` `[HF]`, complete:

| Field | Value | Meaning |
|---|---|---|
| `hidden_size` | 2048 | width of a patch's vector, D |
| `intermediate_size` | 6144 | width inside the feed-forward network, I |
| `num_hidden_layers` | 30 | |
| `num_attention_heads` | 16 | head_dim = 2048 / 16 = **128** |
| `num_channels` | 3 | RGB |
| `patch_size` | 14 | pixels |
| `spatial_merge_size` | 2 | 2 × 2 patches become one image token: 28 pixels a side |
| `mm_projector_id` | `"patch_merge"` | |
| `image_size` | 1540 | the position table reaches 1540 / 14 = 110 patches a side |
| `max_image_size` | 1540 | the preprocessor's limit ([§4](#4-preprocessing)) |
| `rope_theta` | 10000.0 | |
| `add_pre_mm_projector_layer_norm` | true | an RMSNorm between the encoder and the merger |
| `adapter_bias` | false | |
| `projector_gelu_tanh_approximate` | true | see [§0](#0-sources-and-tags), point 2 |
| `image_token_id` | 10 | `[IMG]` |
| `image_break_token_id` | 12 | `[IMG_BREAK]` |
| `image_end_token_id` | 13 | `[IMG_END]` |

From the top level of the same file: `dim` 3072 (the text model's width, T) and `norm_eps` 1e-05.

The three ids are also in the checkpoint's `tekken.json`: `check_real` in `tests/golden/ttok/generate.py` compares that
file's special tokens with a list that has them `[REPO]`.

## 2. Tensors

All **276** tensors are in `consolidated-00003-of-00004.safetensors`, all are **BF16**, and none is a bias `[HF]`. The
index file and the shard's header name the same 276. `{i}` runs from 0 to 29; the 30 layers have the same shapes.

| Tensor | Shape | Count | Bytes each | Bytes |
|---|---|---:|---:|---:|
| `vision_encoder.patch_conv.weight` | [2048, 3, 14, 14] | 1 | 2,408,448 | 2,408,448 |
| `vision_encoder.ln_pre.weight` | [2048] | 1 | 4,096 | 4,096 |
| `vision_encoder.transformer.layers.{i}.attention_norm.weight` | [2048] | 30 | 4,096 | 122,880 |
| `vision_encoder.transformer.layers.{i}.attention.wq.weight` | [2048, 2048] | 30 | 8,388,608 | 251,658,240 |
| `vision_encoder.transformer.layers.{i}.attention.wk.weight` | [2048, 2048] | 30 | 8,388,608 | 251,658,240 |
| `vision_encoder.transformer.layers.{i}.attention.wv.weight` | [2048, 2048] | 30 | 8,388,608 | 251,658,240 |
| `vision_encoder.transformer.layers.{i}.attention.wo.weight` | [2048, 2048] | 30 | 8,388,608 | 251,658,240 |
| `vision_encoder.transformer.layers.{i}.ffn_norm.weight` | [2048] | 30 | 4,096 | 122,880 |
| `vision_encoder.transformer.layers.{i}.feed_forward.w1.weight` | [6144, 2048] | 30 | 25,165,824 | 754,974,720 |
| `vision_encoder.transformer.layers.{i}.feed_forward.w2.weight` | [2048, 6144] | 30 | 25,165,824 | 754,974,720 |
| `vision_encoder.transformer.layers.{i}.feed_forward.w3.weight` | [6144, 2048] | 30 | 25,165,824 | 754,974,720 |
| `pre_mm_projector_norm.weight` | [2048] | 1 | 4,096 | 4,096 |
| `patch_merger.merging_layer.weight` | [2048, 8192] | 1 | 33,554,432 | 33,554,432 |
| `vision_language_adapter.w_in.weight` | [3072, 2048] | 1 | 12,582,912 | 12,582,912 |
| `vision_language_adapter.w_out.weight` | [3072, 3072] | 1 | 18,874,368 | 18,874,368 |
| **Total** | | **276** | | **3,339,231,232** |

One layer is 9 tensors, 54,530,048 values and 109,060,096 bytes; the 30 layers are 3,271,802,880 bytes, 98.0 % of the
total. **1,669,615,616 values, 3,339,231,232 bytes = 3,184.54 MiB = 3,339.23 MB.** That is the 3,339.2 MB which the
study attributes to the vision encoder ([SPEC.md](SPEC.md) §11) `[REPO]`.

`VisionEncoderConfig::tensor_inventory` in `crates/sparkplug-core/src/reference/vision.rs` builds these names and
shapes from the configuration, and a test holds it to 276 tensors and 1,669,615,616 values.

## 3. Forward pass

The order is that of `[MI]`; `[VLLM]` has the same classes for a checkpoint in Mistral's layout. A batch of pictures
is one sequence of patches: picture after picture, each picture row by row. No linear layer has a bias.

1. **Patch convolution.** `Conv2d(3 → D, kernel 14, stride 14, no bias)` on each picture `[3, H, W]` alone. The result
   `[D, H_p, W_p]` (H_p = H / 14, W_p = W / 14) is flattened row by row into `[H_p · W_p, D]`, and the pictures are
   concatenated into `[N, D]`.
2. **`ln_pre`.** RMSNorm over D: `x · rsqrt(mean(x²) + eps) · weight`, eps 1e-5.
3. **30 blocks**, each `x += attention(RMSNorm(x, attention_norm))`, then `x += ffn(RMSNorm(x, ffn_norm))`:
   - `q = h · wqᵀ`, `k = h · wkᵀ`, `v = h · wvᵀ`, split into 16 heads of 128 (value `e` belongs to head `e / 128`).
   - **RoPE in two dimensions** on `q` and `k`, not on `v`. A head has 64 pairs and 64 frequencies
     `f[m] = theta^(−2m / 128)`, m = 0…63. For the patch at (row, col) of its own picture, pair `j` turns by
     `row · f[2j]` for j < 32 and by `col · f[2(j − 32) + 1]` for j ≥ 32: the first half of the pairs sees the row and
     the even frequencies, the second half the column and the odd ones. A pair is two **neighbouring** values:
     `x'[2j] = x[2j]·cos − x[2j+1]·sin`, `x'[2j+1] = x[2j]·sin + x[2j+1]·cos` (`view_as_complex` in `[MI]`). The
     published code builds the table in FP32.
   - Scores `q · k / sqrt(128)`, a softmax per head, the weighted sum of `v`, then `· woᵀ`. **The mask is
     block-diagonal**: a patch attends to every patch of its own picture and to none of another
     (`BlockDiagonalMask.from_seqlens`). There is no causal mask.
   - Feed-forward: `(silu(h · w1ᵀ) · (h · w3ᵀ)) · w2ᵀ`.
4. **`pre_mm_projector_norm`.** RMSNorm over D on all `[N, D]`, before the merger.
5. **Patch merger**, per picture. With s = 2, H_m = H_p / 2 and W_m = W_p / 2, the patches become a `[1, D, H_p, W_p]`
   volume and go through `torch.nn.functional.unfold(kernel_size=2, stride=2)`. For the merged cell (mr, mc) that is one
   vector of 4D values in which the value of channel `c` of the patch at (2·mr + dr, 2·mc + dc) stands at
   **`4c + 2·dr + dc`**: channels first, then the four patches. Cells follow row by row. Then
   `Linear(8192 → 2048, no bias)`.
6. **Adapter.** `h = x · w_inᵀ` (2048 → 3072), GELU, `out = h · w_outᵀ` (3072 → 3072). With the tanh approximation,
   `gelu(u) = 0.5 · u · (1 + tanh(sqrt(2/π) · (u + 0.044715 · u³)))`; exact, `0.5 · u · (1 + erf(u / sqrt 2))`.

The result is `[H_m · W_m summed over the pictures, 3072]`, in the order of the `[IMG]` tokens of the prompt.

A checkpoint converted for `transformers` is not laid out like this: it pairs value `j` with value `j + 64`
(`rotate_half`) and has the rows of `wq` and `wk` reordered to match `[TF]`. The served checkpoint is in Mistral's own
layout, and this document and the reference are for that layout only.

### 3.1 Injection

The prompt has one `[IMG]` per merged cell ([§4.3](#43-tokens)). After the text model's embedding lookup, the row of the
n-th `[IMG]` of the prompt is replaced by row n of the encoder's result. `[IMG_BREAK]` and `[IMG_END]` keep the rows of
the embedding table, and so does every text token (`embed_vision_language_features` in `[MI]`; `[TF]` and `[VLLM]`
select the same positions, those whose id is `image_token_id`). Positions of the text model advance over image tokens
as over any other.

## 4. Preprocessing

All of it is `[MC]`, `image.py`. What a file decodes to is Pillow's business and not specified here.

### 4.1 Colour

`_convert_to_rgb`: a picture in mode RGB without a colour key is taken as it is. Every other picture — RGBA, and RGB
with the colour key of a PNG `tRNS` chunk — is converted to RGBA and pasted onto a **white** RGBA background with its
own alpha as the mask, and the result is converted to RGB. Pillow's paste computes, per channel,
`t = c·a + 255·(255 − a) + 128` and `(t + (t >> 8)) >> 8`, which is `(c·a + 255·(255 − a)) / 255` rounded to nearest.
`composite_rgba_over_white` does the same and equals Pillow 10.2.0 for every colour with every alpha `[MEASURED]`.

### 4.2 Size

`ImageEncoder._image_to_num_tokens`, with `max` = `max_image_size` and `stride` = `patch_size · spatial_merge_size` = 28:

```
ratio = max(h / max, w / max)                     # true division, FP64
if ratio > 1:
    w = max(round(w / ratio), 1)                  # Python's round: a tie goes to the even integer
    h = max(round(h / ratio), 1)
width_tokens  = (w - 1) // stride + 1
height_tokens = (h - 1) // stride + 1
```

The picture is then resized **in one step, from its original size**, to `width_tokens · stride` by
`height_tokens · stride` pixels. The aspect ratio is not kept exactly: each side is rounded up to whole tokens on its
own. A picture inside the limit is only ever enlarged (by up to 27 pixels a side); one beyond it is reduced.

The tie matters: 3080 × 57 has ratio 2 and a height of 28.5, which rounds to 28 and takes one row of tokens; rounding
half up would take two. The `max(…, 1)` matters for 10000 × 1, whose height would round to 0.

### 4.3 Tokens

`ImageEncoder.__call__`: `([IMG] · width_tokens + [IMG_BREAK]) · height_tokens`, and the last token replaced by
`[IMG_END]`. One picture takes

- `width_tokens · height_tokens` `[IMG]`,
- `height_tokens − 1` `[IMG_BREAK]`,
- 1 `[IMG_END]`,
- **`height_tokens · (width_tokens + 1)`** tokens in all.

The count needs the picture's width and height and nothing else, so it is known before the encoder runs.

| Picture (w × h) | Resized to | Patches | Image tokens (w × h) | `[IMG]` | `[IMG_BREAK]` | `[IMG_END]` | Prompt tokens |
|---|---|---:|---|---:|---:|---:|---:|
| 1 × 1 | 28 × 28 | 2 × 2 = 4 | 1 × 1 | 1 | 0 | 1 | 2 |
| 28 × 28 | 28 × 28 | 2 × 2 = 4 | 1 × 1 | 1 | 0 | 1 | 2 |
| 29 × 28 | 56 × 28 | 4 × 2 = 8 | 2 × 1 | 2 | 0 | 1 | 3 |
| 512 × 512 | 532 × 532 | 38 × 38 = 1,444 | 19 × 19 | 361 | 18 | 1 | 380 |
| 640 × 480 | 644 × 504 | 46 × 36 = 1,656 | 23 × 18 | 414 | 17 | 1 | 432 |
| 1024 × 768 | 1036 × 784 | 74 × 56 = 4,144 | 37 × 28 | 1,036 | 27 | 1 | 1,064 |
| 1024 × 1024 | 1036 × 1036 | 74 × 74 = 5,476 | 37 × 37 | 1,369 | 36 | 1 | 1,406 |
| **1540 × 1540** | 1540 × 1540 | 110 × 110 = **12,100** | 55 × 55 | **3,025** | **54** | **1** | **3,080** |
| 1541 × 1541 | 1540 × 1540 | 110 × 110 = 12,100 | 55 × 55 | 3,025 | 54 | 1 | 3,080 |
| 1920 × 1080 | 1540 × 868 | 110 × 62 = 6,820 | 55 × 31 | 1,705 | 30 | 1 | 1,736 |
| 4032 × 3024 | 1540 × 1176 | 110 × 84 = 9,240 | 55 × 42 | 2,310 | 41 | 1 | 2,352 |
| 3080 × 57 | 1540 × 28 | 110 × 2 = 220 | 55 × 1 | 55 | 0 | 1 | 56 |
| 3080 × 113 | 1540 × 56 | 110 × 4 = 440 | 55 × 2 | 110 | 1 | 1 | 112 |
| 10000 × 1 | 1540 × 28 | 110 × 2 = 220 | 55 × 1 | 55 | 0 | 1 | 56 |
| 1 × 10000 | 28 × 1540 | 2 × 110 = 220 | 1 × 55 | 55 | 54 | 1 | 110 |

**No picture takes more than 3,080 tokens**, and none more than 12,100 patches.

`image_token_counts` equals the Python lines above, run with Python's own `round`, for 26,960 sizes for this model and
the same sizes for Pixtral-12B's reported shape (patches of 16, no merger, 1,024 at most); 727 of the 53,920 cases
have a side that lands on a half `[MEASURED]`.

### 4.4 Resize

`transform_image`: `cv2.resize(np.array(rgb, dtype=np.float32), (new_w, new_h), interpolation=cv2.INTER_AREA)`. The
pixels are FP32 in 0…255 before the resize and are not rounded after it. **It is not bicubic.**

`resize_area_f32` is my implementation of what `INTER_AREA` does to an FP32 picture, as I understand OpenCV's rule:

- **No axis grows** (both scale factors ≥ 1): a destination pixel is the average of the source area it covers, the
  pixels at its two ends by the part covered. A source pixel covered by less than 1e-3 of its width is left out and
  not made up for, so a pixel can come out darker by up to 0.4 %.
- **An axis grows**: each destination pixel mixes two neighbouring source pixels per axis by their covered parts. Along
  an axis that grows this is the area average again (a destination pixel covers at most two source pixels, so an
  enlargement by a whole factor repeats pixels). Along an axis that shrinks while the other grows, only two of the
  covered pixels count.
- **The same size**: a copy.

I checked it by hand-worked cases and against a second implementation of the same rule in FP64 (largest difference
4.3e-5 on the scale of 0…255 `[MEASURED]`). I did **not** compare it with an OpenCV build: `cv2` is not installed on
this machine and this lane installs nothing. `[UNKNOWN]`: the difference between `resize_area_f32` and
`cv2.INTER_AREA`, pixel by pixel, on real photographs. Until that is measured, the pixel tensor of a picture that is
resized is not known to be the one `mistral_common` makes. A picture whose sides are already multiples of 28 and at
most 1,540 is not resized and is exact.

### 4.5 Normalization

`normalize`, entirely in FP32: `x = x / float32(255)`, `x -= float32(mean)`, `x /= float32(std)`, then
`(H, W, C) → (C, H, W)`, with

- `DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)`,
- `DATASET_STD = (0.26862954, 0.26130258, 0.27577711)` (RGB; CLIP's).

`normalize_clip_chw` is bit-identical to these lines run with numpy 2.5.5 on four pictures `[MEASURED]`.

## 5. The CPU reference

In `crates/sparkplug-core/src/reference/`, FP32, scalar, no `unsafe`, no new dependency. Nothing in the engine calls it:
it is the oracle for the stages of [§11](#11-next-stages), as `ReferenceBackend` is for the text kernels.

| File | What it has |
|---|---|
| `vision_preprocess.rs` | `VisionPreprocessConfig` (`nemochonk_nano`, `pixtral_12b`), `image_token_counts`, `build_image_tokens`, `composite_rgba_over_white`, `resize_area_f32`, `normalize_clip_chw`, `preprocess_rgb`, `preprocess_rgba` |
| `vision.rs` | `VisionEncoderConfig` (`nemochonk_nano`, `validate`, `tensor_inventory`), `VisionEncoderWeights` (`synthetic`, `validate`), `VisionImageInput`, `patch_embed_conv2d`, `rmsnorm`, `apply_rope_2d`, `multi_image_attention`, `swiglu_ffn`, `patch_unfold_2d`, `patch_merge_2d`, `vision_language_adapter`, `encode_images`, `inject_image_embeddings` |

What its tests hold, all on synthetic seeded weights (an encoder of width 32 with 2 heads of 16, 2 layers, patches of
4 merged 2 by 2, an adapter into 24; pictures of 16 × 8, 8 × 8 and 24 × 16 pixels) `[MEASURED]`:

| Test | Result |
|---|---|
| Token counts by hand for both models: 1 × 1, exact multiples, 1541 × 1541, 10000 × 1, 1 × 10000, ties | equal |
| Token run of a 3 × 2 and a 2 × 3 grid, three pictures in a row | equal |
| White behind transparency: opaque, clear, half, every colour with every alpha | equal |
| Resize: copy, mean of four, repetition, covered parts 3 → 4 and 4 → 3, one colour; normalization | within 1e-4 of 255; the normalization exact |
| RoPE against FP64 one value at a time; lengths kept; rows and columns apart | ≤ 2e-6 up to position 7, ≤ 2e-5 at 109 |
| Two pictures in a batch, the second replaced or removed | the first one's rows identical to the bit |
| The merger's order on a counted tensor | equal |
| The whole encoder against a second implementation in FP64, with either GELU | max abs error ≤ 1e-5 |
| Injection | `[IMG]` rows are the encoder's; all others identical to the bit; a wrong count writes nothing |
| The whole encoder against Python (below) | max abs error **8.93e-7** (tanh), **9.77e-7** (erf); tolerance 1e-5 |

The check in another language is `verify_vision.py`, kept outside the repository with its result: numpy in FP64 after
the PyTorch code of `[MI]` (complex numbers for RoPE, one softmax over the whole sequence with a mask of minus
infinity, `unfold` as a reshape). Twelve of its values and two sums are in the test `the_encoder_agrees_with_python`;
an ignored test writes all 216 for the script to compare. The largest relative error is 2.6e-4, at a value of 0.0016.
[§5.1](#51-what-the-tests-notice) says which mistakes these tests notice.

It is slow by design: a picture of full size is 7.6e13 floating-point operations ([§8](#8-cost)), hours in scalar code
`[ESTIMATE]`. Tests of a device encoder should compare on small shapes and layer by layer.

### 5.1 What the tests notice

To see that a mistake in the reference would be noticed, I made 18 of them, one at a time, and ran the tests of the
two modules on each; the unchanged code passed before the first and after the last `[MEASURED]`. Every one fails at
least one test:

| Mistake | Tests that fail |
|---|---|
| The merger takes the four patches of a cell column by column | the merger's order, FP64, Python |
| The merger puts patches first and channels second | the merger's order, FP64, Python |
| RoPE: rows and columns swapped | both RoPE tests, FP64, Python |
| RoPE: the frequencies in order instead of even for rows and odd for columns | both RoPE tests, FP64, Python |
| RoPE: value `j` paired with value `j + head_dim / 2` | both RoPE tests, FP64, Python |
| RoPE on the values as well | FP64, Python |
| Attention over all pictures of the batch | the mask test, FP64, Python |
| `w1` and `w3` of the feed-forward step swapped | the step by hand, FP64, Python |
| No `ln_pre` | FP64, Python |
| No norm before the merger | FP64, Python |
| Epsilon 100 times too large | the step by hand, FP64, Python |
| The convolution's kernel transposed | the convolution test, FP64, Python |
| Image rows written to `[IMG_BREAK]` too | the injection test |
| A tie rounded away from zero | the tie test |
| No `max(…, 1)` on a scaled side | the tie test, both tables of counts |
| The white background divided without rounding | the transparency test |
| Normalization: divided by the deviation before the mean is taken off | the one-colour test |
| The two GELUs swapped (a difference of 3.7e-4 on the fixture) | the step by hand, FP64, Python |

"FP64" is the comparison with the second implementation inside the tests, "Python" the comparison with
`verify_vision.py`'s values. Three of the mistakes are noticed by these two alone. What they cannot notice is a
misreading of the published code that all three implementations share: against that there is only the reading of
`[MI]` itself, and the golden of [§10](#10-what-is-done-of-the-test-plan), point 8.

## 6. Compared with the other engine

`[ENGINE]` agrees with `params.json` on every dimension: 30 layers, width 2,048, feed-forward 6,144, 16 heads of 128,
patches of 14, a 2 × 2 merger, 1,540 at most, a text width of 3,072, theta 10,000, epsilon 1e-5, the ids 10, 12 and
13, the norm before the merger, the merger's channels-first order, and the tanh GELU.

| | `[ENGINE]` | This reference |
|---|---|---|
| Several pictures | one at a time | one sequence with a block-diagonal mask, as `[MI]`. The two give the same rows: a test holds a picture's rows to the bit whether it is encoded alone or in a batch |
| Decoding, resizing, normalizing | not in the engine: it takes normalized FP32 `[3, H, W]` from a preprocessor outside | `vision_preprocess.rs` has the sizing, the tokens, the white background, the resize and the normalization; not the decoding of a file |
| GELU of the adapter | tanh approximation | either, by `projector_gelu_tanh_approximate`; tanh for this checkpoint |

None of its code is used here: the reference is written from `[HF]`, `[MC]` and `[MI]`.

## 7. Memory

**Weights: 3,339,231,232 bytes** as published (BF16). In FP32, as the reference holds them, 6,678,462,464 bytes.

**Result:** 3,025 rows of 3,072 for one picture of full size: **18,585,600 bytes = 17.72 MiB** in BF16
(37,171,200 bytes in FP32).

**Scratch for one picture of full size** (N = 12,100 patches, M = 3,025 merged cells):

| Buffer | Values | FP32 bytes | BF16 bytes |
|---|---:|---:|---:|
| Pixels `[3, 1540, 1540]` | 7,114,800 | 28,459,200 | — |
| One `[N, 2048]`: the residual, a normed copy, q, k, v, the attention's sum | 24,780,800 | 99,123,200 | 49,561,600 |
| One `[N, 6144]`: `h · w1ᵀ`, `h · w3ᵀ` | 74,342,400 | 297,369,600 | 148,684,800 |
| The merger's input `[M, 8192]` | 24,780,800 | 99,123,200 | 49,561,600 |
| The merger's output `[M, 2048]` | 6,195,200 | 24,780,800 | 12,390,400 |
| The adapter's middle and its result `[M, 3072]`, each | 9,292,800 | 37,171,200 | 18,585,600 |
| Scores of one query row in one head `[N]` | 12,100 | 48,400 | 24,200 |
| Scores of all rows in one head `[N, N]` | 146,410,000 | 585,640,000 | 292,820,000 |
| Scores of all rows in all 16 heads | 2,342,560,000 | 9,370,240,000 | 4,685,120,000 |

- The reference at its peak, in the feed-forward step, holds two `[N, 2048]` and two `[N, 6144]`:
  **793,011,200 bytes** (756.27 MiB) of FP32, beside the pixels and the weights. During attention it holds seven
  `[N, 2048]`: 693,862,400 bytes. It keeps one row of scores at a time.
- A device encoder must not hold the scores of a whole picture: 9.37 GB in FP32. It has to compute them in tiles of
  query rows, or in the manner of flash attention.
- `[ESTIMATE]` A device encoder that keeps activations in FP32, runs the feed-forward step in place over tiles of rows
  and attention over tiles of 256 query rows needs about six `[N, 2048]` (595 MB), one tile of scores
  (256 × 12,100 × 16 × 4 = 198 MB) and the buffers of the merger and the adapter: under 1 GiB beside the weights. For
  1024 × 1024 (N = 5,476) the same plan needs under 0.5 GiB.

So vision costs **3.34 GB resident for the weights, plus up to about 1 GiB while a picture is encoded** `[ESTIMATE]`.
That must not come out of the KV pool without a decision.

## 8. Cost

Floating-point operations (a multiplication and an addition count as two), from the shapes alone `[ESTIMATE]`:

| Step | Formula | 1540 × 1540 (N = 12,100) | 1024 × 1024 → 1036 × 1036 (N = 5,476) |
|---|---|---:|---:|
| Patch convolution | 2 · N · 2048 · 588 | 2.91e10 | 1.32e10 |
| Linear layers of the 30 blocks | 2 · 30 · N · (4 · 2048² + 3 · 2048 · 6144) = 3.27e9 · N | 3.96e13 | 1.79e13 |
| Attention of the 30 blocks: scores and sums | 2 · 30 · 2 · N² · 2048 = 2.46e5 · N² | 3.60e13 | 7.37e12 |
| Merger | 2 · (N / 4) · 2048 · 8192 | 1.02e11 | 4.59e10 |
| Adapter | 2 · (N / 4) · (3072 · 2048 + 3072²) | 9.52e10 | 4.31e10 |
| **Total** | | **7.58e13** | **2.54e13** |
| Share of attention | | 47 % | 29 % |

Attention grows with the square of the patches: it is a tenth of the work at 512 × 512 (N = 1,444, 5.26e12 in all) and
nearly half at full size. A batch of pictures costs the sum of its pictures, since no picture attends to another.

**Time on a GB10 (DGX Spark)** `[ESTIMATE]`. No vision kernel has run on the device, and this tree has no measured
rate for BF16 matrix products of these shapes. The table divides the operations by three assumed sustained rates; it
is arithmetic, not a forecast, until one of the rates is measured.

| Picture | Operations | at 5 TFLOP/s | at 15 TFLOP/s | at 40 TFLOP/s |
|---|---:|---:|---:|---:|
| 1540 × 1540 | 7.58e13 | 15.2 s | 5.1 s | 1.9 s |
| 1024 × 1024 | 2.54e13 | 5.1 s | 1.7 s | 0.63 s |
| 1024 × 768 | 1.79e13 | 3.6 s | 1.2 s | 0.45 s |
| 512 × 512 | 5.26e12 | 1.1 s | 0.35 s | 0.13 s |

The weights are read once per encode (3.34 GB, a few hundredths of a second at the machine's memory bandwidth), so the
encoder is bound by arithmetic and not by bandwidth, unlike a decode step. The first draft of this document quoted
714 ms for the other engine's Pixtral prefill `[REPORTED]`; I do not know for which picture size or what it includes.

After the encoder, the text model still has to **prefill up to 3,080 tokens per picture**. That is the text path's
cost and is not in these tables.

## 9. API surface (proposal, unchanged from the first draft)

Accepted only on an artifact with vision:

```json
{"type":"image_url","image_url":{"url":"data:image/png;base64,....","detail":"auto"}}
```

- `url` must be a `data:` URI (`image/png`, `image/jpeg`, `image/webp`). **http(s) URLs are refused**
  (400 `unsupported_content`): the server fetches nothing.
- Strict base64; a cap on the decoded size (proposed 10 MiB) and on the pixels before the resize (proposed
  4096 × 4096), else 400 `invalid_value`, `param` `messages`.
- At most a configured number of pictures per request (proposed 8). Their tokens ([§4.3](#43-tokens)) count against the
  context **before** admission.
- `detail` is accepted and ignored: this encoder has one mode.
- Pictures only in `user` messages.
- `usage.prompt_tokens` includes image tokens; `prompt_tokens_details.image_tokens` says how many.
- Mistral's own form `{"type":"image","image":"<base64>"}` is accepted too.
- A text-only artifact answers as today (400 `unsupported_content`), and today's tests stay.

## 10. What is done of the test plan

Of the first draft's eight points: 1 (preprocess), 2 (token layout), 3 (RoPE), 4 (attention mask), 5 (encoder forward)
and 6 (adapter and injection) are the tests of [§5](#5-the-cpu-reference). Open:

7. **API**: the parser's accept and refuse matrix of [§9](#9-api-surface-proposal-unchanged-from-the-first-draft).
8. **Goldens against the published code**, which need `mistral_common` with OpenCV, and for the encoder a runtime that
   loads the checkpoint: the pixel tensor and the token ids of a handful of pictures; the encoder's rows for one
   picture, which also settles the GELU.

## 11. Next stages

Line numbers are those of `main@f061b520b8` `[REPO]`. I changed none of these files.

### 11.1 Converter (`crates/sparkplug-format`)

| File | Today | Change |
|---|---|---|
| `src/header.rs:23` `FLAG_HAS_VISION = 16` | defined, set by nothing; `docs/WEIGHT_FORMAT.md:110` calls bit 4 reserved | set when the artifact carries the 276 tensors; a reader that does not know the section must refuse the flag |
| `src/tables.rs:8` `SectionKind` | ends at `Ngram = 21` | add `Vision = 22` |
| `src/convert/inventory.rs:247` `SecKey`, `:834` `tensors` | plans the text tensors; the 276 vision tensors of the served checkpoint are read by nobody | add `SecKey::Vision`; plan the names of [§2](#2-tensors) with their bytes unchanged (BF16, no quantization, no recipe). The list and the shapes are `VisionEncoderConfig::tensor_inventory` |
| `src/convert/inventory.rs:130` `Dims::from_params` | reads the text model's fields | read the `vision_encoder` block into a record of its own; refuse `mm_projector_id` other than `patch_merge`, `adapter_bias: true`, `add_pre_mm_projector_layer_norm: false` and a missing `spatial_merge_size`, which the reference does not implement |
| `src/convert/mod.rs:235` | accounts for left-out tensors of dense and Qwen4 checkpoints only | account for the vision tensors of this checkpoint too: converted, or left out by name when vision is not asked for |
| `src/convert/dense.rs:288` | a dense checkpoint with `vision_encoder` is refused | stays |
| `src/reader.rs`, `src/contents.rs` | no vision section | list it, check its sizes against the configuration, hand out the 276 tensors |
| `docs/WEIGHT_FORMAT.md` (`:110`, `:310`), `docs/SPEC.md` (`:468`, `:706`) | say that the vision encoder is not converted | the section's layout; 3,339,231,232 bytes more in the file |

Vision should be an option of `convert` (off by default) so that today's artifacts and their hashes do not change.
The section must not be in the range that a text-only server makes resident.

### 11.2 Server (`crates/sparkplug-server`) and the request path

| File | Today | Change |
|---|---|---|
| new crate `crates/sparkplug-vision` | absent | decode PNG, JPEG and WebP to RGB or RGBA rows (the only new dependency; fuzz it, cap sizes before decoding), then call `reference::vision_preprocess`. Its golden test compares pixel tensors with `mistral_common` and closes the open question of [§4.4](#44-resize) |
| `src/template/request.rs:29` `Chunk`, `:315` | `image_url` and `image` are refused: `ErrorKind::Unsupported`, "text only" | add `Chunk::Image`, parsed by the rules of §9, only when the served artifact has vision; otherwise today's refusal |
| `src/template/mod.rs:100` `Segment`, `:291` `MistralV15::render` | control tokens and text | add a segment for a picture that expands to the run of [§4.3](#43-tokens). **Where** the run stands relative to the text of its message is `[UNKNOWN]` until a golden of `mistral_common` fixes it |
| `src/template/format.rs:245` | media parts of other chat formats are refused | stays, unless another served model gets vision |
| `src/schema.rs:1025`, `tests/chat.rs:266` | hold the 400 `unsupported_content` | keep for text-only artifacts; add the same requests against an artifact with vision |
| `src/chat.rs:1107` (`prompt_tokens`), `:517` (`prompt_tokens_details`) | count text tokens | count image tokens before admission; add `image_tokens` |
| `sdk/openapi.json:776`, `:1446` | say that images are refused | the new part, its errors and `image_tokens` |
| `tests/golden/ttok/` with `tools/tok_golden.py` and `tests/test_ttok_golden.py` | text goldens of the tokenizer and the template | goldens of prompts with pictures, made with `mistral_common` |
| `crates/sparkplug-core/src/engine/request.rs:17` `GenerateRequest` | `prompt: Vec<TokenId>` only | add the pictures of the request (empty by default): for each, where its `[IMG]` tokens are and the pixels or the encoded rows |
| `crates/sparkplug-core/src/engine/prefill.rs`, `crates/sparkplug-core/src/backend.rs:540` `SpkEmbedGatherArgs` (K01) | the embedding lookup of a prefill window | after the lookup, and only when the request has pictures, write the encoder's rows over the `[IMG]` rows: the contract is `inject_image_embeddings` |
| `crates/sparkplug-core/src/tokenizer.rs:15` `Tokenizer::special` | returns the id of a control token by name | ask it for `[IMG]`, `[IMG_BREAK]` and `[IMG_END]` at start and compare with `params.json`; refuse to serve vision if they differ |

### 11.3 CUDA (`crates/sparkplug-cuda`)

| File | Today | Change |
|---|---|---|
| `kernels/` (new files), `build.rs` | text kernels K01 to K14 and the levers | a vision family, run once per picture at prefill and never inside a decode step: the patch convolution as a matrix product over unfolded patches; RMSNorm; the linear layers on BF16 weights; RoPE in two dimensions folded into the q and k products; attention in tiles with the block-diagonal mask ([§7](#7-memory)); the feed-forward step in tiles; the merger's gather and product; the adapter |
| `crates/sparkplug-cli/src/model.rs:279` `plan_for` | the memory plan of the text model | the vision section resident only when the artifact has it and the server is started for it; its 3.34 GB and the scratch of §7 in the plan |
| `kernels/k01_embed.cu`, `kernels/k10_prefill.cu` | the lookup and the prefill window | a scatter of the encoder's rows over the `[IMG]` rows after the lookup; no branch in the kernel when a request has no picture |
| `src/step_graph.rs` | the decode step's programs | unchanged: the encoder is a graph of its own |
| `tests/` | device against `ReferenceBackend` | each vision kernel against the function of the same name in `reference::vision` on the small shapes of its tests, then `encode_images` end to end. The first run decides the tolerance: BF16 weights and FP32 accumulation should stay near 1e-3 relative `[ESTIMATE]` |

Also to decide there: a cache of encoded pictures keyed by a hash of the file's bytes; whether the encoder's run may be
interleaved with decode steps of other streams (`--interleaved-prefill-rows` covers the text prefill of the 3,080
tokens, not the encoder's own seconds).

## 12. Impact on the text path

Zero, and it has to stay zero. This branch adds two modules that nothing calls and one document. The later stages must
keep: no change to the decode step's programs; no new branch in the embedding kernel when a request has no picture (the
scatter is a launch of its own, made only for requests with pictures); vision weights not resident unless asked for;
the text gates unchanged and their texts identical.

## 13. Open questions

- `[UNKNOWN]` **The GELU of the adapter** ([§0](#0-sources-and-tags), point 2): tanh by `params.json` and `[ENGINE]`,
  exact by `[MI]`, `[VLLM]` and `[TF]`. An encoder golden from a runtime that loads this checkpoint does not settle it
  by itself, since each runtime has one of the two built in; what settles it is Mistral's word or a comparison of
  answers. The difference is at most 4.73e-4 per value before `w_out`.
- `[UNKNOWN]` **The resize against `cv2.INTER_AREA`** ([§4.4](#44-resize)), pixel by pixel on real photographs.
- `[UNKNOWN]` **Where the image tokens stand in a MistralV15 prompt** relative to the text of their message, and
  whether anything separates two pictures, until a golden of `mistral_common` fixes it.
- `[UNKNOWN]` **Decoding**: which Pillow modes and file kinds have to be taken, and how a decoder in Rust differs from
  Pillow's on JPEG (the inverse transform and the chroma upsampling are not bit-exact between libraries).
- `[UNKNOWN]` **Rates on the GB10** for BF16 products of these shapes: every time of [§8](#8-cost) hangs on one.
- Memory: 3.34 GB resident and up to about 1 GiB of scratch ([§7](#7-memory)) against the KV pool.
- Scheduling: an encode of seconds, then a prefill of up to 3,080 tokens per picture, beside streams that decode.
- The decoder is new attack surface: caps before decoding, a fuzzer, no fetch of URLs.
- Pixtral-12B's numbers in `VisionPreprocessConfig::pixtral_12b` are `[REPORTED]`: its `params.json` was not read.

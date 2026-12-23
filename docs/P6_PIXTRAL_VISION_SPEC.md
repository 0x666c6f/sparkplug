# P6 — Pixtral vision: the verified contract and the CPU reference

Status: **specification and CPU reference, checked on the published weights**
([§5.2](#52-on-the-published-weights)).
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
| `[ENGINE]` | The engine `NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark`, `include/nc_vision.h` and `src/kernels/vision_kernels.cu` | `771f3318552337db2d72003996c1f6b4ac14e70e` |
| `[REPO]` | Read in this tree | `main@f061b520b8` |
| `[MEASURED]` | Run here, on the CPU | this branch |
| `[MEASURED-CPU]` | A time of the scalar reference on one core of this machine's processor. It says how long a check takes, and nothing about a device | this branch |
| `[ESTIMATE]` | Computed from a model, not measured | |
| `[REPORTED]` | Public material that I did not check against a file | |
| `[UNKNOWN]` | No source settles it | |

The sources differ on four things. The first is small, the second changes the result, the third concerns batches
only and the fourth changes nothing:

1. **Which GELU the adapter uses.** `params.json` says `"projector_gelu_tanh_approximate": true` `[HF]`, and `[ENGINE]`
   computes the tanh approximation. None of the three public runtimes reads that field at the revisions above: `[MI]`
   and `[VLLM]` build the adapter with `nn.GELU()`, `[TF]` with `projector_hidden_act = "gelu"`, and both are the exact
   GELU (erf). The two functions differ by up to 4.73e-4 per value `[MEASURED]`. On the published weights and seven real
   pictures the adapter's results differ by a relative L2 of 5.6e-5 to 1.4e-4, with a cosine of 1 − 1.6e-9 to 1 − 9.5e-9
   `[MEASURED]`: the size of FP32 rounding in the encoder before it, and a hundredth to a thousandth of what BF16
   arithmetic does to the same rows ([§5.3](#53-the-two-gelus), [§8.2](#82-precision)). Which one the checkpoint was
   trained with is `[UNKNOWN]`. The reference implements both behind the field of `params.json`, with the tanh
   approximation as the default for this checkpoint ([§3](#3-forward-pass), step 6).
2. **The activation of the encoder's feed-forward step in `[TF]`.** `[MI]` and `[VLLM]` compute `silu(h·w1ᵀ)·(h·w3ᵀ)`.
   `[TF]` computes `act(gate)·up` with `vision_config.hidden_act`, whose default is `"gelu"`, and its conversion
   script for this family (`convert_mistral3_weights_to_hf.py`) builds the vision configuration from `params.json`
   without naming an activation: given the `vision_encoder` block of this checkpoint it returns a configuration with
   `hidden_act = "gelu"` `[MEASURED]`. With `"silu"` set by hand, `[TF]` agrees with the reference and with `[MI]` to
   1e-4 at every stage; with its default the adapter's rows are a relative L2 of 0.55 to 0.88 away, at a cosine of
   0.92 to 0.70 (three pictures, [§5.2](#52-on-the-published-weights)) `[MEASURED]`. The reference computes SiLU, as
   the two runtimes that read Mistral's layout do. What a checkpoint converted for `transformers` computes depends on
   the `config.json` it is published with; the checkpoint's repository has none `[HF]`.
3. **The mask in `[MI]`.** `VisionTransformer.forward` builds `BlockDiagonalMask.from_seqlens(...)` and hands it to
   every block, but `TransformerBlock.forward` calls `self.attention.forward(self.attention_norm(x), freqs_cis, cache)`
   without it: attention gets no mask, and the patches of a batch of several pictures attend to each other. Run that
   way, a picture's rows depend on its neighbours in the batch: a picture of 4 patches and one of 440, encoded together,
   came out a relative L2 of 0.92 and 0.28 from their rows alone, and with the mask handed on by a one-line change they
   came out 1.3e-15 and 5.3e-7 from them ([§5.2](#52-on-the-published-weights)) `[MEASURED]`. `[VLLM]` gives attention
   the lengths of the pictures and `[TF]` a block mask, so both keep pictures apart, and so does the reference. One
   picture at a time, all of them compute the same.
4. **Epsilon.** `[MI]` and `[VLLM]` write `eps=1e-5` into every RMSNorm of the encoder and into the norm before the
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
| `projector_gelu_tanh_approximate` | true | see [§0](#0-sources-and-tags), point 1 |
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

I fetched these tensors and nothing else of the checkpoint, by HTTP range requests: in the shard they lie in two
runs, 33,558,528 bytes (the norm before the merger and the merging layer) and 3,305,672,704 bytes (all the others),
3,339,231,232 bytes together `[MEASURED]`. The shard's header, the index file and the bytes agree with the table:
276 names, every shape, every type BF16, no value that is not finite. The example of
[§5.2](#52-on-the-published-weights) makes the same check on whatever directory it is given before it computes.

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
     block-diagonal**: a patch attends to every patch of its own picture and to none of another. `[MI]` builds that
     mask (`BlockDiagonalMask.from_seqlens`) and then does not apply it ([§0](#0-sources-and-tags), point 3); the
     reference applies it. There is no causal mask.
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
4.3e-5 on the scale of 0…255 `[MEASURED]`), then against `cv2.resize` itself (OpenCV 5.1.0, x86-64): 44 resizes, of
noise, of a smooth picture and of four photographs, from 14 × 14 to 4,620 × 3,080, both axes shrinking, both growing
and one of each. **Every FP32 value is the same to the bit** `[MEASURED]` there; that was not run again for this
revision, which was measured on aarch64. A picture whose sides are already multiples of 28 and at most 1,540 is not
resized and is exact on both.

**On aarch64 the last bits differ, and the rule does not** `[MEASURED]`. Against `mistral_common` at `[MC]` with
OpenCV 5.1.0 (the wheel for aarch64, built for NEON) and numpy 2.5.5, on 80 pictures: 36 shapes from 1 × 1 to
10,000 × 1 and 4,620 × 3,080, each once cut from a photograph and once filled with noise, and the 8 pictures of
[§5.2](#52-on-the-published-weights). The normalized pixels are compared, as the encoder reads them:

| Resize | Pictures | Identical to the bit | Values | Values that differ | Largest difference, normalized | The same of 255 |
|---|---:|---:|---:|---:|---:|---:|
| none (a copy) | 8 | 8 | 15,904,224 | 0 | 0 | 0 |
| both axes grow | 26 | 6 | 32,951,520 | 7,063,900 (21.4 %) | 9.54e-7 | 6.7e-5 |
| both shrink | 22 | 2 | 105,557,760 | 28,959,863 (27.4 %) | 9.54e-7 | 6.7e-5 |
| one grows, one shrinks | 16 | 0 | 3,880,800 | 758,361 (19.5 %) | 7.15e-7 | 5.0e-5 |
| the pictures of §5.2 | 8 | 1 | 10,640,448 | 1,976,692 (18.6 %) | 9.54e-7 | 6.7e-5 |

The token runs are equal for all 80. The cause is the fused multiply-add: OpenCV's NEON build computes every `a · w + b`
of the resize as one fused operation, and the reference rounds the product first, as OpenCV's build for x86-64 does.
With the sums of the reference fused the same way (in numpy: the product kept in FP64 and the sum rounded once), all
values of four shrinking resizes are OpenCV's to the bit (11,254,320 values), and all but 4 of 1,477,056 values of four
resizes with an axis that grows `[MEASURED]`. So the two builds of OpenCV give two pixel tensors for one picture, 1e-6
apart. Through the whole encoder that moves the adapter's rows by a relative L2 of 2.4e-6 (two pictures), a tenth of
what FP32 arithmetic moves them by ([§5.2](#52-on-the-published-weights)) `[MEASURED]`. The reference keeps the unfused
sums: they are what the bit-exact comparison on x86-64 was made with.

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
| `vision.rs` | `VisionEncoderConfig` (`nemochonk_nano`, `validate`, `tensor_inventory`), `VisionEncoderWeights` (`synthetic`, `validate`), `VisionImageInput`, `patch_embed_conv2d`, `rmsnorm`, `apply_rope_2d`, `multi_image_attention`, `swiglu_ffn`, `patch_unfold_2d`, `patch_merge_2d`, `vision_language_adapter`, `encode_images`, `encode_images_traced` with `VisionStage`, `inject_image_embeddings` |

`encode_images_traced` is `encode_images` with a function that is shown the rows after the patch convolution, after
`ln_pre`, after every block, after the norm before the merger, after the merging layer and after the adapter: what a
device encoder, or another implementation, is compared with stage by stage.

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
| A traced pass | every stage once and in order; each is to the bit what the step of its name makes of the stage before it; the last is the result |
| The whole encoder against Python (below) | max abs error **8.93e-7** (tanh), **9.77e-7** (erf); tolerance 1e-5 |

The check in another language is `verify_vision.py`, kept outside the repository with its result: numpy in FP64 after
the PyTorch code of `[MI]` (complex numbers for RoPE, one softmax over the whole sequence with a mask of minus
infinity, `unfold` as a reshape). Twelve of its values and two sums are in the test `the_encoder_agrees_with_python`;
the script was given all 216 once. The largest relative error is 2.6e-4, at a value of 0.0016.
[§5.1](#51-what-the-tests-notice) says which mistakes these tests notice.

It is slow by design: 1.1e9 to 1.6e9 multiplications with their additions a second on one core `[MEASURED-CPU]`,
which is twenty to thirty minutes for a picture of 16 by 16 image tokens and seven to ten hours for one of full size
`[ESTIMATE]` ([§8.1](#81-the-cpu-reference-measured)). Tests of a device encoder should compare on small shapes and
stage by stage.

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

### 5.2 On the published weights

Until this revision the reference had met random weights and noise only. Now it has run on the 276 published tensors
and on real pictures, beside the published code. Nothing of this is in the repository but the program that does it:
no weights, no pictures, no golden values.

```
cargo run --release -p sparkplug-format --example vision_reference -- \
    --weights <DIR> [--out <DIR>] [--expect <DIR>] [--tolerance 1e-3] [--layers 1,10,20,30] <PICTURE.ppm>...
```

`--weights` is a checkpoint directory as `convert` opens one (`consolidated*.safetensors`; the vision tensors
alone are enough). The program refuses it unless all 276 names are there with the shapes of
`tensor_inventory`, as BF16, with finite values, and no vision tensor besides them. A picture is a binary PPM, which
is what a decoder returns. Each is preprocessed and encoded alone; the stages of `encode_images_traced`, the pixels
and the tokens are written to `--out` and compared with the files of the same names in `--expect` (FP32 or FP64): the
largest difference of one value and the relative L2 error `|got − want| / |want|` per stage. It fails if a stage is
beyond the tolerance or the adapter's result has nothing to be compared with. `--pixels-only` stops after the
preprocessing and needs no weights.

**The pictures.** Seven for the encoder, of different shapes; the two strips reach row and column 109, the last of
the position table. None is private.

| Picture | What it is | Size | Resized to | Patches | Image tokens | Prompt tokens |
|---|---|---|---|---:|---:|---:|
| `photo_cat` | a photograph, CC0 (`chelsea.png` of scikit-image 0.25.2) | 451 × 300 | 476 × 308 | 34 × 22 = 748 | 17 × 11 = 187 | 198 |
| `photo_astronaut` | a photograph, public domain, NASA (`astronaut.png` of scikit-image 0.25.2) | 512 × 512 | 532 × 532 | 38 × 38 = 1,444 | 19 × 19 = 361 | 380 |
| `screenshot_text` | a window with a menu, a list, text and code, drawn here with Pillow | 640 × 400 | 644 × 420 | 46 × 30 = 1,380 | 23 × 15 = 345 | 360 |
| `chart_sales` | bars and a line with axes, labels and a legend, drawn here with matplotlib | 600 × 400 | 616 × 420 | 44 × 30 = 1,320 | 22 × 15 = 330 | 345 |
| `wide_earth` | a strip across NASA's photograph of the Earth from Apollo 17 (public domain) | 2000 × 90 | 1540 × 84 | 110 × 6 = 660 | 55 × 3 = 165 | 168 |
| `tall_earth` | a strip down the same photograph | 50 × 1800 | 56 × 1540 | 4 × 110 = 440 | 2 × 55 = 110 | 165 |
| `small_eye` | 20 × 20 pixels of the first photograph | 20 × 20 | 28 × 28 | 2 × 2 = 4 | 1 | 2 |

**The oracles**, and how independent each is of the reference:

1. **`mistral_common` at `[MC]`** for the pixels and the tokens: the published preprocessing itself, with OpenCV
   5.1.0, Pillow 13.0.0 and numpy 2.5.5 on aarch64. Nothing of mine is in it. Result: [§4.4](#44-resize); the token
   runs of all 80 pictures are equal, and so are the sizes.
2. **`mistral_inference` at `[MI]`** for the encoder: its classes `VisionTransformer`, `RMSNorm`, `PatchMerger` and
   `VisionLanguageAdapter`, loaded with `load_state_dict(strict=True)` from the same file of 276 tensors and called in
   the order of its `embed_vision_language_features`, on the pixels of `mistral_common`. It shares no code with the
   reference. Two things in that run are not the published code. `xformers`, which it imports for attention, has no
   build for this machine: a stand-in of 20 lines hands the same arguments to
   `torch.nn.functional.scaled_dot_product_attention`, PyTorch's own attention. And the adapter's GELU is switched to
   the tanh approximation for the rows that are compared with the reference's default; the published adapter, with
   the exact GELU, is compared with the reference's other one. PyTorch 2.16.0, CPU. The modules were converted to
   FP64, which leaves `RMSNorm` and RoPE in FP32 (the published code casts there), and once to FP32.
3. **`transformers` 5.27.1** (`PixtralVisionModel` and `Mistral3MultiModalProjector`; the three files are
   byte-identical to `[TF]`), with the tensors renamed and `wq` and `wk` reordered by the functions of its conversion
   script at `[TF]`, in FP64, on the reference's pixels. It is a second code base with another formulation of RoPE
   (`rotate_half` on reordered weights), an attention of its own and a block mask. The configuration is mine, and
   in it `hidden_act = "silu"`: [§0](#0-sources-and-tags), point 2.
4. **A pass of my own in FP64**, written from [§3](#3-forward-pass) with PyTorch's matrix products, on the
   reference's pixels. It shares my reading of the published code with the reference and is no evidence for that
   reading; it is the only one of the four that is FP64 throughout, so it is what rounding is measured against.

**The reference against the published code** (oracle 2 in FP64, with its own preprocessing, so that the last bits of
the pixels are in the difference too): largest difference of one value / relative L2 `[MEASURED]`.

| Picture | After the patch convolution | After block 1 | After block 10 | After block 20 | After block 30 | After the adapter |
|---|---|---|---|---|---|---|
| `photo_cat` | 4.7e-6 / 4.7e-7 | 3.3e-5 / 4.0e-6 | 4.7e-5 / 1.5e-6 | 1.5e-3 / 3.1e-6 | 7.1 / 1.3e-5 | 7.0e-5 / 1.8e-5 |
| `photo_astronaut` | 7.5e-6 / 4.6e-7 | 3.7e-5 / 4.0e-6 | 6.3e-5 / 1.9e-6 | 1.3e-3 / 4.4e-6 | 54 / 3.6e-5 | 2.0e-4 / 2.4e-5 |
| `screenshot_text` | 6.1e-6 / 4.4e-7 | 3.8e-5 / 3.8e-6 | 9.6e-5 / 2.3e-6 | 1.7e-3 / 7.0e-6 | 130 / 5.0e-5 | 3.9e-4 / 6.4e-5 |
| `chart_sales` | 6.4e-6 / 4.5e-7 | 8.6e-5 / 4.2e-6 | 1.2e-4 / 2.2e-6 | 6.1e-4 / 4.9e-6 | 34 / 3.4e-5 | 2.8e-4 / 7.0e-5 |
| `wide_earth` | 4.7e-6 / 4.7e-7 | 2.9e-5 / 3.9e-6 | 4.1e-5 / 1.6e-6 | 5.2e-4 / 3.1e-6 | 1.6 / 9.6e-6 | 3.7e-5 / 1.5e-5 |
| `tall_earth` | 6.5e-6 / 4.3e-7 | 2.2e-5 / 3.5e-6 | 5.7e-5 / 1.8e-6 | 3.8e-3 / 5.7e-6 | 2.5 / 2.2e-5 | 5.7e-5 / 1.8e-5 |
| `small_eye` | 2.1e-6 / 4.6e-7 | 1.8e-5 / 3.9e-6 | 1.4e-5 / 1.4e-6 | 2.5e-5 / 2.0e-6 | 5.8e-3 / 1.6e-6 | 8.9e-7 / 2.0e-6 |
| **worst** | 7.5e-6 / 4.7e-7 | 8.6e-5 / 4.2e-6 | 1.2e-4 / 2.3e-6 | 3.8e-3 / 7.0e-6 | 130 / 5.0e-5 | 3.9e-4 / 7.0e-5 |

The largest differences of one value grow with the values: after block 30 a few values reach 5e4 to 2.9e5
([§8.2](#82-precision)), and FP32 holds those to 0.03 at best.

**All comparisons**, as the worst relative L2 over the pictures `[MEASURED]`:

| Compared | Pictures | After the convolution | After block 1 | After block 10 | After block 20 | After block 30 | After the norm before the merger | After the merger | After the adapter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| The reference against oracle 2 (FP64, its own pixels) | 7 | 4.7e-7 | 4.2e-6 | 2.3e-6 | 7.0e-6 | 5.0e-5 | 8.6e-5 | 6.8e-5 | 7.0e-5 |
| The reference against oracle 3 (FP64) | 7 | 4.6e-7 | 4.2e-6 | 2.3e-6 | 6.8e-6 | 4.8e-5 | 8.3e-5 | 6.5e-5 | 6.7e-5 |
| The reference against oracle 4 (FP64) | 7 | 4.6e-7 | 4.2e-6 | 2.3e-6 | 6.7e-6 | 4.8e-5 | 8.6e-5 | 6.8e-5 | 6.9e-5 |
| Oracle 2 against oracle 3 | 7 | 1.5e-7 | 6.3e-7 | 4.1e-7 | 9.6e-7 | 1.0e-5 | 1.4e-5 | 1.3e-5 | 1.2e-5 |
| Oracle 2 against oracle 4 | 7 | 1.5e-7 | 6.5e-7 | 4.0e-7 | 1.0e-6 | 8.9e-6 | 1.5e-5 | 1.3e-5 | 1.3e-5 |
| Oracle 3 against oracle 4 | 7 | 0 | 1.5e-7 | 1.4e-7 | 5.6e-7 | 3.1e-6 | 1.3e-5 | 8.7e-6 | 9.4e-6 |
| Oracle 2 in FP32 against itself in FP64 | 4 | 4.5e-7 | 1.6e-6 | 1.5e-6 | 5.1e-6 | 2.2e-5 | 7.6e-5 | 6.0e-5 | 6.1e-5 |
| The reference against oracle 2 in FP32 | 4 | 5.8e-7 | 4.2e-6 | 2.1e-6 | 4.4e-6 | 3.8e-5 | 4.3e-5 | 3.1e-5 | 3.4e-5 |
| Oracle 2 on the reference's pixels against oracle 2 on its own | 2 | 1.5e-7 | 5.7e-7 | 2.6e-7 | 7.9e-7 | 5.1e-6 | 3.7e-6 | 2.2e-6 | 2.4e-6 |

The three oracles in FP64 are not at the size of FP64 rounding from each other, because each keeps something of the
published code in FP32: the table of RoPE angles in all three, and the norms in oracle 2. With the angles in FP64,
oracle 4 moves by 7.0e-7 to 4.2e-6 at the adapter (three pictures).

Oracle 2 with a batch of two pictures (`small_eye` and `tall_earth`), against each alone, at the adapter: 0.92 and
0.28 as published, 1.3e-15 and 5.3e-7 with the mask handed to attention ([§0](#0-sources-and-tags), point 3). Oracle
3 with the default activation of its configuration, against itself with SiLU: 3.1e-2 to 3.7e-2 after block 1, 0.20
to 0.79 after block 30 and 0.55 to 0.88 at the adapter (three pictures; [§0](#0-sources-and-tags), point 2).

So the reference computes what both public code bases compute, on the published weights, at every stage that was
compared; what is left is rounding. The published code in FP32 is as far from FP64 as the reference is.

**What these runs do not cover.** A picture of full size (12,100 patches) was not run: the reference would take seven
to ten hours for it ([§8.1](#81-the-cpu-reference-measured)). The largest picture has 1,444 patches. No batch of
several pictures went through the reference on these weights; that a picture's rows are the same alone and in a batch
is held to the bit by a test on the small encoder. The text model was not run: nothing here says what a difference
does to an answer. Decoding a file is still Pillow's and not the reference's.

### 5.3 The two GELUs

The adapter with the tanh approximation against the adapter with the exact GELU, on the same input, the published
weights and the seven pictures `[MEASURED]`. FP64; the reference in FP32 gives the same three digits.

| Picture | Relative L2 of the result | 1 − cosine | Largest difference of one value | Worst image token: relative L2 | Worst image token: 1 − cosine |
|---|---:|---:|---:|---:|---:|
| `photo_cat` | 1.16e-4 | 6.7e-9 | 1.19e-4 | 2.40e-4 | 2.7e-8 |
| `photo_astronaut` | 1.26e-4 | 7.9e-9 | 1.39e-4 | 2.46e-4 | 3.0e-8 |
| `screenshot_text` | 1.39e-4 | 9.5e-9 | 1.18e-4 | 2.47e-4 | 3.0e-8 |
| `chart_sales` | 1.08e-4 | 5.8e-9 | 1.12e-4 | 2.05e-4 | 2.1e-8 |
| `wide_earth` | 7.8e-5 | 3.0e-9 | 1.03e-4 | 1.79e-4 | 1.6e-8 |
| `tall_earth` | 5.6e-5 | 1.6e-9 | 8.3e-5 | 1.10e-4 | 5.3e-9 |
| `small_eye` | 8.3e-5 | 3.1e-9 | 3.6e-5 | 8.3e-5 | 3.1e-9 |

The values are 0.05 to 0.12 in the root mean square. The difference is small because of where the adapter's GELU is
used: what goes into it has a root mean square of 0.10 to 0.19, and there the two functions agree far better than at
their worst point: they differ by 3e-8 at 0.1, 5e-7 at 0.2 and 1.7e-5 at 0.5, and by 4.73e-4 at ±2.70. The
largest value is 5.2, but 99.99 % lie within ±3.

Three sizes to hold it against, all on the same rows `[MEASURED]`:

- FP32 rounding in the encoder moves the adapter's result by 2e-6 to 7e-5 (the table of
  [§5.2](#52-on-the-published-weights)): the same order.
- BF16 arithmetic moves it by 8.7e-3 for the picture of four patches and by 4.8e-2 to 1.4e-1 for the six others
  ([§8.2](#82-precision)): a hundred to a thousand times as much. `[MI]` computes in the BF16 of the file.
- The activation of [§0](#0-sources-and-tags), point 2 moves it by 0.55 to 0.88 (three pictures): another encoder.

So no comparison of encoder rows on a device can tell the two GELUs apart, and a comparison in FP32 on a CPU barely
can. The reference keeps what `params.json` says. I did not run the text model and claim nothing about answers.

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

### 8.1 The CPU reference, measured

The work by the kind of kernel a device needs for it, as multiplications with their additions (half the operations
of the table above). The last column is what `vision_reference` printed for a run `[MEASURED]`; the others are the
same formulas for sizes that were not run `[ESTIMATE]`.

| Kernel family | Launches a picture | 1540 × 1540 (N = 12,100) | 1024 × 1024 (N = 5,476) | 512 × 512 (N = 1,444) | `photo_cat` (N = 748) |
|---|---:|---:|---:|---:|---:|
| Patch convolution, as a product `[N, 588] · [588, 2048]` | 1 | 1.46e10 | 6.59e9 | 1.74e9 | 9.01e8 |
| Product 2048 → 2048 (`wq`, `wk`, `wv`, `wo`) | 120 | 6.09e12 | 2.76e12 | 7.27e11 | 3.77e11 |
| Product 2048 → 6144 (`w1`, `w3`) | 60 | 9.14e12 | 4.13e12 | 1.09e12 | 5.65e11 |
| Product 6144 → 2048 (`w2`) | 30 | 4.57e12 | 2.07e12 | 5.45e11 | 2.82e11 |
| Attention scores `q · k`, 16 heads of 128 | 30 | 9.00e12 | 1.84e12 | 1.28e11 | 3.44e10 |
| Attention sums over `v` | 30 | 9.00e12 | 1.84e12 | 1.28e11 | 3.44e10 |
| Merger: a gather, then `[N/4, 8192] · [8192, 2048]` | 1 | 5.08e10 | 2.30e10 | 6.06e9 | 3.14e9 |
| Adapter: `[N/4, 2048] · [2048, 3072]`, then `[N/4, 3072] · [3072, 3072]` | 2 | 4.76e10 | 2.15e10 | 5.68e9 | 2.94e9 |
| **All products** | | **3.79e13** | **1.27e13** | **2.63e12** | **1.30e12** |
| of which the seven products of the blocks | | 52.2 % | 70.6 % | 89.8 % | 94.2 % |
| of which attention | | 47.5 % | 29.0 % | 9.7 % | 5.3 % |

Work that is not a product, in values handled:

| Kernel family | Launches a picture | 1540 × 1540 | 1024 × 1024 | 512 × 512 | `photo_cat` |
|---|---:|---:|---:|---:|---:|
| RMSNorm over rows of 2,048 | 62 | 1.54e9 | 6.95e8 | 1.83e8 | 9.50e7 |
| RoPE on `q` and on `k` | 60 | 1.49e9 | 6.73e8 | 1.77e8 | 9.19e7 |
| Softmax, in scores (N² for each of 16 heads) | 30 | 7.03e10 | 1.44e10 | 1.00e9 | 2.69e8 |
| SiLU and the product with `h · w3ᵀ` | 30 | 2.23e9 | 1.01e9 | 2.66e8 | 1.38e8 |
| Residual add | 60 | 1.49e9 | 6.73e8 | 1.77e8 | 9.19e7 |
| GELU | 1 | 9.29e6 | 4.21e6 | 1.11e6 | 5.74e5 |

Seven kernels carry it: three shapes of matrix product on BF16 weights (99.4 % of the products that are not
attention), attention in tiles, an RMSNorm, RoPE, and the gated activation. The convolution, the merger and the
adapter are products of the same kind with other shapes and are 0.3 % of the work at full size.

**Time of the reference** on this machine (a DGX Spark: ten Cortex-X925 and ten Cortex-A725 cores), a release build
by rustc 1.100.1, one thread a picture `[MEASURED-CPU]`:

| Picture | Patches | Multiply-adds | Cortex-X925 | Cortex-A725 | Four pictures at once, not pinned |
|---|---:|---:|---:|---:|---:|
| `small_eye` | 4 | 6.58e9 | 5.4 s | 5.7 s | 4.2 s, alone |
| `tall_earth` | 440 | 7.48e11 | 478 s | 676 s | 470 s |
| `wide_earth` | 660 | 1.14e12 | — | — | 940 s |
| `photo_cat` | 748 | 1.30e12 | 908 s | — | 930 s |
| `chart_sales` | 1,320 | 2.39e12 | — | — | 1,815 s |
| `screenshot_text` | 1,380 | 2.50e12 | — | — | 1,880 s |
| `photo_astronaut` | 1,444 | 2.63e12 | — | — | 2,000 s |

These are processor seconds of the process, on a machine that other work was loading, one run each. The two middle
columns are what `vision_reference` prints, pinned to one core. The last column was sampled from outside every ten
seconds, so it is right to about 10 s, and it includes 7 to 9 s for reading the weights. Of `tall_earth`'s 478 s the
30 blocks take 476 s, the convolution 0.4 s, the norm and the merger 1.0 s and the adapter 1.0 s. A dash was not run.

A picture of full size has 3.79e13 multiply-adds: 6.7 to 7.3 hours at the X925's rates (1.57e9 and
1.44e9 a second) and 9.5 at the A725's (1.11e9) `[ESTIMATE]`. It was not run.

### 8.2 Precision

**How large the values get**, in an FP64 pass over the seven pictures of [§5.2](#52-on-the-published-weights)
`[MEASURED]`. Each cell is the range over the pictures; the lowest of the
largest values is always that of the picture of four patches.

| After block | Root mean square of the residual | Largest value of the residual | Median over the dimensions of their root mean square | Largest value inside the feed-forward step, before `w2` | Largest attention score |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.20 to 0.23 | 6.0 to 10.8 | 0.13 to 0.15 | 1.4 to 9.2 | 20 to 37 |
| 10 | 1.11 to 1.17 | 38 to 58 | 0.35 to 0.41 | 5.1 to 6.4 | 3.6 to 11 |
| 20 | 1.65 to 1.87 | 47 to 579 | 0.93 to 1.19 | 20 to 755 | 8.1 to 33 |
| 29 | 6.6 to 8.0 | 264 to 935 | 4.2 to 5.6 | 60 to 612 | 5.2 to 99 |
| 30 | 59 to 3,430 | 1.9e3 to 3.6e5 | 5.5 to 42 | 276 to 6.4e4 | 11 to 313 |

One dimension stands far above the others: by its root mean square, 13 to 115 times the median dimension after
blocks 1 to 29 and 300 to 2,650 times after block 30. For the six larger pictures it is dimension 70 up to block 17,
19 at the latest, then dimension 2021, and after block 30 dimension 484, which that block's feed-forward step writes. The scores of one query row spread over up to 411 in block 30.

What follows for a number format:

- **FP16 cannot hold these values.** Its largest finite value is 65,504. With FP16 between the steps, `photo_cat` and
  `screenshot_text` have infinities after block 30 and no number left at the adapter; `tall_earth`, whose largest
  value is 5.1e4, comes through. The modules of `[MI]` converted to FP16 do the same: for `photo_cat`, 232 infinite
  values after block 30 and 218,112 of the adapter's 574,464 values not a number; for `tall_earth`, all finite and
  1.3e-2 from FP64. It fails on some pictures and not on others `[MEASURED]`.
- **BF16 holds the range with eight bits**: a value of 3.6e5 to the nearest 2,048, a score of 300 to the nearest 2.
- **FP32 holds 3.6e5 to the nearest 0.03.** The differences of single values in the table of
  [§5.2](#52-on-the-published-weights) after block 30 are larger than that because the last blocks amplify what
  comes before them (below), not because of the format.

**What BF16 between the steps costs.** A pass that computes in FP32 and rounds the named results to BF16, which is
what a kernel does that accumulates in FP32 and writes BF16, against the FP64 pass: relative L2 for `photo_cat`
(748 patches), and at the adapter for two more pictures `[MEASURED]`.

| What is rounded | After the convolution | After block 1 | After block 10 | After block 20 | After block 30 | Adapter | Adapter, `tall_earth` | Adapter, `screenshot_text` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nothing: FP32 throughout | 4.5e-7 | 1.5e-6 | 9.2e-7 | 2.1e-6 | 8.4e-6 | 9.3e-6 | 2.2e-5 | 7.8e-5 |
| BF16: every result | 2.3e-3 | 6.5e-3 | 6.3e-3 | 1.3e-2 | 5.9e-2 | 1.0e-1 | 7.9e-2 | 1.5e-1 |
| BF16: every result but the residual | 2.3e-3 | 5.6e-3 | 3.1e-3 | 6.4e-3 | 3.5e-2 | 6.3e-2 | 5.9e-2 | 1.4e-1 |
| BF16: the residual only | 4.5e-7 | 2.8e-3 | 5.5e-3 | 1.2e-2 | 5.1e-2 | 9.6e-2 | 4.1e-2 | 1.1e-1 |
| BF16: the outputs of the norms only | 4.5e-7 | 1.3e-3 | 1.2e-3 | 3.8e-3 | 1.7e-2 | 2.1e-2 | — | — |
| BF16: q, k and v only | 4.5e-7 | 3.7e-4 | 8.4e-4 | 2.5e-3 | 1.8e-2 | 3.4e-2 | 1.0e-2 | 4.5e-2 |
| BF16: the attention's sums only | 4.5e-7 | 1.1e-3 | 5.5e-4 | 1.1e-3 | 8.3e-3 | 1.1e-2 | — | — |
| BF16: the outputs of `wo` and `w2` only | 4.5e-7 | 2.0e-3 | 1.1e-3 | 2.3e-3 | 1.0e-2 | 2.4e-2 | — | — |
| BF16: inside the feed-forward step only | 4.5e-7 | 8.8e-4 | 7.2e-4 | 1.9e-3 | 1.1e-2 | 8.6e-3 | — | — |
| BF16: the pixels only | 1.5e-3 | 4.4e-3 | 1.9e-3 | 2.9e-3 | 3.4e-2 | 3.2e-2 | — | — |
| BF16: the patch convolution's result only | 1.7e-3 | 2.0e-3 | 1.2e-3 | 2.4e-3 | 2.1e-2 | 2.7e-2 | — | — |
| BF16: the merger and the adapter only | 4.5e-7 | 1.5e-6 | 9.2e-7 | 2.1e-6 | 8.4e-6 | 3.2e-3 | — | — |
| FP16: every result | 2.8e-4 | 8.0e-4 | 8.0e-4 | 1.6e-3 | infinite | no number | 1.2e-2 | no number |
| FP16: every result but the residual | 2.8e-4 | 7.1e-4 | 3.8e-4 | 8.0e-4 | infinite | no number | — | — |

A dash is a run that was not made. The scores and the softmax are FP32 in every row.

Three things in it:

1. **No step is sensitive by itself.** Whichever result is rounded, the first block that rounds is 4e-4 to 3e-3 off,
   the size of BF16's eight bits. The norms are no exception, and neither is the feed-forward step with its large
   values. One block alone in BF16, the others in FP32, moves that block's output by 2.3e-3 to 4.2e-3 (twelve of the
   thirty blocks tried, on `photo_cat`).
2. **The last ten blocks amplify.** Between block 20 and the adapter the relative error grows 4 to 16 times, in FP32
   and with every result in BF16, on the three pictures of the table. Rounding the pixels alone to BF16 is 1.5e-3
   after the convolution, 2.9e-3 after block 20, 3.4e-2 after block 30 and 3.2e-2 at the adapter. One block alone in BF16 moves the adapter by 3.4e-3 to 7.8e-2;
   the largest was block 15, the smallest block 26. FP32's own rounding is amplified the same way, from 4.5e-7 after
   the convolution to 9.3e-6 at the adapter: this is a property of the weights, not of BF16.
3. **Keeping the residual in FP32 does not help much**, and no single place carries the loss: each place inside the
   blocks costs 8.6e-3 or more at the adapter by itself. Only the merger and the adapter, which nothing follows, cost
   what they round (3.2e-3).

**The published code in BF16.** `[MI]` loads the tensors with `assign=True` and `dtype=None`, so its modules keep the
file's BF16 and compute in it; `[VLLM]` casts the patches to the type of the convolution's weight. The modules of
`[MI]` in BF16 (PyTorch on the CPU) against the same modules in FP64 `[MEASURED]`:

| Picture | Patches | After the convolution | After block 1 | After block 20 | After block 30 | After the adapter | 1 − cosine at the adapter |
|---|---:|---:|---:|---:|---:|---:|---:|
| `photo_cat` | 748 | 2.3e-3 | 6.7e-3 | 1.5e-2 | 5.2e-2 | 1.2e-1 | 6.5e-3 |
| `photo_astronaut` | 1,444 | 2.3e-3 | 6.8e-3 | 2.0e-2 | 1.2e-1 | 1.4e-1 | 1.0e-2 |
| `screenshot_text` | 1,380 | 2.0e-3 | 6.1e-3 | 1.9e-2 | 1.4e-1 | 1.3e-1 | 8.4e-3 |
| `chart_sales` | 1,320 | 2.3e-3 | 5.4e-3 | 1.8e-2 | 1.1e-1 | 1.1e-1 | 5.8e-3 |
| `wide_earth` | 660 | 2.2e-3 | 7.7e-3 | 1.6e-2 | 3.6e-2 | 4.8e-2 | 1.2e-3 |
| `tall_earth` | 440 | 2.4e-3 | 7.8e-3 | 2.0e-2 | 7.8e-2 | 7.4e-2 | 2.7e-3 |
| `small_eye` | 4 | 2.5e-3 | 7.3e-3 | 1.1e-2 | 5.2e-3 | 8.7e-3 | 3.5e-5 |

These are the sizes of the pass above that rounds every result (1.0e-1, 7.9e-2 and 1.5e-1 for three of the
pictures), from other code.

So the published code, run as it loads this checkpoint, is itself this far from what the weights give in exact
arithmetic, and the tanh or exact GELU ([§5.3](#53-the-two-gelus)) is two to three orders below that. A graphics
processor's BF16 products may round otherwise than PyTorch's on a CPU; none ran. What either does to an answer was not
measured.

**For the device kernels** this gives:

- No FP16 for activations, anywhere in the encoder.
- **Activations in FP32, BF16 weights widened exactly** is the version that can be tested: the reference in FP32 is
  within 7e-5 of the published code in FP64 at the adapter, so a device encoder that differs from the reference only
  in the order of its sums should stay within the 1e-3 of `vision_reference` `[ESTIMATE]`. It costs memory, not
  correctness: the scratch of [§7](#7-memory) is counted in FP32.
- **Activations in BF16** are what `[MI]` computes, and they cannot be held to the reference end to end: for pictures
  of 440 patches or more the adapter's rows would be 5e-2 to 1.5e-1 away with nothing wrong. A tolerance that wide
  lets real errors through. Such a kernel has to be tested step by step, each step on FP32 inputs against the
  reference's function of the same name (a whole block in BF16 cost 4.2e-3 at most on `photo_cat`), and end to end
  only against a bound taken from the tables above.
- Scores and the softmax in FP32 in either case. Rounding the scores alone to BF16 was not tried here.
- I would build the FP32 version first and treat BF16 activations as an optimization to be measured against it. How
  much faster BF16 products are on the GB10 for these shapes is `[UNKNOWN]`: nothing ran on a device.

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
8. **Goldens against the published code.** Done as a measurement, not as files in the tree: the pixel tensors and
   the token ids of 80 pictures against `mistral_common` ([§4.4](#44-resize)) and the encoder's rows of seven pictures
   against `mistral_inference` and `transformers` on the published weights ([§5.2](#52-on-the-published-weights)).
   `vision_reference` repeats the second for whoever has the tensors. It does not settle the GELU
   ([§13](#13-open-questions)). Still open: golden files of pixels and tokens, which need no weights and belong with
   the decoder of [§11.2](#112-server-cratessparkplug-server-and-the-request-path).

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
| `tests/` | device against `ReferenceBackend` | each vision kernel against the function of the same name in `reference::vision` on the small shapes of its tests, then `encode_images_traced` stage by stage. The tolerance depends on where the kernels keep their results ([§8.2](#82-precision)): with activations in FP32 the adapter's rows should stay within 1e-3 relative of the reference `[ESTIMATE]`; with activations in BF16 they are 5e-2 to 1.5e-1 away on the published weights for pictures of 440 patches or more `[MEASURED]`, and only single steps can be held tightly. No FP16 |

Also to decide there: a cache of encoded pictures keyed by a hash of the file's bytes; whether the encoder's run may be
interleaved with decode steps of other streams (`--interleaved-prefill-rows` covers the text prefill of the 3,080
tokens, not the encoder's own seconds).

## 12. Impact on the text path

Zero, and it has to stay zero. This branch adds two modules that nothing calls and one document. The later stages must
keep: no change to the decode step's programs; no new branch in the embedding kernel when a request has no picture (the
scatter is a launch of its own, made only for requests with pictures); vision weights not resident unless asked for;
the text gates unchanged and their texts identical.

## 13. Open questions

- `[UNKNOWN]` **The GELU of the adapter** ([§0](#0-sources-and-tags), point 1): tanh by `params.json` and `[ENGINE]`,
  exact by `[MI]`, `[VLLM]` and `[TF]`. Its size is now measured ([§5.3](#53-the-two-gelus)): a relative L2 of 5.6e-5
  to 1.4e-4 on the adapter's rows, far below what BF16 arithmetic does to them. Which of the two the checkpoint was
  trained with is still unknown, and a run of the encoder cannot say: each runtime has one of the two built in. What
  settles it is Mistral's word. Whether an answer of the text model changes with it was not measured; the text model
  was not run.
- **`transformers` and the feed-forward activation** ([§0](#0-sources-and-tags), point 2): a conversion of this
  checkpoint with the script at `[TF]` computes another encoder unless `hidden_act` is set to `"silu"`. Nobody should
  take an encoder golden from `transformers` without checking that field.
- `[UNKNOWN]` **Where the image tokens stand in a MistralV15 prompt** relative to the text of their message, and
  whether anything separates two pictures, until a golden of `mistral_common` fixes it.
- `[UNKNOWN]` **Decoding**: which Pillow modes and file kinds have to be taken, and how a decoder in Rust differs from
  Pillow's on JPEG (the inverse transform and the chroma upsampling are not bit-exact between libraries).
- `[UNKNOWN]` **Rates on the GB10** for BF16 products of these shapes: every time of [§8](#8-cost) hangs on one.
- Memory: 3.34 GB resident and up to about 1 GiB of scratch ([§7](#7-memory)) against the KV pool.
- Scheduling: an encode of seconds, then a prefill of up to 3,080 tokens per picture, beside streams that decode.
- The decoder is new attack surface: caps before decoding, a fuzzer, no fetch of URLs.
- Pixtral-12B's numbers in `VisionPreprocessConfig::pixtral_12b` are `[REPORTED]`: its `params.json` was not read.

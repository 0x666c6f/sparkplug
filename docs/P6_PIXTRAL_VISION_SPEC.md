# P6 — Pixtral Vision: CPU-first design spec

Status: **spec only** (no code, no build, no weights). Branch `feat/w7-p6-pixtral` off `main@9563432`.
Priority: **below the c1 text north star**. Nothing here may touch the text decode path.
Model rule: only checkpoints as their makers released them (no fine-tune, no re-quant, no download by this lane).

Tags: `[REPO]` read in this tree · `[REPORTED]` public Mistral/HF material, to re-check against the real
`params.json` before code · `[UNKNOWN]` open.

## 1. Stock Pixtral encoder — contract Sparkplug must honour

| Item | Pixtral-12B (2409) `[REPORTED]` | Mistral Small 3.x vision `[REPORTED]` |
|---|---|---|
| Patch size | 16 px | 14 px |
| Encoder | 24 layers, d=1024, 16 heads (head_dim 64), FFN 4096 gated SiLU, RMSNorm pre-norm | same family, check `vision_encoder` block of params.json |
| Positional | **RoPE-2D** on (row, col) patch indices, theta from params.json (10 000 reported) — half of head_dim rotates by row freq, half by col freq | same |
| Max image | 1024×1024 → 64×64 patches | 1540 px reported, `[UNKNOWN]` exact |
| Spatial merge | none | 2×2 patch merger before adapter |
| Adapter | Linear(1024→H) · GELU · Linear(H→H), H = LLM hidden (5120 on 12B) | same + merger |
| Attention mask | block-diagonal per image (images in one request do not see each other) | same |
| Image tokens | one `[IMG]` per patch (post-merge), `[IMG_BREAK]` after each row, `[IMG_END]` after last row | same |

Preprocessing contract (must match `mistral_common` bit-for-bit on token count, ~1e-6 on pixels):
1. Decode → RGB (drop alpha over white? `[UNKNOWN]`: verify mistral_common behaviour).
2. Resize keeping aspect ratio so both sides ≤ max_image_size, then ceil each side to a multiple of patch size (bicubic, as mistral_common).
3. Rescale /255, normalise with CLIP mean/std (0.48145466, 0.4578275, 0.40821073) / (0.26862954, 0.26130258, 0.27577711) `[REPORTED]`.
4. Token count = rows·cols (+ rows for `[IMG_BREAK]`, last one replaced by `[IMG_END]`). This count must be known **before** the encoder runs, so the scheduler can reserve KV pages.

Embedding injection: the LLM's token embedding lookup is replaced, at `[IMG]` positions only, by the adapter outputs (row-major). `[IMG_BREAK]`/`[IMG_END]` keep their normal embeddings. Positions (1D RoPE of the LLM) advance normally across image tokens.

**Gating question first:** the checkpoint Sparkplug serves today (NemoChonk / Mistral family, Tekken tokenizer `[REPO]`) — does it ship a `vision_encoder` block and `[IMG]` ids in `tekken.json`? `[UNKNOWN]`. If not, P6 needs a different *released* checkpoint (Pixtral-12B or Mistral Small 3.x), already on disk — this lane does not download.

**2026-12-23:** the served checkpoint has the ids and vision weights. `[IMG]` is 10, `[IMG_BREAK]` 12 and `[IMG_END]`
13 in its `tekken.json`: `check_real` in `tests/golden/ttok/generate.py` compares that file's special tokens with a list
of them `[REPO]`. The checkpoint's vision encoder takes 3,339.2 MB in the baseline `[STUDY §2.1]` and is not converted
([SPEC.md](SPEC.md) §11). How that encoder is built is not known here ([V2_IDEAS.md](V2_IDEAS.md) §5.4).

## 2. Integration seams `[REPO]`

| Seam | Where | Today | P6 change |
|---|---|---|---|
| Artifact flag | `crates/sparkplug-format/src/header.rs:23` `FLAG_HAS_VISION = 16` | defined, unused anywhere else | set by converter when vision tensors present; loader branches on it |
| Converter | `crates/sparkplug-format/src/convert/inventory.rs:834` (`tensors`) | text tensors; a `vision_encoder` in a dense `params.json` is refused (`dense.rs:288`) | map `vision_encoder.*`, `vision_language_adapter.*` (+ `patch_merger.*`) as a separate tensor group, stock dtype (BF16), no re-quant |
| Tokenizer | `crates/sparkplug-format/src/tekken.rs` (`Tekken`), `toktab.rs` | `special(name)` gives the id of any special token | ask it for `[IMG]`, `[IMG_BREAK]`, `[IMG_END]`; error if absent |
| Request parsing | `crates/sparkplug-server/src/template/request.rs:315` — `image_url`/`image` → `ErrorKind::Unsupported` "text only" | rejected | add `Chunk::Image { … }` to `Content::Chunks` (enum `Content`, l.40; `Message` l.69), only when model has vision; otherwise keep today's 400 |
| Schema / tests | `crates/sparkplug-server/src/schema.rs:1000`, `crates/sparkplug-server/tests/chat.rs:266` | assert 400 `unsupported_content` | keep these tests for text-only models; add mirrored vision-model tests |
| Chat rendering | `crates/sparkplug-server/src/template/mod.rs:291` `MistralV15::render` → `Rendered { segments: Vec<Segment> }` | control tokens and text (`Segment`, l.100) | needs a segment for an image (placeholder) — text path untouched |
| Engine request | `crates/sparkplug-core/src/engine/request.rs:17` `GenerateRequest { prompt: Vec<TokenId>, … }` | tokens only | add `images: Vec<ImageEmbedSlot>` (default empty) = (token offset, n_tokens, encoded tensor handle) |
| Reference math | `crates/sparkplug-core/src/reference/` (`common.rs` `Matrix::load`) | CPU text reference | new `reference/vision.rs`: patch-embed conv, RMSNorm, RoPE-2D, attention, SiLU-FFN, adapter |
| New crate | `crates/sparkplug-vision` (suggested in backlog) | absent | image decode + preprocess + CPU ViT ref; no CUDA dependency |
| CUDA | `crates/sparkplug-cuda` (`step_graph.rs`) | text step graphs | **out of scope** until phase B; vision runs as a separate prefill-only graph, never inside the decode step graph |

## 3. OpenAI-compatible API surface

Accepted part (only on a vision artifact):
```json
{"type":"image_url","image_url":{"url":"data:image/png;base64,....","detail":"auto"}}
```
Rules:
- `url` must be a `data:` URI (`image/png`, `image/jpeg`, `image/webp`). **http(s) URLs rejected** (400 `unsupported_content`): no outbound fetch from the server (SSRF, latency).
- Base64 strict decode; decoded size cap (proposed 10 MiB) and pixel cap (proposed 4096×4096 before resize), else 400 `invalid_request_error` param `messages`.
- Max images per request configurable (`ServerConfig`, proposed default 8); total image tokens counted against context length **before** admission.
- `detail` accepted and ignored (Pixtral has no low/high mode).
- Images only in `user` messages; in system/assistant/tool → 400.
- Text-only artifact: behaviour identical to today (400 `unsupported_content`) — existing tests stay green.
- `usage.prompt_tokens` includes image tokens; add `prompt_tokens_details.image_tokens` (optional).
- Native Mistral form `{"type":"image","image":"<b64>"}` accepted equally (`image` kind is already recognised at l.315).

## 4. CPU reference test plan (zero weights downloaded)

All fixtures synthetic, seeded, tiny (d=32, heads=2, 2 layers, patch=4, image 12×8):
1. **Preprocess**: resize/ceil sizes and token counts vs a table of (W,H)→(rows, cols, n_tokens) computed by hand for both patch 14 and 16, incl. 1×1, extreme aspect, exact multiples.
2. **Token layout**: `[IMG]…[IMG_BREAK]…[IMG_END]` sequence golden for 2×3 grid; multi-image ordering.
3. **RoPE-2D**: compare against a scalar f64 implementation; check rotation invariants (norm preserved, row/col swap symmetry).
4. **Attention mask**: two images in one batch → output of image A unchanged when image B is replaced.
5. **Encoder forward**: random weights, f32 ref vs f64 naive, max abs err ≤ 1e-5.
6. **Adapter + injection**: embeddings at `[IMG]` positions equal adapter output; all other positions bit-identical to text path.
7. **API**: parser accepts/rejects matrix of §3 (data URI, http URL, bad b64, oversized, wrong role, text-only artifact).
8. **Optional golden (later, needs a local released checkpoint already on disk + mistral_common)**: pixel tensor and image-token ids identical to mistral_common for 5 images; encoder output cos ≥ 0.9999 vs HF transformers reference.

Parity gates for merge: (1)–(7) green on CPU; existing text gates unchanged (parity 0 failures, Needle 32K 3/3, identical texts across K/batch/builds).

## 5. Phased plan

- **Phase A — CPU (this spec's next step)**: `sparkplug-vision` crate (decode, preprocess, ViT + adapter reference), parser `Chunk::Image`, `GenerateRequest.images`, converter mapping behind `FLAG_HAS_VISION`. Feature-gated (`--features vision`), off by default.
- **Phase B — CUDA**: patch-embed as GEMM (im2col), RoPE-2D fused into QK, flash-style attention with block-diagonal mask, BF16 GEMMs (stock dtype), adapter GEMMs; separate CUDA graph run once per image at prefill. Target to beat: spark.cu v7 714 ms Pixtral prefill `[REPORTED]`.
- **Phase C — E2E**: embedding-injection in prefill kernel, encoded-image cache keyed by blake3 of bytes (reuse `sparkplug-ssd-cache` hashing?), scheduler admission by image-token count, bench on Spark A only.

**c1 text-path impact: must be zero.** Concretely: no change to the decode step graph, no new branch in the per-token embedding kernel when `images` is empty (injection is a separate scatter after lookup, only launched if non-empty), feature off by default; gate = c1/c4/c8/c16 within noise of `6562d82` numbers (c1 K=2 117.7 tok/s `[MEASURED]`) and binary-identical outputs on text gates.

## 6. Open risks / unknowns

- `[UNKNOWN]` Does the served checkpoint carry vision weights and `[IMG*]` tokens? Decides whether P6 is possible without another released model. (2026-12-23: it does, §1.)
- `[UNKNOWN]` Exact params.json values (patch 14 vs 16, merge, theta, max size, image_token_id) — every number in §1 is `[REPORTED]` until read from the real file.
- `[UNKNOWN]` mistral_common resize kernel details (bicubic variant, antialias, alpha handling) → pixel-level parity risk.
- Memory: encoder ~0.4 B params BF16 ≈ 0.8 GB `[ESTIMATE]` extra resident (2026-12-23: Pixtral's; the served checkpoint's takes 3,339.2 MB in the baseline, §1); acceptable on 128 GB but must not shrink KV pool on Spark B without a decision.
- Image decoding dependency (`image` crate) adds attack surface: fuzz the decoder, cap sizes.
- Chat template: exact placement of image tokens vs text in MistralV15/V13 rendering must match mistral_common golden (extend the corpus `tests/golden/ttok/` of `crates/sparkplug-server/tests/ttok.rs`).
- Scheduling: a 4096-token image prefill inside a c16 batch can spike ITL for other streams → needs chunked prefill policy. (2026-12-23: the engine has one: by default at most 1,024 rows of prompt between two tokens of a stream, `--interleaved-prefill-rows`. It does not cover the encoder's own run.)

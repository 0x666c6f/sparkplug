# ADR-013: EAGLE-3 3-tap drafter, dual-stream MoE ∥ mixer step graphs, L2 load hints, MXFP4-S2 expert scales

**Status:** proposed (2026-12-21). Version 2. An evaluation of three ideas of `spark.cu` v7
(github.com/andginja/spark.cu, MIT, commit `b4737c7`) against sparkplug's step model, and a plan to
integrate them. The CPU halves exist: `crates/sparkplug-eagle3`, `crates/sparkplug-mxfp4s2`,
`crates/sparkplug-dualstream` and `sparkplug_format::image`. Nothing in the engine depends on these
crates, and nothing in this document was measured on a GPU: another worker owned the GB10 while it was
written. Since then `main` has built two of the ideas into the M2 step and measured them on the device,
the load hints (051b4fb) and dual stream (dbc4368, 1a637e5, 5150fc1): [M2_NOTES.md](../M2_NOTES.md) §9.
The hints of K05 and K12 came later (§8.6) and have not run on a GPU.
K08 has kernels for format 22 as well (§8.5), checked on the CPU and by the compiler only.
MXFP4-S2 has still not run on a GPU. The 3-tap drafter has since 2026-12-23
([V2_MTP_DRAFTER.md](../V2_MTP_DRAFTER.md) §9.2). The changes to existing crates are additive:
two tensor roles (`MtpFc3Tap` 0x0075, `MtpTaps` 0x0076), one tensor format (`MXFP4_S2` = 22), a
test-only image writer, and `sparkplug convert --base … --eagle3 …`, which grafts the published drafter
onto an artifact (§2.6).

**Decision of 2026-12-23 (§12): the MTP block that ships in the model's checkpoint is the drafter I develop.
Training a 3-tap EAGLE-3 drafter of my own is set aside.** Everything that loads, grafts, runs and trains a 3-tap
drafter stays in the tree, off unless an artifact carries one. [V2_MTP_DRAFTER.md](../V2_MTP_DRAFTER.md) has the
study of how the MTP block can be improved, and three drafters measured on one model.

Tags as in [SPEC.md](../SPEC.md), plus:

| Tag | Meaning |
|---|---|
| `[ROOFLINE]` | bytes ÷ bandwidth with no launch term: an upper bound on tokens per second |
| `[PUBLISHED: source]` | read from a public document or file, not checked on Spark A |
| `[HF]` | read from the SafeTensors headers of `andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap` at revision `5d434e03`, fetched with HTTP range requests |
| `[FILE]` | read from the published file, downloaded at that revision, whose SHA-256 is the Hub's LFS id (§2.6), on the CPU |
| `[MEASURED-CPU: test]` | the result of a CPU test, as in [ADR-009](ADR-009-tp2-connectx7-gpu-rdma.md): bits and counts, never times. With a date instead of a test: one run that no test repeats |
| `[PTXAS]` | assembled by ptxas / nvcc 13.0.88 for `sm_121a` and read back with cuobjdump on the CPU: what the hardware is asked to do, not how fast it does it |

**Decisions in one paragraph each.**

1. **EAGLE-3 3-tap drafter: adopt it as an optional drafter, measured at K = 3.** The drafter fuses three
   trunk activations into the MTP block's input. The published file's own validation numbers give
   `E[L]` = 2.055 at K = 2 `[ESTIMATE from HF]`, the same as the MTP head's live 2.054 on another prompt
   set. At K = 2 it therefore buys nothing visible, for +0.43% step time. At K = 3 it gives
   **113.3 tok/s** `[ESTIMATE]`, against 111.2 `[ESTIMATE]` for the MTP head at K = 2 with L1–L4, and
   **124.3 tok/s** `[ROOFLINE, 233 GB/s]`. **130 tok/s is above the roofline at the published
   acceptance.** 180+ is a per-category number (format, JSON) or a TP = 2 number, not a one-Spark
   average. (2026-12-23: a published file can still be grafted and measured, and [V2_MTP_DRAFTER.md](../V2_MTP_DRAFTER.md)
   §9 has what one did on this engine. I train none myself: §12.)
2. **Dual-stream MoE ∥ mixer capture: adopt the split, gated, built last.** The routed path of a MoE
   block (router, `latent_down`, experts, `latent_up`) runs on a side stream beside the mixer and the
   shared expert. It forks after the block's first K02 and joins before `shared_w2` (after it since 7b47199, §3.1).
   A CPU validator proves the split race-free on the real buffers and catches every misplaced edge. The gain is at most
   **1.47 ms of a 19.31 ms K = 2 step** `[ROOFLINE]`, about 1.3 ms after L4. An eager prototype measured
   at most 6% per block `[MEASURED: M1_NOTES.md §5.2]`. The L2 hints close the same gap, so the two gains
   do not add.
3. **MXFP4-S2 scales: adopt format 22 for every MXFP4 expert tensor.** The scales are stored as a
   per-row base exponent plus 2-bit deltas, with an exact fallback. This is bit-exact by construction
   (tested on every row, fallbacks included). It saves **86.0 MB / 0.38 ms per K = 2 step** on recipe
   `mxfp4` `[ROOFLINE]`. On W25 only the drafter's experts are MXFP4, so it saves 2.77 MB. The artifact
   grows 31.5 MB per MoE layer.
4. **L2 hints: adopt the helper header and its selection rule.** That is `.L2::256B` on contiguous
   weight streams and evict-first on streams of 4 MiB or more per step. The 528-byte KV-row gather keeps
   32-byte sectors. Every form the generator emits assembles and keeps its hint in SASS `[PTXAS]`. In K03
   and K06 the hints gave +1.6% tok/s, and K13 took them later ([M2_NOTES.md](../M2_NOTES.md) §9, §14).
   Their speed in K05 and K12 is `[UNVERIFIED]`.

## 1. Context

The K = 2 step streams 4,049.7 MB in 526 launches: **19.31 ms**, **111.0 tok/s** at 2.143 tokens per
step and 106.4 at the live 2.054 (positions 0 and 1 accepted 65.01% and 40.40%) `[ESTIMATE, SPEC.md §4.3]`.
L1–L4 bring it to 18.47 ms and 116.0 tok/s `[ESTIMATE, SPEC.md §4.5]`. Of the 19.31 ms, 18.00 ms is
streaming at the practical 225 GB/s and 1.32 ms is launches. 233 GB/s has been measured (232.6 GB/s
`[MEASURED: M1_NOTES.md §5.2]`) and 273 GB/s is the peak. Every idea below either raises tokens per step
(the drafter), removes bytes (MXFP4-S2), or closes part of the 1.9 ms between the step model and the
233 GB/s roofline (dual stream, L2 hints): 19.31 against 17.38 ms `[ROOFLINE]`.

**Measured today**, before any of this: 76.2 tok/s at K = 2 on the bench prompt (temperature 0, 256
tokens) `[MEASURED: commits aff17de, 4ee3d53]`. The kernels do not reach the step model yet. Every
tok/s in this ADR is therefore the step model's: what an idea adds once the kernels do, not a forecast
for today's binary. The GPU gates of §6 are relative, against the same build without the idea.
Since then G-D1's c1 prompt runs at 118.2 tok/s at K = 2, in steps of 17.98 ms `[MEASURED: M2_NOTES.md §1, §9]`.

What `spark.cu` v7 publishes `[PUBLISHED: README.md, commit b4737c7]`:

| Preset | C1 tok/s | What it includes | Mean KL vs BF16 + MXFP4 |
|---|---:|---|---:|
| `v7-lossless`, zero-file (no drafter file) | 98.0 | MXFP4-S2, INT4/FP8 dense, mass-thresholded routing (`k_min` 6, mass 0.94) | — |
| `v7-lossless` + 3-tap drafter | 104.5 (+6.6%) | the same + `eagle3_v7_stock_wild_full3600.safetensors` | 0.03005 |
| "strict" BF16 + MXFP4-S2 k = 10 + 3-tap | — | — | 0.00037 |
| `v7-turbo` | 132.6 (format 174.9, JSON 165.4) | the Blackfrost fine-tune with its own drafter file, 2.25 bpw LDLQ experts, LExI-3, FP8 router, `--mtp 3`, drafter MoE at 8 routes, 65,536-token draft vocabulary, dual stream, 3-tap | 0.44950 (PPL +47.18%) |

Its other claims for the three ideas: "held-out E[L] up to +14.6% overall (+17.0% Math, +20.0%
Multilingual)" for the drafter; for MXFP4-S2, "99.9918% of 564,224 routed expert rows" packable,
"−1.42 ms MTP-3, −1.62 ms M=16, 0.78 GiB VRAM, 0.00000 KL"; and a "race-free" dual-stream fork-join with
`L2::evict_first + L2::256B` weight loads. The dual stream and the hints come without an isolated number.
The 132.6 tok/s point is lossy (GPQA-Diamond 69.19% against 78.28% for BF16 + MXFP4) and runs another
checkpoint; no turbo number is published for the drafter used here. Its expert reduction changes output, like
sparkplug's lever L6 (SPEC.md §4.5), and would have to pass G-Q1 first. The like-for-like reference
number for this ADR is the +6.6% of the drafter at lossless settings.

## 2. The 3-tap EAGLE-3 drafter

### 2.1 What it is

The drafter is sparkplug's MTP block with one more matrix in front. Three activations of the trunk, the
**taps** {2, 20, 39}, are captured for every trunk row the drafter sees:

| Slot | Reference (`model.cu`) | sparkplug buffer |
|---|---|---|
| 0 | `d_normed_` at block 3 (`b40 == tap + 1`), unit-RMS-normalized | `xa` after block 3's K02 read, then `u(·)` |
| 1 | `d_normed_` at block 21, unit-RMS-normalized | `xa` after block 21's K02 read, then `u(·)` |
| 2 | `d_final_hidden_`, verbatim, normalized when concatenated | `fin`, then `u(·)` |

`u(x) = bf16(x · rsqrt(Σx²/d + ε))` with an FP32 sum and no weight. Then
`h_fused = bf16(bf16(fc_3tap · [u(t0), u(t1), u(fin)]) + fin)`, with `fc_3tap` `[3072, 9216]` and two
roundings: the reference's `run_linear` writes BF16, then its `plain_residual_add` adds in FP32. `h_fused`
takes the place of `fin` as the MTP block's hidden input, and the rest of the block is unchanged. The
fusion is a **zero-initialized residual**: with `fc_3tap = 0` the drafter is the MTP drafter bit for bit
(test `a_zero_fusion_matrix_is_the_plain_mtp_drafter_bit_for_bit`).

**Which rows.** Every row the drafter's KV cache receives from the trunk takes `h_fused`: prefill
windows, the first token, and the decode window's K + 1 rows, including the commit row's first draft.
The reference captures the taps on every trunk pass (`cap_e3` in its prefill, verify and batch paths).
Chained drafts (2 … K) feed the block its own output, as today. The reference trained the file with HASS
(K = 5 BPTT, scheduled sampling 0 → 0.25) on 3,598 prompts, 1.84 M tokens `[PUBLISHED: HF model card]`.
The engine does not train; it loads the file. `tools/eagle3_hass_train` (824a96c) is a trainer for such files.

### 2.2 The Hugging Face files, tensor by tensor `[HF]`

There is **no `config.json`** (HTTP 404), so the configuration is the tensor shapes, the metadata block
and the engine's tap constant. There are two files of 25 tensors, payload 219,649,536 B each, F32 tensors
first and then BF16, each group in name order:

| File | Bytes | Header | Trained against (model card; the header's `base_model`) |
|---|---:|---:|---|
| `eagle3_v7_stock_wild_full3600.safetensors` | 219,652,592 | 3,048 | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`NemoChonk-Nano-95B-A7B-Preview`): **the one sparkplug uses** |
| `eagle3_v7_blackfrost_wild_full3600.safetensors` | 219,652,600 | 3,056 | `Blackfrost-Research/…-Preview-Derisked` (`…-Blackfrost-Derisked`): a fine-tune, another checkpoint |

The tensors are `mtp_fc_3tap.weight` BF16 `[3072, 9216]`, `mtp_linear.weight` BF16 `[3072, 6144]` with
its F32 `qscale_weight`, three norms, and the block under `mtp_layers.0.`. The block holds `wq` `[4096,
3072]`, `wk`/`wv` `[256, 3072]` and `wo` `[3072, 4096]`, each with an F32 `qscale_weight`; three more
norms; `gate` `[512, 3072]`; `routed_expert_down_proj` `[768, 3072]`, `routed_expert_norm` `[768]` and
`routed_expert_up_proj` `[3072, 768]`; and the shared expert `w1` `[4096, 3072]` and `w2` `[3072, 4096]`
with their qscales. The routed experts, router biases, indexer, embedding and head are **not in the
file**: they stay the checkpoint's. `crates/sparkplug-eagle3/src/inventory.rs` encodes this. Its
env-gated test (`SPARKPLUG_EAGLE3_HF_HEADERS`) checked both real headers: their length, and every
tensor's name, dtype, shape and byte range.

The metadata (first file): `method` `eagle3_v7_3tap_hass_onpolicy`, `val_alpha` [0.6439, 0.5748, 0.5426,
0.5186, 0.5034], `val_E_L_K3/K4/K5` 2.3272 / 2.5140 / 2.6473. **`val_alpha` past position 1 is not a
chain.** As unconditional rates, K = 3 would give 1 + 0.6439 + 0.5748 + 0.5426 = 2.761. As conditional
rates it would give 1 + 0.6439 + 0.3701 + 0.2008 = 2.215. Neither is 2.3272. This ADR therefore takes
π₁ = α₁ = 0.6439, π₄ = 0.1868 and π₅ = 0.1333 exactly from the `E[L]` increments, and splits
π₂ + π₃ = 0.6833 so that the conditional rates rise geometrically. That gives
**π = [0.6439, 0.4111, 0.2722, 0.1868, 0.1333]** `[ESTIMATE]` and **E[L]₂ = 2.055**.

### 2.3 The reference forward (`forward.rs`)

The CPU forward reproduces the reference's rounding points and sparkplug's MTP block:
`mtp_norm_concat` → `mtp_linear` → attention norms → DSA (16 × 256 query heads over one K and one V
head) → residual → `ffn_norm` / shortcut norm → K05 routing (σ + bias, renormalized × 3.16, ties to the
lower expert) → latent down (FP16) → experts (`h = f16(clamped_relu2(W1 a, 16) · ¼)`, `y = W2 h · w · 4`)
→ latent norm and up → shared expert → `mtp_norm` → head.

What a row attends to is the engine's. K11 stores its K, its V and its indexer key in FP8, with a
power-of-two scale for every 128 values. The attention reads all rows of a context of up to `dsa.topk`
(2,048), and beyond that the 2,048 that the frozen indexer scores highest.

`draft(w, kv, rows, k)` appends the trunk rows to the context and drafts from the last of them, the
commit row. The K − 1 chained passes have KV rows of their own, which never enter the context.

**The engine does the same to the bit** `[MEASURED-CPU: tests/engine.rs]`. The test runs grafted artifacts
in the engine on the reference backend: the plain drafter and the 3-tap one with each fusion format, at
K = 1, 3 and 7. It compares the token, the normalized output and the logits of every draft, also where the
indexer has to choose, and with the 3-tap drafters what K11 stores of every row. So `forward.rs` is what a
CUDA drafter has to match (G-TAP2). Until this test it kept K and V in BF16 and attended to every row: none
of the 477 drafts that the test compares was then the engine's to the bit, and 11 had another token
`[MEASURED-CPU: 2026-12-23]`.

### 2.4 The drafter in a `.splug` artifact (`splug.rs`)

`convert` maps the HF tensors onto the converter's MTP inventory at the recipe's precisions, so the
drafter keeps the format family of the existing MTP block. `Precision::Bf16` keeps every matrix BF16 for
the acceptance A/B of G-TAP3.

| sparkplug tensor | Role | Format | Shape | Bytes | From |
|---|---|---|---|---:|---|
| `mtp.norms` | existing | RAW_BF16 | [6, 3072] | 36,864 | the six norms |
| `mtp.eagle` | existing | INT4G32_T16 | [3072, 6144] | 10,911,744 | `mtp_linear` |
| `mtp.dsa.qkv_proj` | existing | MXFP8_T16 | [4608, 3072] | 14,598,144 | `wq ‖ wk ‖ wv` (qscales applied) |
| `mtp.dsa.o_proj` | existing | MXFP8_T16 | [3072, 4096] | 12,976,128 | `wo` |
| `mtp.moe.gate` | existing | RAW_BF16 | [512, 3072] | 3,145,728 | `gate` |
| `mtp.moe.latent_down` / `latent_up` | existing | MXFP8_T16 | | 2,433,024 each | `routed_expert_down/up_proj` |
| `mtp.moe.latent_norm` | existing | RAW_BF16 | [768] | 1,536 | `routed_expert_norm` |
| `mtp.moe.shared.w1` / `w2` | existing | INT4G32_T16 | | 7,274,496 each | `shared_experts.w1/w2` |
| **`mtp.eagle3.fc_3tap`** | **`MtpFc3Tap` 0x0075** | INT4G32_T16 | [3072, 9216] | **16,367,616** | `mtp_fc_3tap` |
| **`mtp.eagle3.taps`** | **`MtpTaps` 0x0076** | RAW_U32 | [3] | 12 | {2, 20, 39} |

The overlay is 77.5 MB, of which 16.4 MB is new. Three F32 qscales are checked to be powers of two and
then dropped, because the INT4 quantizer derives its own scales: `mtp_linear` and shared `w1`/`w2`.
**Loader rule:** `fc_3tap` is used only when `MtpTaps` is present and equals the taps the trunk captures.
A drafter without it is the plain MTP drafter. Eight integration tests cover the path (G-TAP1, passed):
HF layout → `.splug` (`ImageBuilder`) → reader checks → loader → forward equals the forward on the HF
values bit for bit. The loader refuses wrong taps, missing tensors and wrong formats. MXFP4-S2 drafter
experts change no draft.

**2026-12-23:** a qscale of 0, which the exporter gives to zeros, passes too. The plain MTP drafter has neither
`fc_3tap` nor `MtpTaps`. The loader refuses a drafter with half of the pair, and a tensor that is not as long as its
shape and format make it (`tests/loader.rs`).

### 2.5 Bytes, time and what 130 / 180 tok/s would need (`budget.rs`)

The model reproduces the design point (4,049.7 MB, 526 launches, 19.31 ms, 111.0 tok/s) and L1–L4
(446 launches, 18.47 ms) before it is used. The fusion at K = 2 costs `fc_3tap` once (16,367,616 B: one
pass over the window's rows), 92,160 B of activations for each of the three rows, and four launches
(two captures, the concatenation, the fusion): **+0.084 ms, +0.43%** `[ESTIMATE]`.
Below +0.43% in `E[L]` the drafter is a loss.

Best case on one Spark: W25 trunk, MXFP4-S2 drafter experts, L1–L4, captures folded into K02 (one launch):

| K | E[L] (published π) | MB / step | Launches | `[ESTIMATE]` 225 GB/s + 2.5 µs | `[ROOFLINE]` 233 GB/s | `[ROOFLINE]` 273 GB/s |
|---:|---:|---:|---:|---|---|---|
| 2 | 2.055 | 3,917.6 | 447 | 18.53 ms, 110.9 tok/s | 16.81 ms, 122.2 | 14.35 ms, 143.2 |
| **3** | **2.327** | 4,361.5 | 465 | 20.55 ms, **113.3** | 18.72 ms, **124.3** | 15.98 ms, 145.7 |
| 4 | 2.514 | 4,778.7 | 483 | 22.45 ms, 112.0 | 20.51 ms, 122.6 | 17.50 ms, 143.6 |
| 5 | 2.647 | 5,171.6 | 501 | 24.24 ms, 109.2 | 22.20 ms, 119.3 | 18.94 ms, 139.7 |

For comparison, the MTP head at K = 2 with L1–L4 and the live acceptance gives 111.2 tok/s `[ESTIMATE]`.
**K = 3 peaks.** 130 tok/s at K = 3 needs `E[L]` ≥ 2.433 `[ROOFLINE, 233 GB/s]` (+4.6% over the
published value), or ≥ 2.67 `[ESTIMATE]` (+14.8%). 180 tok/s needs 3.37 `[ROOFLINE, 233 GB/s]`: that is
a high-acceptance category, not an average. At K = 2 even full acceptance stays under 180. With
π_j = 0.9^j at K = 4 (text the drafter almost always predicts) the roofline passes 195. "130–180+ tok/s on one Spark"
therefore means **≈ 113–124 on average with this drafter and these weights, and 130–200 on predictable
categories** `[ROOFLINE]`. A higher average needs a better drafter (G-TAP3 measures what this one does on
sparkplug's trunk), TP = 2 ([ADR-009](ADR-009-tp2-connectx7-gpu-rdma.md)), or lossy levers this ADR
does not propose.

Dual stream and the L2 hints move the 225 GB/s + launches column toward the 233 GB/s column. They do not
move the roofline: the K = 3 roofline stays 124.3 tok/s.

### 2.6 The published file, read, and the graft (`inventory.rs`, `graft.rs`) `[FILE]`

**The file.** `eagle3_v7_stock_wild_full3600.safetensors` at revision `5d434e03` is 219,652,592 B, and
its SHA-256 `1cb5049bc596777fc99827b242103cc43ede27d21d25e21868cd2f6cb067fbab` is the Hub's LFS id. Its
25 tensors are in the published layout (F32 first, then BF16, each group in name order, contiguous from
offset 0). Its metadata is the 16 strings of `fixture::V7_STOCK_METADATA`, exactly: `method`
`eagle3_v7_3tap_hass_onpolicy`, `n_taps` 3, `use_3tap` True, `epoch` 3, `opt_step` 642, the step
weights, `val_alpha` and `val_E_L_K3..K5`. There is no configuration and no vocabulary map: the file
has no `d2t` / `t2d`, no `lm_head` and no embedding, and the inventory refuses a file that does. The
drafter predicts the target's own vocabulary through the frozen head. In sparkplug that head is the MTP
draft head over the shortlist: `MTP_DRAFT_HEAD` row r predicts token `MTP_SHORTLIST_IDS[r]`, and the
loader checks that the ids increase strictly and stay inside the vocabulary. The tap layers are not in
the file either. They are the engine constant `kEagle3Taps = {2, 20, 39}`. The graft writes them into
`mtp.eagle3.taps`: the default on a 40-block NemoChonk-Nano base, or `--eagle3-taps` elsewhere.

**The scales.** All seven F32 `qscale_weight` tensors (2,211,840 scales) are powers of two, and none is
zero. Every scale equals both the reference exporter's `compute_mxfp8_qscale_f32` of its 32 weights'
amax and sparkplug's online MXFP8 exponent of the same weights. Exponents range from 2^-13 to 2^-6,
except the shared expert's `w1`, which reaches down to 2^-69. Only 6.05–6.25% of the BF16 weights lie on
their scale's E4M3 grid. The file is not MXFP8-snapped, so storing its matrices in MXFP8 or INT4 is
lossy (table below).

**Against the checkpoint** (read only). The checkpoint's `params.json` matches
`Eagle3Arch::nemochonk_nano`, and the 24 tensors other than `mtp_fc_3tap` are in the checkpoint under
the same names, dtypes and shapes. The file is a fine-tune of the checkpoint's MTP block. Per tensor,
‖Δ‖ / ‖checkpoint‖ is 0.0001–0.0938 and the cosine is ≥ 0.9955 (≥ 0.9988 for the matrices); 97.9–99.0%
of the scales are unchanged.

**The graft.** `sparkplug convert --base A.splug --eagle3 FILE -o B.splug` writes A with the drafter's
MTP block:

- Every payload section other than `MTP` is copied verbatim. Its BLAKE3 and each tensor's CRC32C are
  checked while it is copied, and a damaged base is refused (exit 3).
- The ten tensors of §2.4 are replaced in their slots: same name, role, layer, format, shape and
  stride. Anything else is refused (exit 7).
- `fc_3tap` and `taps` are appended at the end of the section.
- The frozen MTP tensors are kept: indexer, router biases, draft head, shortlist and routed experts.
- The provenance gains an `eagle3` record: file, size, SHA-256, Hub revision, training metadata and
  scale checks.

Then `verify` re-reads all of B under a temporary name, and the grafted tensors are compared with the
conversion; only then does B get its name, so a graft that fails leaves an existing output as it was. A
drafter with a value that is not finite, or an MXFP8 scale that does not fit its weights
([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §6.4), is refused (exit 7). A plain
drafter (one without `mtp_fc_3tap`) removes the two tensors, and its graft's payload is, digest for
digest, the conversion of the checkpoint holding the drafter's tensors (`tests/graft.rs`, both recipes).

Measured on a base with NemoChonk-Nano's drafter interface: the real MTP shapes and taps, with a
synthetic trunk, a 2,048-token vocabulary and 64-wide routed experts (`tests/real_checkpoint.rs`)
`[MEASURED]`:

| Tensor | Format | max \|stored − HF\| |
|---|---|---:|
| `mtp.norms`, `mtp.moe.gate`, `mtp.moe.latent_norm`, `mtp.eagle3.taps` | RAW | 0 |
| `mtp.eagle` | INT4G32_T16 | 8.25e-2 |
| `mtp.dsa.qkv_proj` / `o_proj` | MXFP8_T16 | 1.56e-2 / 5.47e-2 |
| `mtp.moe.latent_down` / `latent_up` | MXFP8_T16 | 1.56e-2 / 6.25e-2 |
| `mtp.moe.shared.w1` / `w2` | INT4G32_T16 | 3.66e-2 / 0.215 |
| `mtp.eagle3.fc_3tap` | INT4G32_T16 | 2.93e-3 |

On that base (140 MB in, 157 MB out), conversion took 2.0–2.7 s, the write 0.1–0.2 s and the
verification 0.2 s. Through the CLI, including the SHA-256 and the scale checks, the graft took 6.3 s
wall. The loaded drafter equals the HF values put through the converter's quantizers by separate code,
and drafts bit for bit like them. On synthetic rows through a synthetic head (not trunk activations),
the stored formats move the first draft's normalized output to cosine 0.963 against the BF16 values,
and the third draft's token changes. That is a sensitivity check, not an acceptance number
`[MEASURED, synthetic]`. G-TAP3 measures acceptance.

**On `nemochonk-nano.splug`** `[ESTIMATE]`: the output is the base plus 16.4 MB of new tensors, rounded
up to the 2 MiB section alignment; `--dry-run` prints the exact size. The graft reads the base once,
writes the output once and re-reads it from disk to verify it, so it takes about three times the base's
size divided by the disk's bandwidth, plus about 3 s. It needs the output's size free on the output's
file system, and it checks that before writing.

**What the engine does with it.** `HybridArch::from_store` binds `MtpFc3Tap` and `MtpTaps` and refuses
one without the other. A program that drafts captures the taps and feeds the block `h_fused` on every
trunk row (6a232c7, §8.4). Speculation stays lossless: through `sparkplug run`, the K = 2 tokens of a
grafted tiny artifact equal its K = 0 tokens (`tests/eagle3_graft.rs` in `sparkplug-cli`), and in
`tests/engine.rs` the same holds up to K = 7. `--mtp-k` goes up to 7 as well. A request's `x_mtp_k` still
stops at 2.

### 2.7 Acceptance from an exported text (`replay.rs`)

G-TAP3 asks how many tokens a step emits with one drafter and with another. That does not take a run of
the engine for each. A drafter reads the text and the taps of §2.1, and its drafts change neither: the
engine keeps a draft if it is the token that the trunk gives at its position. So one prefill of a text is
enough. `export.rs` writes it down as an `SPK3TAPS` shard, here with raw taps, and that serves every drafter
of the trunk. The plain MTP head reads the last tap alone.

`replay` drafts behind every row of the text with the forward of §2.3, and `walk` takes the engine's steps
through it with any K. **They are the engine's steps** `[MEASURED-CPU: tests/engine.rs]`: for the same four
drafters at K = 2, 3 and 7, on greedy texts and on one drawn with a seed, a replay of the shard gives the
engine's number of steps and its counts of drafts made and kept at every position, without a difference.
A text that ends with a stop token has the same steps as well, but the engine does not see the end coming,
and also counts the drafts beyond it. (2026-12-23: `walk_priced` takes the steps of an engine that picks K itself,
`--k-policy auto`, for a stream that has the program to itself and a draft head without its Q2 screen.
`tests/engine.rs` holds it to such an engine.) With the artifacts of §8.7:

```
cargo run --release -p sparkplug-eagle3 --example replay -- $A/nemochonk-nano.splug \
  $A/nemochonk-nano-eagle3.splug $A/nemochonk-nano-eagle3-fcbf16.splug \
  --shard shard_000000.spk3taps --k 3 --ranks ranks.jsonl
```

It prints the tokens per step at every K, and by how much they beat the first artifact's at the same K and
at K = 2, each with a standard error. The errors come from the differences between blocks of 64 tokens of
the same text. It also counts how often the second candidate of the draft head was right where the first
was not. [V2_SPEC_TREE.md](../V2_SPEC_TREE.md) §7.8 waits for that number before trees are built, and
`--ranks` writes the records that its census reads. (2026-12-23: the rows `≤ K` have the tokens per step with the K
that the engine picks. For texts of `taps_input.py`, `--manifest FILE` gives the replay the lengths of the prompts.)

**One prompt is too short for the 0.43% of G-TAP3** `[ESTIMATE]`. With the published acceptance a K = 2 step
emits 2.055 ± 0.874 tokens. Between two unrelated runs, 0.43% is two standard errors after 161,000 tokens
each, and 1,000 tokens leave ± 2.7%. On one text the error is smaller, by as much as the drafters fail at
the same places. The replay measures how much that is, and its texts can be as long as it takes.

**What it costs** `[ESTIMATE]`. A pass of the real block is 0.30 G multiply-adds, and a thread was seen to do
2 G a second. A replay stops behind the first wrong draft, so a row takes about two passes at K = 3, and
10,000 tokens take some three minutes on 20 idle cores. A decoded drafter takes 17 GB of memory.

**What it does not say.** How long a step takes: that is for the device. What `--mtp-k` leaves to the
engine: its default prices K step by step, and a walk has one K. What the Q2 screen of the draft head (L1)
misses: the replay takes the exact argmax. And a shard has the taps of a prefill, which on a device differ
from a step's by more than the last bits: on a GB10 by 3.4% at layer 20 and 2.6% at layer 39 (relative L2 norm,
the mean of 155 rows of NemoChonk-Nano, up to 31% in one row), with the same best token in every row
`[MEASURED]`. `sparkplug export-taps` writes the shards of the real trunk (§8.4).

**2026-12-23:** `walk_priced` prices K too. What it cannot say is which K the engine picks where other streams share the
program, or where the draft head has its Q2 screen. Since ba361fc the screen says how likely each draft is right, and the
engine goes by that as well. `walk_priced` goes by what became of the drafts before.

## 3. Dual-stream MoE ∥ mixer capture

### 3.1 The split

`crates/sparkplug-dualstream/src/moe.rs` builds the trunk's MoE blocks as `hybrid.rs` emits them. It
gives each launch the byte ranges it reads and writes, over the buffers of `HybridArch::scratch_plan` and
the real `SpkStepCtl` offsets:

| Stream | Launches | Reads | Writes |
|---|---|---|---|
| origin | K02 mixer read ‖ shortcut read | `streams`, `upd` | `streams`, `xa`, **`xb`** |
| *fork* | record on the origin, the side waits | | |
| side | K05 `k_router_gate` → `k_router_select` | `xb`; ctl inputs [0, 256) | `router_logits`, route buffers, `groups`, `ctl.active_routes` [376, 380) (`atomicAdd`) |
| side | K03 `latent_down` → K06 W1 → K06 W2 (no PDL above one row: `spk_launch_alone`) → K06 reduce + latent norm → K03 `latent_up` | `xb` → `lat_a` → `moe_h` → `moe_y` → `lat_out` | `lat_up` |
| origin | mixer (GDP: `wqkv_gate`, K09, `o_proj`; DSA: six launches) | `xa`, state, ctl inputs | `upd`; `ctl.flags_out` [332, 336) (K09 `atomicOr`) |
| origin | K02 FFN read, K03 `shared_w1` | `streams`, `upd`, `xa` | `streams`, `xa`, `shared_h` |
| *join* | record on the side, the origin waits | | |
| origin | K03 `shared_w2`, epilogue `+ lat_up` | `shared_h`, **`lat_up`** | `upd` |

This is the reference's split: fork after `dual_read_rmsnorm`, routed MoE on `gdp_stream_`, join before
the block's write. The reference uses it only for passes of up to 16 rows, and so does this plan:
`Pass::Step` only, never prefill. These are the device kernels CUDA_KERNELS.md §4.1 counts: 14 for a
GDP block with a latent MoE and 17 for a DSA block, 7 of them on the side stream. L4 fuses the gate with
`latent_down` and the reduce with `latent_up`, leaving 5.

**2026-12-23:** K05 reads nothing of the control block here, it only adds to `active_routes`. The mixer reads the inputs
[0, 256), and K09 `ctl.commit_row` [328, 332) as well.

**As built since 7b47199**, the join comes one launch later. `shared_w2` runs before it and leaves FP32 rows in
`shared_y`, and the next K02 adds them to `lat_up` (`SPK_RN_SUM`). `moe.rs` calls that order `Split::DUAL`, and the one
in the table `Split::EPILOGUE`. A step forks at any number of rows, and there can be 32 of them now (`SPK_STEP_ROWS`).

### 3.2 What the validator checks (`validate.rs`)

Since 602b66e the validator is `sparkplug_core::backend::lanes::validate`, which `sparkplug-dualstream` re-exports. On a
device `hybrid.rs` has it check each fork (`Fork::check`), and runs the one-stream order if it refuses (d24e95d).

The validator works over ops in issue order, the way stream capture builds the graph:

- **Capture structure.** A stream other than the origin must wait on an event recorded inside the
  capture before it does anything. Otherwise its work runs outside the graph and its records bind
  nothing (`Uncaptured`, `WaitBeforeRecord`). Every stream's last op must reach the origin's last op
  (`Unjoined`, which is CUDA's `cudaErrorStreamCaptureUnjoined`).
- **Data.** Happens-before is stream order plus record → wait. Two unordered launches touching
  overlapping bytes, at least one of them writing, are a RAW, WAR or WAW hazard, reported with the
  bytes. A race-free capture computes what serial execution in issue order computes. That is why the
  CPU reference backend, which runs in issue order, stays the parity oracle for the dual-stream graph.
- **PDL.** A programmatic launch after a cross-stream wait gets a full dependency from the other
  stream. That is two per block: the router after the fork and `shared_w2` after the join (as built, the next
  K02). How capture treats mixed programmatic and event in-edges is `[UNVERIFIED]` on CUDA 13, so these are warnings.

**2026-12-23:** the validator takes the form of a program for granted. A node that is launched twice, or a range
with its ends the wrong way round, can hide a race from it. `check` in `sparkplug-dualstream` looks at the form
first (`well_formed`). `sources` names the launch that wrote each byte that another one reads: that finds launches
that are ordered the wrong way round, which is no race. Of a program that fails, `check` puts no more findings into
words than a program may have ops (`MOST`), and says how many more there are.

G-DS1 (passed, CPU) covers it. `Split::DUAL` validates over GDP and DSA blocks, with and without L4, and
one stream needs no edges. Each wrong variant is caught where it should be:

| Variant | Found |
|---|---|
| join after `shared_w2`, when that adds `lat_up` | RAW `latent_up` → `shared_w2` on `lat_up` |
| routed path fed from `xa` | WAR router / `latent_down` against the FFN read on `xa` |
| no fork | `Uncaptured` side work, `WaitBeforeRecord` at the join |
| no join | `Unjoined`; WAR router against the next block's K02 on `xb` |
| K09 storing the control block whole | WAW against `k_router_select`'s `active_routes` |

The router's `atomicAdd` and K09's `atomicOr` hit separate words (376 and 332), so they do not
conflict.

### 3.3 What it can gain

`[MEASURED: M1_NOTES.md §5.2 item 8]`, eager, standalone: a MoE block's nine launches (43 MB) took
208 µs on one stream, 203 µs with the shared matrix on a second, 195 µs with the router on a third, and
214 µs with the fork and join but no overlap (5.5 µs per fork/join pair). The 43 MB floor at 233 GB/s is
184.5 µs `[ROOFLINE]`, so the prototype won 13 of the 23.5 µs available.

`estimate` models each launch alone as `bytes ÷ 225 GB/s + 2.5 µs`. Streams overlap, but device memory
is one resource, so a program can never beat bytes ÷ 233 GB/s. Event edges cost 2.75 µs each (half the
eager pair) and each lost PDL edge 2.5 µs `[ESTIMATE]`.

| K = 2 block | Bytes | Launches | One stream `[ESTIMATE]` | Two streams: longest path `[ESTIMATE]` | Floor at 233 GB/s `[ROOFLINE]` | Gain `[ROOFLINE]` |
|---|---:|---:|---:|---:|---:|---:|
| GDP + MoE (×20) | 101,141,729 | 14 | 484.52 µs | 275.37 µs | 434.08 µs | −50.43 µs (10.4%) |
| DSA + MoE (×8) | 95,802,725 | 17 | 468.29 µs | 275.37 µs | 411.17 µs | −57.12 µs (12.2%) |

The longest path is far below the floor, so the floor decides. (With the join as built, §3.1, it is 257 µs in a GDP
block and 241 µs in a DSA block `[ESTIMATE]`, and the gain is the same.) The gain is exactly the launch gaps
plus 225 → 233 GB/s on the block's bytes, nothing more: **−1.466 ms per K = 2 step at most**
`[ROOFLINE]`, which is 19.31 → 17.85 ms. L4 removes some of those gaps first, two per MoE block and two
per DSA mixer, and the bound shrinks to about −1.29 ms at K = 2 and −1.34 ms at K = 3. The best K = 3
step of §2.5 then goes from 20.55 to about 19.2 ms, about 121 tok/s at the published acceptance
`[ESTIMATE, best case]`. The bound is for kernels at the step model. At M1 most matrices ran below 225 GB/s
(85 to 213 GB/s by matrix, the head at 224 `[MEASURED: M1_NOTES.md §3]`), so an overlap measured on such
kernels can win more, and the excess shrinks as they improve. G-DS2 therefore measures after L4 and the
hints.

**2026-12-23:** `schedule` in the same crate says when each launch runs by this time model, and which lane waits.
By it a K = 2 GDP block takes 449 µs if `shared_w2` adds the experts and 440 µs if the next K02 does, and a DSA
block 429 and 415 µs `[ESTIMATE]`. Over the 28 blocks that is 0.24 ms a step. On the device the later join was
within noise ([M2_NOTES.md](../M2_NOTES.md) §9).

Four things can take it away:

- **The expert stage shares SMs by design.** K06/K08 fill the device with item-pulling blocks.
  sparkplug launches a window of several rows without PDL because, placed while the previous grid's
  blocks were leaving, a three-row window "took 297 µs instead of 262 µs"
  `[MEASURED: kernels/k06_experts.cu]`. On a second stream the experts run beside the mixer's K03 grids
  for their whole length. Whether two streaming kernels sharing the SMs reach 233 GB/s together is
  `[UNVERIFIED]`.
- **Overlap with L4 and the L2 hints.** L4 removes the launches whose gaps the overlap would fill, and
  the hints chase the same 225 → 233 GB/s.
- **The edges.** Two cross-stream edges and two lost PDL edges per block, 56 each per step. In a graph
  their cost is `[UNVERIFIED]`.
- **Raw stream uses.** Launchers that name `rt->stream` directly bypass a lane. On the routed path that
  is K05's `cudaMemsetAsync` for more than 8 rows; outside it, the L1/L2/L3 lever kernels and the
  step-graph kernels. (Gone since dbc4368: every launcher of a step takes `spk_stream(rt)`.)

## 4. MXFP4-S2 expert scales (format 22)

### 4.1 The packing (`scales.rs`)

An MXFP4 expert stores a UE8M0 exponent per 32 weights. A row of W1 (`[4096, 768]`: 24 blocks) and a row
of W2 (`[768, 4096]`: 128 blocks) usually spans at most 3 exponent steps. MXFP4-S2 stores the row's
minimum and a 2-bit delta per block. The layout is the reference's `kernels_mxfp4.cuh`, reproduced bit
for bit:

- **W1:** one `u64` per row = `min | Σ delta_b << (8 + 2b)`. Bit 56 marks a fallback row, whose word is
  exactly `1 << 56`. A row falls back when it does not have 1 … 24 blocks or its span exceeds 3. Decode:
  if bit 56 is clear, `(w & 0xFF) + ((w >> (8 + 2·blk)) & 3)`; otherwise the original byte.
- **W2:** a base byte per row (0xFF marks a fallback: span > 3, a minimum of 0xFF, or not 128 blocks),
  plus 32 delta bytes, one per lane. Byte `l` is `d(l) | d(l+32) << 2 | d(l+64) << 4 | d(l+96) << 6`, so
  lane `l` of a warp holds its four blocks. Decode: `base + ((d4 >> (2·iter)) & 3)` for block
  `l + 32·iter`.

Fallback rows read their original exponent bytes, so the format is exact for any checkpoint. Only the
saving depends on how many rows pack.

### 4.2 The record (`record.rs`)

Format 22 is the MXFP4 record **unchanged**, followed by the S2 region and padded to a 4 KiB page.
`aux` points at the S2 region, and the `LOSSLESS_FROM_SOURCE` flag is kept. The real geometry:

| Part | Offset | Bytes |
|---|---:|---:|
| W1 codes, W1 scales, W2 codes, W2 scales (MXFP4) | 0, 1,572,864, 1,671,168, 3,244,032 | 3,342,336 |
| S1 words (`u64` × 4096) | 3,342,336 | 32,768 |
| S2 bases (768) | 3,375,104 | 768 |
| S2 deltas (768 × 32) | 3,375,872 | 24,576 |
| padding | 3,400,448 | 3,328 |
| **record** | | **3,403,776** (831 pages; 512 records = 831 × 2 MiB) |

A kernel streams 3,203,840 B per expert (−4.14%): codes, words, bases and deltas, plus the original
scale bytes of fallback rows only. `transcode` (MXFP4 → S2) and `to_mxfp4` (S2 → MXFP4) are exact
inverses. `verify_record` rejects a changed S2 byte or non-zero padding, and `validate_desc` rejects any
descriptor whose shape, stride, offsets, `aux` or group disagree.

**2026-12-23:** since 701475a `transcode` takes only the descriptor that `MXFP4` has for the shape. It had not looked at
the offsets, `aux` and the group, so it could pack what was in the place of the exponents and describe the result as
right. `validate_desc` also refuses sizes that do not fit 64 bits (701475a), a fourth dimension and a tile size
(c19e9a1). An error names the field, or the expert and the row (`tests/malformed.rs`).

G-MX1 (passed, CPU, 23 tests; 2026-12-23: 41) covers it. Decoded exponents are bit-identical to the original bytes for
the real geometry and two small ones, including NaN exponents (255) and forced fallbacks. A real-geometry
expert forward into a 64-way softmax gives a **KL of exactly 0.0**. A format-22 image passes the reader's
checks and its expert rule, and `to_mxfp4` gives back the original bytes.

### 4.3 What it saves

| | Per K = 2 step | At 225 GB/s `[ROOFLINE]` |
|---|---:|---:|
| Recipe `mxfp4`, trunk: 22.18 distinct × 28 layers × 138,496 B | 86.0 MB | **−0.38 ms** `[ROOFLINE]` |
| Recipe `mxfp4`, trunk, K = 0: one row's 8.46 routes, all distinct, × 28 × 138,496 B | 32.8 MB | −0.15 ms |
| Either recipe, drafter: 2 drafts × 10 routes × 138,496 B | 2.77 MB | −0.012 ms |
| Artifact | +31,457,280 B per MoE layer (15 × 2 MiB) | recipe `mxfp4`: +0.91 GB for 29 layers |

The reference's numbers against these:

- **"−1.42 ms MTP-3"** is 2.8 times what its bytes allow at K = 3 (113.9 MB, 0.51 ms `[ROOFLINE]`). The
  rest would be latency: dependent scale loads in the K loop. sparkplug's K08 has the same loads, one
  `__ldg` of a scale byte per row and 32-column group (`expert_scale` in `kernels/k06_experts.cu`), so
  part of that excess may exist here too `[UNVERIFIED]`. Since 2762403 a decode window loads its scales in whole
  lines, ahead of the codes (`k_expert_line`), and `expert_scale` is left to larger passes.
- **"0.78 GiB VRAM"** is the S2 tables of 28 layers (28 × 512 × 58,112 B = 0.776 GiB). sparkplug's is larger
  (0.85 GiB for 29 layers) because the record keeps the MXFP4 bytes for fallbacks and pages its tail.
- **"564,224 routed expert rows"** is not this model's row count, 29 × 512 × (4,096 + 768) = 72.2 M.
  The packable fraction is G-MX2's to measure.
- **"0.00000 KL"** is what exact exponents give. The reference's own table shows 0.00037 for "strict
  BF16 + MXFP4-S2 + 3-tap", which must come from something other than the scales.

## 5. L2 load hints

### 5.1 What `sm_121a` accepts `[PTXAS]`

`crates/sparkplug-dualstream/src/l2hint.rs` generates the load text. Every combination of width
(128/256-bit), eviction (normal/first/last) and prefetch size (none/64/128/256 B) was assembled and
disassembled:

| PTX | SASS |
|---|---|
| `ld.global.nc.L1::no_allocate.L2::256B.v4.u32` | `LDG.E.NA.LTC256B.128.CONSTANT` (`LTC128B`, `LTC64B` likewise) |
| `createpolicy.fractional.L2::evict_first.b64` + `….L2::cache_hint.L2::256B.v4.u32` | the policy built in a uniform register (`UMOV URn, 0x120`; 0x140 for evict-last), used as the load's `desc[URn]` |
| `ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32` | `LDG.E.NA.EFL2.LTC256B.256.CONSTANT` (`ELL2`, `ENL2`) |
| `….L2::evict_first.….v4.u32` | **rejected**: "requires '.v8.b32/.v4.b64' type" |

A load of 128 bits or fewer therefore needs a policy register for evict-first.
`crates/sparkplug-cuda/kernels/spk_l2hint.cuh` holds the two policy makers and the loads, named by the
bytes a thread gets: `spk_ld_stream4` to `spk_ld_stream32` (256 B, evict-first), `spk_ld_block4` to
`spk_ld_block16` (256 B), `spk_ld_gather16` (sectors, evict-first) and the experimental `spk_ld_keep16`.
(2026-12-23: and `spk_ld_keep16_ordered`, the same hint for what a kernel of the step wrote: it calls
`spk_ld_stream16_early` with the evict-last policy, and so stays on its side of the wait. No kernel uses either of
the two, and the helper table of `sparkplug-dualstream` knows both.)
Its strings are the generator's (a test fails if they drift). With `SPARKPLUG_CUDA_BIN` set, nvcc
compiles the header for `sm_121a` and the SASS keeps every hint (G-L1, passed).

**ptxas moves `.nc` loads behind the launch's wait** `[PTXAS]`. The PTX memory model does not cover
`ld.global.nc`, so nothing orders such a load with `griddepcontrol.wait` (`ACQBULK` in SASS). Where the
two are in one basic block, the load comes out behind the wait, also as `asm volatile` and with a
`__syncwarp()` in between. (2026-12-23: mostly behind it. Beside a load whose value is used in front of the wait,
it comes out in front.) The same load without `.nc` stays where it was written. `spk_ld_stream16_early`
and `spk_ld_block16_early` are such loads, for the first weights a kernel asks for before its wait. (K03's
stay in front as `.nc` loads, since they are in a branch of their own.)

### 5.2 Which access gets which hint

`choose` picks the largest prefetch size that adds at most 3% DRAM traffic over 32-byte sectors,
averaged over the run starts the alignment allows. It makes read-once streams of at least 4 MiB per step
evict-first and everything else normal. Evict-last stays off: whether PTX evict-last needs the
persisting-L2 carve-out on GB10 is `[UNVERIFIED]`.

| Access at K = 2 | Run, alignment | Per step | Hint |
|---|---|---:|---|
| K03 weight tiles | whole tensor, 4 KiB | 2,086.6 MB | 256 B, evict-first |
| W25 / MXFP4-S2 expert records | record (S2's shortest run: 768 B bases), 64 KiB / 256 B | 1,098.9 / 1,989.7 MB | 256 B, evict-first |
| router gate, Q2 screen, GDP state, index-key scan | whole tensor | 88.1 / 251.7 / 25.2 / 7.4 MB | 256 B, evict-first |
| head rescore tiles, embedding rows | 28,416 B / 6,144 B, self-aligned | 3.4 MB / 18 KB | 256 B, normal |
| **DSA KV rows** | **528 B at a 528 B stride** | 30.3 MB | **sectors only** (64 B blocks: +6.1%; 256 B: +42%), evict-first |
| activations | rows × 6,144 B | small, re-read | 256 B, normal |

Use the hints for weights and for the KV rows. No kernel writes a weight, so these loads may be issued
before `spk_pdl_wait()`. The KV rows are state: K11 appends to them, and K12 may start before it is
done. They are loaded after the wait and without `.nc`, whose cache is not coherent. Activations keep
their loads, after the wait.

### 5.3 What it can gain

The hints remove no bytes. At most they lift the streams from 225 to 233 GB/s: 4,049.7 MB ×
(1/225 − 1/233) = **−0.62 ms per K = 2 step** `[ROOFLINE]`. That overlaps with §3.3, whose bound already
counts 225 → 233 GB/s on the MoE blocks' bytes. Whether `.L2::256B` makes LPDDR5X requests more
efficient on GB10, and whether 256-bit loads stream faster than 128-bit ones, is `[UNVERIFIED]`.

## 6. Gates

Until December 2026 the gates G-TAP, G-MX and G-DS were called G-E, G-S and G-D here, names that
[SPEC.md](../SPEC.md) §10 and [ADR-010](ADR-010-exl3-trellis-quantization.md) use for other gates.

| Gate | Where | Passes when | Status |
|---|---|---|---|
| G-TAP1 | CPU | HF layout → `.splug` → loader → forward equals the forward on the HF values; the real headers match the inventory; the published file's payload: SHA-256, metadata, scales (§2.6) | **passed** |
| G-TAP4 | CPU | the published file grafts (`convert --base … --eagle3 …`): `verify` passes, every other section keeps its digest, the loaded drafter is the HF values through the converter's quantizers bit for bit, and a plain graft is the conversion of the patched checkpoint | **passed** on a synthetic base with the real drafter interface; on `nemochonk-nano.splug`: the first step of §8.7 |
| G-TAP2 | GPU | the CUDA drafter (captures, fusion, MTP body) matches `forward.rs` bit for bit on the synthetic artifact | open; the engine on the reference backend does (§2.3) |
| G-TAP3 | GPU | on the bench prompt, with the INT4 and the BF16 `fc_3tap`: `E[L]`₂ beats the MTP head by ≥ 0.43%, and K = 3 beats the MTP head's K = 2 L1–L4 tok/s by ≥ 2% measured (the estimate is +1.9%) | **not met** by `eagle3_v9_stock_20k.safetensors` with the INT4 `fc_3tap` and 2.25-bit experts `[MEASURED: V2_MTP_DRAFTER.md §9.2]`: `E[L]`₂ 1.931 against 2.057, and K = 3 at 100.8 tok/s against the MTP head's 114.2 at K = 2. BF16 `fc_3tap` not run. On 48 texts by replay (§2.7) `E[L]`₂ is 0.7 ± 0.4% higher |
| G-MX1 | CPU | exponents bit-identical, KL exactly 0, `.splug` round trip | **passed** |
| G-MX2 | CPU | packable fraction over the real 29 × 512 MXFP4 experts (`PackStats`) ≥ 99.9% | open (needs the checkpoint, read-only) |
| G-MX3 | GPU | K08 with format 22 decodes the same exponents as `decode_exponents`; recipe `mxfp4` K = 2 step −0.19 ms or better (half the roofline) | open; the kernels exist, and their unpacking gives the exponents of `decode_exponents` on the CPU (§8.5) |
| G-DS1 | CPU | the split validates; every variant of §3.2 is caught | **passed** |
| G-DS2 | GPU | the dual-stream graph captures and instantiates, its outputs equal the one-stream graph's bit for bit, and the step is ≥ 2% faster after L4 and the hints; otherwise not built | open as written. On by default since dbc4368, without L4 in the step: 97.26 → 104.58 tok/s `[MEASURED]` ([M2_NOTES.md](../M2_NOTES.md) §9). The device test (`sparkplug-cuda/tests/m2_drafter.rs`) compares tokens and steps, not every output |
| G-L1 | CPU | every generated form assembles; the SASS keeps the hint; the header compiles | **passed** |
| G-L2 | GPU | per kernel (K03, K06/K08, K05, K12, K13) A/B: ≥ 1% faster, else that kernel keeps plain loads | K03 and K06 together +1.6%, kept ([M2_NOTES.md](../M2_NOTES.md) §9); K13 kept (§14 there); K05 and K12 open |

## 7. Order of work

1. **G-MX2 (CPU)**: run `PackStats` over the checkpoint's experts, read-only. It decides whether
   MXFP4-S2 is worth a kernel. (The kernel came first, §8.5. G-MX2 now decides whether it is worth using.)
2. **L2 hints in K03 (GPU, G-L2)**: one kernel, one A/B, no format change. It is the cheapest
   experiment and it calibrates §3's bound.
3. **MXFP4-S2 in K08 (GPU, G-MX3)**, for the drafter's experts and recipe `mxfp4`.
4. **The 3-tap drafter (GPU, G-TAP2, G-TAP3)**: the artifact from the graft (§8.7), then captures, fusion,
   loader. G-TAP3 decides K = 3.
5. **Dual stream (GPU, G-DS2)** last. Its gain overlaps with steps 2 and L4. It needs graphs on the c1
   path, which exist since `9f6d1cd`.

By 2026-12-23 steps 2 and 5 were built and measured, in that order (051b4fb, dbc4368). The code of steps 3 and 4
is built too (§8.4, §8.5) and waits for its gates.

## 8. CUDA patch blueprint (for the GPU worker, on main)

By now it is built: §8.1 to §8.3 (dbc4368, 1a637e5, 5150fc1, 7b47199), §8.4 (6a232c7), the kernels of §8.5 (7bc9a46)
and §8.6 (051b4fb, 0423966).

### 8.1 Lanes in the runtime (`shim/rt.cpp`, `kernels/common.cuh`)

- `SpkRt` gains `cudaStream_t side`, `uint32_t lane`, and a pool of `cudaEventDisableTiming` events. The
  side stream is created `cudaStreamNonBlocking` at `spk_rt_create`, since 1a637e5 at the device's greatest priority.
  (2026-12-23: `lane` is an `int`.)
- `spk_launch_as` launches on `rt->lane ? rt->side : rt->stream`. A helper `spk_stream(rt)` returns the
  same, and every launcher that names `rt->stream` directly takes it: K05's memset, and the `<<<…>>>`
  launches of the lever and step-graph kernels.
- New FFI: `spk_rt_fork(rt)` records an event on `stream` and makes `side` wait on it.
  `spk_rt_lane(rt, l)` sets `lane`. `spk_rt_join(rt)` records on `side`, makes `stream` wait and sets
  `lane = 0`. In a capture (`cudaStreamCaptureModeThreadLocal`), the fork's wait is what brings `side`
  into the graph. Reusing a pool event is safe: a wait binds to its event's latest record, as the
  validator assumes.
- `SPARKPLUG_KERNEL_TRACE=1` synchronizes both streams after each launch, and `spk_rt_sync` waits on
  both.

### 8.2 The backend seam (`sparkplug-core/src/backend.rs`)

`Backend` gains `fork`, `lane(side: bool)` and `join`, defaulting to no-ops. The CPU reference backend
and the recording backends then run the program in issue order. Because the split is race-free, they
compute the same values (§3.2). The CUDA backend maps the three calls to the FFI of §8.1. The step-graph
glue (`step_graph/`) must record fork, lane and join wherever it records launches.

### 8.3 The emission (`sparkplug-models/src/hybrid.rs`)

Split `moe()` into `moe_routed` (K05, `latent_down`, K06/K08, `latent_up`) and `moe_shared`
(`shared_w1`, `shared_w2 + lat_up`). In `trunk()`, for a MoE block in `Pass::Step` with dual stream on,
the order becomes: K02 (mixer read ‖ shortcut read), `fork`, `lane(side)`, `moe_routed`, `lane(origin)`,
the mixer, the FFN read, `shared_w1`, `join`, `shared_w2`. Prefill and the drafter's MoE stay on one
stream. A test on main records the emitted launches and checks them against
`sparkplug_dualstream::moe::blocks(…, Some(Split::DUAL))`, which names the same launches in the same
order.

As built, the join comes after `shared_w2` (§3.1), and the drafter's MoE forks as well (5150fc1). There is no
`moe_shared`, and no test compares with `moe::blocks`: the gate of §3.2 judges the launches themselves, and in
`sparkplug-models` X-18 (`tests/speculation.rs`) checks which launches go to which lane. (2026-12-23: `tests/gate.rs` in
`sparkplug-dualstream` now holds the block model to the table of that gate, launch by launch, for all 69 step shapes.
The emitted launches are still not compared with it.)

### 8.4 Taps and fusion

The hybrid program uses four additional launches per trunk pass that feeds the drafter. In a packed
prefill pass the last two, slot 2 and the projection, run once for each run of prompts that feeds it. The
implementation in `sparkplug-cuda/kernels/eagle3.cu` preserves the FP32 addition order of
`forward.rs`. Each activation row has its own projection work. The single weight pass in §2.5
is a budget assumption. G-TAP2 remains open, and G-TAP3 has its first answer (§6).

- `HybridArch::from_store` and `bind` check the pair at the MTP layer. The indices in
  `MtpTaps` must increase strictly and end at the last trunk layer. The matrix can be
  INT4G32_T16, MXFP8_T16 or RAW_BF16.
- Only a three-tap drafter needs the BF16 scratch buffers `mtp_hcat` [m, 3·d] and `mtp_fused`
  [m, d]. Both hold the larger of the largest prefill pass and the largest step across all entries.
- Standalone K02 operation `SPK_RN_TAP` (64, since 32 is `SPK_RN_SUM`) writes one unit-normalized
  third of each row. Slots 0 and 1 read `xa` immediately after the mixer reads of blocks 3 and 21
  for the published taps. They survive host sampling and head retries. Slot 2 reads `fin` in
  `mtp_append`, leaving the target head's input intact. A run that begins inside a packed pass
  reads `fin` and its rows of `mtp_hcat` from there on.
- K03 and K04 dispatch `SPK_EPI_ADD_ROUNDED_BF16` to the same projection kernel for each format.
  It rounds the dot to BF16, adds `fin` in FP32, then rounds again. Only trunk rows reach
  `mtp_append`. Chained drafts keep calling `mtp_input` with the block's own output.
- `sparkplug export-taps` needs none of this, and no drafter in the artifact. Its engine runs on a backend that
  passes every call on (`sparkplug-cli/src/export_taps/trunk.rs`). Behind a K02 launch that reads with the mixer
  norm of block tap + 1, or with the final norm, it reads `xa` or `fin` back: the three vectors that `SPK_RN_TAP`
  normalizes. Then it has K13 make the full logits of `fin`, four rows a launch and without a control block. It
  refuses to capture a graph, so the engine runs its steps launch by launch. Nothing in `sparkplug-cuda` knows of
  it. On the reference backend a shard has the bits that an engine without the capture computes token by token,
  taps and logits. On a GB10 the launches of the capture are within the tolerances of `--backend shadow`, and a
  shard has the same bits with one stream and with two, and from one run to the next `[MEASURED]`.

### 8.5 MXFP4-S2 in K08 (`kernels/k08_s2.cu`; the entry point is in `kernels/k06_experts.cu`)

Built, and checked on the CPU and by nvcc. It has not run on a GPU, and G-MX2 and G-MX3 are open.

- **Constants:** `SPK_FMT_MXFP4_S2 = 22` in `include/sparkplug_cuda.h`, and its row in the constant
  table of `build.rs`, which checks the header against `TensorFormat`.
- **Dispatch:** a third `FMT` (`X_MXFP4_S2`) next to `X_W25` and `X_MXFP4`. `expert_stages<FMT>` refuses a call
  whose format, record size or `aux` is not the one of §4.2. `spk_k_mxfp4_moe` sends line-aligned records of
  [4096, 768] to `k08_s2.cu` (`spk_s2_takes`) and reads any others by the scales of the MXFP4 record that each
  begins with. L4 (`levers/l4_fusion.rs::expand` and `kernels/l4_fused.cu`) sends formats 19 and 22 to K08 and
  the rest to the W25 decode.
- **Decode:** the codes and their offsets are identical, and `SpkWeight.aux` is the S2 offset. A warp loads one
  line of S2 words or deltas for its rows and hands it out with shuffles. W1: a row's `u64` replaces 24 scale
  bytes, and only fallback rows (bit 56) read their bytes, from the scale plane that the record kept. W2: four
  delta bytes a lane and the row's base. The kernels are the ones that K08 runs over planes made at start-up
  (`--packed-scales`, [P4_P5_SPECS.md](../P4_P5_SPECS.md) §2); a template parameter says where W1's fallback rows
  are.
- **What was checked `[MEASURED-CPU]`:** `sparkplug-cuda/tests/mxfp4_s2.rs` compiles the kernels' own unpacking
  for the host and compares it with `sparkplug_mxfp4s2::record::decode_exponents` and with the reference
  backend's decoder, exponent by exponent. `tools/p4_p5_proto` runs the kernels in an emulator: `h`, `y` and `out`
  are those of K08 over the same experts in format 19, bit for bit, and a tensor whose S2 offset, stride or size is
  not the one of §4.2 is refused. (What is in the S2 region no kernel checks: that is `verify_record`'s part.) The
  device tests (`tests/packed_scales.rs`, `tests/experts.rs`) have format 22 beside format 19 and wait for G-MX3.
- **Not wired:** `sparkplug-models` asks for `W25Q2` or `MXFP4` experts when it opens an artifact
  (`HybridArch::required_tensors`), so one with format 22 is refused by name before anything runs. Its inventory
  has to accept format 22 wherever it accepts `MXFP4`. The loader of `sparkplug-eagle3` already does.

### 8.6 L2 hints

Built. `common.cuh` includes `kernels/spk_l2hint.cuh`, and `spk_ld_weight<MODE>` there picks the load by a
define for each family: `SPK_L2HINT_K03`, `_K05`, `_K06` (also K08), `_K13`, `_L1`. `SPK_L2HINT_K12` picks
one of two ways to copy the KV rows. A kernel makes the policy once, before `spk_pdl_wait()`.

| Kernel | Loads |
|---|---|
| K03's tiles, K06's and K08's records | `spk_ld_stream4`, and `spk_ld_stream8` for MXFP8 tiles |
| K05 `k_router_gate`; K13 up to 8 rows | `spk_ld_stream16`; the first ones, before the wait, `spk_ld_stream16_early` |
| K05 `k_router_gate_rows` | `spk_ld_block16` |
| K12 `k_smqa_tc`, the KV rows | `spk_ld_gather16` |

Four things differ from the plan:

- **K03, K06 and K08 load 4 or 8 bytes a thread, not 16.** That word is the thread's part of an MMA operand,
  so 16 bytes would have to be passed on between the threads. A warp is served one 128-byte line at a time
  for either width ([CUDA_KERNELS.md](../CUDA_KERNELS.md) §1.2, rule 10), and the hint is the same.
- **`k_linear_decode` makes its policy in the branch that loads.** ptxas kept one from outside in ordinary
  registers and moved it into uniform ones for every load, up to 64 moves a pass of the loop.
- **`k_router_gate_rows` does not evict first.** The blocks of the other rows read the gate from L2 again.
- **K13 above 8 rows has no hint.** It does not read its parameters by the line there.

K05 and K12 still need their A/B (G-L2). `SPARKPLUG_NVCC_FLAGS=-DSPK_L2HINT_K05=0` builds the side without
the hint, `-DSPK_L2_HINTS=0` that of all families. For K05 the two sides differ in more than the hint: without
it ptxas puts the first loads behind the wait (§5.1). `tools/kernel_lab/test_l2_hints.py` holds the machine
code to this section.

### 8.7 From the published file to a benchmark: the commands

Everything up to the bench runs on the CPU. `$D` is the file's directory and `$A` the artifacts directory.

```
D=~/.cache/sparkplug-eagle3-3tap/5d434e0318b4f472a320b29fa1c497232aeb57e4; mkdir -p $D
curl -L -o $D/eagle3_v7_stock_wild_full3600.safetensors \
  https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap/resolve/5d434e0318b4f472a320b29fa1c497232aeb57e4/eagle3_v7_stock_wild_full3600.safetensors
sha256sum $D/eagle3_v7_stock_wild_full3600.safetensors     # 1cb5049bc596777f…6cb067fbab

# The plan, then the graft (INT4 fc_3tap, taps 2,20,39: the defaults on NemoChonk-Nano).
sparkplug convert --base $A/nemochonk-nano.splug --eagle3 $D/eagle3_v7_stock_wild_full3600.safetensors \
  -o $A/nemochonk-nano-eagle3.splug --reproducible --dry-run
sparkplug convert --base $A/nemochonk-nano.splug --eagle3 $D/eagle3_v7_stock_wild_full3600.safetensors \
  -o $A/nemochonk-nano-eagle3.splug --reproducible
# The BF16 fusion for G-TAP3's A/B.
sparkplug convert --base $A/nemochonk-nano.splug --eagle3 $D/eagle3_v7_stock_wild_full3600.safetensors \
  -o $A/nemochonk-nano-eagle3-fcbf16.splug --reproducible --eagle3-fc bf16

sparkplug convert --verify $A/nemochonk-nano-eagle3.splug
sparkplug convert --inspect $A/nemochonk-nano-eagle3.splug --json | jq .provenance.eagle3
```

The graft verifies what it writes unless `--no-verify` is given. Its exit codes are those of
API_AND_CLI.md §1.3: 2 for usage, 3 for a damaged base, 6 for I/O (including an existing output without
`--force`, or with `--no-verify`), 7 for a drafter that does not fit, and 8 for a failed verification. Do not verify the result
with `--from-safetensors` pointing at the original checkpoint. Its MTP tensors are no longer the
checkpoint's, so the sampled re-derivation reports them (exit 8). The structural `--verify` checks
every byte.

Then, on the device:

1. Run `sparkplug bench $A/nemochonk-nano-eagle3.splug --suite exactness` to check speculative output.
2. **G-TAP2** checks device parity. The CUDA-only test `device_graph_matches_the_ordered_reference`
   in `sparkplug-cuda/tests/eagle3.rs` isolates the captures and fusion for all three formats.
   The full drafter also needs comparison with `forward::draft` on synthetic artifacts (§6), as
   `tests/engine.rs` compares the reference backend's.
3. **G-TAP3:** `bench --suite decode` with `--mtp-k 2` and `--mtp-k 3`, on
   `nemochonk-nano.splug` (the MTP head), `nemochonk-nano-eagle3.splug` and
   `nemochonk-nano-eagle3-fcbf16.splug`. That times the steps. For the tokens per step, export texts with
   `sparkplug export-taps --raw-taps` and replay them (§2.7).

The API under the command is `sparkplug_eagle3::graft(&GraftOptions)`, which returns a `GraftReport` with
the plan, the per-tensor errors, the payload digest and the verification. `graft::dry_run` returns the
plan alone. `splug::load(store, &arch)` returns the drafter weights that the CPU forward and `replay` run.

## 9. Considered options

| Option | Why not |
|---|---|
| **3-tap drafter from the published file, INT4 `fc_3tap`, all trunk-paired rows, K = 3** | **chosen** |
| BF16 `fc_3tap` | 56.6 MB instead of 16.4 MB per step (+0.18 ms `[ROOFLINE]`); kept as `--eagle3-fc bf16` (and `Precision::Bf16` on the CPU) to measure the INT4 loss in G-TAP3 |
| MXFP8 `fc_3tap` | 29.2 MB; only if INT4 loses acceptance and BF16 is too slow (`--eagle3-fc mxfp8`) |
| The Blackfrost file | trained against another checkpoint |
| Train a new drafter on the W25 trunk | the right answer if G-TAP3 finds the published file degraded by W25's hidden states; out of scope for CPU work. Set aside on 2026-12-23 (§12): what is realigned to a changed trunk is the MTP block |
| **Two streams, routed path on the side, join before `shared_w2`** | **chosen** |
| Router on a third stream | 195 µs against 203 µs `[MEASURED: M1_NOTES.md §5.2]`, for one more fork/join and a 3 MB kernel; after the two-stream split if G-DS2 leaves room |
| Overlap consecutive blocks | `xb`, the route buffers and `lat_up` are reused per block: the validator reports the races |
| **MXFP4-S2 stored in the artifact (format 22)** | **chosen** |
| Derive the S2 tables at load (the reference's "zero files") | 0.86 GB (29 × 512 × 58,112 B) allocated and computed at every start; breaks the zero-copy load of [ADR-002](ADR-002-gb10-unified-memory-mmap-format.md) and its checksums. Built since, off by default: `--packed-scales` writes them over W1's scales in device memory, so they take no more of it ([P4_P5_SPECS.md](../P4_P5_SPECS.md) §2.2) |
| Replace the MXFP4 scale bytes with S2 only | not exact for rows with a span over 3 |
| **Per-load PTX hints** | **chosen** |
| `cudaAccessPolicyWindow` on graph kernel nodes | one window per node, coarser than a per-tensor choice; kept as a fallback if per-load hints show nothing |
| `ld.global.cs` (also `LDG.E.EF` `[PTXAS]`) | evict-first without a policy register, but it leaves the read-only path |

## 10. Consequences

- Three CPU crates are the references a GPU kernel must reproduce. `sparkplug-eagle3`: architecture,
  HF inventory, `.splug` mapping and loader, forward, budget, graft, tap export and replay (58 tests,
  plus 4 ignored ones that read the published file). `sparkplug-mxfp4s2`: packing, record, a checked reader
  (`S2Tensor`), budget (23). `sparkplug-dualstream`: MoE programs and their time model, L2 hints (11; two are gated on
  `SPARKPLUG_CUDA_BIN`). Its IR and validator are in `sparkplug_core::backend::lanes` (§3.2). (2026-12-23: 129 and
  4 ignored ones, 41, and 56 tests. `sparkplug-dualstream` has the schedule of §3.3 too.)
- Additive codes: roles 0x0075 and 0x0076, and format 22 (an expert format, not tiled). The reader
  treats format 22 as an expert format; `sparkplug_mxfp4s2::validate_desc` and `verify_record` add the
  S2 checks, and the drafter loader calls both.
- `sparkplug_format::image::ImageBuilder` writes small but complete `.splug` images (checksummed index,
  aligned sections, blake3 digests) for tests and tools.
- `sparkplug-cli` depends on `sparkplug-eagle3` for `convert --base … --eagle3 …` (5 tests in
  `tests/eagle3_graft.rs`, one ignored). The graft writes nothing the reader does not already accept.
- Artifact growth: 16.4 MB for the drafter's new tensors; +0.91 GB for format 22 on recipe `mxfp4`.
- The drafter weights are under the Mistral 5 ecosystem licence. sparkplug converts a file the user
  downloaded and ships none.
- `[UNVERIFIED]`:
  - the drafter's acceptance on sparkplug's W25 trunk and with an INT4 fusion;
  - what CUDA 13 capture does with mixed PDL and event in-edges;
  - two persistent streaming grids sharing SMs;
  - the cost of a graph event edge;
  - the effect of the L2 hints in K05 and K12;
  - the real packable fraction.

## 11. Adversarial Q&A

**1. `spark.cu` shows 132.6 tok/s with 2.25 bpw and the 3-tap drafter. You say 124.3 is the ceiling.
Who is wrong?** Neither. The two numbers are for different engines and checkpoints. `v7-turbo` runs the
Blackfrost fine-tune with its own drafter file, and adds LExI-3 expert reduction, an FP8 router, an
8-route drafter MoE and a 65,536-token draft vocabulary. Its mean KL is 0.4495 and its PPL +47%. Expert
reduction is lever L6's territory (SPEC.md §4.5): it changes output and would have to pass G-Q1 first.
The reference's lossless preset with the same drafter runs at 104.5 tok/s, and its own drafter gain
there is +6.6%.

**2. The drafter claims +14.6% `E[L]`. Why do you get no gain at K = 2?** The claim is relative to the
reference's MTP head, at K up to 5, on its held-out set. The file's own numbers give 2.055 at K = 2,
which is sparkplug's live MTP figure, 2.054, though not on the same prompts. The gain grows with K, but
so does the step (§2.5): K = 3 wins by about 2% `[ESTIMATE]` and K = 4 already loses some of it. G-TAP3
measures both on sparkplug's own prompt; nothing here assumes the claim.

**3. The validator reasons about bytes, not time. Could a graph still race?** A captured graph orders
exactly what stream order and record → wait order, and that relation is the validator's. A race it
cannot see is aliasing it was not told about. The scratch plan gives every MoE and mixer buffer its own
allocation today; an arena that reuses bytes must declare its ranges in the IR.

**4. The bound is 7.6% and M1 measured 6%. Why build the dual stream last?** Because the 7.6% is the
whole gap between the step model and the roofline on those blocks. L4 removes launch gaps from the same
gap, and the hints chase the same bandwidth. After both, the overlap may have under 2% left, and G-DS2
does not build it then. It is also the riskiest change: two streams, two persistent-grid
co-residencies, new capture semantics.

**5. MXFP4-S2's "0 KL": the reference's own table shows 0.00037.** sparkplug's claim is narrower and
proven: the decoded exponents equal the original bytes for every row, fallbacks included, so K08
receives identical weights. Whatever produced 0.00037 in the reference, it was not the packing.

**6. What if the real checkpoint has many fallback rows?** The format stays exact; only the saving
shrinks, linearly in the packed fraction. G-MX2 measures that on the CPU.

**7. Why evict-first on weights the next step reads again?** A step streams 4 GB through a 24 MiB L2,
so no weight line survives to the next step either way. Evict-first decides what else survives within
this step: the activations, routes and control-block lines the next kernels read.

**8. Why not take the reference kernels as they are?** Their buffers, kernel boundaries and rounding
points are not sparkplug's. Two examples: the fusion's double rounding needs a new K03 epilogue, and
the reference's tap 2 is unit-normalized at concatenation, not at capture. The CPU crates pin
sparkplug's semantics, so a ported kernel can be checked against them.

## 12. Decision of 2026-12-23: the MTP block is the drafter, and I train no EAGLE-3 of my own

### 12.1 The decision

**The MTP block that ships in the model's checkpoint is the drafter that Sparkplug relies on and improves.
Training a 3-tap EAGLE-3 drafter of my own is set aside.** Decision 1 above stays as it was written, for a
drafter that somebody else publishes: such a file can be grafted and measured, and
[V2_MTP_DRAFTER.md](../V2_MTP_DRAFTER.md) §9 has what the newest one did on this engine. What changes is where the
work goes. `tools/eagle3_hass_train` is no longer the road to a faster one-Spark step; the block that comes with the
model is, realigned to the trunk it runs beside when that trunk changes.

### 12.2 The source

NVIDIA, "Co-Designing AI Models Using Speculative Decoding for Faster LLM Inference", 2026-09-02,
<https://developer.nvidia.com/blog/co-designing-ai-models-using-speculative-decoding-for-faster-llm-inference/>,
read on 2026-12-23. Its Table 1 compares draft mechanisms. The two columns that this decision is about, cell for
cell `[PUBLISHED: the article, Table 1]`:

| Row of Table 1 | EAGLE-3 | MTP |
|---|---|---|
| Release method | "Separate post-training head" | "Part of the base model checkpoint" |
| Training cost | "1-10B additional tokens after target training" | "Usually trained with the target during pretraining" |
| Speculation cost per D tokens | "1 layer, serial" | "1 layer, serial" |
| Best for | "Not recommended – lower AL than MTP" | "Best for larger models on GPUs" |

AL is the article's acceptance length. Under "Selecting a draft mechanism" it says of a target that changes
`[PUBLISHED: the article]`:

> Fine-tuning the target model can change its output distribution and hidden representations. Learned drafters
> trained for a particular target checkpoint can therefore lose acceptance even when the target model improves.
> After changing the target, remeasure AL on representative workloads.

> MTP is part of the target model and should continue to be trained during fine-tuning or be realigned in a
> dedicated follow-up stage. Target-attached drafters such as EAGLE-3, DFlash, and DSpark use the target’s hidden
> states and will need to be adapted to the updated checkpoint with additional training.

The article gives no acceptance figure for EAGLE-3 in its text and no count of training tokens outside Table 1.
Nothing else is taken from it here.

### 12.3 Why

- **The cost of the two drafters is the same, and one of them is already paid for.** Both run one layer for each
  draft, one after the other. The MTP block is in the checkpoint; an EAGLE-3 head is 1 to 10 billion tokens of
  training behind the target's, by the table above. The file of §2.2 was trained on 1.84 M tokens and its successor
  on 19,996 prompts `[PUBLISHED: HF model card]`: three orders of magnitude below that range.
- **The article's own verdict is "lower AL than MTP".** For the newest published 3-tap file on this model I measured something
  else: level with the MTP block at K = 1, +0.7 to +1.3 % tokens a step at K = 2, and in tok/s between −9 and +11 % by the kind of
  text ([V2_MTP_DRAFTER.md](../V2_MTP_DRAFTER.md) §9.2). So this reason does not carry the decision here. It is still no gain
  that would pay for training a head.
- **A drafter follows its target.** Sparkplug's trunk is not the checkpoint's: recipe `w25` stores the routed
  experts in 2.25 bits and recipe `mxfp4` in the checkpoint's own 4 bits. A drafter that was trained beside one of
  them is, by the passage above, to be measured again beside the other. So whatever is realigned has to start from
  the artifact that is served, and the MTP block is the part that the passage names for it.

### 12.4 What stays

Nothing is deleted. `crates/sparkplug-eagle3` (inventory, graft, loader, forward, replay, export),
`sparkplug convert --base … --eagle3 …`, the fusion in the step programs and its device test
(`crates/sparkplug-cuda/tests/eagle3.rs`), `sparkplug export-taps` and `tools/eagle3_hass_train` stay, and stay opt-in:
an artifact without `mtp.eagle3.fc_3tap` runs the plain MTP block, as before. The trainer and the capture are also
what a realignment of the MTP block would use: the plain drafter is the same 24 tensors without the fusion matrix
(`DrafterKind::Plain`, §2.6). Gate G-TAP2 stays open. G-TAP3 has its first answer, for one published file (§6).

### 12.5 What follows from it

- [V2_MTP_DRAFTER.md](../V2_MTP_DRAFTER.md): which weights of the MTP block could be realigned, what of the
  existing tools serves that, what is missing, what it would cost on one GB10, what it could gain, and the gates.
  It also assesses FuseSpec (arXiv 2612.37709), where the target drafts for itself, and compares three drafters on
  the same model: the MTP block, a published 3-tap EAGLE-3 and a published DFlash-2.
- [ROADMAP.md](../ROADMAP.md), track 5, and [ADR-012](ADR-012-200tps-c1-roofline-and-rd-plan.md), E-S3, name the
  MTP block as the candidate that is pursued.
- No training was started for this decision.

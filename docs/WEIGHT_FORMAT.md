# sparkplug — The `.splug` artifact format (version 1.0)

Status: as built on `main` at `359a852`. Projections made before there was a measurement keep their tags; what the
GB10 measured since is in §7.6. Date: 2026-12-23.
Terms in **bold** on first use are defined in [GLOSSARY.md](GLOSSARY.md). The decision to have a
dedicated format is recorded in [ADR-002](ADRs/ADR-002-gb10-unified-memory-mmap-format.md); the
quantization recipes in [ADR-004](ADRs/ADR-004-w25-int4-mxfp8-quantization-recipe.md) and
[ADR-018](ADRs/ADR-018-mxfp4-experts-by-default.md), which made `mxfp4` the default.

## 0. Sources and tags

Every number in this document is either *defined* by this specification (layout constants) or carries
one of these tags:

| Tag | Meaning |
|---|---|
| `[CKPT]` | Read from `/path/to/nemochonk-nano/` on Spark A (`params.json`, SafeTensors headers, `tekken.json`) |
| `[W25BIN]` | Read from the header and directory of `/path/to/moe_wht64_ldlq_225.bin` |
| `[WT:path]` | Read from the baseline source tree `<baseline-vllm-tree>/` (vLLM fork at commit `f3884eb`) |
| `[SCU:path]` | Read from the spark.cu source tree `<spark-cu-tree>/` |
| `[STUDY §n]` | `STUDY.md`, section n: a study of the baseline that is not part of this repository |
| `<baseline-run>/` | The recorded benchmark run of the baseline (`SUMMARY.md`, `evidence/`), which is not part of this repository either |
| `[TOOL]` | Computed by `tools/byte_budget.py` (this repository) from `[CKPT]` headers and `[W25BIN]`; reproducible with the command in §8.4 |
| `[HF]` | Read from the files of a released model on Hugging Face: its configuration, SafeTensors headers and tokenizer ([ADR-014](ADRs/ADR-014-muse-qwen4.md) has the revisions) |
| `[TEST]` | Asserted by a test of this repository |
| `[ESTIMATE]` | Projection; derivation given inline |
| `[UNVERIFIED]` | Depends on GB10/CUDA behaviour that could not be probed while this was written (the GPU was busy) |

**Extension.** The canonical extension is **`.splug`**. `.spkg` was rejected: it is already the
extension of legacy SageMath packages and is one character away from Synology `.spk` and SharePoint
`.sppkg`. `.splug` reads as the project name and collides with no known extension. No other extension
is recognised by any sparkplug command.

---

## 1. Design goals

1. **Zero-copy on unified memory.** The file *is* the in-memory model. A tensor's bytes on disk are the
   bytes a kernel reads; loading performs no transformation, allocation proportional to model size, or
   copy in the preferred **residency tier** (§7).
2. **Kernel-native layouts.** Each tensor is stored in the exact order its streaming kernel consumes
   (tensor-core fragment order for dense matrices, the proven CHW25V01 order for W25).
3. **Alignment that the hardware and the kernel can exploit.** 128 bytes for a warp's coalesced load,
   4 KiB for the base page, 2 MiB for section mapping and registration.
4. **Self-describing and checkable.** Fixed-size little-endian records, an embedded copy of the model
   configuration and tokenizer, CRC32C on everything small, BLAKE3 on everything large.
5. **Deterministic.** The same inputs and converter version produce the same bytes.

Non-goals: streaming download, partial files, compression, encryption, in-place update, big-endian hosts.

---

## 2. Conventions

- All integers and floats are **little-endian**. Offsets are absolute file offsets in bytes unless stated.
- `u8/u16/u32/u64` unsigned integers; `f32` IEEE-754 binary32; `FP16` IEEE binary16; `BF16` bfloat16;
  `E4M3` FP8 with 4 exponent and 3 mantissa bits (`float8_e4m3fn`); `E2M1` FP4; `E8M0` an unsigned
  exponent byte `e` meaning `2^(e−127)`.
- A matrix `W[N, K]` has `N` output rows and `K` input columns: `y[n] = Σ_k W[n,k]·x[k]`. This is the
  orientation of every checkpoint tensor `[CKPT]`.
- **Padding is zero-filled.** Readers may reject non-zero padding.
- Three alignment constants, also stored in the header so that a reader never hard-codes them:

| Constant | Value | Applies to | Why |
|---|---:|---|---|
| `ALIGN_TILE` | 128 B | start and size of every **tile** record; start of every plane inside a tile | One warp-wide coalesced load of 32 four-byte words is 128 B. It is also the commonly documented NVIDIA cache-line size `[ASSUMPTION: not read from the device]`. |
| `ALIGN_TENSOR` | 4,096 B | start of every tensor, every metadata blob, the footer | Base page size of Spark A (`Hugepagesize: 2048 kB` with 4 KiB base pages) `[MEASURED: /proc/meminfo]`. A tensor never shares a page with another, so `madvise`/`mlock` can be per tensor. |
| `ALIGN_SECTION` | 2,097,152 B | start of every payload **section** | PMD size: lets the page cache map a section with 2 MiB entries when the filesystem provides large folios, and lets each section be registered with CUDA independently. |

A file may promise more than these three and not less. The place and the stride of every tensor are held to what the
header promises, and a kernel loads whole tile lines: so a reader rejects a header in which `align_tile`,
`align_tensor` or `align_section` is no power of two or is below the constant of this version.

---

## 3. File structure

```
offset 0
┌───────────────────────────────────────────────────────────────┐
│ FileHeader (256 B) + zero padding to 4 KiB                    │  page 0
├───────────────────────────────────────────────────────────────┤
│ SectionTable   section_count × 64 B          (4 KiB aligned)  │
│ TensorTable    tensor_count × 128 B          (4 KiB aligned)  │  index region
│ StringTable    UTF-8 names, NUL-terminated   (4 KiB aligned)  │
│ META_PARAMS / META_TOKENIZER_JSON / META_TOKTAB /             │
│ META_PROVENANCE              (each 4 KiB aligned)             │
├─────────────── payload_offset (2 MiB aligned) ────────────────┤
│ TRUNK section      dense trunk, block order                   │
│ HEAD section       LM head (INT4-g32) + Q2 screen             │
│ MTP section        MTP drafter + draft head                   │  payload
│ EMBED section      token embeddings                           │
│ EXPERTS sections   one per routed MoE, block order            │
│ NGRAM section      the n-gram table of a Qwen4 MoE model      │
├─────────────── footer_offset (4 KiB aligned) ─────────────────┤
│ FileFooter (64 B) + zero padding to 4 KiB                     │
└───────────────────────────────────────────────────────────────┘
file_bytes
```

Sections are ordered hot to cold: everything a decode step always reads comes first, then row-gathered
embeddings, then the sparsely read routed experts. The n-gram table comes last: no residency tier takes it
(§7.3), and so everything that one does take is one range of the file.

### 3.1 FileHeader — 256 bytes at offset 0

| Offset | Size | Type | Field | Value / meaning |
|---:|---:|---|---|---|
| 0 | 8 | bytes | `magic` | `53 50 4C 55 47 0D 0A 1A` (`"SPLUG\r\n\x1A"`) |
| 8 | 4 | u32 | `version_major` | 1 |
| 12 | 4 | u32 | `version_minor` | 0 |
| 16 | 4 | u32 | `header_bytes` | 256 |
| 20 | 4 | u32 | `endian_tag` | `0x01020304` (reads as `04 03 02 01` on disk) |
| 24 | 8 | u64 | `file_bytes` | total file size |
| 32 | 8 | u64 | `flags` | bit 0 `HAS_MTP`, bit 1 `HAS_Q2_SCREEN`, bit 2 `HAS_TOKTAB`, bit 3 `REPRODUCIBLE`, bit 4 `HAS_VISION` (the image encoder of §4.7 is there); others 0 |
| 40 | 4 | u32 | `arch_id` | 1 = `nemochonk_nano`; 2 = `dense_gqa` (§4.4); 3 = `qwen4_moe` (§4.6); 0x8000_0001 = `tiny_fixture`, 0x8000_0002 = `tiny_dense`, 0x8000_0003 = `tiny_qwen4` (tests) |
| 44 | 4 | u32 | `recipe_id` | 1 = `w25-int4-mxfp8`; 2 = `mxfp4`; 3 = `int4` (dense GQA, §4.4); 4 = `int4-fp8`, 5 = `fp8`, 7 = `nvfp4` (Qwen4 MoE, §4.6); 6 = `packed-int4` (Muse-Glimmer, §4.5) |
| 48 | 8 | u64 | `section_table_offset` | 4,096 |
| 56 | 4 | u32 | `section_count` | |
| 60 | 4 | u32 | `section_entry_bytes` | 64 |
| 64 | 8 | u64 | `tensor_table_offset` | |
| 72 | 4 | u32 | `tensor_count` | |
| 76 | 4 | u32 | `tensor_desc_bytes` | 128 |
| 80 | 8 | u64 | `string_table_offset` | |
| 88 | 8 | u64 | `string_table_bytes` | |
| 96 | 8 | u64 | `payload_offset` | offset of the first payload section |
| 104 | 8 | u64 | `index_used_bytes` | end offset of the last metadata blob (informational) |
| 112 | 4 | u32 | `align_tile` | 128 |
| 116 | 4 | u32 | `align_tensor` | 4,096 |
| 120 | 4 | u32 | `align_section` | 2,097,152 |
| 124 | 4 | u32 | `checksum_kind` | bit 0 CRC32C present, bit 1 BLAKE3 present; v1 writes 3 |
| 128 | 32 | bytes | `index_blake3` | BLAKE3-256 of file bytes `[4096, payload_offset)` |
| 160 | 32 | bytes | `payload_blake3` | BLAKE3-256 of the concatenated 32-byte digests of all payload sections, in section-table order; a reader also takes the digest that leaves out the sections of kinds it does not know |
| 192 | 16 | bytes | `uuid` | the first 16 bytes of `payload_blake3` when `REPRODUCIBLE`, else of a BLAKE3 over it, the time and the process id |
| 208 | 8 | u64 | `created_unix_s` | 0 when `REPRODUCIBLE` |
| 216 | 8 | u64 | `footer_offset` | |
| 224 | 28 | bytes | `reserved` | zero |
| 252 | 4 | u32 | `header_crc32c` | CRC32C of bytes `[0, 252)` |

CRC32C is the Castagnoli CRC (polynomial `0x1EDC6F41`, reflected, initial value and final XOR
`0xFFFFFFFF`), computed with the Armv8 CRC instructions on Spark A.

**Version rules.** A reader rejects a file whose `version_major` differs from its own. A higher
`version_minor` is accepted: minor versions may only add section kinds, tensor roles and tensor formats.
A reader rejects a file in which a role it *requires* uses a format it does not know, and ignores
sections and roles it does not know. A section of an unknown kind may start at any byte, but it lies wholly in the
index region or wholly between `payload_offset` and `footer_offset`, and does not overlap another section. `--verify`
does not take its bytes for padding; of what is in it, it checks the CRC32C of the tensors.

**Limits.** The index region, `[4096, payload_offset)`, is read and hashed before anything in it can be trusted. A
reader takes one of 1 GiB at most and rejects a header that promises more, before it reads it; a converter refuses to
write one. A file has at most 65,536 sections, as many as the 16 bits can name in which a tensor says which is its
own: a writer refuses more. The three alignment fields are at least this version's constants (§2).

### 3.2 SectionEntry — 64 bytes

| Offset | Size | Type | Field | Meaning |
|---:|---:|---|---|---|
| 0 | 4 | u32 | `kind` | see below |
| 4 | 4 | u32 | `index` | block index for `EXPERTS`; 0 otherwise |
| 8 | 8 | u64 | `offset` | `ALIGN_SECTION`-aligned for payload kinds, `ALIGN_TENSOR`-aligned for metadata kinds, any byte for a kind the reader does not know |
| 16 | 8 | u64 | `bytes` | used bytes (from `offset` to the end of the last tensor in the section) |
| 24 | 4 | u32 | `crc32c` | CRC32C of the used bytes for metadata kinds; 0 for payload kinds (tensors carry their own) |
| 28 | 4 | u32 | `flags` | bit 0 `HOT` (read on every decode step), bit 1 `OPTIONAL` |
| 32 | 32 | bytes | `blake3` | BLAKE3-256 of the used bytes |

| `kind` | Name | Content |
|---:|---|---|
| 1 | `META_PARAMS` | the checkpoint's `params.json`, byte for byte |
| 2 | `META_TOKENIZER_JSON` | the checkpoint's tokenizer file, `tekken.json` or `tokenizer.json`, byte for byte (§5.2) |
| 3 | `META_TOKTAB` | pre-parsed tokenizer table (§5.3) |
| 4 | `META_PROVENANCE` | UTF-8 JSON (§5.4) |
| 16 | `TRUNK` | dense trunk tensors of all 40 blocks, in block order, in execution order inside a block |
| 17 | `HEAD` | LM head and Q2 screen |
| 18 | `MTP` | MTP drafter, draft head, shortlist |
| 19 | `EMBED` | token embedding table |
| 20 | `EXPERTS` | the routed experts of one MoE |
| 21 | `NGRAM` | the n-gram table of a Qwen4 MoE model (§4.6): the last section, not `HOT` |
| 22 | `VISION` | the image encoder (§4.7): optional, behind all others, not `HOT` |

### 3.3 TensorDesc — 128 bytes

| Offset | Size | Type | Field | Meaning |
|---:|---:|---|---|---|
| 0 | 4 | u32 | `name_off` | offset of the tensor's name in the string table |
| 4 | 2 | u16 | `name_len` | bytes, without the terminating NUL |
| 6 | 2 | u16 | `role` | `TensorRole` (§4.1) |
| 8 | 2 | u16 | `layer` | block index; the number after the last block's for the MTP block or draft layer (40 in NemoChonk-Nano and Qwen4-35B-A3B); `0xFFFF` for global tensors |
| 10 | 2 | u16 | `format` | `TensorFormat` (§6) |
| 12 | 2 | u16 | `section_index` | index into the section table |
| 14 | 2 | u16 | `rank` | number of valid `shape` entries |
| 16 | 8 | u64 | `offset` | absolute, `ALIGN_TENSOR`-aligned |
| 24 | 8 | u64 | `bytes` | stored bytes, including intra-tensor padding |
| 32 | 16 | u32[4] | `shape` | logical shape, e.g. `[N, K]`; the entries after `rank` are 0 |
| 48 | 4 | u32 | `group` | quantization group size along `K` (32, 64, 128 for `FP8B128`, 16 for `NVFP4` or 256 for `PACKED_INT4G256`), 0 if none |
| 52 | 4 | u32 | `tile_rows` | 16 for tiled formats, 1 for a table of `PACKED_INT4G256` (§6.10), 0 otherwise |
| 56 | 8 | u64 | `stride_bytes` | bytes per tile (tiled formats), per expert (expert formats) or per row (raw formats) |
| 64 | 32 | u64[4] | `sub_offsets` | plane offsets inside one tile or one expert record |
| 96 | 8 | u64 | `aux` | format-specific: the WHT64 sign mask for `W25Q2`; the FP32 bits of the tensor's one scale for `RAW_E4M3`; for `MXFP4_S2` the byte of a record at which the packed scales begin; 0 otherwise |
| 104 | 4 | u32 | `crc32c` | CRC32C of the tensor's `bytes` |
| 108 | 4 | u32 | `flags` | bit 0 `LOSSLESS_FROM_SOURCE` (stored values round-trip the checkpoint exactly) |
| 112 | 16 | bytes | `reserved` | zero |

Tensor names are stable identifiers of the form `blk.<b>.<role>` (for example `blk.3.dsa.qkv_proj`,
`blk.3.moe.experts`), `mtp.<role>`, `head.<role>`, `embed.tok`. The TensorTable is sorted by `offset`.

### 3.4 FileFooter — 64 bytes at `footer_offset`

| Offset | Size | Type | Field |
|---:|---:|---|---|
| 0 | 8 | bytes | `magic_end` = `"SPLUGEND"` |
| 8 | 8 | u64 | `file_bytes` (copy) |
| 16 | 4 | u32 | `header_crc32c` (copy) |
| 20 | 4 | u32 | `footer_crc32c` (CRC32C of footer bytes `[0, 20)`) |
| 24 | 32 | bytes | `payload_blake3` (copy) |
| 56 | 8 | bytes | zero |

The footer exists to detect truncation with one `pread` and to prove the converter finished: the
converter writes the header last, after the footer and `fsync`.

---

## 4. Tensor inventory

### 4.1 Roles

A role says *what a tensor is for*; `ModelArch::required_tensors` ([ARCHITECTURE.md](ARCHITECTURE.md) §3.2)
lists the (role, layer) pairs an architecture needs for a recipe. The table is NemoChonk-Nano's; the
dense GQA architecture's roles (`MLP_W3`, `ATTN_QKV`, `ATTN_OPROJ`, `ROPE_INV_FREQ`) are in §4.4, and those
that only Qwen4 MoE has (0x00A0–0x00AE) in §4.6, those of Muse-Glimmer's drafter (0x00C0–0x00CD) in §4.5, and those of
the image encoder (0x00E0–0x00EE) in §4.7. Its
last two rows, `MTP_FC_3TAP` and `MTP_TAPS`, are the EAGLE-3 drafter's (ADR-013): the graft of `sparkplug-eagle3`
writes them into a finished artifact (`graft::graft`; the command is `sparkplug convert --base FILE.splug --eagle3
FILE.safetensors`). A conversion from a checkpoint does not write them.

| Value | Role | Per | Logical shape | Checkpoint source `[CKPT]` |
|---:|---|---|---|---|
| 0x0001 | `EMBED_TOK` | model | [262144, 3072] | `tok_embeddings.weight` |
| 0x0002 | `FINAL_NORM` | model | [3075] | `norm.weight` [3072] ‖ `wide_residual_readout.read_logit` [3] |
| 0x0010 | `RESID_MIXER_NORM` | block | [3072] | `layers.{s}.attention_norm.weight` |
| 0x0011 | `RESID_MIXER_LOGITS` | block | [3, 3] | `layers.{s}.attention_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` |
| 0x0012 | `RESID_FFN_NORM` | FFN | [3072] | `layers.{f}.ffn_norm.weight` |
| 0x0013 | `RESID_FFN_LOGITS` | FFN | [3, 3] | `layers.{f}.ffn_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` |
| 0x0014 | `MOE_SHORTCUT` | MoE | [3075] | `layers.{s}.shortcut_moe_pre_norm.weight` [3072] ‖ `layers.{s}.shortcut_moe_reader.read_logit` [3] |
| 0x0020 | `GDP_WQKV_GATE` | GDP | [18432, 3072] | `attention.{wq, wk, wv, wo_gate}.weight` stacked in that order |
| 0x0021 | `GDP_DECAY_BETA` | GDP | [96, 3072] | `attention.w_decay.weight` [24] ‖ `attention.w_beta.weight` [72] |
| 0x0022 | `GDP_CONV` | GDP | [16896, 4] | `attention.{q, k, v}_conv1d.weight` stacked |
| 0x0023 | `GDP_DECAY_PARAMS` | GDP | [2, 24] | `attention.decay.A_log`, `attention.decay.dt_bias` |
| 0x0024 | `GDP_ONORM` | GDP | [1536] | `attention.o_norm.weight` |
| 0x0025 | `GDP_OPROJ` | GDP | [3072, 1536] | `attention.wo.weight` |
| 0x0030 | `DSA_QKV` | DSA | [4608, 3072] | `attention.{wq, wk, wv}.weight` stacked (+ `qscale_weight`) |
| 0x0031 | `DSA_OPROJ` | DSA | [3072, 4096] | `attention.wo.weight` (+ `qscale_weight`) |
| 0x0032 | `DSA_IDX_WQ` | DSA | [512, 3072] | `attention.indexer.wq_b.weight` (+ `qscale_weight`) |
| 0x0033 | `DSA_IDX_WK_WP` | DSA | [132, 3072] | `attention.indexer.wk.weight` [128] ‖ `attention.indexer.weights_proj.weight` [4] |
| 0x0034 | `DSA_IDX_QNORM` | DSA | [2, 3072] | `attention.indexer.q_input_norm.{weight, bias}` |
| 0x0035 | `DSA_IDX_KNORM` | DSA | [2, 128] | `attention.indexer.k_norm.{weight, bias}` |
| 0x0040 | `MLP_W1` | dense MLP | [12288, 3072] | `layers.{f}.ffn.ffn.w1.weight` |
| 0x0041 | `MLP_W2` | dense MLP | [3072, 12288] | `layers.{f}.ffn.ffn.w2.weight` |
| 0x0050 | `MOE_GATE` | MoE | [512, 3072] | `layers.{s}.gate.weight` |
| 0x0051 | `MOE_ROUTER_BIAS` | MoE | [512] | `layers.{s}.router_biases` |
| 0x0052 | `MOE_LATENT_DOWN` | MoE | [768, 3072] | `layers.{s}.routed_expert_down_proj.weight` |
| 0x0053 | `MOE_LATENT_NORM` | MoE | [768] | `layers.{s}.routed_expert_norm.weight` |
| 0x0054 | `MOE_LATENT_UP` | MoE | [3072, 768] | `layers.{s}.routed_expert_up_proj.weight` |
| 0x0055 | `MOE_SHARED_W1` | MoE | [4096, 3072] | `layers.{s}.shared_experts.w1.weight` |
| 0x0056 | `MOE_SHARED_W2` | MoE | [3072, 4096] | `layers.{s}.shared_experts.w2.weight` |
| 0x0057 | `MOE_EXPERTS` | MoE | 512 experts | W25 file (recipe 1) or `layers.{s}.experts.{e}.{w1,w2}.{weight,weight_scale}` (recipe 2) |
| 0x0060 | `HEAD_INT4` | model | [262144, 3072] | `output.weight` |
| 0x0061 | `HEAD_Q2_CODES` | model | [16384, 48, 64] | derived from `output.weight` (§6.7) |
| 0x0062 | `HEAD_Q2_PARAMS` | model | [16384, 48, 16, 2] | derived from `output.weight` (§6.7) |
| 0x0070 | `MTP_NORMS` | MTP | [6, 3072] | `mtp_norm_e`, `mtp_norm_h`, `mtp_layers.0.attention_norm`, `mtp_layers.0.ffn_norm`, `mtp_layers.0.shortcut_moe_pre_norm`, `mtp_norm` (`.weight`), in this order |
| 0x0071 | `MTP_EAGLE` | MTP | [3072, 6144] | `mtp_linear.weight` |
| 0x0072 | `MTP_DRAFT_HEAD` | MTP | [R, 3072] | rows of `output.weight` selected by the shortlist; R = shortlist length |
| 0x0073 | `MTP_SHORTLIST_IDS` | MTP | [R] | the shortlist, strictly increasing u32 token ids |
| 0x0074 | `MTP_IDX_NORMS` | MTP | [2, 3200] | `mtp_layers.0.attention.indexer.{q_input_norm, k_norm}.{weight, bias}` |
| 0x0075 | `MTP_FC_3TAP` | MTP | [3072, 9216] | `mtp_fc_3tap` of the EAGLE-3 drafter's own file, not of the checkpoint ([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §2.4) |
| 0x0076 | `MTP_TAPS` | MTP | [3] | `RAW_U32`: the trunk layers the 3-tap drafter reads, {2, 20, 39} (ADR-013 §2.4) |

`{s}` is the mixer's **sublayer** index and `{f}` the FFN's sublayer index; a latent MoE's tensors are
stored under its mixer's sublayer index in the checkpoint (there is no `layers.6`), a dense MLP's under
its own (`layers.1`, `3`, `69`, `71`) `[CKPT: SafeTensors headers]`. The MTP block reuses the `DSA_*` and
`MOE_*` roles with `layer = 40`, sourced from `mtp_layers.0.*`.

The pairing of `mtp_layers.0.{attention_norm, ffn_norm, shortcut_moe_pre_norm}` with the baseline's
`input_layernorm`, `post_attention_layernorm` and `shortcut_norm` `[WT:vllm/models/mistral/mistral_large5/nvidia/mtp.py:161-217]`
is inferred from names; the converter's M0 work item confirms it against the baseline's name mapping in
`model.py`, and parity test P-12 ([SPEC.md](SPEC.md) §9) would catch a wrong pairing.

### 4.2 Sublayer → block map `[CKPT: params.json hybrid_layer_pattern; TOOL]`

Pattern (72 characters): `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`

| | Blocks | Count |
|---|---|---:|
| GDP mixer | 0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 13, 14, 15, 16, 18, 19, 20, 21, 23, 24, 25, 26, 28, 29, 30, 31, 33, 34, 35, 37, 38, 39 | 32 |
| DSA mixer | 3, 7, 12, 17, 22, 27, 32, 36 (sublayers 5, 12, 21, 30, 39, 48, 57, 64) | 8 |
| Latent MoE | 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37 | 28 |
| Dense MLP | 0, 1, 38, 39 | 4 |
| No FFN | 2, 6, 11, 16, 21, 26, 31, 35 | 8 |

The W25 file's directory lists exactly the 28 latent-MoE mixer sublayers
`5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66`
`[W25BIN: directory, via TOOL]`.

### 4.3 Formats per role, per recipe

| Role | Recipe `w25-int4-mxfp8` | Recipe `mxfp4` (default) | Baseline runtime format `[STUDY §2.1]` |
|---|---|---|---|
| `GDP_WQKV_GATE`, `GDP_OPROJ` | `INT4G32_T16` | same | INT4 g32 |
| `MLP_W1/W2`, `MOE_SHARED_W1/W2` | `INT4G32_T16` | same | INT4 g32 |
| `DSA_QKV`, `DSA_OPROJ`, `DSA_IDX_WQ` | `MXFP8_T16` | same | MXFP8 |
| `MOE_LATENT_DOWN/UP` | `MXFP8_T16` | same | MXFP8 |
| `GDP_DECAY_BETA`, `GDP_CONV`, `DSA_IDX_WK_WP`, `MOE_GATE` | `RAW_BF16` | same | BF16 |
| all norms, logits, biases, decay params | `RAW_BF16` / `RAW_F32` (source dtype) | same | source dtype |
| `MOE_EXPERTS` (trunk) | **`W25Q2`** | **`MXFP4`** | W25 / MXFP4 (production before W25) |
| `MOE_EXPERTS` (MTP block) | `MXFP4` | `MXFP4` | MXFP4 ("MTP uses its original weights") |
| `HEAD_INT4`, `MTP_DRAFT_HEAD`, `MTP_EAGLE` | `INT4G32_T16` | same | INT4 g32 |
| `HEAD_Q2_*` | `Q2G64_CODES` / `Q2G64_PARAMS` | same | Q2 g64 screen |
| `EMBED_TOK` | `RAW_BF16` | same | BF16 |
| `MTP_SHORTLIST_IDS` | `RAW_U32` | same | — |

"Pure MXFP4" in the locked decisions is read here as *routed experts in the checkpoint's native MXFP4*;
the dense trunk keeps the same formats in both recipes. The vision encoder (3,339.2 MB in the baseline
`[STUDY §2.1]`) belongs to no recipe: `convert` stores it only when it is asked to, as published (§4.7).

### 4.4 Dense GQA artifacts (`dense_gqa`, recipe `int4`)

ADR-011's `dense` runtime profile serves the Llama-3 / Mistral-dense family: per block RMSNorm,
grouped-query attention with RoPE, RMSNorm, a SwiGLU MLP; no router, no routed experts. Every block
has the same tensors; `layer` is the block index.

| Value | Role | Per | Logical shape | Format | Consolidated source | Hugging Face source |
|---:|---|---|---|---|---|---|
| 0x0001 | `EMBED_TOK` | model | [V, d] | `RAW_BF16` | `tok_embeddings.weight` | `model.embed_tokens.weight` |
| 0x0002 | `FINAL_NORM` | model | [d] | `RAW_BF16` | `norm.weight` | `model.norm.weight` |
| 0x0010 | `RESID_MIXER_NORM` | block | [d] | `RAW_BF16` | `layers.{l}.attention_norm.weight` | `model.layers.{l}.input_layernorm.weight` |
| 0x0080 | `ATTN_QKV` | block | [(Hq + 2·Hkv)·hd, d] | `INT4G32_T16` | `layers.{l}.attention.{wq, wk, wv}.weight` stacked, q and k rows permuted | `model.layers.{l}.self_attn.{q, k, v}_proj.weight` stacked |
| 0x0081 | `ATTN_OPROJ` | block | [d, Hq·hd] | `INT4G32_T16` | `layers.{l}.attention.wo.weight` | `model.layers.{l}.self_attn.o_proj.weight` |
| 0x0012 | `RESID_FFN_NORM` | block | [d] | `RAW_BF16` | `layers.{l}.ffn_norm.weight` | `model.layers.{l}.post_attention_layernorm.weight` |
| 0x0040 | `MLP_W1` | block | [hidden, d] | `INT4G32_T16` | `layers.{l}.feed_forward.w1.weight` (gate) | `model.layers.{l}.mlp.gate_proj.weight` |
| 0x0042 | `MLP_W3` | block | [hidden, d] | `INT4G32_T16` | `layers.{l}.feed_forward.w3.weight` (up) | `model.layers.{l}.mlp.up_proj.weight` |
| 0x0041 | `MLP_W2` | block | [d, hidden] | `INT4G32_T16` | `layers.{l}.feed_forward.w2.weight` (down) | `model.layers.{l}.mlp.down_proj.weight` |
| 0x0082 | `ROPE_INV_FREQ` | model | [hd / 2] | `RAW_F32` | derived from the parameters | same |
| 0x0060 | `HEAD_INT4` | model | [V, d] | `INT4G32_T16` | `output.weight` (`tok_embeddings.weight` when tied) | `lm_head.weight` (`model.embed_tokens.weight` when tied) |
| 0x0061, 0x0062 | `HEAD_Q2_*` | model | as §4.1 | `Q2G64_*` | derived from the head (§6.7) | same |

Tensor names, in file order: per block `blk.<l>.attn_norm`, `blk.<l>.attn.qkv`, `blk.<l>.attn.o_proj`,
`blk.<l>.ffn_norm`, `blk.<l>.mlp.w1`, `blk.<l>.mlp.w3`, `blk.<l>.mlp.w2`; then `final.norm`,
`rope.inv_freq`, `head.lm`, the Q2 screen, `embed.tok`. `ATTN_QKV` stacks q, k, v rows (q heads, then the
KV heads' k, then their v); KV head `g` serves q heads `g·Hq/Hkv … (g + 1)·Hq/Hkv − 1`.

Sections: TRUNK (the blocks, `FINAL_NORM`, `ROPE_INV_FREQ`), HEAD, EMBED; no MTP, no EXPERTS. A shortlist,
`--w25` and the hybrid's recipes are refused for a dense checkpoint, and recipe `int4` for the hybrid.

**One RoPE layout: rotate-half.** The artifact pairs element `i` of a head with `i + hd/2` (Hugging
Face's convention). A consolidated checkpoint pairs `(2i, 2i + 1)` (interleaved); the converter permutes
the rows of each q and k head — artifact row `j·hd/2 + i` is source row `2i + j` — the permutation Hugging
Face's own conversion applies, and v rows stay. Both layouts of one model therefore convert to the same
payload (`payload_blake3` covers the payload sections only), and `sparkplug convert --verify` checks an
artifact against either.

**`ROPE_INV_FREQ`** is `f_i = θ^(−2i/hd)` for `i < hd/2`, scaled as the parameters say, computed in f64 and
rounded once to f32:

| `rope_type` | Frequency `i` |
|---|---|
| none | `f_i` |
| `linear` | `f_i / factor` |
| `llama3` | `f_i` for wavelengths `2π/f_i` below `original_max_position_embeddings / high_freq_factor`, `f_i / factor` above `… / low_freq_factor`, a smooth blend between |
| `yarn` | `f_i · (1 − r_i) + f_i / factor · r_i`, with `r_i` rising from 0 to 1 between the pairs that turn `beta_fast` and `beta_slow` times over the original context |

These are transformers' formulae; `crates/sparkplug-format/tests/data/rope_tables.py` evaluates them
independently in decimal arithmetic, and converter and runtime both match its tables bit for bit.
transformers evaluates them in f32: run on the same 18 cases (`rope_ref.py`, next to it), its own functions
land at most 5 units in the last place from the exact tables, with the same attention factors.
Kernel K15 rotates position `p` by `θ_i = f32(p) · inv_freq[i]` (f32), sine and cosine in f64.

**YaRN's attention factor** multiplies `cos` and `sin`, for q and k alike. The rotation is linear, so the
converter multiplies the q and k rows of `ATTN_QKV` by it instead and the kernels need no parameter; the
provenance notes say so. The scaled rows are quantized like any others.

**Spellings.** One rotation is written as `rope_theta` + `rope_scaling` (transformers 4), as `rope_parameters`
with the base inside, possibly once per layer type (transformers 5), or as `rope_theta` + `yarn` with
`beta`/`alpha` for `beta_fast`/`beta_slow` and `apply_scale: false` for an attention factor of 1 (Mistral's
`params.json`). All convert to one canonical form (§5.1) and one payload. A parameter given twice with two
values is refused, as readers differ in which one they take.

**Refused, with the name of the key:** other rotations (dynamic NTK, LongRoPE, partial or per-layer-type
rotation, Llama-4 attention scaling), and **every key of the parameter file that is set and that the
converter does not know**. It cannot tell whether such a key changes the model, and an artifact of another
model loads, verifies and generates fluent text. Keys that only say how a model was trained, saved or is
sampled from (`torch_dtype`, `initializer_range`, …) pass. A value of the wrong type is an error, not a
missing key.

**Checks that find a misread rotation later.** The runtime computes the table again from the canonical
parameters and refuses an artifact whose `ROPE_INV_FREQ` is another one. `sparkplug convert --verify` with the
checkpoint also derives the canonical parameters again and compares them. Converters before 2026-12-21 read
only `rope_theta` and `rope_scaling`: an artifact they made from a `config.json` of transformers 5, or from a
`params.json` with `yarn`, has a base of 10,000 or no scaling, agrees with itself, and has to be converted
again; only that second check can tell.

**Every tensor of a dense checkpoint is accounted for:** it is read, left out by name (§4.5's vision tower;
rotation tables that some checkpoints store and every reader computes), or the conversion stops and names it.

**Not converted:** projection biases (`attention_bias`, `mlp_bias`), activations other than SiLU,
vision encoders (`vision_encoder`, `model_type` `mistral3`), `model_type`s other than `llama`, `mistral`,
`ministral3` (only with `llama_4_scaling_beta: 0`) and `muse_glimmer` (§4.5), quantized checkpoints (`quantization`,
`quantization_config`), and F16 or F32 sources (BF16 only, as for the hybrid). A model of this section also needs
a Tekken tokenizer (`tekken.json`): its artifact speaks Mistral's chat format, whose control tokens no
`tokenizer.json` of these releases has under the same names. So Llama-3 checkpoints and Mistral releases with a
SentencePiece tokenizer (`tokenizer.model.v3`) do not convert yet, though the file format itself is read (§5.2).
A sliding window — one, or the shortest of a `params.json`'s list — caps the served context at the window (the
artifact's attention is full, which is exact inside it).

### 4.5 Muse-Glimmer text models (`dense_gqa` with a `muse_glimmer` block, recipe `packed-int4`)

Muse-Glimmer-1.5-30B (`model_type` `muse_glimmer`) is a vision-language model whose text side is dense GQA with
a block of its own ([ADR-014](ADRs/ADR-014-muse-qwen4.md) §2): RMS-normalised queries and keys, a sigmoid gate on the
attention's output, a norm after each sublayer as well as before it, three layers with a sliding window to every
one that sees everything and has no positions, normalised embeddings, and a multiplier and a softcap on the
logits. It converts to a `dense_gqa` artifact with §4.4's roles, names, order and sections.

**The source is the INT4 release,** `meta-models/Muse-Glimmer-1.5-30B-INT4`, and the artifact has its codes. The model
was trained with them, and the release says that codes made anew from its weights cost 3.1 to 3.7% in perplexity
([MUSE_W7.md](MUSE_W7.md) §1). A quantized module `<m>` has three tensors in the place of `<m>.weight`: `<m>.weight_packed`,
`<m>.weight_scale` and `<m>.weight_offset`. They go into one of `PACKED_INT4G256` (§6.10) and none of their numbers changes.
`auto` picks the recipe. The BF16 release is refused, and so is the recipe `int4` for either; an artifact that an earlier
version made with it still opens.

What a table can hold is folded into one:

| Role | Logical shape | Source, under `model.language_model.` | Stored |
|---|---|---|---|
| `EMBED_TOK` | [V, d] | `embed_tokens` | the codes, and behind each row the factor `1 / √(mean(x²) + ε)` that a lookup multiplies it with (§6.10). In an `int4` artifact, the products |
| `RESID_MIXER_NORM` | [2, d] | `layers.{l}.input_layernorm.weight`, then `….post_attention_layernorm.weight` | row 0 before the sublayer, row 1 after it: `w` as released, and the norm multiplies by `1 + w`, a sum in FP32. An `int4` artifact has `1 + w`, rounded to BF16 |
| `ATTN_QKV` | [(2·Hq + 2·Hkv)·hd, d] | `layers.{l}.self_attn.{q, k, v, gate}_proj` | stacked in that order, no row permuted |
| `ATTN_OPROJ` | [d, Hq·hd] | `layers.{l}.self_attn.o_proj` | |
| `RESID_FFN_NORM` | [2, d] | `layers.{l}.pre_feedforward_layernorm.weight`, then `….post_feedforward_layernorm.weight` | as above |
| `MLP_W1`, `MLP_W3`, `MLP_W2` | §4.4 | `layers.{l}.mlp.{gate, up, down}_proj` | |
| `FINAL_NORM` | [d] | `norm.weight` | as released: this one is not around zero, and the norm multiplies by it |
| `ROPE_INV_FREQ` | [2, hd/2] | derived | row 0 the frequencies, row 1 zeros: the rotation of a layer without positions. [hd/2] when there is none |
| `HEAD_INT4` | §4.4 | `lm_head` (not under the prefix) | no Q2 screen: it would stay off |

What no table can hold is the `block` object of the canonical parameters (§5.1). No value of the release is rounded. The
provenance notes name the folding, and `--verify` with the checkpoint derives it again.

**The drafter.** With `--drafter DIR`, the checkpoint of `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`, the artifact has
Meta's DFlash-2 drafter too: section `MTP`, layer `L + j` for the drafter's layer `j`, and the parameters' object `drafter`
(§5.1). It uses the model's embeddings without their factor, the model's head and its frequencies.

| Value | Role | Per | Logical shape (released) | Source |
|---:|---|---|---|---|
| 0x00C0 | `DFLASH_TAP_PROJ` | drafter | [d, 5·d] | `fc` |
| 0x00C1 | `DFLASH_NORMS` | drafter | [2, d] | `hidden_norm.weight` ‖ `norm.weight` |
| 0x00C2 | `DFLASH_QKV` | layer | [6144, d] | `layers.{j}.self_attn.{q, k, v}_proj` |
| 0x00C3 | `DFLASH_QK_NORM` | layer | [2, 128], `RAW_F32` | `….{q, k}_norm.weight` |
| 0x00C4 | `DFLASH_OPROJ` | layer | [d, 4096] | `….o_proj` |
| 0x00C5 | `DFLASH_LAYER_NORMS` | layer | [2, d] | `….input_layernorm.weight` ‖ `….post_attention_layernorm.weight` |
| 0x00C6, 0x00C7, 0x00C8 | `DFLASH_W1`, `DFLASH_W3`, `DFLASH_W2` | layer | as the model's | `….mlp.{gate, up, down}_proj` |
| 0x00C9 | `DFLASH_CONV_BASE` | layer | [2, 2, 2, d] | `….{attention, mlp}_conv.base_kernel` |
| 0x00CA | `DFLASH_CONV_PROJ` | layer | [3328, d] | `….{attention, mlp}_conv.kernel_projection.weight` |
| 0x00CB | `DFLASH_SEL_HIDDEN` | drafter | [256, d] | `candidate_selector.hidden_projection.weight` |
| 0x00CC, 0x00CD | `DFLASH_SEL_BEFORE`, `DFLASH_SEL_AFTER` | drafter | [V, 256] | `candidate_selector.{predecessor, successor}_codebook` |

The matrices whose source is a module are `PACKED_INT4G256`; the rest is `RAW_BF16`, as released.

**The vision tower is left out, by name:** the tensors under `model.vision_tower.`, `model.vision_adapter.` and
`model.vision_projection.`. The plan (`--dry-run`) counts them. The artifact is a text model; the image and
video tokens stay in the vocabulary with nothing behind them.

**The end of a generation** is `generation_config.json`'s `eos_token_id` when the file is there, else the text
config's. It matters here: a chat turn ends on `<|eot|>` (200008), and only `generation_config.json` says so.

**Refused:** a tied head, projection biases, YaRN's attention factor (the norm of q and k would divide it out of
the rows it is folded into), a `layer_rope_theta` with a base that is not `rope_parameters`' (the reference
implementation reads the list only as rotated or not), and an explicit null where the reference class accepts none.

The released checkpoint, planned from its headers: 2,772 tensors, of which 1,463 of text (27,854,780,928 parameters)
become 368 tensors of 14,369,536,000 bytes, and 1,309 of vision are left out. A decoded token reads 13,671,257,600 bytes
of them. The drafter's 153 tensors become 50 of 1,750,402,048 bytes.

**The tokenizer** is the checkpoint's `tokenizer.json` (§5.2), and only that file: a `tekken.json` next to it is not
looked at.

### 4.6 Qwen4 MoE artifacts (`qwen4_moe`, recipes `fp8`, `nvfp4` and `int4-fp8`)

Qwen4-35B-A3B (`model_type` `qwen4_moe`) has 40 blocks of a recurrent mixer (Gated DeltaNet) or a sparse attention
and an MoE of full-width SwiGLU experts, a residual of four streams that every sublayer mixes for itself, an
n-gram table before block 1 and a draft layer. [ADR-014](ADRs/ADR-014-muse-qwen4.md) §3 is the model, this section is
what an artifact holds of it. **An engine runs an `fp8` or an `nvfp4` artifact, on the reference backend only**
([ADR-014](ADRs/ADR-014-muse-qwen4.md) §3.8; §11 is the kernel work owed for a device), and refuses an `int4-fp8` one.
The model's CPU reference, `sparkplug_models::qwen4`, runs from each.

**The source is a quantized release**, `Qwen/Qwen4-35B-A3B-FP8` or `nvidia/Qwen4-35B-A3B-NVFP4`
([ADR-016](ADRs/ADR-016-qwen4-release.md) compares them). The codes of its experts and of its n-gram table go in as
they are. Everything else is BF16 there. **`nvfp4` is `fp8` with other experts:** those of the 40 blocks are `NVFP4`
(§6.11), those of the draft layer `RAW_BF16` [256, 1536, 2048], as NVIDIA left them, and the artifact has the same 660
tensors, 46,011,212,544 B `[TEST]`. Of Qwen's release two recipes can be made, which differ in what becomes of the BF16:

| | `fp8` | `int4-fp8` |
|---|---|---|
| a *linear* of the table below | `RAW_BF16`, the checkpoint's | `INT4G32_T16`, quantized here |
| a *factor* `1 + w` of a norm | `RAW_F32`, in which the model computes it | `RAW_BF16`, rounded |
| the matrices of a mix | as wide and as high as the checkpoint's | filled up to whole tiles (rule 1) |
| a Q2 screen of the head | none: it is made of INT4 codes | §6.7 |
| tensors, and their bytes | 660, 59,299,816,192 `[TEST]` | 662, 56,133,456,128 `[TEST]` |
| of which are not FP8 codes | 5,758,804,736 `[TEST]` | 2,592,444,672 `[TEST]` |

`--recipe auto` takes `fp8` for Qwen's release and `nvfp4` for NVIDIA's; the other one of the two is refused. `fp8` is the
release: nothing is quantized, every tensor has the flag of a lossless
copy, and transformers' logits are the reference for what runs it. `int4-fp8` has to be asked for by name, since a
linear in INT4 is another one than Qwen released. The BF16 release is checked whole and then refused by name: its
experts would have to be quantized here, which would make another model.

Shapes are the released model's. Sources are under `model.language_model.layers.{l}.`, or, where marked †, under
`model.language_model.` itself; ‖ stacks rows.

| Value | Role | Per | Logical shape | Format | Source |
|---:|---|---|---|---|---|
| 0x0010, 0x0012 | `RESID_MIXER_NORM`, `RESID_FFN_NORM` | block | [8192] | factor | `{attn, mlp}_hyper_connection.hc_norm.weight`, as `1 + w` |
| 0x00A0, 0x00A2 | `RESID_MIXER_MIX_IN`, `RESID_FFN_MIX_IN` | block | [260, 8192] | linear | `….input_mix_weight_down.weight` [256] ‖ `….block_inject_weight.weight` [4]; [272, 8192] in INT4 (rule 1) |
| 0x00A1, 0x00A3 | `RESID_MIXER_MIX_OUT`, `RESID_FFN_MIX_OUT` | block | [8192, 256] | linear | `….input_mix_weight_up.weight`, by element (rule 2) |
| 0x0020 | `GDP_WQKV_GATE` | recurrent | [12288, 2048] | linear | `linear_attn.in_proj_qkv.weight` ‖ `linear_attn.in_proj_z.weight` |
| 0x0021 | `GDP_DECAY_BETA` | recurrent | [64, 2048] | `RAW_BF16` | `linear_attn.in_proj_a.weight` ‖ `linear_attn.in_proj_b.weight` |
| 0x0022 | `GDP_CONV` | recurrent | [8192, 4] | `RAW_BF16` | `linear_attn.conv1d.weight`: q, k, v |
| 0x0023 | `GDP_DECAY_PARAMS` | recurrent | [2, 32] | `RAW_BF16` | `linear_attn.A_log` ‖ `linear_attn.dt_bias` |
| 0x0024 | `GDP_ONORM` | recurrent | [128] | `RAW_BF16` | `linear_attn.norm.weight`, as it is: one weight for all heads |
| 0x0025 | `GDP_OPROJ` | recurrent | [2048, 4096] | linear | `linear_attn.out_proj.weight` |
| 0x0080 | `ATTN_QKV` | attention | [9216, 2048] | linear | `self_attn.{q, k, v}_proj.weight`, rows rearranged: 16 q heads, 2 k heads, 2 v heads, 16 gates (rule 3) |
| 0x0081 | `ATTN_OPROJ` | attention | [2048, 4096] | linear | `self_attn.o_proj.weight` |
| 0x00A6 | `ATTN_QK_NORM` | attention | [2, 256] | factor | `self_attn.q_norm.weight` ‖ `self_attn.k_norm.weight`, as `1 + w` (rule 3) |
| 0x00A7 | `ATTN_IDX_QK` | attention | [640, 2048] | linear | `self_attn.indexer.index_qk_proj.weight`: 4 q heads, the key (rule 3) |
| 0x00A8 | `ATTN_IDX_NORM` | attention | [2, 128] | factor | `self_attn.indexer.{q, k}_layernorm.weight`, as `1 + w` (rule 3) |
| 0x0050 | `MOE_GATE` | block | [257, 2048] | `RAW_BF16` | `mlp.gate.weight` ‖ `mlp.shared_expert_gate.weight` |
| 0x0055 | `MOE_SHARED_W1` | block | [1024, 2048] | linear | `mlp.shared_expert.gate_proj.weight` ‖ `mlp.shared_expert.up_proj.weight` |
| 0x0056 | `MOE_SHARED_W2` | block | [2048, 512] | linear | `mlp.shared_expert.down_proj.weight` |
| 0x0057 | `MOE_EXPERTS` | block | [256, 512, 2048] | `FP8B128`; `NVFP4` in `nvfp4` | `mlp.experts.{e}.{gate, up, down}_proj.{weight, weight_scale_inv}` (§6.9); in NVIDIA's release `….{weight, weight_scale, weight_scale_2, input_scale}` (§6.11) |
| 0x00A9 | `NGRAM_PROJ` | n-gram layer | [10240, 2048] | linear | `ple.key_proj.weight` (a key per stream) ‖ `ple.value_proj.weight` |
| 0x00AA | `NGRAM_NORMS` | n-gram layer | [3, 8192] | factor | `ple.norm_key.weight` ‖ `ple.norm_query.weight` ‖ `ple.norm_conv.weight`, as `1 + w` |
| 0x00AB | `NGRAM_CONV` | n-gram layer | [8192, 4] | `RAW_BF16` | `ple.conv1d.weight` |
| 0x00AC | `NGRAM_TABLE` | n-gram layer | [160003584, 128] | `RAW_E4M3` | `ple.ple_embedding.ngram_embedding.shard_{i}.weight`, all parts stacked; `….weight_scale` in `aux` |
| 0x0002 | `FINAL_NORM` | model, draft | [8192] | factor | `hyper_connection_mixer.hc_norm.weight` †, as `1 + w` |
| 0x00A4 | `FINAL_MIX_IN` | model, draft | [256, 8192] | linear | `hyper_connection_mixer.input_mix_weight_down.weight` † |
| 0x00A5 | `FINAL_MIX_OUT` | model, draft | [8192, 256] | linear | `hyper_connection_mixer.input_mix_weight_up.weight` †, by element (rule 2) |
| 0x0082 | `ROPE_INV_FREQ` | model | [128] | `RAW_F32` | derived from the parameters: 32 frequencies, then zeros (rule 3) |
| 0x0060 | `HEAD_INT4` | model | [248320, 2048] | linear | `lm_head.weight`, under no prefix |
| 0x0061, 0x0062 | `HEAD_Q2_*` | model | as §4.1 | `Q2G64_*` | derived from the head's INT4 (§6.7); only in `int4-fp8` |
| 0x0001 | `EMBED_TOK` | model | [248320, 2048] | `RAW_BF16` | `embed_tokens.weight` † |
| 0x00AD | `DRAFT_PROJ` | draft | [4096, 2048] | linear | `mtp.fc_embedding.weight` ‖ `mtp.fc_hidden.weight` |
| 0x00AE | `DRAFT_NORMS` | draft | [10240] | factor | `mtp.pre_fc_norm_embedding.weight` ‖ `mtp.pre_fc_norm_hidden.weight`, as `1 + w` |

**The draft layer** has the number after the last block's (40) and the roles of an attention block, from
`mtp.layers.0.…`, and a last mix of its own, from `mtp.hyper_connection_mixer.…`. It uses the model's embeddings and
head. With `--shortlist` the artifact has one tensor more, `mtp.shortlist_ids` (0x0073, `RAW_U32`, §6.8): the tokens it
may draft. It has no draft head of its own then either: a kernel reads the listed rows where they stand in the head.

**Four rules arrange what the checkpoint has otherwise.** They let kernels that exist read this model
([ADR-014](ADRs/ADR-014-muse-qwen4.md) §5.3), and change no value:

1. *A mix in INT4 fills whole tiles.* With `R` the residual's rank and `R'` the next multiple of 32, a `MIX_IN` has the
   checkpoint's `R` rows, zeros up to row `R'`, a row per stream for its gain, and zeros up to a multiple of 16
   rows. So the gains begin a tile. The columns from `R` to `R'` of a `MIX_OUT` are zeros. The released rank is 256,
   a multiple of 32 already; the test fixture's is not. A last mix has no gains. In `fp8` there are no zeros: a
   `MIX_IN` is `R` rows and then the gains, a `MIX_OUT` has `R` columns.
2. *A mix weighs an element's streams side by side.* With `b` streams, row `b·i + s` of a `MIX_OUT` is element `i` of
   stream `s`. The checkpoint has one stream after another.
3. *A head that turns in part turns as a whole one.* Of an attention head's 256 elements and of an index head's 128,
   the first `r` = 64 turn, `i` with `i + r/2`; K15 turns `j` with `j + hd/2`. Within every q and k head, stored
   element `j` is therefore element `order[j]` of the checkpoint's, with `order` = `0 … r/2 − 1`, then the first half
   of the elements that do not turn, then `r/2 … r − 1`, then the other half. The elements of the q and k norms are
   in the same order; rows of v and of the gate are not permuted. `ROPE_INV_FREQ` has `θ^(−2i/r)` for `i < r/2` and
   zeros after them, for the wider of the two heads; the index reads the first 64.
4. *A norm's weight is the factor it multiplies by*, `1 + w`: in FP32, or rounded to BF16. The norm of the
   recurrent mixer's output is the one that the checkpoint has as a factor already, and it stays BF16.

Tensor names, in file order: per block `blk.<l>.mixer_{norm, mix_in, mix_out}`, then
`blk.<l>.gdp.{wqkv_gate, decay_beta, conv1d, decay, o_norm, o_proj}` or
`blk.<l>.attn.{qkv, o_proj, qk_norm, index.qk, index.norm}`, then `blk.<l>.ffn_{norm, mix_in, mix_out}` and
`blk.<l>.moe.{gate, shared.w1, shared.w2}`; `blk.<b>.ngram.{proj, norms, conv}`; `final.{norm, mix_in, mix_out}`;
`rope.inv_freq`; `head.lm` and the Q2 screen; `mtp.{proj, norms}`, the draft layer's block under `mtp.`,
`mtp.final.{norm, mix_in, mix_out}`, `mtp.moe.experts`; `embed.tok`; `blk.<l>.moe.experts`; `blk.<b>.ngram.table`.

Sections: TRUNK, HEAD, MTP, EMBED, EXPERTS (one per block), NGRAM.

**Refused:** any other recipe; `--w25`; a shortlist for a checkpoint without a draft layer, or with an id beyond the
vocabulary; an FP8 form with other blocks than 128 × 128; a set key of `config.json` that the converter does not know; n-gram hash constants, which
the checkpoint also stores, that are not the ones its parameters give, as every row would then belong to another
n-gram; a tensor that the converter does not read, but for the vision tower's (`model.visual.…`), which is left out by
name and counted.

The sizes above are planned from the released model's published shapes. Of either recipe's bytes the trunk's experts are
32,254,197,760, the n-gram table 20,480,458,752 and the draft layer's experts 806,354,944 `[TEST]`. Nobody has converted
the released weights here.

---

### 4.7 The image encoder (`VISION`, optional)

NemoChonk-Nano's checkpoint has an image encoder of 276 tensors in BF16, 3,339,231,232 bytes `[CKPT]`. An artifact has
it only if the conversion was asked for it (§8.1), as one section of kind 22, `VISION`, behind every other section and
marked `OPTIONAL`. The header then has the flag `HAS_VISION`. **An artifact without it has the bytes it always had**, and
the sections in front of it are the same bytes with it as without. `[TEST]`

Every tensor is `RAW_BF16`, copied from the checkpoint, and named as it is there, in the order of the table: first the
two of the model, then the nine of each block, then the last four. `d` = 2,048, `i` = 6,144, `t` = 3,072, 30 blocks.

| Value | Role | Per | Shape | Checkpoint source `[CKPT]` |
|---:|---|---|---|---|
| 0x00E0 | `VISION_PATCH_CONV` | model | [d, 3, 14, 14] | `vision_encoder.patch_conv.weight` |
| 0x00E1 | `VISION_LN_PRE` | model | [d] | `vision_encoder.ln_pre.weight` |
| 0x00E2 | `VISION_ATTN_NORM` | block | [d] | `vision_encoder.transformer.layers.{n}.attention_norm.weight` |
| 0x00E3–0x00E6 | `VISION_WQ`, `WK`, `WV`, `WO` | block | [d, d] | `….attention.{wq, wk, wv, wo}.weight` |
| 0x00E7 | `VISION_FFN_NORM` | block | [d] | `….ffn_norm.weight` |
| 0x00E8–0x00EA | `VISION_W1`, `W2`, `W3` | block | [i, d], [d, i], [i, d] | `….feed_forward.{w1, w2, w3}.weight` |
| 0x00EB | `VISION_PROJ_NORM` | model | [d] | `pre_mm_projector_norm.weight` |
| 0x00EC | `VISION_MERGER` | model | [d, 4·d] | `patch_merger.merging_layer.weight` |
| 0x00ED, 0x00EE | `VISION_ADAPTER_IN`, `_OUT` | model | [t, d], [t, t] | `vision_language_adapter.{w_in, w_out}.weight` |

Its sizes are those of `vision_encoder` in `META_PARAMS`, which every artifact has. The section is there whole or not at
all: `--verify` refuses one with a tensor missing, and one whose sizes are not those of the parameters.

**A server that does not take pictures never reads it.** No tier makes it resident, it is in no digest but its own and
`payload_blake3`, and the region that the device reads in place ends where it begins. One that takes them copies it to
device memory, tensor by tensor, and holds each against its CRC32C.

---

## 5. Metadata blobs

### 5.1 `META_PARAMS`

The checkpoint's `params.json` verbatim (3,908 B `[CKPT]`). The engine parses it once at load; it is the
only source of architecture hyper-parameters at run time.

A dense GQA artifact (§4.4) stores its **canonical parameters** instead, the same for both source layouts
of one model: `sparkplug_arch` (`dense_gqa` or `tiny_dense`), `dim`, `n_layers`, `head_dim`, `hidden_dim`,
`n_heads`, `n_kv_heads`, `norm_eps`, `vocab_size`, `rope_theta`, `rope_scaling` (null or the scaling
object), `max_position_embeddings`, `tied_embeddings`, and `rope_layout: "rotate_half"`. From a
consolidated `params.json` the defaults are Mistral's (`head_dim = dim / n_heads`, `n_kv_heads = n_heads`,
`norm_eps` 1e-5, `rope_theta` 10,000, a context of 32,768 when none is named); from a Hugging Face
`config.json` the keys are `hidden_size`, `num_hidden_layers`, `intermediate_size`,
`num_attention_heads`, `num_key_value_heads`, `rms_norm_eps`, `tie_word_embeddings`, … , and a missing key has
the default of transformers' configuration class for that model type (`rms_norm_eps` 1e-6 for Llama and
Mistral; a sliding window of 4096 for Mistral, unless the key is there and null).

`rope_scaling` is null or one object: `{rope_type: "linear", factor}`; `{rope_type: "llama3", factor,
low_freq_factor, high_freq_factor, original_max_position_embeddings}`; or `{rope_type: "yarn", factor,
original_max_position_embeddings, beta_fast, beta_slow, truncate, attention_factor}` with every value resolved
(the attention factor is the source's own, or the one its `mscale`s or `factor` imply). A runtime refuses a
`rope_type` it does not know.

A Muse-Glimmer artifact (§4.5) has three more parameters: `bos_token_id`; `eos_token_ids`, a list whose first is
the one the engine stops at by itself (`ArchSpec::eos`; a server adds the others to a request's stop tokens); and
`block`:

| Key | Meaning |
|---|---|
| `kind` | `"muse_glimmer"` |
| `post_norm_eps` | ε of the norms after the sublayers (`norm_eps` is every other norm's) |
| `q_scale` | factor on the normalised queries |
| `layer_windows` | per layer, the positions a query attends to, its own included; null is all of them |
| `layer_rotary` | per layer, whether q and k are rotated |
| `logit_multiplier`, `logit_softcap` | `logits = softcap · tanh(z · multiplier / softcap)` of the head's `z` |

An artifact without `block` is the plain dense model of §4.4, and its parameters have none of the three.

One with a drafter (§4.5) has a fourth, `drafter`:

| Key | Meaning |
|---|---|
| `kind` | `"dflash2"` |
| `n_layers`, `n_heads`, `n_kv_heads`, `head_dim`, `hidden_dim`, `norm_eps` | the drafter's own |
| `layer_windows` | as in `block` |
| `target_layers` | the model's layers whose outputs it reads, in ascending order |
| `mask_token_id` | the token that stands in the place of every token to come |
| `block_size` | rows of the blocks it was trained on: the last token and the masks |
| `conv_taps`, `conv_groups` | rows that a convolution reaches over, and groups of columns that share a kernel |
| `selector` | `{rank, top_k}` |

A Qwen4 MoE artifact (§4.6) stores the canonical parameters of [ADR-014](ADRs/ADR-014-muse-qwen4.md) §4.2, with
`sparkplug_arch` `qwen4_moe` or `tiny_qwen4`. Both released forms of the model give the same ones.

**Converter and runtime refuse a canonical parameter they do not know**, a `block` of another kind, and one with a
key missing or unknown: each would be a part of the model left out.

### 5.2 `META_TOKENIZER_JSON`

The checkpoint's tokenizer file verbatim. It is the authoritative tokenizer definition and is what
`sparkplug convert --verify` checks `META_TOKTAB` against. The engine does not parse it on the serving path. The
file is one of two kinds, told apart by their content (one has a `config`, the other a `model`):

- **`tekken.json`** (33,528,416 B `[CKPT]`), for the hybrid and for the dense models of §4.4.
- **Hugging Face's `tokenizer.json`**, for Muse-Glimmer (28,129,897 B `[HF]`) and for Qwen4 MoE, whose repository has
  it under `tokenizer-compat/` (13,305,274 B `[HF]`; the `tiktoken.model` beside it has no control tokens and is not
  read). The reader takes one family of these files: byte-level BPE behind a split by a regular expression, which is
  what the two ship.

**Every setting of a `tokenizer.json` is one the runtime implements, or the file is refused by the setting's name
(exit 7):** a normalizer; any pre-tokenizer but `Split` (`Isolated`, not inverted) and then `ByteLevel` (no prefix
space, no pattern of its own); dropout, an unknown token, subword affixes, a byte fallback; a decoder that is not
`ByteLevel`; a post-processor that is neither `ByteLevel` nor `TemplateProcessing`; added tokens that strip blanks
or want a whole word; regular ids that are not 0, 1, 2 and so on; a byte without a token. Truncation and padding
are passed over, and so is what a `TemplateProcessing` puts around a text: that is the chat template's to say.

**The list of merges is checked, not stored.** The runtime merges the neighbours that join to the token of the
lowest rank, as tiktoken does; `tokenizers` merges the pairs of a list, in its order. The two agree on every text if
the list is in the order of the ids it makes and holds, for every token, the two parts through which merging its
bytes by rank passes. `tokenizer_json.rs` has the argument; the converter checks both for every token of the
file and refuses one that fails. 200 random vocabularies hold the check to what the two libraries do, and both
released files pass it: the runtime gives the ids of `tokenizers` 0.23.3 on every text of the corpus `[TEST]`.

**The tokenizer must be the model's.** The converter and `--verify` refuse a file with an id beyond the model's
vocabulary (Tekken's has to fill it), and one in which `bos_token_id` or one of `eos_token_ids` of the canonical
parameters (§5.1) is not a control token: the ids of another vocabulary are pieces of text in this one, and a
generation would not end where it should.

### 5.3 `META_TOKTAB` — pre-parsed tokenizer table

Parsing 33.5 MB of JSON and base64 at every start would spend cold-start budget on work that never
changes, so the converter does it once.

```
TokTabHeader (64 B)
   0  8  bytes  magic = "SPTOKTAB"
   8  4  u32    version = 1 or 2     (where the ids are; see below)
  12  4  u32    n_regular            (261,144)
  16  4  u32    n_special            (1,000)
  20  4  u32    max_token_bytes      (1,024)
  24  8  u64    offsets_off          (= 64)
  32  8  u64    bytes_off
  40  8  u64    specials_off
  48  8  u64    pattern_off
  56  4  u32    pattern_bytes        (253)
  60  4  u32    toktab_crc32c        (CRC32C of everything after this header)
offsets   u32[n_regular + 1]   prefix offsets into `bytes`; token of rank r is bytes[offsets[r] .. offsets[r+1])
bytes     u8[offsets[n_regular]]   concatenated token byte strings, rank order   (2,127,923 B)
specials  n_special × 64 B     { u32 id; u16 flags (bit 0 is_control, bit 1 is_text); u16 len; char text[56] }
pattern   UTF-8 split regex of the tokenizer (`config.pattern`; the `Split` pre-tokenizer's in a `tokenizer.json`)
```

The version says which ids the tokens have:

| `version` | From | A regular token's id | A special token's id |
|---:|---|---|---|
| 1 | `tekken.json` | its rank + `n_special` | 0 to `n_special` − 1, in the order of the records |
| 2 | `tokenizer.json` | its rank | its record's `id`: ascending, above every regular one. Ids between and after them may have no token |

`is_text` is version 2's: a token that decodes to its text (`special: false` in the file, like Qwen4's
`<|fim_prefix|>`). Every other special token decodes to nothing, and so does an id without a token. **Encoding a
text never makes a special token**, whatever the text spells; only a chat template puts one into a prompt. A
reader refuses a version it does not know, a flag its version does not have, and ids out of place. The highest id a
token may have is 2³² − 2: the size of the vocabulary is one more and has to fit a `u32` too. The converter refuses a
`tokenizer.json` with a higher one by the token's name (exit 7).

The counts and sizes above are `[CKPT: tekken.json, via TOOL]`: version `v15`, 261,144 regular tokens, 1,000 special
tokens, 2,127,923 token bytes in total, longest token 1,024 bytes, pattern 253 bytes. The table is
64 + 4 × 261,145 + 2,127,923 + 64 × 1,000 + 253 = **3,236,820 B**. A regular token's id is its rank plus
1,000 `[WT: mistral_common tekken.py]`. Muse-Glimmer-1.5-30B's (200,000 regular and 2,048 special tokens) is
2,344,060 B and Qwen4-35B-A3B's (248,044 and 33) 2,837,523 B `[TEST]`.

### 5.4 `META_PROVENANCE`

UTF-8 JSON, at most 512 KiB, with at least:

```json
{
  "converter": {"name": "sparkplug", "version": "…", "git_sha": "…"},
  "arch": "nemochonk_nano",
  "recipe": "w25-int4-mxfp8",
  "sources": {
    "checkpoint": {"dir_name": "nemochonk-nano",
                   "shards": [{"name": "consolidated-00001-of-00004.safetensors", "bytes": 19998636842, "blake3": "…"}, "…"]},
    "w25": {"magic": "CHW25V01", "bytes": 25367181120, "blake3": "…", "wht64_sign_mask": "0x8777788878887888"},
    "shortlist": {"rows": 44800, "blake3": "…"}
  },
  "quantization": {"int4": {"group": 32, "asymmetric": true, "mse_clip": true,
                            "shrinks": [0.96, 0.92, 0.88, 0.84, 0.80, 0.76]},
                   "mxfp8": {"group": 32, "scale": "ue8m0"}},
  "per_tensor": [{"name": "blk.3.dsa.qkv_proj", "lossless_from_source": true, "max_abs_requant_error": 0.0}, "…"],
  "weights_license": "Mistral 5 Ecosystem Open-Weight License",
  "notes": []
}
```

`git_sha` is the commit of the `sparkplug` that wrote the artifact, as its `--version` names it. `dir_name` is the name
of the checkpoint's directory; an artifact with a drafter (§4.5) has `sources.drafter` in the same form. `quantization`
is empty for the recipes `fp8`, `nvfp4` and `packed-int4`, which quantize nothing.

For `--shortlist FILE.json`, `sources.shortlist.blake3` covers the input file. For `--shortlist-first N`,
`sources.shortlist` contains `method` (`first`), `version` (1), `rows` (N) and `ids_le_blake3`. That digest
covers the ascending IDs from the checkpoint tokenizer, starting at zero, encoded as little-endian u32 values.
For `first` version 1, `convert --verify` checks the stored shortlist's row count, digest and literal sequence from
0 through N−1.

Shard sizes are `[CKPT]`; the W25 size is `[W25BIN]`.

---

## 6. Tensor formats

| `format` | Name | bpw | Used for |
|---:|---|---:|---|
| 1 | `RAW_BF16` | 16 | norms, gates, convs, embeddings; every matrix of Qwen4 MoE's recipes `fp8` and `nvfp4` beside the experts of the blocks |
| 2 | `RAW_F32` | 32 | `router_biases`; the norms of Qwen4 MoE's recipes `fp8` and `nvfp4` |
| 3 | `RAW_U32` | — | shortlist ids |
| 4 | `RAW_E4M3` | 8 | the n-gram table of Qwen4 MoE |
| 16 | `INT4G32_T16` | 4.625 | GDP, MLP, shared experts, LM head, draft head, eagle |
| 17 | `MXFP8_T16` | 8.25 | DSA projections, indexer query, latent projections |
| 18 | `W25Q2` | 2.25 | routed experts (recipe 1) |
| 19 | `MXFP4` | 4.25 | routed experts (recipe 2), MTP experts |
| 20 | `Q2G64_CODES` | 2.0 | Q2 screen codes |
| 21 | `Q2G64_PARAMS` | 0.5 | Q2 screen step and offset |
| 22 | `MXFP4_S2` | 4.33 | routed experts: the `MXFP4` record unchanged, then its scales as a base and 2-bit deltas per row, padded to a page; a kernel streams 4.07 bpw when no row falls back ([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §4.2; written by `sparkplug_mxfp4s2::transcode`, not by `sparkplug convert`; K08 has kernels for it, the engine does not open such an artifact yet, [CUDA_KERNELS.md](CUDA_KERNELS.md) K08) |
| 23 | `FP8B128` | 8.01 | routed experts of Qwen4 MoE (§6.9) |
| 24 | `PACKED_INT4G256` | 4.125 | the matrices and embeddings of Muse-Glimmer's INT4 release and of its drafter (§6.10) |
| 25 | `NVFP4` | 4.50 | routed experts of Qwen4 MoE's recipe `nvfp4` (§6.11) |

### 6.1 `RAW_*`

Row-major, native element type, no padding between rows. `stride_bytes` is the row size. Small parameter
vectors are stored in their checkpoint dtype (BF16 for every logit, norm weight and decay parameter;
F32 for `router_biases` `[CKPT]`) so that they are bit-identical to the source; the engine widens them
to `f32` once at load into a few kilobytes of derived constants.

`RAW_E4M3` is a byte per value, an E4M3 code, with one scale for the whole tensor: the value is
`e4m3(code) · f32::from_bits(aux)`. A reader refuses an `aux` that is not the bits of a positive, finite FP32.

### 6.2 The tile order shared by `INT4G32_T16` and `MXFP8_T16`

Both tiled formats store 16 output rows × 16 input columns in the element order of the **A operand** of
the tensor-core instruction `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, the instruction the
baseline's Q2 screen already uses on this machine `[WT:vllm/models/mistral/mistral_large5/nvidia/q2_head/screen.cu]`.
For a 16 × 16 sub-tile, warp lane `ℓ ∈ [0, 32)` owns 8 elements `e ∈ [0, 8)`:

```
row(ℓ, e) = ℓ / 4  + 8 · ((e / 2) mod 2)
col(ℓ, e) = 2 · (ℓ mod 4) + (e mod 2) + 8 · (e / 4)
```

This is the same lane/slot map the baseline uses to build its Q2 screen
(`row = lane//4 + (slot//2 % 2)*8`, `col = … + (slot//4)*8 + (lane%4)*2 + slot%2`
`[WT:…/q2_head/q2_head.py quantize_rows_to_q2]`). Storing weights in this order means a lane's load *is*
its fragment: no shuffle, no shared-memory staging of weights.

A tensor `W[N, K]` with `N mod 16 = 0` and `K mod 32 = 0` is cut into `N/16` **tiles**; tile `t` holds
rows `16t … 16t+15`. Along `K`, a tile is cut into `K/32` **groups** of 32 columns, each group into two
16-column **k-steps** `s ∈ {0, 1}` covering columns `32g + 16s … 32g + 16s + 15`. A tile is stored as
consecutive *planes*, each starting on an `ALIGN_TILE` boundary; the tile's total size is rounded up to
`ALIGN_TILE`. Tile `t` starts at `offset + t · stride_bytes`.

Every matrix of the reference model satisfies `N mod 16 = 0` and `K mod 32 = 0` `[CKPT, checked by TOOL]`.

### 6.3 `INT4G32_T16` — 4.625 bpw

**Semantics** (identical to the baseline's online INT4, `[WT:vllm/model_executor/layers/quantization/online/int4.py:65-110]`):
`W[n,k] ≈ (code[n,k] − zp[n,g]) · scale[n,g]`, `g = k / 32`, `code ∈ [0,15]`, `zp ∈ [0,15]`, `scale` a
BF16 value.

**Tile layout** (`G = K/32` groups):

| Plane | `sub_offsets[i]` | Size | Content |
|---|---|---:|---|
| codes | `[0]` = 0 | `G × 256` B | for each group `g`, each k-step `s`, each lane `ℓ`: one `u32` whose nibble `e` (bits `4e … 4e+3`) is the code of element `(row(ℓ,e), 32g + 16s + col(ℓ,e))`. Word index: `(2g + s) · 32 + ℓ`. |
| scales | `[1]` = `G × 256` | `G × 32` B | for each group, 16 BF16 bit patterns, row order |
| zero points | `[2]` = `G × 288` | `G × 8` B | for each group, one `u64`; nibble `r` is the zero point of row `r` |

`stride_bytes = ceil128(G × 296)`. Per 512 weights (16 rows × 32 columns): 256 + 32 + 8 = 296 B =
**4.625 bpw**.

| `K` | `G` | Tile bytes | Multiple of 128? |
|---:|---:|---:|---|
| 1,536 | 48 | 14,208 | yes (111 × 128) |
| 3,072 | 96 | 28,416 | yes (222 × 128) |
| 4,096 | 128 | 37,888 | yes (296 × 128) |
| 6,144 | 192 | 56,832 | yes (444 × 128) |
| 12,288 | 384 | 113,664 | yes (888 × 128) |

All five input widths that use this format in the reference model need no padding.

**Quantization procedure** (the converter reproduces the baseline operation for operation, in FP32, per
row and per group of 32):

```
w_min = min(group, 0);  w_max = max(group, 0)                      # range always contains 0
quantize(shrink):
    scale = to_bf16( max((w_max − w_min) · shrink / 15, tiny_bf16) )
    zp    = clamp(round(−w_min · shrink / f32(scale)), 0, 15)
    code  = clamp(round(w / f32(scale)) + zp, 0, 15)
error    = Σ ((code − zp) · f32(scale) − w)²
start with shrink = 1.0; for shrink in (0.96, 0.92, 0.88, 0.84, 0.80, 0.76): keep it if its error is strictly lower
```

`round` is round-half-to-even (PyTorch `round`). The converter adds the 32 squared errors in index order. torch
promises no order, and where two shrink factors give exactly the same error the order decides: in such groups the two
may differ ([M0_NOTES.md](M0_NOTES.md) §4.3). The MSE-clip loop is on, matching the baseline deployment
(`VLLM_ML5_INT4_MSE_CLIP=1`, group size 32, INT4 LM head) `[STUDY; WT:…/nvidia/mxfp4_routed_experts.py:526-548]`.
Sources are the checkpoint's BF16 `weight` tensors. Where the checkpoint also ships a `qscale_weight`
(shared experts, dense MLP, `mtp_linear`), the baseline still requantizes the BF16 weight to INT4, and so
does the converter.

**One copy serves three uses.** The LM head is stored once. The full-head kernel streams every tile; the
**rescore** reads only the tiles of its candidates (28,416 B per candidate tile); the draft head is a
separate, much smaller tensor (§6.8). The baseline keeps an extra row-major INT4 copy for rescoring
(478.2 MB `[STUDY §2.1]`); sparkplug does not.

### 6.4 `MXFP8_T16` — 8.25 bpw

**Semantics**: `W[n,k] = e4m3(code[n,k]) · 2^(scale[n,g] − 127)`, `g = k / 32`.

**Tile layout**:

| Plane | `sub_offsets[i]` | Size | Content |
|---|---|---:|---|
| codes | `[0]` = 0 | `G × 512` B | for each group, each k-step, each lane: 8 bytes; byte `e` is the E4M3 code of element `(row(ℓ,e), 32g + 16s + col(ℓ,e))`. Byte index: `((2g + s) · 32 + ℓ) · 8 + e`. |
| scales | `[1]` = `G × 512` | `G × 16` B | for each group, 16 E8M0 bytes, row order |

`stride_bytes = ceil128(G × 528)`; 528 B per 512 weights = **8.25 bpw**. For `K = 3072`: 50,688 B
(396 × 128); `K = 4096`: 67,584 B (528 × 128); `K = 768`: 12,672 B (99 × 128). No padding in the
reference model.

**Conversion.**
- *Tensors with a checkpoint `qscale_weight`* (DSA `wq/wk/wv/wo`, indexer `wq_b`) `[CKPT]`: the checkpoint
  stores a BF16 `weight` and an F32 per-(row, 32-column) scale. The converter asserts every scale is an
  exact power of two, stores `log2(scale) + 127` as E8M0, divides the weight by the scale in FP32, clamps
  to ±448 and rounds to E4M3 — the baseline's `quantize_weight_to_mxfp8`. A scale must also fit its 32
  weights: when one of them would be stored with an error above 1/16 of the largest, the scale belongs to
  other weights (a checkpoint trained further that kept its old scales) and the conversion stops (exit 7).
  The scale of the online rule below gives at most 1/17, and all 7,962,624 scales of the reference
  checkpoint are that scale `[MEASURED: scan of the DSA and MTP tensors, 2026-12-22]`. The converter
  records in `META_PROVENANCE` whether the result reproduces the BF16 weight exactly. Nothing in the
  baseline asserts that checkpoint weights lie on the E4M3 grid, so `LOSSLESS_FROM_SOURCE` is *measured by
  the converter*, not assumed.
- *Latent projections* (`routed_expert_down_proj`, `routed_expert_up_proj`): the checkpoint has no scales
  for them `[CKPT]`; the baseline, with `VLLM_ML5_KEEP_LATENT=1`, builds its MXFP8 linear method for them
  online `[WT:…/nvidia/mxfp4_routed_experts.py:544-546]`. The converter transcribes that method's scale
  rule: `scale = 2^e` with `e = clamp(ceil(log2(amax / 448)), −126, 127)`, where `amax` is the largest
  magnitude of the 32 weights, and `e = −126` for 32 zeros.

Tensors of both kinds equal what the baseline's own functions make of the checkpoint, all 85 of the reference
artifact (`tools/cv4_baseline_quant.py`, [M0_NOTES.md](M0_NOTES.md) §4.3).

### 6.5 `W25Q2` — 2.25 bpw routed experts

`W25Q2` is byte-compatible, per expert, with the proven CHW25V01 container, so that importing a W25 file
is a verified copy and the baseline's kernels are a valid reference.

**Source container** `[W25BIN; SCU:tools/quantize_moe_hadamard.py; WT:w25/probe.py]`:

```
header (64 B)      struct "<8s6IQf5I":
                   magic "CHW25V01", version 1, num_layers 28, num_experts 512, n_mid 4096, k_lat 768,
                   group_size 64, wht64_sign_mask 0x8777788878887888, avg_bpw 2.25, reserved[5]
directory          28 × 64 B, struct "<iIQQIIff6I":
                   ckpt_layer_idx, num_experts, data_offset, data_bytes, w1_q3_count, w2_q3_count,
                   w1_mean_cos, w2_mean_cos, reserved[6]
per layer blob     1,024 B bit-width table (512 W1 entries then 512 W2 entries; every byte is 2)
                   then 512 × [ W1 codes | S1 | W2 codes | S2 ]
```

Measured on the file `[W25BIN via TOOL]`: 25,367,181,120 B in total; first blob at offset 1,856
(= 64 + 28 × 64); every blob 905,970,688 B (= 1,024 + 1,024 × 884,736); `w1_q3_count = w2_q3_count = 0`
for all 28 layers (pure 2-bit); for sublayer 5 the stored quality figures are `w1_mean_cos` 0.99125 and
`w2_mean_cos` 0.97841.

**Expert record in `.splug`** — 1,769,472 B, `stride_bytes`; identical bytes to the source:

| Plane | `sub_offsets[i]` | Size | Content |
|---|---:|---:|---|
| W1 codes | `[0]` = 0 | 786,432 | `W1[4096, 768]`, 192 B per row |
| S1 | `[1]` = 786,432 | 98,304 | FP16 `[4096, 12]`, one scale per 64 columns |
| W2 codes | `[2]` = 884,736 | 786,432 | `W2[768, 4096]`, 1,024 B per row |
| S2 | `[3]` = 1,671,168 | 98,304 | FP16 `[768, 64]` |

These are the four per-expert pointers the baseline builds (`base + {0, 786432, 884736, 884736 + 786432}`)
`[WT:w25/probe.py:44-45]`. One matrix is 884,736 B = 216 pages = 6,912 × 128 B; one expert is 432 pages;
one latent MoE is 512 × 1,769,472 = **905,969,664 B = exactly 432 × 2 MiB**, so an `EXPERTS` section has
no padding at all and expert `e` starts at `offset + e · 1,769,472`, always 4 KiB-aligned. The 1,024-byte
bit-width table is dropped after the converter has asserted that every entry is 2.

**Code packing** `[WT:w25/probe.py:48-55]`. Rows are stored one after another; a row is a sequence of
64-weight groups of 16 bytes each. Inside a group, weight `i ∈ [0, 64)` is the 2-bit field

```
byte(i)  = 2 · (i / 8) + (i mod 2)
shift(i) = 2 · ((i / 2) mod 4)
code(i)  = (group_bytes[byte(i)] >> shift(i)) & 3
```

so byte 0 holds weights {0, 2, 4, 6}, byte 1 holds {1, 3, 5, 7}, byte 2 holds {8, 10, 12, 14}, byte 3
holds {9, 11, 13, 15}, and so on. Read as four little-endian `u32` words, weight `16w + 2p + j` sits at
bit `(16 if p ≥ 4 else 0) + 8j + 2·(p mod 4)` of word `w`. This interleaving is what lets a kernel turn
two codes into an FP16 pair with one byte permutation: the baseline's tensor-core kernel computes
`sel = ((bits >> 2l) & 0x303) * 0x22 + 0x1010` and `__byte_perm(0xb73fbe0b, 0x3e0b373f, sel)`
`[WT:w25/prefill.cuh]`.

**Codebook** (FP16 values; the constants above are their bit patterns):

| Code | Value | FP16 bits |
|---:|---:|---|
| 0 | −1.5107421875 | `0xBE0B` |
| 1 | −0.452880859375 | `0xB73F` |
| 2 | +0.452880859375 | `0x373F` |
| 3 | +1.5107421875 | `0x3E0B` |

**Dequantization**: `Ŵ_rot[n, k] = codebook[code] · scale[n, k / 64]`.

**Rotated basis.** Stored weights live in a rotated input basis. With
`sign_i = 1 − 2·((0x8777788878887888 >> i) & 1)` and `H` the 64-point Hadamard transform computed by six
butterfly stages `(a, b) → (a + b, a − b)` at strides 1, 2, 4, 8, 16, 32, the rotation of a vector is,
for each consecutive block of 64 elements `[WT:w25/probe.py:58-64]`:

```
rotate(x) = H(sign ⊙ x) / 8
```

`rotate` is orthonormal, so `W·x = Ŵ_rot · rotate(x)`. Both matrices are rotated along their input:
W1's input (the 768-wide latent, 12 blocks) and W2's input (the 4,096-wide hidden, 64 blocks). The run-time
order is therefore `[SCU:src/kernels_mxfp4_w25.cuh; WT:w25/kernel.cu, prefill.cuh]`:

```
a = rotate(x_latent)                        # 768, FP16
h = clamped_relu2(Ŵ1_rot · a, 16) · 0.25    # 4096
h = rotate(h)                               # 64 blocks of 64
y = (Ŵ2_rot · h) · route_weight · 4         # 768, standard basis
```

The `0.25` and `4` keep the hidden activation inside FP16 range and cancel exactly.

**Provenance of the values.** The W25 weights were produced by `[SCU:tools/quantize_moe_hadamard.py]`
from the *dequantized MXFP4* checkpoint experts (not from a BF16 original), using per-layer Hessians,
LDLQ with block size 64 and damping 0.01, and a per-group FP16 scale. sparkplug's converter **imports**
this file; it does not re-run the calibration (§8.1, [SPEC.md](SPEC.md) §11).

### 6.6 `MXFP4` — 4.25 bpw routed experts

Byte-identical to the checkpoint's packed tensors `[CKPT]`, concatenated per expert. Record size
3,342,336 B (`stride_bytes`, 816 pages):

| Plane | `sub_offsets[i]` | Size | Checkpoint tensor |
|---|---:|---:|---|
| W1 codes | `[0]` = 0 | 1,572,864 | `experts.{e}.w1.weight` U8 [4096, 384] |
| S1 | `[1]` = 1,572,864 | 98,304 | `experts.{e}.w1.weight_scale` U8 [4096, 24] |
| W2 codes | `[2]` = 1,671,168 | 1,572,864 | `experts.{e}.w2.weight` U8 [768, 2048] |
| S2 | `[3]` = 3,244,032 | 98,304 | `experts.{e}.w2.weight_scale` U8 [768, 128] |

Each code byte holds two E2M1 values, the even-indexed element in the low nibble. Codes 0–7 are
0, 0.5, 1, 1.5, 2, 3, 4, 6; codes 8–15 are their negatives (sign in the high bit). Scales are E8M0, one
per 32 input columns. One latent MoE is 512 × 3,342,336 = 1,711,276,032 B = exactly 816 × 2 MiB.

### 6.7 `Q2G64_CODES` and `Q2G64_PARAMS` — the Q2 screen

The layout the baseline's screen kernel reads `[WT:…/q2_head/screen.cu, q2_head.py]`:

- codes: `i32[16384, 48, 64]` — 16,384 tiles of 16 vocabulary rows, 48 groups of 64 columns, 64 words per
  (tile, group) holding 1,024 two-bit codes in tensor-core lane order. 201,326,592 B (96 × 2 MiB).
- params: `FP16[16384, 48, 16, 2]` — per (tile, group, row): `step` and `offset`. 50,331,648 B (24 × 2 MiB).

Together 2.5 bpw, 251,658,240 B. A weight is reconstructed as `code · step + offset` (the kernel uses
`__hfma2(code, scale, offset)`). The converter derives both tensors from the *quantized* INT4-g32 LM head
by transcribing `quantize_rows_to_q2` from the baseline. The screen is an approximation by design; its
safety comes from the rescore margin, not from its own accuracy ([CUDA_KERNELS.md](CUDA_KERNELS.md) K13).

### 6.8 Draft head and shortlist

`MTP_SHORTLIST_IDS` is `u32[R]`, strictly increasing, `R mod 256 = 0` (the baseline's constraints
`[WT:…/nvidia/mtp.py]`); the deployed shortlist has R = 44,800 `[STUDY §3.5]`. `MTP_DRAFT_HEAD` is
`INT4G32_T16 [R, 3072]`: the listed rows of the quantized head, repacked into tiles. INT4-g32 is per row, so
these are the codes that quantizing the same rows of `output.weight` with §6.3 gives.
Size: 2,800 tiles × 28,416 = 79,564,800 B `[TOOL]`.

### 6.9 `FP8B128` — 8.01 bpw routed experts

A SwiGLU expert in the bytes it was released with `[HF]`: E4M3 codes, row-major, and an FP32 scale for every block of
128 rows by 128 columns, `W[n, k] = e4m3(code[n, k]) · scale[n / 128, k / 128]`. The blocks at the right and the bottom
edge may be smaller. The record of an expert of Qwen4-35B-A3B (hidden 512, width 2,048):

| Plane | `sub_offsets[i]` | Size | Content |
|---|---:|---:|---|
| W1 codes | `[0]` = 0 | 2,097,152 | gate [512, 2048], then up [512, 2048] |
| S1 | `[1]` = 2,097,152 | 512 | the gate's scales F32 [4, 16], then the up projection's: a block never holds rows of both |
| W2 codes | `[2]` = 2,097,664 | 1,048,576 | down [2048, 512] |
| S2 | `[3]` = 3,146,240 | 256 | F32 [16, 4] |

3,146,496 B. Every plane starts at a multiple of 128 B, and the record is padded with zeros to whole pages:
`stride_bytes` is 3,149,824 (769 pages), and one MoE is 256 × 3,149,824 = 806,354,944 B. `shape` is
`[experts, hidden, width]`. A 128-byte load of a row has exactly one scale. E4M3 has NaN codes (`0x7F`, `0xFF`) and no
infinities; the converter refuses either code, and a scale that is not finite, by the checkpoint's tensor and the
position in it, and `--verify` by the byte of the artifact's tensor.

### 6.10 `PACKED_INT4G256` — 4.125 bpw, codes as Meta released them

4-bit codes `q` with an FP16 scale and an FP16 offset for each **run** of 256 columns of a row, and the release's own formula:

`w = bf16((q + offset) · scale)`, sum and product in FP32, each rounded, then to BF16 with ties to even.

The offset is not a whole number in general, and a scale may be subnormal. With `runs = K / 256`:

**A matrix** has `tile_rows` = 16 and `group` = 256. A tile is

| Plane | `sub_offsets[i]` | Size | Content |
|---|---:|---:|---|
| Codes | `[0]` = 0 | runs · 2,048 | §6.2's order: line `c` holds columns `16c … 16c + 15` of 16 rows |
| Scales | `[1]` = runs · 2,048 | runs · 32 | FP16 `[runs, 16]` |
| Offsets | `[2]` = runs · 2,080 | runs · 32 | FP16 `[runs, 16]` |

and zeros to a multiple of 128 B, which is `stride_bytes`; `sub_offsets[3]` = 0.

**A table that is looked up by the row** (`EMBED_TOK`) has `tile_rows` = 1. A row is

| Plane | `sub_offsets[i]` | Size | Content |
|---|---:|---:|---|
| Codes | `[0]` = 0 | K / 2 | as released: two to a byte, the even column in the low half |
| Scales | `[1]` = K / 2 | runs · 2 | FP16 |
| Offsets | `[2]` = K / 2 + runs · 2 | runs · 2 | FP16 |
| Factor | `[3]` = K / 2 + runs · 4 | 4 | FP32: `1 / √(mean(w²) + ε)` of the row, computed in FP64 and rounded once |

and zeros to a multiple of 128 B. [MUSE_W7.md](MUSE_W7.md) §2 and §3 have golden vectors and the decode for a kernel.

### 6.11 `NVFP4` — 4.50 bpw routed experts

A SwiGLU expert in the bytes of an NVFP4 release `[HF]`: E2M1 codes, two a byte, an E4M3 scale for every 16 columns of a
row, and an FP32 scale for each of the three matrices,

`W[n, k] = e2m1(code[n, k]) · (e4m3(scale[n, k / 16]) · scale_2)`, the product in parentheses first, in FP32.

**An even column is the low half of its byte**, as in ModelOpt `[SRC]`; [ADR-016](ADRs/ADR-016-qwen4-release.md) §2 says
how the released files can confirm it. The record of an expert of Qwen4-35B-A3B:

| Plane | `sub_offsets[i]` | Size | Content |
|---|---:|---:|---|
| W1 codes | `[0]` = 0 | 1,048,576 | gate [512, 2048], then up [512, 2048] |
| S1 | `[1]` = 1,048,576 | 131,072 | [1024, 128], a row of scales for each row of codes |
| W2 codes | `[2]` = 1,179,648 | 524,288 | down [2048, 512] |
| S2 | `[3]` = 1,703,936 | 65,536 | [2048, 32] |
| Scalars | 1,769,472 | 24 | F32: `scale_2` of gate, up and down, then the release's `input_scale` of the same |

1,769,496 B, padded to `stride_bytes` 1,773,568 (433 pages); one MoE is 454,033,408 B. `input_scale` is the scale that an
engine would quantize activations with. It is kept and nothing reads it. A scale whose code is a NaN is refused as in
§6.9, and so is an FP32 scale that is not positive and finite.

---

## 7. Loading: zero-copy on unified memory

On a GB10 the CPU and the GPU address the same LPDDR5X. The goal is that the page-cache pages of the
`.splug` file are the pages the kernels read. Which CUDA mechanism makes that legal and fast on this
device was `[UNVERIFIED]` when this was written: the device attributes below could not be queried. The
loader therefore implements several **residency tiers** behind one `WeightStore` interface (§7.3).
Measured since (§7.6): both zero-copy tiers work, device memory streams 44% faster, and `auto` selects
the device tier on a CUDA device.

### 7.1 What CUDA 13 documents `[MEASURED: /usr/local/cuda/include, CUDART_VERSION 13000]`

- `cudaHostRegister(ptr, size, flags)` with `cudaHostRegisterMapped (0x02)` maps host memory into the
  CUDA address space; `cudaHostGetDevicePointer` returns the device pointer.
- `cudaHostRegisterReadOnly (0x08)` is *required* to register a mapping the CPU can only read, on
  platforms without `cudaDevAttrPageableMemoryAccessUsesHostPageTables`; support is reported by
  `cudaDevAttrHostRegisterReadOnlySupported`, otherwise the call fails with `cudaErrorNotSupported`.
- "On systems where `pageableMemoryAccessUsesHostPageTables` is true, `cudaHostRegister` will not
  page-lock the memory range … but only populate unpopulated pages."
- Registration is "supported only on I/O coherent devices that have a non-zero value for
  `cudaDevAttrHostRegisterSupported`".
- `cudaDevAttrCanUseHostPointerForRegisteredMem` says whether the device may use the host pointer itself.
- `cudaMemAdvise(ptr, count, advice, location)` applies to managed or pageable memory;
  `cudaMemAdviseSetAccessedBy` has no effect when the device uses host page tables.

### 7.2 The probe

`spk_rt_probe` ([ARCHITECTURE.md](ARCHITECTURE.md) §5.2) reads, without allocating anything:
`cudaDevAttrIntegrated`, `CanMapHostMemory`, `UnifiedAddressing`, `HostRegisterSupported`,
`HostRegisterReadOnlySupported`, `CanUseHostPointerForRegisteredMem`, `PageableMemoryAccess`,
`PageableMemoryAccessUsesHostPageTables`, `ConcurrentManagedAccess`, `DirectManagedMemAccessFromHost`,
the compute capability and the SM count, and what the kernels' launch plans need: registers, shared memory and
threads per SM and the size of the L2 cache.

### 7.3 Tiers

| Tier | Name (`--residency`) | Requires | Mechanism | Copies of the model in RAM |
|---|---|---|---|---:|
| A | `registered` | `HostRegisterSupported ≠ 0` and `HostRegisterReadOnlySupported ≠ 0` (or host page tables) | `mmap(PROT_READ, MAP_SHARED)` → populate → one `cudaHostRegister(Mapped)`, with `ReadOnly` where the device has it, from the start of the payload to the end of the last section served → `cudaHostGetDevicePointer` | 1 (the page cache) |
| A′ | `pageable` | `PageableMemoryAccess ≠ 0` and `PageableMemoryAccessUsesHostPageTables ≠ 0` | same `mmap`, **no registration**; the GPU dereferences host virtual addresses; `cudaMemAdvise(SetReadMostly)` on each section | 1 |
| B | `pinned` | `CanMapHostMemory ≠ 0` | a pinned allocation per section (`cudaHostAlloc(Mapped)`), filled by parallel `pread` | 2: the page cache keeps the file until the kernel needs the memory |
| C | `device` | nothing | a `cudaMalloc` per section, filled by a streaming kernel from the mapping (§7.6), or by `cudaMemcpyAsync` in chunks of 256 MiB where the device cannot read pageable memory | 2, as B |
| C + A′ | `hybrid` | as A′ | hot sections (`TRUNK`, `HEAD`, `MTP`) as C, the others as A′ | 1, and the hot sections twice |

`OpenOptions::drop_page_cache` gives the file's pages back after each copy of B and C (`posix_fadvise(DONTNEED)`). It
is off and no flag sets it: as long as the pages are there, the next start copies from memory and not from the disk.

`--residency auto` (default) is `device` on a CUDA device, and on the reference backend the file mapping itself,
which reports name `host`. The rule was to try A, then A′, then B, then C, and to demote a tier whose
**effective bandwidth** on a streaming probe is below 90% of tier C's. It was applied once, to the measurements of
§7.6; a start measures nothing. A tier asked for by name that the device or the backend cannot serve is refused
(exit 4), and no other one is tried. The tier and the reason for it are logged, and the bytes of each are exported as
`sparkplug_weights_bytes{residency=…}`.

**`NGRAM` is in no tier.** The n-gram table is 20.5 of a Qwen4 artifact's 59 GB (46 in `nvfp4`), and a token reads 2 KiB
of it. In every tier it stays in the file mapping, is neither populated, copied, locked nor registered, and is in the
page cache as far as there is room and use for it. `--verify-payload` reads it like any other section.

Tier C is what both existing engines do today: spark.cu's documentation describes host registration, but
its code allocates with `cudaMalloc` and copies `[SCU: no cudaHostRegister call in src/]`; vLLM copies
tensors to the device. Tiers B and C therefore carry no functional risk; tiers A and A′ carry the
cold-start win.

### 7.4 The sequence (tier A; A′ omits step 6)

1. `open(O_RDONLY | O_CLOEXEC)`; `pread` page 0; check magic, version, `header_crc32c`, `endian_tag`,
   `file_bytes == fstat.st_size`; `pread` the footer and check it.
2. Reserve address space: `mmap(NULL, file_bytes + 2 MiB, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE)`,
   then map the file over it with `MAP_FIXED | MAP_SHARED | PROT_READ` at the first 2 MiB-aligned address.
   File offset and virtual address are now congruent modulo 2 MiB, which is the precondition for PMD
   mappings of large page-cache folios.
3. Verify the index region: `index_blake3` over `[4096, payload_offset)` (37.7 MB in the reference
   artifact), then parse the tables and compare them with the inventory (§9 rule 8). The checksums of
   the payload *in the file* are **not** verified on the serving path (`sparkplug convert --verify` and
   `serve --verify-payload` do it); the copies tier C makes of it in device memory are (§7.6, "Tier C as
   built").
4. Advise: `madvise(MADV_HUGEPAGE)` and `MADV_DONTDUMP` on the payload. `posix_fadvise(POSIX_FADV_WILLNEED)`
   on each payload section is an option (`OpenOptions::willneed`) and off: on a cold cache its read-ahead brings
   the file in in small folios, the slow state of §7.6. Spark A shows file-backed huge pages in use
   (`FileHugePages: 694,272 kB`) and THP in `madvise` mode `[MEASURED: /proc/meminfo, /sys/kernel/mm/transparent_hugepage/enabled]`;
   whether ext4 on this kernel (7.0.0-1027-nvidia) maps *this* file with 2 MiB entries was `[UNVERIFIED]` when this
   was written (it does, §7.6) and is reported at start-up from `/proc/self/smaps` (`FilePmdMapped`).
5. Populate page tables: `madvise(MADV_POPULATE_READ)` from at most 8 threads, which take the sections in chunks of
   64 MiB from one queue. Unlike `MAP_POPULATE` it reports errors and can run in parallel. The thread then reads a byte
   of each page: only that marks it as accessed (§7.6, "Small folios"). What is copied into device
   memory (tier C) is read in beside its copy, never more than 2 GiB ahead of it (`OpenOptions::populate_ahead`; §7.6).
   Where the machine has no room for the file, its copy and what the start allocates after them (`MemAvailable`;
   `OpenOptions::beside`: 16 GiB, or the state, the caches and the scratch memory of the plan and 4 GiB more), these pages
   are locked until they are copied (`mlock2`, unless `--mlock off` or `RLIMIT_MEMLOCK` forbids it), and a section that was
   copied is given back while less is *free* than the start has yet to allocate, by blocks of 64 KiB and more
   (`/proc/buddyinfo`), but of all sections no more than is missing and half of what is allocated after them. Otherwise the kernel takes the pages that were used longest ago: of a file that an earlier start has
   read, those that are copied next. And the driver, which has no use for single pages, waits while the kernel makes blocks
   out of the pages of files (§7.6).
6. Register the payload, one range up to the end of the last section served:
   `spk_rt_register(rt, host_ptr, bytes, SPK_REG_MAPPED | SPK_REG_READ_ONLY, &dev_ptr)`. A device pointer that differs
   from the host pointer fails the load (exit 4). Tiers B and C allocate and copy instead (§7.3).
7. Optionally `mlock2(MLOCK_ONFAULT)` the payload (`--mlock auto|on|off`; `auto` locks only when
   registration did not page-lock, and only if `RLIMIT_MEMLOCK` allows). Then a kernel reads every section served from
   the mapping once (`OpenOptions::prefault`), so that the device has its page-table entries before the first request.
8. `EMBED` gets `madvise(MADV_RANDOM)`; nothing else is read by the CPU after load, but for `NGRAM`, which gets
   `MADV_NOHUGEPAGE` and `MADV_RANDOM`: with huge pages advised, a row of 128 bytes would read in 2 MiB. Steps 5 to 7
   leave `NGRAM` out, and the registration of tier A ends with the last section before it.

A load that fails in steps 5 to 7 gives back all it took: it waits for the device, frees every buffer, releases the
registration and returns the reason. The backend can then be asked for another tier.

`cudaMemAdvise` is used **only** for sections of tier A′, those of `hybrid` included; registered and device memory are
not managed memory and the call does not apply to them.

### 7.5 Cold-start budget

The gate is **cold start < 3 s** ([SPEC.md](SPEC.md) §10, gate G-C3). The baseline takes 86.07 s from
launch to healthy, of which 58.60 s is model loading `[MEASURED: <baseline-run>/SUMMARY.md:9,24]`.
The table is a **budget allocation**, not an estimate: it was drawn up before any stage had been measured. What M0 and
M1 measured is in §7.6, and `serve` prints each stage of a start against its line (`startup.rs`):

| Stage | Budget | What bounds it |
|---|---:|---|
| Process start, argument parsing, header + footer + index verification | 0.10 s | 37.7 MB of BLAKE3 and table parsing |
| CUDA context and stream creation, probe | 0.60 s | driver; unmeasured `[UNVERIFIED]` |
| Map + populate + register 31.8 GB (tier A) | 1.20 s | 7,753,216 base pages if nothing is PMD-mapped `[ESTIMATE: payload span 31,794,921,472 − 37,748,736 = 31,757,172,736 B, ÷ 4,096]`, or 15,143 PMD entries if everything is `[ESTIMATE: same ÷ 2,097,152]` |
| State pool allocation (128K context; 4 slots when this was written, 8 by default now) | 0.20 s | zero-fill-on-demand; arenas are touched lazily |
| Tokenizer table and hash index | 0.05 s | 261,144 inserts |
| Step graph capture and instantiation (default graph only) | 0.60 s | unmeasured `[UNVERIFIED]`; the baseline captures 65 graphs (9 FULL + 18 PIECEWISE target graphs, the same again for the drafter's first step, 11 FULL draft-decode graphs) in 3 s `[MEASURED: STUDY §4.4]` |
| One warm-up step, HTTP bind, ready | 0.25 s | |
| **Total** | **3.00 s** | |

Tier B's floor is a memory-to-memory copy of the payload: at least
31.76 GB × 2 (read + write) ÷ 225 GB/s = 0.28 s `[ESTIMATE: lower bound, ignores page faults and the page-cache lookup]`.
The populate-and-register stage was the single largest unknown of the project; the M0 spike
([ROADMAP.md](ROADMAP.md)) measured it before any kernel was written.

### 7.6 Measured on the GB10 (M0 pass 3, 2026-12-21)

The spike ran on the real artifact; tables and method are in [M0_NOTES.md](M0_NOTES.md) §4.2. What it
changes in this section:

- **The probe (§7.2)**: `HostRegisterSupported` 1, `HostRegisterReadOnlySupported` 0, `PageableMemoryAccess`
  1, `PageableMemoryAccessUsesHostPageTables` 1, `CanMapHostMemory` 1, integrated. Tiers A and A′ both
  work: with host page tables the read-only mapping registers without the `ReadOnly` flag.
- **Tiers (§7.3)**: zero-copy host memory streams at about 162 GB/s, device memory at 233 GB/s, pinned
  memory at 224 GB/s. `--residency auto` therefore selects **`device` (tier C)** on a CUDA backend; the
  demotion rule above is what decides it, with the measurement made once instead of at every start. A
  fifth tier, **`hybrid`**, keeps the hot sections (trunk, head, MTP: 4.78 GB) in device memory and
  reads the rest zero-copy; it loads in 0.30 s and is not the default.
- **Tier C as built**: a streaming kernel copies from the device-readable mapping into device memory
  (0.31 s for 31.8 GB, where `cudaMemcpy` took 1.8–5.5 s), 64 MiB in a launch. The mapping stays for the
  metadata the CPU reads, and the file stays in the page cache unless the loader is asked to drop it
  (`OpenOptions::drop_page_cache`). Since M2 every tensor's
  copy is read back by a kernel that computes its CRC32C (`spk_rt_crc32c`) and held against the
  artifact's: a section with a damaged tensor is copied once more, with a warning, and the load fails if
  it is damaged again: with exit code 3 if both copies report the same checksum failure, and as a device fault (9),
  which the bounded systemd restart policy handles, if the failures differ. This is a classification of the observed
  failures, not proof of their underlying cause; `--verify-payload` checks the file itself. Nothing after the load
  would notice, because a model on damaged weights still answers, with other tokens. It takes 0.16 s for the 666
  tensors `[MEASURED: check_s, three starts]`.
- **What is copied has to be in memory.** Up to 0.1.0 the whole file was populated beside the allocation of the
  device's copy, and the copies came last. With 58 GB of weights (`mxfp4` and the image encoder) the two do not
  fit: pages were gone again when the kernel came to them, and it read them from the drive. Loads of that file by
  turns, on a machine that also compiled `[MEASURED: total_s, copy_s]`:

  | | nothing of the file in memory | 59 to 91 % of it |
  |---|---|---|
  | whole file first | 30.4, 30.6, 53.5 s; copies 9.5 to 39.6 s | 4.2, 28.9, 45.0 s; copies 1.4 to 35.4 s |
  | 2 GiB ahead of the copies | 10.6, 13.5, 13.0 s; copies 0.7 to 1.0 s | 12.5, 19.7, 22.8 s; copies 0.7 to 2.1 s |
  | that again, on a quieter machine | 10.9, 12.1 s; copies 0.7 to 0.8 s | 6.8, 4.5 s; copies 3.5, 1.8 s |
  | as built, by turns with the row above: with the lock, and what was copied given back | 12.0, 12.2 s; copies 0.7 s | 3.6, 3.2 s; copies 0.6 s |

  With at most 8 GiB for the pages of the file, 16 threads that read the drive and a second program on the GPU, the whole
  file first was not in the device after 100 s, in 2 of 2 tries. As built it took 21.7 s, in the one try there was.
  `[MEASURED]`

  A copy that waits is also what ended loads now and then. While a kernel waits for a page from the drive, the GPU
  cannot turn to another program. If one wants it, such as the remote desktop, and the drive is busy, the driver gives
  up after about 4.3 s: `CTX SWITCH TIMEOUT` (Xid 109), an MMU fault (Xid 31), and `an illegal memory access` for the
  program. A test program had this in 2 of 2 tries when its pages were taken away while it read them, with 1.6 GiB in
  one launch and with 64 MiB in each. With the drive as busy and nothing taken away it waited 11.6 s for one launch and
  went on `[MEASURED]`. So it takes pages that stay: small launches do not prevent it. They are locked only where memory
  is short, because the lock has a price: for 4 GiB in small folios 0.12 s to lock and 0.15 s to unlock, for 2 MiB
  folios 1 ms each `[MEASURED-CPU]`.
- **Huge pages (§7.4 step 4)**: ext4 on this kernel does map the file with 2 MiB entries when it was
  read in through the `MADV_HUGEPAGE` mapping (31.70 GB of `FilePmdMapped`); a file read or written
  through `read()`/`write()` sits in small folios. So does much of one that was read in while memory was short: of the
  50.6 GiB of an `mxfp4` artifact 0.2 to 46 GiB were in 2 MiB pages, from start to start `[MEASURED]`.
- **Small folios are slow only until the CPU has read them.** A page that is populated with its neighbours is in the page
  table and not marked as accessed: of 64 MiB, mapped by touching every 16th page, `smaps` calls 4 MiB `Referenced`
  `[MEASURED-CPU]`. The GPU goes by the same page table and faults on each of the others. One byte read of every page
  ends that. 6 GiB of an artifact in folios of 4 KiB, twice each `[MEASURED]`:

  | Before the kernel reads them | The CPU's part | The kernel |
  |---|---:|---:|
  | `MADV_POPULATE_READ`, as up to 0.1.0 | 0.16–0.17 s | 0.48–0.49 s, 13 GB/s |
  | that, then a byte of every page | 0.15–0.16 s | 0.06 s, 100 GB/s |
  | the same with `mlock2`, and `munlock` after it | 0.25–0.26 s, then 0.20–0.21 s | 0.06 s, 100 GB/s |
  | the file in 2 MiB folios, for comparison | 0.02–0.03 s | 0.06–0.08 s, 83–102 GB/s |

  The time to unlock is 30 ms a GiB, 1.6 s of an `mxfp4` artifact `[ESTIMATE: from the 6 GiB]`. A thread of its own does
  that since.
- **Starts of the 54 GB artifact, one after the other**, with the loader before the last three changes and as built: a
  byte of every page, room by what is free (§7.4 step 5), unlocking on a thread of its own. The page cache begins with
  the 30 GB of another artifact and nothing of this one, and 112 to 114 GiB are available. `exec` to the first 200
  from `/healthz`, two rounds in opposite order `[MEASURED: 2026-12-25]`:

  | `serve` | Before | As built | Faster in |
  |---|---:|---:|---:|
  | default flags, first start | 16.0, 15.2 s | 14.4, 13.9 s | 2 of 2 pairs |
  | the three after it, median | 14.5 s (7.9–16.6) | 6.0 s (5.6–7.0) | 6 of 6 |
  | `--max-context 524288`, first start | 16.1, 15.1 s | 15.1, 15.0 s | 2 of 2 |
  | the two after it | 15.3, 15.3, 15.1, 11.4 s | 12.5, 12.3, 12.6, 12.9 s | 3 of 4 |
  | `--max-concurrency 16 --mtp-k 2`, first start | 15.6, 14.8 s | 14.7, 14.3 s | 2 of 2 |
  | the two after it | 14.9, 15.9, 16.7, 9.1 s | 9.2, 7.1, 9.1, 7.1 s | 4 of 4 |

  `sparkplug bench --suite cold-start` starts the program as built six times in a row: 5.8 s, the median of the last five
  (5.6 to 7.1), and 11.7 s with nothing of the file in memory.

  Before, the kernel took pages of the file just before they were copied: four of the six later starts read 44 to 54 GB
  from the drive although 79 to 88 % of the file was in memory. Whether it does that depends on little: with 3 GiB more
  available the same starts took 6.1 to 8.5 s.

  **How much to give back** decides about the next start. Without the limit in §7.4 the loader never made the kernel
  take the other file's pages: 7 to 21 % of the artifact stayed, and every start took 9.4 to 11.8 s. When it gives
  back only what is missing, the driver has to wait again: 5.9 to 16.5 s in nine starts. As built 67 to 75 % stay.

  Without the wait for the drive a start with default flags takes 4.1 s, where it took 5.7: 0.2 s for the context,
  1.9 s in `cudaMalloc`, 0.6 s for the copies, 0.3 s to check them, 0.4 s for the state, and 0.7 s for the scratch memory
  and the experts' W2, which is put into the order its kernels read (medians). **So 3 s are out of reach for this
  file**: a cold drive alone needs 7 to 10 s for it, and a warm start has 4 s of work that is not reading, half of it
  calls to the driver for memory. It does not stay in memory as a whole either, because the weights, the state and the
  file do not fit beside each other. The artifact of 2.25 bits, which has room beside its copy, starts as before: 2.4
  to 2.8 s with all of the file in memory, 2.50 s in that suite, which passes gate G-C3 with it.
- **Budget (§7.5)**, measured and re-planned: context creation and probe 0.29 s (budget 0.60 s);
  weights 1.35–1.45 s for tier C (budget 1.20 s; `cudaMalloc` alone is 1.0–1.1 s and does not
  parallelise); state pool 0.07 s; tokenizer and engine 0.10 s; no graphs yet. `ready in 1.80–1.91 s`
  in M1, which leaves about 1.1 s of the 3 s gate for graph capture, warm-up and the HTTP bind. Since M2
  a start captures no graph: a shape's graph is captured when the shape first runs, in 2.2–2.5 ms
  ([M2_NOTES.md](M2_NOTES.md) §5). The line `graph` that `serve` prints is the binding of the program and
  the start of the engine, and a warm-up step runs only with `--warmup`.

---

## 8. `sparkplug convert`

### 8.1 Inputs

| Input | Flag | Required for | Notes |
|---|---|---|---|
| Checkpoint directory | `--from-safetensors DIR` | every conversion | `params.json`, `tekken.json`, `consolidated-*.safetensors` — or, for a dense GQA model in Hugging Face's layout (§4.4), `config.json`, `tekken.json`, `model-*.safetensors` (consolidated shards win when a directory holds both); Muse-Glimmer (§4.5) is converted from its INT4 release and has a `tokenizer.json` instead of the `tekken.json`, and Qwen4 MoE's two quantized releases (§4.6) a `tokenizer-compat/tokenizer.json`. Only headers are parsed up front; tensors are read by `pread`, one at a time in each worker (§8.2 step 3). |
| Drafter | `--drafter DIR` | nothing | The checkpoint of Muse-Glimmer's DFlash-2 drafter (§4.5): `config.json`, `packed_quant_config.json`, `*.safetensors`. Without it the artifact has no drafter. `--verify` compares an artifact's drafter with it when it is given beside `--from-safetensors`. |
| W25 expert file | `--w25 FILE` | recipe `w25-int4-mxfp8` | A CHW25V01 file. The converter imports it; it does **not** run Hessian calibration or LDLQ. |
| Shortlist | `--shortlist FILE.json` or `--shortlist-first N` for a hybrid | MTP (`K > 0`) | The file supplies a JSON array of token IDs. Both forms give strictly increasing IDs and a positive multiple of 256 rows. Without either a hybrid's artifact has no draft head and the engine runs it at K = 0, whatever `--mtp-k` says; Qwen4's draft layer then drafts from the whole vocabulary (§4.6). |
| Recipe | `--recipe NAME` | always | `auto` (default: `int4` for a checkpoint without routed experts, `packed-int4` for Muse-Glimmer's INT4 release, `fp8` or `nvfp4` for Qwen4 MoE, whichever the checkpoint is in; for the hybrid `mxfp4`, or `w25-int4-mxfp8` where there is a W25 file), `mxfp4`, `w25-int4-mxfp8`, `int4` (dense GQA only, §4.4), `packed-int4` (Muse-Glimmer only, §4.5), or `fp8`, `nvfp4` or `int4-fp8` (Qwen4 MoE only, §4.6). |
| EAGLE-3 drafter | `--eagle3 FILE.safetensors` | nothing | Not a source of a conversion: it is grafted onto a finished artifact, `--base FILE.splug`, in the place of its MTP block (§4.1, [ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §2.6). |

| Image encoder | `--vision`, or `--vision-from DIR` with `--base` | nothing | `--vision` also writes the encoder of the checkpoint (§4.7). `--base FILE.splug --vision-from DIR -o OUT.splug` copies a finished artifact and puts the encoder of a directory of SafeTensors behind its sections: of the directory only the encoder's tensors and `params.json` are read, and the parameters of the encoder have to be the artifact's. The new file has a `uuid` of its own. |

"Convert from MXFP4" means recipe `mxfp4`: the checkpoint's packed experts are copied unchanged.

### 8.2 Pipeline

```
 inventory ──► plan ──► transform + write ──► seal ──► verify ──► publish
```

1. **Inventory.** Parse SafeTensors headers (8-byte length + JSON) of every shard; parse `params.json`;
   derive the sublayer → block map; read the W25 header and directory; load the shortlist. Fail (exit 7)
   on any shape, dtype, count or magic that differs from what the architecture declares, and on a header that does
   not describe its file: a name or a field that is there twice, a tensor without the bytes that its type and shape
   ask for, bytes that belong to no tensor or to two, a tensor that two shards have. Dimensions that no file can hold
   fail the same way: a product or a sum that overflows, a side of more than 32 bits, tensors that are together larger
   than any file. What the converter does not know it refuses with exit 4: an architecture, a recipe that is not the
   checkpoint's, and in a checkpoint of §4.4 to §4.6 a key of the configuration or a tensor that nothing would read.
   A number of `params.json` or `config.json` that no model has is refused by its name before anything is computed,
   searched or listed with it, with one of the same two exit codes: more blocks in a layer pattern, or more layers,
   than the tensor table can number; an n-gram table that no tensor holds; more experts than the checkpoint has
   tensors for; a layer of a drafter that is not there; a head too wide for its table of rotations. So are the
   numbers that only the engine reads: a context of 0 tokens, a norm epsilon or a scale that is not above 0, or is 0
   or infinite in FP32, an attention factor or a rotation that gives no number, more experts for a token than there are, a number
   of draft layers that is no number or more than one. A `generation_config.json` that is there and cannot be read is
   an error, not a file that is absent. A tokenizer without a token is refused. A `tekken.json` that has the same
   vocabulary entry or the same special token twice is refused with exit 7: one id of the two would never be used.
2. **Plan.** Compute every tensor's format, size and offset with the alignment rules of §2 and the order
   of §3. The plan is pure arithmetic on shapes. `--dry-run` prints it and stops; `tools/byte_budget.py`
   is the reference implementation and must agree with it byte for byte (converter test CV-1).
   `META_PROVENANCE` gets its room here, by the length that the record of the tensors and their sources will have.
   A plan that no reader takes is refused before any work (exit 4): an index region of more than 1 GiB, more than
   65,536 sections (§3.1), and a record of the sources longer than the 512 KiB that `META_PROVENANCE` may have.
3. **Transform + write.** Create the output at its full size (`ftruncate`: a byte that nothing writes is zero, and so
   is the padding) under a temporary name in the destination directory. The file is locked (`flock`) for as long as
   it is written: a second conversion that comes to the same temporary name, as one with the same process id in
   another container does, is refused (exit 6), and what a killed process left under the name is taken over empty. A
   link under that name is not written through. A bounded worker pool processes tensors
   independently; each worker reads its sources with `pread`, transforms on the CPU, and writes with `pwrite` at the
   planned offset. Peak memory is bounded by `workers × largest_tensor_working_set`; the largest working set is the LM
   head (1.61 GB of BF16 in, 3.22 GB as FP32, 465.6 MB out). A matrix that is quantized is held whole as FP32. If a Q2
   screen or a draft head is made of the LM head, it is quantized before all other tensors, and its codes stay in
   memory until the last one is written. Transforms:
   - `RAW_*`: copy (or concatenate, per §4.1).
   - `INT4G32_T16`: §6.3 quantization, then tile packing (§6.2).
   - `MXFP8_T16`: §6.4 conversion, then tile packing.
   - `W25Q2`: per layer, assert the bit-width table is all 2, then copy 512 expert records; verify each
     layer's size and count against the directory.
   - `MXFP4`: copy the four checkpoint tensors of each expert into one record.
   - `FP8B128`: copy the six of a SwiGLU expert, codes and scales, into one record (§6.9).
   - `PACKED_INT4G256`: move the codes, scales and offsets of the modules that make a tensor to their places (§6.10).
   - `NVFP4`: copy the twelve of a SwiGLU expert, codes, scales and scalars, into one record (§6.11).
   - `RAW_E4M3`: copy the parts of the n-gram table one after another, one part in memory at a time.
   - `Q2G64_*`: derive from the INT4 head (§6.7).
   - Draft head: select the shortlist's rows of the INT4 head, pack (§6.8).
   - `META_TOKTAB`: parse the tokenizer file, build §5.3.
   Each worker computes the tensor's CRC32C; a per-section BLAKE3 is computed over the written bytes.

   **Every weight is finite.** A NaN or an infinity in a BF16 or F32 source, a NaN code in an E4M3 one, a UE8M0
   scale of `0xFF`, an FP16 scale of a W25 record that is not finite, or a finite weight that its format cannot
   hold (the BF16 scale of an INT4 group overflows) fails the conversion (exit 7) with the tensor's name, the
   position and the value: `output.weight[3, 17] is NaN: a weight must be finite`. A quantizer would turn such a
   weight into some finite number that no checksum can question. The rule holds for every tensor the converter
   reads. It holds for what the converter computes as well: a head with a weight that the FP16 steps and offsets
   of its Q2 screen cannot hold is refused (exit 7), where the screen would have had an infinity in it.
4. **Seal.** Write the index region, the footer, `fsync`, then the header, `fsync`. A crash up to here
   leaves no file with a valid header and footer. The artifact is complete now and has its temporary name.
5. **Verify** (on by default; also `sparkplug convert --verify FILE.splug` on an existing artifact). Hold the
   tensor table against the inventory that the converter plans for the artifact's own `META_PARAMS` and
   recipe: a tensor that is missing, one the model does not have, and one whose role, layer, format, shape,
   section, size, strides or `aux` differ are each refused by name, before anything is streamed. (Tensors of
   roles this version does not know are passed over, §3.1. The two that a graft adds for an EAGLE-3 drafter,
   [ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §2.4, are a pair: where one is, the other has to be,
   and `MTP_FC_3TAP` is [d, 3·d] in `INT4G32_T16`, `MXFP8_T16` or `RAW_BF16`. The Q2 screen and the draft head may
   be left out by choice, each as a whole; the header's flags and the provenance say whether they were.) Then
   re-read the whole file, check every CRC32C and BLAKE3, check zero padding, check that every floating-point
   number is finite, raw values, codes and scales alike, check `META_TOKTAB` against `META_TOKENIZER_JSON` and
   the tokenizer against the model (§5.2). With the sources (`--from-safetensors`, `--w25`, `--drafter`; a conversion has
   them) compare a deterministic sample of every tensor with what the converter makes of the source again, and refuse
   any difference: the first row, the last one, and rows between them that hold 4,096 weights together, at least one. Of
   an unclipped group of `INT4G32_T16` hold also `|ŵ − w| ≤ 0.6 · scale` (half a step, and the rounding of the scale to
   BF16). A `RAW_*` tensor of at most 64 MiB and all of `PACKED_INT4G256` are compared whole; of an expert tensor its
   first, middle and last record; of the n-gram table its scale, rows like any other matrix's, and the first row of every
   part it came in. The draft head and the Q2 screen are held against the stored head, and the frequencies of a rotation
   against the parameters, with or without sources. The sources have to be those of this artifact, and are refused
   before a row of them is read if they are not (exit 8, as whatever else a verification finds): a checkpoint whose parameters are not the artifact's, also
   for a hybrid, whose parameters are stored as the checkpoint has them; a source tensor of another type or shape
   than the converter would have taken; a W25 file of another model; and a W25 file at all for an artifact whose
   recipe has no W25 experts. A tensor of a role this version does not know is not held to a planned tensor that
   has its name. Padding is read piece by piece, however long the file says it is.
6. **Publish.** `rename` the verified file to the output's name, then `fsync` the directory. Whatever fails
   before that, the output is what it was: absent, or the artifact it held; the temporary file is removed (a
   process that is killed leaves `OUT.splug.tmp.<pid>`, never a broken `OUT.splug`). An existing output is
   replaced only with `--force` **and** only by an artifact that has verified: `--force --no-verify` onto an
   existing file is refused before any work is done. Without `--force` the rename itself refuses a name that
   something has taken since the conversion began (`renameat2` with `RENAME_NOREPLACE`, where the filesystem has
   it). A link that leads nowhere has the output's name like any file, and an output that is a directory is refused
   before anything is read, with `--force` too (exit 6).

The converter needs **no GPU**. It is the first deliverable (M0) precisely because it can be built and
verified while the GPU of Spark A is in use.

**What a conversion takes.** The released checkpoint (63.3 GB in 4 shards) became an `mxfp4` artifact in 85.0 s, step 5
included, with 9.8 GiB of its own memory at most. It reads the checkpoint twice, 121 GB from the drive in this run.
The artifact went to a file system in memory: to a drive that also has to write 54.3 GB it takes longer
`[MEASURED-CPU: DGX Spark, sparkplug convert --from-safetensors DIR --shortlist FILE -o OUT, one run]`.

**Two conversions of the same sources** differ in 114 bytes at most without `--reproducible`: the UUID and the time of the
header, the converter's commit in `META_PROVENANCE`, and the checksums that cover those three. The payload is the same byte
for byte `[MEASURED-CPU: the artifact of this run against one that an older build had made of the same files]`.

### 8.3 Determinism

Given the same inputs, the same build of the converter and `--reproducible`, the output is byte-identical:
workers write to fixed offsets, padding is zero, `uuid` derives from `payload_blake3`, `created_unix_s` is 0.
Two commits that convert alike write the same payload, and so the same `payload_blake3` and `uuid`. Their index
regions differ, because `META_PROVENANCE` names the commit (§5.4).

### 8.4 Exact byte budget `[TOOL]`

Reproduce (CPU only, reads SafeTensors headers, `params.json`, `tekken.json` and 1,856 bytes of the W25 file):

```
python3 -I tools/byte_budget.py /path/to/nemochonk-nano \
        --w25 /path/to/moe_wht64_ldlq_225.bin
```

**Source** `[CKPT, W25BIN]`: 4 shards, 63,290,582,542 file bytes, 60,861 tensors, 63,283,851,710 payload
bytes (U8 49,627,004,928 in 59,392 tensors; BF16 13,493,602,750 in 1,328; F32 163,244,032 in 141).

**Recipe `w25-int4-mxfp8`, tensor by tensor:**

| Section | Tensor | Format | Count | Shape | Bytes each | Bytes total | bpw |
|---|---|---|---:|---|---:|---:|---:|
| TRUNK | mixer norm weight | RAW_BF16 | 40 | [3072] | 6,144 | 245,760 | 16 |
| TRUNK | mixer residual logits | RAW_BF16 | 40 | [3, 3] | 18 | 720 | 16 |
| TRUNK | `gdp.wqkv_gate` | INT4G32_T16 | 32 | [18432, 3072] | 32,735,232 | 1,047,527,424 | 4.625 |
| TRUNK | `gdp.decay_beta` | RAW_BF16 | 32 | [96, 3072] | 589,824 | 18,874,368 | 16 |
| TRUNK | `gdp.conv1d` | RAW_BF16 | 32 | [16896, 4] | 135,168 | 4,325,376 | 16 |
| TRUNK | `gdp.decay` params | RAW_BF16 | 32 | [2, 24] | 96 | 3,072 | 16 |
| TRUNK | `gdp.o_norm` weight | RAW_BF16 | 32 | [1536] | 3,072 | 98,304 | 16 |
| TRUNK | `gdp.o_proj` | INT4G32_T16 | 32 | [3072, 1536] | 2,727,936 | 87,293,952 | 4.625 |
| TRUNK | `dsa.qkv_proj` | MXFP8_T16 | 8 | [4608, 3072] | 14,598,144 | 116,785,152 | 8.25 |
| TRUNK | `dsa.o_proj` | MXFP8_T16 | 8 | [3072, 4096] | 12,976,128 | 103,809,024 | 8.25 |
| TRUNK | `dsa.indexer.wq_b` | MXFP8_T16 | 8 | [512, 3072] | 1,622,016 | 12,976,128 | 8.25 |
| TRUNK | `dsa.indexer.wk_wp` | RAW_BF16 | 8 | [132, 3072] | 811,008 | 6,488,064 | 16 |
| TRUNK | `dsa.indexer.q_norm` | RAW_BF16 | 8 | [2, 3072] | 12,288 | 98,304 | 16 |
| TRUNK | `dsa.indexer.k_norm` | RAW_BF16 | 8 | [2, 128] | 512 | 4,096 | 16 |
| TRUNK | FFN norm weight | RAW_BF16 | 32 | [3072] | 6,144 | 196,608 | 16 |
| TRUNK | FFN residual logits | RAW_BF16 | 32 | [3, 3] | 18 | 576 | 16 |
| TRUNK | `mlp.w1` | INT4G32_T16 | 4 | [12288, 3072] | 21,823,488 | 87,293,952 | 4.625 |
| TRUNK | `mlp.w2` | INT4G32_T16 | 4 | [3072, 12288] | 21,823,488 | 87,293,952 | 4.625 |
| TRUNK | `moe.shortcut` (norm ‖ read logits) | RAW_BF16 | 28 | [3075] | 6,150 | 172,200 | 16 |
| TRUNK | `moe.gate` | RAW_BF16 | 28 | [512, 3072] | 3,145,728 | 88,080,384 | 16 |
| TRUNK | `moe.router_biases` | RAW_F32 | 28 | [512] | 2,048 | 57,344 | 32 |
| TRUNK | `moe.latent_down` | MXFP8_T16 | 28 | [768, 3072] | 2,433,024 | 68,124,672 | 8.25 |
| TRUNK | `moe.latent_norm` weight | RAW_BF16 | 28 | [768] | 1,536 | 43,008 | 16 |
| TRUNK | `moe.latent_up` | MXFP8_T16 | 28 | [3072, 768] | 2,433,024 | 68,124,672 | 8.25 |
| TRUNK | `moe.shared.w1` | INT4G32_T16 | 28 | [4096, 3072] | 7,274,496 | 203,685,888 | 4.625 |
| TRUNK | `moe.shared.w2` | INT4G32_T16 | 28 | [3072, 4096] | 7,274,496 | 203,685,888 | 4.625 |
| TRUNK | final norm ‖ readout logits | RAW_BF16 | 1 | [3075] | 6,150 | 6,150 | 16 |
| EXPERTS | `moe.experts` | W25Q2 | 28 | 512 × 1,769,472 B | 905,969,664 | 25,367,150,592 | 2.25 |
| HEAD | `head.lm` | INT4G32_T16 | 1 | [262144, 3072] | 465,567,744 | 465,567,744 | 4.625 |
| HEAD | `head.q2.codes` | Q2G64_CODES | 1 | [16384, 48, 64] | 201,326,592 | 201,326,592 | 2.0 |
| HEAD | `head.q2.params` | Q2G64_PARAMS | 1 | [16384, 48, 16, 2] | 50,331,648 | 50,331,648 | 0.5 |
| EMBED | `embed.tok` | RAW_BF16 | 1 | [262144, 3072] | 1,610,612,736 | 1,610,612,736 | 16 |
| MTP | `mtp.norms` | RAW_BF16 | 1 | [6, 3072] | 36,864 | 36,864 | 16 |
| MTP | `mtp.eagle` | INT4G32_T16 | 1 | [3072, 6144] | 10,911,744 | 10,911,744 | 4.625 |
| MTP | `mtp.dsa.qkv_proj` | MXFP8_T16 | 1 | [4608, 3072] | 14,598,144 | 14,598,144 | 8.25 |
| MTP | `mtp.dsa.o_proj` | MXFP8_T16 | 1 | [3072, 4096] | 12,976,128 | 12,976,128 | 8.25 |
| MTP | `mtp.dsa.indexer.wq_b` | MXFP8_T16 | 1 | [512, 3072] | 1,622,016 | 1,622,016 | 8.25 |
| MTP | `mtp.dsa.indexer.wk_wp` | RAW_BF16 | 1 | [132, 3072] | 811,008 | 811,008 | 16 |
| MTP | `mtp.dsa.indexer.norms` | RAW_BF16 | 1 | [2, 3200] | 12,800 | 12,800 | 16 |
| MTP | `mtp.moe.gate` | RAW_BF16 | 1 | [512, 3072] | 3,145,728 | 3,145,728 | 16 |
| MTP | `mtp.moe.router_biases` | RAW_F32 | 1 | [512] | 2,048 | 2,048 | 32 |
| MTP | `mtp.moe.latent_down` | MXFP8_T16 | 1 | [768, 3072] | 2,433,024 | 2,433,024 | 8.25 |
| MTP | `mtp.moe.latent_norm` weight | RAW_BF16 | 1 | [768] | 1,536 | 1,536 | 16 |
| MTP | `mtp.moe.latent_up` | MXFP8_T16 | 1 | [3072, 768] | 2,433,024 | 2,433,024 | 8.25 |
| MTP | `mtp.moe.shared.w1` | INT4G32_T16 | 1 | [4096, 3072] | 7,274,496 | 7,274,496 | 4.625 |
| MTP | `mtp.moe.shared.w2` | INT4G32_T16 | 1 | [3072, 4096] | 7,274,496 | 7,274,496 | 4.625 |
| MTP | `mtp.draft_head` | INT4G32_T16 | 1 | [44800, 3072] | 79,564,800 | 79,564,800 | 4.625 |
| MTP | `mtp.shortlist_ids` | RAW_U32 | 1 | [44800] | 179,200 | 179,200 | — |
| MTP | `mtp.moe.experts` | MXFP4 | 1 | 512 × 3,342,336 B | 1,711,276,032 | 1,711,276,032 | 4.25 |

**Totals** (unpadded tensor bytes):

| Section | Bytes | MB | GiB |
|---|---:|---:|---:|
| TRUNK (617 tensors) | 2,205,295,038 | 2,205.3 | 2.054 |
| EXPERTS (28 tensors) | 25,367,150,592 | 25,367.2 | 23.625 |
| HEAD (3 tensors) | 717,225,984 | 717.2 | 0.668 |
| EMBED (1 tensor) | 1,610,612,736 | 1,610.6 | 1.500 |
| MTP (17 tensors) | 1,854,553,088 | 1,854.6 | 1.727 |
| **All tensors (666)** | **31,754,837,438** | **31,754.8** | **29.574** |
| Metadata blobs (`params.json` 3,908 + `tekken.json` 33,528,416 + TOKTAB 3,236,820) | 36,769,144 | 36.8 | 0.034 |

**File layout of the reference artifact** (36 sections: 4 metadata + 32 payload; 666 tensor descriptors):

| Region | Offset | Span (bytes) | Note |
|---|---:|---:|---|
| Index region | 0 | 36,913,152 used | header page, section table (4,096), tensor table (86,016), string table (45,056 reserved), metadata blobs; `META_PROVENANCE` lives in the 835,584 B of slack before the payload |
| `TRUNK` | 37,748,736 (18 × 2 MiB) | 2,206,111,750 | 816,712 B of 4 KiB tensor padding inside |
| `HEAD` | 2,243,952,640 | 717,225,984 | 342 × 2 MiB exactly |
| `MTP` | 2,961,178,624 | 1,854,562,304 | |
| `EMBED` | 4,817,158,144 | 1,610,612,736 | 768 × 2 MiB exactly |
| `EXPERTS[i]`, i = 0…27 | 6,427,770,880 + i × 905,969,664 | 905,969,664 each | 432 × 2 MiB exactly; no padding |
| Footer | 31,794,921,472 | 4,096 | |
| **`file_bytes`** | | **31,794,925,568** | **31.795 GB = 29.611 GiB**; total padding 3,318,986 B (0.010%) |

**Recipe `mxfp4`**: identical except `EXPERTS` = 28 × 1,711,276,032 = 47,915,728,896 B; all tensors
54,303,415,742 B; `file_bytes` **54,343,503,872** (54.344 GB = 50.611 GiB) `[TOOL]`.

**Against the baseline.** The vLLM baseline reports "Model loading took 34.87 GiB" `[STUDY §2.1]`. The 5.26 GiB
that the `.splug` artifact does not carry are, by the study's own attribution: the vision encoder
(3,339.2 MB), the row-major INT4 rescore copy of the LM head (478.2 MB), the sparse-W2 copy of the MTP
experts (855.6 MB) and 0.95 GiB the study could not attribute — together 5.30 GiB
`[ESTIMATE: (3,339.2 + 478.2 + 855.6) MB = 4.352 GiB, + 0.95 GiB]`, which matches to within 0.04 GiB.

**Cross-check of the dense trunk.** The tensors a decode step always reads sum to 2,204,368,896 B
(2,204.4 MB) `[TOOL: read class "dense"]`, the same figure the study derived independently for the
baseline (2,204.4 MB `[STUDY §2.3]`): GDP 1,158.0, DSA and indexer 240.1, shared experts 407.4, dense MLP
174.6, latent projections 136.2, router gates 88.1.

---

## 9. Reader conformance checklist

A conforming reader MUST:

1. reject wrong magic, `version_major`, `endian_tag`, record sizes, `header_crc32c`, footer, or `file_bytes`, a footer
   that differs from the header, reserved bytes of the header or of the footer that are not zero (no checksum covers
   the footer's), an alignment field that is no power of two or is below this version's constant (§2), and an index
   region of more than 1 GiB, before it is read (§3.1);
2. verify `index_blake3` before trusting any table, and then reject tensors whose names share bytes of the string
   table, so that together they are longer than it, a section that is not aligned, a second section of
   the same metadata kind, a table or a metadata section that leaves the index region, a payload section that starts in
   it, sections that overlap, and a section of an unknown kind that lies on both sides of `payload_offset` (§3.1);
3. reject a tensor whose `offset` is not `align_tensor`-aligned, whose range leaves its section, or which
   overlaps another tensor;
4. reject a tiled tensor whose `stride_bytes` is not a multiple of `align_tile`, whose `tile_rows` is 0 or does not
   divide `shape[0]`, or whose `bytes ≠ (shape[0] / tile_rows) × stride_bytes`;
5. reject an expert tensor whose `bytes ≠ shape[0] × stride_bytes`;
6. reject a `W25Q2` tensor whose `aux` is not the sign mask its kernels were built for, and a `RAW_E4M3` tensor
   whose `aux` is not the bits of a positive, finite FP32; and then a tensor that has the name of an earlier one,
   whatever their roles;
7. never write to the file or to its mapping;
8. before it serves, compare the tensors with the inventory that `META_PARAMS` and the recipe call for
   (§4.1, §4.3), in both directions. Reject a tensor that is missing, one the inventory does not have, a
   second one with the same role and layer, and one that differs in name, format, shape, section, size,
   stride, sub-offsets, group, tile height or `aux`. Two pairs may be absent, each only as a whole: the Q2
   screen, and the draft head with its shortlist. Another belongs to the inventory only where one of the two
   is there: what a graft adds for an EAGLE-3 drafter (§8.2, step 5). Header flags must agree with the
   content. A tensor whose role the reader does not know is ignored (§3.1).
   The number of layers comes from the parameters and never from the tensors that happen to be there: read
   off the table, an artifact with its last block missing is a smaller model that runs.

The rules are checked in this order, 3 to 6 tensor by tensor, and the first that is broken is the one that is reported.
A command that opens such an artifact ends with exit code 3, or with 4 where rule 8 meets an architecture or a parameter
that this version does not know, or a recipe that the architecture does not have, and with 6 if the file cannot be read.
Under `convert --verify`, and in the verification pass of a conversion, a broken rule is exit code 8. The checksums that
the metadata sections have of their own are `--verify`'s to check: when serving, `index_blake3` covers their bytes.

A conforming writer MUST produce zero padding, sorted tables, checksums for every tensor and section, and no
value that is not finite.

## 10. Test vectors

No artifact is committed; the tests generate them. The `tiny_fixture` artifact (`sparkplug_format::fixture`, arch id
`0x8000_0001`, a 2-block model with 8 experts and a draft layer, 64-wide residual) is what the converter makes of a
seeded random checkpoint, a CHW25V01 file and a shortlist, in either recipe of the hybrid: a few hundred kilobytes of
tensors in a file of 10 MB, since every payload section starts at a multiple of 2 MiB. It exercises every format, section
kind and alignment rule of a hybrid artifact, and is the fixture for the format round-trip tests
([SPEC.md](SPEC.md) §9, seam S3), which decode its tensors and compare them with their sources
(`crates/sparkplug-format/tests/artifact.rs`). The formats of the other models are in the fixtures below.

The `tiny_dense` fixture (arch id `0x8000_0002`, recipe `int4`; `sparkplug_format::fixture::dense`) is a
seeded 3-block dense GQA model (d 64, 4 q heads over 2 KV heads of 16, SwiGLU 128, vocabulary 512) written
in either source layout and either spelling of `config.json`, optionally with a tied head, another RoPE base,
and Llama 3.1 or YaRN scaling. Its INT4 weights lie on
the `INT4G32_T16` grid (per group a power-of-two scale, a zero point in 6..=9, codes reaching 0 and 15), so
conversion is exact (but for rows scaled by a YaRN attention factor) and `oracle_logits`, a textbook f64 forward
pass over the *source* checkpoint in its own RoPE convention and with its own reader of the parameter file, is
the reference the engine is held to (`crates/sparkplug-models/tests/dense.rs`).

The tiny Muse-Glimmer fixture (`sparkplug_format::fixture::muse`, also arch id `0x8000_0002`) is a 5-layer checkpoint
with the released model's names, `config.json` and vision tower, a window of 8 and layers 0 and 4 global, so that a
prompt of a few dozen tokens is several windows long and every part of the block shows in the logits. Its
`tokenizer.json` has the released file's settings and token names over 512 ids; `generate.py` in
`crates/sparkplug-format/tests/data/tokenizer_json/` writes it, a second one like Qwen4's, and the ids that
`tokenizers` and `tiktoken` give for some thirty texts with these and with the released files. Its f64 oracle is
itself held to a reference: `crates/sparkplug-format/tests/data/muse_glimmer_ref.py` runs transformers' own model on
the checkpoint, which `cargo run -p sparkplug-format --example fixture_checkpoint` writes, and the oracle is within
2·10⁻⁵ of its logits (which span ±20). With the oracle's vectors rounded to BF16 where the program stores them, the
engine agrees with it in every rounding (`crates/sparkplug-models/tests/muse.rs`).

`sparkplug_format::fixture::muse_packed` writes the same model as Meta's INT4 release has it, 256 wide, and a drafter as in
the release's `-assistant`: random codes from 0 to 15, offsets that are not whole, and scales of which many are FP16 subnormals.
Either checkpoint also comes in BF16, with the weights that the codes stand for: that is what the references read
(`crates/sparkplug-format/tests/muse_packed.rs`, `crates/sparkplug-models/tests/{muse_program, dflash}.rs`).

The tiny Qwen4 fixture (`sparkplug_format::fixture::qwen4`, arch id `0x8000_0003`, any recipe) is a checkpoint of five
blocks and a draft layer with the released names, in the three released forms. BF16 and FP8 hold the same weights bit
for bit; NVFP4 holds its own experts. The FP8 one and the NVFP4 one convert. Its residual has rank 16, which INT4 stores
as 32, and its experts are not a whole number of FP8 blocks wide or high. transformers' logits on it, the groups its
sparse attention picks and the rows its n-gram hash names are in
`crates/sparkplug-models/tests/data/qwen4_moe_ref.json`. An `fp8` artifact gives the reference model every parameter as
the checkpoint has it, bit for bit, and with it transformers' logits; an `int4-fp8` one gives it each parameter rounded
to its format (`crates/sparkplug-models/tests/qwen4.rs`).

What depends on a width is tested on artifacts as wide as the released models (`sparkplug_format::fixture::wide`), with
their architecture ids: `nemochonk` for any pattern of blocks, among them `wide::BLOCKS`, a GDP and a DSA mixer each
before a latent MoE; `qwen4` with a block for each mixer, the n-gram layer and the draft layer; `muse` with a windowed
layer and a global one, and `muse_with_drafter`, which has one layer of its drafter too. Every tile, every expert record
and every parameter that a kernel is given is the released model's (`crates/sparkplug-format/tests/wide.rs` compares them
with the released models' plans). There are only two blocks, 16 experts, 512 tokens and 16,896 rows in the n-gram table,
which leaves files of 260 to 573 MB, 820 MB with the drafter. They have no checkpoint: `wide::artifact` draws the
weights in the formats they are stored in, in one or two seconds. The width
decides which kernel a device runs. The tiny fixture's 64 to 192 columns do not fill the lines of scales that the 4-bit
path of K03 and the decode path of K06 ask for, nor the blocks of the latter's prefill path; these do. The one thing
they lack is a head of many rows, which K03 computes in several rounds. The reference backend runs a token of them in
0.4 to 2 seconds in cargo's test profile; the dev profile, which leaves the workspace's own crates unoptimised, took
15 times as long for Qwen4.

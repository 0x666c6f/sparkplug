# ADR-002: A dedicated memory-mapped artifact format for unified memory (`.splug`)

**Status:** accepted (2026-12-20); the preferred residency tier is pending the M0 measurement (gate G-C0)

sparkplug loads exactly one file format, `.splug`: every tensor is stored in the byte order its kernel
reads, tiles aligned to 128 bytes, tensors to 4 KiB, sections to 2 MiB, with fixed-size descriptors,
embedded model configuration and tokenizer, CRC32C and BLAKE3. On the GB10's unified memory the file is
mapped and made GPU-readable without copying; a converter (`sparkplug convert`) produces it from the
upstream SafeTensors checkpoint, a W25 expert file and a shortlist. Full specification:
[WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md).

## Context

The baseline needs 86.07 s from launch to healthy, 58.60 s of it loading weights
`[MEASURED: /tmp/spark-cu-exploration/stage3-v3/SUMMARY.md:9,24]`, on a machine where CPU and GPU share the same physical memory. Its
runtime formats are built at load time: INT4 is quantized online from BF16, MXFP8 is converted, W25 is
read from a separate binary, tensors are re-tiled for kernels. The cold-start target is under 3 s.

## Considered options

| Option | Why not |
|---|---|
| Load SafeTensors directly | The checkpoint is 63.3 GB of BF16 and MXFP4 `[CKPT]`; the runtime recipe is 31.8 GB of different encodings. Conversion at every start is the cost being removed. |
| GGUF or another existing container | None describes tensor-core tile order, W25, or 2 MiB section alignment; using one would mean a private dialect with none of the ecosystem benefit. |
| A directory of raw files, one per tensor | 666 files and mappings; no single checksum, no atomic deploy, no section-level registration. |
| Keep the three existing inputs and build a load-time cache | A cache is a format with worse guarantees. |
| **One self-describing, kernel-native, aligned file** | Chosen. |

Extension: `.splug`. `.spkg` was rejected because it already names legacy SageMath packages and sits one
character from Synology `.spk` and SharePoint `.sppkg`.

## Decision details

- The layout is pure arithmetic on tensor shapes; `tools/byte_budget.py` is its reference implementation.
  The reference artifact is 31,794,925,568 bytes with 0.010% padding `[TOOL]`.
- W25 and MXFP4 experts keep their existing byte layouts, so import is a verified copy and existing
  kernels remain valid references; one latent MoE is exactly 432 × 2 MiB.
- Dense matrices are stored as 16-row tiles in `m16n8k16` A-fragment order: a lane's load is its operand.
- Loading goes through four residency tiers selected by a probe of device attributes — registered
  zero-copy, pageable zero-copy, pinned copy, device copy. Which zero-copy tier the GB10 supports is
  `[UNVERIFIED]`; the fallback tiers are what both existing engines already do.
- Payload checksums are verified by the converter and on demand, not on the serving path.

## Consequences

- A conversion step exists and must be run once per model and recipe; it needs no GPU.
- The format is tied to kernel layouts: changing a kernel's operand order is a format version change.
  The header carries major and minor versions and the alignment constants.
- One copy of the weights in RAM in the zero-copy tiers (the page cache), against 34.87 GiB of device
  allocations plus page cache in the baseline `[STUDY §2.1, §4.1]`.
- The artifact embeds weights under the Mistral 5 Ecosystem Open-Weight License; the project distributes
  the format and the converter, not artifacts.
- If zero-copy registration turns out not to work on the GB10, cold start is bounded below by a 31.8 GB
  memory copy and gate G-C3 must be re-examined (risk R-1 in [SPEC.md](../SPEC.md) §12).

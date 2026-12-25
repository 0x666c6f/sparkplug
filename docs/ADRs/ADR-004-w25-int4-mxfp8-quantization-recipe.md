# ADR-004: Default recipe — W25 routed experts, INT4-g32 and MXFP8 dense trunk

**Status:** accepted (2026-12-20). [ADR-018](ADR-018-mxfp4-experts-by-default.md) (2026-12-25) changes its default: `convert`
now makes `mxfp4` unless it is given a W25 file. Where the text below says "default", it is that of its date.

The default recipe, `w25-int4-mxfp8`, stores routed experts in W25 (2.25 bpw), GDP projections, dense
MLPs, shared experts, the LM head and the draft head in INT4-g32 (4.625 bpw, asymmetric, MSE-clipped),
DSA projections, the indexer query projection and the latent projections in MXFP8 (8.25 bpw), and
everything else in BF16. It is, tensor for tensor, what the baseline runs. A secondary recipe, `mxfp4`,
keeps the checkpoint's native MXFP4 routed experts and changes nothing else. Exact sizes:
[WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §8.4.

## Context

On a bandwidth-bound machine, tokens per second at c1 are set by bytes read per step. Routed experts are
the largest tensor class (512 experts × 28 layers) and the second-largest per-step term. The baseline has
already measured this recipe end to end:

| | Production (MXFP4 experts) | Baseline, W25 experts (this recipe) | Source |
|---|---:|---:|---|
| Decode c1, temperature 0 | 83.54 tok/s | 92.94 tok/s (+11.3%) | `[STUDY §1.5]` |
| GSM8K-300 | 291 | 289 (McNemar p = 0.727) | `[STUDY §2.5]` |

| | W25 | MXFP4 | Source |
|---|---:|---:|---|
| Routed experts on disk | 25,367,150,592 B | 47,915,728,896 B | `[TOOL]` |
| Artifact | 31,794,925,568 B | 54,343,503,872 B | `[TOOL]` |
| Routed-expert bytes per c1 step (K = 2) | 1,098.9 MB | 2,075.7 MB | `[TOOL]` |

With MXFP4 experts a step streams 976.8 MB more, +4.34 ms at 225 GB/s; the projection of
[SPEC.md](../SPEC.md) §4.3 drops from 111.0 to 90.6 tok/s `[ESTIMATE: 2.143 ÷ (19.31 + 4.34) ms]`. The
secondary recipe cannot meet the decode gate; it exists for comparison and as a quality reference.

## Considered options

| Option | Bytes per step | Evidence | Verdict |
|---|---:|---|---|
| **Baseline recipe (W25 + INT4-g32 + MXFP8)** | 3,907.9 MB of weights | measured in production-like use | **default** |
| MXFP4 experts, same trunk | +976.8 MB | the upstream format | secondary recipe |
| "Option A": DSA and latent projections to INT4-g32 | −171.8 MB | GSM8K 287 vs 291 on the older stack, p = 0.125; all four losses were length cut-offs `[STUDY §2.4]`; **Spark A Track 3: NO-GO** — GSM8K@2048 295 → 292 (−3 answers) on the current stack `[MEASURED: Spark A trio, Track 3]` | **rejected for version 1**: attention and latent precision stay protected (see below) |
| Shared experts and dense MLP at 2.25 bpw | −298.9 MB | none; they act on every token, so error does not average across experts `[STUDY §5 Rank 5]` | not in version 1 |
| NVFP4 W4A4 for the trunk | same saving as Option A | study's verdict: not worth a benchmark slot `[STUDY §2.4]` | rejected |
| BF16 or MXFP8 everywhere in the trunk | far more | — | rejected: off the roofline |

## Decision details

- **W25 is imported, not recomputed.** The converter copies expert records from an existing CHW25V01
  file after checking its header, directory and bit-width tables `[W25BIN]`. W25 calibration (per-layer
  Hessians, LDLQ) stays in spark.cu's tooling. Those weights were quantized from the dequantized MXFP4
  checkpoint, not from a BF16 original `[SCU:tools/quantize_moe_hadamard.py]`.
- **INT4-g32 is reproduced operation for operation** from the baseline's quantizer, including the MSE
  clip over shrink factors 0.96 … 0.76 `[WT:vllm/model_executor/layers/quantization/online/int4.py:65-110]`,
  so that the weights are the baseline's weights.
- **MXFP8** uses the checkpoint's scales where it ships them and the baseline's online rule for the
  latent projections, which have none `[WT:…/nvidia/mxfp4_routed_experts.py:526-548]`.
- **The MTP drafter keeps MXFP4 experts** in both recipes, as in the baseline ("MTP uses its original
  weights" `[STUDY §3.2]`).
- **The LM head** is INT4-g32 with a 2.5 bpw Q2 screen in front of it, as in the baseline.
- **Attention and latent precision are protected** (added 2026-12-21). The DSA/sparse-MQA projections
  and the latent-MoE projections stay at the recipe's precision (INT4-g32 / MXFP8 as listed above, BF16
  norms and indexer weights); sparkplug does **not** aggressively drop them to save bytes. Evidence:
  Spark A Track 3 ("Option A", DSA and latent projections to INT4-g32) was a **NO-GO** on GSM8K with a
  2,048-token budget — 295 → 292 correct (−3 answers) — on top of the older 291 → 287 result. Byte
  savings are sought elsewhere (L1–L5 of [SPEC.md](../SPEC.md) §4.5; routed experts are already W25);
  any future precision drop on attention or latent paths must pass G-Q1 *and* run with the `lossy`
  telemetry mode tag ([ADR-007](ADR-007-telemetry.md)).

## Consequences

- Quality is inherited from a measured configuration instead of being a new experiment; the quality
  gates compare like with like.
- The project depends on a W25 file produced elsewhere. A user without one can only build the `mxfp4`
  recipe.
- The trunk stays at 2,204.4 MB per step — 56% of the weight bytes of a c1 step `[TOOL]`. The remaining
  byte reductions (L6–L8) all change model outputs and stay opt-in behind G-Q1 and G-Q2; L7 (Option A)
  is closed for version 1 by the Track 3 NO-GO.
- Two expert formats mean two expert kernel families (K06/K07 and K08); K08 is needed anyway for the
  drafter.
- Reproducing the baseline's quantizers exactly is a converter obligation with its own test (CV-4). MXFP8 meets it;
  INT4 differs in exact-tie cells, which is accepted for now ([M0_NOTES.md](../M0_NOTES.md) §4.3).

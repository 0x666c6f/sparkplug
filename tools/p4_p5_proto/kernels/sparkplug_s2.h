/* sparkplug_s2.h — MXFP4-S2 in the C interface: packing the scales of MXFP4 experts when a model is loaded
 * (kernels/k08_s2.cu; ADR-013 §4). Experts of SPK_FMT_MXFP4_S2 were packed when their artifact was written, and
 * need nothing from here. Additive, like sparkplug_m2.h: no struct or function of sparkplug_cuda.h changes, and
 * the ABI version did not change with it. */
#ifndef SPARKPLUG_S2_H
#define SPARKPLUG_S2_H

#include "sparkplug_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

/* What packing a tensor of experts found. Mirrored by sparkplug-core's backend::SpkS2Stats. */
typedef struct SpkS2Stats {   /* 24 bytes */
  uint32_t experts;
  uint32_t w1_far, w2_far;    /* rows that keep their original exponents, of experts × 4,096 and × 768 */
  uint32_t most_w1_far;       /* in one expert; there is room for 1,674 */
  uint32_t changed;           /* exponents that did not read back as they were: 0, or the packing is wrong */
  uint32_t usable;            /* 1: every scale reads back and every far row found room */
} SpkS2Stats;

/* Packs the scales of an MXFP4 tensor of [4096, 768] experts into `image`: device memory for one S2 plane of
 * 98,304 bytes per expert, line-aligned. Then reads every exponent back through the packed form and compares
 * it with the original. With `install`, and if the result is usable, the planes then replace the experts' W1
 * scale planes: afterwards the tensor is one only for calls whose SpkWeight.aux names those planes
 * (dev + 1,572,864), and `image` is free. The experts must then be the caller's own copy, never a mapped file.
 * Waits for the device; not for a capture. */
SpkStatus spk_rt_s2_pack(SpkRt*, const SpkWeight* experts, void* image, uint32_t install, SpkS2Stats* out);

#ifdef __cplusplus
}
/* K08 on packed scales, called by spk_k_mxfp4_moe; `line_rows`: the most rows the line kernels take.
 * spk_s2_takes: whether a call is one for it. A call is if its experts have planes made at load (SPK_FMT_MXFP4,
 * aux != 0), or are line-aligned SPK_FMT_MXFP4_S2 records of [4096, 768]; other SPK_FMT_MXFP4_S2 records are read
 * by the original scales they still have. */
bool spk_s2_takes(const SpkExpertArgs* a);
SpkStatus spk_s2_experts(SpkRt* rt, const SpkExpertArgs* a, uint32_t line_rows);
#endif
#endif /* SPARKPLUG_S2_H */

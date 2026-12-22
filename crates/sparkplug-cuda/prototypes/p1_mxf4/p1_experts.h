/* p1_experts.h — K08 (MXFP4 experts) over a prefill window on the FP4 tensor core.
 *
 * PROTOTYPE, not part of the C interface of sparkplug_cuda.h. See ../README.md. */
#ifndef SPARKPLUG_P1_EXPERTS_H
#define SPARKPLUG_P1_EXPERTS_H

#include "sparkplug_cuda.h"

/* How the two GEMMs are cut: M rows of the weight × N routes a block, K in windows of columns. */
enum {
  SPK_P1_SM121 = 0, /* 128 × 16, 8 warps, two blocks an SM, one window of 512 columns: NVIDIA's SM121 profile.
                     * Four digits need more shared memory than that leaves: there the window is 384 columns */
  SPK_P1_WIDE = 1,  /* 128 × 32, two windows of 256 (one loads while one computes), one block of 16 warps an SM */
  SPK_P1_TALL = 2   /* 384 × 16, windows of 256, one block of 24 warps an SM: W2 reads a route's h twice, not six times */
};

/* What a call needs besides the arguments of K08. With r = rows, R = rows · top_k, D = digits: */
typedef struct SpkP1Scratch {
  void* groups;    /* a second Groups record, the size of SpkExpertArgs.groups */
  void* a_codes;   /* r · k/2 · D bytes: the digits of `a` */
  void* a_scales;  /* r · k/32 */
  void* h_codes;   /* R · n/2 · D: SpkExpertArgs.h (R · n · 2 bytes) is large enough for D <= 4 */
  void* h_scales;  /* R · n/32 */
  uint32_t digits; /* 4: the FP16 activations to half an ulp of each block's maximum. 1 … 3 miss the parity bound of
                    * the experts (relative error 5e-3) and are for timing only: ../README.md */
  uint32_t profile;
} SpkP1Scratch;

#ifdef __cplusplus
extern "C" {
#endif

/* The outputs of spk_k_mxfp4_moe: y (absent slots zero) and out = RMSNorm(Σ_slots y). `h` holds
 * digits instead of FP16 when it is passed as h_codes. */
SpkStatus spk_p1_mxfp4_prefill(SpkRt* rt, const SpkExpertArgs* a, const SpkP1Scratch* s);

#ifdef __cplusplus
}
#endif

#endif

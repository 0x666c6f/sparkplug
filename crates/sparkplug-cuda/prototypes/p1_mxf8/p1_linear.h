/* p1_linear.h — K04 (a dense matrix over a prefill window) on the block-scaled FP8 tensor core.
 *
 * PROTOTYPE, not part of the C interface of sparkplug_cuda.h. See ../README.md. */
#ifndef SPARKPLUG_P1_LINEAR_H
#define SPARKPLUG_P1_LINEAR_H

#include "sparkplug_cuda.h"

/* How a block is cut: batches of 8 activation rows × 16 tiles, K in windows of columns. */
enum {
  SPK_P8_B18_W128_2 = 0, /* 144 rows, two windows of 128 columns in flight: one loads while one computes */
  SPK_P8_B18_W256_2 = 1, /* 144 rows, two windows of 256 columns */
  SPK_P8_B24_W128_2 = 2, /* 192 rows, two windows of 128 */
  SPK_P8_B12_W128_2 = 3, /* 96 rows, two windows of 128 */
  SPK_P8_PROFILES = 4,
  /* Not results: the first cut with a part of its work left out, to see what that part costs. y is wrong. */
  SPK_P8_DIAG_WEIGHTS = 4, /* the first group's weights and scales for all of K: no further read of W */
  SPK_P8_DIAG_WINDOWS = 5, /* the first two windows of activations for all of K: no further cp.async */
  SPK_P8_DIAG_BOTH = 6,
  SPK_P8_CUTS = 7
};

#ifdef __cplusplus
extern "C" {
#endif

/* q, `rows · (k + 16)` bytes: the BF16 activations x[rows, k] as E4M3 operands, a byte a value, with a UE8M0
 * scale a row (mxf8.cuh, "activations"). k is a multiple of 64; x and q are aligned to 16 bytes. */
SpkStatus spk_p1_mxf8_quant(SpkRt* rt, const void* x, uint32_t rows, uint32_t k, void* q);

/* y = W · x for a->rows rows, from the operands `q` that spk_p1_mxf8_quant made of x. a->w is MXFP8_T16 or
 * INT4G32_T16 as stored: no copy of the matrix is made, and no weight is rounded. a->epilogue is SPK_EPI_NONE
 * (BF16) or SPK_EPI_F32; a->x is not read. Not the bits of K04: the activations are rounded to E4M3.
 * `profile` is one of the cuts above. */
SpkStatus spk_p1_mxf8_linear(SpkRt* rt, const SpkLinearArgs* a, const void* q, uint32_t profile);

#ifdef __cplusplus
}
#endif

#endif

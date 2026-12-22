/* k03_small_m.h — K03 for an MXFP8 matrix of few tiles and a window of up to 8 rows.
 *
 * PROTOTYPE, not part of the C interface of sparkplug_cuda.h. See ../README.md. */
#ifndef SPARKPLUG_K03_SMALL_M_H
#define SPARKPLUG_K03_SMALL_M_H

#include "sparkplug_cuda.h"

/* How the work is cut. `slices` and `parts` are the order of a row's sums, so every kernel that serves the
 * matrix has to agree on them; with parts = 1 it is production's column split (ksplit = slices).
 * `split` and `stagger` change where and when the work is done, and no bit of the result. */
typedef struct SpkSmallCut {
  uint32_t slices;  /* column slices of a part, one warp each */
  uint32_t parts;   /* the slices of a part are summed first, then the parts */
  uint32_t split;   /* 0: one block a tile does all parts, slices · parts <= 32.
                     * 1: one block a (tile, part), and a second launch that adds the parts */
  uint32_t stagger; /* tile t requests its groups from (t · stagger) mod 4 on, within four in flight */
  void* scratch;    /* split: f32 [parts][rows][n] */
} SpkSmallCut;

#ifdef __cplusplus
extern "C" {
#endif

/* spk_k_linear_decode for SPK_FMT_MXFP8_T16 and at most 8 rows. The WHT64 epilogue takes 64 outputs at
 * once, which only the second launch of `split` has. */
SpkStatus spk_small_linear(SpkRt* rt, const SpkLinearArgs* a, const SpkSmallCut* c);

#ifdef __cplusplus
}
#endif

#endif

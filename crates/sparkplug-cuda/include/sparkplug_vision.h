/* sparkplug_vision.h — the image encoder in the C interface (kernels/vision.cu; docs/P6_PIXTRAL_VISION_SPEC.md §3).
 * Additive, like sparkplug_m2.h: no struct or function of sparkplug_cuda.h changes, and the ABI version did not change
 * with it. No launcher of the text model calls one of these, and none of these reads or writes the text model's state.
 *
 * Activations are FP32 from the pixels to the adapter's rows; weights are the checkpoint's BF16, widened exactly. A
 * matrix is row-major, a weight [n, k] = [outputs, inputs]. One call is for one picture: its patches attend to each
 * other, so several pictures are several passes and need no mask.
 *
 * Every sum has an order that depends on neither the grid nor the other rows of a call: a result is the same bits
 * every time. The structs are mirrored, with the same numbers, by sparkplug-cuda/src/vision.rs. */
#ifndef SPARKPLUG_VISION_H
#define SPARKPLUG_VISION_H

#include <stddef.h>

#include "sparkplug_cuda.h"

#ifdef __cplusplus
extern "C" {
#define SPK_VIS_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define SPK_VIS_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

/* SpkVisLinearArgs.epilogue: what becomes of the products before they are stored. */
enum { SPK_VIS_NONE = 0,
       SPK_VIS_ADD = 1,        /* y += x·wᵀ: a branch joins the residual */
       SPK_VIS_ROPE = 2,       /* the two-dimensional RoPE of the row's patch: queries and keys */
       SPK_VIS_GATE = 3,       /* silu(x·wᵀ) · (x·w2ᵀ) */
       SPK_VIS_GELU_TANH = 4,
       SPK_VIS_GELU_ERF = 5 };

/* spk_v_linear: y [rows, n] from x [rows, k] and w [n, k]. k is a multiple of 8; x and w are 16-byte aligned. */
typedef struct SpkVisLinearArgs {       /* 72 bytes */
  const void*  w;                       /*   0  BF16 [n, k] */
  const void*  w2;                      /*   8  GATE: the second factor's weight, BF16 [n, k]; else unused */
  const float* x;                       /*  16 */
  float*       y;                       /*  24 */
  const float* rope;                    /*  32  ROPE: cos and sin of [positions, head_dim / 2]; else unused */
  uint32_t     rows, n, k, epilogue;    /*  40 */
  uint32_t     cols;                    /*  56  ROPE: row r is the patch at (r / cols, r % cols) */
  uint32_t     head_dim;                /*  60  ROPE: a multiple of 8 that divides n */
  uint32_t     positions;               /*  64  ROPE: rows of `rope`, more than any r / cols and r % cols */
  uint32_t     reserved;                /*  68 */
} SpkVisLinearArgs;
SPK_VIS_ASSERT(sizeof(SpkVisLinearArgs) == 72 && offsetof(SpkVisLinearArgs, rope) == 32 && offsetof(SpkVisLinearArgs, rows) == 40 &&
               offsetof(SpkVisLinearArgs, cols) == 56 && offsetof(SpkVisLinearArgs, positions) == 64, "SpkVisLinearArgs");

/* spk_v_norm: RMSNorm of every row, y = x / sqrt(mean(x²) + eps) · weight. y may be x. */
typedef struct SpkVisNormArgs {         /* 40 bytes */
  const void*  weight;                  /*   0  BF16 [d] */
  const float* x;                       /*   8  [rows, d] */
  float*       y;                       /*  16 */
  uint32_t     rows, d;                 /*  24 */
  float        eps;                     /*  32 */
  uint32_t     reserved;                /*  36 */
} SpkVisNormArgs;
SPK_VIS_ASSERT(sizeof(SpkVisNormArgs) == 40 && offsetof(SpkVisNormArgs, rows) == 24 && offsetof(SpkVisNormArgs, eps) == 32, "SpkVisNormArgs");

/* spk_v_attend: out = softmax(q·kᵀ / sqrt(head_dim)) · v per head, every row over all rows. q, k, v and out are
 * [rows, heads · head_dim], 16-byte aligned; head_dim is a multiple of 8, at most 128. out is none of the others. */
typedef struct SpkVisAttendArgs {       /* 48 bytes */
  const float* q;                       /*   0 */
  const float* k;                       /*   8 */
  const float* v;                       /*  16 */
  float*       out;                     /*  24 */
  uint32_t     rows, heads, head_dim;   /*  32 */
  float        scale;                   /*  44  1 / sqrt(head_dim) */
} SpkVisAttendArgs;
SPK_VIS_ASSERT(sizeof(SpkVisAttendArgs) == 48 && offsetof(SpkVisAttendArgs, rows) == 32 && offsetof(SpkVisAttendArgs, scale) == 44, "SpkVisAttendArgs");

/* spk_v_unfold: the cells of `side` by `side` of a volume of `channels`, one row of y each, cells row by row. Within a
 * row the value of channel c at (dr, dc) of the cell is at (c · side + dr) · side + dc, and what `stride` has more than
 * channels · side² is zero. x is [channels, rows · side, cols · side] (pixels), or with `interleaved`
 * [rows · side · cols · side, channels] (patches). rows and cols count cells. */
typedef struct SpkVisUnfoldArgs {       /* 40 bytes */
  const float* x;                       /*   0 */
  float*       y;                       /*   8  [rows · cols, stride] */
  uint32_t     rows, cols, side, channels; /* 16 */
  uint32_t     stride, interleaved;     /*  32 */
} SpkVisUnfoldArgs;
SPK_VIS_ASSERT(sizeof(SpkVisUnfoldArgs) == 40 && offsetof(SpkVisUnfoldArgs, rows) == 16 && offsetof(SpkVisUnfoldArgs, stride) == 32, "SpkVisUnfoldArgs");

SpkStatus spk_v_linear(SpkRt*, const SpkVisLinearArgs*);
SpkStatus spk_v_norm(SpkRt*, const SpkVisNormArgs*);
SpkStatus spk_v_attend(SpkRt*, const SpkVisAttendArgs*);
SpkStatus spk_v_unfold(SpkRt*, const SpkVisUnfoldArgs*);

#ifdef __cplusplus
}
#endif
#endif /* SPARKPLUG_VISION_H */

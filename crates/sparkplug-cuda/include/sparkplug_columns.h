/* sparkplug_columns.h — W2 of MXFP4 experts stored by column, in the C interface (kernels/k08_columns.cu).
 * Additive, like sparkplug_s2.h: no struct or function of sparkplug_cuda.h changes, and the ABI version did
 * not change with it. */
#ifndef SPARKPLUG_COLUMNS_H
#define SPARKPLUG_COLUMNS_H

#include "sparkplug_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

/* SpkWeight.aux of MXFP4 experts whose W2 is stored by column: of a tensor without a crowded tile, and of one that
 * has some. An S2 plane, the other thing aux can name (sparkplug_s2.h), is line-aligned, so none is at these addresses. */
enum { SPK_AUX_W2_COLUMNS = 1, SPK_AUX_W2_CROWDED = 2 };

/* What a tensor of experts was found to be. Mirrored by sparkplug-core's backend::SpkColumnsStats. */
typedef struct SpkColumnsStats { /* 16 bytes */
  uint32_t experts;
  uint32_t far_rows;  /* rows of W2 whose exponents span more than 3, of experts × 768: they keep them as bytes */
  uint32_t crowded;   /* tiles of 256 rows, of experts × 3, with so many of them that all rows keep them as bytes */
  uint32_t aux;       /* SPK_AUX_W2_*: what the tensor is now. 0: an exponent is 0 or 255, and nothing was written */
} SpkColumnsStats;

/* Stores W2 of each of an MXFP4 tensor's [4096, 768] experts by column, in the place it has: the same values in
 * another order, their exponents packed. Afterwards the tensor is one only for calls whose SpkWeight.aux is
 * out->aux. The experts must be the caller's own copy, never a mapped file. `image`: `image_bytes` of
 * line-aligned device memory, room for one expert's W2 (1,671,168 bytes) at least and used for as many as fit;
 * it is free again afterwards. Waits for the device; not for a capture. */
SpkStatus spk_rt_w2_columns(SpkRt*, const SpkWeight* experts, void* image, uint64_t image_bytes, SpkColumnsStats* out);

#ifdef __cplusplus
}
static inline bool spk_by_column(const SpkWeight& experts) {
  return experts.format == SPK_FMT_MXFP4 && (experts.aux == SPK_AUX_W2_COLUMNS || experts.aux == SPK_AUX_W2_CROWDED);
}
/* W2 of a K08 call over such experts, behind its W1 stage, with the bits that k_expert_line (`lines`: a step's rows) or
 * k_expert leaves. `queue`: that W1 stage has set this one's queue to zero, as all do but k_expert. */
SpkStatus spk_columns_w2(SpkRt* rt, const SpkExpertArgs* a, bool lines, bool queue);
#endif
#endif /* SPARKPLUG_COLUMNS_H */

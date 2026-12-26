/* k08_columns_emu.cpp — production's k08_columns.cu on the CPU: load-time W2 column/scale
 * reordering (k_columns_codes, k_columns_scales) and sparse W2 by column (k_w2_columns O_LINE/O_TILE). */
#include "k08_emu_common.h"

#include "../../../kernels/k08_columns.cu"

extern "C" {

SpkStatus k08_emu_w2_columns(SpkRt* rt, const SpkWeight* w, void* image, uint64_t image_bytes, SpkColumnsStats* out) {
  if (rt && !rt->probe_out) rt->probe_out = (unsigned long long*)calloc(2, sizeof(unsigned long long));
  if (w) emu::weights(w->dev, w->bytes);
  return spk_rt_w2_columns(rt, w, image, image_bytes, out);
}

uint32_t k08_emu_columns_e2m1_pair(uint32_t byte) { return e2m1_pair(byte & 255u); }
}

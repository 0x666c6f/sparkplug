#ifndef SPARKPLUG_EMU_MXF4_ADAPTER_H
#define SPARKPLUG_EMU_MXF4_ADAPTER_H

#include "emu/mxf4_emu.h"

namespace p1 {

/* Included by ../../p1_mxf4/mxf4.cuh, after it defines its tile's scale selectors. */
template <uint32_t S>
void mma_mxf4(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sa, uint32_t sb) {
  mma_mxf4_fragments<a_byte(S), a_thread(S), b_byte(S), b_thread(S)>(c, a, b, sa, sb);
}

}  // namespace p1

#endif

/* cuda_fp16.h — in place of the toolkit's, which a machine without CUDA does not have: what common.cuh uses of it. */
#ifndef SPARKPLUG_EMU_CUDA_FP16_H
#define SPARKPLUG_EMU_CUDA_FP16_H

#include "../arith.h"

struct half {
  uint16_t code;
};
static inline half __ushort_as_half(uint16_t code) { return {code}; }
static inline uint16_t __half_as_ushort(half h) { return h.code; }
static inline half __float2half_rn(float v) { return {emu::half_rn(v)}; }
static inline float __half2float(half h) { return emu::float_of_half(h.code); }

#endif

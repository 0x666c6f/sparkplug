/* The runtime shim of ../../hosttest, for the emulator that build.rs pins. */
#include <stdarg.h>

#include "cuda_emu.h"

namespace emu {

SpkRt* runtime(int sms) {
  SpkRt* rt = new SpkRt();
  rt->sm_count = sms;
  rt->expert_next = calloc(1, 4u * SPK_EXPERT_NEXT_BYTES + SPK_EXPERT_RING_BYTES);
  return rt;
}

}  // namespace emu

SpkStatus spk_fail(SpkRt* rt, SpkStatus st, const char* fmt, ...) {
  va_list v;
  va_start(v, fmt);
  if (rt) vsnprintf(rt->err, sizeof rt->err, fmt, v);
  va_end(v);
  return st;
}

SpkStatus spk_launched(SpkRt*, const char*) { return SPK_OK; }

extern "C" SpkRt* emu_runtime(int sms) { return emu::runtime(sms); }
extern "C" const char* emu_last_error(const SpkRt* rt) { return rt->err; }

/* The packed conversions that ../../hosttest/tests/packed.rs calls. */
extern "C" uint32_t emu_pack_f16(uint32_t lo, uint32_t hi) { return pack_f16(__uint_as_float(lo), __uint_as_float(hi)); }
extern "C" uint32_t emu_pack_bf16(uint32_t lo, uint32_t hi) { return pack_bf16(__uint_as_float(lo), __uint_as_float(hi)); }

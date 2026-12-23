/* k03_emu.cpp — ../../k03_small_m/k03_small_m.cu for the CPU, beside the kernel it would stand in for:
 * production's own k03_linear.cu, of which only the FP16 path (k_linear_decode) can run here. */
#define SPK_L2HINT_K03 0 /* a plain load for the weights */
#include "cuda_emu.h"

namespace { /* the kernels' `extern __shared__` arrays, as in p1_emu.cpp */
constexpr size_t kRegion = 128u << 10;
alignas(128) thread_local uint32_t smem[kRegion / 4u];
alignas(128) thread_local float part[kRegion / 4u];
}  // namespace

/* The other paths of k03_linear.cu are PTX: `asm volatile(…)` stops the process. */
#define asm
#define volatile(...) emu::no_instruction()
#include "../../../kernels/k03_linear.cu"
#undef volatile
#undef asm

#include "../../k03_small_m/k03_small_m.cu"

bool spk_linear_batch_takes(const SpkLinearArgs*) { return false; }
SpkStatus spk_linear_batch(SpkRt* rt, const SpkLinearArgs*, bool) { return spk_fail(rt, SPK_E_UNSUPPORTED, "the batch kernels are not here"); }

extern "C" {

SpkStatus k03_emu_production(SpkRt* rt, const SpkLinearArgs* a) {
  emu::shared_region(smem, kRegion);
  return spk_k_linear_decode(rt, a);
}

SpkStatus k03_emu_small(SpkRt* rt, const SpkLinearArgs* a, const SpkSmallCut* c) {
  emu::shared_region(part, kRegion);
  return spk_small_linear(rt, a, c);
}

uint32_t k03_emu_code_pair(uint32_t codes) { return e4m3x2_to_f16x2(codes); }
}

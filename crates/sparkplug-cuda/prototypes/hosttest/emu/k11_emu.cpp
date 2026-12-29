/* k11_emu.cpp — production's k11_dsa.cu for the CPU: the index of a step, from the scan of its keys to its selection, and
 * K12 for heads that are no multiple of 32 channels. Those that are take the tensor core, which is not here. */
#include "cuda_emu.h"

/* The file's one PTX instruction in these kernels: two E4M3 codes as FP16, exactly. */
namespace emu {
static float e4m3(uint32_t c) {
  const uint32_t e = (c >> 3) & 15u, m = c & 7u;
  const float v = (c & 0x7Fu) == 0x7Fu ? NAN : e ? ldexpf((float)(8u + m), (int)e - 10) : ldexpf((float)m, -9);
  return c & 0x80u ? -v : v;
}
static void k11_ptx(const char* text, uint32_t& h, uint32_t codes) {
  if (strncmp(text, "\"cvt.rn.f16x2.e4m3x2 ", 21) != 0) no_instruction();
  h = (uint32_t)half_rn(e4m3(codes)) | (uint32_t)half_rn(e4m3(codes >> 8)) << 16;
}
}  // namespace emu
#undef asm
#define asm(...) emu::k11_ptx(#__VA_ARGS__, h, codes)

#define __align__(n) __attribute__((aligned(n)))
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline float __fsub_rn(float a, float b) { return emu::add_rn(a, -b); }
static inline int __ffs(uint32_t v) { return __builtin_ffs((int)v); }
static inline uint32_t __clz(uint32_t v) { return v ? (uint32_t)__builtin_clz(v) : 32u; }
/* A block's fibers take turns, so that nothing comes between the load and the store. */
static inline uint32_t atomicAdd(uint32_t* p, uint32_t v) {
  const uint32_t old = *p;
  *p = old + v;
  return old;
}

/* The kernels' `extern __shared__` arrays, as in p1_emu.cpp; one array for all of words, because a call runs two kernels. */
namespace {
constexpr size_t kRegion = 128u << 10;
alignas(128) thread_local uint32_t keysm[kRegion / 4u];
alignas(128) thread_local float sm[kRegion / 4u];
}  // namespace
/* k_smqa_merge names its shared memory `sm`, every other kernel here one of the three below. */
#undef spk_launch
#define spk_launch(rt, kernel, ...) \
  (strcmp(#kernel, "k_smqa_merge") ? emu::shared_region(keysm, sizeof keysm) : emu::shared_region(sm, sizeof sm), emu::launch(rt, kernel, __VA_ARGS__))
#define selsm keysm
#define smw keysm
#define xs keysm

#include "../../../kernels/k11_dsa.cu"

extern "C" {

SpkStatus k11_emu_index(SpkRt* rt, const SpkDsaIndexArgs* a) {
  emu::shared_region(keysm, sizeof keysm);
  return spk_k_dsa_index(rt, a);
}

SpkStatus k12_emu_attend(SpkRt* rt, const SpkSmqaArgs* a) { return spk_k_smqa_attend(rt, a); }

/* The selection alone, over scores a test made up: `rows` rows of a window at ctl->position, `stride` scores apart. */
void k11_emu_select(int selector, const float* scores, uint32_t stride, uint32_t rows, const SpkStepCtl* ctl, const SpkSlotView* slot, uint32_t topk, int32_t* sel) {
  emu::shared_region(keysm, sizeof keysm);
  DsaP p = {};
  p.scores = (float*)scores;
  p.sel = sel;
  p.ctl = ctl;
  p.slot = slot;
  p.ctl_stride = sizeof(SpkStepCtl);
  p.slot_stride = sizeof(SpkSlotView);
  p.per = kOneEntry;
  p.from_ctl = 1u;
  p.rows = p.group = rows;
  p.stride = stride;
  p.topk = topk;
  if (selector == 2) emu::launch(nullptr, k_dsa_select_prefill, rows, kSelWarps * 32u, sel_pf_smem(topk), p);
  else if (selector == 1) emu::launch(nullptr, k_dsa_select_step, rows, kSelWarps * 32u, sel_step_smem(topk), p);
  else emu::launch(nullptr, k_dsa_select, rows, kSelWarps * 32u, 0, p);
}
}

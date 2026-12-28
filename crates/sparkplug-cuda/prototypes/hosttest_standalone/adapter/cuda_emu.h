/* cuda_emu.h: Sparkplug's kernels on https://github.com/0x666c6f/cuda-emulator, in place of ../../hosttest/emu/cuda_emu.h.
 *
 * build.rs puts this folder before the emulator on the include path, and the emulator's root behind it: "emu/…" is a header
 * of the emulator. The guard is that of the header it replaces, by which ../../p1_mxf4/mxf4.cuh knows that it is compiled
 * for the CPU. */
#ifndef SPARKPLUG_CUDA_EMU_H
#define SPARKPLUG_CUDA_EMU_H

/* Compile common.cuh before substituting the launch and device builtins. */
#include "emu/ptx_traps.h"

#define fmaf __fmaf_rn /* the same instruction to nvcc, and whatever the C library has here */
#include "common.cuh"

#include "emu/cuda_builtins.h"

// Opt in only on the K11 translation unit. Its kernel reopens the unnamed
// namespace after common.cuh. Leave the host library and earlier calls alone.
#ifdef SPARKPLUG_EMU_K11_FMAXF
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "K11 fmaxf requires NaNs and signed zeros"
#endif
#include <limits>
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 && FLT_MANT_DIG == 24,
              "K11 fmaxf requires IEEE binary32");
namespace emu::k11 {
inline float fmaxf(float x, float y) {
  // Avoid host FP operations even for signaling NaNs. Two NaNs use the core policy.
  const uint32_t a = bits<uint32_t>(x), b = bits<uint32_t>(y);
  const bool nan_a = (a & 0x7fffffffu) > 0x7f800000u;
  const bool nan_b = (b & 0x7fffffffu) > 0x7f800000u;
  if (nan_a) return nan_b ? bits<float>(kNan) : y;
  if (nan_b) return x;

  // Increasing binary32 order, including subnormals and -0 < +0.
  auto key = [](uint32_t u) { return u >> 31 ? ~u : u ^ 0x80000000u; };
  return key(a) > key(b) ? x : y;
}
}  // namespace emu::k11
namespace {
using emu::k11::fmaxf;
}
#endif

namespace emu {

template <class... K, class... A>
void launch(SpkRt*, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  run_grid(grid, block, smem, [&] { kernel(args...); });
}

/* A runtime for launchers: `sms` SMs, nothing of CUDA. Never freed: a test's process is short. */
SpkRt* runtime(int sms);

}  // namespace emu

/* common.cuh defines these as PTX; every call below this line is the emulated one. */
namespace emu {
/* The public packing helpers put the first argument in the low half. pack_bf16
 * uses the scalar conversion for a NaN in either lane, retaining its payload.
 * Leave raw pack_bf16_finite and the approximate math instructions trapped. */
inline uint32_t pack_half_pair(float lo, float hi) { return f32_to_f16(lo) | ((uint32_t)f32_to_f16(hi) << 16); }
inline uint32_t pack_bfloat_pair(float lo, float hi) { return f32_to_bf16(lo) | ((uint32_t)f32_to_bf16(hi) << 16); }
}  // namespace emu
#define pack_f16 emu::pack_half_pair
#define pack_bf16 emu::pack_bfloat_pair
#define cp_async16(dst, src) emu::copy_async((dst), (src), 16u)
#define cp_async4(dst, src) emu::copy_async((dst), (src), 4u)
#define cp_commit emu::copies_commit
#define cp_wait emu::copies_wait
#define mma_m16n8k16 emu::mma_fp16
#define spk_pdl_entry() ((void)0)
#define spk_pdl_wait() ((void)0)
#define spk_pdl_trigger() ((void)0)
#define spk_prefetch_l2(...) ((void)0)
#ifdef SPARKPLUG_EMU_SYNC_STREAM
#include "sync_stream.h" /* the kernels' own SPK_CUDA and spk_launch stay */
#else
#define spk_launch emu::launch
#undef SPK_CUDA
#define SPK_CUDA(rt, call) ((void)0)
#endif

#endif

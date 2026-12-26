/* k08_emu_common.h — host-emulation glue shared by k08_emu.cpp and k08_columns_emu.cpp.
 *
 * Keeps all production K08 .cu files untouched while preserving indexing, warp shuffles/ballots,
 * tile mapping, reduction order, __ldg weight checks, shared-memory bounds checks, and strict
 * unsupported-PTX trapping (allowing only prefetch.global.L2 as a cache-hint no-op). */
#ifndef SPARKPLUG_K08_EMU_COMMON_H
#define SPARKPLUG_K08_EMU_COMMON_H

#define SPK_L2HINT_K06 0 /* route K06_LDW through __ldg so emu::check_weight validates every weight load */
#include "cuda_emu.h"

#include <type_traits>
#include <utility>

namespace emu {
inline void k08_ptx_volatile(const char* text) {
  if (strncmp(text, "\"prefetch.global.L2 ", 20) != 0) no_instruction();
}

inline void shfl_idx_warp(Lane* const l[32]) {
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t src = l[i]->in[1];
    if (src > 31u) stop("a shuffle reads past the warp");
    l[i]->out[0] = l[src]->in[0];
  }
}

template <class T>
inline T shfl_sync(uint32_t mask, T v, uint32_t src) {
  static_assert(sizeof(T) == 4, "32-bit shuffles");
  if (mask != 0xFFFFFFFFu) stop("a shuffle over part of a warp");
  uint32_t in[2];
  memcpy(in, &v, 4);
  in[1] = src;
  T r;
  memcpy(&r, warp_op(shfl_idx_warp, in, 2).out, 4);
  return r;
}

inline int any_sync(uint32_t mask, int pred) { return __ballot_sync(mask, pred != 0) != 0u; }
}  // namespace emu

#undef volatile
#define volatile(...) ("" : : "r"((emu::k08_ptx_volatile(#__VA_ARGS__), 0)))

static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline int __ffs(uint32_t x) { return x ? __builtin_ffs((int)x) : 0; }

/* A block's fibers take turns on one host thread, so read-modify-write is atomic across fibers. */
static inline uint32_t atomicAdd(uint32_t* p, uint32_t v) {
  const uint32_t old = *p;
  *p = old + v;
  return old;
}

#define __shfl_sync(mask, v, src) emu::shfl_sync((mask), (v), (uint32_t)(src))
#define __any_sync(mask, p) emu::any_sync((mask), (int)(p))

/* Host-side CUDA memory/attribute stubs used by k06_experts.cu and spk_rt_w2_columns (k08_columns.cu). */
enum {
  cudaSuccess = 0,
  cudaMemcpyDeviceToHost = 0,
  cudaMemcpyDeviceToDevice = 0,
  cudaFuncAttributeMaxDynamicSharedMemorySize = 0,
};
using cudaError_t = int;

static inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }
static inline cudaError_t cudaMemsetAsync(void* dst, int v, size_t n, cudaStream_t) {
  memset(dst, v, n);
  return cudaSuccess;
}
static inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, int) {
  memcpy(dst, src, n);
  return cudaSuccess;
}
static inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, int, cudaStream_t) {
  for (size_t r = 0; r < height; r++) memcpy((uint8_t*)dst + r * dpitch, (const uint8_t*)src + r * spitch, width);
  return cudaSuccess;
}
static inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
template <class K>
static inline cudaError_t cudaFuncSetAttribute(K, int, int) {
  return cudaSuccess;
}
template <class K>
static inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* out, K, int, size_t) {
  *out = 1;
  return cudaSuccess;
}

#undef SPK_CUDA
#define SPK_CUDA(rt, call)                                                                                    \
  do {                                                                                                        \
    cudaError_t spk_e_ = (call);                                                                              \
    if (spk_e_ != cudaSuccess) return spk_fail((rt), SPK_E_CUDA, "%s: %s", #call, cudaGetErrorString(spk_e_)); \
  } while (0)

/* Per-TU shared-memory backing arrays for `extern __shared__` declarations in the included .cu files. */
namespace {
constexpr size_t kK08Region = 128u << 10;
alignas(128) thread_local uint32_t smem[kK08Region / 4u];
alignas(128) thread_local float sum_s[kK08Region / 4u];

template <class T, class = void>
struct IsRedP : std::false_type {};
template <class T>
struct IsRedP<T, std::void_t<decltype(std::declval<T>().skip_norm)>> : std::true_type {};

template <class... K, class P, class... A>
inline void k08_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem_bytes, P&& first, A&&... rest) {
  if constexpr (IsRedP<std::decay_t<P>>::value) {
    emu::shared_region(sum_s, sizeof sum_s);
  } else {
    emu::shared_region(smem, sizeof smem);
  }
  emu::launch(rt, kernel, grid, block, smem_bytes, std::forward<P>(first), std::forward<A>(rest)...);
}

template <class... K, class... A>
inline void k08_launch_as(SpkRt* rt, bool, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem_bytes, A&&... args) {
  k08_launch(rt, kernel, grid, block, smem_bytes, std::forward<A>(args)...);
}
}  // namespace

#undef spk_launch
#define spk_launch k08_launch
#define spk_launch_alone k08_launch
#define spk_launch_as k08_launch_as

#endif /* SPARKPLUG_K08_EMU_COMMON_H */

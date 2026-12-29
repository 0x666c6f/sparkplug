/* What the launchers use of CUDA, for the host compiler (tests/launchers.rs): the names of the language, and the calls
 * that launch, next to the runtime of tests/capture. A launch is written down, and no kernel runs. */
#pragma once
/* The buffers of a launcher are addresses here, and nothing is behind them: a memset writes nothing. */
#define SPK_STUB_NO_MEMSET 1
#include "../capture/cuda_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>

#define __device__
#define __global__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __launch_bounds__(...)
using std::isfinite;
using std::max;
using std::min;

struct dim3 {
  uint32_t x, y, z;
  dim3(uint32_t x = 1, uint32_t y = 1, uint32_t z = 1) : x(x), y(y), z(z) {}
};
struct uint4 { uint32_t x, y, z, w; };
struct float4 { float x, y, z, w; };

enum { cudaLaunchAttributeProgrammaticStreamSerialization, cudaLaunchAttributePriority };
enum { cudaFuncAttributeMaxDynamicSharedMemorySize, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
struct cudaLaunchAttribute { int id; struct { int programmaticStreamSerializationAllowed, priority; } val; };
struct cudaLaunchConfig_t { dim3 gridDim, blockDim; size_t dynamicSmemBytes; cudaStream_t stream; cudaLaunchAttribute* attrs; unsigned numAttrs; };

inline thread_local std::deque<const char*> launches; /* the kernels, in order */
inline thread_local int launch_fails_in; /* so many launches from now; 0: none does */

/* Dynamic shared memory a kernel may have: 48 KiB, and what cudaFuncSetAttribute raised it to. */
inline std::map<const void*, size_t> smem_limits;
inline std::mutex smem_lock;
inline size_t smem_limit(const void* kernel) {
  const std::lock_guard<std::mutex> hold(smem_lock);
  const auto at = smem_limits.find(kernel);
  return at == smem_limits.end() ? 48 * 1024 : at->second;
}
template <class... K>
int cudaFuncSetAttribute(void (*kernel)(K...), int, int bytes) {
  if (bytes > 100 * 1024) return failed(cudaErrorInvalidValue);
  const std::lock_guard<std::mutex> hold(smem_lock);
  smem_limits[(const void*)kernel] = (size_t)bytes;
  return 0;
}
template <class... K>
int cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, void (*)(K...), int threads, size_t smem) {
  *n = min(1536 / threads, (int)(100 * 1024 / (smem + 1024)));
  return 0;
}

/* What is left of a kernel's body. */
inline void ran(const char* kernel) { launches.push_back(kernel); }
/* And of a kernel's of K10's prefill: the record layout in the argument that it was handed. */
struct RecordLayout { uint32_t floats, y; }; /* GdpP::rech and GdpP::voff */
inline thread_local std::deque<RecordLayout> layouts; /* one for each launch of such a kernel, in order */
inline void laid_out(uint32_t rech, uint32_t voff) { layouts.push_back({rech, voff}); }
/* And of a kernel's of K03: the rows it was handed, and where they are and go. */
struct Window { uint64_t x, y, rows; };
inline thread_local std::deque<Window> windows; /* one for each launch of such a kernel, in order */
inline void windowed(const void* x, const void* y, uint32_t rows) { windows.push_back({(uint64_t)x, (uint64_t)y, rows}); }
/* The argument that a launch hands over. So many launches with a record layout from now, that layout is a wrong one
 * (v_0 at float 4 and nothing behind it), and nothing else about the launch is; 0: none is. */
inline thread_local int bad_layout_in;
template <class P>
auto handed(P p, int) -> decltype((void)p.rech, (void)p.voff, P(p)) {
  if (bad_layout_in && --bad_layout_in == 0) p.voff = 4u, p.rech = 4u + p.dv;
  return p;
}
template <class P>
P&& handed(P&& p, long) { return std::forward<P>(p); }
/* A launch: refused where CUDA refuses it, and by launch_fails_in. */
template <class... K, class... A>
int launch_kernel(void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... a) {
  const uint64_t threads = (uint64_t)block.x * block.y * block.z;
  const bool fits = grid.x && grid.x <= INT32_MAX && grid.y && grid.y <= 65535 && grid.z && grid.z <= 65535 && threads && threads <= 1024 && smem <= smem_limit((const void*)kernel);
  if (!fits || (launch_fails_in && --launch_fails_in == 0)) return failed(cudaErrorInvalidValue);
  kernel(handed(std::forward<A>(a), 0)...);
  return 0;
}
template <class... K, class... A>
int cudaLaunchKernelEx(const cudaLaunchConfig_t* c, void (*kernel)(K...), A&&... a) {
  return launch_kernel(kernel, c->gridDim, c->blockDim, c->dynamicSmemBytes, std::forward<A>(a)...);
}
/* kernel<<<grid, block, smem, stream>>>(…) is launch(kernel, grid, block, smem, stream)(…) here. */
template <class... K>
auto launch(void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, cudaStream_t) {
  return [=](auto&&... a) { launch_kernel(kernel, grid, block, smem, a...); };
}

inline int cudaMemcpy(void*, const void*, size_t, int) { return 0; }
inline int cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) { return 0; }

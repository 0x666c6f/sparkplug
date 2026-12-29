/* cuda_emu.h — enough of CUDA to run the expert kernels of crates/sparkplug-cuda on the CPU, bit for
 * bit and without a GPU.
 *
 * Every CUDA thread is a fiber. A thread runs until it has to wait for others: at a barrier, a
 * shuffle or an MMA. Several blocks of a grid are resident at once and take turns, some warps of one, then
 * some of another; the order of blocks, warps and lanes is random (emu::cfg.seed), so code that needs a
 * barrier it does not have gives different results from seed to seed. Blocks can also fall behind at
 * random (emu::cfg.pauses), which shows code that relies on another block having come far enough. What a
 * run checks on the way:
 *
 *   - all 32 lanes of a warp meet in the same shuffle or MMA (else: "a warp diverged");
 *   - shared memory starts as garbage, has the size the launcher asked for, to the byte, and has guards around it;
 *   - cp.async data arrives when it is waited for and not before;
 *   - a weight is loaded from an address that is a multiple of its size;
 *   - the device would take the launch: its grid, no more threads than __launch_bounds__ promised, and more than
 *     48 KB of shared memory only for a kernel that cudaFuncSetAttribute allows it.
 *
 * What fails one of these ends the process with status 70 and a line that begins with "emulator:".
 *
 * What it does not model: time, caches, the order in which one thread's writes reach another (memory is
 * sequentially consistent here, and __threadfence does nothing), and how the tensor core rounds. NVIDIA
 * does not document the latter; emu::cfg.rounding chooses one of three rules, all of them functions of the
 * operands of an element and never of its place. That is what the kernels assume of the device
 * (docs/CUDA_KERNELS.md K06) and what crates/sparkplug-cuda/tests/experts.rs checks there. */
#ifndef P4P5_CUDA_EMU_H
#define P4P5_CUDA_EMU_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using std::max;
using std::min;

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)

struct dim3 {
  uint32_t x, y, z;
  dim3(uint32_t a = 1, uint32_t b = 1, uint32_t c = 1) : x(a), y(b), z(c) {}
};
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

/* The running thread. */
extern dim3 threadIdx, blockIdx, gridDim, blockDim;

namespace emu {

constexpr uint32_t kMaxThreads = 1024;                 /* of a block */
constexpr size_t kSmem = 49152, kMaxSmem = 101376;     /* bytes of shared memory a block may have: unasked, and at most (tools/kernel_lab/limits.py) */
constexpr size_t kStack = 48 * 1024;                   /* of a thread's fiber; it says nothing of the device's */

struct Config {
  uint32_t seed = 1;
  int rounding = 0;      /* 0: FP32 additions in order; 1: summed in FP64, rounded once; 2: a tree of FP32 additions */
  int resident = 5;      /* blocks on the device at once, one at least */
  int per_sm = 2;        /* what cudaOccupancyMaxActiveBlocksPerMultiprocessor answers */
  int pauses = 0;        /* after so many of 1,000 turns a block pauses for 1 to 8,192 turns of the others */
};
extern Config cfg;

char* smem();                                       /* dynamic shared memory of the running block */
void barrier();
uint32_t shuffle(uint32_t v, uint32_t from_lane);   /* the v of another lane of the warp */
void mma(float* c[4], const uint32_t a[4], const uint32_t b[2], const float in[4]);
void ldmatrix_x2(uint32_t& lo, uint32_t& hi, uint32_t offset);
void cp_async(uint32_t shared_offset, const void* src, uint32_t bytes, uint32_t from_src);
void cp_commit();
void cp_wait(int groups);
[[noreturn]] void fail(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

/* One launch. Runs to its end. */
void launch(dim3 grid, dim3 block, size_t smem_bytes, const std::function<void()>& body);
size_t& shared_limit(const void* kernel);           /* the shared memory a kernel may be launched with: kSmem until it is set */
/* The first line of a kernel with __launch_bounds__(most): transpile.py puts it there. */
inline void launch_bounds(uint32_t most) {
  if (blockDim.x > most) fail("%u threads a block, and __launch_bounds__(%u)", blockDim.x, most);
}
struct Launch { uint32_t blocks, threads; size_t smem_bytes; };
extern std::vector<Launch> launches;
extern std::function<void()> before_launch;         /* a test's own, if it has one: what happens to memory between two launches */

/* Loads of weights (__ldg and spk_ld_weight) from watched ranges, by the 128-byte line. */
struct Watch {
  const char* name;
  const uint8_t* base;
  uint64_t bytes;
  std::vector<bool> lines;
  uint64_t loads = 0;
  uint64_t touched() const { return (uint64_t)std::count(lines.begin(), lines.end(), true); }
};
extern std::vector<Watch> watches;
void watch(const char* name, const void* base, uint64_t bytes);
void loaded(const void* p, size_t bytes);

template <class To, class From>
inline To bits(From v) {
  static_assert(sizeof(To) == sizeof(From), "a copy of bits");
  To r;
  memcpy(&r, &v, sizeof r);
  return r;
}
template <class T>
inline T load(const T* p) {
  if ((uintptr_t)p % alignof(T)) fail("a load of %zu bytes at %p", sizeof(T), (const void*)p);
  loaded(p, sizeof(T));
  return *p;
}
struct alignas(32) Words8 { uint32_t w[8]; };        /* what one load of 32 bytes brings (spk_ld_stream32) */

}  // namespace emu

inline void __syncthreads() { emu::barrier(); }
inline void __threadfence() {}
inline float __uint_as_float(uint32_t v) { return emu::bits<float>(v); }
inline uint32_t __float_as_uint(float v) { return emu::bits<uint32_t>(v); }
inline int __popc(uint32_t v) { return __builtin_popcount(v); }
inline uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s) {
  uint32_t r = 0;
  for (int i = 0; i < 4; i++) r |= (uint32_t)(((uint64_t)y << 32 | x) >> (8 * (s >> (4 * i) & 7)) & 255) << (8 * i);
  return r;
}
inline uint32_t atomicAdd(uint32_t* at, uint32_t v) {
  const uint32_t old = *at;
  *at = old + v;
  return old;
}
inline uint32_t atomicOr(uint32_t* at, uint32_t v) {
  const uint32_t old = *at;
  *at = old | v;
  return old;
}
inline uint32_t atomicMax(uint32_t* at, uint32_t v) {
  const uint32_t old = *at;
  *at = max(old, v);
  return old;
}
inline uint32_t __shfl_sync(uint32_t mask, uint32_t v, uint32_t lane) {
  if (mask != 0xFFFFFFFFu) emu::fail("a shuffle of part of a warp");
  return emu::shuffle(v, lane & 31u);
}
inline uint32_t __shfl_xor_sync(uint32_t mask, uint32_t v, uint32_t o) { return __shfl_sync(mask, v, (threadIdx.x & 31u) ^ o); }
inline float __shfl_xor_sync(uint32_t mask, float v, uint32_t o) { return __uint_as_float(__shfl_xor_sync(mask, __float_as_uint(v), o)); }
inline float __fmul_rn(float x, float y) { return x * y; }
inline float __fadd_rn(float x, float y) { return x + y; }
inline float __fmaf_rn(float x, float y, float z) { return std::fmaf(x, y, z); }
template <class T>
inline T __ldg(const T* p) { return emu::load(p); }
inline uint32_t __cvta_generic_to_shared(const void* p) { return (uint32_t)((const char*)p - emu::smem()); }

typedef _Float16 half;
inline half __ushort_as_half(uint16_t v) { return emu::bits<half>(v); }
inline uint16_t __half_as_ushort(half v) { return emu::bits<uint16_t>(v); }
inline float __half2float(half v) { return (float)v; }
inline half __float2half_rn(float v) { return (half)v; }

namespace emu {
/* ex2.approx, rcp.approx and rsqrt.approx: here the nearest float, on the device one close to it. */
inline float ex2(float v) { return std::exp2f(v); }
inline float rcp(float v) { return 1.0f / v; }
inline float rsqrt(float v) { return (float)(1.0 / std::sqrt((double)v)); }
/* cvt.u8.u32 followed by cvt.rn.f16x2.e2m1x2. Preserve both signs, including negative zero. */
inline uint32_t e2m1x2(uint32_t v) {
  constexpr uint32_t mag[] = {0, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600};
  return mag[v & 7] | ((v & 8) << 12) | (mag[(v >> 4) & 7] << 16) | ((v & 128) << 24);
}

/* cvt.rn.f16x2.f32 and cvt.rn.bf16x2.f32: the first operand goes to the upper half. */
inline uint32_t f16x2(float hi, float lo) { return (uint32_t)__half_as_ushort((half)hi) << 16 | __half_as_ushort((half)lo); }
inline uint32_t bf16(float v) {
  const uint32_t u = bits<uint32_t>(v);
  return v != v ? 0x7FFFu : (u + 0x7FFFu + (u >> 16 & 1u)) >> 16;
}
inline uint32_t bf16x2(float hi, float lo) { return bf16(hi) << 16 | bf16(lo); }
/* tanhf in the steps of CUDA's, which a kernel may take itself (ClampP in common.cuh): then both have the same bits here
 * too. The C library's rounds some values the other way. */
inline float tanh_of_cuda(float v) {
  const float a = std::fabs(v), z = v * v;
  if (a >= 0x1.333334p-1f) return std::copysign(std::fmaf(rcp(ex2(a * 0x1.715476p+1f) + 1.0f), -2.0f, 1.0f), v);
  float t = std::fmaf(z, 0x1.01e104p-6f, -0x1.ac795cp-5f);
  t = std::fmaf(t, z, 0x1.10b282p-3f);
  t = std::fmaf(t, z, -0x1.5553dap-2f);
  return std::fmaf(t * z, v, v);
}
}  // namespace emu
#define tanhf emu::tanh_of_cuda

/* ---- the host's side ------------------------------------------------------------------------ */

typedef int cudaError_t;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorInvalidPitchValue = 12 };
enum { cudaFuncAttributeMaxDynamicSharedMemorySize = 1 };
enum { cudaLaunchAttributeProgrammaticStreamSerialization = 1, cudaLaunchAttributePriority = 2 };
struct cudaLaunchAttribute {
  int id;
  struct { int programmaticStreamSerializationAllowed, priority; } val;
};
struct cudaLaunchConfig_t {
  dim3 gridDim, blockDim;
  size_t dynamicSmemBytes;
  cudaStream_t stream;
  cudaLaunchAttribute* attrs;
  unsigned numAttrs;
};
inline const char* cudaGetErrorString(cudaError_t e) {
  return e == cudaSuccess ? "no error" : e == cudaErrorInvalidValue ? "invalid argument" : e == cudaErrorInvalidPitchValue ? "invalid pitch argument" : "an error the emulator does not have";
}
template <class F>
cudaError_t cudaFuncSetAttribute(F kernel, int attribute, int value) {
  if (attribute != cudaFuncAttributeMaxDynamicSharedMemorySize || value < 0 || (size_t)value > emu::kMaxSmem) return cudaErrorInvalidValue;
  emu::shared_limit((const void*)kernel) = (size_t)value;
  return cudaSuccess;
}
template <class F>
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, F, int, size_t) { *n = emu::cfg.per_sm; return cudaSuccess; }
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* to, const void* from, size_t n, cudaMemcpyKind) { memcpy(to, from, n); return cudaSuccess; }
inline cudaError_t cudaMemcpy2DAsync(void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t width, size_t height, cudaMemcpyKind, cudaStream_t) {
  if (width > to_pitch || width > from_pitch) return cudaErrorInvalidPitchValue;
  for (size_t i = 0; i < height; i++) memcpy((char*)to + i * to_pitch, (const char*)from + i * from_pitch, width);
  return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { memset(p, v, n); return cudaSuccess; }
template <class... P, class... A>
cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* c, void (*kernel)(P...), A&&... args) {
  const size_t limit = emu::shared_limit((const void*)kernel);
  if (c->dynamicSmemBytes > limit) emu::fail("a launch with %zu bytes of shared memory a block, of a kernel that may have %zu: cudaFuncSetAttribute", c->dynamicSmemBytes, limit);
  const std::tuple<std::decay_t<P>...> params(std::forward<A>(args)...);
  emu::launch(c->gridDim, c->blockDim, c->dynamicSmemBytes, [&] { std::apply(kernel, params); });
  return cudaSuccess;
}

#endif

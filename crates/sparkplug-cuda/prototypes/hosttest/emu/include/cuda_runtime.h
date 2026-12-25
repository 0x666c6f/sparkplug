/* cuda_runtime.h — in place of the toolkit's, which a machine without CUDA does not have: the types and qualifiers that
 * the kernels, their launchers and shim/rt_internal.h name. There is no runtime behind it: nothing here can be called,
 * and a file that needs more of CUDA does not compile. */
#ifndef SPARKPLUG_EMU_CUDA_RUNTIME_H
#define SPARKPLUG_EMU_CUDA_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#define __host__
#define __device__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)
#define __global__ static
#define __shared__ thread_local /* one block at a time per host thread, all its fibers on that thread */

struct uint2 { uint32_t x, y; };
struct uint3 { uint32_t x, y, z; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
static inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
static inline float2 make_float2(float x, float y) { return {x, y}; }

struct dim3 {
  uint32_t x, y, z;
  constexpr dim3(uint32_t x_ = 1, uint32_t y_ = 1, uint32_t z_ = 1) : x(x_), y(y_), z(z_) {}
};

typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
enum { cudaLaunchAttributeProgrammaticStreamSerialization, cudaLaunchAttributePriority };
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

#endif

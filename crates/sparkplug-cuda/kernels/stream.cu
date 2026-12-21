/* stream.cu — the streaming kernel of the residency probe and of the loader's bulk copy
 * (WEIGHT_FORMAT.md §7.3, M0 item 12).
 *
 * Reads [dev, dev + bytes) once, 16 bytes per thread per iteration, each block over its own
 * contiguous slice so that a warp's loads are one 512-byte run. The result is a checksum that
 * depends on every byte, which is what makes the timing a measure of bytes actually delivered.
 * With a destination the bytes are also stored there: on the GB10 that is how weights get from
 * the page-cache mapping into device memory (≈ 50 GB/s through the host's page tables, against
 * 7–18 GB/s for cudaMemcpy from the same mapping; M0_NOTES.md §4).
 */
#include "../shim/rt_internal.h"

#include <chrono>

namespace {

__global__ void __launch_bounds__(256) k_stream_read(const uint4* __restrict__ p, uint64_t n16, uint4* __restrict__ copy_to, unsigned long long* out) {
  const uint64_t per = (n16 + gridDim.x - 1) / gridDim.x;
  const uint64_t lo = per * blockIdx.x;
  const uint64_t hi = lo + per < n16 ? lo + per : n16;
  uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (uint64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    const uint4 v = __ldg(p + i);
    if (copy_to) copy_to[i] = v;
    a0 ^= v.x;
    a1 += v.y;
    a2 ^= v.z;
    a3 += v.w;
  }
  /* XOR of the even words and wrapping sum of the odd words: order-independent, so the CPU can
   * recompute it and every tier must agree. */
  __shared__ unsigned long long acc_x, acc_s;
  if (threadIdx.x == 0) {
    acc_x = 0;
    acc_s = 0;
  }
  __syncthreads();
  atomicXor(&acc_x, (unsigned long long)(a0 ^ a2));
  atomicAdd(&acc_s, (unsigned long long)a1 + (unsigned long long)a3);
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicXor(out, acc_x);
    atomicAdd(out + 1, acc_s & 0xFFFFFFFFull);
  }
}

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

extern "C" SpkStatus spk_rt_stream_read(SpkRt* rt, const void* dev, uint64_t bytes, uint32_t blocks, void* copy_to, uint64_t* checksum, double* seconds) {
  if (!rt || !dev || !checksum || !seconds) return spk_fail(rt, SPK_E_INVALID, "spk_rt_stream_read: null argument");
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "streaming probe during a graph capture");
  SPK_REQUIRE(rt, ((uintptr_t)dev & 15) == 0 && ((uintptr_t)copy_to & 15) == 0 && (bytes & 15) == 0 && bytes > 0, "spk_rt_stream_read: ranges must be 16-byte aligned");
  if (blocks == 0) blocks = (uint32_t)rt->sm_count * 6;
  /* The result lives in device memory: the per-block atomics would otherwise dominate the time. */
  unsigned long long* out = rt->probe_out;
  unsigned long long host[2] = {0, 0};
  cudaError_t e = cudaMemsetAsync(out, 0, sizeof host, rt->stream);
  if (e == cudaSuccess) e = cudaStreamSynchronize(rt->stream);
  const double t0 = now_s();
  if (e == cudaSuccess) {
    k_stream_read<<<blocks, 256, 0, rt->stream>>>((const uint4*)dev, bytes / 16, (uint4*)copy_to, out);
    e = cudaGetLastError();
  }
  if (e == cudaSuccess) e = cudaStreamSynchronize(rt->stream);
  const double t1 = now_s();
  if (e == cudaSuccess) e = cudaMemcpy(host, out, sizeof host, cudaMemcpyDeviceToHost);
  const uint64_t sum = (uint64_t)host[0] ^ ((uint64_t)(host[1] & 0xFFFFFFFFull) << 32);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return spk_fail(rt, SPK_E_CUDA, "streaming read of %llu bytes: %s", (unsigned long long)bytes, cudaGetErrorString(e));
  }
  *checksum = sum;
  *seconds = t1 - t0;
  return SPK_OK;
}

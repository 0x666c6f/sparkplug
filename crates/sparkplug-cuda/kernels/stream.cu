/* stream.cu — the streaming kernel of the residency probe and of the loader's bulk copy
 * (WEIGHT_FORMAT.md §7.3, M0 item 12).
 *
 * Reads [dev, dev + bytes) once, 16 bytes per thread per iteration, each block over its own
 * contiguous slice so that a warp's loads are one 512-byte run. The result is a checksum that
 * depends on every byte, which is what makes the timing a measure of bytes actually delivered.
 * With a destination the bytes are also stored there: on the GB10 that is how weights get from
 * the page-cache mapping into device memory (≈ 50 GB/s through the host's page tables, against
 * 7–18 GB/s for cudaMemcpy from the same mapping; M0_NOTES.md §4).
 *
 * k_stream_crc reads a range the same way and leaves its CRC32C, the checksum an artifact stores of
 * every section: the loader holds what the kernels are going to read against it.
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

/* ---- CRC32C (Castagnoli). A residue is reflected: bit 31 is the coefficient of x⁰. ---- */

constexpr uint32_t kCrcPoly = 0x82F63B78u;

/* a · b mod P. */
__host__ __device__ uint32_t crc_mul(uint32_t a, uint32_t b) {
  uint32_t p = 0;
  for (int i = 0; i < 32; i++) {
    p ^= (a >> 31) ? b : 0u;
    a <<= 1;
    b = (b >> 1) ^ ((b & 1u) ? kCrcPoly : 0u);
  }
  return p;
}

/* pw[i] = x^(8 · 2^i): what 2^i more bytes multiply a CRC register by. */
struct CrcPowers {
  uint32_t pw[40];
};

__host__ __device__ uint32_t crc_shift(const CrcPowers& c, uint32_t v, uint64_t bytes) {
  for (int i = 0; bytes != 0; i++, bytes >>= 1)
    if (bytes & 1u) v = crc_mul(c.pw[i], v);
  return v;
}

/* The register over `n16` 16-byte words, started at 0: the XOR over the words w of w · x^(8 · bytes
 * from w to the end). A thread takes the same words as in k_stream_read, 4,096 bytes apart, with a
 * register for each of the four 32-bit lanes of its loads; one step multiplies a register by
 * x^(8 · 4096), a byte at a time through `tab`. */
__global__ void __launch_bounds__(256) k_stream_crc(const uint4* __restrict__ p, uint64_t n16, CrcPowers c, uint32_t* out) {
  __shared__ uint32_t tab[4][256];
  __shared__ uint32_t acc;
  for (uint32_t b = 0; b < 4u; b++) tab[b][threadIdx.x] = crc_mul(c.pw[12], threadIdx.x << (8u * b));
  if (threadIdx.x == 0) acc = 0;
  __syncthreads();
  const uint64_t per = (n16 + gridDim.x - 1) / gridDim.x;
  const uint64_t lo = per * blockIdx.x;
  const uint64_t hi = lo + per < n16 ? lo + per : n16;
  uint32_t r[4] = {0, 0, 0, 0};
  uint64_t after = 0; /* bytes from the thread's last load to the end; 0 = it had none */
  for (uint64_t i = lo + threadIdx.x; i < hi; i += 256u) {
    const uint4 v = __ldg(p + i);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; k++) r[k] = tab[0][r[k] & 255u] ^ tab[1][(r[k] >> 8) & 255u] ^ tab[2][(r[k] >> 16) & 255u] ^ tab[3][r[k] >> 24] ^ w[k];
    after = (n16 - i) * 16u;
  }
  if (after != 0) {
    uint32_t v = r[0];
    for (int k = 1; k < 4; k++) v = crc_mul(c.pw[2], v) ^ r[k];
    atomicXor(&acc, crc_shift(c, v, after - 12u));
  }
  __syncthreads();
  if (threadIdx.x == 0) atomicXor(out, acc);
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

extern "C" SpkStatus spk_rt_crc32c(SpkRt* rt, const void* dev, uint64_t bytes, uint32_t* crc) {
  if (!rt || !dev || !crc) return spk_fail(rt, SPK_E_INVALID, "spk_rt_crc32c: null argument");
  if (rt->capturing) return spk_fail(rt, SPK_E_CAPTURE, "a checksum during a graph capture");
  SPK_REQUIRE(rt, ((uintptr_t)dev & 15) == 0, "spk_rt_crc32c: the range must start 16-byte aligned");
  CrcPowers c;
  c.pw[0] = 1u << 23; /* x⁸ */
  for (int i = 1; i < 40; i++) c.pw[i] = crc_mul(c.pw[i - 1], c.pw[i - 1]);
  const uint64_t n16 = bytes / 16;
  uint32_t reg = 0;
  if (n16 > 0) {
    uint32_t* out = (uint32_t*)rt->probe_out;
    SPK_CUDA(rt, cudaMemsetAsync(out, 0, sizeof reg, rt->stream));
    const uint64_t most = (uint64_t)rt->sm_count * 6u, rounds = (n16 + 255u) / 256u;
    k_stream_crc<<<(uint32_t)(rounds < most ? rounds : most), 256, 0, rt->stream>>>((const uint4*)dev, n16, c, out);
    SPK_TRY(spk_launched(rt, "stream_crc"));
    SPK_CUDA(rt, cudaStreamSynchronize(rt->stream));
    SPK_CUDA(rt, cudaMemcpy(&reg, out, sizeof reg, cudaMemcpyDeviceToHost));
  }
  /* The register starts at all ones, and the last bytes % 16 go through it here. */
  reg ^= crc_shift(c, 0xFFFFFFFFu, n16 * 16);
  uint8_t tail[16];
  const uint64_t left = bytes % 16;
  if (left > 0) SPK_CUDA(rt, cudaMemcpy(tail, (const uint8_t*)dev + n16 * 16, left, cudaMemcpyDeviceToHost));
  for (uint64_t i = 0; i < left; i++) reg = crc_mul(c.pw[0], reg ^ tail[i]);
  *crc = ~reg;
  return SPK_OK;
}

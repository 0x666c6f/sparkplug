/* sampler_math.cuh — the sampler's arithmetic, shared by K14 (k14_sample.cu) and the draft head's draw
 * (l1_draft_screen.cu): each function is the CPU's, operation for operation (sparkplug-core `numerics`,
 * `sampler`, `sampled_drafts`). */
#ifndef SPARKPLUG_SAMPLER_MATH_CUH
#define SPARKPLUG_SAMPLER_MATH_CUH
#include "common.cuh"

namespace {

/* ---- exp64: numerics::exp64, operation for operation ------------------------------------------ */

__device__ __forceinline__ double pow2i(int e) { return __longlong_as_double((long long)(e + 1023) << 52); }

__device__ __noinline__ double exp64(double x) {
  if (x != x) return x;
  if (x > 709.782712893384) return __longlong_as_double(0x7FF0000000000000ll);
  if (x < -745.1332191019412) return 0.0;
  const double inv_ln2 = __longlong_as_double(0x3FF71547652B82FEll);
  const double ln2_hi = __longlong_as_double(0x3FE62E42FEE00000ll);
  const double ln2_lo = __longlong_as_double(0x3DEA39EF35793C76ll);
  const double kf = floor(__dadd_rn(__dmul_rn(x, inv_ln2), 0.5));
  const double r = __dsub_rn(__dsub_rn(x, __dmul_rn(kf, ln2_hi)), __dmul_rn(kf, ln2_lo));
  /* 1/n! for n = 13 … 0: each a correctly rounded quotient of two exact doubles, folded here as
   * numerics::exp64 computes it. */
  double p = 1.0 / 6227020800.0;
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 479001600.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 39916800.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 3628800.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 362880.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 40320.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 5040.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 720.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 120.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 24.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 6.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0 / 2.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0);
  p = __dadd_rn(__dmul_rn(p, r), 1.0);
  const int k = (int)kf, half = k >> 1;
  return __dmul_rn(__dmul_rn(p, pow2i(half)), pow2i(k - half));
}

/* sampler::weight's argument: logit/T − best/T in single precision. */
__device__ __forceinline__ float rel_logit(float logit, float t, float best_over_t) { return __fsub_rn(__fdiv_rn(logit, t), best_over_t); }

/* numerics::uniform_at: Philox4x32-10 keyed by the request seed, counter = the position. */
__device__ __forceinline__ float uniform_at(uint64_t seed, uint64_t position) {
  uint32_t c0 = (uint32_t)position, c1 = (uint32_t)(position >> 32), c2 = 0u, c3 = 0u;
  uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
  for (int round = 0; round < 10; round++) {
    if (round > 0) {
      k0 += 0x9E3779B9u;
      k1 += 0xBB67AE85u;
    }
    const uint64_t p0 = (uint64_t)0xD2511F53u * c0, p1 = (uint64_t)0xCD9E8D57u * c2;
    const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0, n1 = (uint32_t)p1, n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1, n3 = (uint32_t)p0;
    c0 = n0, c1 = n1, c2 = n2, c3 = n3;
  }
  return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

/* sampled_drafts::uniform53: the same generator with the stream in counter word 2, 53 bits of its
 * first two words. Streams: 1 the accept test, 2 the residual draw, 3 the draft's draw. */
enum { SPK_STREAM_ACCEPT = 1, SPK_STREAM_RESIDUAL = 2, SPK_STREAM_DRAFT = 3 };

__device__ __forceinline__ double uniform53(uint64_t seed, uint64_t position, uint32_t stream) {
  uint32_t c0 = (uint32_t)position, c1 = (uint32_t)(position >> 32), c2 = stream, c3 = 0u;
  uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
  for (int round = 0; round < 10; round++) {
    if (round > 0) {
      k0 += 0x9E3779B9u;
      k1 += 0xBB67AE85u;
    }
    const uint64_t p0 = (uint64_t)0xD2511F53u * c0, p1 = (uint64_t)0xCD9E8D57u * c2;
    const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0, n1 = (uint32_t)p1, n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1, n3 = (uint32_t)p0;
    c0 = n0, c1 = n1, c2 = n2, c3 = n3;
  }
  /* An integer below 2^53 and a power of two: both steps are exact. */
  return (double)((((uint64_t)c0 << 32) | c1) >> 11) * (1.0 / 9007199254740992.0);
}

}  // namespace

#endif /* SPARKPLUG_SAMPLER_MATH_CUH */

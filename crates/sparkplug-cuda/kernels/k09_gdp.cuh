/* k09_gdp.cuh — what K09's step kernel (k09_decode.cu) and the prefill kernels of K10
 * (k10_prefill.cu) share: the arithmetic of the mixer, each operation and its order defined once, and
 * the layout of a slot's state ring. Decode and prefill compute the same bits because they issue
 * the same operations (P-11); they differ in where operands come from and where states go.
 */
#ifndef SPARKPLUG_K09_GDP_CUH
#define SPARKPLUG_K09_GDP_CUH

#include "common.cuh"

namespace gdp {

const uint32_t kEpt = 8;          /* state elements per thread */
const uint32_t kScanThreads = 1024;
const uint32_t kPrepWarps = 8;    /* segments of a gate's dot product, one per warp */

/* ---- the arithmetic every GDP kernel shares: one definition, one order of operations -------- */

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}

/* Sum over the aligned group of `n` lanes (a power of two) this lane belongs to. */
__device__ __forceinline__ float group_sum(float v, uint32_t n) {
  if (n == 16u) {
#pragma unroll
    for (uint32_t o = 8u; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
  }
  for (uint32_t o = n >> 1; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}

/* A thread's share of a row's dot product: four chains over its kEpt elements. */
__device__ __forceinline__ float dot_part(const float* s, const float* k) {
  float a0 = __fmul_rn(s[0], k[0]), a1 = __fmul_rn(s[1], k[1]), a2 = __fmul_rn(s[2], k[2]), a3 = __fmul_rn(s[3], k[3]);
#pragma unroll
  for (int i = 4; i < (int)kEpt; i += 4) {
    a0 = __fmaf_rn(s[i], k[i], a0);
    a1 = __fmaf_rn(s[i + 1], k[i + 1], a1);
    a2 = __fmaf_rn(s[i + 2], k[i + 2], a2);
    a3 = __fmaf_rn(s[i + 3], k[i + 3], a3);
  }
  return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

/* The causal conv (kernel 4) over four consecutive raw inputs; `w` holds the four BF16 weights. */
__device__ __forceinline__ float conv4(float t0, float t1, float t2, float t3, uint64_t w) {
  float c = __fmul_rn(t0, bf16_to_f32((uint16_t)w));
  c = __fmaf_rn(t1, bf16_to_f32((uint16_t)(w >> 16)), c);
  c = __fmaf_rn(t2, bf16_to_f32((uint16_t)(w >> 32)), c);
  return __fmaf_rn(t3, bf16_to_f32((uint16_t)(w >> 48)), c);
}

/* A head's decay from its gate's dot product. */
__device__ __forceinline__ float decay_gate(float tot, float a_log, float dt_bias) {
  const float t = __fadd_rn(tot, dt_bias);
  const float sp = t > 20.0f ? t : log1pf(expf(t));
  return expf(__fmul_rn(-expf(a_log), sp));
}

/* The kEpt elements a thread holds of a row of the state, or of a vector it meets: every tpr-th. */
__device__ __forceinline__ void load8(float v[kEpt], const float* src, uint32_t tpr) {
#pragma unroll
  for (uint32_t i = 0; i < kEpt; i++) v[i] = src[i * tpr];
}
__device__ __forceinline__ void store8(float* dst, uint32_t tpr, const float v[kEpt]) {
#pragma unroll
  for (uint32_t i = 0; i < kEpt; i++) dst[i * tpr] = v[i];
}

/* One mixer's share of a slot's state ring. Entry indices are reduced modulo `entries`: a kernel
 * cannot report "ring entry out of range" as the reference does. */
struct Ring {
  uint8_t* at;       /* the mixer's block in entry 0 */
  uint64_t stride;
  uint32_t entries;
  __device__ __forceinline__ uint8_t* entry(uint32_t e) const { return at + (uint64_t)(e % entries) * stride; }
};

/* f32 values of one head's factor record: k̂[nh][dk] | v'[nh][dv] | e (GdpGeom::factor_floats). */
__host__ __device__ __forceinline__ uint64_t factor_floats(uint32_t nh, uint32_t dk, uint32_t dv) { return (uint64_t)nh * ((uint64_t)dk + dv) + 1u; }

/* Byte offset of head hh's share of a mixer's block in a ring entry: the factor record starts it. */
__device__ __forceinline__ uint64_t head_share(uint32_t hh, uint32_t dk, uint32_t dv) { return (uint64_t)hh * dv * dk * 4u; }

/* Applies the factor record `f` to a thread's kEpt elements of state row `row` (elements
 * part + i·tpr): the recurrence's S ← e·S and S[a, b] += v'[j][a]·k̂[j][b], with the instructions
 * the recurrence issues. Element-wise, so the bits do not depend on which thread owns what. */
__device__ __forceinline__ void replay(float* S, const float* f, uint32_t row, uint32_t part, uint32_t tpr, uint32_t dk, uint32_t dv, uint32_t nh) {
  const float e = f[(uint64_t)nh * (dk + dv)];
#pragma unroll
  for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmul_rn(S[i], e);
  for (uint32_t j = 0; j < nh; j++) {
    const float vp = f[nh * dk + j * dv + row];
    const float* kp = f + j * dk + part;
#pragma unroll
    for (uint32_t i = 0; i < kEpt; i++) S[i] = __fmaf_rn(vp, kp[i * tpr], S[i]);
  }
}

}  // namespace gdp

#endif /* SPARKPLUG_K09_GDP_CUH */

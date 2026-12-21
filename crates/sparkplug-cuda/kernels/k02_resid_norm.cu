/* K02 resid_norm — wide-residual write, read mix and RMSNorm, fused (CUDA_KERNELS.md K02).
 *
 * One block per row. Each thread owns every 256th column (12 at d = 3,072) and keeps its mixed
 * values in registers between the two phases: (1) write the streams, form the read mixes and
 * their sums of squares; (2) after one block-wide reduction, scale and store.
 *
 * The write and the mixes use the reference's exact operation order (`__fmul_rn`/`__fadd_rn`), so
 * the stored streams are bit-identical to the reference backend's; only the order of the mean's
 * summation differs (≤ 1 BF16 ulp on the normalised outputs).
 */
#include "common.cuh"

namespace {

constexpr int kMaxCols = 16;   /* columns per thread: d_model ≤ 4,096 */

struct ResidParams {
  float write_gain[3], retain[3], read_a[3], read_b[3];
  float eps;
  uint32_t ops, d;
};

__device__ __forceinline__ float block_sum(float v, float* red) {
  /* Warp shuffle, then one 8-float shared reduction. */
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.0f;
  for (int w = 0; w < 8; w++) s += red[w];
  __syncthreads();
  return s;
}

__global__ void __launch_bounds__(256) k_resid_norm(uint16_t* __restrict__ streams, const uint16_t* __restrict__ update, uint16_t* __restrict__ out_a,
                                                    uint16_t* __restrict__ out_b, const uint16_t* __restrict__ plain_in,
                                                    const uint16_t* __restrict__ weight_a, const uint16_t* __restrict__ weight_b, ResidParams p) {
  __shared__ float red[8];
  const uint32_t d = p.d, r = blockIdx.x;
  float ma[kMaxCols], mb[kMaxCols];
  float sa = 0.0f, sb = 0.0f;
  int n = 0;
  if (p.ops & SPK_RN_PLAIN) {
    const uint16_t* x = plain_in + (uint64_t)r * d;
    for (uint32_t i = threadIdx.x; i < d; i += 256, n++) {
      ma[n] = bf16_to_f32(x[i]);
      sa += ma[n] * ma[n];
    }
  } else {
    uint16_t* st = streams + (uint64_t)r * 3u * d;
    const uint16_t* u = update + (uint64_t)r * d;
    for (uint32_t i = threadIdx.x; i < d; i += 256, n++) {
      float s0 = bf16_to_f32(st[i]), s1 = bf16_to_f32(st[d + i]), s2 = bf16_to_f32(st[2u * d + i]);
      if (p.ops & SPK_RN_WRITE) {
        const float uv = bf16_to_f32(u[i]);
        const uint16_t b0 = f32_to_bf16(__fadd_rn(__fmul_rn(s0, p.retain[0]), __fmul_rn(p.write_gain[0], uv)));
        const uint16_t b1 = f32_to_bf16(__fadd_rn(__fmul_rn(s1, p.retain[1]), __fmul_rn(p.write_gain[1], uv)));
        const uint16_t b2 = f32_to_bf16(__fadd_rn(__fmul_rn(s2, p.retain[2]), __fmul_rn(p.write_gain[2], uv)));
        st[i] = b0;
        st[d + i] = b1;
        st[2u * d + i] = b2;
        s0 = bf16_to_f32(b0);
        s1 = bf16_to_f32(b1);
        s2 = bf16_to_f32(b2);
      }
      if (p.ops & SPK_RN_READ_A) {
        ma[n] = __fadd_rn(__fadd_rn(__fmul_rn(p.read_a[0], s0), __fmul_rn(p.read_a[1], s1)), __fmul_rn(p.read_a[2], s2));
        sa += ma[n] * ma[n];
      }
      if (p.ops & SPK_RN_READ_B) {
        mb[n] = __fadd_rn(__fadd_rn(__fmul_rn(p.read_b[0], s0), __fmul_rn(p.read_b[1], s1)), __fmul_rn(p.read_b[2], s2));
        sb += mb[n] * mb[n];
      }
    }
  }
  if (p.ops & (SPK_RN_READ_A | SPK_RN_PLAIN)) {
    const float ms = block_sum(sa, red) / (float)d;
    const float rinv = 1.0f / sqrtf(ms + p.eps);
    uint16_t* o = out_a + (uint64_t)r * d;
    n = 0;
    for (uint32_t i = threadIdx.x; i < d; i += 256, n++) o[i] = f32_to_bf16(__fmul_rn(__fmul_rn(ma[n], rinv), bf16_to_f32(weight_a[i])));
  }
  if (p.ops & SPK_RN_READ_B) {
    const float ms = block_sum(sb, red) / (float)d;
    const float rinv = 1.0f / sqrtf(ms + p.eps);
    uint16_t* o = out_b + (uint64_t)r * d;
    n = 0;
    for (uint32_t i = threadIdx.x; i < d; i += 256, n++) o[i] = f32_to_bf16(__fmul_rn(__fmul_rn(mb[n], rinv), bf16_to_f32(weight_b[i])));
  }
}

}  // namespace

extern "C" SpkStatus spk_k_resid_norm(SpkRt* rt, const SpkResidNormArgs* a) {
  SPK_ARGS(rt, a, "K02");
  SPK_REQUIRE(rt, a->rows > 0 && a->d_model > 0 && a->d_model <= 256u * kMaxCols, "K02: d_model %u is outside (0, %u]", a->d_model, 256u * kMaxCols);
  ResidParams p;
  for (int s = 0; s < 3; s++) {
    p.write_gain[s] = a->write_gain[s];
    p.retain[s] = a->retain[s];
    p.read_a[s] = a->read_a[s];
    p.read_b[s] = a->read_b[s];
  }
  p.eps = a->eps;
  p.d = a->d_model;
  if (a->ops & SPK_RN_PLAIN) {
    p.ops = SPK_RN_PLAIN;
    SPK_REQUIRE(rt, a->plain_in && a->out_a && a->weight_a, "K02: PLAIN needs plain_in, out_a and weight_a");
  } else {
    p.ops = a->ops & (SPK_RN_WRITE | SPK_RN_READ_A | SPK_RN_READ_B);
    SPK_REQUIRE(rt, p.ops != 0, "K02: no operation");
    SPK_REQUIRE(rt, a->streams, "K02: null streams");
    SPK_REQUIRE(rt, !(p.ops & SPK_RN_WRITE) || a->update, "K02: WRITE needs an update");
    SPK_REQUIRE(rt, !(p.ops & SPK_RN_READ_A) || (a->out_a && a->weight_a), "K02: READ_A needs out_a and weight_a");
    SPK_REQUIRE(rt, !(p.ops & SPK_RN_READ_B) || (a->out_b && a->weight_b), "K02: READ_B needs out_b and weight_b");
  }
  k_resid_norm<<<a->rows, 256, 0, rt->stream>>>((uint16_t*)a->streams, (const uint16_t*)a->update, (uint16_t*)a->out_a, (uint16_t*)a->out_b,
                                               (const uint16_t*)a->plain_in, (const uint16_t*)a->weight_a, (const uint16_t*)a->weight_b, p);
  return spk_launched(rt, "K02 resid_norm");
}

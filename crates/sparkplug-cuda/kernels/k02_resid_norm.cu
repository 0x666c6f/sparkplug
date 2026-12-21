/* K02 resid_norm — wide-residual write, read mix and RMSNorm, fused (CUDA_KERNELS.md K02).
 *
 * One block per row. A thread owns u32 words, two adjacent BF16 columns each, so that every load
 * and every store of a warp is one whole 128-byte line (M1_NOTES.md §5.2), and the block is wide
 * (d/4 threads, at most 1,024) so that a thread owns few of them: at d = 3,072, 24 warps with two
 * words per thread. Mixed values stay in registers between the two phases: (1) write the streams,
 * form the read mixes and their sums of squares; (2) after one block-wide reduction for both
 * mixes, scale and store.
 *
 * The write and the mixes use the reference's exact operation order (`__fmul_rn`/`__fadd_rn`), so
 * the stored streams are bit-identical to the reference backend's; only the order of the mean's
 * summation differs (≤ 1 BF16 ulp on the normalised outputs). The order depends on d alone, not on
 * the number of rows, so decode and prefill agree bit for bit.
 *
 * PLAIN norms rows that are not a wide residual; PLAIN | PAIR (M2) norms two sets of plain rows,
 * each with its own weight, and stores them side by side in rows of 2 · d (the drafter's `eagle`
 * input and the two reads of its FFN): one launch where two would each wait for the other.
 */
#include "common.cuh"

namespace {

constexpr int kMaxWords = 4;   /* u32 words per thread: d_model ≤ 8,192 */

struct ResidParams {
  float write_gain[3], retain[3], read_a[3], read_b[3];
  float eps;
  uint32_t ops, d;
};

__device__ __forceinline__ float bf16_half(uint32_t w, int h) { return __uint_as_float(h ? w & 0xFFFF0000u : w << 16); }

__device__ __forceinline__ uint32_t bf16_word(float lo, float hi) { return (uint32_t)f32_to_bf16(lo) | ((uint32_t)f32_to_bf16(hi) << 16); }

/* One stream word after the write: s · retain + gain · u, per column, in the reference's order. */
__device__ __forceinline__ uint32_t resid_write(uint32_t s, uint32_t u, float retain, float gain) {
  return bf16_word(__fadd_rn(__fmul_rn(bf16_half(s, 0), retain), __fmul_rn(gain, bf16_half(u, 0))),
                   __fadd_rn(__fmul_rn(bf16_half(s, 1), retain), __fmul_rn(gain, bf16_half(u, 1))));
}

__device__ __forceinline__ float resid_mix(const float g[3], uint32_t w0, uint32_t w1, uint32_t w2, int h) {
  return __fadd_rn(__fadd_rn(__fmul_rn(g[0], bf16_half(w0, h)), __fmul_rn(g[1], bf16_half(w1, h))), __fmul_rn(g[2], bf16_half(w2, h)));
}

/* out = m · rinv · weight for the thread's words. */
__device__ __forceinline__ void resid_store(uint32_t* o, const uint32_t* weight, const float* m, float rinv, uint32_t hw) {
  int n = 0;
  for (uint32_t i = threadIdx.x; i < hw; i += blockDim.x, n += 2) {
    const uint32_t w = weight[i];
    o[i] = bf16_word(__fmul_rn(__fmul_rn(m[n], rinv), bf16_half(w, 0)), __fmul_rn(__fmul_rn(m[n + 1], rinv), bf16_half(w, 1)));
  }
}

__global__ void __launch_bounds__(1024) k_resid_norm(uint32_t* __restrict__ streams, const uint32_t* __restrict__ update, uint32_t* __restrict__ out_a,
                                                     uint32_t* __restrict__ out_b, const uint32_t* __restrict__ plain_in,
                                                     const uint32_t* __restrict__ weight_a, const uint32_t* __restrict__ weight_b, ResidParams p) {
  spk_pdl_entry();
  __shared__ float red[2][32]; /* per warp: the sums of squares of the two mixes */
  __shared__ float tot[2];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, hw = p.d / 2u, r = blockIdx.x;
  float ma[2 * kMaxWords], mb[2 * kMaxWords];
  float sa = 0.0f, sb = 0.0f;
  int n = 0;
  if (p.ops & SPK_RN_PLAIN) {
    const uint32_t* x = plain_in + (uint64_t)r * hw;
    for (uint32_t i = tid; i < hw; i += blockDim.x, n += 2) {
      const uint32_t w = x[i];
      ma[n] = bf16_half(w, 0);
      ma[n + 1] = bf16_half(w, 1);
      sa += ma[n] * ma[n];
      sa += ma[n + 1] * ma[n + 1];
    }
    if (p.ops & SPK_RN_PAIR) {
      /* The second plain input: the same sums, in the same order, with its own norm. */
      const uint32_t* u = update + (uint64_t)r * hw;
      n = 0;
      for (uint32_t i = tid; i < hw; i += blockDim.x, n += 2) {
        const uint32_t w = u[i];
        mb[n] = bf16_half(w, 0);
        mb[n + 1] = bf16_half(w, 1);
        sb += mb[n] * mb[n];
        sb += mb[n + 1] * mb[n + 1];
      }
    }
  } else {
    uint32_t* st = streams + (uint64_t)r * 3u * hw;
    const uint32_t* u = update + (uint64_t)r * hw;
    const float* v = (const float*)plain_in + (uint64_t)r * p.d;   /* SUM: f32 rows */
    for (uint32_t i = tid; i < hw; i += blockDim.x, n += 2) {
      uint32_t w0 = st[i], w1 = st[hw + i], w2 = st[2u * hw + i];
      if (p.ops & SPK_RN_WRITE) {
        uint32_t uw = u[i];
        if (p.ops & SPK_RN_SUM) uw = bf16_word(__fadd_rn(v[2u * i], bf16_half(uw, 0)), __fadd_rn(v[2u * i + 1u], bf16_half(uw, 1)));
        w0 = resid_write(w0, uw, p.retain[0], p.write_gain[0]);
        w1 = resid_write(w1, uw, p.retain[1], p.write_gain[1]);
        w2 = resid_write(w2, uw, p.retain[2], p.write_gain[2]);
        st[i] = w0;
        st[hw + i] = w1;
        st[2u * hw + i] = w2;
      }
#pragma unroll
      for (int h = 0; h < 2; h++) {
        if (p.ops & SPK_RN_READ_A) {
          ma[n + h] = resid_mix(p.read_a, w0, w1, w2, h);
          sa += ma[n + h] * ma[n + h];
        }
        if (p.ops & SPK_RN_READ_B) {
          mb[n + h] = resid_mix(p.read_b, w0, w1, w2, h);
          sb += mb[n + h] * mb[n + h];
        }
      }
    }
  }
  if ((p.ops & (SPK_RN_READ_A | SPK_RN_READ_B | SPK_RN_PLAIN)) == 0) return;
  /* Both sums: lanes, then the block's warps in warp 0. */
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sa += __shfl_xor_sync(0xFFFFFFFFu, sa, o);
    sb += __shfl_xor_sync(0xFFFFFFFFu, sb, o);
  }
  if (lane == 0) {
    red[0][warp] = sa;
    red[1][warp] = sb;
  }
  __syncthreads();
  if (warp == 0) {
    const bool on = lane < (blockDim.x >> 5);
    float ta = on ? red[0][lane] : 0.0f, tb = on ? red[1][lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ta += __shfl_xor_sync(0xFFFFFFFFu, ta, o);
      tb += __shfl_xor_sync(0xFFFFFFFFu, tb, o);
    }
    if (lane == 0) {
      tot[0] = ta;
      tot[1] = tb;
    }
  }
  __syncthreads();
  if (p.ops & SPK_RN_PAIR) {
    /* Rows of 2 · d: the first input's norm, then the second's. */
    uint32_t* o = out_a + (uint64_t)r * 2u * hw;
    resid_store(o, weight_a, ma, 1.0f / sqrtf(tot[0] / (float)p.d + p.eps), hw);
    resid_store(o + hw, weight_b, mb, 1.0f / sqrtf(tot[1] / (float)p.d + p.eps), hw);
    return;
  }
  if (p.ops & (SPK_RN_READ_A | SPK_RN_PLAIN)) resid_store(out_a + (uint64_t)r * hw, weight_a, ma, 1.0f / sqrtf(tot[0] / (float)p.d + p.eps), hw);
  if (p.ops & SPK_RN_READ_B) resid_store(out_b + (uint64_t)r * hw, weight_b, mb, 1.0f / sqrtf(tot[1] / (float)p.d + p.eps), hw);
}

}  // namespace

extern "C" SpkStatus spk_k_resid_norm(SpkRt* rt, const SpkResidNormArgs* a) {
  SPK_ARGS(rt, a, "K02");
  SPK_REQUIRE(rt, a->rows > 0 && a->d_model > 0, "K02: empty window");
  /* Words per row, and a block of d/4 threads (whole warps, at most 1,024). */
  const uint32_t hw = a->d_model / 2u;
  uint32_t threads = (uint32_t)spk_up((hw + 1u) / 2u, 32);
  if (threads > 1024u) threads = 1024u;
  const uintptr_t ptrs = (uintptr_t)a->streams | (uintptr_t)a->update | (uintptr_t)a->out_a | (uintptr_t)a->out_b | (uintptr_t)a->plain_in | (uintptr_t)a->weight_a |
                         (uintptr_t)a->weight_b;
  if (a->d_model % 2u != 0 || hw > threads * (uint32_t)kMaxWords || (ptrs & 3u) != 0)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "K02: d_model %u is odd or above %u, or a buffer is not 4-byte aligned", a->d_model, 2048u * (uint32_t)kMaxWords);
  ResidParams p;
  for (int s = 0; s < 3; s++) {
    p.write_gain[s] = a->write_gain[s];
    p.retain[s] = a->retain[s];
    p.read_a[s] = a->read_a[s];
    p.read_b[s] = a->read_b[s];
  }
  p.eps = a->eps;
  p.d = a->d_model;
  if (a->ops & SPK_RN_PAIR) {
    SPK_REQUIRE(rt, a->ops == (SPK_RN_PLAIN | SPK_RN_PAIR), "K02: PAIR goes with PLAIN only");
    SPK_REQUIRE(rt, a->plain_in && a->update && a->out_a && a->weight_a && a->weight_b, "K02: PAIR needs plain_in, update, out_a and both weights");
    p.ops = SPK_RN_PLAIN | SPK_RN_PAIR;
  } else if (a->ops & SPK_RN_PLAIN) {
    p.ops = SPK_RN_PLAIN;
    SPK_REQUIRE(rt, a->plain_in && a->out_a && a->weight_a, "K02: PLAIN needs plain_in, out_a and weight_a");
  } else {
    p.ops = a->ops & (SPK_RN_WRITE | SPK_RN_READ_A | SPK_RN_READ_B | SPK_RN_SUM);
    SPK_REQUIRE(rt, p.ops != 0, "K02: no operation");
    SPK_REQUIRE(rt, a->streams, "K02: null streams");
    SPK_REQUIRE(rt, !(p.ops & SPK_RN_WRITE) || a->update, "K02: WRITE needs an update");
    SPK_REQUIRE(rt, !(p.ops & SPK_RN_SUM) || ((p.ops & SPK_RN_WRITE) && a->plain_in), "K02: SUM goes with WRITE and needs plain_in");
    SPK_REQUIRE(rt, !(p.ops & SPK_RN_READ_A) || (a->out_a && a->weight_a), "K02: READ_A needs out_a and weight_a");
    SPK_REQUIRE(rt, !(p.ops & SPK_RN_READ_B) || (a->out_b && a->weight_b), "K02: READ_B needs out_b and weight_b");
  }
  spk_launch(rt, k_resid_norm, a->rows, threads, 0, (uint32_t*)a->streams, (const uint32_t*)a->update, (uint32_t*)a->out_a, (uint32_t*)a->out_b,
                                                   (const uint32_t*)a->plain_in, (const uint32_t*)a->weight_a, (const uint32_t*)a->weight_b, p);
  return spk_launched(rt, "K02 resid_norm");
}

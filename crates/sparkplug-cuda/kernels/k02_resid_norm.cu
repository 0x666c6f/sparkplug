/* K02 resid_norm — wide-residual write, read mix and RMSNorm, fused (CUDA_KERNELS.md K02).
 *
 * One block per row. A thread owns u32 words, two adjacent BF16 columns each, so that every load
 * and every store of a warp is one whole 128-byte line (M1_NOTES.md §5.2), and the block is wide
 * (d/4 threads, at most 1,024) so that a thread owns few of them: at d = 3,072, 24 warps with two
 * words per thread. A row is a few KB, so what bounds the kernel is round trips to memory, and it
 * takes one: the norm weights, which no kernel writes, are requested before the wait for the grid
 * before this one, and every word of the row before the first store. Then (1) the streams are
 * written, the read mixes and their sums of squares formed in registers; (2) after one block-wide
 * reduction for both mixes, they are scaled and stored.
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

/* Word n of a thread: word threadIdx.x + n · blockDim.x of a row, 0 past its end. */
template <int W>
__device__ __forceinline__ void load_words(uint32_t v[W], const uint32_t* p, uint32_t hw) {
#pragma unroll
  for (uint32_t n = 0; n < (uint32_t)W; n++) {
    const uint32_t i = threadIdx.x + n * blockDim.x;
    v[n] = i < hw ? p[i] : 0u;
  }
}

template <int W>
__device__ __forceinline__ void store_words(uint32_t* p, const uint32_t v[W], uint32_t hw) {
#pragma unroll
  for (uint32_t n = 0; n < (uint32_t)W; n++) {
    const uint32_t i = threadIdx.x + n * blockDim.x;
    if (i < hw) p[i] = v[n];
  }
}

/* out = m · rinv · weight for the thread's words. */
template <int W>
__device__ __forceinline__ void resid_store(uint32_t* o, const uint32_t weight[W], const float m[2 * W], float rinv, uint32_t hw) {
  uint32_t v[W];
#pragma unroll
  for (int n = 0; n < W; n++)
    v[n] = bf16_word(__fmul_rn(__fmul_rn(m[2 * n], rinv), bf16_half(weight[n], 0)), __fmul_rn(__fmul_rn(m[2 * n + 1], rinv), bf16_half(weight[n], 1)));
  store_words<W>(o, v, hw);
}

/* Adds the squares of a thread's columns below d to `s`, in column order. */
template <int W>
__device__ __forceinline__ float sum_squares(const float m[2 * W], uint32_t hw) {
  float s = 0.0f;
#pragma unroll
  for (uint32_t n = 0; n < (uint32_t)W; n++) {
    if (threadIdx.x + n * blockDim.x < hw) {
      s += m[2 * n] * m[2 * n];
      s += m[2 * n + 1] * m[2 * n + 1];
    }
  }
  return s;
}

/* W: words per thread, at least d / 2 / blockDim.x. `update` and `plain_in` are what the kernels before
 * this one wrote, so they are not `__restrict__`: nvcc would load them with `.nc` (common.cuh). */
template <int W>
__global__ void __launch_bounds__(1024) k_resid_norm(uint32_t* __restrict__ streams, const uint32_t* update, uint32_t* __restrict__ out_a,
                                                     uint32_t* __restrict__ out_b, const uint32_t* plain_in,
                                                     const uint32_t* __restrict__ weight_a, const uint32_t* __restrict__ weight_b, ResidParams p) {
  __shared__ float red[2][32]; /* per warp: the sums of squares of the two mixes */
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, hw = p.d / 2u, r = blockIdx.x;
  const bool norm_a = (p.ops & (SPK_RN_READ_A | SPK_RN_PLAIN)) != 0u, norm_b = (p.ops & (SPK_RN_READ_B | SPK_RN_PAIR)) != 0u;
  uint32_t wa[W], wb[W];
  if (norm_a) load_words<W>(wa, weight_a, hw);
  if (norm_b) load_words<W>(wb, weight_b, hw);
  spk_pdl_entry();
  float ma[2 * W], mb[2 * W];
  if (p.ops & SPK_RN_PLAIN) {
    uint32_t xa[W], xb[W];
    load_words<W>(xa, plain_in + (uint64_t)r * hw, hw);
    if (norm_b) load_words<W>(xb, update + (uint64_t)r * hw, hw);
#pragma unroll
    for (int c = 0; c < 2 * W; c++) {
      ma[c] = bf16_half(xa[c >> 1], c & 1);
      if (norm_b) mb[c] = bf16_half(xb[c >> 1], c & 1);
    }
  } else {
    uint32_t* st = streams + (uint64_t)r * 3u * hw;
    uint32_t w0[W], w1[W], w2[W], uw[W];
    float v[2 * W]; /* SUM: f32 rows */
    load_words<W>(w0, st, hw);
    load_words<W>(w1, st + hw, hw);
    load_words<W>(w2, st + 2u * hw, hw);
    if (p.ops & SPK_RN_WRITE) {
      load_words<W>(uw, update + (uint64_t)r * hw, hw);
      if (p.ops & SPK_RN_SUM) {
        const float2* f = (const float2*)plain_in + (uint64_t)r * hw;
#pragma unroll
        for (uint32_t n = 0; n < (uint32_t)W; n++) {
          const uint32_t i = tid + n * blockDim.x;
          const float2 x = i < hw ? f[i] : make_float2(0.0f, 0.0f);
          v[2 * n] = x.x;
          v[2 * n + 1] = x.y;
        }
#pragma unroll
        for (int n = 0; n < W; n++) uw[n] = bf16_word(__fadd_rn(v[2 * n], bf16_half(uw[n], 0)), __fadd_rn(v[2 * n + 1], bf16_half(uw[n], 1)));
      }
#pragma unroll
      for (int n = 0; n < W; n++) {
        w0[n] = resid_write(w0[n], uw[n], p.retain[0], p.write_gain[0]);
        w1[n] = resid_write(w1[n], uw[n], p.retain[1], p.write_gain[1]);
        w2[n] = resid_write(w2[n], uw[n], p.retain[2], p.write_gain[2]);
      }
      store_words<W>(st, w0, hw);
      store_words<W>(st + hw, w1, hw);
      store_words<W>(st + 2u * hw, w2, hw);
    }
#pragma unroll
    for (int c = 0; c < 2 * W; c++) {
      if (norm_a) ma[c] = resid_mix(p.read_a, w0[c >> 1], w1[c >> 1], w2[c >> 1], c & 1);
      if (norm_b) mb[c] = resid_mix(p.read_b, w0[c >> 1], w1[c >> 1], w2[c >> 1], c & 1);
    }
  }
  if (!norm_a && !norm_b) return;
  /* Both sums: lanes, then the block's warps, by every warp for itself (a butterfly of
   * commutative additions ends with the same bits in every lane). */
  float sa = norm_a ? sum_squares<W>(ma, hw) : 0.0f, sb = norm_b ? sum_squares<W>(mb, hw) : 0.0f;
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
  const bool on = lane < (blockDim.x >> 5);
  float ta = on ? red[0][lane] : 0.0f, tb = on ? red[1][lane] : 0.0f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ta += __shfl_xor_sync(0xFFFFFFFFu, ta, o);
    tb += __shfl_xor_sync(0xFFFFFFFFu, tb, o);
  }
  /* PAIR: rows of 2 · d, the first input's norm, then the second's. */
  const bool pair = (p.ops & SPK_RN_PAIR) != 0u;
  uint32_t* const oa = out_a + (uint64_t)r * (pair ? 2u * hw : hw);
  if (norm_a) resid_store<W>(oa, wa, ma, 1.0f / sqrtf(ta / (float)p.d + p.eps), hw);
  if (norm_b) resid_store<W>(pair ? oa + hw : out_b + (uint64_t)r * hw, wb, mb, 1.0f / sqrtf(tb / (float)p.d + p.eps), hw);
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
    SPK_REQUIRE(rt, !(p.ops & SPK_RN_SUM) || ((p.ops & SPK_RN_WRITE) && a->plain_in && ((uintptr_t)a->plain_in & 7u) == 0),
                "K02: SUM goes with WRITE and needs plain_in, 8-byte aligned");
    SPK_REQUIRE(rt, !(p.ops & SPK_RN_READ_A) || (a->out_a && a->weight_a), "K02: READ_A needs out_a and weight_a");
    SPK_REQUIRE(rt, !(p.ops & SPK_RN_READ_B) || (a->out_b && a->weight_b), "K02: READ_B needs out_b and weight_b");
  }
  spk_launch(rt, hw > 2u * threads ? k_resid_norm<kMaxWords> : k_resid_norm<2>, a->rows, threads, 0, (uint32_t*)a->streams, (const uint32_t*)a->update,
             (uint32_t*)a->out_a, (uint32_t*)a->out_b, (const uint32_t*)a->plain_in, (const uint32_t*)a->weight_a, (const uint32_t*)a->weight_b, p);
  return spk_launched(rt, "K02 resid_norm");
}

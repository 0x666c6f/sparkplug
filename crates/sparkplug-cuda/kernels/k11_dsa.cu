/* k11_dsa.cu — K11 dsa_index (KV-row and indexer-key append; indexer scoring and top-k) and K12
 * smqa_attend (CUDA_KERNELS.md K11/K12; sparkplug-core::reference::{k11, k12} are the oracles).
 *
 * What is state is bit-exact. KV rows are an exact function of BF16 inputs (group maximum, a
 * power-of-two scale, E4M3 rounding). Indexer keys need `wk · x` and a LayerNorm in FP32. The dot
 * runs in the order the reference defines for it — 64 strided partial sums and a pairwise
 * reduction (reference::common::dot_lanes64) — which is what one warp per output computes from
 * full-line loads (`k_dsa_dots`); the LayerNorm's short sums run sequentially in one thread. The
 * stored codes are therefore identical.
 * Indexer scores are sums of exact products taken in the reference's order as well, hence
 * identical, and the selection is an exact radix select with the reference's tie rule (the higher
 * position wins). Only `x_ln` (scratch, tree sums) and K12 (tolerance 1e-4) differ by rounding.
 */
#include "common.cuh"

namespace {

const uint32_t kMaxHeadDim = 256, kMaxIdx = 256, kMaxIdxHeads = 8;

/* ---- E4M3 and the power-of-two scale (numerics::{f32_to_e4m3, e4m3_to_f32}, fp8_pow2_scale) ---- */

/* m / 2^shift rounded to nearest, ties to even; shift in [1, 24]. */
__device__ __forceinline__ uint32_t rne_shift(uint32_t m, uint32_t shift) {
  const uint32_t t = m >> shift, rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
  return t + ((rem > half || (rem == half && (t & 1u))) ? 1u : 0u);
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
  const uint32_t b = __float_as_uint(x), a = b & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return 0x7F;                    /* NaN */
  const uint8_t sign = (uint8_t)((b >> 24) & 0x80u);
  if (a >= 0x43E00000u) return sign | 0x7E;            /* |x| ≥ 448 saturates */
  const int32_t e = (int32_t)(a >> 23) - 127;
  if (e < -10) return sign;                            /* below half the smallest subnormal */
  const uint32_t m24 = (a & 0x7FFFFFu) | 0x800000u;
  if (e >= -6) {
    uint32_t n = rne_shift(m24, 20);                   /* 8 … 16 eighths */
    int32_t field = e + 7;
    if (n == 16u) {
      n = 8u;
      field++;
    }
    return sign | (uint8_t)((field << 3) | (int32_t)(n - 8u));
  }
  const uint32_t n = rne_shift(m24, (uint32_t)(14 - e)); /* 0 … 8 units of 2^-9 */
  return sign | (uint8_t)(n == 8u ? 0x08u : n);
}

__device__ __forceinline__ float e4m3_to_f32(uint32_t c) {
  const uint32_t e = (c >> 3) & 0xFu, m = c & 7u, s = (c & 0x80u) << 24;
  if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u);
  if (e == 0u) return __uint_as_float(s | __float_as_uint((float)m * 1.953125e-3f));
  return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float fp8_pow2_scale(float amax) {
  const uint32_t b = (__float_as_uint(amax / 448.0f) + 0x7FFFFFu) & 0x7F800000u;
  return (b == 0u || b == 0x7F800000u) ? 1.0f : __uint_as_float(b);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}

__device__ __forceinline__ float warp_add(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}

struct DsaP {
  const uint16_t* qkv;      /* [rows, (qh + 2)·hd]: q ‖ k ‖ v */
  const uint16_t* x;        /* [rows, d] */
  const uint16_t* q_idx;    /* [rows, ih, idim] */
  const uint16_t* wkp;      /* BF16 [idim + ih, d] */
  const uint16_t* q_norm;   /* weight[d] ‖ bias[d] */
  const uint16_t* k_norm;   /* weight[idim] ‖ bias[idim] */
  float* head_w;            /* [rows, ih] */
  uint16_t* x_ln;           /* [rows, d] */
  int32_t* sel;             /* [rows, topk] */
  float* scores;            /* [group, stride] */
  const SpkStepCtl* ctl;
  const SpkSlotView* slot;
  uint64_t start_position;
  float hs;
  uint32_t rows, kv_layer, topk, from_ctl, commit, qh, hd, ih, idim, d;
  uint32_t stride, first, group;
};

__device__ __forceinline__ uint64_t dsa_base(const DsaP& p) { return p.from_ctl ? p.ctl->position : p.start_position; }

/* K11 append, the indexer projection kw = wk_wp · x: grid (outputs / 8, rows of the group), one
 * warp per output. A lane owns elements 2l and 2l + 1 of every 64 — one u32 of the row's 128-byte
 * line — and keeps their two partial sums; the warp then reduces in the reference's order.
 * A row of wk_wp is `d · 2` bytes, a whole number of lines when d is a multiple of 64. With one
 * thread per output and byte-wise loads the same matrix took 250 µs to read: a warp is served
 * one line per ~190 ns whatever part of it the load uses (M1_NOTES.md, "what a warp can stream").
 * Result: scores[row of the group][output], which the append kernel picks up. */
__global__ void __launch_bounds__(256) k_dsa_dots(DsaP p) {
  extern __shared__ uint32_t xs[];   /* the row's activations as BF16 pairs */
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t r = p.commit ? p.ctl->commit_row : p.first + blockIdx.y;
  if (r >= p.rows) return;
  const uint32_t nout = p.idim + p.ih, d = p.d, chunks = d / 64u;
  const uint32_t o = blockIdx.x * 8u + warp;
  const uint32_t* w = (const uint32_t*)(p.wkp + (uint64_t)(o < nout ? o : 0u) * d) + lane;
  uint32_t wn = o < nout ? __ldg(w) : 0u;   /* on its way while the block stages x */
  const uint32_t* xr = (const uint32_t*)(p.x + (uint64_t)r * d);
  for (uint32_t i = tid; i < d / 2u; i += 256u) xs[i] = xr[i];
  __syncthreads();
  if (o >= nout) return;
  float s0 = 0.0f, s1 = 0.0f;
  for (uint32_t c = 0; c < chunks; c++) {
    const uint32_t wv = wn, xv = xs[c * 32u + lane];
    if (c + 1u < chunks) wn = __ldg(w + (c + 1u) * 32u);
    s0 = __fadd_rn(s0, __fmul_rn(bf16_to_f32((uint16_t)wv), bf16_to_f32((uint16_t)xv)));
    s1 = __fadd_rn(s1, __fmul_rn(bf16_to_f32((uint16_t)(wv >> 16)), bf16_to_f32((uint16_t)(xv >> 16))));
  }
  const float v = warp_add(__fadd_rn(s0, s1));
  if (lane == 0) p.scores[(uint64_t)blockIdx.y * nout + o] = v;
}

/* K11 append: one block per row of the group. */
__global__ void __launch_bounds__(256) k_dsa_append(DsaP p) {
  __shared__ float kw[kMaxIdx];   /* the outputs of wk_wp · x: idim + ih ≤ 256 */
  __shared__ float red[8][5];   /* per warp: |k| max, |v| max, Σx, Σ(x − mean)², |key| max */
  __shared__ float stat[2];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t r = p.commit ? p.ctl->commit_row : p.first + blockIdx.x;
  if (r >= p.rows) return;
  const uint64_t pos = dsa_base(p) + r;
  const SpkSlotView* sv = p.slot;
  /* The reference rejects a position past the capacity; a kernel can only decline to store. */
  const bool store = pos < sv->capacity_tokens && p.kv_layer < sv->kv_layers;
  const uint32_t hd = p.hd, ng = (hd + 127u) / 128u, d = p.d;
  const uint16_t* xr = p.x + (uint64_t)r * d;
  const uint16_t* kvs = p.qkv + (uint64_t)r * (p.qh + 2u) * hd + (uint64_t)p.qh * hd;

  /* Phase A: group maxima of the key and value, wk_wp · x, Σx. */
  float ek = 0.0f, ev = 0.0f;
  if (tid < hd) {
    ek = bf16_to_f32(kvs[tid]);
    ev = bf16_to_f32(kvs[hd + tid]);
  }
  {
    const float mk = warp_max(fabsf(ek)), mv = warp_max(fabsf(ev));
    float sx = 0.0f;
    for (uint32_t i = tid; i < d; i += 256u) sx = __fadd_rn(sx, bf16_to_f32(xr[i]));
    sx = warp_add(sx);
    if (lane == 0) {
      red[warp][0] = mk;
      red[warp][1] = mv;
      red[warp][2] = sx;
    }
  }
  if (tid < p.idim + p.ih) kw[tid] = p.scores[(uint64_t)blockIdx.x * (p.idim + p.ih) + tid];   /* k_dsa_dots */
  __syncthreads();

  /* Phase B: the KV row; LayerNorm statistics of the key (reference order) and of x. */
  if (tid < hd) {
    const uint32_t g = tid >> 7;
    float ak = 0.0f, av = 0.0f;
    for (uint32_t w = g * 4u; w < g * 4u + 4u; w++) {
      ak = fmaxf(ak, red[w][0]);
      av = fmaxf(av, red[w][1]);
    }
    const float sk = fp8_pow2_scale(ak), svl = fp8_pow2_scale(av);
    if (store) {
      uint8_t* row = (uint8_t*)sv->kv_rows[p.kv_layer] + pos * (uint64_t)(2u * hd + 8u * ng);
      row[tid] = f32_to_e4m3(ek / sk);
      row[hd + tid] = f32_to_e4m3(ev / svl);
      if ((tid & 127u) == 0) {
        float* sc = (float*)(row + 2u * hd);
        sc[g] = sk;
        sc[ng + g] = svl;
      }
    }
  }
  if (tid == 0) {
    float sum = 0.0f;
    for (uint32_t i = 0; i < p.idim; i++) sum = __fadd_rn(sum, kw[i]);
    const float mean = sum / (float)p.idim;
    float var = 0.0f;
    for (uint32_t i = 0; i < p.idim; i++) {
      const float dl = __fsub_rn(kw[i], mean);
      var = __fadd_rn(var, __fmul_rn(dl, dl));
    }
    stat[0] = mean;
    stat[1] = 1.0f / sqrtf(__fadd_rn(var / (float)p.idim, 1e-6f));
  }
  float xmean = 0.0f;
  for (uint32_t w = 0; w < 8u; w++) xmean = __fadd_rn(xmean, red[w][2]);
  xmean = xmean / (float)d;
  {
    float sq = 0.0f;
    for (uint32_t i = tid; i < d; i += 256u) {
      const float dl = __fsub_rn(bf16_to_f32(xr[i]), xmean);
      sq = __fmaf_rn(dl, dl, sq);
    }
    sq = warp_add(sq);
    if (lane == 0) red[warp][3] = sq;
  }
  if (tid >= p.idim && tid < p.idim + p.ih) p.head_w[(uint64_t)r * p.ih + (tid - p.idim)] = __fmul_rn(kw[tid], p.hs);
  __syncthreads();

  /* Phase C: the key before quantisation; x_ln. */
  float key = 0.0f;
  if (tid < p.idim)
    key = __fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(kw[tid], stat[0]), stat[1]), bf16_to_f32(p.k_norm[tid])), bf16_to_f32(p.k_norm[p.idim + tid]));
  {
    const float mk = warp_max(fabsf(key));
    if (lane == 0) red[warp][4] = mk;
  }
  {
    float xvar = 0.0f;
    for (uint32_t w = 0; w < 8u; w++) xvar = __fadd_rn(xvar, red[w][3]);
    const float rinv = 1.0f / sqrtf(__fadd_rn(xvar / (float)d, 1e-6f));
    uint16_t* o = p.x_ln + (uint64_t)r * d;
    for (uint32_t i = tid; i < d; i += 256u)
      o[i] = f32_to_bf16(__fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(bf16_to_f32(xr[i]), xmean), rinv), bf16_to_f32(p.q_norm[i])), bf16_to_f32(p.q_norm[d + i])));
  }
  __syncthreads();

  /* Phase D: the indexer key. */
  if (tid < p.idim && store) {
    float amax = 0.0f;
    for (uint32_t w = 0; w < 8u; w++) amax = fmaxf(amax, red[w][4]);
    const float s = fp8_pow2_scale(amax);
    uint8_t* rec = (uint8_t*)sv->index_keys[p.kv_layer] + pos * (uint64_t)(p.idim + 4u);
    rec[tid] = f32_to_e4m3(key / s);
    if (tid == 0) *(float*)(rec + p.idim) = s;
  }
}

/* K11 top-k, scoring: score[row, s] = Σ_h w'[h] · relu(q_idx[h] · key[s]) for every visible
 * position of the rows of this group that select (more than topk positions visible). Blocks take
 * (row, 256 positions) items in turn, so the grid does not depend on the context length, which
 * the launcher cannot read. */
__global__ void __launch_bounds__(256) k_dsa_scan(DsaP p) {
  __shared__ float q[kMaxIdxHeads * kMaxIdx];
  const uint32_t tid = threadIdx.x;
  const uint64_t base = dsa_base(p);
  const uint32_t r0 = p.commit ? p.ctl->commit_row : p.first, nrows = p.commit ? 1u : p.group;
  if (r0 >= p.rows) return;
  const SpkSlotView* sv = p.slot;
  const uint64_t cap = sv->capacity_tokens;
  const uint8_t* keys = (const uint8_t*)sv->index_keys[p.kv_layer];
  const uint32_t ikb = p.idim + 4u;
  const uint64_t chunks = (base + r0 + nrows + 255u) / 256u;
  for (uint64_t item = blockIdx.x; item < nrows * chunks; item += gridDim.x) {
    const uint32_t gr = (uint32_t)(item / chunks);
    const uint64_t c0 = (item % chunks) * 256u;
    const uint32_t r = r0 + gr;
    const uint64_t visible = base + r + 1u;
    if (visible <= p.topk || visible > p.stride || visible > cap || c0 >= visible) continue;
    const uint16_t* qr = p.q_idx + (uint64_t)r * p.ih * p.idim;
    for (uint32_t i = tid; i < p.ih * p.idim; i += 256u) q[i] = bf16_to_f32(qr[i]);
    __syncthreads();
    const uint64_t s = c0 + tid;
    if (s < visible) {
      const uint8_t* rec = keys + s * ikb;
      const float sc = *(const float*)(rec + p.idim);
      float acc[kMaxIdxHeads];
#pragma unroll
      for (uint32_t h = 0; h < kMaxIdxHeads; h++) acc[h] = 0.0f;
      for (uint32_t i = 0; i < p.idim; i += 4u) {
        const uint32_t w = *(const uint32_t*)(rec + i);
#pragma unroll
        for (uint32_t b = 0; b < 4u; b++) {
          const float kv = __fmul_rn(e4m3_to_f32((w >> (8u * b)) & 255u), sc);
          for (uint32_t h = 0; h < p.ih; h++) acc[h] = __fadd_rn(acc[h], __fmul_rn(q[h * p.idim + i + b], kv));
        }
      }
      const float* hw = p.head_w + (uint64_t)r * p.ih;
      float score = 0.0f;
      for (uint32_t h = 0; h < p.ih; h++) score = __fadd_rn(score, __fmul_rn(hw[h], fmaxf(acc[h], 0.0f)));
      p.scores[(uint64_t)gr * p.stride + s] = score;
    }
    __syncthreads();
  }
}

/* A float as an unsigned key in the same order; −0 = +0; NaN lowest. */
__device__ __forceinline__ uint32_t okey(float v) {
  const uint32_t b = __float_as_uint(v);
  if ((b & 0x7FFFFFFFu) == 0u) return 0x80000000u;
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/* K11 top-k, selection: one block per row. Radix select of the topk-th highest score, then a
 * compaction in position order; among equal scores at the threshold the highest positions win. */
__global__ void __launch_bounds__(256) k_dsa_select(DsaP p) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t wcnt[8][2];
  __shared__ uint32_t pick[3];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t gr = p.commit ? 0u : blockIdx.x;
  const uint32_t r = p.commit ? p.ctl->commit_row : p.first + blockIdx.x;
  if (r >= p.rows) return;
  const uint64_t visible = dsa_base(p) + r + 1u;
  int32_t* sel = p.sel + (uint64_t)r * p.topk;
  if (visible <= p.topk || visible > p.stride || visible > p.slot->capacity_tokens) {
    /* Everything visible, then −1. (Past the scratch or the capacity: nothing; the reference
     * rejects such a call.) */
    const uint64_t n = visible <= p.topk ? visible : 0u;
    for (uint32_t i = tid; i < p.topk; i += 256u) sel[i] = i < n ? (int32_t)i : -1;
    return;
  }
  const float* sc = p.scores + (uint64_t)gr * p.stride;
  const uint32_t len = (uint32_t)visible;
  uint32_t prefix = 0u, need = p.topk, eq = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[tid] = 0u;
    __syncthreads();
    for (uint32_t s = tid; s < len; s += 256u) {
      const uint32_t k = okey(sc[s]);
      if (shift == 24 || (k >> (shift + 8)) == (prefix >> (shift + 8))) atomicAdd(&hist[(k >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t cum = 0u;
      int b = 255;
      for (; b > 0; b--) {
        if (cum + hist[b] >= need) break;
        cum += hist[b];
      }
      pick[0] = (uint32_t)b;
      pick[1] = need - cum;
      pick[2] = hist[b];
    }
    __syncthreads();
    prefix |= pick[0] << shift;
    need = pick[1];
    eq = pick[2];
  }
  /* `prefix` is the threshold key: every higher key is selected, and of the `eq` positions at the
   * threshold the `need` highest. */
  const uint32_t skip = eq - need;
  uint32_t run_gt = 0u, run_eq = 0u;
  for (uint32_t c0 = 0; c0 < len; c0 += 256u) {
    const uint32_t s = c0 + tid;
    const uint32_t k = s < len ? okey(sc[s]) : 0u;
    const bool gt = s < len && k > prefix, e = s < len && k == prefix;
    const uint32_t gm = __ballot_sync(0xFFFFFFFFu, gt), em = __ballot_sync(0xFFFFFFFFu, e);
    if (lane == 0) {
      wcnt[warp][0] = (uint32_t)__popc(gm);
      wcnt[warp][1] = (uint32_t)__popc(em);
    }
    __syncthreads();
    uint32_t gb = run_gt, eb = run_eq, gall = 0u, eall = 0u;
    for (uint32_t w = 0; w < 8u; w++) {
      const uint32_t a = wcnt[w][0], b = wcnt[w][1];
      if (w < warp) {
        gb += a;
        eb += b;
      }
      gall += a;
      eall += b;
    }
    const uint32_t below = (1u << lane) - 1u;
    gb += (uint32_t)__popc(gm & below);
    eb += (uint32_t)__popc(em & below);
    if (gt || (e && eb >= skip)) sel[gb + (eb > skip ? eb - skip : 0u)] = (int32_t)s;
    run_gt += gall;
    run_eq += eall;
    __syncthreads();
  }
}

struct SmqaP {
  const uint16_t* qkv;
  const int32_t* sel;
  uint16_t* out;
  const SpkStepCtl* ctl;
  const SpkSlotView* slot;
  float scale;
  uint32_t rows, kv_layer, heads, hd, topk, commit;
};

/* K12: one block per (row, head). Shared: q[hd] | p[topk] | wv[topk][groups] | red[16]. */
__global__ void __launch_bounds__(256) k_smqa(SmqaP p) {
  extern __shared__ float sm[];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const uint32_t r = p.commit ? p.ctl->commit_row : blockIdx.x, hh = blockIdx.y;
  if (r >= p.rows) return;
  const uint32_t hd = p.hd, ng = (hd + 127u) / 128u, kvb = 2u * hd + 8u * ng;
  float* q = sm;
  float* pr = q + hd;
  float* wv = pr + p.topk;
  float* red = wv + (uint64_t)p.topk * ng;
  const SpkSlotView* sv = p.slot;
  const uint64_t cap = sv->capacity_tokens;
  const uint8_t* kv = (const uint8_t*)sv->kv_rows[p.kv_layer];
  const uint16_t* qr = p.qkv + (uint64_t)r * (p.heads + 2u) * hd + (uint64_t)hh * hd;
  const int32_t* sel = p.sel + (uint64_t)r * p.topk;
  for (uint32_t i = tid; i < hd; i += 256u) q[i] = bf16_to_f32(qr[i]);
  __syncthreads();

  /* Scores of the selected positions: (q · K_s) · hd^(−1/2). */
  float mx = -INFINITY;
  for (uint32_t i = tid; i < p.topk; i += 256u) {
    const int32_t s = sel[i];
    float v = -INFINITY;
    if (s >= 0 && (uint64_t)s < cap) {
      const uint8_t* row = kv + (uint64_t)s * kvb;
      const float* sc = (const float*)(row + 2u * hd);
      float acc = 0.0f;
      for (uint32_t g = 0; g < ng; g++) {
        const uint32_t end = (g + 1u) * 128u < hd ? (g + 1u) * 128u : hd;
        float a = 0.0f;
        for (uint32_t c = g * 128u; c < end; c += 4u) {
          const uint32_t w = *(const uint32_t*)(row + c);
#pragma unroll
          for (uint32_t b = 0; b < 4u; b++) a = __fmaf_rn(e4m3_to_f32((w >> (8u * b)) & 255u), q[c + b], a);
        }
        acc = __fmaf_rn(a, sc[g], acc);
        wv[(uint64_t)i * ng + g] = sc[ng + g];
      }
      v = __fmul_rn(acc, p.scale);
      mx = fmaxf(mx, v);
    }
    pr[i] = v;
  }
  mx = warp_max(mx);
  if (lane == 0) red[warp] = mx;
  __syncthreads();
  mx = red[0];
  for (uint32_t w = 1; w < (blockDim.x >> 5); w++) mx = fmaxf(mx, red[w]);
  /* Plain softmax over the selected positions. */
  float z = 0.0f;
  for (uint32_t i = tid; i < p.topk; i += 256u) {
    const float e = pr[i] == -INFINITY ? 0.0f : expf(__fsub_rn(pr[i], mx));
    pr[i] = e;
    z = __fadd_rn(z, e);
  }
  z = warp_add(z);
  if (lane == 0) red[8u + warp] = z;
  __syncthreads();
  z = 0.0f;
  for (uint32_t w = 0; w < (blockDim.x >> 5); w++) z = __fadd_rn(z, red[8u + w]);
  for (uint32_t i = tid; i < p.topk; i += 256u) {
    const float w = pr[i] / z;
    for (uint32_t g = 0; g < ng; g++) wv[(uint64_t)i * ng + g] = pr[i] > 0.0f ? __fmul_rn(w, wv[(uint64_t)i * ng + g]) : 0.0f;
  }
  __syncthreads();
  /* out_h = Σ_s p[s] · V_s, one thread per channel. Nothing selected (the reference rejects it):
   * zeros. */
  uint16_t* o = p.out + (uint64_t)r * p.heads * hd + (uint64_t)hh * hd;
  for (uint32_t c = tid; c < hd; c += 256u) {
    const uint32_t g = c >> 7;
    float acc = 0.0f;
    if (z > 0.0f) {
      for (uint32_t i = 0; i < p.topk; i++) {
        const float w = wv[(uint64_t)i * ng + g];
        if (w != 0.0f) acc = __fmaf_rn(w, e4m3_to_f32(kv[(uint64_t)sel[i] * kvb + hd + c]), acc);
      }
    }
    o[c] = f32_to_bf16(acc);
  }
}

}  // namespace

extern "C" SpkStatus spk_k_dsa_index(SpkRt* rt, const SpkDsaIndexArgs* a) {
  SPK_ARGS(rt, a, "K11");
  SPK_REQUIRE(rt, a->slot, "K11: DSA needs the active-slot record");
  SPK_REQUIRE(rt, a->rows > 0 && a->head_dim > 0 && a->idx_dim > 0 && a->idx_heads > 0, "K11: empty geometry");
  const bool commit = a->row_sel == SPK_ROWS_COMMIT;
  SPK_REQUIRE(rt, !(commit || a->from_ctl) || a->ctl, "K11: null ctl");
  if (a->head_dim > kMaxHeadDim || a->head_dim % 4u != 0 || a->idx_dim % 4u != 0 || a->idx_heads > kMaxIdxHeads || a->idx_dim + a->idx_heads > kMaxIdx)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "K11: head_dim %u, idx_dim %u or idx_heads %u is outside what the kernel handles", a->head_dim, a->idx_dim, a->idx_heads);
  DsaP p = {};
  p.qkv = (const uint16_t*)a->qkv;
  p.x = (const uint16_t*)a->x;
  p.q_idx = (const uint16_t*)a->q_idx;
  p.wkp = (const uint16_t*)a->wk_wp.dev;
  p.q_norm = (const uint16_t*)a->q_norm;
  p.k_norm = (const uint16_t*)a->k_norm;
  p.head_w = (float*)a->head_w;
  p.x_ln = (uint16_t*)a->x_ln;
  p.sel = (int32_t*)a->sel;
  p.scores = (float*)a->scores;
  p.ctl = a->ctl;
  p.slot = a->slot;
  p.start_position = a->start_position;
  p.hs = 1.0f / (sqrtf((float)a->idx_dim) * sqrtf((float)a->idx_heads));
  p.rows = a->rows;
  p.kv_layer = a->kv_layer;
  p.topk = a->topk;
  p.from_ctl = a->from_ctl;
  p.commit = commit ? 1u : 0u;
  p.qh = a->q_heads;
  p.hd = a->head_dim;
  p.ih = a->idx_heads;
  p.idim = a->idx_dim;
  p.d = a->wk_wp.k;
  p.stride = a->scores_stride;
  const uint32_t blocks = commit ? 1u : a->rows;
  if (a->ops & SPK_DSA_APPEND) {
    if (a->wk_wp.format != SPK_FMT_RAW_BF16) return spk_fail(rt, SPK_E_UNSUPPORTED, "K11: wk_wp format %u (the kernel reads RAW_BF16)", a->wk_wp.format);
    SPK_REQUIRE(rt, a->wk_wp.n == a->idx_dim + a->idx_heads && p.d > 0, "K11: wk_wp must have idx_dim + idx_heads rows");
    SPK_REQUIRE(rt, p.qkv && p.x && p.wkp && p.q_norm && p.k_norm && p.head_w && p.x_ln, "K11: append: null buffer");
    if (p.d % 64u != 0) return spk_fail(rt, SPK_E_UNSUPPORTED, "K11: d_model %u is not a multiple of 64 (the indexer projection reads whole lines)", p.d);
    /* The projection's outputs pass through the scores scratch, as many rows at a time as it holds. */
    const uint32_t nout = a->idx_dim + a->idx_heads;
    const uint64_t cap = p.scores ? (uint64_t)a->scores_rows * a->scores_stride / nout : 0;
    SPK_REQUIRE(rt, cap > 0, "K11: the CUDA append needs the scores scratch (at least idx_dim + idx_heads floats)");
    for (uint32_t first = 0; first < blocks; first += (uint32_t)(cap < blocks ? cap : blocks)) {
      p.first = first;
      p.group = (uint32_t)(blocks - first < cap ? blocks - first : cap);
      k_dsa_dots<<<dim3((nout + 7u) / 8u, p.group), 256, p.d * 2u, rt->stream>>>(p);
      SPK_TRY(spk_launched(rt, "K11 dsa_dots"));
      k_dsa_append<<<p.group, 256, 0, rt->stream>>>(p);
      SPK_TRY(spk_launched(rt, "K11 dsa_append"));
    }
  }
  if (a->ops & SPK_DSA_TOPK) {
    SPK_REQUIRE(rt, p.q_idx && p.head_w && p.sel && a->topk > 0, "K11: top-k: null buffer");
    SPK_REQUIRE(rt, p.scores && a->scores_stride > 0 && a->scores_rows > 0, "K11: the CUDA top-k needs the scores scratch (scores_rows × scores_stride floats)");
    /* Prefill knows its positions: a group whose rows all see at most topk positions needs no scan. */
    for (uint32_t first = 0; first < blocks; first += a->scores_rows) {
      p.first = first;
      p.group = blocks - first < a->scores_rows ? blocks - first : a->scores_rows;
      if (a->from_ctl || commit || a->start_position + first + p.group > a->topk) {
        k_dsa_scan<<<(uint32_t)rt->sm_count * 2u, 256, 0, rt->stream>>>(p);
        SPK_TRY(spk_launched(rt, "K11 dsa_index_topk scan"));
      }
      k_dsa_select<<<p.group, 256, 0, rt->stream>>>(p);
      SPK_TRY(spk_launched(rt, "K11 dsa_index_topk select"));
    }
  }
  return SPK_OK;
}

extern "C" SpkStatus spk_k_smqa_attend(SpkRt* rt, const SpkSmqaArgs* a) {
  SPK_ARGS(rt, a, "K12");
  SPK_REQUIRE(rt, a->slot, "K12: SMQA needs the active-slot record");
  SPK_REQUIRE(rt, a->rows > 0 && a->heads > 0 && a->head_dim > 0 && a->topk > 0 && a->qkv && a->sel && a->out, "K12: empty geometry or null buffer");
  const bool commit = a->row_sel == SPK_ROWS_COMMIT;
  SPK_REQUIRE(rt, !commit || a->ctl, "K12: null ctl");
  const uint32_t ng = (a->head_dim + 127u) / 128u;
  const uint64_t shared = ((uint64_t)a->head_dim + (uint64_t)a->topk * (1u + ng) + 16u) * 4u;
  if (a->head_dim % 4u != 0 || shared > 48u * 1024u)
    return spk_fail(rt, SPK_E_UNSUPPORTED, "K12: head_dim %u with topk %u is outside what the kernel handles", a->head_dim, a->topk);
  SmqaP p = {};
  p.qkv = (const uint16_t*)a->qkv;
  p.sel = (const int32_t*)a->sel;
  p.out = (uint16_t*)a->out;
  p.ctl = a->ctl;
  p.slot = a->slot;
  p.scale = 1.0f / sqrtf((float)a->head_dim);
  p.rows = a->rows;
  p.kv_layer = a->kv_layer;
  p.heads = a->heads;
  p.hd = a->head_dim;
  p.topk = a->topk;
  p.commit = commit ? 1u : 0u;
  k_smqa<<<dim3(commit ? 1u : a->rows, a->heads), 256, shared, rt->stream>>>(p);
  return spk_launched(rt, "K12 smqa_attend");
}
